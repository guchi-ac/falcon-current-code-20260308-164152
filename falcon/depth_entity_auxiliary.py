import itertools
from dataclasses import dataclass
from typing import Tuple

import gym
import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra.core.config_store import ConfigStore

from habitat_baselines.common.baseline_registry import baseline_registry
from habitat_baselines.config.default_structured_configs import AuxLossConfig
from habitat_baselines.rl.ppo.policy import Net

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None


def _hungarian_assign(cost: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        empty = torch.empty(0, device=cost.device, dtype=torch.long)
        return empty, empty

    if linear_sum_assignment is not None:
        row_idx, col_idx = linear_sum_assignment(cost.detach().cpu().numpy())
        return (
            torch.as_tensor(row_idx, device=cost.device, dtype=torch.long),
            torch.as_tensor(col_idx, device=cost.device, dtype=torch.long),
        )

    if n_rows >= n_cols:
        best_rows = None
        best_score = None
        for row_perm in itertools.permutations(range(n_rows), n_cols):
            col_idx = range(n_cols)
            score = sum(float(cost[r, c]) for r, c in zip(row_perm, col_idx))
            if best_score is None or score < best_score:
                best_score = score
                best_rows = row_perm
        assert best_rows is not None
        row_idx = torch.tensor(best_rows, device=cost.device, dtype=torch.long)
        col_idx = torch.arange(n_cols, device=cost.device, dtype=torch.long)
        return row_idx, col_idx

    best_cols = None
    best_score = None
    for col_perm in itertools.permutations(range(n_cols), n_rows):
        row_idx = range(n_rows)
        score = sum(float(cost[r, c]) for r, c in zip(row_idx, col_perm))
        if best_score is None or score < best_score:
            best_score = score
            best_cols = col_perm
    assert best_cols is not None
    row_idx = torch.arange(n_rows, device=cost.device, dtype=torch.long)
    col_idx = torch.tensor(best_cols, device=cost.device, dtype=torch.long)
    return row_idx, col_idx


@dataclass
class HumanSlotMatchingLossConfig(AuxLossConfig):
    max_human_num: int = 6
    position_dim: int = 2
    loss_scale: float = 0.1
    pos_loss_weight: float = 1.0
    exist_loss_weight: float = 0.5
    no_object_weight: float = 0.2
    hungarian_cost_pos: float = 1.0
    hungarian_cost_exist: float = 0.25


@baseline_registry.register_auxiliary_loss(name="human_slot_matching")
class HumanSlotMatching(nn.Module):
    """
    Training-only slot supervision:
    - match depth-only predicted human slots with oracle human positions
    - supervise slot existence and slot position
    """

    def __init__(
        self,
        action_space: gym.spaces.Space,
        net: Net,
        max_human_num: int = 6,
        position_dim: int = 2,
        loss_scale: float = 0.1,
        future_step: int = 4,
        pos_loss_weight: float = 1.0,
        exist_loss_weight: float = 0.5,
        no_object_weight: float = 0.2,
        hungarian_cost_pos: float = 1.0,
        hungarian_cost_exist: float = 0.25,
    ) -> None:
        super().__init__()
        del action_space, net, future_step
        self.max_human_num = max_human_num
        self.position_dim = position_dim
        self.loss_scale = loss_scale
        self.pos_loss_weight = pos_loss_weight
        self.exist_loss_weight = exist_loss_weight
        self.no_object_weight = no_object_weight
        self.hungarian_cost_pos = hungarian_cost_pos
        self.hungarian_cost_exist = hungarian_cost_exist

    def forward(self, aux_loss_state, batch):
        if (
            "human_slot_position" not in aux_loss_state
            or "human_slot_exists_logits" not in aux_loss_state
        ):
            zero = (
                batch["observations"]["oracle_humanoid_future_trajectory"]
                .sum()
                .float()
                * 0.0
            )
            return {"loss": zero}

        pred_pos = aux_loss_state["human_slot_position"][
            :, : self.max_human_num, : self.position_dim
        ]
        pred_exist_logits = aux_loss_state["human_slot_exists_logits"][
            :, : self.max_human_num
        ]

        gt_traj = batch["observations"]["oracle_humanoid_future_trajectory"][
            :, : self.max_human_num, 0, : self.position_dim
        ]
        gt_valid = torch.isfinite(gt_traj).all(dim=-1) & (gt_traj > -99.0).all(
            dim=-1
        )

        bsz, num_slots, _ = pred_pos.shape
        targets = pred_exist_logits.new_zeros((bsz, num_slots))

        matched_pred = []
        matched_gt = []
        for b in range(bsz):
            valid_idx = torch.nonzero(gt_valid[b], as_tuple=False).squeeze(-1)
            if valid_idx.numel() == 0:
                continue

            gt_pos = gt_traj[b, valid_idx]
            pos_cost = torch.cdist(pred_pos[b], gt_pos, p=1)
            exist_cost = F.binary_cross_entropy_with_logits(
                pred_exist_logits[b].unsqueeze(-1).expand_as(pos_cost),
                torch.ones_like(pos_cost),
                reduction="none",
            )
            total_cost = (
                self.hungarian_cost_pos * pos_cost
                + self.hungarian_cost_exist * exist_cost
            )
            row_idx, col_idx = _hungarian_assign(total_cost)
            if row_idx.numel() == 0:
                continue

            targets[b, row_idx] = 1.0
            matched_pred.append(pred_pos[b, row_idx])
            matched_gt.append(gt_pos[col_idx])

        if len(matched_pred) == 0:
            pos_loss = pred_pos.sum() * 0.0
        else:
            pos_loss = F.l1_loss(
                torch.cat(matched_pred, dim=0),
                torch.cat(matched_gt, dim=0),
                reduction="mean",
            )

        exist_bce = F.binary_cross_entropy_with_logits(
            pred_exist_logits, targets, reduction="none"
        )
        exist_weight = torch.where(
            targets > 0.5,
            torch.ones_like(targets),
            torch.full_like(targets, self.no_object_weight),
        )
        exist_loss = (exist_bce * exist_weight).mean()

        total_loss = self.loss_scale * (
            self.pos_loss_weight * pos_loss
            + self.exist_loss_weight * exist_loss
        )
        return {
            "loss": total_loss,
            "slot_pos_loss": pos_loss.detach(),
            "slot_exist_loss": exist_loss.detach(),
        }


cs = ConfigStore.instance()
cs.store(
    package="habitat_baselines.rl.auxiliary_losses.human_slot_matching",
    group="habitat_baselines/rl/auxiliary_losses",
    name="human_slot_matching",
    node=HumanSlotMatchingLossConfig,
)
