#!/usr/bin/env python3

from typing import Dict, Optional

import torch
from torch import nn


class _DETRSlotDecoderLayer(nn.Module):
    """A lightweight DETR-style decoder block for slot extraction."""

    def __init__(self, token_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            token_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            token_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(token_dim, token_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim * 4, token_dim),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(token_dim)
        self.norm2 = nn.LayerNorm(token_dim)
        self.norm3 = nn.LayerNorm(token_dim)

    def forward(self, slots: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        slots_q = self.norm1(slots)
        self_attn_out, _ = self.self_attn(
            slots_q, slots_q, slots_q, need_weights=False
        )
        slots = slots + self_attn_out

        slots_q = self.norm2(slots)
        cross_attn_out, _ = self.cross_attn(
            slots_q, memory, memory, need_weights=False
        )
        slots = slots + cross_attn_out

        slots = slots + self.ffn(self.norm3(slots))
        return slots


class DepthEntityTokenizer(nn.Module):
    """
    Depth-only heterogeneous tokenizer:
    - robot token r
    - K human slot tokens h_k + existence probabilities p_k
    - obstacle token o
    """

    def __init__(
        self,
        feature_dim: int,
        goal_dim: int,
        memory_dim: int,
        token_dim: int = 128,
        num_human_slots: int = 6,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_prev_memory: bool = True,
        context_dim: int = 128,
    ) -> None:
        super().__init__()
        self.goal_dim = max(goal_dim, 1)
        self.use_prev_memory = use_prev_memory
        self.num_human_slots = num_human_slots

        self.feature_proj = nn.Conv2d(feature_dim, token_dim, kernel_size=1)
        self.human_queries = nn.Parameter(
            torch.randn(num_human_slots, token_dim) * 0.02
        )
        self.decoder_layers = nn.ModuleList(
            [
                _DETRSlotDecoderLayer(token_dim, num_heads, dropout)
                for _ in range(num_layers)
            ]
        )

        self.human_exist_head = nn.Linear(token_dim, 1)
        self.human_pos_head = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.ReLU(True),
            nn.Linear(token_dim, 2),
        )

        self.goal_to_robot = nn.Linear(self.goal_dim, token_dim)
        self.memory_to_robot = (
            nn.Linear(memory_dim, token_dim) if use_prev_memory else None
        )
        self.robot_norm = nn.LayerNorm(token_dim)

        self.obstacle_mlp = nn.Sequential(
            nn.Linear(feature_dim, token_dim),
            nn.ReLU(True),
            nn.Linear(token_dim, token_dim),
        )

        self.entity_context = nn.Sequential(
            nn.Linear(token_dim * 3, context_dim),
            nn.ReLU(True),
            nn.Linear(context_dim, context_dim),
        )

    def forward(
        self,
        feature_map: torch.Tensor,
        goal_embedding: Optional[torch.Tensor] = None,
        prev_memory: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            feature_map: [B, C, H, W] compressed depth features from ResNet.
            goal_embedding: [B, D_goal], derived from point-goal embedding.
            prev_memory: [B, D_mem], optional previous recurrent hidden state.
        """
        bsz = feature_map.size(0)
        memory = self.feature_proj(feature_map).flatten(2).transpose(1, 2)

        slots = self.human_queries.unsqueeze(0).expand(bsz, -1, -1)
        for layer in self.decoder_layers:
            slots = layer(slots, memory)

        human_tokens = slots
        human_exists_logits = self.human_exist_head(human_tokens).squeeze(-1)
        human_exists_probs = torch.sigmoid(human_exists_logits)
        human_slot_position = self.human_pos_head(human_tokens)

        if goal_embedding is None:
            goal_embedding = feature_map.new_zeros((bsz, self.goal_dim))
        robot_token = self.goal_to_robot(goal_embedding)
        if self.use_prev_memory and self.memory_to_robot is not None:
            if prev_memory is None:
                prev_memory = robot_token.new_zeros(
                    (bsz, self.memory_to_robot.in_features)
                )
            robot_token = robot_token + self.memory_to_robot(prev_memory)
        robot_token = self.robot_norm(robot_token)

        obstacle_global = feature_map.mean(dim=(2, 3))
        obstacle_token = self.obstacle_mlp(obstacle_global)

        human_weight = human_exists_probs.unsqueeze(-1)
        human_pooled = (human_tokens * human_weight).sum(dim=1) / human_weight.sum(
            dim=1
        ).clamp_min(1e-6)
        entity_context = self.entity_context(
            torch.cat([robot_token, human_pooled, obstacle_token], dim=-1)
        )

        return {
            "robot_token": robot_token,
            "human_tokens": human_tokens,
            "human_exists_logits": human_exists_logits,
            "human_exists_probs": human_exists_probs,
            "human_slot_position": human_slot_position,
            "obstacle_token": obstacle_token,
            "entity_context": entity_context,
        }
