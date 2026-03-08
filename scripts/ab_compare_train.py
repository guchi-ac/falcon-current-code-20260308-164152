#!/usr/bin/env python3

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple


UPDATE_FPS_RE = re.compile(r"update:\s*(\d+)\s+fps:\s*([0-9.]+)")
PERF_RE = re.compile(
    r"Perf Stats:.*trainer\.rollout_collect:\s*([0-9.]+).*trainer\.update_agent:\s*([0-9.]+)"
)
TRACEBACK_RE = re.compile(r"(Traceback \(most recent call last\):|RuntimeError:|Error executing job)")


@dataclass
class RunResult:
    variant: str
    repeat: int
    config_name: str
    cmd: str
    log_path: str
    duration_sec: float
    returncode: int
    timed_out: bool
    had_error_signature: bool
    error_lines: List[str]
    updates: List[int]
    fps: List[float]
    rollout_collect: List[float]
    update_agent: List[float]
    reward: List[float]
    spl: List[float]
    success: List[float]


def _find_metric(line: str, key: str) -> Optional[float]:
    m = re.search(rf"\b{re.escape(key)}:\s*([-+]?[0-9]*\.?[0-9]+)", line)
    if m is None:
        return None
    return float(m.group(1))


def _tail_mean(values: List[float], n: int) -> Optional[float]:
    if not values:
        return None
    return mean(values[-n:])


def _append_if_missing(overrides: List[str], item: str) -> None:
    key = item.split("=", 1)[0]
    for v in overrides:
        if v.split("=", 1)[0] == key:
            return
    overrides.append(item)


def _parse_log_metrics(log_path: Path) -> Dict[str, Any]:
    updates: List[int] = []
    fps: List[float] = []
    rollout_collect: List[float] = []
    update_agent: List[float] = []
    reward: List[float] = []
    spl: List[float] = []
    success: List[float] = []
    had_error_signature = False
    error_lines: List[str] = []

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if TRACEBACK_RE.search(line):
                had_error_signature = True
                error_lines.append(line.strip())
            elif "FileExistsError:" in line or "ModuleNotFoundError:" in line:
                had_error_signature = True
                error_lines.append(line.strip())
            elif line.startswith("# END:") or line.startswith("# RETURNCODE:"):
                error_lines.append(line.strip())

            m = UPDATE_FPS_RE.search(line)
            if m:
                updates.append(int(m.group(1)))
                fps.append(float(m.group(2)))

            m = PERF_RE.search(line)
            if m:
                rollout_collect.append(float(m.group(1)))
                update_agent.append(float(m.group(2)))

            if "Average window size:" in line:
                r = _find_metric(line, "reward")
                s = _find_metric(line, "spl")
                suc = _find_metric(line, "success")
                if r is not None:
                    reward.append(r)
                if s is not None:
                    spl.append(s)
                if suc is not None:
                    success.append(suc)

    return {
        "updates": updates,
        "fps": fps,
        "rollout_collect": rollout_collect,
        "update_agent": update_agent,
        "reward": reward,
        "spl": spl,
        "success": success,
        "had_error_signature": had_error_signature,
        "error_lines": error_lines[-10:],
    }


def _run_one(
    *,
    workdir: Path,
    python_bin: str,
    config_name: str,
    common_overrides: List[str],
    variant_overrides: List[str],
    run_name: str,
    repeat_idx: int,
    timeout_sec: int,
    out_dir: Path,
) -> RunResult:
    cmd = [
        python_bin,
        "-u",
        "-m",
        "habitat_baselines.run",
        "--config-name",
        config_name,
        *common_overrides,
        *variant_overrides,
    ]
    cmd_str = " ".join(shlex.quote(x) for x in cmd)
    log_path = out_dir / f"{run_name}_r{repeat_idx}.log"

    timed_out = False

    start = time.time()
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"# CMD: {cmd_str}\n")
        f.write(f"# START: {datetime.now().isoformat()}\n\n")
        f.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(workdir),
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGTERM)
        finally:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)

        f.write(f"\n# END: {datetime.now().isoformat()}\n")
        f.write(f"# RETURNCODE: {proc.returncode}\n")
        f.write(f"# TIMED_OUT: {timed_out}\n")

    parsed = _parse_log_metrics(log_path)
    return RunResult(
        variant=run_name,
        repeat=repeat_idx,
        config_name=config_name,
        cmd=cmd_str,
        log_path=str(log_path),
        duration_sec=time.time() - start,
        returncode=proc.returncode if proc.returncode is not None else -999,
        timed_out=timed_out,
        had_error_signature=bool(parsed["had_error_signature"]),
        error_lines=list(parsed["error_lines"]),
        updates=list(parsed["updates"]),
        fps=list(parsed["fps"]),
        rollout_collect=list(parsed["rollout_collect"]),
        update_agent=list(parsed["update_agent"]),
        reward=list(parsed["reward"]),
        spl=list(parsed["spl"]),
        success=list(parsed["success"]),
    )


def _variant_summary(results: List[RunResult], tail_window: int) -> Dict[str, Any]:
    if not results:
        return {}

    fps_vals = [_tail_mean(r.fps, tail_window) for r in results]
    rc_vals = [_tail_mean(r.rollout_collect, tail_window) for r in results]
    ua_vals = [_tail_mean(r.update_agent, tail_window) for r in results]
    rew_vals = [_tail_mean(r.reward, tail_window) for r in results]
    spl_vals = [_tail_mean(r.spl, tail_window) for r in results]
    suc_vals = [_tail_mean(r.success, tail_window) for r in results]
    dur_vals = [r.duration_sec for r in results]
    end_update = [r.updates[-1] if r.updates else None for r in results]

    def _m(vals: List[Optional[float]]) -> Optional[float]:
        vv = [v for v in vals if v is not None]
        return mean(vv) if vv else None

    reason_counts: Dict[str, int] = {}
    for r in results:
        if not r.error_lines:
            continue
        reason = r.error_lines[-1]
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
    top_error = None
    if reason_counts:
        top_error = sorted(reason_counts.items(), key=lambda x: (-x[1], x[0]))[0][0]

    return {
        "runs": float(len(results)),
        "ok_runs": float(sum(1 for r in results if r.returncode == 0 and not r.had_error_signature)),
        "runs_with_updates": float(sum(1 for r in results if len(r.updates) > 0)),
        "mean_duration_sec": _m(dur_vals),  # type: ignore[arg-type]
        "mean_tail_fps": _m(fps_vals),
        "mean_tail_rollout_collect": _m(rc_vals),
        "mean_tail_update_agent": _m(ua_vals),
        "mean_tail_reward": _m(rew_vals),
        "mean_tail_spl": _m(spl_vals),
        "mean_tail_success": _m(suc_vals),
        "mean_end_update": _m(end_update),  # type: ignore[arg-type]
        "top_error": top_error,
    }


def _fmt(v: Optional[float], nd: int = 3) -> str:
    if v is None:
        return "NA"
    return f"{v:.{nd}f}"


def _make_comparison(name_a: str, name_b: str, sa: Dict[str, Any], sb: Dict[str, Any]) -> Dict[str, Any]:
    fps_a = sa.get("mean_tail_fps")
    fps_b = sb.get("mean_tail_fps")
    if fps_a is None or fps_b is None:
        return {
            "status": "insufficient_data",
            "winner_by_speed": None,
            "speed_gain_pct": None,
            "reason": "At least one variant has no parsed FPS (no completed updates).",
            "errors": {
                name_a: sa.get("top_error"),
                name_b: sb.get("top_error"),
            },
        }

    faster = name_a if fps_a > fps_b else name_b
    speed_gain = abs(fps_a - fps_b) / max(min(fps_a, fps_b), 1e-6) * 100.0
    return {
        "status": "ok",
        "winner_by_speed": faster,
        "speed_gain_pct": speed_gain,
        "reason": "Compared by mean tail FPS.",
    }


def _print_summary(
    name_a: str,
    name_b: str,
    sa: Dict[str, Any],
    sb: Dict[str, Any],
) -> None:
    print("\n=== A/B Summary ===")
    print("metric                          A                B")
    print("-----------------------------------------------------------")
    keys: List[Tuple[str, int]] = [
        ("mean_duration_sec", 1),
        ("mean_end_update", 1),
        ("mean_tail_fps", 3),
        ("mean_tail_rollout_collect", 3),
        ("mean_tail_update_agent", 3),
        ("mean_tail_reward", 3),
        ("mean_tail_spl", 3),
        ("mean_tail_success", 3),
        ("runs_with_updates", 1),
        ("ok_runs", 1),
    ]
    for k, nd in keys:
        print(f"{k:28s} {(_fmt(sa.get(k), nd)):>12s} {(_fmt(sb.get(k), nd)):>12s}")

    comp = _make_comparison(name_a, name_b, sa, sb)
    fps_a = sa.get("mean_tail_fps")
    fps_b = sb.get("mean_tail_fps")
    rc_a = sa.get("mean_tail_rollout_collect")
    rc_b = sb.get("mean_tail_rollout_collect")
    suc_a = sa.get("mean_tail_success")
    suc_b = sb.get("mean_tail_success")
    spl_a = sa.get("mean_tail_spl")
    spl_b = sb.get("mean_tail_spl")

    print("\n=== Recommendation ===")
    if comp["status"] != "ok":
        print("Insufficient FPS data: at least one variant had no completed updates.")
        print(f"{name_a} top error: {sa.get('top_error')}")
        print(f"{name_b} top error: {sb.get('top_error')}")
        print("Fix the startup/runtime errors first, then rerun A/B.")
        return

    faster = str(comp["winner_by_speed"])
    speed_gain = float(comp["speed_gain_pct"])
    print(f"Faster variant: {faster} (tail FPS gain ~{speed_gain:.1f}%).")

    if rc_a is not None and rc_b is not None:
        lower_rc = name_a if rc_a < rc_b else name_b
        print(f"Sampler efficiency (lower rollout_collect is better): {lower_rc}.")

    # Early-stage quality tie-breaker.
    if None not in (suc_a, suc_b, spl_a, spl_b):
        qa = float(suc_a) + float(spl_a)
        qb = float(suc_b) + float(spl_b)
        better_q = name_a if qa > qb else name_b
        print(f"Early quality proxy (success+spl): {better_q}.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run short A/B training benchmarks and compare speed/early metrics."
    )
    parser.add_argument("--workdir", default=".", help="Falcon repo root.")
    parser.add_argument("--python-bin", default=sys.executable, help="Python binary to run training.")
    parser.add_argument(
        "--base-config-name",
        default="social_nav_v2/falcon_hig_depth_tokenizer_hm3d_train.yaml",
        help="Default config name.",
    )
    parser.add_argument("--a-config-name", default=None, help="Config name for variant A.")
    parser.add_argument("--b-config-name", default=None, help="Config name for variant B.")
    parser.add_argument("--name-a", default="A", help="Variant A display name.")
    parser.add_argument("--name-b", default="B", help="Variant B display name.")
    parser.add_argument("--a-override", action="append", default=[], help="Override for A (can repeat).")
    parser.add_argument("--b-override", action="append", default=[], help="Override for B (can repeat).")
    parser.add_argument("--common-override", action="append", default=[], help="Override for both (can repeat).")
    parser.add_argument("--repeats", type=int, default=1, help="Repeat count per variant.")
    parser.add_argument("--timeout-sec", type=int, default=3600, help="Timeout per run.")
    parser.add_argument("--tail-window", type=int, default=5, help="Use last N points for mean metrics.")
    parser.add_argument(
        "--quick-steps",
        type=int,
        default=81920,
        help="If >0, force habitat_baselines.total_num_steps for quick benchmark.",
    )
    parser.add_argument(
        "--seed-base",
        type=int,
        default=100,
        help="Base seed; each repeat uses seed_base + repeat_idx.",
    )
    parser.add_argument(
        "--out-dir",
        default="ab_bench_logs",
        help="Directory for per-run logs and summary json.",
    )
    parser.add_argument(
        "--artifact-root",
        default="ab_bench_artifacts",
        help="Per-run artifact root for checkpoint/tb/video/hydra outputs.",
    )
    parser.add_argument(
        "--no-isolate-artifacts",
        action="store_true",
        help="Disable automatic per-run artifact directory isolation.",
    )
    args = parser.parse_args()

    workdir = Path(args.workdir).resolve()
    out_dir = (workdir / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    common_overrides = list(args.common_override)
    if args.quick_steps > 0:
        _append_if_missing(common_overrides, f"habitat_baselines.total_num_steps={args.quick_steps}")
    _append_if_missing(common_overrides, "habitat_baselines.load_resume_state_config=False")

    a_config = args.a_config_name or args.base_config_name
    b_config = args.b_config_name or args.base_config_name

    all_results: List[RunResult] = []
    for rep in range(args.repeats):
        seed = args.seed_base + rep
        run_common = list(common_overrides)
        _append_if_missing(run_common, f"habitat.seed={seed}")

        print(f"\n[Run] {args.name_a} repeat={rep} seed={seed}")
        run_common_a = list(run_common)
        if not args.no_isolate_artifacts:
            run_id = f"{args.name_a}_r{rep}_seed{seed}_{int(time.time())}"
            base = f"{args.artifact_root}/{run_id}"
            _append_if_missing(run_common_a, f"habitat_baselines.checkpoint_folder={base}/checkpoints")
            _append_if_missing(run_common_a, f"habitat_baselines.tensorboard_dir={base}/tb")
            _append_if_missing(run_common_a, f"habitat_baselines.video_dir={base}/video")
            _append_if_missing(run_common_a, f"hydra.run.dir={base}/hydra")
        ra = _run_one(
            workdir=workdir,
            python_bin=args.python_bin,
            config_name=a_config,
            common_overrides=run_common_a,
            variant_overrides=list(args.a_override),
            run_name=args.name_a,
            repeat_idx=rep,
            timeout_sec=args.timeout_sec,
            out_dir=out_dir,
        )
        print(
            f"  done rc={ra.returncode} timeout={ra.timed_out} "
            f"last_update={(ra.updates[-1] if ra.updates else 'NA')} "
            f"tail_fps={_fmt(_tail_mean(ra.fps, args.tail_window))} log={ra.log_path}"
        )
        all_results.append(ra)

        print(f"\n[Run] {args.name_b} repeat={rep} seed={seed}")
        run_common_b = list(run_common)
        if not args.no_isolate_artifacts:
            run_id = f"{args.name_b}_r{rep}_seed{seed}_{int(time.time())}"
            base = f"{args.artifact_root}/{run_id}"
            _append_if_missing(run_common_b, f"habitat_baselines.checkpoint_folder={base}/checkpoints")
            _append_if_missing(run_common_b, f"habitat_baselines.tensorboard_dir={base}/tb")
            _append_if_missing(run_common_b, f"habitat_baselines.video_dir={base}/video")
            _append_if_missing(run_common_b, f"hydra.run.dir={base}/hydra")
        rb = _run_one(
            workdir=workdir,
            python_bin=args.python_bin,
            config_name=b_config,
            common_overrides=run_common_b,
            variant_overrides=list(args.b_override),
            run_name=args.name_b,
            repeat_idx=rep,
            timeout_sec=args.timeout_sec,
            out_dir=out_dir,
        )
        print(
            f"  done rc={rb.returncode} timeout={rb.timed_out} "
            f"last_update={(rb.updates[-1] if rb.updates else 'NA')} "
            f"tail_fps={_fmt(_tail_mean(rb.fps, args.tail_window))} log={rb.log_path}"
        )
        all_results.append(rb)

    res_a = [r for r in all_results if r.variant == args.name_a]
    res_b = [r for r in all_results if r.variant == args.name_b]
    sum_a = _variant_summary(res_a, args.tail_window)
    sum_b = _variant_summary(res_b, args.tail_window)
    _print_summary(args.name_a, args.name_b, sum_a, sum_b)

    summary_path = out_dir / f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    comparison = _make_comparison(args.name_a, args.name_b, sum_a, sum_b)
    payload = {
        "args": vars(args),
        "summary": {args.name_a: sum_a, args.name_b: sum_b},
        "comparison": comparison,
        "runs": [asdict(r) for r in all_results],
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved summary JSON: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
