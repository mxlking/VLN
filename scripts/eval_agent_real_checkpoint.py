# scripts/eval_agent_real_checkpoint.py

"""
Evaluate a trained imitation checkpoint in the real Habitat environment.

This script reuses eval_agent_real.py and adds:
1) checkpoint loading
2) optional comparison between:
   - untrained model
   - trained checkpoint
"""

import sys
import os
# 获取当前脚本所在目录的上一级目录（即 SOTA_VLN_CoreV2），并加入 sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import habitat_extensions.measures
import habitat_extensions.maps

from dataclasses import dataclass
from typing import Dict, Optional

import torch

from scripts.eval_agent_real import (
    EvalAgentRealConfig,
    evaluate_real_habitat,
)


# =========================================================
# 1. Config
# =========================================================

@dataclass
class EvalAgentRealCheckpointConfig:
    """
    checkpoint 评估入口配置。
    """
    habitat_config_path: str

    # checkpoint to evaluate
    checkpoint_path: str

    # runtime
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 2026

    # model / input alignment
    vocab_size: int = 500
    max_text_len: int = 24
    vis_dim: int = 96
    action_dim: int = 4

    # graph
    max_nodes: int = 32
    merge_distance_thresh: float = 0.5
    connect_distance_thresh: float = 1.5

    # eval
    num_episodes: int = 5
    max_steps_per_episode: int = 50

    # rollout behavior
    deterministic_state: bool = True
    deterministic_wm: bool = True
    action_temperature: float = 1.0
    sample_actions: bool = False
    gumbel_hard: bool = False

    # debug/smoke-test behavior
    forbid_stop_for_first_n_steps: int = 0
    replace_early_stop_with_forward: bool = False

    # compare against random init baseline
    run_random_baseline_first: bool = True

    verbose: bool = True


# =========================================================
# 2. Helpers
# =========================================================

def _run_one_eval(
    cfg: EvalAgentRealCheckpointConfig,
    checkpoint_path: Optional[str],
    tag: str,
) -> Dict[str, float]:
    """
    运行一次真实 Habitat 评估。
    checkpoint_path=None 表示未训练随机模型。
    """
    eval_cfg = EvalAgentRealConfig(
        habitat_config_path=cfg.habitat_config_path,

        device=cfg.device,
        seed=cfg.seed,

        vocab_size=cfg.vocab_size,
        max_text_len=cfg.max_text_len,
        vis_dim=cfg.vis_dim,
        action_dim=cfg.action_dim,

        max_nodes=cfg.max_nodes,
        merge_distance_thresh=cfg.merge_distance_thresh,
        connect_distance_thresh=cfg.connect_distance_thresh,

        num_episodes=cfg.num_episodes,
        max_steps_per_episode=cfg.max_steps_per_episode,

        deterministic_state=cfg.deterministic_state,
        deterministic_wm=cfg.deterministic_wm,
        action_temperature=cfg.action_temperature,
        sample_actions=cfg.sample_actions,
        gumbel_hard=cfg.gumbel_hard,

        forbid_stop_for_first_n_steps=cfg.forbid_stop_for_first_n_steps,
        replace_early_stop_with_forward=cfg.replace_early_stop_with_forward,

        checkpoint_path=checkpoint_path,
        verbose=cfg.verbose,
    )

    if cfg.verbose:
        print("\n" + "#" * 90)
        print(f"RUNNING EVAL: {tag}")
        print("#" * 90)

    summary = evaluate_real_habitat(eval_cfg)

    if cfg.verbose:
        print("\n" + "-" * 90)
        print(f"SUMMARY FOR {tag}")
        for k, v in summary.items():
            print(f"{k}: {v:.6f}")
        print("-" * 90)

    return summary


def _print_comparison(
    baseline: Dict[str, float],
    trained: Dict[str, float],
) -> None:
    """
    打印训练前后对比。
    """
    print("\n" + "=" * 90)
    print("COMPARISON: RANDOM INIT vs TRAINED CHECKPOINT")
    print("=" * 90)

    common_keys = sorted(set(baseline.keys()).intersection(set(trained.keys())))
    for key in common_keys:
        b = baseline[key]
        t = trained[key]
        delta = t - b
        print(f"{key}: baseline={b:.6f} | trained={t:.6f} | delta={delta:+.6f}")

    print("=" * 90)


# =========================================================
# 3. Main Entry
# =========================================================

def run_eval_agent_real_checkpoint(cfg: EvalAgentRealCheckpointConfig) -> None:
    """
    真实环境下评估训练后 checkpoint，并可选和随机初始化模型对比。
    """
    baseline_summary = None

    if cfg.run_random_baseline_first:
        baseline_summary = _run_one_eval(
            cfg=cfg,
            checkpoint_path=None,
            tag="RANDOM_INIT_BASELINE",
        )

    trained_summary = _run_one_eval(
        cfg=cfg,
        checkpoint_path=cfg.checkpoint_path,
        tag="TRAINED_CHECKPOINT",
    )

    if baseline_summary is not None:
        _print_comparison(baseline_summary, trained_summary)


# =========================================================
# 4. Script Entry
# =========================================================

def main():
    cfg = EvalAgentRealCheckpointConfig(
        habitat_config_path="configs/vln_ce_r2r.yaml",
        checkpoint_path="checkpoints/imitation_real_habitat/latest_imitation_real.pt",

        device="cuda" if torch.cuda.is_available() else "cpu",
        seed=2026,

        vocab_size=500,
        max_text_len=24,
        vis_dim=96,
        action_dim=4,

        max_nodes=32,
        merge_distance_thresh=0.5,
        connect_distance_thresh=1.5,

        num_episodes=3,              # 先小规模对比
        max_steps_per_episode=30,

        deterministic_state=True,
        deterministic_wm=True,
        action_temperature=1.0,
        sample_actions=False,
        gumbel_hard=False,

        # 为了避免未训练模型秒停，调试阶段可开
        forbid_stop_for_first_n_steps=3,
        replace_early_stop_with_forward=True,

        run_random_baseline_first=True,
        verbose=True,
    )

    run_eval_agent_real_checkpoint(cfg)


if __name__ == "__main__":
    main()