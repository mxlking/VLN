# scripts/eval_agent_real.py

"""
Real Habitat evaluation script for the Graph-Structured Dreamer-Style VLN Agent.

What this script does:
1) Create a real Habitat-Lab gym environment
2) Wrap it with HabitatVLNWrapper
3) Convert observations into model inputs with ModelInputBuilder
4) Run the MainTransformerAgent step-by-step
5) Collect real Habitat metrics (success / spl / distance_to_goal / etc.)

Important:
- This is a REAL environment evaluation script (not synthetic).
- It does not require teacher actions.
- It is ideal for the current stage because your real inference chain is already working.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, List
import sys
import os
# 获取当前脚本所在目录的上一级目录（即 SOTA_VLN_CoreV2），并加入 sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import habitat_extensions.measures
import habitat_extensions.maps


import statistics
import torch
import habitat
import habitat.gym



from env_wrappers.habitat_vln_wrapper import (
    HabitatVLNWrapper,
    HabitatVLNWrapperConfig,
)
from pipeline.model_input_builder import (
    ModelInputBuilder,
    ModelInputBuilderConfig,
)
from src.models.graph.graph_builder import GraphBuilderConfig
from src.models.graph.graph_batcher import GraphBatcherConfig

from scripts.train_imitation import (
    TrainImitationConfig,
    build_default_model_config,
    set_seed,
)
from src.models.policy.main_transformer import MainTransformerAgent


# =========================================================
# 1. Config
# =========================================================

@dataclass
class EvalAgentRealConfig:
    """
    真实 Habitat 评估配置。
    """
    # -----------------------------
    # Environment
    # -----------------------------
    habitat_config_path: str = "configs/vln_ce_r2r.yaml"

    # -----------------------------
    # Runtime
    # -----------------------------
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 2026

    # -----------------------------
    # Model / input alignment
    # -----------------------------
    vocab_size: int = 500
    max_text_len: int = 24
    vis_dim: int = 96
    action_dim: int = 4

    # -----------------------------
    # Graph
    # -----------------------------
    max_nodes: int = 32
    merge_distance_thresh: float = 0.5
    connect_distance_thresh: float = 1.5

    # -----------------------------
    # Evaluation control
    # -----------------------------
    num_episodes: int = 5
    max_steps_per_episode: int = 50

    deterministic_state: bool = True
    deterministic_wm: bool = True
    action_temperature: float = 1.0
    sample_actions: bool = False
    gumbel_hard: bool = False

    # -----------------------------
    # Practical debug / safety
    # -----------------------------
    # 未训练模型常常第一步就 stop。为了更稳定地观察真实 rollout，
    # 可以选择在前 N 步禁止 stop。
    forbid_stop_for_first_n_steps: int = 0

    # 若为 True，模型输出 stop 时，用 move_forward(1) 替代（仅在前 N 步内）
    # 这是“评估链路 smoke test”开关，不是正式论文评估设置。
    replace_early_stop_with_forward: bool = False

    # -----------------------------
    # Optional checkpoint
    # -----------------------------
    checkpoint_path: Optional[str] = None

    # -----------------------------
    # Logging
    # -----------------------------
    verbose: bool = True


# =========================================================
# 2. Utilities
# =========================================================

def _safe_float(x: Any, default: float = 0.0) -> float:
    """
    尽力把对象转成 float。
    """
    try:
        if isinstance(x, torch.Tensor):
            return float(x.item())
        return float(x)
    except Exception:
        return float(default)


def _extract_metric(info: Any, key: str, default: float = 0.0) -> float:
    """
    从 Habitat info / Metrics 中提取一个数值指标。

    你的实际 env 里 step[3] 是:
        <habitat.core.embodied_task.Metrics>
    它表现得像 dict，所以这里按 dict-like 读取。
    """
    if info is None:
        return float(default)

    try:
        if key in info:
            return _safe_float(info[key], default=default)
    except Exception:
        pass

    # 退化尝试：属性读取
    try:
        if hasattr(info, key):
            return _safe_float(getattr(info, key), default=default)
    except Exception:
        pass

    return float(default)


def _build_model(cfg: EvalAgentRealConfig, device: torch.device) -> MainTransformerAgent:
    """
    构造主模型，并可选加载 checkpoint。
    """
    train_cfg = TrainImitationConfig(
        device=str(device),
        batch_size=1,
        text_len=cfg.max_text_len,
        node_len=cfg.max_nodes,
        vocab_size=cfg.vocab_size,
        vis_dim=cfg.vis_dim,
        action_dim=cfg.action_dim,
        synthetic_mode=True,  # 这里只是借用 config builder
    )

    model_cfg = build_default_model_config(train_cfg)
    model = MainTransformerAgent(model_cfg).to(device)

    if cfg.checkpoint_path is not None:
        if not os.path.exists(cfg.checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {cfg.checkpoint_path}")

        ckpt = torch.load(cfg.checkpoint_path, map_location=device)
        if "model_state_dict" not in ckpt:
            raise KeyError("Checkpoint missing key 'model_state_dict'")
        model.load_state_dict(ckpt["model_state_dict"], strict=False)

        if cfg.verbose:
            print(f"Loaded checkpoint from: {cfg.checkpoint_path}")

    model.eval()
    return model


def _build_wrapper(env: Any) -> HabitatVLNWrapper:
    """
    构造真实 Habitat wrapper。
    """
    wrapper_cfg = HabitatVLNWrapperConfig(
        use_precomputed_vis_feat=False,  # 你当前真实 Habitat 里没有 vis_feat，只有 rgb/depth
        require_teacher_action=False,
    )
    return HabitatVLNWrapper(env, wrapper_cfg)


def _build_input_builder(cfg: EvalAgentRealConfig) -> ModelInputBuilder:
    """
    构造真实环境输入总线。
    """
    builder = ModelInputBuilder(
        cfg=ModelInputBuilderConfig(
            vocab_size=cfg.vocab_size,
            pad_token_id=0,
            unk_token_id=1,
            max_text_len=cfg.max_text_len,
            require_vis_feat=False,
            require_pose=True,
            require_teacher_action=False,
            use_rgbd_fallback=True,     # 关键：当前用 rgb/depth 的临时 fallback 特征
            fallback_vis_dim=cfg.vis_dim,
        ),
        graph_builder_cfg=GraphBuilderConfig(
            max_nodes=cfg.max_nodes,
            merge_distance_thresh=cfg.merge_distance_thresh,
            connect_distance_thresh=cfg.connect_distance_thresh,
            use_merge=True,
            use_spatial_edges=True,
            self_loop=True,
            feature_momentum=0.9,
        ),
        graph_batcher_cfg=GraphBatcherConfig(
            text_visible_to_all=True,
            text_bidirectional=True,
            add_self_loop_if_missing=True,
            pad_value_vis=0.0,
            pad_value_pose=0.0,
        ),
        tokenizer=None,
    )
    return builder


# =========================================================
# 3. Single Episode Evaluation
# =========================================================

def evaluate_one_episode(
    env: Any,
    wrapper: HabitatVLNWrapper,
    builder: ModelInputBuilder,
    model: MainTransformerAgent,
    cfg: EvalAgentRealConfig,
    device: torch.device,
    episode_index: int,
) -> Dict[str, float]:
    """
    评估单个真实 Habitat episode。

    Returns:
        一个 dict，包含：
        - success
        - spl
        - distance_to_goal
        - oracle_success
        - oracle_navigation_error
        - num_steps
        - stop_count
        - avg_value_pred
        - avg_reward_pred
        - final_num_nodes
        - final_num_edges
        - final_done
    """
    builder.reset(num_envs=1)

    wrapped = wrapper.reset()
    done = False
    stop_count = 0

    value_preds: List[float] = []
    reward_preds: List[float] = []

    last_info = wrapped.get("raw_info", None)

    for step_idx in range(cfg.max_steps_per_episode):
        model_inputs = builder.build_from_single(
            normalized_item=wrapped,
            done=False,
            device=device,
        )

        with torch.no_grad():
            outputs = model(
                input_ids=model_inputs["input_ids"],
                attention_mask=model_inputs["attention_mask"],
                vis_feat=model_inputs["vis_feat"],
                pose_feat=model_inputs["pose_feat"],
                graph_adj=model_inputs["graph_adj"],
                action_emb_seq=None,
                num_future_steps=1,
                deterministic_state=cfg.deterministic_state,
                deterministic_wm=cfg.deterministic_wm,
                action_temperature=cfg.action_temperature,
                sample_actions=cfg.sample_actions,
                gumbel_hard=cfg.gumbel_hard,
            )

        action = int(outputs["action_index"].item())
        value_pred = float(outputs["value_pred"].item())
        reward_pred = float(outputs["reward_pred_seq"][0, 0].item())

        value_preds.append(value_pred)
        reward_preds.append(reward_pred)

        # 可选：前几步禁止 stop，方便观察 rollout 链路
        if (
            cfg.replace_early_stop_with_forward
            and step_idx < cfg.forbid_stop_for_first_n_steps
            and action == 0
        ):
            action = 1

        if action == 0:
            stop_count += 1

        wrapped = wrapper.step(action)
        done = bool(wrapped["done"])
        last_info = wrapped.get("raw_info", None)

        summaries = builder.get_graph_summaries()[0]

        if cfg.verbose:
            print(
                f"[Episode {episode_index+1:02d} | Step {step_idx+1:02d}] "
                f"action={action} | "
                f"value={value_pred:.4f} | "
                f"reward_pred={reward_pred:.4f} | "
                f"nodes={summaries['num_nodes']} | "
                f"edges={summaries['num_edges']} | "
                f"done={done}"
            )

        if done:
            break

    final_summary = builder.get_graph_summaries()[0]

    # 从 Habitat metrics 提取真实指标
    metrics = {
        "success": _extract_metric(last_info, "success", default=0.0),
        "spl": _extract_metric(last_info, "spl", default=0.0),
        "distance_to_goal": _extract_metric(last_info, "distance_to_goal", default=0.0),
        "oracle_success": _extract_metric(last_info, "oracle_success", default=0.0),
        "oracle_navigation_error": _extract_metric(last_info, "oracle_navigation_error", default=0.0),

        "num_steps": float(step_idx + 1),
        "stop_count": float(stop_count),

        "avg_value_pred": float(statistics.mean(value_preds)) if len(value_preds) > 0 else 0.0,
        "avg_reward_pred": float(statistics.mean(reward_preds)) if len(reward_preds) > 0 else 0.0,

        "final_num_nodes": float(final_summary["num_nodes"]),
        "final_num_edges": float(final_summary["num_edges"]),
        "final_done": 1.0 if done else 0.0,
    }

    return metrics


# =========================================================
# 4. Multi-Episode Evaluation
# =========================================================

def evaluate_real_habitat(cfg: EvalAgentRealConfig) -> Dict[str, float]:
    """
    跑多个真实 Habitat episode，并汇总平均指标。
    """
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    env = habitat.gym.make_gym_from_config(
        habitat.get_config(cfg.habitat_config_path)
    )

    wrapper = _build_wrapper(env)
    builder = _build_input_builder(cfg)
    model = _build_model(cfg, device)

    if cfg.verbose:
        print("=" * 90)
        print("Starting REAL Habitat evaluation...")
        print(f"Config path:          {cfg.habitat_config_path}")
        print(f"Device:               {device}")
        print(f"Num episodes:         {cfg.num_episodes}")
        print(f"Max steps/episode:    {cfg.max_steps_per_episode}")
        print(f"Checkpoint:           {cfg.checkpoint_path}")
        print(f"Stop override:        {cfg.replace_early_stop_with_forward}")
        print(f"Stop override steps:  {cfg.forbid_stop_for_first_n_steps}")
        print("=" * 90)

    all_episode_metrics: List[Dict[str, float]] = []

    try:
        for ep in range(cfg.num_episodes):
            if cfg.verbose:
                print(f"\n--- Episode {ep+1}/{cfg.num_episodes} ---")

            ep_metrics = evaluate_one_episode(
                env=env,
                wrapper=wrapper,
                builder=builder,
                model=model,
                cfg=cfg,
                device=device,
                episode_index=ep,
            )

            all_episode_metrics.append(ep_metrics)

            if cfg.verbose:
                print(
                    f"[Episode {ep+1:02d} Summary] "
                    f"success={ep_metrics['success']:.4f} | "
                    f"spl={ep_metrics['spl']:.4f} | "
                    f"dist={ep_metrics['distance_to_goal']:.4f} | "
                    f"steps={ep_metrics['num_steps']:.0f} | "
                    f"nodes={ep_metrics['final_num_nodes']:.0f} | "
                    f"edges={ep_metrics['final_num_edges']:.0f}"
                )

    finally:
        env.close()

    # 汇总均值
    keys = all_episode_metrics[0].keys() if len(all_episode_metrics) > 0 else []
    summary = {}
    for key in keys:
        vals = [m[key] for m in all_episode_metrics]
        summary[f"mean_{key}"] = float(statistics.mean(vals))

    if cfg.verbose:
        print("\n" + "=" * 90)
        print("FINAL REAL HABITAT EVAL SUMMARY")
        for k, v in summary.items():
            print(f"{k}: {v:.6f}")
        print("=" * 90)

    return summary


# =========================================================
# 5. Smoke Test / Script Entry
# =========================================================

def _smoke_test_eval_agent_real():
    """
    一个最小可运行的真实环境评估 smoke test。

    注意：
    - 这里需要你把 habitat_config_path 改成真实可用配置
    - 默认只跑 1 个 episode，最多 8 步
    - 并可选在前 3 步禁止 stop，避免未训练模型秒停
    """
    cfg = EvalAgentRealConfig(
        habitat_config_path="configs/vln_ce_r2r.yaml",  # <- 改成你的真实配置路径
        device="cuda" if torch.cuda.is_available() else "cpu",
        seed=2026,

        vocab_size=500,
        max_text_len=24,
        vis_dim=96,
        action_dim=4,

        max_nodes=32,
        merge_distance_thresh=0.5,
        connect_distance_thresh=1.5,

        num_episodes=1,
        max_steps_per_episode=8,

        deterministic_state=True,
        deterministic_wm=True,
        action_temperature=1.0,
        sample_actions=False,
        gumbel_hard=False,

        forbid_stop_for_first_n_steps=3,
        replace_early_stop_with_forward=True,

        checkpoint_path=None,
        verbose=True,
    )

    summary = evaluate_real_habitat(cfg)

    # 基本检查
    required = [
        "mean_success",
        "mean_spl",
        "mean_distance_to_goal",
        "mean_num_steps",
        "mean_final_num_nodes",
        "mean_final_num_edges",
    ]
    for key in required:
        assert key in summary, f"Missing key in summary: {key}"
        assert isinstance(summary[key], float), f"Summary value must be float: {key}"

    print("✅ eval_agent_real.py smoke test passed.")


if __name__ == "__main__":
    _smoke_test_eval_agent_real()