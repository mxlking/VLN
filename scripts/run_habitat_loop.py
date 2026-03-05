# scripts/run_habitat_loop.py

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import os
import torch
import habitat
import habitat.gym
import sys
import os
# 获取当前脚本所在目录的上一级目录（即 SOTA_VLN_CoreV2），并加入 sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import habitat_extensions.measures
import habitat_extensions.maps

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

from src.models.encoders.vision_dinov2_hf import build_hf_dinov2_backbone

from scripts.train_imitation import (
    TrainImitationConfig,
    build_default_model_config,
)
from src.models.policy.main_transformer import MainTransformerAgent


# =========================================================
# 1. Config
# =========================================================

@dataclass
class RunHabitatLoopConfig:
    """
    闭环运行配置。
    """
    # -----------------------------
    # Environment
    # -----------------------------
    habitat_config_path: str = "configs/vln_ce_r2r.yaml"

    # -----------------------------
    # Runtime
    # -----------------------------
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42

    # -----------------------------
    # Visual encoder (real DINOv2)
    # -----------------------------
    dinov2_model_name: str = "facebook/dinov2-base"
    dinov2_use_fp16: bool = True
    dinov2_freeze: bool = True

    # -----------------------------
    # Text encoder (ModernBERT)
    # -----------------------------
    text_model_name: str = "answerdotai/ModernBERT-base"
    text_max_length: int = 64
    text_freeze_backbone: bool = True
    text_use_fp16: bool = True

    # -----------------------------
    # Model alignment
    # -----------------------------
    vocab_size: int = 500
    max_text_len_hash: int = 24   # 旧 hash tokenizer 仍保留兼容
    vis_dim: int = 96
    action_dim: int = 4
    max_nodes: int = 32

    # -----------------------------
    # Graph
    # -----------------------------
    merge_distance_thresh: float = 0.5
    connect_distance_thresh: float = 1.5

    # -----------------------------
    # Rollout
    # -----------------------------
    max_steps_per_episode: int = 50
    num_episodes: int = 1

    # "agent" 用模型动作；"teacher" 用 teacher_action
    rollout_mode: str = "agent"

    # 如果 agent 第一时间 stop，可选择前 N 步强制不允许 stop
    forbid_stop_for_first_n_steps: int = 0
    replace_early_stop_with_forward: bool = False

    # Policy sampling
    deterministic_state: bool = True
    deterministic_wm: bool = True
    sample_actions: bool = False
    gumbel_hard: bool = False
    action_temperature: float = 1.0

    # -----------------------------
    # Optional checkpoint
    # -----------------------------
    checkpoint_path: Optional[str] = None

    # -----------------------------
    # Logging
    # -----------------------------
    verbose: bool = True


# =========================================================
# 2. Builders
# =========================================================

def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_env_and_wrapper(cfg: RunHabitatLoopConfig) -> HabitatVLNWrapper:
    """
    创建真实 Habitat env，并包上你已经打通的 wrapper。
    """
    config = habitat.get_config(cfg.habitat_config_path)
    env = habitat.gym.make_gym_from_config(config)

    wrapper = HabitatVLNWrapper(
        env,
        HabitatVLNWrapperConfig(
            use_precomputed_vis_feat=False,
            require_teacher_action=False,

            # 关键：打开 shortest-path teacher
            use_shortest_path_teacher=True,
            teacher_goal_radius_override=None,
            teacher_return_one_hot=False,
            teacher_stop_on_error=True,
        )
    )
    return wrapper


def build_model_input_builder(cfg: RunHabitatLoopConfig, device: torch.device) -> ModelInputBuilder:
    """
    构造 Builder：
    - Vision: 真实 HF DINOv2
    - Text: ModernBERT
    """
    hf_dino = build_hf_dinov2_backbone(
        model_name=cfg.dinov2_model_name,
        device=str(device),
        use_fp16=(cfg.dinov2_use_fp16 and device.type == "cuda"),
        freeze=cfg.dinov2_freeze,
    )

    builder = ModelInputBuilder(
        cfg=ModelInputBuilderConfig(
            vocab_size=cfg.vocab_size,
            pad_token_id=0,
            unk_token_id=1,
            max_text_len=cfg.max_text_len_hash,

            require_vis_feat=False,
            require_pose=True,
            require_teacher_action=False,

            # 保留旧 fallback，但不走它
            use_rgbd_fallback=False,
            fallback_vis_dim=cfg.vis_dim,

            # Vision encoder
            use_vision_encoder=True,
            vision_output_dim=cfg.vis_dim,
            vision_backend="external_dinov2",
            vision_image_size=224,
            vision_use_depth=True,
            vision_freeze_backbone=True,
            vision_append_depth_stats=True,

            # Text encoder
            use_text_encoder=True,
            text_backend="modernbert",
            text_model_name=cfg.text_model_name,
            text_max_length=cfg.text_max_length,
            text_freeze_backbone=cfg.text_freeze_backbone,
            text_use_fp16=(cfg.text_use_fp16 and device.type == "cuda"),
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
        external_vision_model=hf_dino,
        external_text_model=None,
    )

    builder.reset(num_envs=1)
    return builder


def build_agent(cfg: RunHabitatLoopConfig, device: torch.device) -> MainTransformerAgent:
    """
    构造主模型。
    """
    train_cfg = TrainImitationConfig(
        device=str(device),
        batch_size=1,
        text_len=cfg.text_max_length,   # 这里只是 config 对齐参考
        node_len=cfg.max_nodes,
        vocab_size=cfg.vocab_size,
        vis_dim=cfg.vis_dim,
        action_dim=cfg.action_dim,
        synthetic_mode=True,
    )
    model_cfg = build_default_model_config(train_cfg)
    agent = MainTransformerAgent(model_cfg).to(device)

    if cfg.checkpoint_path is not None:
        if not os.path.exists(cfg.checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {cfg.checkpoint_path}")
        ckpt = torch.load(cfg.checkpoint_path, map_location=device)

        if isinstance(ckpt, dict):
            if "model_state_dict" in ckpt:
                state_dict = ckpt["model_state_dict"]
            else:
                state_dict = ckpt
        else:
            state_dict = ckpt

        missing, unexpected = agent.load_state_dict(state_dict, strict=False)
        if cfg.verbose:
            print(f"Loaded checkpoint from: {cfg.checkpoint_path}")
            print(f"Missing keys: {len(missing)} | Unexpected keys: {len(unexpected)}")

    agent.eval()
    return agent


# =========================================================
# 3. Rollout
# =========================================================

def choose_action(
    cfg: RunHabitatLoopConfig,
    model_outputs: Dict[str, torch.Tensor],
    wrapped: Dict[str, Any],
    step_idx: int,
) -> int:
    """
    根据 rollout_mode 决定执行什么动作。
    """
    if cfg.rollout_mode == "teacher":
        teacher_action = wrapped.get("teacher_action", None)
        if teacher_action is None:
            raise RuntimeError("rollout_mode='teacher' but teacher_action is None.")
        action = int(teacher_action)
    elif cfg.rollout_mode == "agent":
        if "sampled_action_index" in model_outputs:
            action = int(model_outputs["sampled_action_index"][0].item())
        else:
            action = int(model_outputs["action_index"][0].item())
    else:
        raise ValueError(f"Unknown rollout_mode: {cfg.rollout_mode}")

    # 可选：防止未训练模型前几步直接 stop
    if (
        cfg.replace_early_stop_with_forward
        and step_idx < cfg.forbid_stop_for_first_n_steps
        and action == 0
    ):
        action = 1  # move_forward

    return action


def extract_metrics(raw_info: Any) -> Dict[str, Any]:
    """
    从 Habitat 的 raw_info / Metrics 提取常用指标。
    """
    out = {
        "distance_to_goal": None,
        "success": None,
        "spl": None,
        "oracle_success": None,
        "oracle_navigation_error": None,
    }

    if raw_info is None:
        return out

    try:
        if hasattr(raw_info, "keys"):
            for k in out.keys():
                if k in raw_info:
                    out[k] = raw_info[k]
            return out
    except Exception:
        pass

    for k in out.keys():
        if hasattr(raw_info, k):
            out[k] = getattr(raw_info, k)

    return out


def run_one_episode(
    cfg: RunHabitatLoopConfig,
    wrapper: HabitatVLNWrapper,
    builder: ModelInputBuilder,
    agent: MainTransformerAgent,
    device: torch.device,
    episode_idx: int,
) -> List[Dict[str, Any]]:
    """
    跑一个 episode，并返回 transition 记录。
    """
    builder.reset(num_envs=1)
    wrapped = wrapper.reset()

    done = False
    step_idx = 0
    transitions: List[Dict[str, Any]] = []

    while (not done) and (step_idx < cfg.max_steps_per_episode):
        step_idx += 1

        # 1) Builder -> model inputs
        model_inputs = builder.build_from_single(
            normalized_item=wrapped,
            done=False,
            device=device,
        )

        # 2) Forward
        with torch.no_grad():
            outputs = agent(
                input_ids=model_inputs["input_ids"],
                attention_mask=model_inputs["attention_mask"],

                # 新路径：ModernBERT
                text_embeds=model_inputs.get("text_embeds", None),
                text_attention_mask=model_inputs.get("text_attention_mask", None),

                # Vision / Graph
                vis_feat=model_inputs["vis_feat"],
                pose_feat=model_inputs["pose_feat"],
                graph_adj=model_inputs["graph_adj"],

                # WM / policy control
                action_emb_seq=None,
                num_future_steps=1,
                deterministic_state=cfg.deterministic_state,
                deterministic_wm=cfg.deterministic_wm,
                action_temperature=cfg.action_temperature,
                sample_actions=cfg.sample_actions,
                gumbel_hard=cfg.gumbel_hard,
            )

        # 3) Choose action
        action = choose_action(
            cfg=cfg,
            model_outputs=outputs,
            wrapped=wrapped,
            step_idx=step_idx - 1,
        )

        teacher_action = wrapped.get("teacher_action", None)

        # 4) Step env
        wrapped_next = wrapper.step(action)
        reward = float(wrapped_next["reward"])
        done = bool(wrapped_next["done"])
        metrics = extract_metrics(wrapped_next.get("raw_info", None))

        # 5) Record transition
        transition = {
            "step": step_idx,
            "action": action,
            "teacher_action": teacher_action,
            "reward": reward,
            "done": done,

            "value_pred": float(outputs["value_pred"][0].item()),
            "reward_pred": float(outputs["reward_pred_seq"][0, 0].item()),

            "distance_to_goal": metrics["distance_to_goal"],
            "success": metrics["success"],
            "spl": metrics["spl"],
            "oracle_success": metrics["oracle_success"],
            "oracle_navigation_error": metrics["oracle_navigation_error"],

            "num_nodes": int(builder.get_graph_summaries()[0]["num_nodes"]),
            "num_edges": int(builder.get_graph_summaries()[0]["num_edges"]),
            "last_node_idx": int(builder.get_graph_summaries()[0]["last_node_idx"]),
        }
        transitions.append(transition)

        if cfg.verbose:
            print(
                f"[Episode {episode_idx+1:02d} | Step {step_idx:03d}] "
                f"act={transition['action']} | "
                f"teacher={transition['teacher_action']} | "
                f"rew={transition['reward']:.4f} | "
                f"value={transition['value_pred']:.4f} | "
                f"pred_rew={transition['reward_pred']:.4f} | "
                f"nodes={transition['num_nodes']} | "
                f"edges={transition['num_edges']} | "
                f"dist={transition['distance_to_goal']} | "
                f"succ={transition['success']} | "
                f"done={transition['done']}"
            )

        wrapped = wrapped_next

    return transitions


def run_habitat_loop(cfg: RunHabitatLoopConfig) -> List[List[Dict[str, Any]]]:
    """
    跑多个 episode。
    """
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    wrapper = build_env_and_wrapper(cfg)
    builder = build_model_input_builder(cfg, device)
    agent = build_agent(cfg, device)

    all_episodes: List[List[Dict[str, Any]]] = []

    try:
        if cfg.verbose:
            print("=" * 100)
            print("Starting Habitat loop...")
            print(f"Device:            {device}")
            print(f"Rollout mode:      {cfg.rollout_mode}")
            print(f"Episodes:          {cfg.num_episodes}")
            print(f"Max steps/ep:      {cfg.max_steps_per_episode}")
            print(f"DINOv2:            {cfg.dinov2_model_name}")
            print(f"ModernBERT:        {cfg.text_model_name}")
            print(f"Checkpoint:        {cfg.checkpoint_path}")
            print("=" * 100)

        for ep in range(cfg.num_episodes):
            if cfg.verbose:
                print(f"\n--- Episode {ep+1}/{cfg.num_episodes} ---")

            traj = run_one_episode(
                cfg=cfg,
                wrapper=wrapper,
                builder=builder,
                agent=agent,
                device=device,
                episode_idx=ep,
            )
            all_episodes.append(traj)

            if len(traj) > 0 and cfg.verbose:
                last = traj[-1]
                print(
                    f"[Episode {ep+1:02d} Summary] "
                    f"steps={len(traj)} | "
                    f"final_dist={last['distance_to_goal']} | "
                    f"final_success={last['success']} | "
                    f"final_spl={last['spl']}"
                )

    finally:
        # 关闭底层 env
        try:
            wrapper.env.close()
        except Exception:
            pass

    return all_episodes


# =========================================================
# 4. Script Entry
# =========================================================

def main():
    cfg = RunHabitatLoopConfig(
        habitat_config_path="configs/vln_ce_r2r.yaml",  # <- 改成你的真实路径
        device="cuda" if torch.cuda.is_available() else "cpu",

        dinov2_model_name="facebook/dinov2-base",
        dinov2_use_fp16=True,
        dinov2_freeze=True,

        text_model_name="answerdotai/ModernBERT-base",
        text_max_length=64,
        text_freeze_backbone=True,
        text_use_fp16=True,

        vis_dim=96,
        action_dim=4,
        max_nodes=32,

        merge_distance_thresh=0.5,
        connect_distance_thresh=1.5,

        num_episodes=1,
        max_steps_per_episode=30,

        rollout_mode="agent",  # 你也可以先改成 "teacher" 做最稳闭环
        forbid_stop_for_first_n_steps=3,
        replace_early_stop_with_forward=True,

        deterministic_state=True,
        deterministic_wm=True,
        sample_actions=False,
        gumbel_hard=False,
        action_temperature=1.0,

        checkpoint_path=None,  # 或填你训练好的 ckpt
        verbose=True,
    )

    all_episodes = run_habitat_loop(cfg)

    print("\nDone. Episode lengths:", [len(ep) for ep in all_episodes])


if __name__ == "__main__":
    main()