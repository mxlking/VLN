# scripts/train_online_imitation_real.py

from dataclasses import dataclass
from typing import Optional, Any

import sys
import os
# 获取当前脚本所在目录的上一级目录（即 SOTA_VLN_CoreV2），并加入 sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import habitat_extensions.measures
import habitat_extensions.maps
import torch
import torch.nn.functional as F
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
from src.models.encoders.vision_dinov2_hf import build_hf_dinov2_backbone

from utils.pretty_logger import PrettyLogger

from scripts.train_imitation import (
    TrainImitationConfig,
    build_default_model_config,
)
from src.models.policy.main_transformer import MainTransformerAgent

from torch.nn.parameter import UninitializedParameter

# =========================================================
# 1. Config
# =========================================================

@dataclass
class TrainOnlineImitationRealConfig:
    habitat_config_path: str = "configs/vln_ce_r2r.yaml"

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42

    # encoders
    dinov2_model_name: str = "facebook/dinov2-base"
    dinov2_use_fp16: bool = True
    dinov2_freeze: bool = True

    text_model_name: str = "answerdotai/ModernBERT-base"
    text_max_length: int = 64
    text_freeze_backbone: bool = True
    text_use_fp16: bool = True

    # model alignment
    vocab_size: int = 500
    max_text_len_hash: int = 24
    vis_dim: int = 96
    action_dim: int = 4
    max_nodes: int = 32

    # graph
    merge_distance_thresh: float = 0.5
    connect_distance_thresh: float = 1.5

    # training
    num_steps: int = 2000
    lr: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    log_every: int = 10
    save_every: int = 200

    # runtime
    use_amp: bool = False   # 先关掉，先稳
    reset_on_done: bool = True

    # checkpoint
    checkpoint_path: Optional[str] = None
    save_dir: str = "checkpoints/online_imitation_real"
    ckpt_name: str = "latest_online_imitation_real.pt"

    verbose: bool = True


# =========================================================
# 2. Utils
# =========================================================

def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_env_and_wrapper(cfg: TrainOnlineImitationRealConfig) -> HabitatVLNWrapper:
    config = habitat.get_config(cfg.habitat_config_path)
    env = habitat.gym.make_gym_from_config(config)

    wrapper = HabitatVLNWrapper(
        env,
        HabitatVLNWrapperConfig(
            use_precomputed_vis_feat=False,
            require_teacher_action=False,

            # 打开 shortest-path teacher
            use_shortest_path_teacher=True,
            teacher_goal_radius_override=None,
            teacher_return_one_hot=False,
            teacher_stop_on_error=True,
        )
    )
    return wrapper


def build_builder(cfg: TrainOnlineImitationRealConfig, device: torch.device) -> ModelInputBuilder:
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

            use_rgbd_fallback=False,
            fallback_vis_dim=cfg.vis_dim,

            # vision
            use_vision_encoder=True,
            vision_output_dim=cfg.vis_dim,
            vision_backend="external_dinov2",
            vision_image_size=224,
            vision_use_depth=True,
            vision_freeze_backbone=True,
            vision_append_depth_stats=True,

            # text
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


def build_agent(cfg: TrainOnlineImitationRealConfig, device: torch.device) -> MainTransformerAgent:
    train_cfg = TrainImitationConfig(
        device=str(device),
        batch_size=1,
        text_len=cfg.text_max_length,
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
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        agent.load_state_dict(state_dict, strict=False)
        if cfg.verbose:
            print(f"Loaded checkpoint from: {cfg.checkpoint_path}")

    return agent


def save_checkpoint(
    agent: MainTransformerAgent,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: TrainOnlineImitationRealConfig,
) -> str:
    os.makedirs(cfg.save_dir, exist_ok=True)
    path = os.path.join(cfg.save_dir, cfg.ckpt_name)
    torch.save(
        {
            "step": step,
            "model_state_dict": agent.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg.__dict__,
        },
        path,
    )
    return path


# =========================================================
# 3. Training
# =========================================================
import torch
import torch.nn.functional as F
from torch.nn.parameter import UninitializedParameter

# 注意：请确保文件顶部有你原来的所有 import 语句，这里只展示你发给我的函数体

def train_online_imitation_real(cfg: TrainOnlineImitationRealConfig) -> None:
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    wrapper = build_env_and_wrapper(cfg)
    builder = build_builder(cfg, device)
    agent = build_agent(cfg, device)

    # ================= [日志修改处 1] =================
    # 原代码: pretty = PrettyLogger(print_every_steps=50, max_episode_steps_to_print=100)
    # 修改为: 放大汇报间隔，把长长的轨迹表截断为只显示前10步，避免严重刷屏
    pretty = PrettyLogger(print_every_steps=200, max_episode_steps_to_print=10)
    # =================================================

    # =====================================================
    # Warmup forward: 初始化所有 LazyLinear / LazyModule
    # Why:
    # - external_text_proj / external vision proj 等使用了 LazyLinear
    # - 在第一次 forward 前，这些参数是 UninitializedParameter
    # - 如果此时统计 num_params / 创建 optimizer，容易报错或行为不稳定
    # =====================================================
    wrapped = wrapper.reset()
    builder.reset(num_envs=1)

    with torch.no_grad():
        warmup_inputs = builder.build_from_single(
            normalized_item=wrapped,
            done=False,
            device=device,
        )

        _ = agent(
            input_ids=warmup_inputs["input_ids"],
            attention_mask=warmup_inputs["attention_mask"],

            # 新文本路径（ModernBERT）
            text_embeds=warmup_inputs.get("text_embeds", None),
            text_attention_mask=warmup_inputs.get("text_attention_mask", None),

            # 视觉 / 图
            vis_feat=warmup_inputs["vis_feat"],
            pose_feat=warmup_inputs["pose_feat"],
            graph_adj=warmup_inputs["graph_adj"],

            # 只做最小可运行 forward，用于 materialize Lazy 参数
            action_emb_seq=None,
            num_future_steps=1,
            deterministic_state=True,
            deterministic_wm=True,
            action_temperature=1.0,
            sample_actions=False,
            gumbel_hard=False,
        )

    # # 现在 Lazy 层已经初始化完，再切回 train
    # agent.train()
    
    agent.train()

    for p in agent.parameters():
        p.requires_grad = False

    trainable_prefixes = [
        "external_text_proj",
        "node_encoder",
        "action_head",
    ]

    for name, p in agent.named_parameters():
        if any(name.startswith(prefix) for prefix in trainable_prefixes):
            p.requires_grad = True

    optimizer = torch.optim.AdamW(
        [p for p in agent.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.use_amp and device.type == "cuda"))

    if cfg.verbose:
        num_params = 0
        for p in agent.parameters():
            if not p.requires_grad:
                continue
            if isinstance(p, UninitializedParameter):
                continue
            num_params += p.numel()
        print("=" * 100)
        print("Starting ONLINE imitation training...")
        print(f"Device:             {device}")
        print(f"Trainable params:   {num_params:,}")
        print(f"Num steps:          {cfg.num_steps}")
        print(f"Learning rate:      {cfg.lr}")
        print(f"DINOv2:             {cfg.dinov2_model_name}")
        print(f"ModernBERT:         {cfg.text_model_name}")
        print("=" * 100)

    # 3) reset again for real training
    wrapped = wrapper.reset()
    builder.reset(num_envs=1)
    episode_idx = 0
    episode_step = 0
    pretty.on_episode_start(wrapped_reset=wrapped, episode_index=episode_idx)
    try:
        for step in range(1, cfg.num_steps + 1):
            episode_step += 1

            # 若 done，开新 episode
            if bool(wrapped["done"]):
                if cfg.reset_on_done:
                    builder.reset(num_envs=1)
                    wrapped = wrapper.reset()
                    episode_idx += 1
                    episode_step = 1
                else:
                    raise RuntimeError("Encountered done=True but reset_on_done=False")

            # 必须有 teacher
            teacher_action = wrapped.get("teacher_action", None)
            if teacher_action is None:
                raise RuntimeError("teacher_action is None; cannot run online imitation training.")

            # 1) build model inputs
            model_inputs = builder.build_from_single(
                normalized_item=wrapped,
                done=False,
                device=device,
            )

            # 2) forward + CE loss
            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(cfg.use_amp and device.type == "cuda")):
                outputs = agent(
                    input_ids=model_inputs["input_ids"],
                    attention_mask=model_inputs["attention_mask"],

                    # 新文本路径
                    text_embeds=model_inputs.get("text_embeds", None),
                    text_attention_mask=model_inputs.get("text_attention_mask", None),

                    vis_feat=model_inputs["vis_feat"],
                    pose_feat=model_inputs["pose_feat"],
                    graph_adj=model_inputs["graph_adj"],

                    action_emb_seq=None,
                    num_future_steps=1,
                    deterministic_state=False,   # 先稳住
                    deterministic_wm=False,      # 先稳住
                    action_temperature=1.0,
                    sample_actions=True,       # 关键：训练时先别采样
                    gumbel_hard=False,
                )

                action_logits = outputs["action_logits"]  # 你当前是 [B, A]
                if action_logits.dim() != 2:
                    raise RuntimeError(f"Expected action_logits [B,A], got {tuple(action_logits.shape)}")

                target = torch.tensor([int(teacher_action)], dtype=torch.long, device=device)
                imitation_loss = F.cross_entropy(action_logits, target)

            if scaler.is_enabled():
                scaler.scale(imitation_loss).backward()
                if cfg.grad_clip_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                imitation_loss.backward()
                if cfg.grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.grad_clip_norm)
                optimizer.step()

            # 3) 训练时环境执行 teacher action（最稳的 teacher forcing）
            wrapped = wrapper.step(int(teacher_action))

            # 4) logging
            with torch.no_grad():
                pred_action = int(outputs["action_index"][0].item())
                acc = 1.0 if pred_action == int(teacher_action) else 0.0
                value_pred = float(outputs["value_pred"][0].item())
                reward_pred = float(outputs["reward_pred_seq"][0, 0].item())

            if cfg.verbose and (step % cfg.log_every == 0 or step == 1):
                graph_summary = builder.get_graph_summaries()[0]
                print(
                    f"[Step {step:05d}/{cfg.num_steps:05d}] "
                    f"ep={episode_idx:03d}:{episode_step:03d} | "
                    f"loss={float(imitation_loss.item()):.6f} | "
                    f"acc={acc:.1f} | "
                    f"pred={pred_action} | "
                    f"teacher={int(teacher_action)} | "
                    f"value={value_pred:.4f} | "
                    f"pred_rew={reward_pred:.4f} | "
                    f"nodes={graph_summary['num_nodes']} | "
                    f"edges={graph_summary['num_edges']}"
                )
            
            # 5) checkpoint
            if step % cfg.save_every == 0 or step == cfg.num_steps:
                path = save_checkpoint(agent, optimizer, step, cfg)
                if cfg.verbose:
                    print(f"Checkpoint saved to: {path}")
            
            metrics = wrapped["raw_info"]
            
            pretty.on_step(
                global_step=step,
                wrapped=wrapped,
                pred_action=int(pred_action),
                loss=float(imitation_loss.item()),
                done=wrapped["done"],
                metrics=metrics,
            )

            if bool(wrapped["done"]):
                pretty.on_episode_end(final_metrics=dict(metrics) if metrics is not None else None)
                
                # ================= [日志修改处 2] =================
                # 新增：在一个任务跑完时，打印最后一步决策的 Entropy，用来监控是否模式崩溃
                with torch.no_grad():
                    # 计算动作的概率和对数概率
                    probs = F.softmax(action_logits, dim=-1)
                    log_probs = F.log_softmax(action_logits, dim=-1)
                    # 计算信息熵: -sum(p * log(p))
                    entropy = -(probs * log_probs).sum(dim=-1).mean().item()
                    
                    print(f"\n🧠 [决策健康度诊断] EP={episode_idx:03d} 结束")
                    print(f"   ▶ 模型最后一步动作熵 (Entropy): {entropy:.4f}")
                    print(f"   ▶ (提示: 趋近0代表盲目自信/无脑冲；偏高代表特征未对齐/在瞎猜)")
                    print("-" * 92)
                # =================================================

    finally:
        try:
            wrapper.env.close()
        except Exception:
            pass

    if cfg.verbose:
        print("ONLINE imitation training finished.")

# =========================================================
# 4. Entry
# =========================================================

def main():
    cfg = TrainOnlineImitationRealConfig(
        habitat_config_path="configs/vln_ce_r2r.yaml",  # <- 改成你的真实配置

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

        num_steps=1000,     # 先从 1000 步开始
        lr=1e-5,
        weight_decay=1e-4,
        grad_clip_norm=1.0,
        log_every=10,
        save_every=200,

        use_amp=False,      # 先稳
        reset_on_done=True,

        checkpoint_path=None,
        save_dir="checkpoints/online_imitation_real",
        ckpt_name="latest_online_imitation_real.pt",

        verbose=True,
    )

    train_online_imitation_real(cfg)


if __name__ == "__main__":
    main()