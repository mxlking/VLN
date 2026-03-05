# scripts/train_imitation.py

"""
Imitation warmup training script for the Graph-Structured Dreamer-Style VLN Agent.

Why this script exists:
- 你的主模型非常强，但也非常复杂。
- 直接 joint train（world model + actor + critic）很容易在早期不稳定。
- 所以第一阶段先做 imitation warmup，让 actor 学会“基本会走”。

This script is designed to be:
1) Fully runnable out of the box (with synthetic batches)
2) Easy to replace with real Habitat batches later
3) Cleanly separated from environment-specific code
"""

from dataclasses import dataclass
from typing import Dict, Optional, Iterator
import math
import os
import random

import torch
import torch.nn as nn
import torch.optim as optim

from src.models.policy.main_transformer import (
    MainTransformerAgent,
    MainTransformerConfig,
)
from src.models.policy.language_encoder import LanguageEncoderConfig
from src.models.policy.node_encoder import GraphNodeEncoderConfig
from src.models.policy.topology_transformer import TopologyTransformerConfig
from src.models.policy.state_representation import StateRepresentationConfig
from src.models.policy.action_head import ActionHeadConfig
from src.models.policy.transformer_world_model import TransformerWorldModelConfig
from src.models.policy.reward_head import RewardHeadConfig
from src.models.policy.critic_head import CriticHeadConfig
from src.models.policy.losses.imitation_loss import (
    compute_imitation_loss,
    ImitationLossConfig,
)
from src.models.policy.losses.total_loss import (
    aggregate_total_loss,
    TotalLossConfig,
)


# =========================================================
# 1. Configs
# =========================================================

@dataclass
class TrainImitationConfig:
    """
    训练脚本配置。

    注意：
    这是“脚本级配置”，不是模型配置。
    模型结构配置由 MainTransformerConfig 管理。
    """
    # -----------------------------
    # Runtime
    # -----------------------------
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    use_amp: bool = True  # mixed precision（如果是 GPU）
    grad_clip_norm: float = 1.0

    # -----------------------------
    # Optimization
    # -----------------------------
    lr: float = 1e-4
    weight_decay: float = 1e-4
    num_steps: int = 20
    log_every: int = 1
    save_every: int = 10

    # -----------------------------
    # Batch / synthetic debug
    # -----------------------------
    batch_size: int = 4
    text_len: int = 8
    node_len: int = 6

    # 这些维度要和 model config 对齐
    vocab_size: int = 1000
    vis_dim: int = 96
    action_dim: int = 4

    # -----------------------------
    # Checkpoint
    # -----------------------------
    save_dir: str = "checkpoints/imitation_warmup"
    ckpt_name: str = "latest_imitation.pt"

    # -----------------------------
    # Synthetic mode
    # -----------------------------
    synthetic_mode: bool = True
    # True:
    #   使用伪造 batch，保证你现在就能直接跑通脚本
    # False:
    #   需要你自己传入真实 batch provider（后续接 Habitat）


# =========================================================
# 2. Utilities
# =========================================================

def set_seed(seed: int) -> None:
    """
    固定随机种子，减少调试时的不确定性。
    """
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    """
    确保目录存在。
    """
    os.makedirs(path, exist_ok=True)


def count_trainable_parameters(model: nn.Module) -> int:
    """
    统计可训练参数量。
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =========================================================
# 3. Build Model Config
# =========================================================

def build_default_model_config(train_cfg: TrainImitationConfig) -> MainTransformerConfig:
    """
    构造一个与你当前已实现模块一致的默认主模型配置。

    这是一个“能跑通 warmup”的强基线配置，不追求一次性最大化规模。
    """
    hidden_dim = 128
    state_dim = 128
    latent_dim = 64
    action_emb_dim = 48

    model_cfg = MainTransformerConfig(
        language=LanguageEncoderConfig(
            vocab_size=train_cfg.vocab_size,
            hidden_dim=hidden_dim,
            max_len=max(train_cfg.text_len, 16),
            num_layers=2,
            num_heads=8,
            mlp_ratio=4.0,
            dropout=0.1,
            pad_token_id=0,
            use_token_type=False,
        ),
        node=GraphNodeEncoderConfig(
            vis_dim=train_cfg.vis_dim,
            pose_dim=3,
            hidden_dim=hidden_dim,
            dropout=0.1,
            use_pose_norm=True,
        ),
        topology=TopologyTransformerConfig(
            hidden_dim=hidden_dim,
            num_heads=8,
            mlp_ratio=4.0,
            dropout=0.1,
            num_layers=2,
            use_causal_mask=False,
        ),
        state_repr=StateRepresentationConfig(
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            state_dim=state_dim,
            dropout=0.1,
            min_logvar=-6.0,
            max_logvar=2.0,
            use_layer_norm=True,
            fusion_type="concat",
        ),
        action=ActionHeadConfig(
            state_dim=state_dim,
            action_dim=train_cfg.action_dim,
            action_emb_dim=action_emb_dim,
            hidden_dim=96,
            dropout=0.1,
            gumbel_temperature=1.0,
            min_temperature=0.1,
            use_layer_norm=True,
        ),
        world_model=TransformerWorldModelConfig(
            state_dim=state_dim,
            action_emb_dim=action_emb_dim,
            latent_dim=latent_dim,
            model_dim=hidden_dim,
            num_heads=8,
            num_layers=2,
            mlp_ratio=4.0,
            dropout=0.1,
            max_future_steps=8,
            min_logvar=-6.0,
            max_logvar=2.0,
            use_layer_norm=True,
            use_causal_mask=False,
        ),
        reward=RewardHeadConfig(
            state_dim=state_dim,
            hidden_dim=96,
            dropout=0.1,
            use_layer_norm=True,
            output_scale=1.0,
        ),
        critic=CriticHeadConfig(
            state_dim=state_dim,
            hidden_dim=96,
            dropout=0.1,
            use_layer_norm=True,
            output_scale=1.0,
        ),
        default_num_future_steps=1,
        use_last_node_as_current=True,
    )
    return model_cfg


# =========================================================
# 4. Synthetic Batch Provider
# =========================================================

def build_synthetic_batch(
    cfg: TrainImitationConfig,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """
    构造一个与主模型接口完全兼容的伪造 batch。

    为什么要有这个：
    - 你现在还没把 Habitat 的 batch pipeline 全接好
    - 但训练脚本必须现在就能跑
    - 所以用 synthetic batch 验证：
        model forward
        imitation loss
        optimizer
        backward
      整条链都没问题

    后续接入真实 Habitat 时，只要保证返回同名字段即可。
    """
    B = cfg.batch_size
    L = cfg.text_len
    T = cfg.node_len
    S = L + T

    # -----------------------------
    # input_ids / attention_mask
    # -----------------------------
    # 构造随机 token，并确保一部分 padding 出现
    input_ids = torch.randint(
        low=1, high=cfg.vocab_size, size=(B, L), device=device
    )
    attention_mask = torch.ones(B, L, dtype=torch.long, device=device)

    # 随机把后半部分置成 padding，模拟变长文本
    for b in range(B):
        valid_len = random.randint(max(1, L // 2), L)
        if valid_len < L:
            input_ids[b, valid_len:] = 0
            attention_mask[b, valid_len:] = 0

    # -----------------------------
    # visual features
    # -----------------------------
    vis_feat = torch.randn(B, T, cfg.vis_dim, device=device)

    # -----------------------------
    # pose features: (x, y, theta)
    # -----------------------------
    xy = torch.randn(B, T, 2, device=device) * 2.0
    theta = (torch.rand(B, T, 1, device=device) * 2.0 - 1.0) * math.pi
    pose_feat = torch.cat([xy, theta], dim=-1)  # [B, T, 3]

    # -----------------------------
    # graph adjacency: full visible by default
    # 你后面接真实 graph 时，这里换成真实拓扑图即可
    # -----------------------------
    graph_adj = torch.ones(B, S, S, dtype=torch.long, device=device)

    # 为了更接近真实情况，随机掐掉一些 node-node 边（不影响 text 部分）
    for b in range(B):
        for i in range(L, S):
            for j in range(L, S):
                if i != j and random.random() < 0.15:
                    graph_adj[b, i, j] = 0

        # 自连接最好保留
        for i in range(S):
            graph_adj[b, i, i] = 1

    # -----------------------------
    # teacher actions
    # imitation warmup 的监督目标
    # -----------------------------
    teacher_actions = torch.randint(
        low=0, high=cfg.action_dim, size=(B,), device=device
    )

    return {
        "input_ids": input_ids,              # [B, L]
        "attention_mask": attention_mask,    # [B, L]
        "vis_feat": vis_feat,                # [B, T, vis_dim]
        "pose_feat": pose_feat,              # [B, T, 3]
        "graph_adj": graph_adj,              # [B, S, S]
        "teacher_actions": teacher_actions,  # [B]
    }


# =========================================================
# 5. Real Batch Provider Interface (placeholder but usable)
# =========================================================

class BatchProvider:
    """
    一个极简 batch provider 接口。

    你后面接 Habitat 时，只要让真实 provider 实现：
        next_batch() -> Dict[str, Tensor]

    返回字段与 build_synthetic_batch 一致即可。

    Why use an interface:
    - 训练主循环不应该写死在 Habitat API 上
    - 这样 synthetic / real 数据源可以无缝切换
    """
    def next_batch(self) -> Dict[str, torch.Tensor]:
        raise NotImplementedError


class SyntheticBatchProvider(BatchProvider):
    """
    synthetic batch provider：当前默认直接可用。
    """
    def __init__(self, cfg: TrainImitationConfig, device: torch.device):
        self.cfg = cfg
        self.device = device

    def next_batch(self) -> Dict[str, torch.Tensor]:
        return build_synthetic_batch(self.cfg, self.device)


# =========================================================
# 6. Training Step
# =========================================================

def train_one_step(
    model: MainTransformerAgent,
    optimizer: optim.Optimizer,
    batch: Dict[str, torch.Tensor],
    imitation_cfg: ImitationLossConfig,
    total_loss_cfg: TotalLossConfig,
    scaler: Optional[torch.cuda.amp.GradScaler],
    train_cfg: TrainImitationConfig,
) -> Dict[str, float]:
    """
    执行一步 imitation warmup 训练。

    关键点：
    - 这里只用 imitation loss 做主监督
    - 不启用 world model / actor-critic 联合损失
    - 但仍然走完整主模型 forward，这样可以尽早暴露结构问题

    为什么仍然走完整 forward：
    - 你要尽早验证整个主模型链条没有 shape bug
    - 只是总损失里当前只激活 imitation 分支
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)

    use_amp = train_cfg.use_amp and torch.cuda.is_available()

    with torch.cuda.amp.autocast(enabled=use_amp):
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            vis_feat=batch["vis_feat"],
            pose_feat=batch["pose_feat"],
            graph_adj=batch["graph_adj"],
            action_emb_seq=None,
            num_future_steps=1,
            # warmup 阶段不需要让采样太随机，尽量稳
            deterministic_state=False,
            deterministic_wm=False,
            action_temperature=1.0,
            sample_actions=False,
            gumbel_hard=False,
        )

        # -------------------------------------------------
        # imitation loss
        # 用当前单步 actor 的 action_logits 监督 teacher action
        # -------------------------------------------------
        imitation_out = compute_imitation_loss(
            action_logits=outputs["action_logits"],          # [B, A]
            target_actions=batch["teacher_actions"],         # [B]
            cfg=imitation_cfg,
        )

        # -------------------------------------------------
        # 聚合总损失
        # 当前 warmup 阶段：
        # - wm / actor / value 权重设为 0
        # - imitation 权重设为 1（或你想要的值）
        # -------------------------------------------------
        dummy_zero = outputs["action_logits"].mean() * 0.0

        wm_loss_dict = {
            "total_wm_loss": dummy_zero,
            "kl_loss": dummy_zero,
            "state_loss": dummy_zero,
        }
        actor_loss_dict = {
            "total_actor_loss": dummy_zero,
            "pg_loss": dummy_zero,
            "entropy_loss": dummy_zero,
        }
        value_loss_dict = {
            "value_loss": dummy_zero,
        }

        total_out = aggregate_total_loss(
            wm_loss_dict=wm_loss_dict,
            actor_loss_dict=actor_loss_dict,
            value_loss_dict=value_loss_dict,
            imitation_loss=imitation_out["imitation_loss"],
            cfg=total_loss_cfg,
        )

        total_loss = total_out["total_loss"]

    # backward
    if scaler is not None and use_amp:
        scaler.scale(total_loss).backward()
        # 先 unscale 再 clip，避免 AMP 下梯度裁剪失效
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=train_cfg.grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=train_cfg.grad_clip_norm)
        optimizer.step()

    # 记录日志
    log_dict = {
        "total_loss": float(total_out["total_loss"].detach().item()),
        "imitation_loss": float(imitation_out["imitation_loss"].detach().item()),
        "imitation_acc": float(imitation_out["accuracy"].detach().item()),
        "action_logit_mean": float(outputs["action_logits"].detach().mean().item()),
        "state_t_std": float(outputs["state_t"].detach().std().item()),
    }

    return log_dict


# =========================================================
# 7. Main Train Loop
# =========================================================

def run_train_imitation(
    train_cfg: TrainImitationConfig,
    batch_provider: Optional[BatchProvider] = None,
) -> MainTransformerAgent:
    """
    imitation warmup 主训练循环。

    Returns:
        训练后的模型（方便你在交互环境里继续用）
    """
    set_seed(train_cfg.seed)

    device = torch.device(train_cfg.device)

    # -----------------------------
    # build model
    # -----------------------------
    model_cfg = build_default_model_config(train_cfg)
    model = MainTransformerAgent(model_cfg).to(device)

    # -----------------------------
    # optimizer
    # -----------------------------
    optimizer = optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )

    # AMP scaler
    scaler = torch.cuda.amp.GradScaler(enabled=(train_cfg.use_amp and torch.cuda.is_available()))

    # -----------------------------
    # loss configs
    # -----------------------------
    imitation_cfg = ImitationLossConfig(
        ignore_index=-100,
        label_smoothing=0.0,
        reduction="mean",
        compute_accuracy=True,
    )

    total_loss_cfg = TotalLossConfig(
        wm_weight=0.0,
        actor_weight=0.0,
        value_weight=0.0,
        imitation_weight=1.0,
        include_imitation=True,
    )

    # -----------------------------
    # batch provider
    # -----------------------------
    if batch_provider is None:
        if not train_cfg.synthetic_mode:
            raise ValueError(
                "synthetic_mode=False but no real batch_provider was provided."
            )
        batch_provider = SyntheticBatchProvider(train_cfg, device)

    # -----------------------------
    # logging
    # -----------------------------
    ensure_dir(train_cfg.save_dir)

    print("=" * 80)
    print("Starting imitation warmup training...")
    print(f"Device:              {device}")
    print(f"Synthetic mode:      {train_cfg.synthetic_mode}")
    print(f"Trainable params:    {count_trainable_parameters(model):,}")
    print(f"Num steps:           {train_cfg.num_steps}")
    print(f"Learning rate:       {train_cfg.lr}")
    print("=" * 80)

    # -----------------------------
    # train loop
    # -----------------------------
    for step in range(1, train_cfg.num_steps + 1):
        batch = batch_provider.next_batch()

        log_dict = train_one_step(
            model=model,
            optimizer=optimizer,
            batch=batch,
            imitation_cfg=imitation_cfg,
            total_loss_cfg=total_loss_cfg,
            scaler=scaler,
            train_cfg=train_cfg,
        )

        if step % train_cfg.log_every == 0:
            print(
                f"[Step {step:04d}/{train_cfg.num_steps:04d}] "
                f"total={log_dict['total_loss']:.6f} | "
                f"imitation={log_dict['imitation_loss']:.6f} | "
                f"acc={log_dict['imitation_acc']:.4f} | "
                f"logit_mean={log_dict['action_logit_mean']:.4f} | "
                f"state_std={log_dict['state_t_std']:.4f}"
            )

        if step % train_cfg.save_every == 0 or step == train_cfg.num_steps:
            ckpt_path = os.path.join(train_cfg.save_dir, train_cfg.ckpt_name)
            torch.save(
                {
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_cfg": train_cfg.__dict__,
                },
                ckpt_path,
            )
            print(f"Checkpoint saved to: {ckpt_path}")

    print("Imitation warmup training finished.")
    return model


# =========================================================
# 8. Smoke Test / Script Entry
# =========================================================

def _smoke_test_train_imitation():
    """
    脚本级烟雾测试。

    为什么这个测试有意义：
    - 它不是只测某个函数 shape
    - 而是验证完整训练脚本：
        build model
        build batch
        forward
        loss
        backward
        optimizer step
      是否能真正跑起来
    """
    print("Running smoke test for train_imitation.py ...")

    cfg = TrainImitationConfig(
        device="cuda" if torch.cuda.is_available() else "cpu",
        seed=123,
        use_amp=True,
        grad_clip_norm=1.0,
        lr=1e-4,
        weight_decay=1e-4,
        num_steps=3,           # 烟雾测试只跑 3 步
        log_every=1,
        save_every=3,
        batch_size=2,
        text_len=6,
        node_len=5,
        vocab_size=500,
        vis_dim=64,
        action_dim=4,
        save_dir="checkpoints/imitation_warmup_smoke",
        ckpt_name="smoke_latest.pt",
        synthetic_mode=True,
    )

    model = run_train_imitation(cfg)

    # 基本检查：模型确实是主模型实例
    assert isinstance(model, MainTransformerAgent), "Returned object is not MainTransformerAgent."

    # 检查 checkpoint 是否存在
    ckpt_path = os.path.join(cfg.save_dir, cfg.ckpt_name)
    assert os.path.exists(ckpt_path), f"Checkpoint not found at {ckpt_path}"

    print("✅ train_imitation.py smoke test passed.")


if __name__ == "__main__":
    _smoke_test_train_imitation()