# scripts/train_joint.py

"""
Joint training script for the Graph-Structured Dreamer-Style VLN Agent.

This script performs:
1) Main model forward
2) Latent imagination rollout
3) Return computation
4) World model loss
5) Actor loss
6) Value loss
7) Total loss aggregation
8) Optimizer update

Important:
- This is a fully runnable joint-training skeleton.
- Since the real Habitat future-target pipeline is not yet connected,
  we currently use a synthetic proxy target for world model supervision.
- The training loop structure is the important part here; later you can
  replace only the target-building function with real future encodings.
"""

from dataclasses import dataclass
from typing import Dict, Optional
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
from src.models.policy.imagination import (
    LatentImagination,
    ImaginationConfig,
)
from src.models.policy.returns import (
    compute_return_targets,
    ReturnConfig,
)
from src.models.policy.losses.world_model_loss import (
    compute_world_model_loss,
    WorldModelLossConfig,
)
from src.models.policy.losses.actor_loss import (
    compute_actor_loss,
    ActorLossConfig,
)
from src.models.policy.losses.value_loss import (
    compute_value_loss,
    ValueLossConfig,
)
from src.models.policy.losses.total_loss import (
    aggregate_total_loss,
    TotalLossConfig,
)
from src.models.policy.losses.imitation_loss import (
    compute_imitation_loss,
    ImitationLossConfig,
)

# 复用 imitation 脚本里的默认模型配置和 batch provider 思路
from scripts.train_imitation import (
    TrainImitationConfig,
    build_default_model_config,
    set_seed,
    ensure_dir,
    count_trainable_parameters,
    BatchProvider,
    SyntheticBatchProvider,
)


# =========================================================
# 1. Config
# =========================================================

@dataclass
class TrainJointConfig:
    """
    联合训练脚本配置。

    注意：
    这里是 joint training 的脚本级配置，
    和 imitation warmup 的关注点不同。
    """
    # -----------------------------
    # Runtime
    # -----------------------------
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 123
    use_amp: bool = True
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
    # Batch / synthetic
    # -----------------------------
    batch_size: int = 4
    text_len: int = 8
    node_len: int = 6
    vocab_size: int = 1000
    vis_dim: int = 96
    action_dim: int = 4
    synthetic_mode: bool = True

    # -----------------------------
    # Imagination
    # -----------------------------
    rollout_horizon: int = 3
    use_gumbel_action: bool = True
    detach_between_steps: bool = False

    # -----------------------------
    # Joint objective knobs
    # -----------------------------
    use_imitation_regularization: bool = True
    imitation_weight: float = 0.2   # joint 阶段通常小于 warmup

    # -----------------------------
    # Checkpoint
    # -----------------------------
    save_dir: str = "checkpoints/joint_train"
    ckpt_name: str = "latest_joint.pt"


# =========================================================
# 2. Synthetic Future Target Builder
# =========================================================

def build_synthetic_world_model_targets(
    prior_mu_seq: torch.Tensor,
    prior_logvar_seq: torch.Tensor,
    pred_state_seq: torch.Tensor,
    noise_std_mu: float = 0.05,
    noise_std_logvar: float = 0.02,
    noise_std_state: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """
    构造一个“可运行的” world model 监督目标代理。

    现实中，真正的 target 应该来自：
        真实 future observation
        -> encoder/backbone
        -> future posterior / target_state

    但你现在还没把真实 future batch pipeline 接上，
    所以这里先用一个工程上明确、可替换的代理目标：

    target = pred.detach() + small noise

    Why this is acceptable *for now*:
    - 它能固定住训练脚本结构
    - 能验证 loss 接口和反向传播链条
    - 你以后只需要替换这一段，不用重写主循环

    但必须明确：
    - 这不是最终科研训练目标
    - 真实实验必须换成真实 future target

    Args:
        prior_mu_seq: [B, H, Z]
        prior_logvar_seq: [B, H, Z]
        pred_state_seq: [B, H, D]

    Returns:
        dict:
            target_posterior_mu_seq: [B, H, Z]
            target_posterior_logvar_seq: [B, H, Z]
            target_state_seq: [B, H, D]
    """
    target_posterior_mu_seq = prior_mu_seq.detach() + noise_std_mu * torch.randn_like(prior_mu_seq)
    target_posterior_logvar_seq = prior_logvar_seq.detach() + noise_std_logvar * torch.randn_like(prior_logvar_seq)
    target_state_seq = pred_state_seq.detach() + noise_std_state * torch.randn_like(pred_state_seq)

    return {
        "target_posterior_mu_seq": target_posterior_mu_seq,
        "target_posterior_logvar_seq": target_posterior_logvar_seq,
        "target_state_seq": target_state_seq,
    }


# =========================================================
# 3. Train Step
# =========================================================

def train_one_joint_step(
    model: MainTransformerAgent,
    imagination: LatentImagination,
    optimizer: optim.Optimizer,
    batch: Dict[str, torch.Tensor],
    wm_loss_cfg: WorldModelLossConfig,
    actor_loss_cfg: ActorLossConfig,
    value_loss_cfg: ValueLossConfig,
    total_loss_cfg: TotalLossConfig,
    return_cfg: ReturnConfig,
    imitation_cfg: ImitationLossConfig,
    joint_cfg: TrainJointConfig,
    scaler: Optional[torch.cuda.amp.GradScaler],
) -> Dict[str, float]:
    """
    执行一步联合训练。

    流程：
    1) 主模型 forward（当前步）
    2) latent imagination rollout
    3) 计算 return / advantage
    4) world model loss
    5) actor loss
    6) value loss
    7) imitation regularization（可选）
    8) 聚合并更新
    """
    model.train()
    imagination.train()
    optimizer.zero_grad(set_to_none=True)

    use_amp = joint_cfg.use_amp and torch.cuda.is_available()

    with torch.cuda.amp.autocast(enabled=use_amp):
        # -------------------------------------------------
        # 1) 当前步主模型 forward
        # -------------------------------------------------
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            vis_feat=batch["vis_feat"],
            pose_feat=batch["pose_feat"],
            graph_adj=batch["graph_adj"],
            action_emb_seq=None,
            num_future_steps=1,        # 当前主 forward 保持最小闭环
            deterministic_state=False,
            deterministic_wm=False,
            action_temperature=1.0,
            sample_actions=True,
            gumbel_hard=False,
        )

        current_state = outputs["state_t"]  # [B, D_state]

        # -------------------------------------------------
        # 2) Latent imagination rollout
        # -------------------------------------------------
        imag_out = imagination(
            current_state=current_state,
            rollout_horizon=joint_cfg.rollout_horizon,
            deterministic_wm=False,
            action_temperature=1.0,
            sample_actions=True,
            gumbel_hard=False,
        )

        imagined_state_seq = imag_out["imagined_state_seq"]        # [B, H, D]
        imagined_reward_seq = imag_out["imagined_reward_seq"]      # [B, H]
        imagined_value_seq = imag_out["imagined_value_seq"]        # [B, H]

        action_logits_seq = imag_out["action_logits_seq"]          # [B, H, A]
        action_probs_seq = imag_out["action_probs_seq"]            # [B, H, A]
        sampled_action_index_seq = imag_out["sampled_action_index_seq"]  # [B, H]
        argmax_action_index_seq = imag_out["action_index_seq"]     # [B, H]

        prior_mu_seq = imag_out["prior_mu_seq"]                    # [B, H, Z]
        prior_logvar_seq = imag_out["prior_logvar_seq"]            # [B, H, Z]

        # -------------------------------------------------
        # 3) Return targets
        # bootstrap 用当前最后一步 imagined value
        # 你也可以后面替换成单独 critic(next imagined state) 的值
        # -------------------------------------------------
        bootstrap_value = imagined_value_seq[:, -1].detach()  # [B]

        return_out = compute_return_targets(
            reward_seq=imagined_reward_seq,
            value_seq=imagined_value_seq,
            bootstrap_value=bootstrap_value,
            done_seq=None,  # 当前 latent imagination 默认不断开
            cfg=return_cfg,
            normalize_advantages=True,
        )

        target_returns = return_out["target_returns"]  # [B, H]
        advantages = return_out["advantages"]          # [B, H]

        # -------------------------------------------------
        # 4) World model loss
        # 当前使用 synthetic proxy target（后续替换成真实 future target）
        # -------------------------------------------------
        wm_targets = build_synthetic_world_model_targets(
            prior_mu_seq=prior_mu_seq,
            prior_logvar_seq=prior_logvar_seq,
            pred_state_seq=imagined_state_seq,
        )

        wm_loss_out = compute_world_model_loss(
            prior_mu_seq=prior_mu_seq,
            prior_logvar_seq=prior_logvar_seq,
            pred_state_seq=imagined_state_seq,
            target_posterior_mu_seq=wm_targets["target_posterior_mu_seq"],
            target_posterior_logvar_seq=wm_targets["target_posterior_logvar_seq"],
            target_state_seq=wm_targets["target_state_seq"],
            cfg=wm_loss_cfg,
        )

        # -------------------------------------------------
        # 5) Actor loss
        # -------------------------------------------------
        actor_loss_out = compute_actor_loss(
            action_logits_seq=action_logits_seq,
            action_probs_seq=action_probs_seq,
            sampled_action_index_seq=sampled_action_index_seq,
            argmax_action_index_seq=argmax_action_index_seq,
            advantages=advantages,
            cfg=actor_loss_cfg,
        )

        # -------------------------------------------------
        # 6) Value loss
        # -------------------------------------------------
        value_loss_out = compute_value_loss(
            value_pred=imagined_value_seq,
            target_returns=target_returns,
            cfg=value_loss_cfg,
        )

        # -------------------------------------------------
        # 7) Optional imitation regularization
        # 用当前主模型一步动作，对 teacher action 做小权重监督
        # -------------------------------------------------
        if joint_cfg.use_imitation_regularization:
            imitation_out = compute_imitation_loss(
                action_logits=outputs["action_logits"],          # [B, A]
                target_actions=batch["teacher_actions"],         # [B]
                cfg=imitation_cfg,
            )
            imitation_loss = imitation_out["imitation_loss"]
            imitation_acc = float(imitation_out["accuracy"].detach().item())
        else:
            imitation_loss = None
            imitation_acc = 0.0

        # -------------------------------------------------
        # 8) Aggregate total loss
        # -------------------------------------------------
        total_out = aggregate_total_loss(
            wm_loss_dict=wm_loss_out,
            actor_loss_dict=actor_loss_out,
            value_loss_dict=value_loss_out,
            imitation_loss=imitation_loss,
            cfg=total_loss_cfg,
        )

        total_loss = total_out["total_loss"]

    # backward
    if scaler is not None and use_amp:
        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=joint_cfg.grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=joint_cfg.grad_clip_norm)
        optimizer.step()

    # logs
    log_dict = {
        "total_loss": float(total_out["total_loss"].detach().item()),

        "wm_loss": float(total_out["raw_wm_loss"].detach().item()),
        "kl_loss": float(total_out["raw_kl_loss"].detach().item()),
        "state_loss": float(total_out["raw_state_loss"].detach().item()),

        "actor_loss": float(total_out["raw_actor_loss"].detach().item()),
        "pg_loss": float(total_out["raw_pg_loss"].detach().item()),
        "entropy_loss": float(total_out["raw_entropy_loss"].detach().item()),

        "value_loss": float(total_out["raw_value_loss"].detach().item()),
        "imitation_acc": float(imitation_acc),

        "reward_mean": float(imagined_reward_seq.detach().mean().item()),
        "value_mean": float(imagined_value_seq.detach().mean().item()),
        "adv_mean": float(advantages.detach().mean().item()),
        "adv_std": float(advantages.detach().std().item()),
    }

    return log_dict


# =========================================================
# 4. Main Train Loop
# =========================================================

def run_train_joint(
    joint_cfg: TrainJointConfig,
    batch_provider: Optional[BatchProvider] = None,
) -> MainTransformerAgent:
    """
    joint training 主循环。

    Returns:
        训练后的主模型
    """
    set_seed(joint_cfg.seed)
    device = torch.device(joint_cfg.device)

    # 为了复用 build_default_model_config，这里借用 imitation config 容器
    shared_cfg = TrainImitationConfig(
        device=joint_cfg.device,
        seed=joint_cfg.seed,
        use_amp=joint_cfg.use_amp,
        grad_clip_norm=joint_cfg.grad_clip_norm,
        lr=joint_cfg.lr,
        weight_decay=joint_cfg.weight_decay,
        num_steps=joint_cfg.num_steps,
        log_every=joint_cfg.log_every,
        save_every=joint_cfg.save_every,
        batch_size=joint_cfg.batch_size,
        text_len=joint_cfg.text_len,
        node_len=joint_cfg.node_len,
        vocab_size=joint_cfg.vocab_size,
        vis_dim=joint_cfg.vis_dim,
        action_dim=joint_cfg.action_dim,
        save_dir=joint_cfg.save_dir,
        ckpt_name=joint_cfg.ckpt_name,
        synthetic_mode=joint_cfg.synthetic_mode,
    )

    # -----------------------------
    # Build model
    # -----------------------------
    model_cfg = build_default_model_config(shared_cfg)
    model = MainTransformerAgent(model_cfg).to(device)

    # imagination module 复用主模型内部子模块
    imagination = LatentImagination(
        cfg=ImaginationConfig(
            rollout_horizon=joint_cfg.rollout_horizon,
            use_gumbel_action=joint_cfg.use_gumbel_action,
            detach_between_steps=joint_cfg.detach_between_steps,
        ),
        action_head=model.action_head,
        world_model=model.world_model,
        reward_head=model.reward_head,
        critic_head=model.critic_head,
    ).to(device)

    # optimizer（只需要优化 model 参数；imagination 复用的是同一套模块）
    optimizer = optim.AdamW(
        model.parameters(),
        lr=joint_cfg.lr,
        weight_decay=joint_cfg.weight_decay,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(joint_cfg.use_amp and torch.cuda.is_available()))

    # -----------------------------
    # Loss configs
    # -----------------------------
    wm_loss_cfg = WorldModelLossConfig(
        kl_weight=1.0,
        state_weight=1.0,
        use_smooth_l1_for_state=False,
        free_nats=0.1,
        detach_target_state=True,
        detach_target_posterior=True,
    )

    actor_loss_cfg = ActorLossConfig(
        entropy_weight=1e-3,
        advantage_clip=2.0,
        detach_advantages=True,
        use_sampled_actions=True,
    )

    value_loss_cfg = ValueLossConfig(
        use_smooth_l1=False,
        value_clip=10.0,
        detach_targets=True,
    )

    return_cfg = ReturnConfig(
        gamma=0.99,
        lambda_=0.95,
        use_lambda_return=True,
    )

    imitation_cfg = ImitationLossConfig(
        ignore_index=-100,
        label_smoothing=0.0,
        reduction="mean",
        compute_accuracy=True,
    )

    total_loss_cfg = TotalLossConfig(
        wm_weight=1.0,
        actor_weight=1.0,
        value_weight=1.0,
        imitation_weight=joint_cfg.imitation_weight,
        include_imitation=joint_cfg.use_imitation_regularization,
    )

    # -----------------------------
    # Batch provider
    # -----------------------------
    if batch_provider is None:
        if not joint_cfg.synthetic_mode:
            raise ValueError(
                "synthetic_mode=False but no real batch_provider was provided."
            )
        batch_provider = SyntheticBatchProvider(shared_cfg, device)

    # -----------------------------
    # Logging
    # -----------------------------
    ensure_dir(joint_cfg.save_dir)

    print("=" * 80)
    print("Starting joint training...")
    print(f"Device:              {device}")
    print(f"Synthetic mode:      {joint_cfg.synthetic_mode}")
    print(f"Trainable params:    {count_trainable_parameters(model):,}")
    print(f"Rollout horizon:     {joint_cfg.rollout_horizon}")
    print(f"Num steps:           {joint_cfg.num_steps}")
    print(f"Learning rate:       {joint_cfg.lr}")
    print("=" * 80)

    # -----------------------------
    # Train loop
    # -----------------------------
    for step in range(1, joint_cfg.num_steps + 1):
        batch = batch_provider.next_batch()

        log_dict = train_one_joint_step(
            model=model,
            imagination=imagination,
            optimizer=optimizer,
            batch=batch,
            wm_loss_cfg=wm_loss_cfg,
            actor_loss_cfg=actor_loss_cfg,
            value_loss_cfg=value_loss_cfg,
            total_loss_cfg=total_loss_cfg,
            return_cfg=return_cfg,
            imitation_cfg=imitation_cfg,
            joint_cfg=joint_cfg,
            scaler=scaler,
        )

        if step % joint_cfg.log_every == 0:
            print(
                f"[Step {step:04d}/{joint_cfg.num_steps:04d}] "
                f"total={log_dict['total_loss']:.6f} | "
                f"wm={log_dict['wm_loss']:.6f} (kl={log_dict['kl_loss']:.6f}, state={log_dict['state_loss']:.6f}) | "
                f"actor={log_dict['actor_loss']:.6f} (pg={log_dict['pg_loss']:.6f}, ent={log_dict['entropy_loss']:.6f}) | "
                f"value={log_dict['value_loss']:.6f} | "
                f"imit_acc={log_dict['imitation_acc']:.4f} | "
                f"r_mean={log_dict['reward_mean']:.4f} | "
                f"v_mean={log_dict['value_mean']:.4f}"
            )

        if step % joint_cfg.save_every == 0 or step == joint_cfg.num_steps:
            ckpt_path = os.path.join(joint_cfg.save_dir, joint_cfg.ckpt_name)
            torch.save(
                {
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "joint_cfg": joint_cfg.__dict__,
                },
                ckpt_path,
            )
            print(f"Checkpoint saved to: {ckpt_path}")

    print("Joint training finished.")
    return model


# =========================================================
# 5. Smoke Test / Script Entry
# =========================================================

def _smoke_test_train_joint():
    """
    脚本级烟雾测试。

    目标：
    - 验证 joint training 全链路可跑
    - 不追求真实任务效果，只验证结构正确性
    """
    print("Running smoke test for train_joint.py ...")

    cfg = TrainJointConfig(
        device="cuda" if torch.cuda.is_available() else "cpu",
        seed=321,
        use_amp=True,
        grad_clip_norm=1.0,
        lr=1e-4,
        weight_decay=1e-4,
        num_steps=3,             # 烟雾测试只跑 3 步
        log_every=1,
        save_every=3,
        batch_size=2,
        text_len=6,
        node_len=5,
        vocab_size=500,
        vis_dim=64,
        action_dim=4,
        synthetic_mode=True,
        rollout_horizon=3,
        use_gumbel_action=True,
        detach_between_steps=False,
        use_imitation_regularization=True,
        imitation_weight=0.2,
        save_dir="checkpoints/joint_train_smoke",
        ckpt_name="smoke_latest.pt",
    )

    model = run_train_joint(cfg)

    assert isinstance(model, MainTransformerAgent), "Returned object is not MainTransformerAgent."

    ckpt_path = os.path.join(cfg.save_dir, cfg.ckpt_name)
    assert os.path.exists(ckpt_path), f"Checkpoint not found at {ckpt_path}"

    print("✅ train_joint.py smoke test passed.")


if __name__ == "__main__":
    _smoke_test_train_joint()