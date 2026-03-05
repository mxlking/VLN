# src/models/policy/losses/world_model_loss.py

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn.functional as F


@dataclass
class WorldModelLossConfig:
    """
    世界模型损失配置。

    kl_weight:
        KL 项权重

    state_weight:
        future state consistency 项权重

    use_smooth_l1_for_state:
        是否用 Smooth L1 替代 MSE
        - MSE: 更直接
        - Smooth L1: 对异常值更稳

    free_nats:
        KL free bits / free nats 的简化版阈值
        用于避免 KL 在训练初期过快压到接近 0，导致 posterior collapse
        这里我们按“每个样本每步 KL 均值下限”做 clamp

    detach_target_state:
        是否对 target_state_seq detach
        默认 True，更稳，也符合“target 是监督信号”的习惯

    detach_target_posterior:
        是否对 target posterior detach
        默认 True，避免把 WM loss 的梯度反向污染 target posterior 分支
    """
    kl_weight: float = 1.0
    state_weight: float = 1.0
    use_smooth_l1_for_state: bool = False
    free_nats: float = 0.0
    detach_target_state: bool = True
    detach_target_posterior: bool = True


def _validate_gaussian_shapes(
    mu_a: torch.Tensor,
    logvar_a: torch.Tensor,
    mu_b: torch.Tensor,
    logvar_b: torch.Tensor,
) -> None:
    """
    检查两个对角高斯参数 shape 是否一致。
    """
    if mu_a.shape != logvar_a.shape:
        raise ValueError(
            f"mu_a and logvar_a must have same shape, got {tuple(mu_a.shape)} vs {tuple(logvar_a.shape)}"
        )
    if mu_b.shape != logvar_b.shape:
        raise ValueError(
            f"mu_b and logvar_b must have same shape, got {tuple(mu_b.shape)} vs {tuple(logvar_b.shape)}"
        )
    if mu_a.shape != mu_b.shape:
        raise ValueError(
            f"Gaussian parameter shapes must match, got {tuple(mu_a.shape)} vs {tuple(mu_b.shape)}"
        )


def _validate_state_shapes(
    pred_state_seq: torch.Tensor,
    target_state_seq: torch.Tensor,
) -> None:
    """
    检查预测 state 和目标 state shape 是否一致。
    """
    if pred_state_seq.shape != target_state_seq.shape:
        raise ValueError(
            f"pred_state_seq and target_state_seq must have same shape, "
            f"got {tuple(pred_state_seq.shape)} vs {tuple(target_state_seq.shape)}"
        )


def diagonal_gaussian_kl(
    mu_q: torch.Tensor,
    logvar_q: torch.Tensor,
    mu_p: torch.Tensor,
    logvar_p: torch.Tensor,
    reduce: bool = False,
) -> torch.Tensor:
    """
    计算两个对角高斯的 KL:
        KL( q || p )

    公式（逐维）：
        0.5 * [ log(sigma_p^2 / sigma_q^2)
                + (sigma_q^2 + (mu_q - mu_p)^2) / sigma_p^2
                - 1 ]

    Args:
        mu_q, logvar_q: q 的参数
        mu_p, logvar_p: p 的参数
        reduce: 若 True，返回标量均值；否则返回逐元素 KL

    Returns:
        if reduce=False:
            kl: 与输入同 shape
        if reduce=True:
            scalar
    """
    _validate_gaussian_shapes(mu_q, logvar_q, mu_p, logvar_p)

    var_q = torch.exp(logvar_q)
    var_p = torch.exp(logvar_p)

    kl = 0.5 * (
        (logvar_p - logvar_q)
        + (var_q + (mu_q - mu_p).pow(2)) / var_p
        - 1.0
    )

    if reduce:
        return kl.mean()
    return kl


def compute_kl_loss(
    prior_mu_seq: torch.Tensor,
    prior_logvar_seq: torch.Tensor,
    target_posterior_mu_seq: torch.Tensor,
    target_posterior_logvar_seq: torch.Tensor,
    free_nats: float = 0.0,
    detach_target_posterior: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    计算 world model 的 KL 对齐项。

    我们用：
        KL( target_posterior || prior )

    也就是：
        KL( q_target(z) || p_prior(z) )

    为什么是这个方向：
    - prior 来自 world model 预测
    - target posterior 来自“真实未来状态编码出来的后验”
    - 我们希望 prior 去逼近 target posterior

    Args:
        prior_mu_seq: [B, H, Z]
        prior_logvar_seq: [B, H, Z]
        target_posterior_mu_seq: [B, H, Z]
        target_posterior_logvar_seq: [B, H, Z]
        free_nats: KL 下限阈值
        detach_target_posterior: 是否对 target posterior detach

    Returns:
        dict:
            kl_per_dim: [B, H, Z]
            kl_per_step: [B, H]
            kl_loss: scalar
    """
    if detach_target_posterior:
        target_posterior_mu_seq = target_posterior_mu_seq.detach()
        target_posterior_logvar_seq = target_posterior_logvar_seq.detach()

    # KL(q_target || p_prior)
    kl_per_dim = diagonal_gaussian_kl(
        mu_q=target_posterior_mu_seq,
        logvar_q=target_posterior_logvar_seq,
        mu_p=prior_mu_seq,
        logvar_p=prior_logvar_seq,
        reduce=False,
    )  # [B, H, Z]

    # 按 latent 维度求均值，得到每个样本每一步的 KL
    kl_per_step = kl_per_dim.mean(dim=-1)  # [B, H]

    # free nats: 给每步 KL 一个下限，防止过早塌缩
    if free_nats > 0.0:
        kl_per_step = torch.clamp(kl_per_step, min=free_nats)

    kl_loss = kl_per_step.mean()

    return {
        "kl_per_dim": kl_per_dim,    # [B, H, Z]
        "kl_per_step": kl_per_step,  # [B, H]
        "kl_loss": kl_loss,          # scalar
    }


def compute_state_consistency_loss(
    pred_state_seq: torch.Tensor,
    target_state_seq: torch.Tensor,
    use_smooth_l1: bool = False,
    detach_target_state: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    计算预测未来 state 与真实未来 state 的一致性损失。

    Args:
        pred_state_seq: [B, H, D]
        target_state_seq: [B, H, D]
        use_smooth_l1: 是否使用 Smooth L1
        detach_target_state: 是否 detach target

    Returns:
        dict:
            state_error: [B, H, D]
            state_loss: scalar
    """
    _validate_state_shapes(pred_state_seq, target_state_seq)

    if detach_target_state:
        target_state_seq = target_state_seq.detach()

    if use_smooth_l1:
        # reduction='none' 保留逐元素误差，便于调试
        state_error = F.smooth_l1_loss(
            pred_state_seq,
            target_state_seq,
            reduction="none",
        )  # [B, H, D]
    else:
        state_error = (pred_state_seq - target_state_seq).pow(2)  # [B, H, D]

    state_loss = state_error.mean()

    return {
        "state_error": state_error,  # [B, H, D]
        "state_loss": state_loss,    # scalar
    }


def compute_world_model_loss(
    prior_mu_seq: torch.Tensor,
    prior_logvar_seq: torch.Tensor,
    pred_state_seq: torch.Tensor,
    target_posterior_mu_seq: torch.Tensor,
    target_posterior_logvar_seq: torch.Tensor,
    target_state_seq: torch.Tensor,
    cfg: Optional[WorldModelLossConfig] = None,
) -> Dict[str, torch.Tensor]:
    """
    统一计算 world model 总损失。

    总损失：
        total_wm_loss = kl_weight * kl_loss + state_weight * state_loss

    Args:
        prior_mu_seq: [B, H, Z]
        prior_logvar_seq: [B, H, Z]
        pred_state_seq: [B, H, D]
        target_posterior_mu_seq: [B, H, Z]
        target_posterior_logvar_seq: [B, H, Z]
        target_state_seq: [B, H, D]
        cfg: WorldModelLossConfig

    Returns:
        dict:
            kl_per_dim
            kl_per_step
            kl_loss
            state_error
            state_loss
            total_wm_loss
    """
    if cfg is None:
        cfg = WorldModelLossConfig()

    kl_out = compute_kl_loss(
        prior_mu_seq=prior_mu_seq,
        prior_logvar_seq=prior_logvar_seq,
        target_posterior_mu_seq=target_posterior_mu_seq,
        target_posterior_logvar_seq=target_posterior_logvar_seq,
        free_nats=cfg.free_nats,
        detach_target_posterior=cfg.detach_target_posterior,
    )

    state_out = compute_state_consistency_loss(
        pred_state_seq=pred_state_seq,
        target_state_seq=target_state_seq,
        use_smooth_l1=cfg.use_smooth_l1_for_state,
        detach_target_state=cfg.detach_target_state,
    )

    total_wm_loss = (
        cfg.kl_weight * kl_out["kl_loss"]
        + cfg.state_weight * state_out["state_loss"]
    )

    return {
        "kl_per_dim": kl_out["kl_per_dim"],          # [B, H, Z]
        "kl_per_step": kl_out["kl_per_step"],        # [B, H]
        "kl_loss": kl_out["kl_loss"],                # scalar

        "state_error": state_out["state_error"],     # [B, H, D]
        "state_loss": state_out["state_loss"],       # scalar

        "total_wm_loss": total_wm_loss,              # scalar
    }


# =========================================================
# Unit Test
# =========================================================
def _unit_test_world_model_loss():
    """
    最小可运行测试：
    1) KL shape 检查
    2) state consistency shape 检查
    3) total loss 标量检查
    4) 数值稳定性检查
    5) 梯度反传检查（应主要流向 prior / pred_state）
    """
    print("Running unit test for world_model_loss.py ...")

    torch.manual_seed(2034)

    B = 3
    H = 4
    Z = 6
    D = 10

    # # prior（可训练输出，需梯度）
    # prior_mu_seq = torch.randn(B, H, Z, requires_grad=True)
    # prior_logvar_seq = torch.randn(B, H, Z, requires_grad=True).clamp(-2.0, 2.0)
    # pred_state_seq = torch.randn(B, H, D, requires_grad=True)

    # # target posterior / target state（监督目标）
    # target_posterior_mu_seq = torch.randn(B, H, Z)
    # target_posterior_logvar_seq = torch.randn(B, H, Z).clamp(-2.0, 2.0)
    # target_state_seq = torch.randn(B, H, D)

    prior_mu_seq = torch.randn(B, H, Z, requires_grad=True)

    prior_logvar_seq = torch.randn(B, H, Z, requires_grad=True)
    with torch.no_grad():
        prior_logvar_seq.clamp_(-2.0, 2.0)

    pred_state_seq = torch.randn(B, H, D, requires_grad=True)

    target_posterior_mu_seq = torch.randn(B, H, Z)
    target_posterior_logvar_seq = torch.randn(B, H, Z).clamp(-2.0, 2.0)
    target_state_seq = torch.randn(B, H, D)

    cfg = WorldModelLossConfig(
        kl_weight=1.0,
        state_weight=1.0,
        use_smooth_l1_for_state=False,
        free_nats=0.1,
        detach_target_state=True,
        detach_target_posterior=True,
    )

    outputs = compute_world_model_loss(
        prior_mu_seq=prior_mu_seq,
        prior_logvar_seq=prior_logvar_seq,
        pred_state_seq=pred_state_seq,
        target_posterior_mu_seq=target_posterior_mu_seq,
        target_posterior_logvar_seq=target_posterior_logvar_seq,
        target_state_seq=target_state_seq,
        cfg=cfg,
    )

    # 1) shape checks
    assert outputs["kl_per_dim"].shape == (B, H, Z), \
        f"kl_per_dim shape mismatch: got {tuple(outputs['kl_per_dim'].shape)}"
    assert outputs["kl_per_step"].shape == (B, H), \
        f"kl_per_step shape mismatch: got {tuple(outputs['kl_per_step'].shape)}"
    assert outputs["state_error"].shape == (B, H, D), \
        f"state_error shape mismatch: got {tuple(outputs['state_error'].shape)}"

    # 2) scalar checks
    assert outputs["kl_loss"].dim() == 0, "kl_loss must be a scalar."
    assert outputs["state_loss"].dim() == 0, "state_loss must be a scalar."
    assert outputs["total_wm_loss"].dim() == 0, "total_wm_loss must be a scalar."

    # 3) numerical stability
    for name, tensor in outputs.items():
        assert torch.isfinite(tensor).all(), f"{name} contains NaN or Inf."

    # 4) backward
    outputs["total_wm_loss"].backward()

    assert prior_mu_seq.grad is not None, "Gradient missing for prior_mu_seq."
    assert prior_logvar_seq.grad is not None, "Gradient missing for prior_logvar_seq."
    assert pred_state_seq.grad is not None, "Gradient missing for pred_state_seq."

    assert torch.isfinite(prior_mu_seq.grad).all(), "prior_mu_seq.grad contains NaN or Inf."
    assert torch.isfinite(prior_logvar_seq.grad).all(), "prior_logvar_seq.grad contains NaN or Inf."
    assert torch.isfinite(pred_state_seq.grad).all(), "pred_state_seq.grad contains NaN or Inf."

    print("✅ world_model_loss.py unit test passed.")
    print(f"kl_loss:        {outputs['kl_loss'].item():.6f}")
    print(f"state_loss:     {outputs['state_loss'].item():.6f}")
    print(f"total_wm_loss:  {outputs['total_wm_loss'].item():.6f}")


if __name__ == "__main__":
    _unit_test_world_model_loss()