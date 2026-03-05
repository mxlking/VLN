# src/models/policy/losses/value_loss.py

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn.functional as F


@dataclass
class ValueLossConfig:
    """
    Critic / value loss 配置。

    use_smooth_l1:
        是否使用 Smooth L1（Huber-like）
        - False: MSE，更直接
        - True:  对异常 target 更稳

    value_clip:
        可选，对 target returns 做裁剪
        若为 None，则不裁剪
        这在训练早期 returns 波动过大时可能更稳

    detach_targets:
        是否对 target returns detach
        默认 True，因为 target returns 是监督目标，
        不希望 value loss 反向穿过 returns 构造链污染别的部分
    """
    use_smooth_l1: bool = False
    value_clip: Optional[float] = None
    detach_targets: bool = True


def _validate_value_shapes(
    value_pred: torch.Tensor,
    target_returns: torch.Tensor,
) -> None:
    """
    检查 critic 预测与目标 returns 的 shape。

    支持：
        1) [B]
        2) [B, H]
    """
    if value_pred.shape != target_returns.shape:
        raise ValueError(
            f"value_pred and target_returns must have same shape, "
            f"got {tuple(value_pred.shape)} vs {tuple(target_returns.shape)}"
        )

    if value_pred.dim() not in (1, 2):
        raise ValueError(
            f"Only [B] or [B, H] are supported, got {tuple(value_pred.shape)}"
        )


def compute_value_loss(
    value_pred: torch.Tensor,
    target_returns: torch.Tensor,
    cfg: Optional[ValueLossConfig] = None,
) -> Dict[str, torch.Tensor]:
    """
    计算 critic 的 value regression loss。

    Args:
        value_pred:
            - [B]
            - [B, H]

        target_returns:
            - same shape as value_pred

        cfg: ValueLossConfig

    Returns:
        dict:
            value_error: same shape as inputs
            value_loss: scalar
    """
    if cfg is None:
        cfg = ValueLossConfig()

    _validate_value_shapes(value_pred, target_returns)

    if cfg.detach_targets:
        target_returns = target_returns.detach()

    if cfg.value_clip is not None:
        target_returns = target_returns.clamp(
            min=-cfg.value_clip,
            max=cfg.value_clip
        )

    if cfg.use_smooth_l1:
        value_error = F.smooth_l1_loss(
            value_pred,
            target_returns,
            reduction="none",
        )
    else:
        value_error = (value_pred - target_returns).pow(2)

    value_loss = value_error.mean()

    return {
        "value_error": value_error,  # same shape as input
        "value_loss": value_loss,    # scalar
    }


# =========================================================
# Unit Test
# =========================================================
def _unit_test_value_loss():
    """
    最小可运行测试：
    1) 单步 [B] 输入检查
    2) 多步 [B, H] 输入检查
    3) 标量 loss 检查
    4) 数值稳定性
    5) 梯度反传检查
    """
    print("Running unit test for value_loss.py ...")

    torch.manual_seed(2036)

    B = 4
    H = 3

    cfg = ValueLossConfig(
        use_smooth_l1=False,
        value_clip=5.0,
        detach_targets=True,
    )

    # -----------------------------
    # Case 1: 单步 [B]
    # -----------------------------
    value_pred_single = torch.randn(B, requires_grad=True)
    target_returns_single = torch.randn(B)

    outputs_single = compute_value_loss(
        value_pred=value_pred_single,
        target_returns=target_returns_single,
        cfg=cfg,
    )

    assert outputs_single["value_error"].shape == (B,), \
        f"value_error(single) shape mismatch: got {tuple(outputs_single['value_error'].shape)}"
    assert outputs_single["value_loss"].dim() == 0, \
        "value_loss(single) must be a scalar."

    # -----------------------------
    # Case 2: 多步 [B, H]
    # -----------------------------
    value_pred_seq = torch.randn(B, H, requires_grad=True)
    target_returns_seq = torch.randn(B, H)

    outputs_seq = compute_value_loss(
        value_pred=value_pred_seq,
        target_returns=target_returns_seq,
        cfg=cfg,
    )

    assert outputs_seq["value_error"].shape == (B, H), \
        f"value_error(seq) shape mismatch: got {tuple(outputs_seq['value_error'].shape)}"
    assert outputs_seq["value_loss"].dim() == 0, \
        "value_loss(seq) must be a scalar."

    # 数值稳定性
    for name, tensor in outputs_single.items():
        assert torch.isfinite(tensor).all(), f"single {name} contains NaN or Inf."
    for name, tensor in outputs_seq.items():
        assert torch.isfinite(tensor).all(), f"seq {name} contains NaN or Inf."

    # 梯度检查
    total = outputs_single["value_loss"] + outputs_seq["value_loss"]
    total.backward()

    assert value_pred_single.grad is not None, "Gradient missing for value_pred_single."
    assert value_pred_seq.grad is not None, "Gradient missing for value_pred_seq."

    assert torch.isfinite(value_pred_single.grad).all(), \
        "value_pred_single.grad contains NaN or Inf."
    assert torch.isfinite(value_pred_seq.grad).all(), \
        "value_pred_seq.grad contains NaN or Inf."

    print("✅ value_loss.py unit test passed.")
    print(f"value_loss(single): {outputs_single['value_loss'].item():.6f}")
    print(f"value_loss(seq):    {outputs_seq['value_loss'].item():.6f}")


if __name__ == "__main__":
    _unit_test_value_loss()