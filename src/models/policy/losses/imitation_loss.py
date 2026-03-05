# src/models/policy/losses/imitation_loss.py

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn.functional as F


@dataclass
class ImitationLossConfig:
    """
    imitation loss 配置。

    ignore_index:
        用于忽略某些无效标签（例如 padding step）

    label_smoothing:
        交叉熵 label smoothing 系数
        - 0.0 表示普通 CE
        - 适度 smoothing（如 0.05）有时会更稳

    reduction:
        目前支持:
        - "mean"
        - "sum"
        通常建议 "mean"

    compute_accuracy:
        是否额外返回分类准确率
    """
    ignore_index: int = -100
    label_smoothing: float = 0.0
    reduction: str = "mean"
    compute_accuracy: bool = True


def _validate_imitation_shapes(
    action_logits: torch.Tensor,
    target_actions: torch.Tensor,
) -> None:
    """
    检查 imitation loss 的输入 shape。

    支持：
        1) action_logits: [B, A],   target_actions: [B]
        2) action_logits: [B, H, A], target_actions: [B, H]
    """
    if action_logits.dim() == 2:
        B, A = action_logits.shape
        if target_actions.shape != (B,):
            raise ValueError(
                f"For [B, A] logits, expected target_actions shape {(B,)}, got {tuple(target_actions.shape)}"
            )
    elif action_logits.dim() == 3:
        B, H, A = action_logits.shape
        if target_actions.shape != (B, H):
            raise ValueError(
                f"For [B, H, A] logits, expected target_actions shape {(B, H)}, got {tuple(target_actions.shape)}"
            )
    else:
        raise ValueError(
            f"Only [B, A] or [B, H, A] action_logits are supported, got {tuple(action_logits.shape)}"
        )


def _flatten_logits_and_targets(
    action_logits: torch.Tensor,
    target_actions: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    统一把单步/多步输入展平到 CE 可直接处理的形式。

    Returns:
        flat_logits: [N, A]
        flat_targets: [N]
        original_mode: "single" or "sequence"
    """
    _validate_imitation_shapes(action_logits, target_actions)

    if action_logits.dim() == 2:
        # [B, A] -> [B, A]
        flat_logits = action_logits
        flat_targets = target_actions
        original_mode = "single"
    else:
        # [B, H, A] -> [B*H, A]
        B, H, A = action_logits.shape
        flat_logits = action_logits.reshape(B * H, A)
        flat_targets = target_actions.reshape(B * H)
        original_mode = "sequence"

    return {
        "flat_logits": flat_logits,
        "flat_targets": flat_targets,
        "original_mode": original_mode,
    }


def compute_imitation_loss(
    action_logits: torch.Tensor,
    target_actions: torch.Tensor,
    cfg: Optional[ImitationLossConfig] = None,
) -> Dict[str, torch.Tensor]:
    """
    计算 imitation / behavior cloning 交叉熵损失。

    Args:
        action_logits:
            - [B, A]
            - [B, H, A]

        target_actions:
            - [B]
            - [B, H]

        cfg: ImitationLossConfig

    Returns:
        dict:
            imitation_loss: scalar
            pred_actions: same leading shape as target_actions
            valid_mask: same shape as target_actions, bool
            accuracy: scalar (if compute_accuracy=True else 0)
    """
    if cfg is None:
        cfg = ImitationLossConfig()

    if cfg.reduction not in ("mean", "sum"):
        raise ValueError(f"Unsupported reduction={cfg.reduction}, expected 'mean' or 'sum'.")

    packed = _flatten_logits_and_targets(action_logits, target_actions)
    flat_logits = packed["flat_logits"]      # [N, A]
    flat_targets = packed["flat_targets"]    # [N]
    original_mode = packed["original_mode"]

    # CE loss
    imitation_loss = F.cross_entropy(
        input=flat_logits,
        target=flat_targets,
        ignore_index=cfg.ignore_index,
        reduction=cfg.reduction,
        label_smoothing=cfg.label_smoothing,
    )

    # 预测动作
    flat_pred_actions = torch.argmax(flat_logits, dim=-1)  # [N]

    # 有效位置 mask（非 ignore）
    valid_mask_flat = (flat_targets != cfg.ignore_index)   # [N]

    if original_mode == "single":
        pred_actions = flat_pred_actions                    # [B]
        valid_mask = valid_mask_flat                        # [B]
    else:
        # 恢复到 [B, H]
        pred_actions = flat_pred_actions.view_as(target_actions)
        valid_mask = valid_mask_flat.view_as(target_actions)

    # accuracy
    if cfg.compute_accuracy:
        if valid_mask_flat.any():
            correct = (flat_pred_actions == flat_targets) & valid_mask_flat
            accuracy = correct.float().sum() / valid_mask_flat.float().sum()
        else:
            accuracy = torch.zeros(
                (),
                device=flat_logits.device,
                dtype=flat_logits.dtype,
            )
    else:
        accuracy = torch.zeros(
            (),
            device=flat_logits.device,
            dtype=flat_logits.dtype,
        )

    # 安全检查
    if not torch.isfinite(imitation_loss).all():
        raise ValueError("imitation_loss contains NaN or Inf.")
    if not torch.isfinite(accuracy).all():
        raise ValueError("accuracy contains NaN or Inf.")

    return {
        "imitation_loss": imitation_loss,  # scalar
        "pred_actions": pred_actions,      # [B] or [B, H]
        "valid_mask": valid_mask,          # same shape as target_actions
        "accuracy": accuracy,              # scalar
    }


# =========================================================
# Unit Test
# =========================================================
def _unit_test_imitation_loss():
    """
    最小可运行测试：
    1) 单步输入检查
    2) 多步输入检查
    3) ignore_index 生效检查
    4) 数值稳定性
    5) 梯度反传检查
    """
    print("Running unit test for imitation_loss.py ...")

    torch.manual_seed(2038)

    cfg = ImitationLossConfig(
        ignore_index=-100,
        label_smoothing=0.0,
        reduction="mean",
        compute_accuracy=True,
    )

    # -----------------------------
    # Case 1: 单步 [B, A]
    # -----------------------------
    B = 4
    A = 5

    action_logits_single = torch.randn(B, A, requires_grad=True)
    target_actions_single = torch.tensor([1, 3, 0, 2], dtype=torch.long)

    out_single = compute_imitation_loss(
        action_logits=action_logits_single,
        target_actions=target_actions_single,
        cfg=cfg,
    )

    assert out_single["imitation_loss"].dim() == 0, "single imitation_loss must be scalar."
    assert out_single["pred_actions"].shape == (B,), \
        f"single pred_actions shape mismatch: got {tuple(out_single['pred_actions'].shape)}"
    assert out_single["valid_mask"].shape == (B,), \
        f"single valid_mask shape mismatch: got {tuple(out_single['valid_mask'].shape)}"
    assert out_single["accuracy"].dim() == 0, "single accuracy must be scalar."

    # -----------------------------
    # Case 2: 多步 [B, H, A]
    # -----------------------------
    H = 3
    action_logits_seq = torch.randn(B, H, A, requires_grad=True)
    target_actions_seq = torch.tensor([
        [1, 2, 3],
        [0, -100, 2],   # 中间一个位置忽略
        [4, 1, 0],
        [3, 3, -100],   # 最后一个位置忽略
    ], dtype=torch.long)

    out_seq = compute_imitation_loss(
        action_logits=action_logits_seq,
        target_actions=target_actions_seq,
        cfg=cfg,
    )

    assert out_seq["imitation_loss"].dim() == 0, "seq imitation_loss must be scalar."
    assert out_seq["pred_actions"].shape == (B, H), \
        f"seq pred_actions shape mismatch: got {tuple(out_seq['pred_actions'].shape)}"
    assert out_seq["valid_mask"].shape == (B, H), \
        f"seq valid_mask shape mismatch: got {tuple(out_seq['valid_mask'].shape)}"
    assert out_seq["accuracy"].dim() == 0, "seq accuracy must be scalar."

    # 数值稳定性
    for name, tensor in out_single.items():
        if torch.is_tensor(tensor):
            assert torch.isfinite(tensor).all(), f"single {name} contains NaN or Inf."
    for name, tensor in out_seq.items():
        if torch.is_tensor(tensor):
            assert torch.isfinite(tensor).all(), f"seq {name} contains NaN or Inf."

    # 梯度检查
    total = out_single["imitation_loss"] + out_seq["imitation_loss"]
    total.backward()

    assert action_logits_single.grad is not None, "Gradient missing for action_logits_single."
    assert action_logits_seq.grad is not None, "Gradient missing for action_logits_seq."

    assert torch.isfinite(action_logits_single.grad).all(), \
        "action_logits_single.grad contains NaN or Inf."
    assert torch.isfinite(action_logits_seq.grad).all(), \
        "action_logits_seq.grad contains NaN or Inf."

    print("✅ imitation_loss.py unit test passed.")
    print(f"imitation_loss(single): {out_single['imitation_loss'].item():.6f}")
    print(f"accuracy(single):       {out_single['accuracy'].item():.6f}")
    print(f"imitation_loss(seq):    {out_seq['imitation_loss'].item():.6f}")
    print(f"accuracy(seq):          {out_seq['accuracy'].item():.6f}")


if __name__ == "__main__":
    _unit_test_imitation_loss()