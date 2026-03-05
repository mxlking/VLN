# src/models/policy/losses/total_loss.py

from dataclasses import dataclass
from typing import Dict, Optional

import torch


@dataclass
class TotalLossConfig:
    """
    总损失聚合配置。

    wm_weight:
        world model loss 权重

    actor_weight:
        actor loss 权重

    value_weight:
        value loss 权重

    imitation_weight:
        imitation loss 权重（当前先预留；后面 warmup 时直接接入）

    include_imitation:
        是否启用 imitation loss
    """
    wm_weight: float = 1.0
    actor_weight: float = 1.0
    value_weight: float = 1.0

    imitation_weight: float = 0.0
    include_imitation: bool = False


def _ensure_scalar_tensor(x: torch.Tensor, name: str) -> None:
    """
    检查输入是否为标量 tensor。
    """
    if not torch.is_tensor(x):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x)}")
    if x.dim() != 0:
        raise ValueError(f"{name} must be a scalar tensor, got shape {tuple(x.shape)}")
    if not torch.isfinite(x).all():
        raise ValueError(f"{name} contains NaN or Inf.")


def aggregate_total_loss(
    wm_loss_dict: Dict[str, torch.Tensor],
    actor_loss_dict: Dict[str, torch.Tensor],
    value_loss_dict: Dict[str, torch.Tensor],
    imitation_loss: Optional[torch.Tensor] = None,
    cfg: Optional[TotalLossConfig] = None,
) -> Dict[str, torch.Tensor]:
    """
    聚合总损失。

    约定：
    - wm_loss_dict 中必须包含 "total_wm_loss"
    - actor_loss_dict 中必须包含 "total_actor_loss"
    - value_loss_dict 中必须包含 "value_loss"

    Args:
        wm_loss_dict: from compute_world_model_loss(...)
        actor_loss_dict: from compute_actor_loss(...)
        value_loss_dict: from compute_value_loss(...)
        imitation_loss: optional scalar tensor
        cfg: TotalLossConfig

    Returns:
        dict:
            total_loss: scalar

            wm_loss_weighted: scalar
            actor_loss_weighted: scalar
            value_loss_weighted: scalar
            imitation_loss_weighted: scalar

            raw_wm_loss: scalar
            raw_actor_loss: scalar
            raw_value_loss: scalar
            raw_imitation_loss: scalar (if provided, else 0)

            # 并额外透传一部分常用子项，方便 logging
            raw_kl_loss: scalar (if exists)
            raw_state_loss: scalar (if exists)
            raw_pg_loss: scalar (if exists)
            raw_entropy_loss: scalar (if exists)
    """
    if cfg is None:
        cfg = TotalLossConfig()

    if "total_wm_loss" not in wm_loss_dict:
        raise KeyError("wm_loss_dict must contain key 'total_wm_loss'")
    if "total_actor_loss" not in actor_loss_dict:
        raise KeyError("actor_loss_dict must contain key 'total_actor_loss'")
    if "value_loss" not in value_loss_dict:
        raise KeyError("value_loss_dict must contain key 'value_loss'")

    raw_wm_loss = wm_loss_dict["total_wm_loss"]
    raw_actor_loss = actor_loss_dict["total_actor_loss"]
    raw_value_loss = value_loss_dict["value_loss"]

    _ensure_scalar_tensor(raw_wm_loss, "raw_wm_loss")
    _ensure_scalar_tensor(raw_actor_loss, "raw_actor_loss")
    _ensure_scalar_tensor(raw_value_loss, "raw_value_loss")

    if imitation_loss is None:
        raw_imitation_loss = torch.zeros_like(raw_wm_loss)
    else:
        raw_imitation_loss = imitation_loss
        _ensure_scalar_tensor(raw_imitation_loss, "raw_imitation_loss")

    # 加权分项
    wm_loss_weighted = cfg.wm_weight * raw_wm_loss
    actor_loss_weighted = cfg.actor_weight * raw_actor_loss
    value_loss_weighted = cfg.value_weight * raw_value_loss

    if cfg.include_imitation:
        imitation_loss_weighted = cfg.imitation_weight * raw_imitation_loss
    else:
        imitation_loss_weighted = torch.zeros_like(raw_wm_loss)

    total_loss = (
        wm_loss_weighted
        + actor_loss_weighted
        + value_loss_weighted
        + imitation_loss_weighted
    )

    # 透传常见日志项（不存在就返回 0，避免训练脚本里到处 if）
    raw_kl_loss = wm_loss_dict.get("kl_loss", torch.zeros_like(raw_wm_loss))
    raw_state_loss = wm_loss_dict.get("state_loss", torch.zeros_like(raw_wm_loss))
    raw_pg_loss = actor_loss_dict.get("pg_loss", torch.zeros_like(raw_wm_loss))
    raw_entropy_loss = actor_loss_dict.get("entropy_loss", torch.zeros_like(raw_wm_loss))

    # 安全检查
    for name, tensor in {
        "wm_loss_weighted": wm_loss_weighted,
        "actor_loss_weighted": actor_loss_weighted,
        "value_loss_weighted": value_loss_weighted,
        "imitation_loss_weighted": imitation_loss_weighted,
        "total_loss": total_loss,
        "raw_kl_loss": raw_kl_loss,
        "raw_state_loss": raw_state_loss,
        "raw_pg_loss": raw_pg_loss,
        "raw_entropy_loss": raw_entropy_loss,
    }.items():
        _ensure_scalar_tensor(tensor, name)

    return {
        "total_loss": total_loss,                          # scalar

        "wm_loss_weighted": wm_loss_weighted,              # scalar
        "actor_loss_weighted": actor_loss_weighted,        # scalar
        "value_loss_weighted": value_loss_weighted,        # scalar
        "imitation_loss_weighted": imitation_loss_weighted,# scalar

        "raw_wm_loss": raw_wm_loss,                        # scalar
        "raw_actor_loss": raw_actor_loss,                  # scalar
        "raw_value_loss": raw_value_loss,                  # scalar
        "raw_imitation_loss": raw_imitation_loss,          # scalar

        "raw_kl_loss": raw_kl_loss,                        # scalar
        "raw_state_loss": raw_state_loss,                  # scalar
        "raw_pg_loss": raw_pg_loss,                        # scalar
        "raw_entropy_loss": raw_entropy_loss,              # scalar
    }


# =========================================================
# Unit Test
# =========================================================
def _unit_test_total_loss():
    """
    最小可运行测试：
    1) 不带 imitation 的总损失聚合
    2) 带 imitation 的总损失聚合
    3) 标量检查
    4) 梯度反传检查
    """
    print("Running unit test for total_loss.py ...")

    torch.manual_seed(2037)

    # 构造带梯度的标量 loss
    wm_total = torch.tensor(1.5, requires_grad=True)
    actor_total = torch.tensor(0.7, requires_grad=True)
    value_total = torch.tensor(0.3, requires_grad=True)
    imitation = torch.tensor(0.2, requires_grad=True)

    wm_loss_dict = {
        "total_wm_loss": wm_total,
        "kl_loss": torch.tensor(0.9),
        "state_loss": torch.tensor(0.6),
    }

    actor_loss_dict = {
        "total_actor_loss": actor_total,
        "pg_loss": torch.tensor(0.72),
        "entropy_loss": torch.tensor(-0.02),
    }

    value_loss_dict = {
        "value_loss": value_total,
    }

    # -----------------------------
    # Case 1: 不带 imitation
    # -----------------------------
    cfg_no_im = TotalLossConfig(
        wm_weight=1.0,
        actor_weight=2.0,
        value_weight=3.0,
        imitation_weight=10.0,
        include_imitation=False,
    )

    outputs_no_im = aggregate_total_loss(
        wm_loss_dict=wm_loss_dict,
        actor_loss_dict=actor_loss_dict,
        value_loss_dict=value_loss_dict,
        imitation_loss=imitation,
        cfg=cfg_no_im,
    )

    expected_no_im = 1.0 * 1.5 + 2.0 * 0.7 + 3.0 * 0.3
    assert torch.allclose(
        outputs_no_im["total_loss"].detach(),
        torch.tensor(expected_no_im)
    ), "Total loss without imitation is incorrect."

    # -----------------------------
    # Case 2: 带 imitation
    # -----------------------------
    cfg_with_im = TotalLossConfig(
        wm_weight=1.0,
        actor_weight=2.0,
        value_weight=3.0,
        imitation_weight=4.0,
        include_imitation=True,
    )

    outputs_with_im = aggregate_total_loss(
        wm_loss_dict=wm_loss_dict,
        actor_loss_dict=actor_loss_dict,
        value_loss_dict=value_loss_dict,
        imitation_loss=imitation,
        cfg=cfg_with_im,
    )

    expected_with_im = 1.0 * 1.5 + 2.0 * 0.7 + 3.0 * 0.3 + 4.0 * 0.2
    assert torch.allclose(
        outputs_with_im["total_loss"].detach(),
        torch.tensor(expected_with_im)
    ), "Total loss with imitation is incorrect."

    # 标量检查
    for name, tensor in outputs_with_im.items():
        assert tensor.dim() == 0, f"{name} must be a scalar."
        assert torch.isfinite(tensor).all(), f"{name} contains NaN or Inf."

    # 梯度检查
    outputs_with_im["total_loss"].backward()

    assert wm_total.grad is not None, "Gradient missing for wm_total."
    assert actor_total.grad is not None, "Gradient missing for actor_total."
    assert value_total.grad is not None, "Gradient missing for value_total."
    assert imitation.grad is not None, "Gradient missing for imitation."

    print("✅ total_loss.py unit test passed.")
    print(f"total_loss(no_im):   {outputs_no_im['total_loss'].item():.6f}")
    print(f"total_loss(with_im): {outputs_with_im['total_loss'].item():.6f}")


if __name__ == "__main__":
    _unit_test_total_loss()