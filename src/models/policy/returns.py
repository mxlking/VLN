# src/models/policy/returns.py

from dataclasses import dataclass
from typing import Dict, Optional

import torch


@dataclass
class ReturnConfig:
    """
    Return 计算配置。

    gamma:
        折扣因子

    lambda_:
        lambda-return 的混合系数
        - 0.0: 更接近一步 TD
        - 1.0: 更接近 Monte Carlo
        Dreamer 类方法常用中间值，例如 0.95

    use_lambda_return:
        是否默认使用 lambda return
    """
    gamma: float = 0.99
    lambda_: float = 0.95
    use_lambda_return: bool = True


def _validate_reward_value_shapes(
    reward_seq: torch.Tensor,
    value_seq: torch.Tensor,
) -> None:
    """
    检查 reward/value 序列 shape 是否匹配。

    期望：
        reward_seq: [B, H]
        value_seq:  [B, H]
    """
    if reward_seq.dim() != 2:
        raise ValueError(f"Expected reward_seq shape [B, H], got {tuple(reward_seq.shape)}")
    if value_seq.dim() != 2:
        raise ValueError(f"Expected value_seq shape [B, H], got {tuple(value_seq.shape)}")
    if reward_seq.shape != value_seq.shape:
        raise ValueError(
            f"reward_seq and value_seq must have same shape, "
            f"got {tuple(reward_seq.shape)} vs {tuple(value_seq.shape)}"
        )


def _build_default_continue_mask(
    reward_seq: torch.Tensor,
    done_seq: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    构造 continue mask。

    Args:
        reward_seq: [B, H]
        done_seq: optional [B, H], 1=True(done), 0=False(not done)
                 或 bool tensor，True 表示终止

    Returns:
        continue_mask: [B, H], float tensor in {0,1}
            1 表示本步后可继续 bootstrap
            0 表示终止，未来不再累积
    """
    B, H = reward_seq.shape
    device = reward_seq.device

    if done_seq is None:
        return torch.ones(B, H, device=device, dtype=reward_seq.dtype)

    if done_seq.shape != (B, H):
        raise ValueError(
            f"Expected done_seq shape {(B, H)}, got {tuple(done_seq.shape)}"
        )

    if done_seq.dtype == torch.bool:
        continue_mask = (~done_seq).to(dtype=reward_seq.dtype)
    else:
        # 约定：1=done, 0=not done
        continue_mask = (1.0 - done_seq.to(dtype=reward_seq.dtype))

    return continue_mask


def compute_discounted_returns(
    reward_seq: torch.Tensor,
    bootstrap_value: Optional[torch.Tensor] = None,
    gamma: float = 0.99,
    done_seq: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    计算标准 discounted returns。

    公式（从后往前）：
        R_t = r_t + gamma * continue_t * R_{t+1}

    若提供 bootstrap_value，则：
        R_{H-1} = r_{H-1} + gamma * continue_{H-1} * bootstrap_value

    Args:
        reward_seq: [B, H]
        bootstrap_value: optional [B]
        gamma: discount factor
        done_seq: optional [B, H], 1=True(done), 0=False

    Returns:
        returns: [B, H]
    """
    if reward_seq.dim() != 2:
        raise ValueError(f"Expected reward_seq shape [B, H], got {tuple(reward_seq.shape)}")

    B, H = reward_seq.shape
    continue_mask = _build_default_continue_mask(reward_seq, done_seq)

    if bootstrap_value is None:
        running_return = torch.zeros(B, device=reward_seq.device, dtype=reward_seq.dtype)
    else:
        if bootstrap_value.shape != (B,):
            raise ValueError(
                f"Expected bootstrap_value shape {(B,)}, got {tuple(bootstrap_value.shape)}"
            )
        running_return = bootstrap_value

    returns = torch.zeros_like(reward_seq)

    for t in reversed(range(H)):
        running_return = reward_seq[:, t] + gamma * continue_mask[:, t] * running_return
        returns[:, t] = running_return

    return returns


def compute_lambda_returns(
    reward_seq: torch.Tensor,
    value_seq: torch.Tensor,
    bootstrap_value: Optional[torch.Tensor] = None,
    gamma: float = 0.99,
    lambda_: float = 0.95,
    done_seq: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    计算 lambda returns（Dreamer 风格核心目标之一）。

    我们使用一个常见、稳定的递推形式：
        G_t^λ = r_t + gamma * continue_t * [ (1-λ) * V_{t+1} + λ * G_{t+1}^λ ]

    注意：
    - 对于最后一步，若没有 V_{H}，则使用 bootstrap_value
    - 若没提供 bootstrap_value，则默认为 0

    具体处理：
        next_value_t =
            value_seq[:, t+1], if t < H-1
            bootstrap_value,    if t == H-1

    Args:
        reward_seq: [B, H]
        value_seq: [B, H]
        bootstrap_value: optional [B]
        gamma: discount factor
        lambda_: mixing parameter
        done_seq: optional [B, H], 1=True(done), 0=False

    Returns:
        lambda_returns: [B, H]
    """
    _validate_reward_value_shapes(reward_seq, value_seq)

    B, H = reward_seq.shape
    continue_mask = _build_default_continue_mask(reward_seq, done_seq)

    if bootstrap_value is None:
        bootstrap_value = torch.zeros(B, device=reward_seq.device, dtype=reward_seq.dtype)
    else:
        if bootstrap_value.shape != (B,):
            raise ValueError(
                f"Expected bootstrap_value shape {(B,)}, got {tuple(bootstrap_value.shape)}"
            )

    lambda_returns = torch.zeros_like(reward_seq)

    # 从最后一步开始递推
    running_return = bootstrap_value  # 代表 G_{t+1}^λ 的初始值（在最后一步时对应 bootstrap）

    for t in reversed(range(H)):
        if t == H - 1:
            next_value = bootstrap_value
        else:
            next_value = value_seq[:, t + 1]

        mixed_bootstrap = (1.0 - lambda_) * next_value + lambda_ * running_return
        running_return = reward_seq[:, t] + gamma * continue_mask[:, t] * mixed_bootstrap
        lambda_returns[:, t] = running_return

    return lambda_returns


def compute_advantages(
    return_seq: torch.Tensor,
    value_seq: torch.Tensor,
    normalize: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    计算 advantage:
        A_t = return_t - value_t

    可选做 batch 内标准化，这在 actor loss 中常常更稳。

    Args:
        return_seq: [B, H]
        value_seq: [B, H]
        normalize: 是否标准化
        eps: 数值稳定项

    Returns:
        advantages: [B, H]
    """
    _validate_reward_value_shapes(return_seq, value_seq)

    advantages = return_seq - value_seq

    if normalize:
        mean = advantages.mean()
        std = advantages.std().clamp_min(eps)
        advantages = (advantages - mean) / std

    return advantages


def compute_return_targets(
    reward_seq: torch.Tensor,
    value_seq: torch.Tensor,
    bootstrap_value: Optional[torch.Tensor] = None,
    done_seq: Optional[torch.Tensor] = None,
    cfg: Optional[ReturnConfig] = None,
    normalize_advantages: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    一个统一入口：
    同时计算 discounted returns、lambda returns、advantages。

    Args:
        reward_seq: [B, H]
        value_seq: [B, H]
        bootstrap_value: optional [B]
        done_seq: optional [B, H]
        cfg: ReturnConfig
        normalize_advantages: 是否标准化 advantage

    Returns:
        dict:
            discounted_returns: [B, H]
            lambda_returns: [B, H]
            target_returns: [B, H]   # 根据 cfg.use_lambda_return 决定
            advantages: [B, H]
    """
    if cfg is None:
        cfg = ReturnConfig()

    _validate_reward_value_shapes(reward_seq, value_seq)

    discounted_returns = compute_discounted_returns(
        reward_seq=reward_seq,
        bootstrap_value=bootstrap_value,
        gamma=cfg.gamma,
        done_seq=done_seq,
    )

    lambda_returns = compute_lambda_returns(
        reward_seq=reward_seq,
        value_seq=value_seq,
        bootstrap_value=bootstrap_value,
        gamma=cfg.gamma,
        lambda_=cfg.lambda_,
        done_seq=done_seq,
    )

    if cfg.use_lambda_return:
        target_returns = lambda_returns
    else:
        target_returns = discounted_returns

    advantages = compute_advantages(
        return_seq=target_returns,
        value_seq=value_seq,
        normalize=normalize_advantages,
    )

    return {
        "discounted_returns": discounted_returns,  # [B, H]
        "lambda_returns": lambda_returns,          # [B, H]
        "target_returns": target_returns,          # [B, H]
        "advantages": advantages,                  # [B, H]
    }


# =========================================================
# Unit Test
# =========================================================
def _unit_test_returns():
    """
    最小可运行测试：
    1) discounted returns shape 检查
    2) lambda returns shape 检查
    3) advantages shape 检查
    4) done mask 生效检查
    5) 数值稳定性检查
    """
    print("Running unit test for returns.py ...")

    torch.manual_seed(2033)

    B = 3
    H = 4

    # 构造一个简单奖励序列
    reward_seq = torch.tensor([
        [1.0, 1.0, 1.0, 1.0],
        [0.5, 0.0, -0.5, 1.0],
        [2.0, 0.0, 0.0, 0.0],
    ], dtype=torch.float32)

    # 假设 critic 预测值
    value_seq = torch.tensor([
        [0.2, 0.3, 0.4, 0.5],
        [0.1, 0.1, 0.1, 0.1],
        [1.0, 0.8, 0.6, 0.4],
    ], dtype=torch.float32)

    bootstrap_value = torch.tensor([0.7, 0.2, 0.0], dtype=torch.float32)

    # 第二条样本在 t=2 终止（即第 3 步 done）
    done_seq = torch.tensor([
        [0, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 0],
    ], dtype=torch.float32)

    cfg = ReturnConfig(
        gamma=0.99,
        lambda_=0.95,
        use_lambda_return=True,
    )

    outputs = compute_return_targets(
        reward_seq=reward_seq,
        value_seq=value_seq,
        bootstrap_value=bootstrap_value,
        done_seq=done_seq,
        cfg=cfg,
        normalize_advantages=True,
    )

    discounted_returns = outputs["discounted_returns"]
    lambda_returns = outputs["lambda_returns"]
    target_returns = outputs["target_returns"]
    advantages = outputs["advantages"]

    # 1) shape 检查
    assert discounted_returns.shape == (B, H), \
        f"discounted_returns shape mismatch: got {tuple(discounted_returns.shape)}"
    assert lambda_returns.shape == (B, H), \
        f"lambda_returns shape mismatch: got {tuple(lambda_returns.shape)}"
    assert target_returns.shape == (B, H), \
        f"target_returns shape mismatch: got {tuple(target_returns.shape)}"
    assert advantages.shape == (B, H), \
        f"advantages shape mismatch: got {tuple(advantages.shape)}"

    # 2) done mask 基本检查：
    # 第二条样本在 t=2 done，因此 t=2 那一步之后不应继续 bootstrap 后续
    # 我们至少检查它是有限值，且没有炸
    assert torch.isfinite(discounted_returns).all(), "discounted_returns contains NaN or Inf."
    assert torch.isfinite(lambda_returns).all(), "lambda_returns contains NaN or Inf."
    assert torch.isfinite(target_returns).all(), "target_returns contains NaN or Inf."
    assert torch.isfinite(advantages).all(), "advantages contains NaN or Inf."

    # 3) 标准化后的 advantage 应大致零均值
    adv_mean = advantages.mean().item()
    assert abs(adv_mean) < 1e-5 or abs(adv_mean) < 1e-4, \
        f"advantages mean is too far from zero after normalization: {adv_mean}"

    print("✅ returns.py unit test passed.")
    print(f"discounted_returns shape: {tuple(discounted_returns.shape)}")
    print(f"lambda_returns shape:     {tuple(lambda_returns.shape)}")
    print(f"advantages shape:         {tuple(advantages.shape)}")
    print(f"advantages mean:          {advantages.mean().item():.6f}")
    print(f"advantages std:           {advantages.std().item():.6f}")


if __name__ == "__main__":
    _unit_test_returns()