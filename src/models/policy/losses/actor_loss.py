# src/models/policy/losses/actor_loss.py

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn.functional as F


@dataclass
class ActorLossConfig:
    """
    Actor loss 配置。

    entropy_weight:
        熵正则权重，用于鼓励探索、防止策略过快塌缩

    advantage_clip:
        可选的 advantage 裁剪阈值
        若为 None，则不裁剪
        裁剪有时能提升训练稳定性，特别是 early stage

    detach_advantages:
        是否对 advantages detach
        默认 True，因为 advantage 通常被视为 actor 的外部训练信号，
        不希望 actor loss 反向穿过 return 计算链条污染 critic / returns

    use_sampled_actions:
        True: 用 sampled_action_index_seq 计算 log-prob（更像探索）
        False: 用 argmax_action_index_seq（更偏贪心）
        一般建议 True
    """
    entropy_weight: float = 1e-3
    advantage_clip: Optional[float] = None
    detach_advantages: bool = True
    use_sampled_actions: bool = True


def _validate_actor_shapes(
    action_logits_seq: torch.Tensor,
    action_probs_seq: torch.Tensor,
    action_index_seq: torch.Tensor,
    advantages: torch.Tensor,
) -> None:
    """
    检查 actor loss 相关输入 shape。

    期望：
        action_logits_seq: [B, H, A]
        action_probs_seq: [B, H, A]
        action_index_seq: [B, H]
        advantages: [B, H]
    """
    if action_logits_seq.dim() != 3:
        raise ValueError(
            f"Expected action_logits_seq shape [B, H, A], got {tuple(action_logits_seq.shape)}"
        )
    if action_probs_seq.dim() != 3:
        raise ValueError(
            f"Expected action_probs_seq shape [B, H, A], got {tuple(action_probs_seq.shape)}"
        )
    if action_logits_seq.shape != action_probs_seq.shape:
        raise ValueError(
            f"action_logits_seq and action_probs_seq must have same shape, "
            f"got {tuple(action_logits_seq.shape)} vs {tuple(action_probs_seq.shape)}"
        )

    B, H, A = action_logits_seq.shape

    if action_index_seq.shape != (B, H):
        raise ValueError(
            f"Expected action_index_seq shape {(B, H)}, got {tuple(action_index_seq.shape)}"
        )
    if advantages.shape != (B, H):
        raise ValueError(
            f"Expected advantages shape {(B, H)}, got {tuple(advantages.shape)}"
        )


def compute_categorical_entropy(
    action_probs_seq: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    计算分类策略的逐步熵。

    Args:
        action_probs_seq: [B, H, A]

    Returns:
        entropy_seq: [B, H]
    """
    if action_probs_seq.dim() != 3:
        raise ValueError(
            f"Expected action_probs_seq shape [B, H, A], got {tuple(action_probs_seq.shape)}"
        )

    log_probs = torch.log(action_probs_seq.clamp_min(eps))
    entropy_seq = -(action_probs_seq * log_probs).sum(dim=-1)  # [B, H]
    return entropy_seq


def compute_log_prob_of_actions(
    action_logits_seq: torch.Tensor,
    action_index_seq: torch.Tensor,
) -> torch.Tensor:
    """
    计算给定动作索引在当前策略下的 log probability。

    Args:
        action_logits_seq: [B, H, A]
        action_index_seq: [B, H]

    Returns:
        selected_log_probs: [B, H]
    """
    if action_logits_seq.dim() != 3:
        raise ValueError(
            f"Expected action_logits_seq shape [B, H, A], got {tuple(action_logits_seq.shape)}"
        )

    B, H, A = action_logits_seq.shape
    if action_index_seq.shape != (B, H):
        raise ValueError(
            f"Expected action_index_seq shape {(B, H)}, got {tuple(action_index_seq.shape)}"
        )

    log_probs = F.log_softmax(action_logits_seq, dim=-1)  # [B, H, A]

    # gather 需要 index shape 为 [B, H, 1]
    selected_log_probs = log_probs.gather(
        dim=-1,
        index=action_index_seq.unsqueeze(-1)
    ).squeeze(-1)  # [B, H]

    return selected_log_probs


def compute_actor_loss(
    action_logits_seq: torch.Tensor,
    action_probs_seq: torch.Tensor,
    sampled_action_index_seq: torch.Tensor,
    argmax_action_index_seq: torch.Tensor,
    advantages: torch.Tensor,
    cfg: Optional[ActorLossConfig] = None,
) -> Dict[str, torch.Tensor]:
    """
    计算 actor 的 policy gradient 风格损失。

    基础形式：
        L_pg = - E[ log pi(a_t | s_t) * A_t ]

    同时可加熵正则：
        L_actor = L_pg - entropy_weight * E[ H(pi_t) ]

    注意：
    - advantages 通常来自 imagined returns
    - 这使得 actor 虽然采用 PG 形式，但训练信号来自 world model imagination，
      因而仍然属于你这套系统的“强耦合”训练方式

    Args:
        action_logits_seq: [B, H, A]
        action_probs_seq: [B, H, A]
        sampled_action_index_seq: [B, H]
        argmax_action_index_seq: [B, H]
        advantages: [B, H]
        cfg: ActorLossConfig

    Returns:
        dict:
            selected_log_probs: [B, H]
            entropy_seq: [B, H]
            pg_loss: scalar
            entropy_loss: scalar   # 这里定义为负熵奖励项，方便看清总损失构成
            total_actor_loss: scalar
    """
    if cfg is None:
        cfg = ActorLossConfig()

    # 选择用 sampled action 还是 argmax action
    action_index_seq = sampled_action_index_seq if cfg.use_sampled_actions else argmax_action_index_seq

    _validate_actor_shapes(
        action_logits_seq=action_logits_seq,
        action_probs_seq=action_probs_seq,
        action_index_seq=action_index_seq,
        advantages=advantages,
    )

    if cfg.detach_advantages:
        advantages = advantages.detach()

    if cfg.advantage_clip is not None:
        advantages = advantages.clamp(
            min=-cfg.advantage_clip,
            max=cfg.advantage_clip
        )

    selected_log_probs = compute_log_prob_of_actions(
        action_logits_seq=action_logits_seq,
        action_index_seq=action_index_seq,
    )  # [B, H]

    entropy_seq = compute_categorical_entropy(
        action_probs_seq=action_probs_seq
    )  # [B, H]

    # Policy gradient loss
    # maximize logpi * A  <=> minimize -(logpi * A)
    pg_loss = -(selected_log_probs * advantages).mean()

    # 熵正则项：我们希望“奖励高熵”，所以总损失里是减去 entropy_weight * entropy
    entropy_bonus = entropy_seq.mean()
    entropy_loss = -cfg.entropy_weight * entropy_bonus

    total_actor_loss = pg_loss + entropy_loss

    return {
        "selected_log_probs": selected_log_probs,  # [B, H]
        "entropy_seq": entropy_seq,                # [B, H]
        "pg_loss": pg_loss,                        # scalar
        "entropy_loss": entropy_loss,              # scalar
        "total_actor_loss": total_actor_loss,      # scalar
    }


# =========================================================
# Unit Test
# =========================================================
def _unit_test_actor_loss():
    """
    最小可运行测试：
    1) shape 检查
    2) 标量 loss 检查
    3) 数值稳定性
    4) 梯度反传检查
    """
    print("Running unit test for actor_loss.py ...")

    torch.manual_seed(2035)

    B = 4
    H = 3
    A = 5

    # 构造假策略输出（需要梯度）
    action_logits_seq = torch.randn(B, H, A, requires_grad=True)
    action_probs_seq = torch.softmax(action_logits_seq, dim=-1)

    # 构造假动作索引
    sampled_action_index_seq = torch.randint(low=0, high=A, size=(B, H))
    argmax_action_index_seq = torch.argmax(action_logits_seq.detach(), dim=-1)

    # 构造假 advantage
    advantages = torch.randn(B, H)

    cfg = ActorLossConfig(
        entropy_weight=1e-3,
        advantage_clip=2.0,
        detach_advantages=True,
        use_sampled_actions=True,
    )

    outputs = compute_actor_loss(
        action_logits_seq=action_logits_seq,
        action_probs_seq=action_probs_seq,
        sampled_action_index_seq=sampled_action_index_seq,
        argmax_action_index_seq=argmax_action_index_seq,
        advantages=advantages,
        cfg=cfg,
    )

    # shape checks
    assert outputs["selected_log_probs"].shape == (B, H), \
        f"selected_log_probs shape mismatch: got {tuple(outputs['selected_log_probs'].shape)}"
    assert outputs["entropy_seq"].shape == (B, H), \
        f"entropy_seq shape mismatch: got {tuple(outputs['entropy_seq'].shape)}"

    # scalar checks
    assert outputs["pg_loss"].dim() == 0, "pg_loss must be a scalar."
    assert outputs["entropy_loss"].dim() == 0, "entropy_loss must be a scalar."
    assert outputs["total_actor_loss"].dim() == 0, "total_actor_loss must be a scalar."

    # numerical stability
    for name, tensor in outputs.items():
        assert torch.isfinite(tensor).all(), f"{name} contains NaN or Inf."

    # backward
    outputs["total_actor_loss"].backward()

    assert action_logits_seq.grad is not None, "Gradient missing for action_logits_seq."
    assert torch.isfinite(action_logits_seq.grad).all(), "action_logits_seq.grad contains NaN or Inf."

    print("✅ actor_loss.py unit test passed.")
    print(f"pg_loss:           {outputs['pg_loss'].item():.6f}")
    print(f"entropy_loss:      {outputs['entropy_loss'].item():.6f}")
    print(f"total_actor_loss:  {outputs['total_actor_loss'].item():.6f}")


if __name__ == "__main__":
    _unit_test_actor_loss()