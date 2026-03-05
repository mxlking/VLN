# src/models/policy/reward_head.py

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RewardHeadConfig:
    """
    奖励头配置。

    输入通常来自：
    - world model 输出的 pred_state_seq: [B, K, state_dim]
    或
    - 某个单步 state: [B, state_dim]

    输出：
    - reward prediction（标量）
    """
    state_dim: int = 768
    hidden_dim: int = 512
    dropout: float = 0.1
    use_layer_norm: bool = True
    output_scale: float = 1.0
    # output_scale:
    # 可选的输出缩放系数。
    # 为什么保留这个：
    # - 某些 reward 范围较小（例如 [-1,1]）
    # - 有时直接约束输出尺度会让训练更稳
    # 默认先不限制，保持 1.0


class RewardHead(nn.Module):
    """
    从 latent state 预测即时奖励。

    支持两种输入：
    1) 单步状态: [B, D]
    2) 多步状态序列: [B, K, D]

    对于多步输入，按最后一维逐位置预测，输出 [B, K]。
    对于单步输入，输出 [B]。

    设计思路：
    - reward 是标量，网络应该轻量
    - 不要让 reward head 过强，否则它会过拟合而掩盖 world model 本身质量问题
    """
    def __init__(self, cfg: RewardHeadConfig):
        super().__init__()
        self.cfg = cfg

        self.input_norm = nn.LayerNorm(cfg.state_dim) if cfg.use_layer_norm else nn.Identity()

        self.mlp = nn.Sequential(
            nn.Linear(cfg.state_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        self.reward_out = nn.Linear(cfg.hidden_dim, 1)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _forward_2d(self, state: torch.Tensor) -> torch.Tensor:
        """
        处理单步输入。

        Args:
            state: [B, D]

        Returns:
            reward: [B]
        """
        if state.dim() != 2 or state.size(-1) != self.cfg.state_dim:
            raise ValueError(
                f"Expected state shape [B, {self.cfg.state_dim}], got {tuple(state.shape)}"
            )

        x = self.input_norm(state)
        x = self.mlp(x)
        reward = self.reward_out(x).squeeze(-1)  # [B]

        if self.cfg.output_scale != 1.0:
            reward = reward * self.cfg.output_scale

        return reward

    def _forward_3d(self, state_seq: torch.Tensor) -> torch.Tensor:
        """
        处理多步输入。

        Args:
            state_seq: [B, K, D]

        Returns:
            reward_seq: [B, K]
        """
        if state_seq.dim() != 3 or state_seq.size(-1) != self.cfg.state_dim:
            raise ValueError(
                f"Expected state_seq shape [B, K, {self.cfg.state_dim}], got {tuple(state_seq.shape)}"
            )

        B, K, D = state_seq.shape

        # 展平做共享 MLP，再 reshape 回来
        flat_state = state_seq.reshape(B * K, D)      # [B*K, D]
        flat_reward = self._forward_2d(flat_state)    # [B*K]
        reward_seq = flat_reward.view(B, K)           # [B, K]
        return reward_seq

    def forward(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            state:
                - [B, D]   单步状态
                - [B, K, D] 多步状态序列

        Returns:
            dict:
                if input is [B, D]:
                    reward_pred: [B]
                if input is [B, K, D]:
                    reward_pred_seq: [B, K]
        """
        if state.dim() == 2:
            reward_pred = self._forward_2d(state)
            return {
                "reward_pred": reward_pred
            }
        elif state.dim() == 3:
            reward_pred_seq = self._forward_3d(state)
            return {
                "reward_pred_seq": reward_pred_seq
            }
        else:
            raise ValueError(
                f"RewardHead only supports [B, D] or [B, K, D], got {tuple(state.shape)}"
            )


# =========================================================
# Unit Test
# =========================================================
def _unit_test_reward_head():
    """
    最小可运行测试：
    1) 单步输入 shape 检查
    2) 多步输入 shape 检查
    3) 数值稳定性
    4) 梯度反传检查
    """
    print("Running unit test for RewardHead...")

    torch.manual_seed(2029)

    B = 4
    K = 3
    state_dim = 768

    cfg = RewardHeadConfig(
        state_dim=state_dim,
        hidden_dim=512,
        dropout=0.1,
        use_layer_norm=True,
        output_scale=1.0,
    )

    model = RewardHead(cfg)

    # -----------------------------
    # Case 1: 单步输入
    # -----------------------------
    state = torch.randn(B, state_dim, requires_grad=True)
    out_single = model(state)

    assert "reward_pred" in out_single, "Missing 'reward_pred' in single-step output."
    reward_pred = out_single["reward_pred"]

    assert reward_pred.shape == (B,), \
        f"reward_pred shape mismatch: expected {(B,)}, got {tuple(reward_pred.shape)}"
    assert torch.isfinite(reward_pred).all(), "reward_pred contains NaN or Inf."

    # -----------------------------
    # Case 2: 多步输入
    # -----------------------------
    state_seq = torch.randn(B, K, state_dim, requires_grad=True)
    out_seq = model(state_seq)

    assert "reward_pred_seq" in out_seq, "Missing 'reward_pred_seq' in sequence output."
    reward_pred_seq = out_seq["reward_pred_seq"]

    assert reward_pred_seq.shape == (B, K), \
        f"reward_pred_seq shape mismatch: expected {(B, K)}, got {tuple(reward_pred_seq.shape)}"
    assert torch.isfinite(reward_pred_seq).all(), "reward_pred_seq contains NaN or Inf."

    # -----------------------------
    # 梯度反传检查
    # -----------------------------
    loss = reward_pred.mean() + reward_pred_seq.mean()
    loss.backward()

    grad_ok = model.reward_out.weight.grad is not None
    assert grad_ok, "Gradient check failed for reward_out.weight."
    assert torch.isfinite(model.reward_out.weight.grad).all(), \
        "Gradient contains NaN or Inf."

    print("✅ RewardHead unit test passed.")
    print(f"reward_pred shape:     {tuple(reward_pred.shape)}")
    print(f"reward_pred_seq shape: {tuple(reward_pred_seq.shape)}")
    print(f"reward_pred mean:      {reward_pred.mean().item():.6f}")
    print(f"reward_pred_seq std:   {reward_pred_seq.std().item():.6f}")


if __name__ == "__main__":
    _unit_test_reward_head()