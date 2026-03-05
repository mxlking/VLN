# src/models/policy/critic_head.py

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CriticHeadConfig:
    """
    价值头配置。

    输入:
        - 单步状态: [B, state_dim]
        - 多步状态序列: [B, K, state_dim]

    输出:
        - value prediction（标量）
    """
    state_dim: int = 768
    hidden_dim: int = 512
    dropout: float = 0.1
    use_layer_norm: bool = True
    output_scale: float = 1.0
    # output_scale:
    # 某些设置下你可能希望 value 的初始尺度偏小，
    # 这里保留缩放开关，但默认不压缩。


class CriticHead(nn.Module):
    """
    从 latent state 预测 state value。

    支持：
    1) 单步输入: [B, D] -> [B]
    2) 多步输入: [B, K, D] -> [B, K]

    为什么和 reward head 分开：
    - reward 是即时信号
    - value 是长期回报估计
    两者语义不同，最好不要强行共享最后输出层。
    """
    def __init__(self, cfg: CriticHeadConfig):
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

        self.value_out = nn.Linear(cfg.hidden_dim, 1)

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
            value: [B]
        """
        if state.dim() != 2 or state.size(-1) != self.cfg.state_dim:
            raise ValueError(
                f"Expected state shape [B, {self.cfg.state_dim}], got {tuple(state.shape)}"
            )

        x = self.input_norm(state)
        x = self.mlp(x)
        value = self.value_out(x).squeeze(-1)  # [B]

        if self.cfg.output_scale != 1.0:
            value = value * self.cfg.output_scale

        return value

    def _forward_3d(self, state_seq: torch.Tensor) -> torch.Tensor:
        """
        处理多步输入。

        Args:
            state_seq: [B, K, D]

        Returns:
            value_seq: [B, K]
        """
        if state_seq.dim() != 3 or state_seq.size(-1) != self.cfg.state_dim:
            raise ValueError(
                f"Expected state_seq shape [B, K, {self.cfg.state_dim}], got {tuple(state_seq.shape)}"
            )

        B, K, D = state_seq.shape

        flat_state = state_seq.reshape(B * K, D)   # [B*K, D]
        flat_value = self._forward_2d(flat_state)  # [B*K]
        value_seq = flat_value.view(B, K)          # [B, K]
        return value_seq

    def forward(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            state:
                - [B, D]
                - [B, K, D]

        Returns:
            dict:
                if input is [B, D]:
                    value_pred: [B]
                if input is [B, K, D]:
                    value_pred_seq: [B, K]
        """
        if state.dim() == 2:
            value_pred = self._forward_2d(state)
            return {
                "value_pred": value_pred
            }
        elif state.dim() == 3:
            value_pred_seq = self._forward_3d(state)
            return {
                "value_pred_seq": value_pred_seq
            }
        else:
            raise ValueError(
                f"CriticHead only supports [B, D] or [B, K, D], got {tuple(state.shape)}"
            )


# =========================================================
# Unit Test
# =========================================================
def _unit_test_critic_head():
    """
    最小可运行测试：
    1) 单步输入 shape 检查
    2) 多步输入 shape 检查
    3) 数值稳定性
    4) 梯度反传检查
    """
    print("Running unit test for CriticHead...")

    torch.manual_seed(2030)

    B = 4
    K = 3
    state_dim = 768

    cfg = CriticHeadConfig(
        state_dim=state_dim,
        hidden_dim=512,
        dropout=0.1,
        use_layer_norm=True,
        output_scale=1.0,
    )

    model = CriticHead(cfg)

    # -----------------------------
    # Case 1: 单步输入
    # -----------------------------
    state = torch.randn(B, state_dim, requires_grad=True)
    out_single = model(state)

    assert "value_pred" in out_single, "Missing 'value_pred' in single-step output."
    value_pred = out_single["value_pred"]

    assert value_pred.shape == (B,), \
        f"value_pred shape mismatch: expected {(B,)}, got {tuple(value_pred.shape)}"
    assert torch.isfinite(value_pred).all(), "value_pred contains NaN or Inf."

    # -----------------------------
    # Case 2: 多步输入
    # -----------------------------
    state_seq = torch.randn(B, K, state_dim, requires_grad=True)
    out_seq = model(state_seq)

    assert "value_pred_seq" in out_seq, "Missing 'value_pred_seq' in sequence output."
    value_pred_seq = out_seq["value_pred_seq"]

    assert value_pred_seq.shape == (B, K), \
        f"value_pred_seq shape mismatch: expected {(B, K)}, got {tuple(value_pred_seq.shape)}"
    assert torch.isfinite(value_pred_seq).all(), "value_pred_seq contains NaN or Inf."

    # -----------------------------
    # 梯度反传检查
    # -----------------------------
    loss = value_pred.mean() + value_pred_seq.mean()
    loss.backward()

    grad_ok = model.value_out.weight.grad is not None
    assert grad_ok, "Gradient check failed for value_out.weight."
    assert torch.isfinite(model.value_out.weight.grad).all(), \
        "Gradient contains NaN or Inf."

    print("✅ CriticHead unit test passed.")
    print(f"value_pred shape:     {tuple(value_pred.shape)}")
    print(f"value_pred_seq shape: {tuple(value_pred_seq.shape)}")
    print(f"value_pred mean:      {value_pred.mean().item():.6f}")
    print(f"value_pred_seq std:   {value_pred_seq.std().item():.6f}")


if __name__ == "__main__":
    _unit_test_critic_head()