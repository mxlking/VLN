# src/models/policy/action_head.py

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ActionHeadConfig:
    """
    动作头配置。

    这个模块负责：
    - 从当前 state_t 预测离散动作
    - 支持环境执行（硬动作）
    - 支持 imagination（可微动作）
    - 输出供 world model 使用的 action embedding
    """
    state_dim: int = 768
    action_dim: int = 4              # 例如: stop / forward / left / right
    action_emb_dim: int = 256        # 供 world model 使用的动作嵌入维度
    hidden_dim: int = 512            # 动作头内部 MLP 维度
    dropout: float = 0.1
    gumbel_temperature: float = 1.0  # Gumbel-Softmax 初始温度
    min_temperature: float = 0.1     # 防止温度降到过小导致训练不稳定
    use_layer_norm: bool = True


class ActionHead(nn.Module):
    """
    动作策略头（离散动作版）。

    输入:
        state_t: [B, state_dim]

    输出:
        action_logits: [B, action_dim]
        action_probs: [B, action_dim]
        gumbel_action: [B, action_dim]       # 可微近似 one-hot
        action_index: [B]                    # argmax 硬动作（用于环境执行）
        sampled_action_index: [B]            # multinomial 采样动作（可选）
        action_emb_from_probs: [B, action_emb_dim]
        action_emb_from_gumbel: [B, action_emb_dim]
        action_emb_from_hard: [B, action_emb_dim]

    Why output multiple forms:
    - 环境执行通常需要 int action id
    - world model 想象训练更适合可微 action representation
    - 调试时同时保留 hard / soft / gumbel 很有帮助
    """
    def __init__(self, cfg: ActionHeadConfig):
        super().__init__()
        self.cfg = cfg

        self.input_norm = nn.LayerNorm(cfg.state_dim) if cfg.use_layer_norm else nn.Identity()

        self.policy_mlp = nn.Sequential(
            nn.Linear(cfg.state_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        self.logits_head = nn.Linear(cfg.hidden_dim, cfg.action_dim)

        # 动作 embedding 矩阵：
        # 我们不直接对 one-hot 做线性层，而是显式维护一个 action embedding table
        # 这样语义更清晰，也更接近“离散动作 token”
        self.action_embedding = nn.Embedding(cfg.action_dim, cfg.action_emb_dim)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        nn.init.normal_(self.action_embedding.weight, mean=0.0, std=0.02)

    def _clamped_temperature(self, temperature: Optional[float]) -> float:
        """
        对温度做安全裁剪，避免过低温度导致梯度过尖锐 / 数值不稳。
        """
        if temperature is None:
            temperature = self.cfg.gumbel_temperature
        temperature = max(float(temperature), self.cfg.min_temperature)
        return temperature

    def _gumbel_softmax(
        self,
        logits: torch.Tensor,
        temperature: Optional[float] = None,
        hard: bool = False,
    ) -> torch.Tensor:
        """
        Gumbel-Softmax 采样。

        Args:
            logits: [B, action_dim]
            temperature: 温度
            hard: 若为 True，前向近似 one-hot，反向仍保留梯度（straight-through）

        Returns:
            y: [B, action_dim]
        """
        temperature = self._clamped_temperature(temperature)
        return F.gumbel_softmax(logits, tau=temperature, hard=hard, dim=-1)

    def _embed_soft_action(self, action_dist: torch.Tensor) -> torch.Tensor:
        """
        用概率分布对离散动作 embedding 做加权求和。

        Args:
            action_dist: [B, action_dim]

        Returns:
            action_emb: [B, action_emb_dim]

        Why:
        - 对 soft action / gumbel action，这种方式最自然
        - 可微
        - 比先 argmax 再 lookup 更适合 imagination
        """
        if action_dist.dim() != 2 or action_dist.size(-1) != self.cfg.action_dim:
            raise ValueError(
                f"Expected action_dist shape [B, {self.cfg.action_dim}], got {tuple(action_dist.shape)}"
            )

        # action embedding table: [A, E]
        emb_table = self.action_embedding.weight  # [action_dim, action_emb_dim]
        action_emb = torch.matmul(action_dist, emb_table)  # [B, E]
        return action_emb

    def _embed_hard_action(self, action_index: torch.Tensor) -> torch.Tensor:
        """
        对硬动作 id 做 embedding lookup。

        Args:
            action_index: [B]

        Returns:
            action_emb: [B, action_emb_dim]
        """
        if action_index.dim() != 1:
            raise ValueError(f"Expected action_index shape [B], got {tuple(action_index.shape)}")
        return self.action_embedding(action_index)

    def forward(
        self,
        state_t: torch.Tensor,
        temperature: Optional[float] = None,
        sample_actions: bool = True,
        gumbel_hard: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            state_t: [B, state_dim]
            temperature: 可选覆盖 Gumbel 温度
            sample_actions: 是否从 softmax 分布中采样一个离散动作（用于探索）
            gumbel_hard: 是否使用 straight-through one-hot gumbel

        Returns:
            dict:
                action_logits: [B, A]
                action_probs: [B, A]
                gumbel_action: [B, A]
                action_index: [B]            (argmax)
                sampled_action_index: [B]    (sampled)
                action_emb_from_probs: [B, E]
                action_emb_from_gumbel: [B, E]
                action_emb_from_hard: [B, E]
        """
        if state_t.dim() != 2 or state_t.size(-1) != self.cfg.state_dim:
            raise ValueError(
                f"Expected state_t shape [B, {self.cfg.state_dim}], got {tuple(state_t.shape)}"
            )

        # [B, state_dim] -> [B, hidden_dim]
        x = self.input_norm(state_t)
        x = self.policy_mlp(x)

        # [B, action_dim]
        action_logits = self.logits_head(x)

        # 标准 softmax 概率（真实分布）
        action_probs = F.softmax(action_logits, dim=-1)

        # Gumbel-Softmax（用于 imagination / differentiable rollout）
        gumbel_action = self._gumbel_softmax(
            logits=action_logits,
            temperature=temperature,
            hard=gumbel_hard,
        )

        # 环境执行通常会取 argmax（greedy）
        action_index = torch.argmax(action_logits, dim=-1)  # [B]

        # 也支持从策略分布中采样（训练中更像探索）
        if sample_actions:
            sampled_action_index = torch.multinomial(action_probs, num_samples=1).squeeze(-1)
        else:
            sampled_action_index = action_index

        # 三种动作 embedding：
        # 1) softmax probs -> 可微，较平滑
        action_emb_from_probs = self._embed_soft_action(action_probs)

        # 2) gumbel action -> 可微，且更接近 one-hot，适合想象 rollout
        action_emb_from_gumbel = self._embed_soft_action(gumbel_action)

        # 3) hard action index -> 真实环境执行更直接
        action_emb_from_hard = self._embed_hard_action(action_index)

        return {
            "action_logits": action_logits,                 # [B, A]
            "action_probs": action_probs,                   # [B, A]
            "gumbel_action": gumbel_action,                 # [B, A]
            "action_index": action_index,                   # [B]
            "sampled_action_index": sampled_action_index,   # [B]
            "action_emb_from_probs": action_emb_from_probs,     # [B, E]
            "action_emb_from_gumbel": action_emb_from_gumbel,   # [B, E]
            "action_emb_from_hard": action_emb_from_hard,       # [B, E]
        }


# =========================================================
# Unit Test
# =========================================================
def _unit_test_action_head():
    """
    最小可运行测试：
    1) shape 检查
    2) 概率合法性检查
    3) Gumbel 输出检查
    4) 数值稳定性
    5) 梯度反传检查
    """
    print("Running unit test for ActionHead...")

    torch.manual_seed(2027)

    B = 5
    state_dim = 768
    action_dim = 4
    action_emb_dim = 256

    cfg = ActionHeadConfig(
        state_dim=state_dim,
        action_dim=action_dim,
        action_emb_dim=action_emb_dim,
        hidden_dim=512,
        dropout=0.1,
        gumbel_temperature=1.0,
        min_temperature=0.1,
        use_layer_norm=True,
    )

    model = ActionHead(cfg)

    # 构造伪状态
    state_t = torch.randn(B, state_dim, requires_grad=True)

    outputs = model(
        state_t=state_t,
        temperature=0.8,
        sample_actions=True,
        gumbel_hard=False,
    )

    action_logits = outputs["action_logits"]
    action_probs = outputs["action_probs"]
    gumbel_action = outputs["gumbel_action"]
    action_index = outputs["action_index"]
    sampled_action_index = outputs["sampled_action_index"]
    action_emb_from_probs = outputs["action_emb_from_probs"]
    action_emb_from_gumbel = outputs["action_emb_from_gumbel"]
    action_emb_from_hard = outputs["action_emb_from_hard"]

    # 1) shape 检查
    assert action_logits.shape == (B, action_dim), \
        f"action_logits shape mismatch: got {tuple(action_logits.shape)}"
    assert action_probs.shape == (B, action_dim), \
        f"action_probs shape mismatch: got {tuple(action_probs.shape)}"
    assert gumbel_action.shape == (B, action_dim), \
        f"gumbel_action shape mismatch: got {tuple(gumbel_action.shape)}"
    assert action_index.shape == (B,), \
        f"action_index shape mismatch: got {tuple(action_index.shape)}"
    assert sampled_action_index.shape == (B,), \
        f"sampled_action_index shape mismatch: got {tuple(sampled_action_index.shape)}"
    assert action_emb_from_probs.shape == (B, action_emb_dim), \
        f"action_emb_from_probs shape mismatch: got {tuple(action_emb_from_probs.shape)}"
    assert action_emb_from_gumbel.shape == (B, action_emb_dim), \
        f"action_emb_from_gumbel shape mismatch: got {tuple(action_emb_from_gumbel.shape)}"
    assert action_emb_from_hard.shape == (B, action_emb_dim), \
        f"action_emb_from_hard shape mismatch: got {tuple(action_emb_from_hard.shape)}"

    # 2) softmax 概率检查：每行和应接近 1
    probs_sum = action_probs.sum(dim=-1)
    assert torch.allclose(probs_sum, torch.ones_like(probs_sum), atol=1e-5), \
        "action_probs rows do not sum to 1."

    # 3) gumbel 输出也应是概率分布（hard=False 时是 soft simplex）
    gumbel_sum = gumbel_action.sum(dim=-1)
    assert torch.allclose(gumbel_sum, torch.ones_like(gumbel_sum), atol=1e-5), \
        "gumbel_action rows do not sum to 1."

    # 4) index 范围检查
    assert ((action_index >= 0) & (action_index < action_dim)).all(), \
        "action_index out of valid range."
    assert ((sampled_action_index >= 0) & (sampled_action_index < action_dim)).all(), \
        "sampled_action_index out of valid range."

    # 5) 数值稳定性
    for name, tensor in outputs.items():
        if torch.is_tensor(tensor):
            assert torch.isfinite(tensor).all(), f"{name} contains NaN or Inf."

    # 6) 反向传播检查
    loss = (
        action_logits.mean()
        + action_probs.mean()
        + gumbel_action.mean()
        + action_emb_from_probs.mean()
        + action_emb_from_gumbel.mean()
    )
    loss.backward()

    grad_ok = model.logits_head.weight.grad is not None
    assert grad_ok, "Gradient check failed for logits_head.weight."
    assert torch.isfinite(model.logits_head.weight.grad).all(), \
        "Gradient contains NaN or Inf."

    print("✅ ActionHead unit test passed.")
    print(f"action_logits shape:         {tuple(action_logits.shape)}")
    print(f"action_probs shape:          {tuple(action_probs.shape)}")
    print(f"gumbel_action shape:         {tuple(gumbel_action.shape)}")
    print(f"action_emb_from_gumbel shape:{tuple(action_emb_from_gumbel.shape)}")
    print(f"mean action entropy:         {(-(action_probs * (action_probs.clamp_min(1e-8).log())).sum(dim=-1)).mean().item():.6f}")


if __name__ == "__main__":
    _unit_test_action_head()