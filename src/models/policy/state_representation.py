# src/models/policy/state_representation.py

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class StateRepresentationConfig:
    """
    当前状态表示模块配置。

    这个模块的职责是：
    - 输入 backbone 输出的 deterministic context h_t
    - 构造 stochastic posterior (mu, logvar)
    - 采样 z_t
    - 融合得到最终 state_t，供 actor / WM / critic 使用
    """
    hidden_dim: int = 768          # 输入 h_t 的维度（来自 backbone）
    latent_dim: int = 256          # stochastic latent z_t 的维度
    state_dim: int = 768           # 最终输出 state_t 的维度（建议和主干 hidden 对齐，便于后续模块统一）
    dropout: float = 0.1
    min_logvar: float = -6.0       # 限制方差下界，避免 sigma 过小导致数值不稳定
    max_logvar: float = 2.0        # 限制方差上界，避免 sigma 爆炸
    use_layer_norm: bool = True
    fusion_type: str = "concat"    # "concat" or "add"
    # 说明：
    # - concat: state_t = proj([h_t, z_t])，最通用、最稳
    # - add:    仅当 latent_dim == hidden_dim 时有意义


class StochasticPosteriorHead(nn.Module):
    """
    从 deterministic context h_t 预测 posterior 分布参数：
        q(z_t | h_t)

    输出：
    - posterior_mu
    - posterior_logvar

    Why:
    你现在没有显式 observation decoder，所以最合理的最小设计是：
    直接从 backbone 的当前上下文 h_t 建 posterior。
    这已经足够支撑：
    - stochastic current state
    - reparameterization trick
    - 后续与 world model prior 做 KL 对齐
    """
    def __init__(self, cfg: StateRepresentationConfig):
        super().__init__()
        self.cfg = cfg

        self.net = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.mu_head = nn.Linear(cfg.hidden_dim, cfg.latent_dim)
        self.logvar_head = nn.Linear(cfg.hidden_dim, cfg.latent_dim)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, h_t: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            h_t: [B, H]

        Returns:
            dict:
                posterior_mu: [B, Z]
                posterior_logvar: [B, Z]
        """
        if h_t.dim() != 2:
            raise ValueError(f"Expected h_t shape [B, H], got {tuple(h_t.shape)}")
        if h_t.size(-1) != self.cfg.hidden_dim:
            raise ValueError(
                f"Input dim mismatch: expected hidden_dim={self.cfg.hidden_dim}, got {h_t.size(-1)}"
            )

        x = self.net(h_t)
        posterior_mu = self.mu_head(x)          # [B, Z]
        posterior_logvar = self.logvar_head(x)  # [B, Z]

        # 裁剪 logvar，防止 sigma 数值不稳定
        posterior_logvar = posterior_logvar.clamp(
            min=self.cfg.min_logvar,
            max=self.cfg.max_logvar
        )

        return {
            "posterior_mu": posterior_mu,
            "posterior_logvar": posterior_logvar,
        }


class StateFusion(nn.Module):
    """
    把 deterministic context h_t 和 stochastic latent z_t 融合成最终状态 state_t。

    为什么需要这一步：
    - 只用 z_t：可能丢掉 backbone 中丰富的上下文语义
    - 只用 h_t：又退化回 deterministic policy
    - 最稳妥的方式是保留两者信息，再映射到统一 state_dim

    默认推荐：
        fusion_type = "concat"
    即：
        state_t = MLP([h_t, z_t])

    这样最通用，不要求 hidden_dim == latent_dim。
    """
    def __init__(self, cfg: StateRepresentationConfig):
        super().__init__()
        self.cfg = cfg

        if cfg.fusion_type not in ("concat", "add"):
            raise ValueError(
                f"Unsupported fusion_type={cfg.fusion_type}, expected 'concat' or 'add'."
            )

        if cfg.fusion_type == "concat":
            in_dim = cfg.hidden_dim + cfg.latent_dim
        else:
            # add 模式要求维度一致
            if cfg.hidden_dim != cfg.latent_dim:
                raise ValueError(
                    "fusion_type='add' requires hidden_dim == latent_dim, "
                    f"but got hidden_dim={cfg.hidden_dim}, latent_dim={cfg.latent_dim}"
                )
            in_dim = cfg.hidden_dim

        self.pre_norm = nn.LayerNorm(in_dim) if cfg.use_layer_norm else nn.Identity()

        self.fuse = nn.Sequential(
            nn.Linear(in_dim, cfg.state_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.state_dim, cfg.state_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        self.out_norm = nn.LayerNorm(cfg.state_dim) if cfg.use_layer_norm else nn.Identity()

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, h_t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h_t: [B, H]
            z_t: [B, Z]

        Returns:
            state_t: [B, state_dim]
        """
        if h_t.dim() != 2:
            raise ValueError(f"Expected h_t shape [B, H], got {tuple(h_t.shape)}")
        if z_t.dim() != 2:
            raise ValueError(f"Expected z_t shape [B, Z], got {tuple(z_t.shape)}")
        if h_t.size(0) != z_t.size(0):
            raise ValueError(
                f"Batch mismatch between h_t {tuple(h_t.shape)} and z_t {tuple(z_t.shape)}"
            )

        if self.cfg.fusion_type == "concat":
            x = torch.cat([h_t, z_t], dim=-1)
        else:
            x = h_t + z_t

        x = self.pre_norm(x)
        state_t = self.fuse(x)
        state_t = self.out_norm(state_t)
        return state_t


class StateRepresentation(nn.Module):
    """
    从 backbone 当前状态 h_t 构造 stochastic current state。

    输入:
        h_t: [B, hidden_dim]

    输出:
        posterior_mu: [B, latent_dim]
        posterior_logvar: [B, latent_dim]
        posterior_std: [B, latent_dim]
        z_t: [B, latent_dim]
        state_t: [B, state_dim]

    可选：
        deterministic=True 时不采样，直接用 mu 作为 z_t
        这在 eval 或调试阶段很有用。
    """
    def __init__(self, cfg: StateRepresentationConfig):
        super().__init__()
        self.cfg = cfg

        self.posterior = StochasticPosteriorHead(cfg)
        self.fusion = StateFusion(cfg)

    def reparameterize(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        deterministic: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        重参数化采样：
            z = mu + sigma * eps

        Why:
        - 保持可导
        - 支持训练时随机采样
        - 支持评估时 deterministic 使用 mu

        Args:
            mu: [B, Z]
            logvar: [B, Z]
            deterministic: 如果为 True，则直接 z=mu

        Returns:
            dict:
                z: [B, Z]
                std: [B, Z]
        """
        if mu.shape != logvar.shape:
            raise ValueError(
                f"mu and logvar must have the same shape, got {tuple(mu.shape)} vs {tuple(logvar.shape)}"
            )

        std = torch.exp(0.5 * logvar)

        if deterministic:
            z = mu
        else:
            eps = torch.randn_like(std)
            z = mu + eps * std

        return {
            "z": z,
            "std": std,
        }

    def forward(
        self,
        h_t: torch.Tensor,
        deterministic: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            h_t: [B, hidden_dim]
            deterministic: 是否禁用采样（eval / debug 常用）

        Returns:
            outputs: dict
                h_t: [B, H]
                posterior_mu: [B, Z]
                posterior_logvar: [B, Z]
                posterior_std: [B, Z]
                z_t: [B, Z]
                state_t: [B, state_dim]
        """
        posterior_out = self.posterior(h_t)
        posterior_mu = posterior_out["posterior_mu"]
        posterior_logvar = posterior_out["posterior_logvar"]

        sample_out = self.reparameterize(
            mu=posterior_mu,
            logvar=posterior_logvar,
            deterministic=deterministic,
        )
        z_t = sample_out["z"]
        posterior_std = sample_out["std"]

        state_t = self.fusion(h_t, z_t)

        return {
            "h_t": h_t,
            "posterior_mu": posterior_mu,
            "posterior_logvar": posterior_logvar,
            "posterior_std": posterior_std,
            "z_t": z_t,
            "state_t": state_t,
        }


# =========================================================
# Unit Test
# =========================================================
def _unit_test_state_representation():
    """
    最小可运行测试：
    1) shape 检查
    2) 数值稳定性
    3) deterministic / stochastic 模式检查
    4) 梯度反传检查
    """
    print("Running unit test for StateRepresentation...")

    torch.manual_seed(2026)

    B = 4
    hidden_dim = 768
    latent_dim = 256
    state_dim = 768

    cfg = StateRepresentationConfig(
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
        state_dim=state_dim,
        dropout=0.1,
        min_logvar=-6.0,
        max_logvar=2.0,
        use_layer_norm=True,
        fusion_type="concat",
    )

    model = StateRepresentation(cfg)

    # 构造伪 backbone 输出
    h_t = torch.randn(B, hidden_dim, requires_grad=True)

    # -----------------------------
    # 1) stochastic 模式
    # -----------------------------
    outputs = model(h_t, deterministic=False)

    posterior_mu = outputs["posterior_mu"]
    posterior_logvar = outputs["posterior_logvar"]
    posterior_std = outputs["posterior_std"]
    z_t = outputs["z_t"]
    state_t = outputs["state_t"]

    assert posterior_mu.shape == (B, latent_dim), (
        f"posterior_mu shape mismatch: expected {(B, latent_dim)}, got {tuple(posterior_mu.shape)}"
    )
    assert posterior_logvar.shape == (B, latent_dim), (
        f"posterior_logvar shape mismatch: expected {(B, latent_dim)}, got {tuple(posterior_logvar.shape)}"
    )
    assert posterior_std.shape == (B, latent_dim), (
        f"posterior_std shape mismatch: expected {(B, latent_dim)}, got {tuple(posterior_std.shape)}"
    )
    assert z_t.shape == (B, latent_dim), (
        f"z_t shape mismatch: expected {(B, latent_dim)}, got {tuple(z_t.shape)}"
    )
    assert state_t.shape == (B, state_dim), (
        f"state_t shape mismatch: expected {(B, state_dim)}, got {tuple(state_t.shape)}"
    )

    # logvar clamp 范围检查
    assert (posterior_logvar >= cfg.min_logvar - 1e-6).all(), "posterior_logvar below min_logvar."
    assert (posterior_logvar <= cfg.max_logvar + 1e-6).all(), "posterior_logvar above max_logvar."

    # 数值稳定性
    for name, tensor in outputs.items():
        assert torch.isfinite(tensor).all(), f"{name} contains NaN or Inf."

    # -----------------------------
    # 2) deterministic 模式
    # -----------------------------
    det_outputs = model(h_t, deterministic=True)
    det_mu = det_outputs["posterior_mu"]
    det_z = det_outputs["z_t"]

    # deterministic 模式下 z_t 应该严格等于 mu
    assert torch.allclose(det_mu, det_z, atol=1e-6), \
        "In deterministic mode, z_t should equal posterior_mu."

    # -----------------------------
    # 3) 反向传播检查
    # -----------------------------
    loss = (
        outputs["state_t"].mean()
        + outputs["z_t"].mean()
        + outputs["posterior_mu"].mean()
        + outputs["posterior_logvar"].mean()
    )
    loss.backward()

    # 检查关键参数梯度
    grad_ok = model.posterior.mu_head.weight.grad is not None
    assert grad_ok, "Gradient check failed for posterior.mu_head.weight."
    assert torch.isfinite(model.posterior.mu_head.weight.grad).all(), \
        "Gradient contains NaN or Inf."

    print("✅ StateRepresentation unit test passed.")
    print(f"posterior_mu shape: {tuple(posterior_mu.shape)}")
    print(f"z_t shape:         {tuple(z_t.shape)}")
    print(f"state_t shape:     {tuple(state_t.shape)}")
    print(f"posterior_mu mean: {posterior_mu.mean().item():.6f}")
    print(f"posterior_std mean:{posterior_std.mean().item():.6f}")
    print(f"state_t std:       {state_t.std().item():.6f}")


if __name__ == "__main__":
    _unit_test_state_representation()