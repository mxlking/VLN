# src/models/policy/transformer_world_model.py

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerWorldModelConfig:
    """
    Transformer 世界模型配置。

    目标：
    - 从当前 state_t + future action embeddings
    - 预测未来 K 步 stochastic prior
    """
    state_dim: int = 768              # 当前状态向量维度（来自 state_representation）
    action_emb_dim: int = 256         # 动作 embedding 维度（来自 action_head）
    latent_dim: int = 256             # stochastic latent 维度
    model_dim: int = 768              # WM 内部 Transformer 隐维
    num_heads: int = 8
    num_layers: int = 3
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    max_future_steps: int = 8         # 支持的最大未来步数（K 的上限）
    min_logvar: float = -6.0
    max_logvar: float = 2.0
    use_layer_norm: bool = True
    use_causal_mask: bool = False     # 对 future queries 是否启用 causal（默认先关）
    # 说明：
    # - 并行 horizon prediction 下，不一定必须 causal
    # - 如果你希望第 t+3 的 query 不能“偷看”第 t+4 query，可后面打开


class WorldModelTransformerBlock(nn.Module):
    """
    世界模型内部使用的标准 Pre-Norm Transformer Block。

    为什么单独写而不是复用前面的 topology transformer：
    - 这里的输入不是一般多模态 token，而是：
        [current_state_token] + [future_query_tokens]
    - 这里不需要 graph mask
    - 但保留独立实现更清晰，也方便后续插入额外 temporal bias
    """
    def __init__(self, model_dim: int, num_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError(
                f"model_dim ({model_dim}) must be divisible by num_heads ({num_heads})"
            )

        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(model_dim)
        self.qkv_proj = nn.Linear(model_dim, model_dim * 3)
        self.out_proj = nn.Linear(model_dim, model_dim)

        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(model_dim)
        mlp_hidden = int(model_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(model_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, model_dim),
            nn.Dropout(dropout),
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _self_attention(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        标准多头自注意力。

        Args:
            x: [B, N, D]
            attn_mask: [N, N], True 表示该位置被屏蔽

        Returns:
            out: [B, N, D]
        """
        B, N, D = x.shape

        qkv = self.qkv_proj(x)  # [B, N, 3D]
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, N, Hd]
        k = k.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, N, N]

        if attn_mask is not None:
            if attn_mask.shape != (N, N):
                raise ValueError(
                    f"Expected attn_mask shape {(N, N)}, got {tuple(attn_mask.shape)}"
                )
            attn_scores = attn_scores.masked_fill(attn_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = torch.nan_to_num(attn_probs, nan=0.0)
        attn_probs = self.attn_drop(attn_probs)

        context = torch.matmul(attn_probs, v)  # [B, H, N, Hd]
        context = context.transpose(1, 2).contiguous().view(B, N, D)

        out = self.out_proj(context)
        out = self.proj_drop(out)
        return out

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self._self_attention(self.norm1(x), attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerWorldModel(nn.Module):
    """
    Transformer-based stochastic latent world model.

    输入:
        state_t: [B, state_dim]
        action_emb_seq: [B, K, action_emb_dim]

    输出:
        prior_mu_seq: [B, K, latent_dim]
        prior_logvar_seq: [B, K, latent_dim]
        prior_std_seq: [B, K, latent_dim]
        z_prior_seq: [B, K, latent_dim]
        pred_state_seq: [B, K, state_dim]

    核心思想：
    1. 先把当前 state_t 投影成一个 context token
    2. 把每个未来步的 action embedding + step embedding 变成 future query token
    3. 拼成序列：[state_context_token, future_query_1, ..., future_query_K]
    4. 用 Transformer 让 future queries 从当前状态和彼此关系中吸收信息
    5. 对每个 future query 输出 stochastic prior 和预测 state

    这是你当前阶段最合理的“Transformer 版 stochastic WM”实现。
    """
    def __init__(self, cfg: TransformerWorldModelConfig):
        super().__init__()
        self.cfg = cfg

        # 当前状态 -> WM token
        self.state_proj = nn.Linear(cfg.state_dim, cfg.model_dim)

        # 动作 embedding -> WM token
        self.action_proj = nn.Linear(cfg.action_emb_dim, cfg.model_dim)

        # 每个 future step 的位置/阶段 embedding
        self.step_embedding = nn.Embedding(cfg.max_future_steps, cfg.model_dim)

        self.input_norm = nn.LayerNorm(cfg.model_dim) if cfg.use_layer_norm else nn.Identity()

        self.layers = nn.ModuleList([
            WorldModelTransformerBlock(
                model_dim=cfg.model_dim,
                num_heads=cfg.num_heads,
                mlp_ratio=cfg.mlp_ratio,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.num_layers)
        ])
        self.final_norm = nn.LayerNorm(cfg.model_dim) if cfg.use_layer_norm else nn.Identity()

        # 从 future token 输出 stochastic prior 参数
        self.prior_mu_head = nn.Linear(cfg.model_dim, cfg.latent_dim)
        self.prior_logvar_head = nn.Linear(cfg.model_dim, cfg.latent_dim)

        # 融合 future token + z_prior，得到预测未来 state
        self.state_decoder = nn.Sequential(
            nn.Linear(cfg.model_dim + cfg.latent_dim, cfg.state_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.state_dim, cfg.state_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        nn.init.normal_(self.step_embedding.weight, mean=0.0, std=0.02)

    def _build_future_causal_mask(self, total_tokens: int, num_future_steps: int, device: torch.device) -> torch.Tensor:
        """
        可选构造 causal mask。

        token 排列是：
            index 0                -> current state token
            index 1 ... K          -> future query tokens

        如果启用 causal：
        - future query_i 不能看 future query_j (j > i)
        - 但都可以看当前 state token (index 0)

        Returns:
            attn_mask: [N, N], True = masked
        """
        N = total_tokens
        attn_mask = torch.zeros(N, N, dtype=torch.bool, device=device)

        # 对 future query 区域施加上三角屏蔽
        # 子块索引范围 [1:K+1, 1:K+1]
        future_mask = torch.triu(
            torch.ones(num_future_steps, num_future_steps, dtype=torch.bool, device=device),
            diagonal=1
        )
        attn_mask[1:1 + num_future_steps, 1:1 + num_future_steps] = future_mask
        return attn_mask

    def reparameterize(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        deterministic: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        对 prior 做重参数化采样。

        Args:
            mu: [B, K, Z]
            logvar: [B, K, Z]
            deterministic: 若 True，则 z = mu（eval / debug 常用）

        Returns:
            dict:
                z: [B, K, Z]
                std: [B, K, Z]
        """
        if mu.shape != logvar.shape:
            raise ValueError(
                f"mu and logvar must have same shape, got {tuple(mu.shape)} vs {tuple(logvar.shape)}"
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
        state_t: torch.Tensor,
        action_emb_seq: torch.Tensor,
        deterministic: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            state_t: [B, state_dim]
            action_emb_seq: [B, K, action_emb_dim]
            deterministic: 是否禁用采样（eval / debug）

        Returns:
            dict:
                wm_tokens: [B, 1+K, model_dim]
                future_tokens: [B, K, model_dim]
                prior_mu_seq: [B, K, latent_dim]
                prior_logvar_seq: [B, K, latent_dim]
                prior_std_seq: [B, K, latent_dim]
                z_prior_seq: [B, K, latent_dim]
                pred_state_seq: [B, K, state_dim]
        """
        if state_t.dim() != 2 or state_t.size(-1) != self.cfg.state_dim:
            raise ValueError(
                f"Expected state_t shape [B, {self.cfg.state_dim}], got {tuple(state_t.shape)}"
            )

        if action_emb_seq.dim() != 3 or action_emb_seq.size(-1) != self.cfg.action_emb_dim:
            raise ValueError(
                f"Expected action_emb_seq shape [B, K, {self.cfg.action_emb_dim}], got {tuple(action_emb_seq.shape)}"
            )

        B, K, _ = action_emb_seq.shape
        if K < 1:
            raise ValueError("num_future_steps K must be >= 1.")
        if K > self.cfg.max_future_steps:
            raise ValueError(
                f"num_future_steps={K} exceeds max_future_steps={self.cfg.max_future_steps}"
            )

        # ---------------------------------------------------
        # 1) 构造当前 state context token
        # ---------------------------------------------------
        state_token = self.state_proj(state_t).unsqueeze(1)  # [B, 1, D]

        # ---------------------------------------------------
        # 2) 构造 future query tokens
        # 每个 future step = action_emb + step_emb
        # ---------------------------------------------------
        action_tokens = self.action_proj(action_emb_seq)  # [B, K, D]

        step_ids = torch.arange(K, device=action_emb_seq.device).unsqueeze(0).expand(B, K)  # [B, K]
        step_tokens = self.step_embedding(step_ids)  # [B, K, D]

        future_tokens = action_tokens + step_tokens  # [B, K, D]

        # ---------------------------------------------------
        # 3) 拼接成 WM 输入序列
        # [state_context, future_queries]
        # ---------------------------------------------------
        wm_tokens = torch.cat([state_token, future_tokens], dim=1)  # [B, 1+K, D]
        wm_tokens = self.input_norm(wm_tokens)

        # ---------------------------------------------------
        # 4) 可选 causal mask
        # ---------------------------------------------------
        attn_mask = None
        if self.cfg.use_causal_mask:
            attn_mask = self._build_future_causal_mask(
                total_tokens=1 + K,
                num_future_steps=K,
                device=wm_tokens.device
            )

        # ---------------------------------------------------
        # 5) Transformer dynamics
        # ---------------------------------------------------
        x = wm_tokens
        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask)
        x = self.final_norm(x)

        # 取 future token 部分
        future_tokens_out = x[:, 1:, :]  # [B, K, D]

        # ---------------------------------------------------
        # 6) 预测 stochastic prior
        # p(z_{t+1:t+K} | state_t, action_seq)
        # ---------------------------------------------------
        prior_mu_seq = self.prior_mu_head(future_tokens_out)          # [B, K, Z]
        prior_logvar_seq = self.prior_logvar_head(future_tokens_out)  # [B, K, Z]
        prior_logvar_seq = prior_logvar_seq.clamp(
            min=self.cfg.min_logvar,
            max=self.cfg.max_logvar
        )

        sample_out = self.reparameterize(
            mu=prior_mu_seq,
            logvar=prior_logvar_seq,
            deterministic=deterministic,
        )
        z_prior_seq = sample_out["z"]        # [B, K, Z]
        prior_std_seq = sample_out["std"]    # [B, K, Z]

        # ---------------------------------------------------
        # 7) 解码预测未来 state
        # pred_state_k = f(future_token_k, z_prior_k)
        # ---------------------------------------------------
        state_decoder_in = torch.cat([future_tokens_out, z_prior_seq], dim=-1)  # [B, K, D+Z]
        pred_state_seq = self.state_decoder(state_decoder_in)                    # [B, K, state_dim]

        return {
            "wm_tokens": x,                        # [B, 1+K, D]
            "future_tokens": future_tokens_out,    # [B, K, D]
            "prior_mu_seq": prior_mu_seq,          # [B, K, Z]
            "prior_logvar_seq": prior_logvar_seq,  # [B, K, Z]
            "prior_std_seq": prior_std_seq,        # [B, K, Z]
            "z_prior_seq": z_prior_seq,            # [B, K, Z]
            "pred_state_seq": pred_state_seq,      # [B, K, state_dim]
        }


# =========================================================
# Unit Test
# =========================================================
def _unit_test_transformer_world_model():
    """
    最小可运行测试：
    1) shape 检查
    2) K=1 / K=3 都能正常工作
    3) logvar clamp 检查
    4) deterministic 模式检查
    5) 数值稳定性
    6) 梯度反传检查
    """
    print("Running unit test for TransformerWorldModel...")

    torch.manual_seed(2028)

    B = 4
    state_dim = 768
    action_emb_dim = 256
    latent_dim = 256
    model_dim = 768

    cfg = TransformerWorldModelConfig(
        state_dim=state_dim,
        action_emb_dim=action_emb_dim,
        latent_dim=latent_dim,
        model_dim=model_dim,
        num_heads=8,
        num_layers=3,
        mlp_ratio=4.0,
        dropout=0.1,
        max_future_steps=8,
        min_logvar=-6.0,
        max_logvar=2.0,
        use_layer_norm=True,
        use_causal_mask=False,
    )

    model = TransformerWorldModel(cfg)

    # -----------------------------
    # Case 1: K = 1（你默认实验配置）
    # -----------------------------
    state_t = torch.randn(B, state_dim, requires_grad=True)
    action_emb_seq_k1 = torch.randn(B, 1, action_emb_dim)

    outputs_k1 = model(
        state_t=state_t,
        action_emb_seq=action_emb_seq_k1,
        deterministic=False,
    )

    assert outputs_k1["prior_mu_seq"].shape == (B, 1, latent_dim)
    assert outputs_k1["prior_logvar_seq"].shape == (B, 1, latent_dim)
    assert outputs_k1["prior_std_seq"].shape == (B, 1, latent_dim)
    assert outputs_k1["z_prior_seq"].shape == (B, 1, latent_dim)
    assert outputs_k1["pred_state_seq"].shape == (B, 1, state_dim)

    # -----------------------------
    # Case 2: K = 3（验证并行 horizon）
    # -----------------------------
    action_emb_seq_k3 = torch.randn(B, 3, action_emb_dim)
    outputs_k3 = model(
        state_t=state_t,
        action_emb_seq=action_emb_seq_k3,
        deterministic=False,
    )

    assert outputs_k3["prior_mu_seq"].shape == (B, 3, latent_dim)
    assert outputs_k3["prior_logvar_seq"].shape == (B, 3, latent_dim)
    assert outputs_k3["prior_std_seq"].shape == (B, 3, latent_dim)
    assert outputs_k3["z_prior_seq"].shape == (B, 3, latent_dim)
    assert outputs_k3["pred_state_seq"].shape == (B, 3, state_dim)

    # logvar clamp 范围检查
    prior_logvar_seq = outputs_k3["prior_logvar_seq"]
    assert (prior_logvar_seq >= cfg.min_logvar - 1e-6).all(), "prior_logvar below min_logvar."
    assert (prior_logvar_seq <= cfg.max_logvar + 1e-6).all(), "prior_logvar above max_logvar."

    # deterministic 模式检查：z 应等于 mu
    det_outputs = model(
        state_t=state_t,
        action_emb_seq=action_emb_seq_k3,
        deterministic=True,
    )
    assert torch.allclose(det_outputs["prior_mu_seq"], det_outputs["z_prior_seq"], atol=1e-6), \
        "In deterministic mode, z_prior_seq should equal prior_mu_seq."

    # 数值稳定性
    for name, tensor in outputs_k3.items():
        assert torch.isfinite(tensor).all(), f"{name} contains NaN or Inf."

    # 梯度反传检查
    loss = (
        outputs_k3["prior_mu_seq"].mean()
        + outputs_k3["prior_logvar_seq"].mean()
        + outputs_k3["z_prior_seq"].mean()
        + outputs_k3["pred_state_seq"].mean()
    )
    loss.backward()

    grad_ok = model.prior_mu_head.weight.grad is not None
    assert grad_ok, "Gradient check failed for prior_mu_head.weight."
    assert torch.isfinite(model.prior_mu_head.weight.grad).all(), \
        "Gradient contains NaN or Inf."

    print("✅ TransformerWorldModel unit test passed.")
    print(f"K=1 prior_mu_seq shape:  {tuple(outputs_k1['prior_mu_seq'].shape)}")
    print(f"K=3 pred_state_seq shape:{tuple(outputs_k3['pred_state_seq'].shape)}")
    print(f"prior_std mean:          {outputs_k3['prior_std_seq'].mean().item():.6f}")
    print(f"pred_state std:          {outputs_k3['pred_state_seq'].std().item():.6f}")


if __name__ == "__main__":
    _unit_test_transformer_world_model()