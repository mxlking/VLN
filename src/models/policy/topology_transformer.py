# src/models/policy/topology_transformer.py

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TopologyTransformerConfig:
    """
    配置类：统一管理 backbone 超参数
    """
    hidden_dim: int = 768
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    num_layers: int = 4
    use_causal_mask: bool = False  # 是否额外启用时序因果遮罩


class MultiHeadSelfAttentionWithGraphMask(nn.Module):
    """
    带图掩码的多头自注意力。

    核心思想：
    - 标准 self-attention 默认任意 token 两两可见
    - 但在你的场景里，node token 不应该全连接通信
    - 我们用 graph mask 显式限制“哪些 token 可以互相看见”

    支持：
    1) graph_adj: [B, S, S]，1 表示允许注意力，0 表示禁止
    2) padding mask: [B, S]，True 表示该位置是 padding，应被屏蔽
    3) causal mask: 可选，防止未来信息泄漏（如果你后面真按时间自回归）

    注意：
    - 这个模块不区分 text token 和 node token 的来源
    - 它只认输入序列 x: [B, S, H]
    - 所以你可以先在外部把 text/node 拼好再喂进来
    """
    def __init__(self, cfg: TopologyTransformerConfig):
        super().__init__()
        assert cfg.hidden_dim % cfg.num_heads == 0, (
            f"hidden_dim ({cfg.hidden_dim}) must be divisible by num_heads ({cfg.num_heads})"
        )

        self.hidden_dim = cfg.hidden_dim
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_dim // cfg.num_heads
        self.scale = self.head_dim ** -0.5
        self.dropout = cfg.dropout
        self.use_causal_mask = cfg.use_causal_mask

        # 一次性生成 QKV，效率更高，也更标准
        self.qkv_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim * 3)
        self.out_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)

        self.attn_drop = nn.Dropout(cfg.dropout)
        self.proj_drop = nn.Dropout(cfg.dropout)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.qkv_proj.weight)
        nn.init.zeros_(self.qkv_proj.bias)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _build_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        构造标准上三角因果 mask。
        True 表示该位置被屏蔽。
        shape: [S, S]
        """
        return torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=device),
            diagonal=1
        )

    def forward(
        self,
        x: torch.Tensor,
        graph_adj: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, S, H]
            graph_adj: [B, S, S], 1=可见, 0=不可见
            key_padding_mask: [B, S], True=padding，需要被mask掉

        Returns:
            out: [B, S, H]
        """
        if x.dim() != 3:
            raise ValueError(f"Expected x shape [B, S, H], got {tuple(x.shape)}")

        B, S, H = x.shape
        if H != self.hidden_dim:
            raise ValueError(
                f"Input hidden dim mismatch: expected {self.hidden_dim}, got {H}"
            )

        # [B, S, 3H]
        qkv = self.qkv_proj(x)

        # 拆成 q, k, v: each [B, S, H]
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        # 重排成多头形式
        # [B, S, H] -> [B, num_heads, S, head_dim]
        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        # 注意力分数
        # [B, heads, S, head_dim] @ [B, heads, head_dim, S] -> [B, heads, S, S]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # ---------------------------------------------------
        # 1) Graph mask
        # graph_adj = 1 可见, 0 不可见
        # 我们把不可见位置填成 -inf，让 softmax 后概率为 0
        # ---------------------------------------------------
        if graph_adj is not None:
            if graph_adj.shape != (B, S, S):
                raise ValueError(
                    f"Expected graph_adj shape {(B, S, S)}, got {tuple(graph_adj.shape)}"
                )

            # 转成 bool，True 表示“要屏蔽”
            graph_block_mask = (graph_adj == 0).unsqueeze(1)  # [B, 1, S, S]
            attn_scores = attn_scores.masked_fill(graph_block_mask, float("-inf"))

        # ---------------------------------------------------
        # 2) Causal mask（可选）
        # 未来 token 不允许被看到
        # ---------------------------------------------------
        if self.use_causal_mask:
            causal_mask = self._build_causal_mask(S, x.device)  # [S, S]
            attn_scores = attn_scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        # ---------------------------------------------------
        # 3) Padding mask
        # 如果某些 token 是 padding，那么所有 query 都不该去看这些 key
        # ---------------------------------------------------
        if key_padding_mask is not None:
            if key_padding_mask.shape != (B, S):
                raise ValueError(
                    f"Expected key_padding_mask shape {(B, S)}, got {tuple(key_padding_mask.shape)}"
                )

            # [B, S] -> [B, 1, 1, S]
            pad_block_mask = key_padding_mask.unsqueeze(1).unsqueeze(1)
            attn_scores = attn_scores.masked_fill(pad_block_mask, float("-inf"))

        # softmax 前有可能某一整行全是 -inf（极端坏 mask）
        # 为避免 NaN，我们做一个保护：
        # 若某行全被屏蔽，会得到 NaN；后面用 nan_to_num 清掉。
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = torch.nan_to_num(attn_probs, nan=0.0)

        attn_probs = self.attn_drop(attn_probs)

        # [B, heads, S, S] @ [B, heads, S, head_dim] -> [B, heads, S, head_dim]
        context = torch.matmul(attn_probs, v)

        # [B, heads, S, head_dim] -> [B, S, H]
        context = context.transpose(1, 2).contiguous().view(B, S, H)

        out = self.out_proj(context)
        out = self.proj_drop(out)
        return out


class TransformerBlockWithGraph(nn.Module):
    """
    一个标准 Transformer Block，但 attention 被 graph mask 约束。

    Pre-Norm 结构：
        x = x + Attention(LN(x))
        x = x + MLP(LN(x))

    Why:
    - Pre-Norm 在深层网络里更稳定
    - 比 Post-Norm 更适合你后面层数加深
    """
    def __init__(self, cfg: TopologyTransformerConfig):
        super().__init__()
        hidden_dim = cfg.hidden_dim
        mlp_hidden = int(hidden_dim * cfg.mlp_ratio)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = MultiHeadSelfAttentionWithGraphMask(cfg)

        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(mlp_hidden, hidden_dim),
            nn.Dropout(cfg.dropout),
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        graph_adj: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, S, H]
            graph_adj: [B, S, S]
            key_padding_mask: [B, S]

        Returns:
            x: [B, S, H]
        """
        x = x + self.attn(
            self.norm1(x),
            graph_adj=graph_adj,
            key_padding_mask=key_padding_mask,
        )
        x = x + self.mlp(self.norm2(x))
        return x


class TopologyAwareTransformer(nn.Module):
    """
    多层堆叠的拓扑约束 Transformer 主干。

    用法：
    1) 外部先准备 text_tokens 和 node_tokens
    2) cat 成 [B, S, H]
    3) 构造 graph_adj: [B, S, S]
    4) 喂进来得到上下文化后的 memory

    注意：
    - text token 是否应该全可见，由你在 graph_adj 里决定
    - 最简单做法：text token 对所有 token 全连接
    - node token 则按拓扑约束可见性
    """
    def __init__(self, cfg: TopologyTransformerConfig):
        super().__init__()
        self.cfg = cfg

        self.layers = nn.ModuleList([
            TransformerBlockWithGraph(cfg) for _ in range(cfg.num_layers)
        ])
        self.final_norm = nn.LayerNorm(cfg.hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        graph_adj: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, S, H]
            graph_adj: [B, S, S], 1=可见, 0=不可见
            key_padding_mask: [B, S], True=padding

        Returns:
            memory: [B, S, H]
        """
        for layer in self.layers:
            x = layer(
                x,
                graph_adj=graph_adj,
                key_padding_mask=key_padding_mask,
            )
        x = self.final_norm(x)
        return x


# =========================================================
# Unit Test
# =========================================================
def _unit_test_topology_aware_transformer():
    print("Running unit test for TopologyAwareTransformer...")

    torch.manual_seed(1234)

    B = 2
    S = 7   # 假设总序列长度 = 2 个 text token + 5 个 node token
    H = 768

    cfg = TopologyTransformerConfig(
        hidden_dim=H,
        num_heads=8,
        mlp_ratio=4.0,
        dropout=0.1,
        num_layers=3,
        use_causal_mask=False,
    )
    model = TopologyAwareTransformer(cfg)

    # 伪输入
    x = torch.randn(B, S, H, requires_grad=True)

    # 构造一个最简单的 graph_adj：
    # 先全连接，再人为屏蔽一部分边
    graph_adj = torch.ones(B, S, S, dtype=torch.long)

    # 例如：禁止最后一个 token 看第 0 个 token
    graph_adj[:, -1, 0] = 0

    # 构造 padding mask：第二个样本最后一个位置是 padding
    key_padding_mask = torch.zeros(B, S, dtype=torch.bool)
    key_padding_mask[1, -1] = True

    # 前向
    out = model(x, graph_adj=graph_adj, key_padding_mask=key_padding_mask)

    # 1) shape 检查
    assert out.shape == (B, S, H), (
        f"Output shape mismatch: expected {(B, S, H)}, got {tuple(out.shape)}"
    )

    # 2) 数值稳定性
    assert torch.isfinite(out).all(), "Output contains NaN or Inf."

    # 3) 反向传播检查
    loss = out.mean()
    loss.backward()

    # 检查关键参数是否有梯度
    first_attn = model.layers[0].attn.qkv_proj.weight
    assert first_attn.grad is not None, "Gradient check failed for qkv_proj.weight."
    assert torch.isfinite(first_attn.grad).all(), "Gradient contains NaN or Inf."

    print("✅ TopologyAwareTransformer unit test passed.")
    print(f"Output shape: {tuple(out.shape)}")
    print(f"Output mean: {out.mean().item():.6f}")
    print(f"Output std:  {out.std().item():.6f}")


if __name__ == "__main__":
    _unit_test_topology_aware_transformer()