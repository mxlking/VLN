# src/models/policy/language_encoder.py

from dataclasses import dataclass
from typing import Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LanguageEncoderConfig:
    """
    语言编码器配置。

    Why separate config:
    - 便于后续做实验（层数、词表大小、dropout 等）
    - 避免把超参数硬编码在模型里，后面很难统一管理
    """
    vocab_size: int = 30522        # 默认参考 BERT 常见词表规模；你也可以换成自己的 tokenizer vocab
    hidden_dim: int = 768          # 输出维度，必须和主干 Transformer 对齐
    max_len: int = 256             # 支持的最大指令长度
    num_layers: int = 2            # 文本端先保持轻量，不要一上来堆太深
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    pad_token_id: int = 0          # padding token id
    use_token_type: bool = False   # 预留开关；当前 VLN 单句指令通常不需要 token type
    type_vocab_size: int = 2       # 若启用 token type，可支持 segment id


class SinusoidalPositionalEmbedding(nn.Module):
    """
    固定正弦位置编码（不可学习）。

    Why keep this class:
    - 在某些实验里，固定位置编码比 learnable 更稳
    - 尤其当训练数据量不大时，不容易过拟合到位置分布

    当前主流程默认使用 learnable positional embedding，
    但保留这个实现，后面做 ablation 很方便。
    """
    def __init__(self, hidden_dim: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, hidden_dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2, dtype=torch.float32) *
            (-torch.log(torch.tensor(10000.0)) / hidden_dim)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # [1, max_len, hidden_dim]
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, seq_len: int) -> torch.Tensor:
        """
        Args:
            seq_len: 当前序列长度
        Returns:
            pos_emb: [1, seq_len, hidden_dim]
        """
        return self.pe[:, :seq_len, :]


class LearnablePositionalEmbedding(nn.Module):
    """
    可学习位置编码。

    Why default to this:
    - 对导航指令这种相对固定语法形式，learnable position 往往更灵活
    - 实现简单，训练时与 token embedding 一起自适应

    输入不是 position ids，而是只依赖序列长度自动生成位置索引。
    """
    def __init__(self, max_len: int, hidden_dim: int):
        super().__init__()
        self.max_len = max_len
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(max_len, hidden_dim)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: [B, L]
        Returns:
            pos_emb: [B, L, H]
        """
        if input_ids.dim() != 2:
            raise ValueError(f"Expected input_ids shape [B, L], got {tuple(input_ids.shape)}")

        B, L = input_ids.shape
        if L > self.max_len:
            raise ValueError(
                f"Sequence length {L} exceeds max_len={self.max_len}. "
                f"Please increase max_len in config."
            )

        position_ids = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L)
        pos_emb = self.embedding(position_ids)
        return pos_emb


class TransformerEncoderBlock(nn.Module):
    """
    一个标准 Pre-Norm Transformer Encoder Block。

    这里不直接用黑盒 nn.TransformerEncoder 的主要原因：
    - 更容易控制输入输出
    - 更容易以后插入跨模态/额外 bias
    - 和我们前面的 topology transformer 风格统一

    但这里不做 graph mask，因为语言内部通常是全连接注意力。
    """
    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
            )

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.qkv_proj = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(hidden_dim)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_dim),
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
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        标准多头自注意力。

        Args:
            x: [B, L, H]
            key_padding_mask: [B, L], True 表示该位置是 padding，不可作为 key 被看到

        Returns:
            out: [B, L, H]
        """
        B, L, H = x.shape

        qkv = self.qkv_proj(x)  # [B, L, 3H]
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        # [B, L, H] -> [B, heads, L, head_dim]
        q = q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        # [B, heads, L, L]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if key_padding_mask is not None:
            if key_padding_mask.shape != (B, L):
                raise ValueError(
                    f"Expected key_padding_mask shape {(B, L)}, got {tuple(key_padding_mask.shape)}"
                )

            # True 表示 padding，把这些 key 位置全部屏蔽掉
            # [B, 1, 1, L]
            pad_mask = key_padding_mask.unsqueeze(1).unsqueeze(1)
            attn_scores = attn_scores.masked_fill(pad_mask, float("-inf"))

        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = torch.nan_to_num(attn_probs, nan=0.0)  # 防止极端全被mask导致 NaN
        attn_probs = self.attn_drop(attn_probs)

        context = torch.matmul(attn_probs, v)  # [B, heads, L, head_dim]
        context = context.transpose(1, 2).contiguous().view(B, L, H)

        out = self.out_proj(context)
        out = self.proj_drop(out)
        return out

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, L, H]
            key_padding_mask: [B, L]

        Returns:
            x: [B, L, H]
        """
        x = x + self._self_attention(self.norm1(x), key_padding_mask=key_padding_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class LanguageEncoder(nn.Module):
    """
    一个轻量但完整的语言编码器。

    输入:
        input_ids: [B, L]
        attention_mask: [B, L]，1 表示有效 token，0 表示 padding（与 HF 习惯一致）

    输出:
        dict:
            - text_tokens: [B, L, H]
            - text_global: [B, H]   （masked mean pooling）
            - key_padding_mask: [B, L]  （True 表示 padding，便于后续主干直接复用）

    Why return both text_tokens and text_global:
    - text_tokens 用于后续和 node tokens 拼接进入共享 backbone
    - text_global 后面可用于做辅助控制、debug、或者轻量 baseline
    """
    def __init__(self, cfg: LanguageEncoderConfig):
        super().__init__()
        self.cfg = cfg

        self.token_emb = nn.Embedding(
            num_embeddings=cfg.vocab_size,
            embedding_dim=cfg.hidden_dim,
            padding_idx=cfg.pad_token_id,
        )

        # 默认用 learnable 位置编码
        self.pos_emb = LearnablePositionalEmbedding(
            max_len=cfg.max_len,
            hidden_dim=cfg.hidden_dim,
        )

        # 可选 token type embedding（当前先关闭也没问题，但保留接口）
        self.use_token_type = cfg.use_token_type
        if self.use_token_type:
            self.token_type_emb = nn.Embedding(cfg.type_vocab_size, cfg.hidden_dim)
            nn.init.normal_(self.token_type_emb.weight, mean=0.0, std=0.02)
        else:
            self.token_type_emb = None

        self.embed_layer_norm = nn.LayerNorm(cfg.hidden_dim)
        self.embed_dropout = nn.Dropout(cfg.dropout)

        self.layers = nn.ModuleList([
            TransformerEncoderBlock(
                hidden_dim=cfg.hidden_dim,
                num_heads=cfg.num_heads,
                mlp_ratio=cfg.mlp_ratio,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.num_layers)
        ])
        self.final_norm = nn.LayerNorm(cfg.hidden_dim)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)

        # padding embedding 通常直接置零，减少无意义噪声
        if self.cfg.pad_token_id is not None and 0 <= self.cfg.pad_token_id < self.cfg.vocab_size:
            with torch.no_grad():
                self.token_emb.weight[self.cfg.pad_token_id].zero_()

    def _build_key_padding_mask(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        统一把输入整理成 PyTorch 常见的 key_padding_mask:
        True = padding / should be masked out.

        支持两种来源：
        1) 用户提供 attention_mask（1 valid, 0 pad）
        2) 如果没提供，就根据 pad_token_id 从 input_ids 自动推断
        """
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape:
                raise ValueError(
                    f"Expected attention_mask shape {tuple(input_ids.shape)}, "
                    f"got {tuple(attention_mask.shape)}"
                )
            key_padding_mask = (attention_mask == 0)
        else:
            key_padding_mask = (input_ids == self.cfg.pad_token_id)

        return key_padding_mask

    def _masked_mean_pool(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        对 text tokens 做 masked mean pooling，得到全局句向量。

        Why not just take first token:
        - 我们当前没有强制 [CLS] 特殊语义
        - mean pooling 更中性，也更适合这个轻量基线

        Args:
            x: [B, L, H]
            key_padding_mask: [B, L], True=padding

        Returns:
            pooled: [B, H]
        """
        valid_mask = (~key_padding_mask).float()  # [B, L]
        denom = valid_mask.sum(dim=1, keepdim=True).clamp_min(1.0)  # [B, 1]

        # [B, L, 1]
        valid_mask = valid_mask.unsqueeze(-1)

        pooled = (x * valid_mask).sum(dim=1) / denom
        return pooled

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_ids: [B, L]
            attention_mask: [B, L], 1=valid, 0=padding
            token_type_ids: [B, L], optional

        Returns:
            outputs: dict
                text_tokens: [B, L, H]
                text_global: [B, H]
                key_padding_mask: [B, L] (True=padding)
        """
        if input_ids.dim() != 2:
            raise ValueError(f"Expected input_ids shape [B, L], got {tuple(input_ids.shape)}")

        B, L = input_ids.shape
        if L > self.cfg.max_len:
            raise ValueError(
                f"Input sequence length {L} exceeds max_len={self.cfg.max_len}."
            )

        key_padding_mask = self._build_key_padding_mask(input_ids, attention_mask)

        # Token embedding: [B, L, H]
        token_emb = self.token_emb(input_ids)

        # Position embedding: [B, L, H]
        pos_emb = self.pos_emb(input_ids)

        x = token_emb + pos_emb

        # 可选 token type embedding（一般当前不需要）
        if self.use_token_type:
            if token_type_ids is None:
                raise ValueError("token_type_ids must be provided when use_token_type=True")
            if token_type_ids.shape != input_ids.shape:
                raise ValueError(
                    f"Expected token_type_ids shape {tuple(input_ids.shape)}, "
                    f"got {tuple(token_type_ids.shape)}"
                )
            x = x + self.token_type_emb(token_type_ids)

        # Embedding 层后的标准归一化 + dropout
        x = self.embed_layer_norm(x)
        x = self.embed_dropout(x)

        # 多层 Transformer Encoder
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask)

        x = self.final_norm(x)

        # 对 padding token 的输出做显式清零（便于后面与其他模态拼接时更干净）
        x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)

        # 全局句向量
        text_global = self._masked_mean_pool(x, key_padding_mask)

        return {
            "text_tokens": x,                 # [B, L, H]
            "text_global": text_global,       # [B, H]
            "key_padding_mask": key_padding_mask,  # [B, L], True=padding
        }


# =========================================================
# Unit Test
# =========================================================
def _unit_test_language_encoder():
    """
    最小可运行测试：
    1) 验证 shape
    2) 验证 padding mask 逻辑
    3) 验证数值稳定性
    4) 验证梯度可反传
    """
    print("Running unit test for LanguageEncoder...")

    torch.manual_seed(2025)

    B = 3
    L = 10
    vocab_size = 1000
    hidden_dim = 256
    pad_token_id = 0

    cfg = LanguageEncoderConfig(
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
        max_len=32,
        num_layers=2,
        num_heads=8,
        mlp_ratio=4.0,
        dropout=0.1,
        pad_token_id=pad_token_id,
        use_token_type=False,
    )

    model = LanguageEncoder(cfg)

    # 构造伪造输入：
    # 第 1 条样本长度 10
    # 第 2 条样本长度 7，后 3 位 padding
    # 第 3 条样本长度 4，后 6 位 padding
    input_ids = torch.tensor([
        [5, 8, 9, 12, 77, 33, 1, 4, 6, 2],
        [9, 3, 7, 11, 15, 18, 21, 0, 0, 0],
        [6, 2, 14, 19, 0, 0, 0, 0, 0, 0],
    ], dtype=torch.long)

    attention_mask = torch.tensor([
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
    ], dtype=torch.long)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)

    text_tokens = outputs["text_tokens"]
    text_global = outputs["text_global"]
    key_padding_mask = outputs["key_padding_mask"]

    # 1) shape 检查
    assert text_tokens.shape == (B, L, hidden_dim), (
        f"text_tokens shape mismatch: expected {(B, L, hidden_dim)}, got {tuple(text_tokens.shape)}"
    )
    assert text_global.shape == (B, hidden_dim), (
        f"text_global shape mismatch: expected {(B, hidden_dim)}, got {tuple(text_global.shape)}"
    )
    assert key_padding_mask.shape == (B, L), (
        f"key_padding_mask shape mismatch: expected {(B, L)}, got {tuple(key_padding_mask.shape)}"
    )

    # 2) padding 位置应为 True
    assert key_padding_mask[1, 7:].all(), "Padding mask incorrect for sample 2."
    assert key_padding_mask[2, 4:].all(), "Padding mask incorrect for sample 3."

    # 3) padding 输出应被清零
    assert torch.allclose(text_tokens[1, 7:, :], torch.zeros_like(text_tokens[1, 7:, :])), \
        "Padded token outputs are not zeroed out."
    assert torch.allclose(text_tokens[2, 4:, :], torch.zeros_like(text_tokens[2, 4:, :])), \
        "Padded token outputs are not zeroed out."

    # 4) 数值稳定性
    assert torch.isfinite(text_tokens).all(), "text_tokens contains NaN or Inf."
    assert torch.isfinite(text_global).all(), "text_global contains NaN or Inf."

    # 5) 反向传播检查
    loss = text_tokens.mean() + text_global.mean()
    loss.backward()

    grad_ok = model.token_emb.weight.grad is not None
    assert grad_ok, "Gradient check failed for token embedding."
    assert torch.isfinite(model.token_emb.weight.grad).all(), "Gradient contains NaN or Inf."

    print("✅ LanguageEncoder unit test passed.")
    print(f"text_tokens shape: {tuple(text_tokens.shape)}")
    print(f"text_global shape: {tuple(text_global.shape)}")
    print(f"text_tokens mean: {text_tokens.mean().item():.6f}")
    print(f"text_tokens std:  {text_tokens.std().item():.6f}")


if __name__ == "__main__":
    _unit_test_language_encoder()