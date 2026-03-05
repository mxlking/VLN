# src/models/encoders/text_modernbert.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union, List

import torch
import torch.nn as nn

# HuggingFace
from transformers import AutoTokenizer, AutoModel


@dataclass
class ModernBertTextEncoderConfig:
    """
    ModernBERT 文本编码器配置。

    设计目标：
    - 作为 VLN 指令编码器：输出 token-level embeddings [B, L, H]
    - 可冻结（默认冻结，先跑通链路）
    - 可选取 [CLS] / mean pooling（后续如果你想压缩成一个指令向量）

    model_name:
        推荐从 answerdotai/ModernBERT-base 开始（149M）。
        也能换 Large，但你现在先别急。:contentReference[oaicite:1]{index=1}
    """
    model_name: str = "answerdotai/ModernBERT-base"
    max_length: int = 128

    # 训练策略
    freeze_backbone: bool = True

    # 计算/显存
    use_fp16: bool = True  # cuda 上可用 fp16 推理更省显存
    device: Optional[str] = None  # None -> 自动

    # 输出形式
    output_token_embeddings: bool = True  # True: [B,L,H]；False: 返回 pooled [B,H]
    pooling: str = "cls"  # "cls" or "mean"（仅当 output_token_embeddings=False）


class ModernBertTextEncoder(nn.Module):
    """
    ModernBERT 指令编码器（标准接口）。

    forward(texts) -> dict:
      - input_ids: [B, L]
      - attention_mask: [B, L]
      - text_embeds: [B, L, H]  (若 output_token_embeddings=True)
        或 pooled_text: [B, H]  (若 output_token_embeddings=False)

    Why 这样设计：
    - 你的主干 Transformer 需要 token 序列（更符合 VLN 跨模态对齐）
    - 但也保留 pooled 方便做轻量 baseline
    """
    def __init__(self, cfg: ModernBertTextEncoderConfig):
        super().__init__()
        self.cfg = cfg

        # device 选择
        if cfg.device is None:
            cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device_obj = torch.device(cfg.device)

        # tokenizer + backbone
        # 注意：警告 use_fast 将在未来版本变默认，这是 HF 行为，不影响正确性。
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)
        self.backbone = AutoModel.from_pretrained(cfg.model_name)

        self.backbone.to(self.device_obj)
        self.backbone.eval()

        if cfg.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # half 推理（可选）
        if cfg.use_fp16 and self.device_obj.type == "cuda":
            self.backbone.half()

        # 缓存 hidden size
        hidden_size = getattr(self.backbone.config, "hidden_size", None)
        if hidden_size is None:
            # 保险：不同模型 config 字段可能不同
            hidden_size = getattr(self.backbone.config, "dim", None)
        if hidden_size is None:
            raise RuntimeError("Cannot infer hidden size from model config.")
        self.hidden_size = int(hidden_size)

    @torch.no_grad()
    def forward(
        self,
        texts: Union[str, List[str]],
        max_length: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        输入 texts:
          - str 或 List[str]

        返回：
          dict 包含 input_ids / attention_mask / text_embeds 或 pooled_text
        """
        if isinstance(texts, str):
            texts = [texts]

        max_length = int(max_length or self.cfg.max_length)

        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        input_ids = enc["input_ids"].to(self.device_obj)
        attention_mask = enc["attention_mask"].to(self.device_obj)

        # dtype 对齐：如果 backbone half，则输入也 half 不需要（embedding层吃 long ids）
        # 这里不对 input_ids 做 half；只保证 attention_mask 在 device 上。
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        token_embeds = outputs.last_hidden_state  # [B, L, H]

        if self.cfg.output_token_embeddings:
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "text_embeds": token_embeds,
            }

        # pooled 输出：CLS or mean
        if self.cfg.pooling == "cls":
            pooled = token_embeds[:, 0, :]  # [B, H]
        elif self.cfg.pooling == "mean":
            # mean pooling with mask
            mask = attention_mask.unsqueeze(-1).to(token_embeds.dtype)  # [B,L,1]
            summed = (token_embeds * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp_min(1.0)
            pooled = summed / denom
        else:
            raise ValueError(f"Unknown pooling: {self.cfg.pooling}")

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pooled_text": pooled,
        }


def _unit_test_text_modernbert():
    """
    单元测试：
    - 能加载
    - 输出维度正确
    - device/dtype 合理
    """
    print("Running unit test for text_modernbert.py ...")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = ModernBertTextEncoderConfig(
        model_name="answerdotai/ModernBERT-base",
        max_length=32,
        freeze_backbone=True,
        use_fp16=torch.cuda.is_available(),
        device=device,
        output_token_embeddings=True,
    )
    enc = ModernBertTextEncoder(cfg)

    out = enc(["turn left then go forward", "stop at the mirror"], max_length=16)

    assert "text_embeds" in out, "Missing text_embeds."
    assert out["input_ids"].dim() == 2
    assert out["attention_mask"].dim() == 2
    assert out["text_embeds"].dim() == 3

    B, L = out["input_ids"].shape
    assert B == 2
    assert out["text_embeds"].shape[:2] == (B, L)
    assert out["text_embeds"].shape[-1] == enc.hidden_size

    assert out["input_ids"].device.type == device
    assert out["text_embeds"].device.type == device
    assert torch.isfinite(out["text_embeds"]).all(), "NaN/Inf in text embeds."

    print("✅ text_modernbert.py unit test passed.")
    print("input_ids:", tuple(out["input_ids"].shape))
    print("text_embeds:", tuple(out["text_embeds"].shape))
    print("hidden_size:", enc.hidden_size)


if __name__ == "__main__":
    _unit_test_text_modernbert()