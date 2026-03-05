# src/models/encoders/vision_dinov2.py

from dataclasses import dataclass
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DINOv2VisionEncoderConfig:
    """
    DINOv2 视觉编码器配置。

    output_dim:
        最终输出给主模型的 vis_feat 维度。
        必须与你 train/eval 配置里的 vis_dim 对齐。

    image_size:
        统一 resize 的输入尺寸。
        DINOv2 常见默认是 224。

    backend:
        目前支持：
        - "cnn_fallback"   : 内置可运行轻量 CNN
        - "external_dinov2": 外部真实 DINOv2 模型对象

    use_depth:
        是否使用 depth。
        DINOv2 本身通常只吃 RGB，但我们可以把 depth 统计量作为附加几何信号。

    freeze_external_backbone:
        若使用真实 DINOv2，初次接入建议冻结。

    append_depth_stats:
        是否在最终投影前拼接 depth 全局统计量。
        这样能保留一些基础几何信息，不会浪费 Habitat 的 depth。

    eps:
        数值稳定项。
    """
    output_dim: int = 96
    image_size: int = 224
    backend: str = "cnn_fallback"   # "cnn_fallback" | "external_dinov2"
    use_depth: bool = True
    freeze_external_backbone: bool = True
    append_depth_stats: bool = True
    eps: float = 1e-6


class SpatialCNNFallback(nn.Module):
    """
    一个轻量卷积后端。

    用途：
    - 让视觉模块现在就能跑
    - 当真实 DINOv2 暂时没接上时，链路不断
    - 比之前纯统计量更保留空间结构
    """
    def __init__(self, in_channels: int = 3, hidden_dim: int = 256):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.GELU(),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GELU(),

            nn.Conv2d(128, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.encoder(x)              # [B, C, h, w]
        feat = self.pool(feat_map).flatten(1)   # [B, C]
        return feat


class ExternalDINOv2Adapter(nn.Module):
    """
    适配外部传入的真实 DINOv2 模型输出。

    常见可兼容格式：
    1) Tensor [B, D]           -> 直接用
    2) Tensor [B, N, D]        -> token 平均池化
    3) Tensor [B, C, H, W]     -> GAP
    4) Dict[str, Tensor]       -> 按候选 key 挑选

    这样做是为了不把接口死绑在某个具体 repo / 某种返回值上。
    """
    CANDIDATE_KEYS = [
        "pooler_output",
        "last_hidden_state",
        "x_norm_clstoken",
        "x_norm_patchtokens",
        "image_embeds",
        "embeddings",
        "features",
        "feature",
        "cls_token",
        "patch_tokens",
    ]

    def __init__(self):
        super().__init__()

    def _tensor_to_vector(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            # [B, D]
            return x

        if x.dim() == 3:
            # [B, N, D]
            return x.mean(dim=1)

        if x.dim() == 4:
            # [B, C, H, W]
            return x.mean(dim=(2, 3))

        raise ValueError(f"Unsupported tensor shape from external DINOv2: {tuple(x.shape)}")

    def forward(self, external_output: Union[torch.Tensor, Dict[str, Any], Any]) -> torch.Tensor:
        # 直接 tensor
        if isinstance(external_output, torch.Tensor):
            return self._tensor_to_vector(external_output)

        # dict-like
        if isinstance(external_output, dict):
            for key in self.CANDIDATE_KEYS:
                if key in external_output and isinstance(external_output[key], torch.Tensor):
                    return self._tensor_to_vector(external_output[key])

            for _, value in external_output.items():
                if isinstance(value, torch.Tensor):
                    return self._tensor_to_vector(value)

            raise RuntimeError("External DINOv2 output dict does not contain any tensor value.")

        # 某些 HF / repo 输出可能是对象，带属性
        for key in self.CANDIDATE_KEYS:
            if hasattr(external_output, key):
                value = getattr(external_output, key)
                if isinstance(value, torch.Tensor):
                    return self._tensor_to_vector(value)

        raise TypeError(
            f"External DINOv2 output must be Tensor, dict, or object with tensor attrs; got {type(external_output)}"
        )


class DINOv2VisionEncoder(nn.Module):
    """
    统一视觉编码器（以 DINOv2 为目标后端）。

    当前支持两种模式：
    1) cnn_fallback:
       - 立即可运行
       - 工程保底
    2) external_dinov2:
       - 使用外部真实 DINOv2 模型对象
       - 本模块负责预处理 + 输出适配 + 压缩到 vis_feat

    设计重点：
    - 先统一接口
    - 后续替换模型只改实例化，不改整个数据流
    """

    def __init__(
        self,
        cfg: DINOv2VisionEncoderConfig,
        external_dinov2_model: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.cfg = cfg

        if cfg.backend not in ("cnn_fallback", "external_dinov2"):
            raise ValueError(f"Unsupported backend: {cfg.backend}")

        self.external_dinov2_model = external_dinov2_model
        self.external_adapter = ExternalDINOv2Adapter()

        self.fallback_backbone = SpatialCNNFallback(in_channels=3, hidden_dim=256)

        # 外部 DINOv2 原始维度未知，用 lazy linear 自适应
        self.external_proj = nn.LazyLinear(256)

        self.final_proj = nn.Sequential(
            nn.LazyLinear(256),
            nn.GELU(),
            nn.Linear(256, cfg.output_dim),
        )

        if cfg.backend == "external_dinov2":
            if self.external_dinov2_model is None:
                raise ValueError(
                    "backend='external_dinov2' requires external_dinov2_model to be provided."
                )
            if cfg.freeze_external_backbone:
                for p in self.external_dinov2_model.parameters():
                    p.requires_grad = False

    # =====================================================
    # Preprocess
    # =====================================================

    def _prepare_rgb(self, rgb: torch.Tensor) -> torch.Tensor:
        """
        输入支持：
        - [B, H, W, 3]
        - [B, 3, H, W]

        输出统一：
        - [B, 3, image_size, image_size]
        """
        if rgb.dim() != 4:
            raise ValueError(f"Expected rgb rank 4, got shape {tuple(rgb.shape)}")

        if rgb.shape[-1] == 3:
            rgb = rgb.permute(0, 3, 1, 2).contiguous()
        elif rgb.shape[1] == 3:
            pass
        else:
            raise ValueError(f"Unsupported rgb shape: {tuple(rgb.shape)}")

        rgb = rgb.float()
        if rgb.max() > 1.5:
            rgb = rgb / 255.0

        rgb = F.interpolate(
            rgb,
            size=(self.cfg.image_size, self.cfg.image_size),
            mode="bilinear",
            align_corners=False,
        )

        rgb = torch.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0)
        return rgb

    def _prepare_depth(self, depth: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """
        输入支持：
        - [B, H, W, 1]
        - [B, 1, H, W]
        - [B, H, W]

        输出统一：
        - [B, 1, image_size, image_size]
        """
        if depth is None:
            return None

        if depth.dim() == 4 and depth.shape[-1] == 1:
            depth = depth.permute(0, 3, 1, 2).contiguous()
        elif depth.dim() == 4 and depth.shape[1] == 1:
            pass
        elif depth.dim() == 3:
            depth = depth.unsqueeze(1)
        else:
            raise ValueError(f"Unsupported depth shape: {tuple(depth.shape)}")

        depth = depth.float()
        depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)

        depth = F.interpolate(
            depth,
            size=(self.cfg.image_size, self.cfg.image_size),
            mode="bilinear",
            align_corners=False,
        )

        return depth

    def _compute_depth_stats(
        self,
        depth: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """
        depth 全局统计量：
        [mean, std, min, max]
        """
        if not (self.cfg.use_depth and self.cfg.append_depth_stats):
            return None

        if depth is None:
            return torch.zeros(batch_size, 4, device=device, dtype=torch.float32)

        d = depth.flatten(1)
        d_mean = d.mean(dim=1, keepdim=True)
        d_std = d.std(dim=1, keepdim=True, unbiased=False).clamp_min(self.cfg.eps)
        d_min = d.min(dim=1, keepdim=True).values
        d_max = d.max(dim=1, keepdim=True).values

        stats = torch.cat([d_mean, d_std, d_min, d_max], dim=1)
        return stats

    # =====================================================
    # Backends
    # =====================================================

    def _forward_fallback(self, rgb: torch.Tensor) -> torch.Tensor:
        """
        fallback 后端只吃 RGB。
        """
        return self.fallback_backbone(rgb)

    def _forward_external_dinov2(self, rgb: torch.Tensor) -> torch.Tensor:
        """
        调用外部 DINOv2 模型。
        尽量兼容：
        1) model(pixel_values=rgb)
        2) model(rgb)
        """
        if self.external_dinov2_model is None:
            raise RuntimeError("external_dinov2_model is None.")

        if self.cfg.freeze_external_backbone:
            with torch.no_grad():
                try:
                    out = self.external_dinov2_model(pixel_values=rgb)
                except TypeError:
                    out = self.external_dinov2_model(rgb)
        else:
            try:
                out = self.external_dinov2_model(pixel_values=rgb)
            except TypeError:
                out = self.external_dinov2_model(rgb)

        feat = self.external_adapter(out)  # [B, D?]

        # ------------------------------
        # 关键：dtype 对齐
        # Why:
        # 外部 DINOv2 可能是 fp16（为了省显存/加速），
        # 但我们自己的 Linear 默认是 fp32。
        # 这里强制让投影层的参数 dtype 跟随输入 dtype，避免 Half/Float 混用报错。
        # ------------------------------
        target_dtype = feat.dtype
        # 把投影层（LazyLinear）整体 cast 到输入 dtype
        self.external_proj = self.external_proj.to(dtype=target_dtype)

        feat = self.external_proj(feat)    # [B, 256]
        return feat

    # =====================================================
    # Public Forward
    # =====================================================

    def forward(
        self,
        rgb: torch.Tensor,
        depth: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        输入：
            rgb:   [B, H, W, 3] or [B, 3, H, W]
            depth: [B, H, W, 1] / [B, 1, H, W] / [B, H, W] / None

        输出：
            vis_feat: [B, output_dim]
        """
        rgb = self._prepare_rgb(rgb)
        depth = self._prepare_depth(depth) if self.cfg.use_depth else None

        batch_size = rgb.size(0)
        device = rgb.device

        if self.cfg.backend == "cnn_fallback":
            core_feat = self._forward_fallback(rgb=rgb)            # [B, 256]
        else:
            core_feat = self._forward_external_dinov2(rgb=rgb)     # [B, 256]

        pieces = [core_feat]

        depth_stats = self._compute_depth_stats(depth=depth, batch_size=batch_size, device=device)
        if depth_stats is not None:
            pieces.append(depth_stats)

        fused = torch.cat(pieces, dim=1)
        # 让 final_proj dtype 跟随 fused（fp16/fp32 都可）
        self.final_proj = self.final_proj.to(dtype=fused.dtype)
        vis_feat = self.final_proj(fused)  # [B, output_dim]
        return vis_feat


# =====================================================
# Unit Tests
# =====================================================

class _MockExternalDINOv2(nn.Module):
    """
    一个假外部 DINOv2，用于测试 external_dinov2 分支。
    返回类似 token 特征。
    """
    def __init__(self, token_dim: int = 768, num_tokens: int = 257):
        super().__init__()
        self.token_dim = token_dim
        self.num_tokens = num_tokens

    def forward(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = pixel_values.size(0)
        tokens = torch.randn(B, self.num_tokens, self.token_dim, device=pixel_values.device, dtype=pixel_values.dtype)
        return {"last_hidden_state": tokens}


def _unit_test_vision_dinov2():
    """
    测试：
    1) fallback 分支可运行
    2) external_dinov2 分支可运行
    3) 输出 shape 正确
    4) 数值有限
    """
    print("Running unit test for vision_dinov2.py ...")

    torch.manual_seed(2044)

    B, H, W = 2, 256, 256
    rgb = torch.randint(0, 256, (B, H, W, 3), dtype=torch.uint8)
    depth = torch.rand(B, H, W, 1, dtype=torch.float32)

    # ---------------------------------
    # Test 1: fallback
    # ---------------------------------
    cfg_fb = DINOv2VisionEncoderConfig(
        output_dim=96,
        image_size=224,
        backend="cnn_fallback",
        use_depth=True,
        freeze_external_backbone=True,
        append_depth_stats=True,
    )
    enc_fb = DINOv2VisionEncoder(cfg_fb)
    out_fb = enc_fb(rgb=rgb, depth=depth)

    assert out_fb.shape == (B, 96), \
        f"Fallback output shape mismatch: got {tuple(out_fb.shape)}"
    assert torch.isfinite(out_fb).all(), "Fallback output contains NaN or Inf."

    # ---------------------------------
    # Test 2: external_dinov2
    # ---------------------------------
    mock_dino = _MockExternalDINOv2(token_dim=768, num_tokens=257)

    cfg_ext = DINOv2VisionEncoderConfig(
        output_dim=96,
        image_size=224,
        backend="external_dinov2",
        use_depth=True,
        freeze_external_backbone=True,
        append_depth_stats=True,
    )
    enc_ext = DINOv2VisionEncoder(cfg_ext, external_dinov2_model=mock_dino)
    out_ext = enc_ext(rgb=rgb, depth=depth)

    assert out_ext.shape == (B, 96), \
        f"External DINOv2 output shape mismatch: got {tuple(out_ext.shape)}"
    assert torch.isfinite(out_ext).all(), "External DINOv2 output contains NaN or Inf."

    print("✅ vision_dinov2.py unit test passed.")
    print(f"fallback output shape: {tuple(out_fb.shape)}")
    print(f"external output shape: {tuple(out_ext.shape)}")


if __name__ == "__main__":
    _unit_test_vision_dinov2()