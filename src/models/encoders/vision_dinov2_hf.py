# src/models/encoders/vision_dinov2_hf.py

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from transformers import AutoImageProcessor, AutoModel


@dataclass
class HFDINOv2Config:
    """
    Hugging Face DINOv2 加载配置。

    model_name:
        建议先用 facebook/dinov2-base
        这是官方 hub 上最稳妥的通用起点。

    device:
        "cuda" / "cpu"

    use_fp16:
        在 CUDA 上可开启半精度以节省显存。

    freeze:
        是否冻结 DINOv2 参数。
        当前阶段建议 True。
    """
    model_name: str = "facebook/dinov2-base"
    device: str = "cuda:5" if torch.cuda.is_available() else "cpu"
    use_fp16: bool = True
    freeze: bool = True


class HFDINOv2Backbone(nn.Module):
    """
    一个适配你现有视觉接口的 HF DINOv2 包装器。

    输入：
        pixel_values: [B, 3, H, W]，值域建议 [0, 1]

    输出：
        dict，包含：
            "last_hidden_state": [B, N, D]

    这样可以直接被你前面写的 ExternalDINOv2Adapter 吃掉。
    """
    def __init__(self, cfg: HFDINOv2Config):
        super().__init__()
        self.cfg = cfg
        self.device_obj = torch.device(cfg.device)

        # 官方推荐入口
        self.image_processor = AutoImageProcessor.from_pretrained(cfg.model_name)
        self.model = AutoModel.from_pretrained(cfg.model_name)

        self.model.to(self.device_obj)

        if cfg.freeze:
            for p in self.model.parameters():
                p.requires_grad = False

        self.model.eval()

        # 尝试半精度（仅 CUDA）
        if cfg.use_fp16 and self.device_obj.type == "cuda":
            self.model.half()

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor):
        """
        这里直接接收已经预处理为 tensor 的像素输入。

        注意：
        - 你的 DINOv2VisionEncoder 里已经做了 resize / 归一化到 [0,1]
        - 所以这里不再重复用 image_processor 对 tensor 做复杂处理
        - 只在必要时做 dtype / device 对齐
        """
        x = pixel_values.to(self.device_obj)

        if self.cfg.use_fp16 and self.device_obj.type == "cuda":
            x = x.half()
        else:
            x = x.float()

        outputs = self.model(pixel_values=x)

        # 保持 dict 风格，兼容你现有 adapter
        return {
            "last_hidden_state": outputs.last_hidden_state
        }


def build_hf_dinov2_backbone(
    model_name: str = "facebook/dinov2-base",
    device: Optional[str] = None,
    use_fp16: bool = True,
    freeze: bool = True,
) -> HFDINOv2Backbone:
    """
    便捷构造函数。
    """
    cfg = HFDINOv2Config(
        model_name=model_name,
        device=device or ("cuda" if torch.cuda.is_available() else "cpu"),
        use_fp16=use_fp16,
        freeze=freeze,
    )
    return HFDINOv2Backbone(cfg)


def _smoke_test_hf_dinov2():
    """
    最小 smoke test：
    1) 成功加载 HF DINOv2
    2) 成功前向
    3) 返回 last_hidden_state
    """
    print("Running smoke test for vision_dinov2_hf.py ...")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = build_hf_dinov2_backbone(
        model_name="facebook/dinov2-base",
        device=device,
        use_fp16=torch.cuda.is_available(),
        freeze=True,
    )

    x = torch.rand(1, 3, 224, 224)
    out = backbone(x)

    assert isinstance(out, dict), "Output should be a dict."
    assert "last_hidden_state" in out, "Missing last_hidden_state."
    assert out["last_hidden_state"].dim() == 3, \
        f"Expected [B, N, D], got {tuple(out['last_hidden_state'].shape)}"
    assert torch.isfinite(out["last_hidden_state"]).all(), "Output contains NaN or Inf."

    print("✅ vision_dinov2_hf.py smoke test passed.")
    print("last_hidden_state shape:", tuple(out["last_hidden_state"].shape))


if __name__ == "__main__":
    _smoke_test_hf_dinov2()