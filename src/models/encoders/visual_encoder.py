# src/models/encoders/visual_encoder.py
import torch
import torch.nn as nn
from torch.nn import functional as F
import clip

class PanoramicCLIPEncoder(nn.Module):
    """
    工业级 CLIP 视觉编码器。
    严格规定：输入必须是 [Batch, Views, C, H, W] 的浮点 Tensor (0~1 或 0~255 皆可)。
    内部自动处理 Resize 和 Normalize，严禁在外部重复处理！
    """
    def __init__(self, model_name: str = "ViT-B/32", device: str = "cuda"):
        super().__init__()
        self.device = device
        
        print(f"👁️ [Visual] Loading CLIP Backbone: {model_name}...")
        self.clip_model, _ = clip.load(model_name, device=device, jit=False)
        self.clip_model.eval()

        # 冻结参数，防止 RL 训练时发生灾难性遗忘
        for param in self.clip_model.parameters():
            param.requires_grad = False

        self.output_dim = self.clip_model.visual.output_dim
        
        # 注册标准化的均值和方差 (Buffer 不会作为参数被优化，但会随模型保存)
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 1, 3, 1, 1))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """输出形状: [Batch, Views, 512]"""
        # 1. 维度对其：如果输入是单视角 [B, C, H, W]，增加 Views 维度 -> [B, 1, C, H, W]
        if observations.dim() == 4:
            observations = observations.unsqueeze(1)
            
        b, views, c, h, w = observations.shape
        observations = observations.contiguous()

        # 2. 自动检测域并转换至 [0, 1]
        if observations.max() > 2.0:
            observations = observations.float() / 255.0

        # 3. 强制 Resize 到 CLIP 唯一的标准尺寸 224x224
        observations = observations.view(b * views, c, h, w)
        if h != 224 or w != 224:
            observations = F.interpolate(observations, size=(224, 224), mode='bicubic', align_corners=False)
        
        observations = observations.view(b, views, c, 224, 224)
        
        # 4. 唯一且绝对的归一化 (Normalization)
        observations = (observations - self.mean) / self.std
        
        # 5. 特征提取
        observations = observations.view(b * views, c, 224, 224)
        with torch.no_grad():
            model_dtype = self.clip_model.visual.conv1.weight.dtype
            visual_features = self.clip_model.visual(observations.to(model_dtype))
            
        return visual_features.view(b, views, -1).float()