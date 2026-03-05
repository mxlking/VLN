# test/test_encoders.py
import sys
import os
# 这一行是魔法：强行把 SOTA_VLN_Core 这个根目录加入 Python 的大脑
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from src.models.encoders.visual_encoder import PanoramicCLIPEncoder
from src.models.encoders.instruction_encoder import InstructionEncoder

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 测试启动！当前设备: {device}")
    
    try:
        # 1. 测试视觉
        vis_enc = PanoramicCLIPEncoder(device=device).to(device)
        dummy_img = torch.randint(0, 255, (2, 1, 3, 256, 256)).float().to(device) # [Batch, View, C, H, W]
        vis_feat = vis_enc(dummy_img)
        print(f"✅ 视觉大模型通关! 输出特征形状: {vis_feat.shape} (预期: [2, 1, 512])")
        
        # 2. 测试语言
        text_enc = InstructionEncoder(device=device).to(device)
        dummy_texts = ["Walk to the kitchen.", "Stop at the sofa."]
        text_feat, mask = text_enc(dummy_texts)
        print(f"✅ 语言大模型通关! 输出特征形状: {text_feat.shape} (预期: [2, 序列长度, 768])")
        
    except Exception as e:
        print(f"❌ 完蛋，还是报错了: {e}")