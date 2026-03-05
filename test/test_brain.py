# test_brain.py
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from src.models.policy.main_transformer import MainDecisionTransformer

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 [终极版无阉割] 跨模态决策中枢测试启动！设备: {device}")
    
    BATCH_SIZE = 2
    
    # 1. 初始化 Transformer (包含 FFN 和 Pre-LayerNorm)
    brain = MainDecisionTransformer(hidden_dim=768, node_dim=512, edge_dim=256, num_layers=2, dropout=0.1).to(device)
    
    # 2. 伪造各个模块的输出 (模拟现实)
    # 语言指令 (Q) - 假设一句话有 15 个 Token
    text_embeds = torch.randn(BATCH_SIZE, 15, 768, device=device, requires_grad=True) 
    text_mask = torch.ones(BATCH_SIZE, 15, dtype=torch.bool, device=device)
    
    # 历史地图 (K/V) - 假设历史走过 5 个节点
    graph_nodes = torch.randn(BATCH_SIZE, 5, 512, device=device, requires_grad=True)  
    graph_edges = torch.randn(BATCH_SIZE, 5, 5, 256, device=device, requires_grad=True)
    graph_mask = torch.ones(BATCH_SIZE, 5, dtype=torch.bool, device=device)
    
    # GWM 脑补的未来 (Optional K/V) - 假设脑补了 2 种未来
    future_nodes = torch.randn(BATCH_SIZE, 2, 512, device=device, requires_grad=True) 
    
    try:
        # 3. 🧠 启动核心融合！(前向传播)
        global_state = brain(
            text_embeds=text_embeds,
            text_mask=text_mask,
            graph_nodes=graph_nodes,
            graph_edges=graph_edges,
            graph_mask=graph_mask,
            future_nodes=future_nodes
        )
        print(f"✅ 前向传播 (Forward) 通关! 决策向量形状: {global_state.shape} (预期: [2, 768])")
        
        # 4. 🩸 极限抗压测试：反向传播 (Backward)
        # 模拟计算了一个 Loss，看看梯度能不能穿透复杂的 FFN 和跨模态注意力，流回各个输入！
        dummy_loss = global_state.sum()
        dummy_loss.backward()
        
        # 检查梯度是否存活
        assert text_embeds.grad is not None, "语言指令梯度断裂！"
        assert graph_nodes.grad is not None, "图节点梯度断裂！"
        assert future_nodes.grad is not None, "GWM 脑补未来梯度断裂！"
        assert graph_edges.grad is not None, "图边缘特征梯度断裂！"
        
        print(f"✅ 反向传播 (Backward) 通关! 梯度完美流经 Pre-LN, FFN 和 Attention。")
        print(f"🎉 你的 SOTA 决策大脑已经完全准备就绪！")
        
    except Exception as e:
        print(f"❌ 灾难性报错发生:\n{e}")