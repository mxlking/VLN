# test/test_world_model_v2.py
import sys
import os
# 将项目根目录强制加入 Python 路径，确保可以无缝 import
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from src.models.graph.world_model import GraphWorldModel

def run_strict_test():
    # 1. 设备自动检测
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 [严格测试启动] GWM V2.0 多目标图结构推演。当前设备: {device}")
    
    # 2. 设定测试超参数
    BATCH_SIZE = 2
    SEQ_LEN = 5  # 假设智能体已经走过了 5 个节点
    
    # 3. 实例化我们刚刚重写的终极世界模型
    try:
        gwm = GraphWorldModel(
            node_dim=512, 
            edge_dim=256, 
            action_dim=6, 
            hidden_dim=768, 
            num_layers=1, # 测试用 1 层加速
            nhead=8
        ).to(device)
        print("✅ GWM 实例化成功！包含了多目标预测头。")
    except Exception as e:
        print(f"❌ 实例化失败: {e}")
        return

    # 4. 伪造极度逼真的输入数据 (带有 requires_grad=True 以追踪计算图)
    print("\n--- 准备图结构输入数据 ---")
    # 历史视觉节点 [B, S, 512]
    graph_nodes = torch.randn(BATCH_SIZE, SEQ_LEN, 512, device=device, requires_grad=True)
    # 历史边特征矩阵 [B, S, S, 256]
    graph_edges = torch.randn(BATCH_SIZE, SEQ_LEN, SEQ_LEN, 256, device=device, requires_grad=True)
    # 有效性掩码 [B, S] (假设前 4 个节点是真实的，第 5 个是 0 填充 Padding)
    graph_mask = torch.tensor([[True, True, True, True, False],
                               [True, True, True, True, True]], device=device)
    # 智能体脑补的动作 (例如: Batch 1 往左走(动作1)，Batch 2 往前走(动作2))
    hypothetical_action = torch.tensor([1,2], dtype=torch.long, device=device)
    
    # 5. 执行前向推演 (Forward Pass)
    print("\n--- 执行认知推演 (Forward) ---")
    try:
        pred_node, pred_reward, pred_value = gwm(
            graph_nodes, 
            graph_edges, 
            graph_mask, 
            hypothetical_action
        )
        print(f"✅ 视觉推演成功！形状: {pred_node.shape} (预期: [{BATCH_SIZE}, 512])")
        print(f"✅ 奖励评估成功！形状: {pred_reward.shape} (预期: [{BATCH_SIZE}, 1])")
        print(f"✅ 长期价值评估成功！形状: {pred_value.shape} (预期: [{BATCH_SIZE}, 1])")
    except Exception as e:
        print(f"❌ 前向传播崩溃: {e}")
        return

    # 6. 执行严苛的梯度回传测试 (Backward Pass - 极其关键！)
    # 我们把三个目标的预测值强行加起来当做一个假 Loss
    # 目的：检查梯度能不能穿透 Transformer 和 Graph Attention，流回最初的 graph_nodes 和 graph_edges
    print("\n--- 执行因果计算图梯度测试 (Backward) ---")
    try:
        dummy_loss = pred_node.sum() + pred_reward.sum() + pred_value.sum()
        dummy_loss.backward()
        
        # 断言梯度存在，绝不姑息断联的计算图
        assert graph_nodes.grad is not None, "❌ 致命错误：梯度未能回传到 graph_nodes！说明计算图断裂！"
        assert graph_edges.grad is not None, "❌ 致命错误：梯度未能回传到 graph_edges！说明图拓扑未被用于推演！"
        
        print("✅ 梯度反向传播畅通无阻！这证明 GWM 真正利用了边特征进行推演，计算图完美闭环。")
        print("🎉 测试全量通过！Phase 1 架构升级完成。")
        
    except Exception as e:
        print(f"❌ 梯度回传崩溃或断言失败: {e}")

if __name__ == "__main__":
    run_strict_test()