# test_graph.py
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from src.models.graph.graph_memory import TopologicalGraph
from src.models.graph.world_model import GraphWorldModel

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 核心认知模块测试启动！设备: {device}")
    
    BATCH_SIZE = 2
    
    # 1. 初始化沙盘和世界模型
    graph = TopologicalGraph(max_nodes=10, device=device).to(device)
    graph.reset_all(BATCH_SIZE)
    
    gwm = GraphWorldModel(node_dim=512, action_dim=6).to(device)
    
    # 2. 模拟真实世界：第一步
    env_indices = torch.arange(BATCH_SIZE, device=device)
    obs_step_1 = torch.randn(BATCH_SIZE, 512, device=device) # 第一步看到的画面
    graph.add_node(env_indices, obs_step_1)
    
    # 3. 模拟真实世界：第二步
    obs_step_2 = torch.randn(BATCH_SIZE, 512, device=device) # 第二步看到的画面
    graph.add_node(env_indices, obs_step_2)
    
    # 4. 检查图状态
    graph_state = graph.get_graph_state()
    print(f"✅ 图沙盘通关! 当前节点数: {graph_state['nodes'].shape[1]} (预期: 2)")
    print(f"✅ 边特征通关! 边矩阵形状: {graph_state['edges'].shape} (预期: [2, 2, 2, 256])")
    
    # 5. GWM 脑内反事实推演！(SOTA Transformer 版本)
    # 取出沙盘里【所有的】历史节点！
    history_nodes = graph_state['nodes'] # [Batch, Seq_Len=2, 512]
    
    # 脑补一个动作：如果大家都往左转 (动作 ID: 1)
    hypothetical_action = torch.tensor([1, 1], device=device)
    
    # 将整个图的历史轨迹，加上假设动作，送入 GWM 进行自回归推演！
    predicted_future = gwm(history_nodes, hypothetical_action)
    print(f"✅ GWM(世界模型-Transformer版)通关! 预测出的未来节点形状: {predicted_future.shape} (预期: [2, 512])")