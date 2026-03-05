# src/models/graph/graph_builder.py

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import math
import torch


@dataclass
class GraphBuilderConfig:
    """
    图构建器配置。

    max_nodes:
        图中最多保留多少节点。
        超过后，当前实现会丢弃最早节点（FIFO 近似）。
        这不是最优策略，但简单、稳、好调试。

    merge_distance_thresh:
        若当前位置与已有某节点的欧氏距离小于该阈值，
        则认为可以复用该节点，而不是新建节点。

    connect_distance_thresh:
        若两个节点距离小于该阈值，则可建立“局部空间边”。
        注意：这不等于真实可达性，只是一个几何近邻启发式。

    use_merge:
        是否启用节点合并（强烈建议开）

    use_spatial_edges:
        是否根据空间距离补充近邻边

    self_loop:
        是否给每个节点保留自连接

    feature_momentum:
        当命中已有节点时，用动量更新它的视觉特征：
            new_feat = m * old + (1-m) * current
        这样可以减少单步噪声。
    """
    max_nodes: int = 32
    merge_distance_thresh: float = 0.5
    connect_distance_thresh: float = 1.5
    use_merge: bool = True
    use_spatial_edges: bool = True
    self_loop: bool = True
    feature_momentum: float = 0.9


class OnlineGraphBuilder:
    """
    在线拓扑图构建器（单 episode / 单环境版）。

    设计说明：
    - 当前版本是“单样本图”，即一次维护一个 episode 的图。
    - 后面做 batch 时，你可以为每个环境各维护一个 builder，再用 graph_batcher 合并。

    每个节点保存：
    - vis_feat: Tensor [vis_dim]
    - pose: Tensor [3] = (x, y, theta)

    图边来源：
    1) 时间边：当前节点与上一个访问节点相连
    2) 空间近邻边：距离较近的节点相连（可选）

    导出：
    - node_vis_feats: [N, vis_dim]
    - node_pose_feats: [N, 3]
    - graph_adj: [N, N] (long tensor, 1=connected, 0=not connected)
    """
    def __init__(self, cfg: GraphBuilderConfig):
        self.cfg = cfg
        self.reset()

    # =====================================================
    # Basic State Management
    # =====================================================

    def reset(self) -> None:
        """
        清空当前图，开始新 episode。
        """
        self.node_vis_feats: List[torch.Tensor] = []
        self.node_pose_feats: List[torch.Tensor] = []
        self.edges: set = set()  # 存无向边，统一用 (min(i,j), max(i,j))
        self.last_node_idx: Optional[int] = None

    def num_nodes(self) -> int:
        """
        当前节点数。
        """
        return len(self.node_vis_feats)

    def is_empty(self) -> bool:
        return self.num_nodes() == 0

    # =====================================================
    # Geometry Helpers
    # =====================================================

    @staticmethod
    def _xy_distance(pose_a: torch.Tensor, pose_b: torch.Tensor) -> float:
        """
        只按 x, y 计算欧氏距离。

        Why:
        - 节点合并/近邻连接主要看空间位置
        - 朝向 theta 更多影响局部动作，不适合作为节点是否同点的主判断
        """
        dx = float(pose_a[0].item() - pose_b[0].item())
        dy = float(pose_a[1].item() - pose_b[1].item())
        return math.sqrt(dx * dx + dy * dy)

    def _find_merge_candidate(self, pose_feat: torch.Tensor) -> Optional[int]:
        """
        找到一个可合并的已有节点（最近且在阈值内）。

        Returns:
            node_idx 或 None
        """
        if self.is_empty():
            return None

        best_idx = None
        best_dist = float("inf")

        for idx, existing_pose in enumerate(self.node_pose_feats):
            dist = self._xy_distance(existing_pose, pose_feat)
            if dist < self.cfg.merge_distance_thresh and dist < best_dist:
                best_dist = dist
                best_idx = idx

        return best_idx

    # =====================================================
    # Node / Edge Updates
    # =====================================================

    def _add_node(self, vis_feat: torch.Tensor, pose_feat: torch.Tensor) -> int:
        """
        新增节点，返回其索引。

        若超过 max_nodes：
        - 当前采用最简单的 FIFO 式删除最旧节点
        - 并重建边索引

        这不是最强策略，但工程上很清晰。
        """
        # 先确保输入是 1D
        if vis_feat.dim() != 1:
            raise ValueError(f"Expected vis_feat shape [vis_dim], got {tuple(vis_feat.shape)}")
        if pose_feat.shape != (3,):
            raise ValueError(f"Expected pose_feat shape (3,), got {tuple(pose_feat.shape)}")

        # 如果超容量，删最早节点（index 0）
        if self.num_nodes() >= self.cfg.max_nodes:
            self._pop_oldest_node()

        self.node_vis_feats.append(vis_feat.detach().clone())
        self.node_pose_feats.append(pose_feat.detach().clone())
        new_idx = self.num_nodes() - 1

        if self.cfg.self_loop:
            self._add_edge(new_idx, new_idx)

        return new_idx

    def _pop_oldest_node(self) -> None:
        """
        删除最早节点，并重映射所有边索引。

        说明：
        - 这是最简单的容量控制方案
        - 删除 index 0 后，所有旧索引减 1
        """
        if self.is_empty():
            return

        # 删掉最早节点
        self.node_vis_feats.pop(0)
        self.node_pose_feats.pop(0)

        # 重建边
        new_edges = set()
        for i, j in self.edges:
            # 跳过所有涉及旧节点 0 的边
            if i == 0 or j == 0:
                continue
            new_i = i - 1
            new_j = j - 1
            new_edges.add((min(new_i, new_j), max(new_i, new_j)))
        self.edges = new_edges

        # 更新 last_node_idx
        if self.last_node_idx is not None:
            if self.last_node_idx == 0:
                self.last_node_idx = None
            else:
                self.last_node_idx -= 1

    def _add_edge(self, idx_a: int, idx_b: int) -> None:
        """
        添加无向边。
        """
        if idx_a < 0 or idx_b < 0:
            raise ValueError("Node indices must be non-negative.")
        if idx_a >= self.num_nodes() or idx_b >= self.num_nodes():
            raise ValueError(
                f"Edge index out of range: ({idx_a}, {idx_b}) with num_nodes={self.num_nodes()}"
            )

        edge = (min(idx_a, idx_b), max(idx_a, idx_b))
        self.edges.add(edge)

    def _update_existing_node(self, node_idx: int, vis_feat: torch.Tensor, pose_feat: torch.Tensor) -> None:
        """
        命中已有节点时，更新其特征（动量）和 pose。

        Why:
        - 同一地点多次观察时，视觉特征可能有噪声
        - 用 EMA 方式更新更稳
        """
        if node_idx < 0 or node_idx >= self.num_nodes():
            raise ValueError(f"node_idx out of range: {node_idx}")

        m = self.cfg.feature_momentum
        old_vis = self.node_vis_feats[node_idx]
        new_vis = m * old_vis + (1.0 - m) * vis_feat.detach()
        self.node_vis_feats[node_idx] = new_vis

        # 关键修复：
        # 不更新 node_pose_feats[node_idx]
        # 保持该节点最初的 anchor pose 不变
        # # pose 直接更新为最近一次观测（简单直接）
        # self.node_pose_feats[node_idx] = pose_feat.detach().clone()

    def _connect_spatial_neighbors(self, node_idx: int) -> None:
        """
        为某个节点补充几何近邻边。

        注意：
        - 这是启发式空间边，不保证真实拓扑可达
        - 但对你当前“先搭系统原型”是合理的
        """
        if not self.cfg.use_spatial_edges:
            return

        current_pose = self.node_pose_feats[node_idx]
        for other_idx, other_pose in enumerate(self.node_pose_feats):
            if other_idx == node_idx:
                continue
            dist = self._xy_distance(current_pose, other_pose)
            if dist <= self.cfg.connect_distance_thresh:
                self._add_edge(node_idx, other_idx)

    # =====================================================
    # Public Update API
    # =====================================================

    def step(self, vis_feat: torch.Tensor, pose_feat: torch.Tensor) -> int:
        """
        输入当前一步观测，更新图。

        Args:
            vis_feat: [vis_dim]
            pose_feat: [3]

        Returns:
            current_node_idx:
                当前这一步对应/落到的节点索引
        """
        if vis_feat.dim() != 1:
            raise ValueError(f"Expected vis_feat shape [vis_dim], got {tuple(vis_feat.shape)}")
        if pose_feat.shape != (3,):
            raise ValueError(f"Expected pose_feat shape (3,), got {tuple(pose_feat.shape)}")

        # 1) 判断是否合并到已有节点
        if self.cfg.use_merge:
            merge_idx = self._find_merge_candidate(pose_feat)
        else:
            merge_idx = None

        # 2) 新建或复用节点
        if merge_idx is None:
            current_idx = self._add_node(vis_feat, pose_feat)
        else:
            current_idx = merge_idx
            self._update_existing_node(current_idx, vis_feat, pose_feat)

        # 3) 与上一访问节点连时间边
        if self.last_node_idx is not None:
            self._add_edge(self.last_node_idx, current_idx)

        # 4) 补空间近邻边
        self._connect_spatial_neighbors(current_idx)

        # 5) 更新 last node
        self.last_node_idx = current_idx

        return current_idx

    # =====================================================
    # Export API
    # =====================================================

    def build_adjacency(self) -> torch.Tensor:
        """
        构造邻接矩阵 graph_adj: [N, N], long tensor
        1 = connected
        0 = not connected
        """
        N = self.num_nodes()
        if N == 0:
            return torch.zeros(0, 0, dtype=torch.long)

        graph_adj = torch.zeros(N, N, dtype=torch.long)

        for i, j in self.edges:
            graph_adj[i, j] = 1
            graph_adj[j, i] = 1

        if self.cfg.self_loop:
            for i in range(N):
                graph_adj[i, i] = 1

        return graph_adj

    def export_tensors(self) -> Dict[str, torch.Tensor]:
        """
        导出当前图的张量表示，直接兼容后续模型。

        Returns:
            dict:
                node_vis_feats: [N, vis_dim]
                node_pose_feats: [N, 3]
                graph_adj: [N, N]
        """
        N = self.num_nodes()
        if N == 0:
            raise RuntimeError("Cannot export graph tensors because the graph is empty.")

        node_vis_feats = torch.stack(self.node_vis_feats, dim=0)   # [N, vis_dim]
        node_pose_feats = torch.stack(self.node_pose_feats, dim=0) # [N, 3]
        graph_adj = self.build_adjacency()                         # [N, N]

        return {
            "node_vis_feats": node_vis_feats,
            "node_pose_feats": node_pose_feats,
            "graph_adj": graph_adj,
        }

    def summary(self) -> Dict[str, int]:
        """
        返回一些简单统计信息，便于调试。
        """
        return {
            "num_nodes": self.num_nodes(),
            "num_edges": len(self.edges),
            "last_node_idx": -1 if self.last_node_idx is None else int(self.last_node_idx),
        }


# =========================================================
# Unit Test
# =========================================================

def _unit_test_graph_builder():
    """
    最小可运行测试：
    1) 连续 step 后图能正常增长
    2) 合并逻辑生效
    3) 导出张量 shape 正确
    4) 邻接矩阵数值合法
    """
    print("Running unit test for graph_builder.py ...")

    torch.manual_seed(2039)

    cfg = GraphBuilderConfig(
        max_nodes=8,
        merge_distance_thresh=0.4,
        connect_distance_thresh=1.2,
        use_merge=True,
        use_spatial_edges=True,
        self_loop=True,
        feature_momentum=0.9,
    )

    builder = OnlineGraphBuilder(cfg)

    vis_dim = 16

    # Step 1: 新节点
    vis_1 = torch.randn(vis_dim)
    pose_1 = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
    idx_1 = builder.step(vis_1, pose_1)
    assert idx_1 == 0, f"Expected first node idx=0, got {idx_1}"

    # Step 2: 很近，应该合并到节点 0
    vis_2 = torch.randn(vis_dim)
    pose_2 = torch.tensor([0.1, 0.1, 0.05], dtype=torch.float32)
    idx_2 = builder.step(vis_2, pose_2)
    assert idx_2 == 0, f"Expected merge to node 0, got {idx_2}"

    # Step 3: 远一点，新节点
    vis_3 = torch.randn(vis_dim)
    pose_3 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
    idx_3 = builder.step(vis_3, pose_3)
    assert idx_3 == 1, f"Expected new node idx=1, got {idx_3}"

    # Step 4: 再远一点，新节点
    vis_4 = torch.randn(vis_dim)
    pose_4 = torch.tensor([2.2, 0.0, 0.0], dtype=torch.float32)
    idx_4 = builder.step(vis_4, pose_4)
    assert idx_4 == 2, f"Expected new node idx=2, got {idx_4}"

    summary = builder.summary()
    assert summary["num_nodes"] == 3, f"Expected 3 nodes after merge/new steps, got {summary['num_nodes']}"

    exported = builder.export_tensors()
    node_vis_feats = exported["node_vis_feats"]
    node_pose_feats = exported["node_pose_feats"]
    graph_adj = exported["graph_adj"]

    # shape checks
    assert node_vis_feats.shape == (3, vis_dim), \
        f"node_vis_feats shape mismatch: got {tuple(node_vis_feats.shape)}"
    assert node_pose_feats.shape == (3, 3), \
        f"node_pose_feats shape mismatch: got {tuple(node_pose_feats.shape)}"
    assert graph_adj.shape == (3, 3), \
        f"graph_adj shape mismatch: got {tuple(graph_adj.shape)}"

    # graph_adj should be finite and in {0,1}
    assert torch.isfinite(graph_adj).all(), "graph_adj contains NaN or Inf."
    assert ((graph_adj == 0) | (graph_adj == 1)).all(), "graph_adj must be binary."

    # self loop checks
    assert torch.all(graph_adj.diag() == 1), "Self loops should be 1 on diagonal."

    # symmetry check
    assert torch.equal(graph_adj, graph_adj.t()), "graph_adj should be symmetric."

    print("✅ graph_builder.py unit test passed.")
    print(f"summary: {summary}")
    print(f"graph_adj:\n{graph_adj}")


if __name__ == "__main__":
    _unit_test_graph_builder()