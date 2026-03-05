# src/models/graph/graph_batcher.py

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch


@dataclass
class GraphBatcherConfig:
    """
    图 batcher 配置。

    text_visible_to_all:
        是否让 text token 对所有 token 可见。
        当前默认 True，这是最简单且合理的初始策略。

    text_bidirectional:
        text token 之间是否全连接可见。
        当前默认 True。

    add_self_loop_if_missing:
        若输入 graph_adj 对角线上不是 1，是否自动补自环。
        默认 True，更稳。

    pad_value_vis:
        节点视觉特征 padding 值

    pad_value_pose:
        节点位姿 padding 值
    """
    text_visible_to_all: bool = True
    text_bidirectional: bool = True
    add_self_loop_if_missing: bool = True
    pad_value_vis: float = 0.0
    pad_value_pose: float = 0.0


class GraphBatcher:
    """
    把一组变长图样本整理成统一 batch。

    每个样本输入格式约定：
        {
            "node_vis_feats": Tensor [N_i, vis_dim]
            "node_pose_feats": Tensor [N_i, 3]
            "graph_adj": Tensor [N_i, N_i]
            "text_len": int
        }

    输出：
        {
            "vis_feat": [B, T_max, vis_dim]
            "pose_feat": [B, T_max, 3]
            "graph_adj": [B, S_max, S_max]   where S_max = L_max + T_max

            "node_padding_mask": [B, T_max]       True=padding
            "text_padding_mask": [B, L_max]       True=padding
            "full_key_padding_mask": [B, S_max]   True=padding

            "text_lens": [B]
            "node_lens": [B]
        }

    注意：
    - 这里不负责真正的 tokenization，只处理长度与图结构拼装
    - 文本 token 内容仍应由上层单独 pad / batch
    """
    def __init__(self, cfg: GraphBatcherConfig):
        self.cfg = cfg

    # =====================================================
    # Validation
    # =====================================================

    @staticmethod
    def _validate_single_graph_item(item: Dict) -> None:
        required_keys = ["node_vis_feats", "node_pose_feats", "graph_adj", "text_len"]
        for key in required_keys:
            if key not in item:
                raise KeyError(f"Missing required key '{key}' in graph item.")

        node_vis_feats = item["node_vis_feats"]
        node_pose_feats = item["node_pose_feats"]
        graph_adj = item["graph_adj"]
        text_len = item["text_len"]

        if node_vis_feats.dim() != 2:
            raise ValueError(
                f"node_vis_feats must be [N, vis_dim], got {tuple(node_vis_feats.shape)}"
            )
        if node_pose_feats.dim() != 2 or node_pose_feats.size(-1) != 3:
            raise ValueError(
                f"node_pose_feats must be [N, 3], got {tuple(node_pose_feats.shape)}"
            )
        if graph_adj.dim() != 2:
            raise ValueError(
                f"graph_adj must be [N, N], got {tuple(graph_adj.shape)}"
            )

        N = node_vis_feats.size(0)

        if node_pose_feats.size(0) != N:
            raise ValueError(
                f"node_pose_feats first dim must match node_vis_feats: "
                f"{node_pose_feats.size(0)} vs {N}"
            )
        if graph_adj.shape != (N, N):
            raise ValueError(
                f"graph_adj must be {(N, N)}, got {tuple(graph_adj.shape)}"
            )
        if not isinstance(text_len, int) or text_len < 0:
            raise ValueError(f"text_len must be a non-negative int, got {text_len}")

    # =====================================================
    # Padding Helpers
    # =====================================================

    def _pad_node_features(
        self,
        node_vis_feats: torch.Tensor,
        node_pose_feats: torch.Tensor,
        max_nodes: int,
    ) -> Dict[str, torch.Tensor]:
        """
        把单个样本的 node 特征 pad 到 max_nodes。
        """
        N, vis_dim = node_vis_feats.shape
        device = node_vis_feats.device
        dtype_vis = node_vis_feats.dtype
        dtype_pose = node_pose_feats.dtype

        padded_vis = torch.full(
            (max_nodes, vis_dim),
            fill_value=self.cfg.pad_value_vis,
            device=device,
            dtype=dtype_vis,
        )
        padded_pose = torch.full(
            (max_nodes, 3),
            fill_value=self.cfg.pad_value_pose,
            device=device,
            dtype=dtype_pose,
        )

        padded_vis[:N] = node_vis_feats
        padded_pose[:N] = node_pose_feats

        node_padding_mask = torch.ones(max_nodes, dtype=torch.bool, device=device)
        node_padding_mask[:N] = False  # False=valid, True=padding

        return {
            "padded_vis": padded_vis,
            "padded_pose": padded_pose,
            "node_padding_mask": node_padding_mask,
        }

    def _build_full_graph_adj(
        self,
        graph_adj_node: torch.Tensor,
        text_len: int,
        max_text_len: int,
        max_nodes: int,
    ) -> torch.Tensor:
        """
        把 node-only graph_adj 扩展成 full-sequence graph_adj。

        full sequence 布局：
            [text tokens (L_max), node tokens (T_max)]

        规则（当前版本）：
        1) text-text:
           - 若都是有效 text 位置，则按 text_bidirectional 决定是否连接
           - padding text 不连

        2) text-node:
           - 若 text 有效且 node 有效，则按 text_visible_to_all 决定是否连接
           - padding 区域不连

        3) node-node:
           - 把原始 graph_adj 放到对应左上有效子块中
           - pad 区域补 0

        Returns:
            full_graph_adj: [S_max, S_max]
        """
        N = graph_adj_node.size(0)
        device = graph_adj_node.device

        # 可选：补自环
        if self.cfg.add_self_loop_if_missing:
            graph_adj_node = graph_adj_node.clone()
            for i in range(N):
                graph_adj_node[i, i] = 1

        S_max = max_text_len + max_nodes
        full_graph_adj = torch.zeros(S_max, S_max, dtype=torch.long, device=device)

        # -----------------------------
        # 1) text-text block
        # -----------------------------
        if self.cfg.text_bidirectional and text_len > 0:
            full_graph_adj[:text_len, :text_len] = 1

        # -----------------------------
        # 2) text-node block
        # -----------------------------
        if self.cfg.text_visible_to_all and text_len > 0 and N > 0:
            # text -> node
            full_graph_adj[:text_len, max_text_len:max_text_len + N] = 1
            # node -> text
            full_graph_adj[max_text_len:max_text_len + N, :text_len] = 1

        # -----------------------------
        # 3) node-node block
        # -----------------------------
        full_graph_adj[
            max_text_len:max_text_len + N,
            max_text_len:max_text_len + N
        ] = graph_adj_node.long()

        return full_graph_adj

    def _build_text_padding_mask(
        self,
        text_len: int,
        max_text_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        构造 text padding mask。
        False=valid, True=padding
        """
        text_padding_mask = torch.ones(max_text_len, dtype=torch.bool, device=device)
        if text_len > 0:
            text_padding_mask[:text_len] = False
        return text_padding_mask

    # =====================================================
    # Public Batch API
    # =====================================================

    def batch(self, items: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        对一组 graph items 做 batch。

        Args:
            items: list of graph item dicts

        Returns:
            batched dict（见类注释）
        """
        if len(items) == 0:
            raise ValueError("items must be a non-empty list.")

        for item in items:
            self._validate_single_graph_item(item)

        B = len(items)
        device = items[0]["node_vis_feats"].device

        node_lens = [item["node_vis_feats"].size(0) for item in items]
        text_lens = [item["text_len"] for item in items]

        max_nodes = max(node_lens)
        max_text_len = max(text_lens)
        S_max = max_text_len + max_nodes

        vis_dim = items[0]["node_vis_feats"].size(1)

        batched_vis = []
        batched_pose = []
        batched_graph_adj = []
        batched_node_padding_mask = []
        batched_text_padding_mask = []
        batched_full_key_padding_mask = []

        for item in items:
            node_vis_feats = item["node_vis_feats"]
            node_pose_feats = item["node_pose_feats"]
            graph_adj_node = item["graph_adj"]
            text_len = item["text_len"]

            padded = self._pad_node_features(
                node_vis_feats=node_vis_feats,
                node_pose_feats=node_pose_feats,
                max_nodes=max_nodes,
            )

            full_graph_adj = self._build_full_graph_adj(
                graph_adj_node=graph_adj_node,
                text_len=text_len,
                max_text_len=max_text_len,
                max_nodes=max_nodes,
            )

            text_padding_mask = self._build_text_padding_mask(
                text_len=text_len,
                max_text_len=max_text_len,
                device=device,
            )

            full_key_padding_mask = torch.cat(
                [text_padding_mask, padded["node_padding_mask"]],
                dim=0
            )  # [S_max]

            batched_vis.append(padded["padded_vis"])
            batched_pose.append(padded["padded_pose"])
            batched_graph_adj.append(full_graph_adj)
            batched_node_padding_mask.append(padded["node_padding_mask"])
            batched_text_padding_mask.append(text_padding_mask)
            batched_full_key_padding_mask.append(full_key_padding_mask)

        vis_feat = torch.stack(batched_vis, dim=0)                         # [B, T_max, vis_dim]
        pose_feat = torch.stack(batched_pose, dim=0)                       # [B, T_max, 3]
        graph_adj = torch.stack(batched_graph_adj, dim=0)                  # [B, S_max, S_max]

        node_padding_mask = torch.stack(batched_node_padding_mask, dim=0)  # [B, T_max]
        text_padding_mask = torch.stack(batched_text_padding_mask, dim=0)  # [B, L_max]
        full_key_padding_mask = torch.stack(batched_full_key_padding_mask, dim=0)  # [B, S_max]

        text_lens_tensor = torch.tensor(text_lens, dtype=torch.long, device=device)
        node_lens_tensor = torch.tensor(node_lens, dtype=torch.long, device=device)

        return {
            "vis_feat": vis_feat,
            "pose_feat": pose_feat,
            "graph_adj": graph_adj,

            "node_padding_mask": node_padding_mask,
            "text_padding_mask": text_padding_mask,
            "full_key_padding_mask": full_key_padding_mask,

            "text_lens": text_lens_tensor,
            "node_lens": node_lens_tensor,
        }


# =====================================================
# Unit Test
# =====================================================

def _unit_test_graph_batcher():
    """
    最小可运行测试：
    1) 不同长度图能成功 batch
    2) 输出 shape 正确
    3) full graph adj 逻辑基本正确
    4) padding mask 正确
    """
    print("Running unit test for graph_batcher.py ...")

    torch.manual_seed(2040)

    cfg = GraphBatcherConfig(
        text_visible_to_all=True,
        text_bidirectional=True,
        add_self_loop_if_missing=True,
        pad_value_vis=0.0,
        pad_value_pose=0.0,
    )
    batcher = GraphBatcher(cfg)

    vis_dim = 8

    # Sample 1: 3 nodes, text_len=4
    item1 = {
        "node_vis_feats": torch.randn(3, vis_dim),
        "node_pose_feats": torch.randn(3, 3),
        "graph_adj": torch.tensor([
            [1, 1, 0],
            [1, 1, 1],
            [0, 1, 1],
        ], dtype=torch.long),
        "text_len": 4,
    }

    # Sample 2: 5 nodes, text_len=2
    item2 = {
        "node_vis_feats": torch.randn(5, vis_dim),
        "node_pose_feats": torch.randn(5, 3),
        "graph_adj": torch.tensor([
            [1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 1, 1],
            [0, 0, 0, 1, 1],
        ], dtype=torch.long),
        "text_len": 2,
    }

    batched = batcher.batch([item1, item2])

    vis_feat = batched["vis_feat"]
    pose_feat = batched["pose_feat"]
    graph_adj = batched["graph_adj"]
    node_padding_mask = batched["node_padding_mask"]
    text_padding_mask = batched["text_padding_mask"]
    full_key_padding_mask = batched["full_key_padding_mask"]
    text_lens = batched["text_lens"]
    node_lens = batched["node_lens"]

    # max_text_len = 4, max_nodes = 5, so S_max = 9
    assert vis_feat.shape == (2, 5, vis_dim), \
        f"vis_feat shape mismatch: got {tuple(vis_feat.shape)}"
    assert pose_feat.shape == (2, 5, 3), \
        f"pose_feat shape mismatch: got {tuple(pose_feat.shape)}"
    assert graph_adj.shape == (2, 9, 9), \
        f"graph_adj shape mismatch: got {tuple(graph_adj.shape)}"

    assert node_padding_mask.shape == (2, 5), \
        f"node_padding_mask shape mismatch: got {tuple(node_padding_mask.shape)}"
    assert text_padding_mask.shape == (2, 4), \
        f"text_padding_mask shape mismatch: got {tuple(text_padding_mask.shape)}"
    assert full_key_padding_mask.shape == (2, 9), \
        f"full_key_padding_mask shape mismatch: got {tuple(full_key_padding_mask.shape)}"

    # lens checks
    assert torch.equal(text_lens.cpu(), torch.tensor([4, 2])), \
        f"text_lens mismatch: got {text_lens}"
    assert torch.equal(node_lens.cpu(), torch.tensor([3, 5])), \
        f"node_lens mismatch: got {node_lens}"

    # padding checks
    # sample1 has only 3 nodes, so positions 3,4 in node_padding should be True
    assert node_padding_mask[0, 3:].all(), "Sample1 node padding mask incorrect."
    # sample2 has full 5 nodes, so all False
    assert (~node_padding_mask[1]).all(), "Sample2 node padding mask incorrect."

    # sample2 text_len=2, so positions 2,3 in text padding should be True
    assert text_padding_mask[1, 2:].all(), "Sample2 text padding mask incorrect."

    # numerical sanity
    assert torch.isfinite(vis_feat).all(), "vis_feat contains NaN or Inf."
    assert torch.isfinite(pose_feat).all(), "pose_feat contains NaN or Inf."
    assert ((graph_adj == 0) | (graph_adj == 1)).all(), "graph_adj must be binary."

    print("✅ graph_batcher.py unit test passed.")
    print(f"vis_feat shape:           {tuple(vis_feat.shape)}")
    print(f"graph_adj shape:          {tuple(graph_adj.shape)}")
    print(f"full_key_padding_mask:    {tuple(full_key_padding_mask.shape)}")


if __name__ == "__main__":
    _unit_test_graph_batcher()