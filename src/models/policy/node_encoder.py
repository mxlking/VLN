# src/models/policy/node_encoder.py

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GraphNodeEncoderConfig:
    """
    配置类：把关键超参数集中管理，便于后续统一改动与实验记录。
    A small config container so later ablations are easy and clean.
    """
    vis_dim: int = 512           # 输入视觉特征维度，例如来自 CLIP / ResNet / ViT
    pose_dim: int = 3            # 原始位姿维度，默认 (x, y, theta)
    hidden_dim: int = 768        # 输出 token 维度，通常与 Transformer hidden size 对齐
    dropout: float = 0.1         # 轻量 dropout，防止早期训练过拟合
    use_pose_norm: bool = True   # 是否对位置做归一化（更稳）
    eps: float = 1e-6            # 数值稳定用


class PosePreprocessor(nn.Module):
    """
    对原始 pose = (x, y, theta) 做基础几何预处理。

    Why:
    1) theta 是周期变量，直接输入 theta 会在 -pi 和 pi 处产生“人为断裂”；
       用 sin/cos 展开后，模型更容易学习方向连续性。
    2) x, y 的量纲可能和视觉特征尺度差异较大，适度归一化更稳。

    输入:
        pose: [B, T, 3] -> (x, y, theta)
    输出:
        pose_feat: [B, T, 4] -> (x, y, sin(theta), cos(theta))
    """
    def __init__(self, use_pose_norm: bool = True, eps: float = 1e-6):
        super().__init__()
        self.use_pose_norm = use_pose_norm
        self.eps = eps

    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pose: [B, T, 3]
        Returns:
            pose_feat: [B, T, 4]
        """
        if pose.dim() != 3 or pose.size(-1) != 3:
            raise ValueError(
                f"Expected pose shape [B, T, 3], but got {tuple(pose.shape)}"
            )

        x = pose[..., 0]
        y = pose[..., 1]
        theta = pose[..., 2]

        # 先做一次数值清理，避免上游偶发 NaN/Inf 传进来
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        y = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        theta = torch.nan_to_num(theta, nan=0.0, posinf=0.0, neginf=0.0)

        # 对 x, y 做样本内、时间维归一化
        # 关键：unbiased=False，避免 T=1 时 std 变成 NaN
        if self.use_pose_norm:
            x_mean = x.mean(dim=1, keepdim=True)
            y_mean = y.mean(dim=1, keepdim=True)

            x_std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(self.eps)
            y_std = y.std(dim=1, keepdim=True, unbiased=False).clamp_min(self.eps)

            x = (x - x_mean) / x_std
            y = (y - y_mean) / y_std

        # theta 不做标准化，直接转成 sin/cos 更稳
        sin_t = torch.sin(theta)
        cos_t = torch.cos(theta)

        pose_feat = torch.stack([x, y, sin_t, cos_t], dim=-1)  # [B, T, 4]
        return pose_feat


class GraphNodeEncoder(nn.Module):
    """
    将视觉特征和位姿特征融合为统一的 Node Token。

    Design philosophy:
    - 视觉是主体（what I see）
    - 位姿是结构约束（where I am / how I face）
    - 不能只做死板相加，否则 pose 的影响力不可控
    - 用一个轻量 gate 学习“当前这一步，pose 应该注入多少”

    输入:
        vis_feat:  [B, T, vis_dim]
        pose_feat: [B, T, 3]  原始 (x, y, theta)

    输出:
        node_token: [B, T, hidden_dim]
    """
    def __init__(self, cfg: GraphNodeEncoderConfig):
        super().__init__()
        self.cfg = cfg

        # 预处理 pose，把 (x, y, theta) -> (x, y, sin(theta), cos(theta))
        self.pose_preprocess = PosePreprocessor(
            use_pose_norm=cfg.use_pose_norm,
            eps=cfg.eps
        )

        # 视觉投影到统一 hidden 维度
        self.vis_proj = nn.Linear(cfg.vis_dim, cfg.hidden_dim)

        # 几何特征投影到统一 hidden 维度
        # 输入维度是 4，而不是原始 pose_dim=3
        self.pose_proj = nn.Sequential(
            nn.Linear(4, cfg.hidden_dim // 2),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim // 2, cfg.hidden_dim)
        )

        # 门控融合：决定在每个 token 上，pose 注入多少信息
        # gate = sigmoid(MLP([vis_emb, pose_emb])) ∈ (0,1)
        self.fuse_gate = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.Sigmoid()
        )

        # 融合后做轻量前馈增强
        self.post_fuse = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout)
        )

        self.layer_norm = nn.LayerNorm(cfg.hidden_dim)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """
        显式初始化，避免默认初始化在深层训练早期不稳定。
        Keep initialization simple and robust.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, vis_feat: torch.Tensor, pose_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            vis_feat:  [B, T, vis_dim]
            pose_feat: [B, T, 3] raw pose = (x, y, theta)

        Returns:
            node_token: [B, T, hidden_dim]
        """
        if vis_feat.dim() != 3:
            raise ValueError(
                f"Expected vis_feat shape [B, T, C], but got {tuple(vis_feat.shape)}"
            )
        if pose_feat.dim() != 3 or pose_feat.size(-1) != 3:
            raise ValueError(
                f"Expected pose_feat shape [B, T, 3], but got {tuple(pose_feat.shape)}"
            )
        if vis_feat.size(0) != pose_feat.size(0) or vis_feat.size(1) != pose_feat.size(1):
            raise ValueError(
                "vis_feat and pose_feat must have the same batch/time dimensions, "
                f"got vis={tuple(vis_feat.shape)}, pose={tuple(pose_feat.shape)}"
            )

        # [B, T, hidden_dim]
        vis_emb = self.vis_proj(vis_feat)

        # [B, T, 4]
        pose_geom = self.pose_preprocess(pose_feat)

        # [B, T, hidden_dim]
        pose_emb = self.pose_proj(pose_geom)

        # [B, T, hidden_dim]
        gate = self.fuse_gate(torch.cat([vis_emb, pose_emb], dim=-1))

        # 为什么这样融合：
        # fused = vis + gate * pose
        # 视觉作为主干，几何作为条件性修正项。
        # 这样比 vis+pose 更稳，也比 concat 后大 MLP 更轻量。
        fused = vis_emb + gate * pose_emb

        # 再做一次轻量增强 + 残差 + LayerNorm
        # 这是 Transformer 风格的稳定写法。
        out = self.layer_norm(fused + self.post_fuse(fused))
        return out


# =========================================================
# Unit Test
# 每个模块必须自带测试：验证 shape、数值稳定性、基本可反向传播
# =========================================================
def _unit_test_graph_node_encoder():
    """
    使用伪造张量做最小可运行测试。
    你可以直接运行本文件进行检查。
    """
    print("Running unit test for GraphNodeEncoder...")

    torch.manual_seed(42)

    # 假设一个小 batch：2 条轨迹，每条 5 个节点
    B, T = 2, 5
    vis_dim = 512
    hidden_dim = 768

    cfg = GraphNodeEncoderConfig(
        vis_dim=vis_dim,
        pose_dim=3,
        hidden_dim=hidden_dim,
        dropout=0.1,
        use_pose_norm=True
    )
    model = GraphNodeEncoder(cfg)

    # 构造伪视觉特征 [B, T, vis_dim]
    vis_feat = torch.randn(B, T, vis_dim)

    # 构造伪位姿 [B, T, 3]
    # x, y 可任意，theta 取 [-pi, pi]
    xy = torch.randn(B, T, 2) * 3.0
    theta = (torch.rand(B, T, 1) * 2.0 - 1.0) * math.pi
    pose_feat = torch.cat([xy, theta], dim=-1)

    # 前向
    node_token = model(vis_feat, pose_feat)

    # 1) 维度检查
    assert node_token.shape == (B, T, hidden_dim), (
        f"Output shape mismatch: expected {(B, T, hidden_dim)}, "
        f"got {tuple(node_token.shape)}"
    )

    # 2) 数值稳定性检查
    assert torch.isfinite(node_token).all(), "Output contains NaN or Inf."

    # 3) 反向传播检查
    loss = node_token.mean()
    loss.backward()

    # 至少确保某些关键参数拿到了梯度
    grad_ok = model.vis_proj.weight.grad is not None and torch.isfinite(model.vis_proj.weight.grad).all()
    assert grad_ok, "Gradient check failed for vis_proj.weight."

    print("✅ GraphNodeEncoder unit test passed.")
    print(f"Output shape: {tuple(node_token.shape)}")
    print(f"Output mean: {node_token.mean().item():.6f}")
    print(f"Output std:  {node_token.std().item():.6f}")


if __name__ == "__main__":
    _unit_test_graph_node_encoder()