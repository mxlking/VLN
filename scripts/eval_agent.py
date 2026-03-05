# scripts/eval_agent.py

"""
Evaluation script for the Graph-Structured Dreamer-Style VLN Agent.

Current status:
- Fully runnable in synthetic rollout mode
- Compatible with future real Habitat wrapper integration

What this script evaluates right now:
1) Model loading
2) Eval-mode forward pass
3) Step-by-step rollout loop
4) Basic action/value/reward statistics
5) Checkpoint restore path

Important:
- This is an engineering-valid evaluation skeleton.
- For real VLN metrics (SR / SPL / nav error), you still need a real Habitat env wrapper.
"""

from dataclasses import dataclass
from typing import Dict, Optional
import math
import os
import random

import torch

from src.models.policy.main_transformer import (
    MainTransformerAgent,
    MainTransformerConfig,
)
from scripts.train_imitation import (
    TrainImitationConfig,
    build_default_model_config,
    set_seed,
)


# =========================================================
# 1. Config
# =========================================================

@dataclass
class EvalConfig:
    """
    评估脚本配置。
    """
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 999

    # synthetic rollout
    batch_size: int = 2
    text_len: int = 8
    node_len: int = 6
    vocab_size: int = 1000
    vis_dim: int = 96
    action_dim: int = 4

    # rollout control
    rollout_steps: int = 5
    deterministic_state: bool = True
    deterministic_wm: bool = True
    action_temperature: float = 1.0
    sample_actions: bool = False    # eval 默认更偏 greedy
    gumbel_hard: bool = False

    # checkpoint
    checkpoint_path: Optional[str] = None

    # mode
    synthetic_mode: bool = True


# =========================================================
# 2. Synthetic Eval Environment
# =========================================================

class EvalEnvInterface:
    """
    评估环境接口。

    后续你接 Habitat 时，只要实现：
        reset() -> batch-like obs dict
        step(action_index) -> next obs dict
    即可复用 eval 主循环。
    """
    def reset(self) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def step(self, action_index: torch.Tensor) -> Dict[str, torch.Tensor]:
        raise NotImplementedError


class SyntheticEvalEnv(EvalEnvInterface):
    """
    一个可直接运行的 synthetic rollout 环境。

    它不模拟真实导航物理，只做这些事：
    - 提供与主模型兼容的观测 batch
    - 接收动作
    - 随着 step 推进，稍微扰动 visual / pose / graph
    - 保持整体接口与未来 Habitat wrapper 一致

    Why this is useful:
    - 现在就能验证 eval pipeline
    - 先查模型/脚本问题，再接真实环境
    """
    def __init__(self, cfg: EvalConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.current_step = 0
        self.obs = None

    def _make_initial_obs(self) -> Dict[str, torch.Tensor]:
        B = self.cfg.batch_size
        L = self.cfg.text_len
        T = self.cfg.node_len
        S = L + T

        input_ids = torch.randint(
            low=1, high=self.cfg.vocab_size, size=(B, L), device=self.device
        )
        attention_mask = torch.ones(B, L, dtype=torch.long, device=self.device)

        # 模拟变长文本
        for b in range(B):
            valid_len = random.randint(max(1, L // 2), L)
            if valid_len < L:
                input_ids[b, valid_len:] = 0
                attention_mask[b, valid_len:] = 0

        vis_feat = torch.randn(B, T, self.cfg.vis_dim, device=self.device)

        xy = torch.randn(B, T, 2, device=self.device) * 2.0
        theta = (torch.rand(B, T, 1, device=self.device) * 2.0 - 1.0) * math.pi
        pose_feat = torch.cat([xy, theta], dim=-1)

        graph_adj = torch.ones(B, S, S, dtype=torch.long, device=self.device)
        for b in range(B):
            for i in range(S):
                graph_adj[b, i, i] = 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "vis_feat": vis_feat,
            "pose_feat": pose_feat,
            "graph_adj": graph_adj,
        }

    def reset(self) -> Dict[str, torch.Tensor]:
        self.current_step = 0
        self.obs = self._make_initial_obs()
        return self.obs

    def step(self, action_index: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        用动作更新 synthetic 观测。

        这里不是物理精确模拟，只做一个“接口正确”的状态推进：
        - 视觉特征加一点噪声
        - pose 根据动作粗略变化
        - graph 基本保持稳定
        """
        if self.obs is None:
            raise RuntimeError("Environment must be reset() before step().")

        self.current_step += 1

        vis_feat = self.obs["vis_feat"]
        pose_feat = self.obs["pose_feat"]

        B, T, _ = pose_feat.shape

        # 视觉特征小幅扰动
        vis_feat = vis_feat + 0.03 * torch.randn_like(vis_feat)

        # 根据动作粗略更新最后一个 node 的 pose（仅作接口演示）
        # 动作约定: 0=stop, 1=forward, 2=left, 3=right
        last_pose = pose_feat[:, -1, :].clone()  # [B, 3]

        stop_mask = (action_index == 0)
        forward_mask = (action_index == 1)
        left_mask = (action_index == 2)
        right_mask = (action_index == 3)

        # theta
        last_pose[left_mask, 2] -= 0.15
        last_pose[right_mask, 2] += 0.15

        # forward: 朝当前朝向方向前进一点点
        if forward_mask.any():
            theta = last_pose[forward_mask, 2]
            last_pose[forward_mask, 0] += 0.2 * torch.cos(theta)
            last_pose[forward_mask, 1] += 0.2 * torch.sin(theta)

        # 用滚动方式更新 node 序列：丢掉最早一个，加入新末尾
        pose_feat = torch.roll(pose_feat, shifts=-1, dims=1)
        pose_feat[:, -1, :] = last_pose

        vis_feat = torch.roll(vis_feat, shifts=-1, dims=1)
        vis_feat[:, -1, :] = vis_feat[:, -2, :] + 0.02 * torch.randn_like(vis_feat[:, -2, :])

        self.obs["vis_feat"] = vis_feat
        self.obs["pose_feat"] = pose_feat

        return self.obs


# =========================================================
# 3. Build / Load Model
# =========================================================

def build_eval_model(cfg: EvalConfig, device: torch.device) -> MainTransformerAgent:
    """
    构建模型，并可选加载 checkpoint。
    """
    shared_cfg = TrainImitationConfig(
        device=cfg.device,
        seed=cfg.seed,
        batch_size=cfg.batch_size,
        text_len=cfg.text_len,
        node_len=cfg.node_len,
        vocab_size=cfg.vocab_size,
        vis_dim=cfg.vis_dim,
        action_dim=cfg.action_dim,
        synthetic_mode=cfg.synthetic_mode,
    )

    model_cfg = build_default_model_config(shared_cfg)
    model = MainTransformerAgent(model_cfg).to(device)

    if cfg.checkpoint_path is not None:
        if not os.path.exists(cfg.checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {cfg.checkpoint_path}")

        ckpt = torch.load(cfg.checkpoint_path, map_location=device)
        if "model_state_dict" not in ckpt:
            raise KeyError("Checkpoint missing key 'model_state_dict'")
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        print(f"Loaded checkpoint from: {cfg.checkpoint_path}")

    model.eval()
    return model


# =========================================================
# 4. Eval Rollout
# =========================================================

@torch.no_grad()
def run_eval_rollout(
    model: MainTransformerAgent,
    env: EvalEnvInterface,
    cfg: EvalConfig,
) -> Dict[str, float]:
    """
    执行 rollout 评估。

    当前统计的不是正式 VLN 指标，而是工程级 sanity metrics：
    - 平均动作 id
    - stop 比例
    - 平均 value
    - 平均 imagined reward
    """
    obs = env.reset()

    action_history = []
    value_history = []
    reward_history = []

    for step in range(cfg.rollout_steps):
        outputs = model(
            input_ids=obs["input_ids"],
            attention_mask=obs["attention_mask"],
            vis_feat=obs["vis_feat"],
            pose_feat=obs["pose_feat"],
            graph_adj=obs["graph_adj"],
            action_emb_seq=None,
            num_future_steps=1,
            deterministic_state=cfg.deterministic_state,
            deterministic_wm=cfg.deterministic_wm,
            action_temperature=cfg.action_temperature,
            sample_actions=cfg.sample_actions,
            gumbel_hard=cfg.gumbel_hard,
        )

        # eval 时默认用 greedy action
        action_index = outputs["action_index"]          # [B]
        value_pred = outputs["value_pred"]              # [B]
        reward_pred_seq = outputs["reward_pred_seq"]    # [B, 1]

        action_history.append(action_index)
        value_history.append(value_pred)
        reward_history.append(reward_pred_seq[:, 0])

        # 推进环境
        obs = env.step(action_index)

        print(
            f"[Eval Step {step+1:02d}/{cfg.rollout_steps:02d}] "
            f"action_mean={action_index.float().mean().item():.4f} | "
            f"value_mean={value_pred.mean().item():.4f} | "
            f"reward_mean={reward_pred_seq[:, 0].mean().item():.4f}"
        )

    # stack histories
    action_hist = torch.stack(action_history, dim=1)   # [B, T]
    value_hist = torch.stack(value_history, dim=1)     # [B, T]
    reward_hist = torch.stack(reward_history, dim=1)   # [B, T]

    stop_ratio = (action_hist == 0).float().mean().item()
    mean_action = action_hist.float().mean().item()
    mean_value = value_hist.mean().item()
    mean_reward = reward_hist.mean().item()

    metrics = {
        "stop_ratio": float(stop_ratio),
        "mean_action": float(mean_action),
        "mean_value": float(mean_value),
        "mean_reward": float(mean_reward),
    }

    return metrics


# =========================================================
# 5. Main Entry
# =========================================================

def run_eval(cfg: EvalConfig) -> Dict[str, float]:
    """
    评估入口。
    """
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    model = build_eval_model(cfg, device)

    if not cfg.synthetic_mode:
        raise NotImplementedError(
            "Real env evaluation is not connected yet. "
            "Please implement a Habitat-compatible EvalEnvInterface."
        )

    env = SyntheticEvalEnv(cfg, device)

    print("=" * 80)
    print("Starting evaluation...")
    print(f"Device:              {device}")
    print(f"Synthetic mode:      {cfg.synthetic_mode}")
    print(f"Rollout steps:       {cfg.rollout_steps}")
    print(f"Checkpoint:          {cfg.checkpoint_path}")
    print("=" * 80)

    metrics = run_eval_rollout(model, env, cfg)

    print("=" * 80)
    print("Evaluation finished.")
    for k, v in metrics.items():
        print(f"{k}: {v:.6f}")
    print("=" * 80)

    return metrics


# =========================================================
# 6. Smoke Test
# =========================================================

def _smoke_test_eval_agent():
    """
    脚本级烟雾测试：
    - 构建模型
    - 跑 synthetic rollout
    - 检查返回 metrics
    """
    print("Running smoke test for eval_agent.py ...")

    cfg = EvalConfig(
        device="cuda" if torch.cuda.is_available() else "cpu",
        seed=555,
        batch_size=2,
        text_len=6,
        node_len=5,
        vocab_size=500,
        vis_dim=64,
        action_dim=4,
        rollout_steps=3,
        deterministic_state=True,
        deterministic_wm=True,
        action_temperature=1.0,
        sample_actions=False,
        gumbel_hard=False,
        checkpoint_path=None,
        synthetic_mode=True,
    )

    metrics = run_eval(cfg)

    required_keys = ["stop_ratio", "mean_action", "mean_value", "mean_reward"]
    for key in required_keys:
        assert key in metrics, f"Missing metric: {key}"
        assert isinstance(metrics[key], float), f"Metric {key} must be float."

    print("✅ eval_agent.py smoke test passed.")


if __name__ == "__main__":
    _smoke_test_eval_agent()