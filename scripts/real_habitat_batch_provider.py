# scripts/real_habitat_batch_provider.py

from dataclasses import dataclass
from typing import Dict, Optional, Any
import sys
import os
import habitat
import habitat.gym
import torch
# 获取当前脚本所在目录的上一级目录（即 SOTA_VLN_CoreV2），并加入 sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from env_wrappers.habitat_vln_wrapper import (
    HabitatVLNWrapper,
    HabitatVLNWrapperConfig,
)

from pipeline.model_input_builder import (
    ModelInputBuilder,
    ModelInputBuilderConfig,
)
from src.models.graph.graph_builder import GraphBuilderConfig
from src.models.graph.graph_batcher import GraphBatcherConfig

from scripts.train_imitation import BatchProvider


@dataclass
class RealHabitatBatchProviderConfig:
    """
    真实 Habitat batch provider 配置。

    当前先做单环境版本（batch_size=1），这是最稳的真实接入第一步。
    后面你要扩多环境并行，再升级。
    """
    habitat_config_path: str

    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    vocab_size: int = 500
    max_text_len: int = 24
    vis_dim: int = 96

    max_nodes: int = 32
    merge_distance_thresh: float = 0.5
    connect_distance_thresh: float = 1.5

    # 若 episode done，自动 reset 开新 episode
    auto_reset_on_done: bool = True


class RealHabitatBatchProvider(BatchProvider):
    """
    用真实 Habitat 环境提供 imitation warmup 所需 batch。

    当前版本特点：
    - 单环境（batch_size=1）
    - 每次 next_batch() 返回一步真实样本
    - 若 episode 结束，可自动 reset
    """
    def __init__(self, cfg: RealHabitatBatchProviderConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        # 1) 真实 Habitat env
        self.env = habitat.gym.make_gym_from_config(
            habitat.get_config(cfg.habitat_config_path)
        )

        # 2) Wrapper（打开 shortest-path teacher）
        self.wrapper = HabitatVLNWrapper(
            self.env,
            HabitatVLNWrapperConfig(
                use_precomputed_vis_feat=False,
                require_teacher_action=False,
                use_shortest_path_teacher=True,
                teacher_goal_radius_override=None,
                teacher_return_one_hot=False,
                teacher_stop_on_error=True,
            )
        )

        # 3) 总线
        self.builder = ModelInputBuilder(
            cfg=ModelInputBuilderConfig(
                vocab_size=cfg.vocab_size,
                pad_token_id=0,
                unk_token_id=1,
                max_text_len=cfg.max_text_len,
                require_vis_feat=False,
                require_pose=True,
                require_teacher_action=False,
                use_rgbd_fallback=True,
                fallback_vis_dim=cfg.vis_dim,
            ),
            graph_builder_cfg=GraphBuilderConfig(
                max_nodes=cfg.max_nodes,
                merge_distance_thresh=cfg.merge_distance_thresh,
                connect_distance_thresh=cfg.connect_distance_thresh,
                use_merge=True,
                use_spatial_edges=True,
                self_loop=True,
                feature_momentum=0.9,
            ),
            graph_batcher_cfg=GraphBatcherConfig(
                text_visible_to_all=True,
                text_bidirectional=True,
                add_self_loop_if_missing=True,
                pad_value_vis=0.0,
                pad_value_pose=0.0,
            ),
            tokenizer=None,
        )
        self.builder.reset(num_envs=1)

        # 当前缓存的标准化状态
        self._wrapped = self.wrapper.reset()
        self._episode_done = False

    def next_batch(self) -> Dict[str, torch.Tensor]:
        """
        返回一步真实 Habitat imitation batch。

        输出字段与 train_imitation.py 期望一致：
        - input_ids
        - attention_mask
        - vis_feat
        - pose_feat
        - graph_adj
        - teacher_actions
        """
        # 若上一回合 done，可自动 reset
        if self._episode_done and self.cfg.auto_reset_on_done:
            self.builder.reset(num_envs=1)
            self._wrapped = self.wrapper.reset()
            self._episode_done = False

        # 1) 当前状态 -> 模型输入
        model_inputs = self.builder.build_from_single(
            normalized_item=self._wrapped,
            done=False,
            device=self.device,
        )

        # teacher_actions 必须存在，若没有则报错
        teacher_actions = model_inputs["teacher_actions"]
        if teacher_actions is None:
            raise RuntimeError(
                "RealHabitatBatchProvider expected teacher_actions, but got None."
            )

        # 2) 用 teacher action 推进一步环境
        # imitation warmup 阶段，最稳妥的做法是：环境执行 teacher 动作
        action = int(teacher_actions[0].item())
        self._wrapped = self.wrapper.step(action)
        self._episode_done = bool(self._wrapped["done"])

        # 3) 输出给 train_imitation.py
        return {
            "input_ids": model_inputs["input_ids"],            # [1, L]
            "attention_mask": model_inputs["attention_mask"],  # [1, L]
            "vis_feat": model_inputs["vis_feat"],              # [1, T, vis_dim]
            "pose_feat": model_inputs["pose_feat"],            # [1, T, 3]
            "graph_adj": model_inputs["graph_adj"],            # [1, S, S]
            "teacher_actions": teacher_actions,                # [1]
        }

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass