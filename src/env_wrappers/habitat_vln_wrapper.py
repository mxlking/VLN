# env_wrappers/habitat_vln_wrapper.py

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple, List, Union

import math
import torch

try:
    from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
except Exception:
    ShortestPathFollower = None


@dataclass
class HabitatVLNWrapperConfig:
    """
    Habitat VLN 环境包装器配置。

    由于不同项目里的 observation key 命名并不统一，
    这里用“字段映射”而不是硬编码字段名。

    key 优先级说明：
    - 某类信息可以给多个候选 key
    - wrapper 会按顺序查找第一个存在的键

    instruction_keys:
        语言指令字段候选名

    rgb_keys:
        RGB 观测字段候选名

    depth_keys:
        depth 观测字段候选名

    vis_feat_keys:
        若你项目里已经有预提特征，可直接走这个字段，不必在线编码 RGB

    pose_keys:
        位姿字段候选名。理想格式是长度为 3 的 (x, y, theta)
        若不是，wrapper 会尝试从 agent_state/info 中推导

    teacher_action_keys:
        teacher/expert 动作字段候选名

    info_teacher_action_keys:
        若 teacher action 不在 obs，而在 info 里，可从这里找

    use_precomputed_vis_feat:
        True 时优先使用 vis_feat_keys
        False 时优先使用原始 rgb/depth（供外部视觉编码器使用）

    require_teacher_action:
        若训练阶段必须有 teacher action，可以打开
    """
    instruction_keys: List[str] = field(default_factory=lambda: [
        "instruction",
        "instructions",
        "text",
        "lang",
    ])
    rgb_keys: List[str] = field(default_factory=lambda: [
        "rgb",
        "rgb_features_input",   # 某些工程会自定义
        "panoramic_rgb",
    ])
    depth_keys: List[str] = field(default_factory=lambda: [
        "depth",
        "panoramic_depth",
    ])
    vis_feat_keys: List[str] = field(default_factory=lambda: [
        "vis_feat",
        "visual_features",
        "rgb_feat",
        "image_feat",
    ])
    pose_keys: List[str] = field(default_factory=lambda: [
        "pose",
        "agent_pose",
        "gps_compass",   # 某些 VLN baseline 会给近似位姿表示，但不一定是 (x,y,theta)
        "position",
    ])

    # 新增：真实 Habitat 常见字段 组成pose
    gps_keys: List[str] = field(default_factory=lambda: [
        "gps",
    ])
    compass_keys: List[str] = field(default_factory=lambda: [
        "compass",
    ])

    teacher_action_keys: List[str] = field(default_factory=lambda: [
        "teacher_action",
        "expert_action",
        "oracle_action",
    ])
    info_teacher_action_keys: List[str] = field(default_factory=lambda: [
        "teacher_action",
        "expert_action",
        "oracle_action",
        "best_action",
    ])

    use_precomputed_vis_feat: bool = True
    require_teacher_action: bool = False

    # 若无法直接从 obs 拿到 pose，可尝试从底层 env 的 agent state 推导
    try_env_agent_state: bool = True

    # 若四元数无法稳定解析，可退化成 theta=0
    fallback_theta_if_missing: bool = True

    # use_shortest_path_teacher=True 时，若 obs/info 没有 teacher，就自动用 follower 生成

    # teacher_goal_radius_override=None 时，默认用 goal.radius

    # teacher_return_one_hot=False 保证返回 int 动作，更适合你当前系统
    use_shortest_path_teacher: bool = False
    teacher_goal_radius_override: Optional[float] = None
    teacher_return_one_hot: bool = False
    teacher_stop_on_error: bool = True


class HabitatVLNWrapper:
    """
    Habitat / Habitat-like 环境包装器。

    设计目标：
    - 不强依赖具体 Habitat 版本
    - 只要求底层 env 至少提供 reset() / step()
    - obs 可以是 dict；info 也可以是 dict
    - 统一输出模型友好的规范化字典

    输出字段（标准化后）：
        {
            "raw_obs": 原始 obs
            "raw_info": 原始 info（若有）
            "instruction": 原始文本或指令对象（不在这里 tokenization）
            "rgb": 原始 RGB（若可用）
            "depth": 原始 depth（若可用）
            "vis_feat": 预提视觉特征（若可用）
            "pose": Tensor [3] = (x, y, theta)（若可推导）
            "teacher_action": int 或 None
            "done": bool
            "reward": float
        }

    注意：
    - 这个 wrapper 不做 tokenizer，不做视觉 backbone
    - 它的职责只是“把环境输出整理干净”
    """

    def __init__(self, env: Any, cfg: HabitatVLNWrapperConfig):
        self.env = env
        self.cfg = cfg

        self._last_obs = None
        self._last_info = None
        self._last_done = False
        self._last_reward = 0.0

        self._teacher_follower = None
        self._teacher_episode_id = None
    # =====================================================
    # Generic Utilities
    # =====================================================

    @staticmethod
    def _get_first_existing(d: Optional[Dict[str, Any]], keys: List[str]) -> Any:
        """
        在字典里按顺序查找第一个存在的 key。

        Returns:
            value 或 None
        """
        if d is None:
            return None
        for k in keys:
            if k in d:
                return d[k]
        return None

    @staticmethod
    def _as_tensor_1d_pose(x: Any) -> Optional[torch.Tensor]:
        """
        尝试把输入转成 pose tensor [3]。

        接受：
        - torch.Tensor shape [3]
        - list/tuple 长度 3
        - numpy-like 可转 torch.tensor 的对象

        若不符合则返回 None。
        """
        if x is None:
            return None

        if isinstance(x, torch.Tensor):
            t = x.detach().float().flatten()
            if t.numel() == 3:
                return t
            return None

        try:
            t = torch.tensor(x, dtype=torch.float32).flatten()
            if t.numel() == 3:
                return t
        except Exception:
            return None

        return None

    @staticmethod
    def _quaternion_to_yaw(q: Any) -> Optional[float]:
        """
        尝试从四元数提取 yaw(theta)。

        支持几种常见格式：
        - dict: {"x":..., "y":..., "z":..., "w":...}
        - object with attributes x,y,z,w
        - list/tuple/tensor of len 4，默认按 (x,y,z,w)

        返回：
            yaw (float)，若失败则 None

        说明：
        这里只提取平面导航常用的 yaw。
        """
        try:
            if isinstance(q, dict):
                x, y, z, w = q["x"], q["y"], q["z"], q["w"]
            elif hasattr(q, "x") and hasattr(q, "y") and hasattr(q, "z") and hasattr(q, "w"):
                x, y, z, w = q.x, q.y, q.z, q.w
            else:
                qt = torch.tensor(q, dtype=torch.float32).flatten()
                if qt.numel() != 4:
                    return None
                x, y, z, w = float(qt[0]), float(qt[1]), float(qt[2]), float(qt[3])

            # yaw (around z-like upright axis in many conventions)
            # 这里用常见欧拉角转换近似
            siny_cosp = 2.0 * (w * z + x * y)
            cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
            yaw = math.atan2(siny_cosp, cosy_cosp)
            return float(yaw)
        except Exception:
            return None

    def _extract_pose_from_env_state(self) -> Optional[torch.Tensor]:
        """
        尝试从底层 env 的 agent state 推导 pose。

        兼容思路：
        - 如果 env 有 get_agent_state()，优先调用
        - 如果 env 有 agent_state 属性，也尝试使用

        期望 agent state 中包含：
        - position: 可转成长度 3 的向量（至少取 x,z 或 x,y）
        - rotation: 四元数（可选）

        由于 Habitat 项目差异很大，这里采用“尽力而为”的兼容式提取。
        """
        if not self.cfg.try_env_agent_state:
            return None

        agent_state = None

        # 常见接口 1
        if hasattr(self.env, "get_agent_state") and callable(self.env.get_agent_state):
            try:
                agent_state = self.env.get_agent_state()
            except Exception:
                agent_state = None

        # 常见接口 2
        if agent_state is None and hasattr(self.env, "agent_state"):
            try:
                agent_state = self.env.agent_state
            except Exception:
                agent_state = None

        if agent_state is None:
            return None

        position = None
        rotation = None

        if isinstance(agent_state, dict):
            position = agent_state.get("position", None)
            rotation = agent_state.get("rotation", None)
        else:
            if hasattr(agent_state, "position"):
                position = getattr(agent_state, "position")
            if hasattr(agent_state, "rotation"):
                rotation = getattr(agent_state, "rotation")

        if position is None:
            return None

        try:
            pos = torch.tensor(position, dtype=torch.float32).flatten()
        except Exception:
            return None

        if pos.numel() < 2:
            return None

        # 这里做一个通用近似：
        # - 取前两个可用分量作为平面坐标
        # Habitat 常见 position 是 3D，但你最终模型只吃 (x, y, theta)
        x = float(pos[0].item())
        y = float(pos[1].item()) if pos.numel() >= 2 else 0.0

        theta = self._quaternion_to_yaw(rotation) if rotation is not None else None
        if theta is None:
            if self.cfg.fallback_theta_if_missing:
                theta = 0.0
            else:
                return None

        return torch.tensor([x, y, float(theta)], dtype=torch.float32)

    # =====================================================
    # Parsing / Normalization
    # =====================================================

    # def _extract_instruction(self, obs: Dict[str, Any]) -> Any:
    #     """
    #     提取 instruction。
    #     这里保持原始形式，不做 tokenization。
    #     """
    #     return self._get_first_existing(obs, self.cfg.instruction_keys)

    def _extract_instruction(self, obs: Dict[str, Any]) -> Any:
        """
        提取 instruction。

        兼容：
        1) 直接字符串
        2) dict，优先取 text
        3) 若没有 text，则退化到 tokens 或整个对象的字符串表示
        """
        raw_instruction = self._get_first_existing(obs, self.cfg.instruction_keys)

        if raw_instruction is None:
            return None

        # 情况 1：已经是字符串
        if isinstance(raw_instruction, str):
            return raw_instruction

        # 情况 2：Habitat VLN 常见 dict
        if isinstance(raw_instruction, dict):
            if "text" in raw_instruction and raw_instruction["text"] is not None:
                return raw_instruction["text"]

            if "instruction_text" in raw_instruction and raw_instruction["instruction_text"] is not None:
                return raw_instruction["instruction_text"]

            if "tokens" in raw_instruction and raw_instruction["tokens"] is not None:
                # 若没有 text，就退化成 token 序列字符串
                try:
                    return " ".join([str(x) for x in raw_instruction["tokens"]])
                except Exception:
                    return str(raw_instruction["tokens"])

            return str(raw_instruction)

        # 情况 3：其他对象，保底转字符串
        return str(raw_instruction)

    def _extract_visual(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        提取视觉信息。

        若 use_precomputed_vis_feat=True，则优先 vis_feat。
        否则优先 raw rgb/depth。
        """
        vis_feat = None
        rgb = None
        depth = None

        if self.cfg.use_precomputed_vis_feat:
            vis_feat = self._get_first_existing(obs, self.cfg.vis_feat_keys)
            if vis_feat is None:
                rgb = self._get_first_existing(obs, self.cfg.rgb_keys)
                depth = self._get_first_existing(obs, self.cfg.depth_keys)
        else:
            rgb = self._get_first_existing(obs, self.cfg.rgb_keys)
            depth = self._get_first_existing(obs, self.cfg.depth_keys)
            if rgb is None and depth is None:
                vis_feat = self._get_first_existing(obs, self.cfg.vis_feat_keys)

        return {
            "vis_feat": vis_feat,
            "rgb": rgb,
            "depth": depth,
        }
    def _extract_pose_from_gps_compass(
        self,
        obs: Dict[str, Any],
        info: Optional[Dict[str, Any]],
    ) -> Optional[torch.Tensor]:
        """
        从 Habitat 常见的 gps + compass 提取 pose:
            pose = [gps_x, gps_y, theta]

        你的真实环境里：
        - gps: ndarray shape (2,)
        - compass: ndarray shape (1,)

        这正好可直接映射成我们模型需要的 (x, y, theta)。
        """
        gps = self._get_first_existing(obs, self.cfg.gps_keys)
        compass = self._get_first_existing(obs, self.cfg.compass_keys)

        # 若 obs 里没有，再尝试 info
        if gps is None and info is not None:
            gps = self._get_first_existing(info, self.cfg.gps_keys)
        if compass is None and info is not None:
            compass = self._get_first_existing(info, self.cfg.compass_keys)

        if gps is None or compass is None:
            return None

        try:
            gps_t = torch.tensor(gps, dtype=torch.float32).flatten()
            compass_t = torch.tensor(compass, dtype=torch.float32).flatten()
        except Exception:
            return None

        if gps_t.numel() != 2:
            return None
        if compass_t.numel() < 1:
            return None

        x = float(gps_t[0].item())
        y = float(gps_t[1].item())
        theta = float(compass_t[0].item())

        return torch.tensor([x, y, theta], dtype=torch.float32)

    def _extract_pose(self, obs: Dict[str, Any], info: Optional[Dict[str, Any]]) -> Optional[torch.Tensor]:
        """
        提取 pose，优先级：
        1) obs/info 中直接已有 pose-like 字段
        2) Habitat 常见 gps + compass
        3) 从 env agent state 推导
        """
        # 1) 直接已有 pose-like 字段
        pose = self._as_tensor_1d_pose(self._get_first_existing(obs, self.cfg.pose_keys))
        if pose is not None:
            return pose

        if info is not None:
            pose = self._as_tensor_1d_pose(self._get_first_existing(info, self.cfg.pose_keys))
            if pose is not None:
                return pose

        # 2) 真实 Habitat 常见: gps + compass
        pose = self._extract_pose_from_gps_compass(obs, info)
        if pose is not None:
            return pose

        # 3) 再尝试底层 agent state
        pose = self._extract_pose_from_env_state()
        if pose is not None:
            return pose

        return None



    def _get_core_env_and_episode(self):
        """
        取出底层 Habitat core env 和当前 episode。
        兼容 GymHabitatEnv / RLTaskEnv 包装层。
        """
        core_env = None

        # 你的真实环境里，env.habitat_env 已经存在
        if hasattr(self.env, "habitat_env"):
            core_env = self.env.habitat_env
        elif hasattr(self.env, "_env"):
            core_env = self.env._env
        elif hasattr(self.env, "unwrapped") and hasattr(self.env.unwrapped, "habitat_env"):
            core_env = self.env.unwrapped.habitat_env

        if core_env is None:
            return None, None

        episode = getattr(core_env, "_current_episode", None)
        return core_env, episode


    def _extract_teacher_action_from_shortest_path(self) -> Optional[int]:
        """
        用 Habitat-Lab 的 ShortestPathFollower 在线生成 teacher action。

        需要：
        - core_env._sim
        - current episode
        - episode.goals[0].position
        """
        if not self.cfg.use_shortest_path_teacher:
            return None

        if ShortestPathFollower is None:
            return None

        core_env, episode = self._get_core_env_and_episode()
        if core_env is None or episode is None:
            return None

        sim = getattr(core_env, "_sim", None)
        if sim is None:
            return None

        goals = getattr(episode, "goals", None)
        if goals is None or len(goals) == 0:
            return None

        goal = goals[0]
        goal_pos = getattr(goal, "position", None)
        if goal_pos is None:
            return None

        goal_radius = self.cfg.teacher_goal_radius_override
        if goal_radius is None:
            goal_radius = getattr(goal, "radius", 0.5)

        # 每个 episode 只初始化一次 follower
        episode_id = getattr(episode, "episode_id", None)
        if self._teacher_follower is None or self._teacher_episode_id != episode_id:
            self._teacher_follower = ShortestPathFollower(
                sim=sim,
                goal_radius=float(goal_radius),
                return_one_hot=self.cfg.teacher_return_one_hot,
                stop_on_error=self.cfg.teacher_stop_on_error,
            )
            self._teacher_episode_id = episode_id

        try:
            action = self._teacher_follower.get_next_action(goal_pos)
        except Exception:
            return None

        if action is None:
            return None

        # 你当前配置会返回 int；若未来改成 one-hot，这里也兜底处理
        try:
            if isinstance(action, torch.Tensor):
                if action.numel() == 1:
                    return int(action.item())
                return int(torch.argmax(action).item())
            if hasattr(action, "__len__") and not isinstance(action, (str, bytes)):
                # one-hot / ndarray
                import numpy as np
                arr = np.asarray(action)
                if arr.size == 1:
                    return int(arr.item())
                return int(arr.argmax())
            return int(action)
        except Exception:
            return None



    def _extract_teacher_action(self, obs: Dict[str, Any], info: Optional[Dict[str, Any]]) -> Optional[int]:
        """
        提取 teacher / expert action。

        优先级：
        1) obs 中显式 teacher_action
        2) info 中显式 teacher_action
        3) 若配置允许，则用 ShortestPathFollower 在线生成
        """
        action = self._get_first_existing(obs, self.cfg.teacher_action_keys)

        if action is None and info is not None:
            action = self._get_first_existing(info, self.cfg.info_teacher_action_keys)

        if action is not None:
            try:
                if isinstance(action, torch.Tensor):
                    return int(action.item())
                return int(action)
            except Exception:
                pass

        # fallback: shortest-path teacher
        action = self._extract_teacher_action_from_shortest_path()
        return action

    def _normalize_transition(
        self,
        obs: Dict[str, Any],
        reward: float,
        done: bool,
        info: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        统一把环境输出整理成标准化字典。
        """
        if not isinstance(obs, dict):
            raise TypeError(
                f"Expected env observation to be dict-like, got {type(obs)}"
            )

        instruction = self._extract_instruction(obs)
        visual = self._extract_visual(obs)
        pose = self._extract_pose(obs, info)
        teacher_action = self._extract_teacher_action(obs, info)

        if self.cfg.require_teacher_action and teacher_action is None:
            raise RuntimeError(
                "Teacher action is required by config, but could not be extracted from obs/info."
            )

        normalized = {
            "raw_obs": obs,
            "raw_info": info,

            "instruction": instruction,
            "rgb": visual["rgb"],
            "depth": visual["depth"],
            "vis_feat": visual["vis_feat"],

            "pose": pose,                      # Tensor [3] or None
            "teacher_action": teacher_action,  # int or None

            "reward": float(reward),
            "done": bool(done),
        }

        self._last_obs = obs
        self._last_info = info
        self._last_reward = float(reward)
        self._last_done = bool(done)

        return normalized

    # =====================================================
    # Env Interaction
    # =====================================================

    def reset(self) -> Dict[str, Any]:
        """
        reset 环境，并标准化输出。

        兼容：
        - obs = env.reset()
        - (obs, info) = env.reset()
        """
        result = self.env.reset()

        if isinstance(result, tuple) and len(result) == 2:
            obs, info = result
        else:
            obs, info = result, None

        return self._normalize_transition(
            obs=obs,
            reward=0.0,
            done=False,
            info=info,
        )

    def step(self, action: Union[int, torch.Tensor]) -> Dict[str, Any]:
        """
        step 环境，并标准化输出。

        兼容两种常见风格：
        1) obs, reward, done, info
        2) obs, reward, terminated, truncated, info
        """
        if isinstance(action, torch.Tensor):
            if action.numel() != 1:
                raise ValueError(f"Action tensor must contain a single value, got shape {tuple(action.shape)}")
            action = int(action.item())
        else:
            action = int(action)

        result = self.env.step(action)

        # old gym style: obs, reward, done, info
        if isinstance(result, tuple) and len(result) == 4:
            obs, reward, done, info = result
            done = bool(done)

        # new gymnasium style: obs, reward, terminated, truncated, info
        elif isinstance(result, tuple) and len(result) == 5:
            obs, reward, terminated, truncated, info = result
            done = bool(terminated) or bool(truncated)

        else:
            raise RuntimeError(
                "Unsupported env.step(...) return format. "
                "Expected 4-tuple or 5-tuple."
            )

        return self._normalize_transition(
            obs=obs,
            reward=float(reward),
            done=done,
            info=info,
        )

    # =====================================================
    # Convenience Helpers
    # =====================================================

    def get_last_transition(self) -> Dict[str, Any]:
        """
        返回最近一次标准化后的状态摘要（基于缓存）。
        """
        return {
            "raw_obs": self._last_obs,
            "raw_info": self._last_info,
            "reward": self._last_reward,
            "done": self._last_done,
        }

    @staticmethod
    def build_model_ready_single_step(
        normalized: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        从标准化输出中抽取“模型最常用的单步字段”。

        注意：
        - 这里只做字段整理，不做 tokenizer、不做视觉编码
        - instruction 保持原始形式
        - vis_feat / pose 是单步的，还不是序列 batch

        Returns:
            {
                "instruction": ...,
                "vis_feat": ...,
                "pose": Tensor [3] or None,
                "teacher_action": int or None,
            }
        """
        return {
            "instruction": normalized.get("instruction", None),
            "vis_feat": normalized.get("vis_feat", None),
            "pose": normalized.get("pose", None),
            "teacher_action": normalized.get("teacher_action", None),
        }


# =====================================================
# Unit Test (with a fake Habitat-like env)
# =====================================================

class _FakeHabitatLikeEnv:
    """
    一个最小可运行的假环境，用于单元测试 wrapper。

    reset():
        返回 obs dict

    step(action):
        返回 old-gym 风格四元组
    """
    def __init__(self):
        self.t = 0

    def reset(self):
        self.t = 0
        obs = {
            "instruction": "go to the chair near the table",
            "vis_feat": torch.randn(32),
            "pose": torch.tensor([0.0, 0.0, 0.0]),
            "teacher_action": 1,
        }
        return obs

    def step(self, action):
        self.t += 1
        obs = {
            "instruction": "go to the chair near the table",
            "vis_feat": torch.randn(32),
            "pose": torch.tensor([0.2 * self.t, 0.0, 0.1 * self.t]),
            "teacher_action": 2 if self.t < 2 else 0,
        }
        reward = 1.0 if action == 1 else 0.0
        done = self.t >= 3
        info = {"step_id": self.t}
        return obs, reward, done, info


def _unit_test_habitat_vln_wrapper():
    """
    最小可运行测试：
    1) reset / step 能跑通
    2) 能正确抽取 instruction / vis_feat / pose / teacher_action
    3) done / reward 正常
    """
    print("Running unit test for habitat_vln_wrapper.py ...")

    torch.manual_seed(2041)

    fake_env = _FakeHabitatLikeEnv()
    cfg = HabitatVLNWrapperConfig(
        use_precomputed_vis_feat=True,
        require_teacher_action=True,
    )
    wrapper = HabitatVLNWrapper(fake_env, cfg)

    # reset
    out0 = wrapper.reset()
    assert isinstance(out0, dict), "reset output must be a dict."
    assert out0["instruction"] is not None, "instruction should not be None."
    assert out0["vis_feat"] is not None, "vis_feat should not be None."
    assert out0["pose"] is not None and tuple(out0["pose"].shape) == (3,), "pose should be Tensor [3]."
    assert isinstance(out0["teacher_action"], int), "teacher_action should be int."
    assert out0["done"] is False, "done after reset should be False."
    assert abs(out0["reward"] - 0.0) < 1e-6, "reset reward should be 0."

    # step
    out1 = wrapper.step(1)
    assert isinstance(out1["teacher_action"], int), "teacher_action after step should be int."
    assert tuple(out1["pose"].shape) == (3,), "pose after step should be Tensor [3]."
    assert isinstance(out1["reward"], float), "reward should be float."
    assert isinstance(out1["done"], bool), "done should be bool."

    # helper
    model_ready = wrapper.build_model_ready_single_step(out1)
    assert "instruction" in model_ready
    assert "vis_feat" in model_ready
    assert "pose" in model_ready
    assert "teacher_action" in model_ready

    print("✅ habitat_vln_wrapper.py unit test passed.")
    print(f"Reset teacher_action: {out0['teacher_action']}")
    print(f"Step reward:          {out1['reward']}")
    print(f"Step done:            {out1['done']}")


if __name__ == "__main__":
    _unit_test_habitat_vln_wrapper()