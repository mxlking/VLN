# src/models/policy/imagination.py

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from .action_head import ActionHead
from .transformer_world_model import TransformerWorldModel
from .reward_head import RewardHead
from .critic_head import CriticHead


@dataclass
class ImaginationConfig:
    """
    Latent imagination 配置。

    rollout_horizon:
        想象 rollout 的步数 H

    use_gumbel_action:
        是否使用 gumbel action embedding 做 imagination
        True: 更适合可微 rollout（推荐）
        False: 用 action_probs 对应的 soft embedding（更平滑）

    detach_between_steps:
        是否在每一步 imagined state 之间断开梯度。
        默认 False，保持完整可导链条，更符合 Dreamer 强耦合。
        若训练不稳定，可临时设 True 做调试。
    """
    rollout_horizon: int = 3
    use_gumbel_action: bool = True
    detach_between_steps: bool = False


class LatentImagination(nn.Module):
    """
    Dreamer-style latent imagination rollout.

    输入:
        current_state: [B, state_dim]

    依赖外部模块:
        - action_head
        - world_model
        - reward_head
        - critic_head

    核心逻辑（逐步 rollout）：
        s_0 = current_state
        for t in range(H):
            a_t ~ actor(s_t)
            s_{t+1} ~ world_model(s_t, a_t)   # 这里用 1-step WM
            r_t = reward_head(s_{t+1})
            v_t = critic_head(s_{t+1})

    输出:
        imagined trajectory，包括：
        - imagined states
        - imagined actions
        - imagined rewards
        - imagined values
        - prior parameters
    """
    def __init__(
        self,
        cfg: ImaginationConfig,
        action_head: ActionHead,
        world_model: TransformerWorldModel,
        reward_head: RewardHead,
        critic_head: CriticHead,
    ):
        super().__init__()
        self.cfg = cfg

        self.action_head = action_head
        self.world_model = world_model
        self.reward_head = reward_head
        self.critic_head = critic_head

        self._validate_module_compatibility()

    def _validate_module_compatibility(self) -> None:
        """
        检查几个核心模块在维度上是否兼容。
        """
        state_dim = self.action_head.cfg.state_dim
        if self.world_model.cfg.state_dim != state_dim:
            raise ValueError(
                f"WorldModel state_dim ({self.world_model.cfg.state_dim}) must match ActionHead state_dim ({state_dim})."
            )
        if self.reward_head.cfg.state_dim != state_dim:
            raise ValueError(
                f"RewardHead state_dim ({self.reward_head.cfg.state_dim}) must match ActionHead state_dim ({state_dim})."
            )
        if self.critic_head.cfg.state_dim != state_dim:
            raise ValueError(
                f"CriticHead state_dim ({self.critic_head.cfg.state_dim}) must match ActionHead state_dim ({state_dim})."
            )

        action_emb_dim = self.action_head.cfg.action_emb_dim
        if self.world_model.cfg.action_emb_dim != action_emb_dim:
            raise ValueError(
                f"WorldModel action_emb_dim ({self.world_model.cfg.action_emb_dim}) must match ActionHead action_emb_dim ({action_emb_dim})."
            )

    def forward(
        self,
        current_state: torch.Tensor,
        rollout_horizon: Optional[int] = None,
        deterministic_wm: bool = False,
        action_temperature: Optional[float] = None,
        sample_actions: bool = True,
        gumbel_hard: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        执行逐步 latent imagination rollout。

        Args:
            current_state: [B, state_dim]
            rollout_horizon: 可选覆盖默认 H
            deterministic_wm: world model prior 是否禁用采样
            action_temperature: actor gumbel 温度
            sample_actions: actor 是否从分布采样（主要影响 sampled_action_index）
            gumbel_hard: actor gumbel 是否使用 straight-through hard mode

        Returns:
            dict:
                imagined_state_seq: [B, H, state_dim]
                imagined_reward_seq: [B, H]
                imagined_value_seq: [B, H]

                action_logits_seq: [B, H, action_dim]
                action_probs_seq: [B, H, action_dim]
                gumbel_action_seq: [B, H, action_dim]
                action_index_seq: [B, H]
                sampled_action_index_seq: [B, H]
                action_emb_seq: [B, H, action_emb_dim]

                prior_mu_seq: [B, H, latent_dim]
                prior_logvar_seq: [B, H, latent_dim]
                prior_std_seq: [B, H, latent_dim]
                z_prior_seq: [B, H, latent_dim]
        """
        if current_state.dim() != 2 or current_state.size(-1) != self.action_head.cfg.state_dim:
            raise ValueError(
                f"Expected current_state shape [B, {self.action_head.cfg.state_dim}], got {tuple(current_state.shape)}"
            )

        if rollout_horizon is None:
            rollout_horizon = self.cfg.rollout_horizon

        if rollout_horizon < 1:
            raise ValueError(f"rollout_horizon must be >= 1, got {rollout_horizon}")

        B = current_state.size(0)

        # 用于逐步 rollout 的当前 imagined state
        state = current_state

        # 收集器
        imagined_states = []
        imagined_rewards = []
        imagined_values = []

        action_logits_list = []
        action_probs_list = []
        gumbel_action_list = []
        action_index_list = []
        sampled_action_index_list = []
        action_emb_list = []

        prior_mu_list = []
        prior_logvar_list = []
        prior_std_list = []
        z_prior_list = []

        for step in range(rollout_horizon):
            # -------------------------------------------------
            # 1) Actor: 从当前 imagined state 产生动作
            # -------------------------------------------------
            action_out = self.action_head(
                state_t=state,
                temperature=action_temperature,
                sample_actions=sample_actions,
                gumbel_hard=gumbel_hard,
            )

            action_logits = action_out["action_logits"]                   # [B, A]
            action_probs = action_out["action_probs"]                     # [B, A]
            gumbel_action = action_out["gumbel_action"]                   # [B, A]
            action_index = action_out["action_index"]                     # [B]
            sampled_action_index = action_out["sampled_action_index"]     # [B]

            if self.cfg.use_gumbel_action:
                step_action_emb = action_out["action_emb_from_gumbel"]    # [B, E]
            else:
                step_action_emb = action_out["action_emb_from_probs"]     # [B, E]

            # -------------------------------------------------
            # 2) World Model: 做 1-step prediction
            # 注意：
            # 这里我们显式用 K=1 的调用方式，做逐步 imagination。
            # 这和 world model 自身支持并行 K-step 不冲突。
            # -------------------------------------------------
            wm_out = self.world_model(
                state_t=state,
                action_emb_seq=step_action_emb.unsqueeze(1),  # [B, 1, E]
                deterministic=deterministic_wm,
            )

            # 取单步输出的第 0 个位置
            next_state = wm_out["pred_state_seq"][:, 0, :]         # [B, D]
            prior_mu = wm_out["prior_mu_seq"][:, 0, :]             # [B, Z]
            prior_logvar = wm_out["prior_logvar_seq"][:, 0, :]     # [B, Z]
            prior_std = wm_out["prior_std_seq"][:, 0, :]           # [B, Z]
            z_prior = wm_out["z_prior_seq"][:, 0, :]               # [B, Z]

            # -------------------------------------------------
            # 3) Reward / Critic on imagined next state
            # -------------------------------------------------
            reward_out = self.reward_head(next_state)
            reward_pred = reward_out["reward_pred"]                # [B]

            critic_out = self.critic_head(next_state)
            value_pred = critic_out["value_pred"]                  # [B]

            # -------------------------------------------------
            # 4) Collect
            # -------------------------------------------------
            imagined_states.append(next_state)
            imagined_rewards.append(reward_pred)
            imagined_values.append(value_pred)

            action_logits_list.append(action_logits)
            action_probs_list.append(action_probs)
            gumbel_action_list.append(gumbel_action)
            action_index_list.append(action_index)
            sampled_action_index_list.append(sampled_action_index)
            action_emb_list.append(step_action_emb)

            prior_mu_list.append(prior_mu)
            prior_logvar_list.append(prior_logvar)
            prior_std_list.append(prior_std)
            z_prior_list.append(z_prior)

            # -------------------------------------------------
            # 5) Move to next imagined state
            # -------------------------------------------------
            if self.cfg.detach_between_steps:
                state = next_state.detach()
            else:
                state = next_state

        # =====================================================
        # Stack all collected tensors
        # =====================================================
        imagined_state_seq = torch.stack(imagined_states, dim=1)          # [B, H, D]
        imagined_reward_seq = torch.stack(imagined_rewards, dim=1)        # [B, H]
        imagined_value_seq = torch.stack(imagined_values, dim=1)          # [B, H]

        action_logits_seq = torch.stack(action_logits_list, dim=1)        # [B, H, A]
        action_probs_seq = torch.stack(action_probs_list, dim=1)          # [B, H, A]
        gumbel_action_seq = torch.stack(gumbel_action_list, dim=1)        # [B, H, A]
        action_index_seq = torch.stack(action_index_list, dim=1)          # [B, H]
        sampled_action_index_seq = torch.stack(sampled_action_index_list, dim=1)  # [B, H]
        action_emb_seq = torch.stack(action_emb_list, dim=1)              # [B, H, E]

        prior_mu_seq = torch.stack(prior_mu_list, dim=1)                  # [B, H, Z]
        prior_logvar_seq = torch.stack(prior_logvar_list, dim=1)          # [B, H, Z]
        prior_std_seq = torch.stack(prior_std_list, dim=1)                # [B, H, Z]
        z_prior_seq = torch.stack(z_prior_list, dim=1)                    # [B, H, Z]

        return {
            "imagined_state_seq": imagined_state_seq,              # [B, H, D]
            "imagined_reward_seq": imagined_reward_seq,            # [B, H]
            "imagined_value_seq": imagined_value_seq,              # [B, H]

            "action_logits_seq": action_logits_seq,                # [B, H, A]
            "action_probs_seq": action_probs_seq,                  # [B, H, A]
            "gumbel_action_seq": gumbel_action_seq,                # [B, H, A]
            "action_index_seq": action_index_seq,                  # [B, H]
            "sampled_action_index_seq": sampled_action_index_seq,  # [B, H]
            "action_emb_seq": action_emb_seq,                      # [B, H, E]

            "prior_mu_seq": prior_mu_seq,                          # [B, H, Z]
            "prior_logvar_seq": prior_logvar_seq,                  # [B, H, Z]
            "prior_std_seq": prior_std_seq,                        # [B, H, Z]
            "z_prior_seq": z_prior_seq,                            # [B, H, Z]
        }


# =========================================================
# Unit Test
# =========================================================
def _unit_test_latent_imagination():
    """
    最小可运行测试：
    1) 用真实子模块构造 imagination
    2) 检查 rollout_horizon=3 的输出 shape
    3) 检查数值稳定性
    4) 检查梯度能穿过 imagination
    """
    print("Running unit test for LatentImagination...")

    torch.manual_seed(2032)

    # 为了做独立测试，这里直接构造需要的子模块
    from .action_head import ActionHead, ActionHeadConfig
    from .transformer_world_model import TransformerWorldModel, TransformerWorldModelConfig
    from .reward_head import RewardHead, RewardHeadConfig
    from .critic_head import CriticHead, CriticHeadConfig

    state_dim = 128
    action_dim = 4
    action_emb_dim = 48
    latent_dim = 64

    action_head = ActionHead(ActionHeadConfig(
        state_dim=state_dim,
        action_dim=action_dim,
        action_emb_dim=action_emb_dim,
        hidden_dim=96,
        dropout=0.1,
        gumbel_temperature=1.0,
        min_temperature=0.1,
        use_layer_norm=True,
    ))

    world_model = TransformerWorldModel(TransformerWorldModelConfig(
        state_dim=state_dim,
        action_emb_dim=action_emb_dim,
        latent_dim=latent_dim,
        model_dim=128,
        num_heads=8,
        num_layers=2,
        mlp_ratio=4.0,
        dropout=0.1,
        max_future_steps=8,
        min_logvar=-6.0,
        max_logvar=2.0,
        use_layer_norm=True,
        use_causal_mask=False,
    ))

    reward_head = RewardHead(RewardHeadConfig(
        state_dim=state_dim,
        hidden_dim=96,
        dropout=0.1,
        use_layer_norm=True,
        output_scale=1.0,
    ))

    critic_head = CriticHead(CriticHeadConfig(
        state_dim=state_dim,
        hidden_dim=96,
        dropout=0.1,
        use_layer_norm=True,
        output_scale=1.0,
    ))

    imagination = LatentImagination(
        cfg=ImaginationConfig(
            rollout_horizon=3,
            use_gumbel_action=True,
            detach_between_steps=False,
        ),
        action_head=action_head,
        world_model=world_model,
        reward_head=reward_head,
        critic_head=critic_head,
    )

    B = 4
    current_state = torch.randn(B, state_dim, requires_grad=True)

    outputs = imagination(
        current_state=current_state,
        rollout_horizon=3,
        deterministic_wm=False,
        action_temperature=0.8,
        sample_actions=True,
        gumbel_hard=False,
    )

    # shape checks
    assert outputs["imagined_state_seq"].shape == (B, 3, state_dim)
    assert outputs["imagined_reward_seq"].shape == (B, 3)
    assert outputs["imagined_value_seq"].shape == (B, 3)

    assert outputs["action_logits_seq"].shape == (B, 3, action_dim)
    assert outputs["action_probs_seq"].shape == (B, 3, action_dim)
    assert outputs["gumbel_action_seq"].shape == (B, 3, action_dim)
    assert outputs["action_index_seq"].shape == (B, 3)
    assert outputs["sampled_action_index_seq"].shape == (B, 3)
    assert outputs["action_emb_seq"].shape == (B, 3, action_emb_dim)

    assert outputs["prior_mu_seq"].shape == (B, 3, latent_dim)
    assert outputs["prior_logvar_seq"].shape == (B, 3, latent_dim)
    assert outputs["prior_std_seq"].shape == (B, 3, latent_dim)
    assert outputs["z_prior_seq"].shape == (B, 3, latent_dim)

    # 数值稳定性
    for name, tensor in outputs.items():
        assert torch.isfinite(tensor).all(), f"{name} contains NaN or Inf."

    # 梯度检查
    loss = (
        outputs["imagined_state_seq"].mean()
        + outputs["imagined_reward_seq"].mean()
        + outputs["imagined_value_seq"].mean()
        + outputs["action_logits_seq"].mean()
        + outputs["prior_mu_seq"].mean()
    )
    loss.backward()

    grad_ok = action_head.logits_head.weight.grad is not None
    assert grad_ok, "Gradient check failed for action_head.logits_head.weight."
    assert torch.isfinite(action_head.logits_head.weight.grad).all(), \
        "Gradient contains NaN or Inf."

    print("✅ LatentImagination unit test passed.")
    print(f"imagined_state_seq shape:  {tuple(outputs['imagined_state_seq'].shape)}")
    print(f"imagined_reward_seq shape: {tuple(outputs['imagined_reward_seq'].shape)}")
    print(f"prior_mu_seq shape:        {tuple(outputs['prior_mu_seq'].shape)}")


if __name__ == "__main__":
    _unit_test_latent_imagination()