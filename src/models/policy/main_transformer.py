# src/models/policy/main_transformer.py

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from .language_encoder import LanguageEncoder, LanguageEncoderConfig
from .node_encoder import GraphNodeEncoder, GraphNodeEncoderConfig
from .topology_transformer import TopologyAwareTransformer, TopologyTransformerConfig
from .state_representation import StateRepresentation, StateRepresentationConfig
from .action_head import ActionHead, ActionHeadConfig
from .transformer_world_model import TransformerWorldModel, TransformerWorldModelConfig
from .reward_head import RewardHead, RewardHeadConfig
from .critic_head import CriticHead, CriticHeadConfig


@dataclass
class MainTransformerConfig:
    """
    主模型统一配置。

    说明：
    - 为了让模块边界清晰，这里直接持有各子模块 config。
    - 这样你后面做实验时，可以集中管理所有结构参数。
    """
    language: LanguageEncoderConfig
    node: GraphNodeEncoderConfig
    topology: TopologyTransformerConfig
    state_repr: StateRepresentationConfig
    action: ActionHeadConfig
    world_model: TransformerWorldModelConfig
    reward: RewardHeadConfig
    critic: CriticHeadConfig

    # 默认 future rollout 步数
    default_num_future_steps: int = 1

    # 当前 token 提取策略
    # 目前固定取最后一个 node token 对应位置
    # 这是与你当前“历史节点图 + 当前节点在末尾”设定一致的
    use_last_node_as_current: bool = True


def _check_finite(name: str, x: torch.Tensor):
    if not torch.isfinite(x).all():
        x_detached = x.detach()
        finite_mask = torch.isfinite(x_detached)
        num_bad = (~finite_mask).sum().item()
        x_min = x_detached[finite_mask].min().item() if finite_mask.any() else float("nan")
        x_max = x_detached[finite_mask].max().item() if finite_mask.any() else float("nan")
        raise RuntimeError(
            f"{name} contains NaN/Inf. "
            f"num_bad={num_bad}, finite_min={x_min}, finite_max={x_max}, shape={tuple(x.shape)}"
        )

class MainTransformerAgent(nn.Module):
    """
    你的主模型总装版 Agent。

    输入:
        - instruction input_ids / attention_mask
        - vis_feat / pose_feat
        - graph_adj (可选)
        - action_emb_seq (可选)

    输出:
        - 所有核心中间量，便于训练与调试

    假设：
    1) text tokens 放前面
    2) node tokens 放后面
    3) 当前节点就是最后一个 node token（默认）
    4) graph_adj 若提供，则它的维度对应整个拼接后序列 [B, S, S]
    """
    def __init__(self, cfg: MainTransformerConfig):
        super().__init__()
        self.cfg = cfg

        # -----------------------------
        # 1) Encoders
        # -----------------------------
        self.language_encoder = LanguageEncoder(cfg.language)
        self.node_encoder = GraphNodeEncoder(cfg.node)
        # 用于把外部文本编码器（如 ModernBERT）的输出投影到主干 hidden_dim
        # Why:
        # ModernBERT 输出通常是 768 维，而你的主干 hidden_dim 目前是 128。
        # 不投影就无法和 node_tokens 在 token 维拼接。
        self.external_text_proj = nn.LazyLinear(self.cfg.language.hidden_dim)
        # -----------------------------
        # 2) Shared topology-aware backbone
        # -----------------------------
        self.backbone = TopologyAwareTransformer(cfg.topology)

        # -----------------------------
        # 3) Current state representation
        # -----------------------------
        self.state_representation = StateRepresentation(cfg.state_repr)

        # -----------------------------
        # 4) Decision heads
        # -----------------------------
        self.action_head = ActionHead(cfg.action)
        self.world_model = TransformerWorldModel(cfg.world_model)
        self.reward_head = RewardHead(cfg.reward)
        self.critic_head = CriticHead(cfg.critic)

        self._validate_config_consistency()

    def _validate_config_consistency(self) -> None:
        """
        检查关键维度是否一致。

        这是必须的。
        你这种多模块系统，如果不在初始化时显式检查维度，
        后面很容易在 forward 中才炸，而且很难排查。
        """
        hidden_dim = self.cfg.topology.hidden_dim

        # language / node / topology hidden 必须一致
        if self.cfg.language.hidden_dim != hidden_dim:
            raise ValueError(
                f"Language hidden_dim ({self.cfg.language.hidden_dim}) must match topology hidden_dim ({hidden_dim})."
            )
        if self.cfg.node.hidden_dim != hidden_dim:
            raise ValueError(
                f"Node hidden_dim ({self.cfg.node.hidden_dim}) must match topology hidden_dim ({hidden_dim})."
            )

        # state representation 输入必须接 backbone 输出维度
        if self.cfg.state_repr.hidden_dim != hidden_dim:
            raise ValueError(
                f"StateRepresentation hidden_dim ({self.cfg.state_repr.hidden_dim}) must match topology hidden_dim ({hidden_dim})."
            )

        # state_dim 要和 action/world_model/reward/critic 的输入一致
        state_dim = self.cfg.state_repr.state_dim
        if self.cfg.action.state_dim != state_dim:
            raise ValueError(
                f"ActionHead state_dim ({self.cfg.action.state_dim}) must match StateRepresentation state_dim ({state_dim})."
            )
        if self.cfg.world_model.state_dim != state_dim:
            raise ValueError(
                f"WorldModel state_dim ({self.cfg.world_model.state_dim}) must match StateRepresentation state_dim ({state_dim})."
            )
        if self.cfg.reward.state_dim != state_dim:
            raise ValueError(
                f"RewardHead state_dim ({self.cfg.reward.state_dim}) must match StateRepresentation state_dim ({state_dim})."
            )
        if self.cfg.critic.state_dim != state_dim:
            raise ValueError(
                f"CriticHead state_dim ({self.cfg.critic.state_dim}) must match StateRepresentation state_dim ({state_dim})."
            )

        # action embedding dim 要和 world model 输入一致
        if self.cfg.action.action_emb_dim != self.cfg.world_model.action_emb_dim:
            raise ValueError(
                f"ActionHead action_emb_dim ({self.cfg.action.action_emb_dim}) must match WorldModel action_emb_dim ({self.cfg.world_model.action_emb_dim})."
            )

    def _build_default_action_emb_seq(
        self,
        base_action_emb: torch.Tensor,
        num_future_steps: int,
    ) -> torch.Tensor:
        """
        默认 future action 序列构造器。

        如果外部没有提供 action_emb_seq，
        我们就把当前 actor 的动作 embedding 重复 K 次，形成最小可运行版本。

        Args:
            base_action_emb: [B, E]
            num_future_steps: K

        Returns:
            action_emb_seq: [B, K, E]
        """
        if base_action_emb.dim() != 2:
            raise ValueError(f"Expected base_action_emb shape [B, E], got {tuple(base_action_emb.shape)}")
        if num_future_steps < 1:
            raise ValueError(f"num_future_steps must be >= 1, got {num_future_steps}")

        action_emb_seq = base_action_emb.unsqueeze(1).repeat(1, num_future_steps, 1)
        return action_emb_seq

    def _get_current_hidden(
        self,
        memory: torch.Tensor,
        text_len: int,
        node_len: int,
    ) -> torch.Tensor:
        """
        从 backbone 输出中取当前状态对应的 hidden state。

        当前默认策略：
            取最后一个 node token 的位置

        拼接顺序为：
            [text_tokens, node_tokens]

        所以当前节点位置索引是：
            text_len + node_len - 1

        Args:
            memory: [B, S, H]
            text_len: L_text
            node_len: T_node

        Returns:
            h_t: [B, H]
        """
        if not self.cfg.use_last_node_as_current:
            raise NotImplementedError("Only use_last_node_as_current=True is implemented.")

        current_idx = text_len + node_len - 1
        h_t = memory[:, current_idx, :]
        return h_t

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        vis_feat: torch.Tensor,
        pose_feat: torch.Tensor,
        text_embeds: Optional[torch.Tensor] = None,          # [B, L_new, H]
        text_attention_mask: Optional[torch.Tensor] = None,  # [B, L_new]
        graph_adj: Optional[torch.Tensor] = None,
        action_emb_seq: Optional[torch.Tensor] = None,
        num_future_steps: Optional[int] = None,
        deterministic_state: bool = False,
        deterministic_wm: bool = False,
        action_temperature: Optional[float] = None,
        sample_actions: bool = True,
        gumbel_hard: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        主前向传播。

        Args:
            input_ids: [B, L_text]
            attention_mask: [B, L_text], 1=valid, 0=padding
            vis_feat: [B, T_node, vis_dim]
            pose_feat: [B, T_node, 3]
            graph_adj: [B, S, S], optional, S = L_text + T_node
            action_emb_seq: [B, K, action_emb_dim], optional
            num_future_steps: optional，若不传则用 config 默认值
            deterministic_state: 当前 stochastic state 是否禁用采样（eval/debug）
            deterministic_wm: world model prior 是否禁用采样（eval/debug）
            action_temperature: Gumbel-Softmax 温度
            sample_actions: actor 是否采样动作
            gumbel_hard: actor 的 gumbel 是否用 straight-through hard mode

        Returns:
            dict:
                包含整条链路的关键中间量
        """
        if num_future_steps is None:
            num_future_steps = self.cfg.default_num_future_steps

        if num_future_steps < 1:
            raise ValueError(f"num_future_steps must be >= 1, got {num_future_steps}")

        # =====================================================
        # 1) Language encoding (兼容：ModernBERT text_embeds 或旧 language_encoder)
        # =====================================================
        if text_embeds is not None:
            # ---- New path: external token embeddings (e.g., ModernBERT) ----
            # text_embeds: [B, L, H]
            if text_attention_mask is None:
                raise ValueError("text_attention_mask is required when text_embeds is provided.")

            if text_embeds.dim() != 3:
                raise ValueError(f"text_embeds must be [B,L,H], got {tuple(text_embeds.shape)}")
            if text_attention_mask.dim() != 2:
                raise ValueError(f"text_attention_mask must be [B,L], got {tuple(text_attention_mask.shape)}")
            if text_embeds.size(0) != vis_feat.size(0):
                raise ValueError(
                    f"Batch mismatch: text_embeds batch={text_embeds.size(0)} vs vis_feat batch={vis_feat.size(0)}"
                )
            if text_embeds.size(1) != text_attention_mask.size(1):
                raise ValueError(
                    f"Length mismatch: text_embeds L={text_embeds.size(1)} vs text_attention_mask L={text_attention_mask.size(1)}"
                )

            # text_tokens = text_embeds  # [B, L, H]

            # 先把外部文本 embedding 投影到主干 hidden_dim
            # ModernBERT: [B, L, 768]
            # Backbone hidden: [B, L, 128]
            target_dtype = text_embeds.dtype

            # # 确保投影层在同 device / dtype 这导致失败
            # self.external_text_proj = self.external_text_proj.to(
            #     device=text_embeds.device,
            #     dtype=target_dtype,
            # )

            # text_tokens = self.external_text_proj(text_embeds)  # [B, L, H_backbone]


            # 先检查外部 text_embeds 本身是否正常
            _check_finite("raw_text_embeds", text_embeds)

            # 关键修复：
            # 1) 外部文本特征统一转 fp32
            # 2) external_text_proj 始终保持 fp32（可训练层不要跟着 half）
            text_embeds_fp32 = torch.nan_to_num(
                text_embeds.float(),
                nan=0.0,
                posinf=1e4,
                neginf=-1e4,
            )

            self.external_text_proj = self.external_text_proj.to(
                device=text_embeds_fp32.device,
                dtype=torch.float32,
            )

            text_tokens = self.external_text_proj(text_embeds_fp32)  # [B, L, H_backbone]

            _check_finite("projected_text_tokens", text_tokens)
            _check_finite("text_tokens", text_tokens)

            # key_padding_mask: True 表示 padding（Transformer 的约定）
            # text_attention_mask: 1=valid, 0=pad
            text_key_padding_mask = (text_attention_mask == 0)  # [B, L]

            # text_global：给后续可能用（比如做指令全局向量）
            # Why mean pooling:
            # - 不依赖 [CLS] 是否存在/稳定
            # - 与 mask 一起使用更通用
            mask = (~text_key_padding_mask).unsqueeze(-1).to(text_tokens.dtype)  # [B,L,1]
            denom = mask.sum(dim=1).clamp_min(1.0)
            text_global = (text_tokens * mask).sum(dim=1) / denom  # [B,H]

        else:
            # ---- Old path: internal language encoder ----
            lang_out = self.language_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            text_tokens = lang_out["text_tokens"]                 # [B, L, H]
            text_global = lang_out["text_global"]                 # [B, H]
            text_key_padding_mask = lang_out["key_padding_mask"]  # [B, L]

        # =====================================================
        # 2) Node encoding
        # =====================================================
        node_tokens = self.node_encoder(
            vis_feat=vis_feat,
            pose_feat=pose_feat,
        )  # [B, T, H]

        _check_finite("node_tokens", node_tokens)


        B, L_text, H = text_tokens.shape
        _, T_node, _ = node_tokens.shape

        # =====================================================
        # 3) Build fused sequence
        # =====================================================
        fused_tokens = torch.cat([text_tokens, node_tokens], dim=1)  # [B, S, H]
        S = fused_tokens.size(1)

        _check_finite("fused_tokens", fused_tokens)

        
        # node 部分当前没有 padding（默认都有效）
        node_key_padding_mask = torch.zeros(
            B, T_node, dtype=torch.bool, device=fused_tokens.device
        )

        # 整体 key padding mask: [B, S]
        key_padding_mask = torch.cat([text_key_padding_mask, node_key_padding_mask], dim=1)

        if graph_adj is not None:
            if graph_adj.shape != (B, S, S):
                raise ValueError(
                    f"Expected graph_adj shape {(B, S, S)}, got {tuple(graph_adj.shape)}"
                )

        # =====================================================
        # 4) Shared topology-aware backbone
        # =====================================================
        memory = self.backbone(
            x=fused_tokens,
            graph_adj=graph_adj,
            key_padding_mask=key_padding_mask,
        )  # [B, S, H]
        _check_finite("memory", memory)
        # =====================================================
        # 5) Extract current hidden state h_t
        # =====================================================
        h_t = self._get_current_hidden(
            memory=memory,
            text_len=L_text,
            node_len=T_node,
        )  # [B, H]
        _check_finite("h_t", h_t)

        # =====================================================
        # 6) Build stochastic current state
        # =====================================================
        state_out = self.state_representation(
            h_t=h_t,
            deterministic=deterministic_state,
        )
        posterior_mu = state_out["posterior_mu"]            # [B, Z]
        posterior_logvar = state_out["posterior_logvar"]    # [B, Z]
        posterior_std = state_out["posterior_std"]          # [B, Z]
        z_t = state_out["z_t"]                              # [B, Z]
        state_t = state_out["state_t"]                      # [B, D_state]

        _check_finite("posterior_mu", posterior_mu)
        _check_finite("posterior_logvar", posterior_logvar)
        _check_finite("posterior_std", posterior_std)
        _check_finite("z_t", z_t)
        _check_finite("state_t", state_t)
        # =====================================================
        # 7) Actor
        # =====================================================

        action_out = self.action_head(
            state_t=state_t,
            temperature=action_temperature,
            sample_actions=sample_actions,
            gumbel_hard=gumbel_hard,
        )
        # # 数值防爆：第一阶段训练先做保护 后面需改
        # state_t_for_actor = torch.nan_to_num(state_t, nan=0.0, posinf=1e4, neginf=-1e4)
        # state_t_for_actor = torch.clamp(state_t_for_actor, min=-1, max=1)

        # action_out = self.action_head(
        #     state_t=state_t_for_actor,
        #     temperature=action_temperature,
        #     sample_actions=sample_actions,
        #     gumbel_hard=gumbel_hard,
        # )

        action_logits = action_out["action_logits"]             # [B, A]
        _check_finite("action_logits_precheck", action_logits)
        if not torch.isfinite(action_logits).all():
            raise RuntimeError("action_logits contains NaN or Inf.")
        action_probs = action_out["action_probs"]
        if not torch.isfinite(action_probs).all():
            raise RuntimeError("action_probs contains NaN or Inf.")
        if (action_probs < 0).any():
            raise RuntimeError("action_probs contains negative values.")
        # action_probs = action_out["action_probs"]                       # [B, A]
        gumbel_action = action_out["gumbel_action"]                     # [B, A]
        action_index = action_out["action_index"]                       # [B]
        sampled_action_index = action_out["sampled_action_index"]       # [B]
        action_emb_from_probs = action_out["action_emb_from_probs"]     # [B, E]
        action_emb_from_gumbel = action_out["action_emb_from_gumbel"]   # [B, E]
        action_emb_from_hard = action_out["action_emb_from_hard"]       # [B, E]

        # =====================================================
        # 8) Build future action sequence for world model
        # =====================================================
        if action_emb_seq is None:
            # 默认用 gumbel action embedding 重复 K 次（最小可运行版本）
            action_emb_seq = self._build_default_action_emb_seq(
                base_action_emb=action_emb_from_gumbel,
                num_future_steps=num_future_steps,
            )  # [B, K, E]
        else:
            if action_emb_seq.dim() != 3:
                raise ValueError(
                    f"Expected action_emb_seq shape [B, K, E], got {tuple(action_emb_seq.shape)}"
                )
            if action_emb_seq.size(0) != B:
                raise ValueError(
                    f"Batch mismatch: action_emb_seq batch={action_emb_seq.size(0)} vs model batch={B}"
                )
            if action_emb_seq.size(1) != num_future_steps:
                raise ValueError(
                    f"action_emb_seq future steps={action_emb_seq.size(1)} "
                    f"must match num_future_steps={num_future_steps}"
                )
            if action_emb_seq.size(2) != self.cfg.world_model.action_emb_dim:
                raise ValueError(
                    f"action_emb_seq emb dim={action_emb_seq.size(2)} "
                    f"must match world_model.action_emb_dim={self.cfg.world_model.action_emb_dim}"
                )

        # =====================================================
        # 9) World model prior prediction
        # =====================================================
        wm_out = self.world_model(
            state_t=state_t,
            action_emb_seq=action_emb_seq,
            deterministic=deterministic_wm,
        )

        future_tokens = wm_out["future_tokens"]                # [B, K, D_wm]
        prior_mu_seq = wm_out["prior_mu_seq"]                  # [B, K, Z]
        prior_logvar_seq = wm_out["prior_logvar_seq"]          # [B, K, Z]
        prior_std_seq = wm_out["prior_std_seq"]                # [B, K, Z]
        z_prior_seq = wm_out["z_prior_seq"]                    # [B, K, Z]
        pred_state_seq = wm_out["pred_state_seq"]              # [B, K, D_state]

        # =====================================================
        # 10) Reward / Critic on imagined states
        # =====================================================
        reward_out = self.reward_head(pred_state_seq)
        reward_pred_seq = reward_out["reward_pred_seq"]        # [B, K]

        critic_out_seq = self.critic_head(pred_state_seq)
        value_pred_seq = critic_out_seq["value_pred_seq"]      # [B, K]

        # 同时也给当前真实 state_t 一个 value（后面训练通常也会用到）
        critic_out_current = self.critic_head(state_t)
        value_pred = critic_out_current["value_pred"]          # [B]

        # =====================================================
        # 11) Return all relevant tensors
        # =====================================================
        return {
            # -----------------------------
            # language
            # -----------------------------
            "text_tokens": text_tokens,                # [B, L, H]
            "text_global": text_global,                # [B, H]
            "text_key_padding_mask": text_key_padding_mask,  # [B, L]

            # -----------------------------
            # node / fused inputs
            # -----------------------------
            "node_tokens": node_tokens,                # [B, T, H]
            "fused_tokens": fused_tokens,              # [B, S, H]
            "key_padding_mask": key_padding_mask,      # [B, S]
            "memory": memory,                          # [B, S, H]

            # -----------------------------
            # current state
            # -----------------------------
            "h_t": h_t,                                # [B, H]
            "posterior_mu": posterior_mu,              # [B, Z]
            "posterior_logvar": posterior_logvar,      # [B, Z]
            "posterior_std": posterior_std,            # [B, Z]
            "z_t": z_t,                                # [B, Z]
            "state_t": state_t,                        # [B, D_state]

            # -----------------------------
            # actor
            # -----------------------------
            "action_logits": action_logits,            # [B, A]
            "action_probs": action_probs,              # [B, A]
            "gumbel_action": gumbel_action,            # [B, A]
            "action_index": action_index,              # [B]
            "sampled_action_index": sampled_action_index,  # [B]
            "action_emb_from_probs": action_emb_from_probs,    # [B, E]
            "action_emb_from_gumbel": action_emb_from_gumbel,  # [B, E]
            "action_emb_from_hard": action_emb_from_hard,      # [B, E]

            # -----------------------------
            # future actions for WM
            # -----------------------------
            "action_emb_seq": action_emb_seq,          # [B, K, E]

            # -----------------------------
            # world model
            # -----------------------------
            "future_tokens": future_tokens,            # [B, K, D_wm]
            "prior_mu_seq": prior_mu_seq,              # [B, K, Z]
            "prior_logvar_seq": prior_logvar_seq,      # [B, K, Z]
            "prior_std_seq": prior_std_seq,            # [B, K, Z]
            "z_prior_seq": z_prior_seq,                # [B, K, Z]
            "pred_state_seq": pred_state_seq,          # [B, K, D_state]

            # -----------------------------
            # reward / critic
            # -----------------------------
            "reward_pred_seq": reward_pred_seq,        # [B, K]
            "value_pred_seq": value_pred_seq,          # [B, K]
            "value_pred": value_pred,                  # [B]
        }


# =========================================================
# Unit Test
# =========================================================
def _unit_test_main_transformer_agent():
    """
    最小可运行集成测试。

    测试目标：
    1) 验证各子模块能正确串起来
    2) 验证默认 K=1 可工作
    3) 验证显式传入 K=3 action_emb_seq 可工作
    4) 验证关键输出 shape
    5) 验证数值稳定性
    6) 验证梯度可反传
    """
    print("Running unit test for MainTransformerAgent...")

    torch.manual_seed(2031)

    # -----------------------------
    # 统一维度设置
    # -----------------------------
    hidden_dim = 128
    state_dim = 128
    latent_dim = 64
    action_dim = 4
    action_emb_dim = 48
    vis_dim = 96
    vocab_size = 1000
    max_text_len = 16

    # -----------------------------
    # Build config
    # -----------------------------
    cfg = MainTransformerConfig(
        language=LanguageEncoderConfig(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            max_len=max_text_len,
            num_layers=2,
            num_heads=8,
            mlp_ratio=4.0,
            dropout=0.1,
            pad_token_id=0,
            use_token_type=False,
        ),
        node=GraphNodeEncoderConfig(
            vis_dim=vis_dim,
            pose_dim=3,
            hidden_dim=hidden_dim,
            dropout=0.1,
            use_pose_norm=True,
        ),
        topology=TopologyTransformerConfig(
            hidden_dim=hidden_dim,
            num_heads=8,
            mlp_ratio=4.0,
            dropout=0.1,
            num_layers=2,
            use_causal_mask=False,
        ),
        state_repr=StateRepresentationConfig(
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            state_dim=state_dim,
            dropout=0.1,
            min_logvar=-6.0,
            max_logvar=2.0,
            use_layer_norm=True,
            fusion_type="concat",
        ),
        action=ActionHeadConfig(
            state_dim=state_dim,
            action_dim=action_dim,
            action_emb_dim=action_emb_dim,
            hidden_dim=96,
            dropout=0.1,
            gumbel_temperature=1.0,
            min_temperature=0.1,
            use_layer_norm=True,
        ),
        world_model=TransformerWorldModelConfig(
            state_dim=state_dim,
            action_emb_dim=action_emb_dim,
            latent_dim=latent_dim,
            model_dim=hidden_dim,
            num_heads=8,
            num_layers=2,
            mlp_ratio=4.0,
            dropout=0.1,
            max_future_steps=8,
            min_logvar=-6.0,
            max_logvar=2.0,
            use_layer_norm=True,
            use_causal_mask=False,
        ),
        reward=RewardHeadConfig(
            state_dim=state_dim,
            hidden_dim=96,
            dropout=0.1,
            use_layer_norm=True,
            output_scale=1.0,
        ),
        critic=CriticHeadConfig(
            state_dim=state_dim,
            hidden_dim=96,
            dropout=0.1,
            use_layer_norm=True,
            output_scale=1.0,
        ),
        default_num_future_steps=1,
        use_last_node_as_current=True,
    )

    model = MainTransformerAgent(cfg)

    # -----------------------------
    # Fake inputs
    # -----------------------------
    B = 3
    L_text = 6
    T_node = 5

    input_ids = torch.tensor([
        [5, 8, 9, 11, 2, 1],
        [7, 4, 3, 0, 0, 0],
        [6, 2, 1, 9, 0, 0],
    ], dtype=torch.long)

    attention_mask = torch.tensor([
        [1, 1, 1, 1, 1, 1],
        [1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 0, 0],
    ], dtype=torch.long)

    vis_feat = torch.randn(B, T_node, vis_dim)
    pose_feat = torch.randn(B, T_node, 3)

    # 构造一个简单 graph_adj：全可见
    S = L_text + T_node
    graph_adj = torch.ones(B, S, S, dtype=torch.long)

    # -----------------------------
    # Case 1: 默认 K=1（不显式传 action_emb_seq）
    # -----------------------------
    outputs_k1 = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        vis_feat=vis_feat,
        pose_feat=pose_feat,
        graph_adj=graph_adj,
        action_emb_seq=None,
        num_future_steps=1,
        deterministic_state=False,
        deterministic_wm=False,
        action_temperature=0.8,
        sample_actions=True,
        gumbel_hard=False,
    )

    assert outputs_k1["state_t"].shape == (B, state_dim)
    assert outputs_k1["action_logits"].shape == (B, action_dim)
    assert outputs_k1["action_emb_seq"].shape == (B, 1, action_emb_dim)
    assert outputs_k1["prior_mu_seq"].shape == (B, 1, latent_dim)
    assert outputs_k1["pred_state_seq"].shape == (B, 1, state_dim)
    assert outputs_k1["reward_pred_seq"].shape == (B, 1)
    assert outputs_k1["value_pred_seq"].shape == (B, 1)
    assert outputs_k1["value_pred"].shape == (B,)

    # -----------------------------
    # Case 2: 显式传入 K=3 action_emb_seq
    # -----------------------------
    external_action_emb_seq = torch.randn(B, 3, action_emb_dim)

    outputs_k3 = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        vis_feat=vis_feat,
        pose_feat=pose_feat,
        graph_adj=graph_adj,
        action_emb_seq=external_action_emb_seq,
        num_future_steps=3,
        deterministic_state=False,
        deterministic_wm=False,
        action_temperature=0.8,
        sample_actions=True,
        gumbel_hard=False,
    )

    assert outputs_k3["action_emb_seq"].shape == (B, 3, action_emb_dim)
    assert outputs_k3["prior_mu_seq"].shape == (B, 3, latent_dim)
    assert outputs_k3["pred_state_seq"].shape == (B, 3, state_dim)
    assert outputs_k3["reward_pred_seq"].shape == (B, 3)
    assert outputs_k3["value_pred_seq"].shape == (B, 3)

    # 数值稳定性检查
    for name, tensor in outputs_k3.items():
        if torch.is_tensor(tensor):
            assert torch.isfinite(tensor).all(), f"{name} contains NaN or Inf."

    # 梯度反传检查
    loss = (
        outputs_k3["state_t"].mean()
        + outputs_k3["action_logits"].mean()
        + outputs_k3["prior_mu_seq"].mean()
        + outputs_k3["pred_state_seq"].mean()
        + outputs_k3["reward_pred_seq"].mean()
        + outputs_k3["value_pred_seq"].mean()
        + outputs_k3["value_pred"].mean()
    )
    loss.backward()

    grad_ok = model.action_head.logits_head.weight.grad is not None
    assert grad_ok, "Gradient check failed for action_head.logits_head.weight."
    assert torch.isfinite(model.action_head.logits_head.weight.grad).all(), \
        "Gradient contains NaN or Inf."

    print("✅ MainTransformerAgent unit test passed.")
    print(f"state_t shape:         {tuple(outputs_k1['state_t'].shape)}")
    print(f"K=1 pred_state_seq:    {tuple(outputs_k1['pred_state_seq'].shape)}")
    print(f"K=3 pred_state_seq:    {tuple(outputs_k3['pred_state_seq'].shape)}")
    print(f"K=3 reward_pred_seq:   {tuple(outputs_k3['reward_pred_seq'].shape)}")
    print(f"K=3 value_pred_seq:    {tuple(outputs_k3['value_pred_seq'].shape)}")


def _unit_test_forward_with_external_text_embeds():
    print("Running unit test: forward with external text_embeds ...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hidden_dim = 128
    state_dim = 128
    latent_dim = 64
    action_dim = 4
    action_emb_dim = 48
    vis_dim = 96
    vocab_size = 1000
    max_text_len = 16

    # -----------------------------
    # Build config
    # -----------------------------
    cfg = MainTransformerConfig(
        language=LanguageEncoderConfig(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            max_len=max_text_len,
            num_layers=2,
            num_heads=8,
            mlp_ratio=4.0,
            dropout=0.1,
            pad_token_id=0,
            use_token_type=False,
        ),
        node=GraphNodeEncoderConfig(
            vis_dim=vis_dim,
            pose_dim=3,
            hidden_dim=hidden_dim,
            dropout=0.1,
            use_pose_norm=True,
        ),
        topology=TopologyTransformerConfig(
            hidden_dim=hidden_dim,
            num_heads=8,
            mlp_ratio=4.0,
            dropout=0.1,
            num_layers=2,
            use_causal_mask=False,
        ),
        state_repr=StateRepresentationConfig(
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            state_dim=state_dim,
            dropout=0.1,
            min_logvar=-6.0,
            max_logvar=2.0,
            use_layer_norm=True,
            fusion_type="concat",
        ),
        action=ActionHeadConfig(
            state_dim=state_dim,
            action_dim=action_dim,
            action_emb_dim=action_emb_dim,
            hidden_dim=96,
            dropout=0.1,
            gumbel_temperature=1.0,
            min_temperature=0.1,
            use_layer_norm=True,
        ),
        world_model=TransformerWorldModelConfig(
            state_dim=state_dim,
            action_emb_dim=action_emb_dim,
            latent_dim=latent_dim,
            model_dim=hidden_dim,
            num_heads=8,
            num_layers=2,
            mlp_ratio=4.0,
            dropout=0.1,
            max_future_steps=8,
            min_logvar=-6.0,
            max_logvar=2.0,
            use_layer_norm=True,
            use_causal_mask=False,
        ),
        reward=RewardHeadConfig(
            state_dim=state_dim,
            hidden_dim=96,
            dropout=0.1,
            use_layer_norm=True,
            output_scale=1.0,
        ),
        critic=CriticHeadConfig(
            state_dim=state_dim,
            hidden_dim=96,
            dropout=0.1,
            use_layer_norm=True,
            output_scale=1.0,
        ),
        default_num_future_steps=1,
        use_last_node_as_current=True,
    )

    # 你的模型构造按你实际类名/配置来
    model = MainTransformerAgent(cfg)  # <-- 用你已有的 cfg
    model.to(device)
    model.eval()

    B, L, T = 2, 9, 3
    H = model.cfg.language.hidden_dim

    text_embeds = torch.randn(B, L, H, device=device)
    text_attention_mask = torch.ones(B, L, dtype=torch.long, device=device)

    vis_feat = torch.randn(B, T, model.cfg.node.vis_dim, device=device)
    pose_feat = torch.randn(B, T, 3, device=device)

    # 先不传 graph_adj（或传 None）
    out = model(
        input_ids=torch.zeros(B, 4, dtype=torch.long, device=device),  # dummy
        attention_mask=torch.ones(B, 4, dtype=torch.long, device=device),
        text_embeds=text_embeds,
        text_attention_mask=text_attention_mask,
        vis_feat=vis_feat,
        pose_feat=pose_feat,
        graph_adj=None,
        num_future_steps=1,
        deterministic_state=True,
        deterministic_wm=True,
        sample_actions=False,
    )

    assert out["text_tokens"].shape == (B, L, H)
    assert out["state_t"].shape[0] == B
    assert torch.isfinite(out["value_pred"]).all()
    print("✅ unit test passed.")

if __name__ == "__main__":
    _unit_test_main_transformer_agent()
    _unit_test_forward_with_external_text_embeds()