import habitat
import habitat.gym
import torch
import sys
import os
# 获取当前脚本所在目录的上一级目录（即 SOTA_VLN_CoreV2），并加入 sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from env_wrappers.habitat_vln_wrapper import HabitatVLNWrapper, HabitatVLNWrapperConfig
from pipeline.model_input_builder import ModelInputBuilder, ModelInputBuilderConfig
from src.models.graph.graph_builder import GraphBuilderConfig
from src.models.graph.graph_batcher import GraphBatcherConfig

from scripts.train_imitation import TrainImitationConfig, build_default_model_config
from src.models.policy.main_transformer import MainTransformerAgent
import habitat_extensions.measures
import habitat_extensions.maps
from src.models.encoders.vision_dinov2_hf import build_hf_dinov2_backbone



def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) 创建真实 Habitat env
    config_path = "configs/vln_ce_r2r.yaml"
    config = habitat.get_config(config_path)
    env = habitat.gym.make_gym_from_config(config)
    
    hf_dino = build_hf_dinov2_backbone(
        model_name="facebook/dinov2-base",
        device=device,
        use_fp16=torch.cuda.is_available(),
        freeze=True,
    )
    # 2) Wrapper
    wrapper = HabitatVLNWrapper(
        env,
        HabitatVLNWrapperConfig(
            use_precomputed_vis_feat=False,
            require_teacher_action=False,
        )
    )

    # 3) 总线（与模型 vis_dim 对齐）
    builder = ModelInputBuilder(
        cfg=ModelInputBuilderConfig(
            vocab_size=500,
            pad_token_id=0,
            unk_token_id=1,
            max_text_len=24,
            require_vis_feat=False,
            require_pose=True,
            require_teacher_action=False,
            use_rgbd_fallback=True,
            fallback_vis_dim=96,   # 这里先和模型配置里的 vis_dim 对齐
            use_vision_encoder=True,
            vision_output_dim=96,
            vision_backend="external_dinov2",
            vision_image_size=224,
            vision_use_depth=True,
            vision_freeze_backbone=True,
            vision_append_depth_stats=True,
        ),
        graph_builder_cfg=GraphBuilderConfig(
            max_nodes=16,
            merge_distance_thresh=0.5,
            connect_distance_thresh=1.5,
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
        external_vision_model=hf_dino,

    )
    builder.reset(num_envs=1)

    # 4) 构造模型（注意 vis_dim 要和 fallback_vis_dim 一致）
    train_cfg = TrainImitationConfig(
        device=str(device),
        batch_size=1,
        text_len=24,
        node_len=16,
        vocab_size=500,
        vis_dim=96,      # 必须和 fallback_vis_dim 一致
        action_dim=4,
        synthetic_mode=True,
    )
    model_cfg = build_default_model_config(train_cfg)
    model = MainTransformerAgent(model_cfg).to(device)
    model.eval()

    # 5) 真实环境 reset -> wrapper -> builder
    wrapped = wrapper.reset()
    model_inputs = builder.build_from_single(
        normalized_item=wrapped,
        done=False,
        device=device,
    )

    # 6) 单步前向
    with torch.no_grad():
        outputs = model(
            input_ids=model_inputs["input_ids"],
            attention_mask=model_inputs["attention_mask"],
            vis_feat=model_inputs["vis_feat"],
            pose_feat=model_inputs["pose_feat"],
            graph_adj=model_inputs["graph_adj"],
            action_emb_seq=None,
            num_future_steps=1,
            deterministic_state=True,
            deterministic_wm=True,
            action_temperature=1.0,
            sample_actions=False,
            gumbel_hard=False,
        )

    # 7) 打印关键输出
    print("=== REAL FORWARD OUTPUTS ===")
    print("state_t:", outputs["state_t"].shape)
    print("action_logits:", outputs["action_logits"].shape)
    print("action_index:", outputs["action_index"], outputs["action_index"].shape)
    print("value_pred:", outputs["value_pred"], outputs["value_pred"].shape)
    print("reward_pred_seq:", outputs["reward_pred_seq"], outputs["reward_pred_seq"].shape)
    print("pred_state_seq:", outputs["pred_state_seq"].shape)


    print("text_embeds:", model_inputs.get("text_embeds", None).shape, model_inputs.get("text_embeds", None).device)
    env.close()


if __name__ == "__main__":
    main()