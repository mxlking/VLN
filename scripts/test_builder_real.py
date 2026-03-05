import habitat
import habitat.gym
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
import habitat_extensions.measures
import habitat_extensions.maps

def main():
    config_path = "configs/vln_ce_r2r.yaml"
    config = habitat.get_config(config_path)
    env = habitat.gym.make_gym_from_config(config)

    wrapper = HabitatVLNWrapper(
        env,
        HabitatVLNWrapperConfig(
            use_precomputed_vis_feat=False,
            require_teacher_action=False,
        )
    )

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
            fallback_vis_dim=96,   # 这里先和你模型里的 vis_dim 保持一致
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
    )

    builder.reset(num_envs=1)

    wrapped = wrapper.reset()
    model_inputs = builder.build_from_single(
        normalized_item=wrapped,
        done=False,
        device=None,
    )

    print("=== MODEL INPUTS ===")
    print("input_ids:", model_inputs["input_ids"].shape)
    print("attention_mask:", model_inputs["attention_mask"].shape)
    print("vis_feat:", model_inputs["vis_feat"].shape)
    print("pose_feat:", model_inputs["pose_feat"].shape)
    print("graph_adj:", model_inputs["graph_adj"].shape)
    print("teacher_actions:", model_inputs["teacher_actions"])

    print("text_lens:", model_inputs["text_lens"])
    print("node_lens:", model_inputs["node_lens"])
    print("graph summaries:", builder.get_graph_summaries())

    env.close()

if __name__ == "__main__":
    main()