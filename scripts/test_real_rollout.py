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

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) 创建真实 Habitat env
    config_path = "configs/vln_ce_r2r.yaml"
    config = habitat.get_config(config_path)
    env = habitat.gym.make_gym_from_config(config)

    # 2) Wrapper
    wrapper = HabitatVLNWrapper(
        env,
        HabitatVLNWrapperConfig(
            use_precomputed_vis_feat=False,
            require_teacher_action=False,
        )
    )

    # 3) 总线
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
            fallback_vis_dim=96,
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

    # 4) 模型
    train_cfg = TrainImitationConfig(
        device=str(device),
        batch_size=1,
        text_len=24,
        node_len=16,
        vocab_size=500,
        vis_dim=96,
        action_dim=4,
        synthetic_mode=True,
    )
    model_cfg = build_default_model_config(train_cfg)
    model = MainTransformerAgent(model_cfg).to(device)
    model.eval()

    # 5) reset
    wrapped = wrapper.reset()

    # 6) 连续 rollout
    num_steps = 8
    for step_idx in range(num_steps):
        model_inputs = builder.build_from_single(
            normalized_item=wrapped,
            done=False,
            device=device,
        )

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
                sample_actions=False,   # greedy
                gumbel_hard=False,
            )

        action = int(outputs["action_index"].item())
        # action = int(outputs["action_index"].item())

        # rollout smoke test: 避免未训练模型立刻 stop
        # if action == 0:
        #     action = 1
        # 先做纯图增长测试：固定前进
        action = 1   # move_forward
        value = float(outputs["value_pred"].item())
        reward_pred = float(outputs["reward_pred_seq"][0, 0].item())

        summaries = builder.get_graph_summaries()[0]

        print(
            f"[Step {step_idx+1:02d}] "
            f"action={action} | "
            f"value={value:.4f} | "
            f"reward_pred={reward_pred:.4f} | "
            f"nodes={summaries['num_nodes']} | "
            f"edges={summaries['num_edges']} | "
            f"last_node={summaries['last_node_idx']}"
        )

        # 真实环境推进
        wrapped = wrapper.step(action)

        if wrapped["done"]:
            print("Episode ended early.")
            break

    env.close()


if __name__ == "__main__":
    main()