# scripts/train_imitation_real.py
import sys
import os
import torch
# 获取当前脚本所在目录的上一级目录（即 SOTA_VLN_CoreV2），并加入 sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from scripts.train_imitation import (
    TrainImitationConfig,
    run_train_imitation,
)
from scripts.real_habitat_batch_provider import (
    RealHabitatBatchProvider,
    RealHabitatBatchProviderConfig,
)


import habitat_extensions.measures
import habitat_extensions.maps


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) 真实 Habitat batch provider
    provider = RealHabitatBatchProvider(
        RealHabitatBatchProviderConfig(
            habitat_config_path="configs/vln_ce_r2r.yaml",
            device=device,
            vocab_size=500,
            max_text_len=24,
            vis_dim=96,
            max_nodes=32,
            merge_distance_thresh=0.5,
            connect_distance_thresh=1.5,
            auto_reset_on_done=True,
        )
    )

    # 2) 训练配置
    # 关键：batch_size=1，且 vis_dim/vocab_size/text_len 要与 provider 对齐
    train_cfg = TrainImitationConfig(
        device=device,
        seed=42,
        use_amp=True,
        grad_clip_norm=1.0,

        lr=1e-4,
        weight_decay=1e-4,
        num_steps=20,          # 先小步 smoke test
        log_every=1,
        save_every=10,

        batch_size=1,
        text_len=24,
        node_len=32,
        vocab_size=500,
        vis_dim=96,
        action_dim=4,

        save_dir="checkpoints/imitation_real_habitat",
        ckpt_name="latest_imitation_real.pt",

        synthetic_mode=False,
    )

    try:
        run_train_imitation(
            train_cfg=train_cfg,
            batch_provider=provider,
        )
    finally:
        provider.close()


if __name__ == "__main__":
    main()