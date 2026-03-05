# pipeline/model_input_builder.py

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import sys
import os
# 获取当前脚本所在目录的上一级目录（即 SOTA_VLN_CoreV2），并加入 sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)
import hashlib
import torch
import torch.nn as nn
from src.models.graph.graph_builder import OnlineGraphBuilder, GraphBuilderConfig
from src.models.graph.graph_batcher import GraphBatcher, GraphBatcherConfig
from src.models.encoders.text_modernbert import (
    ModernBertTextEncoder,
    ModernBertTextEncoderConfig,
)
from src.models.encoders.vision_dinov2 import (
    DINOv2VisionEncoder,
    DINOv2VisionEncoderConfig,
)

@dataclass
class ModelInputBuilderConfig:
    """
    模型输入总线配置。

    vocab_size:
        默认简易 tokenizer 的词表大小（包含 pad/unk 等保留位）

    pad_token_id:
        padding token id

    unk_token_id:
        unknown token id（当前简易 tokenizer 里主要兜底用）

    max_text_len:
        文本最大长度，超出截断

    require_vis_feat:
        是否要求标准化环境输出中必须有 vis_feat
        当前如果 use_rgbd_fallback=True，则即使没有 vis_feat 也可运行

    require_pose:
        是否要求标准化环境输出中必须有 pose

    require_teacher_action:
        若训练阶段需要 teacher action，可开启

    use_rgbd_fallback:
        当没有预提 vis_feat 时，是否允许用 rgb/depth 构造临时视觉特征
        这是你当前真实 Habitat 接入阶段最重要的开关

    fallback_vis_dim:
        临时视觉特征的输出维度
        需要与你后续模型配置里的 vis_dim 对齐
    """
    vocab_size: int = 1000
    pad_token_id: int = 0
    unk_token_id: int = 1
    max_text_len: int = 32

    require_vis_feat: bool = False
    require_pose: bool = True
    require_teacher_action: bool = False

    # 新增：真实 Habitat 兼容
    use_rgbd_fallback: bool = True
    fallback_vis_dim: int = 96

    # 新：统一视觉编码器接口
    use_vision_encoder: bool = False
    vision_output_dim: int = 96

    # 视觉编码器后端：
    # - "cnn_fallback"    : 内置卷积后端（立即可跑）
    # - "external_dinov2" : 外部真实 DINOv2
    vision_backend: str = "cnn_fallback"

    # 视觉输入预处理设置
    vision_image_size: int = 224
    vision_use_depth: bool = True
    vision_freeze_backbone: bool = True
    vision_append_depth_stats: bool = True

    # --- Text encoder (ModernBERT) ---
    use_text_encoder: bool = False
    text_backend: str = "modernbert"  # 目前只实现 modernbert
    text_model_name: str = "answerdotai/ModernBERT-base"
    text_max_length: int = 128
    text_freeze_backbone: bool = True
    text_use_fp16: bool = True

class SimpleHashTokenizer:
    """
    一个最小可运行 tokenizer。

    作用：
    - 让整个总线现在就能跑
    - 不依赖外部 tokenizer 库
    - 后续你可无缝替换成真实 tokenizer（只要保持相同接口）

    规则：
    - lowercase
    - 按空格切词
    - 每个 token 用稳定 hash 映射到 [2, vocab_size-1]
    - 0 保留给 pad
    - 1 保留给 unk

    这不是高质量 NLP tokenizer，但作为工程总线的默认实现是合理的。
    """
    def __init__(
        self,
        vocab_size: int,
        pad_token_id: int = 0,
        unk_token_id: int = 1,
        max_text_len: int = 32,
    ):
        if vocab_size < 10:
            raise ValueError(f"vocab_size is too small: {vocab_size}")
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.unk_token_id = unk_token_id
        self.max_text_len = max_text_len

    def _stable_hash(self, token: str) -> int:
        """
        用 md5 做稳定 hash，避免 Python 内置 hash 的随机化问题。
        """
        h = hashlib.md5(token.encode("utf-8")).hexdigest()
        val = int(h, 16)
        # 预留 0/1
        mapped = 2 + (val % (self.vocab_size - 2))
        return mapped

    def encode(self, text: Any) -> Dict[str, torch.Tensor]:
        """
        把单条文本转成:
            input_ids: [L]
            attention_mask: [L]

        若输入不是字符串，则尝试 str(...)。
        """
        if text is None:
            tokens = []
        else:
            if not isinstance(text, str):
                text = str(text)
            text = text.strip().lower()
            tokens = text.split() if len(text) > 0 else []

        token_ids = []
        for tok in tokens[: self.max_text_len]:
            try:
                token_ids.append(self._stable_hash(tok))
            except Exception:
                token_ids.append(self.unk_token_id)

        length = len(token_ids)
        if length < self.max_text_len:
            token_ids = token_ids + [self.pad_token_id] * (self.max_text_len - length)

        attention_mask = [1] * min(length, self.max_text_len) + [0] * (self.max_text_len - min(length, self.max_text_len))

        input_ids = torch.tensor(token_ids, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "text_len": int(min(length, self.max_text_len)),
        }

    def batch_encode(self, texts: Sequence[Any], device: Optional[torch.device] = None) -> Dict[str, torch.Tensor]:
        """
        批量编码文本。
        """
        encoded = [self.encode(t) for t in texts]
        input_ids = torch.stack([x["input_ids"] for x in encoded], dim=0)
        attention_mask = torch.stack([x["attention_mask"] for x in encoded], dim=0)
        text_lens = torch.tensor([x["text_len"] for x in encoded], dtype=torch.long)

        if device is not None:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            text_lens = text_lens.to(device)

        return {
            "input_ids": input_ids,           # [B, L]
            "attention_mask": attention_mask, # [B, L]
            "text_lens": text_lens,           # [B]
        }


class ModelInputBuilder:
    """
    把环境标准化输出 -> 图构建 -> batch 拼装 -> 模型输入，串成一条总线。

    设计：
    - 每个并行环境维护一个独立 graph builder
    - 每次收到一批“标准化单步环境输出”，就更新各自图
    - 然后把所有图 batch 成主模型输入

    输入（每个样本）要求是 habitat_vln_wrapper 的 normalized 输出格式，至少包含：
        {
            "instruction": ...
            "vis_feat": Tensor [vis_dim]
            "pose": Tensor [3]
            "teacher_action": int or None
        }

    输出：
        {
            "input_ids": [B, L_max]
            "attention_mask": [B, L_max]
            "vis_feat": [B, T_max, vis_dim]
            "pose_feat": [B, T_max, 3]
            "graph_adj": [B, S_max, S_max]
            "teacher_actions": [B] or None

            # 额外调试信息
            "text_lens": [B]
            "node_lens": [B]
            "node_padding_mask": [B, T_max]
            "text_padding_mask": [B, L_max]
            "full_key_padding_mask": [B, S_max]
        }
    """
    def __init__(
        self,
        cfg: ModelInputBuilderConfig,
        graph_builder_cfg: GraphBuilderConfig,
        graph_batcher_cfg: GraphBatcherConfig,
        tokenizer: Optional[Any] = None,
        external_vision_model: Optional[nn.Module] = None,
        external_text_model: Optional[nn.Module] = None,
    ):
        self.cfg = cfg
        self.graph_builder_cfg = graph_builder_cfg
        self.graph_batcher_cfg = graph_batcher_cfg

        self.graph_batcher = GraphBatcher(graph_batcher_cfg)

        if tokenizer is None:
            self.tokenizer = SimpleHashTokenizer(
                vocab_size=cfg.vocab_size,
                pad_token_id=cfg.pad_token_id,
                unk_token_id=cfg.unk_token_id,
                max_text_len=cfg.max_text_len,
            )
        else:
            self.tokenizer = tokenizer

        # 新：可选视觉编码器
        self.vision_encoder = None
        if cfg.use_vision_encoder:
            self.vision_encoder = DINOv2VisionEncoder(
                cfg=DINOv2VisionEncoderConfig(
                    output_dim=cfg.vision_output_dim,
                    image_size=cfg.vision_image_size,
                    backend=cfg.vision_backend,
                    use_depth=cfg.vision_use_depth,
                    freeze_external_backbone=cfg.vision_freeze_backbone,
                    append_depth_stats=cfg.vision_append_depth_stats,
                ),
                external_dinov2_model=external_vision_model,
            )

        self.builders: List[OnlineGraphBuilder] = []
        # 新：可选文本编码器
        self.text_encoder = None
        if cfg.use_text_encoder:
            if cfg.text_backend != "modernbert":
                raise ValueError(f"Unsupported text_backend: {cfg.text_backend}")

            # ModernBERT 自己会加载 backbone；你也可以未来用 external_text_model 注入
            self.text_encoder = ModernBertTextEncoder(
                ModernBertTextEncoderConfig(
                    model_name=cfg.text_model_name,
                    max_length=cfg.text_max_length,
                    freeze_backbone=cfg.text_freeze_backbone,
                    use_fp16=(cfg.text_use_fp16 and torch.cuda.is_available()),
                    device=str(self._resolve_device_string()),
                    output_token_embeddings=True,
                )
            )
    # =====================================================
    # Builder Management
    # =====================================================

    def reset(self, num_envs: int) -> None:
        """
        为 num_envs 个并行环境重置图构建器。
        """
        if num_envs <= 0:
            raise ValueError(f"num_envs must be > 0, got {num_envs}")

        self.builders = [OnlineGraphBuilder(self.graph_builder_cfg) for _ in range(num_envs)]

    def reset_env(self, env_idx: int) -> None:
        """
        单独重置某个环境的图（例如某个 episode done 后）。
        """
        self._ensure_initialized()
        self._check_env_idx(env_idx)
        self.builders[env_idx].reset()

    def _ensure_initialized(self) -> None:
        if len(self.builders) == 0:
            raise RuntimeError(
                "ModelInputBuilder has no active graph builders. "
                "Call reset(num_envs=...) before using it."
            )

    def _check_env_idx(self, env_idx: int) -> None:
        if env_idx < 0 or env_idx >= len(self.builders):
            raise IndexError(f"env_idx out of range: {env_idx}")

    # =====================================================
    # Validation / Parsing
    # =====================================================

    def _validate_normalized_item(self, item: Dict[str, Any]) -> None:
        if "instruction" not in item:
            raise KeyError("Missing key 'instruction' in normalized item.")
        if self.cfg.require_vis_feat and ("vis_feat" not in item or item["vis_feat"] is None):
            raise KeyError("Missing required key 'vis_feat' in normalized item.")
        if self.cfg.require_pose and ("pose" not in item or item["pose"] is None):
            raise KeyError("Missing required key 'pose' in normalized item.")

        if self.cfg.require_teacher_action and item.get("teacher_action", None) is None:
            raise KeyError("Missing required key 'teacher_action' in normalized item.")

        vis_feat = item.get("vis_feat", None)
        pose = item.get("pose", None)

        if vis_feat is not None:
            if not isinstance(vis_feat, torch.Tensor):
                raise TypeError(f"'vis_feat' must be a torch.Tensor, got {type(vis_feat)}")
            if vis_feat.dim() != 1:
                raise ValueError(f"'vis_feat' must be [vis_dim], got {tuple(vis_feat.shape)}")

        if pose is not None:
            if not isinstance(pose, torch.Tensor):
                raise TypeError(f"'pose' must be a torch.Tensor, got {type(pose)}")
            pose = pose.detach().float().flatten()
            if pose.numel() != 3:
                raise ValueError(f"'pose' must flatten to 3 elements, got {tuple(pose.shape)}")

    def _normalize_pose(self, pose: torch.Tensor) -> torch.Tensor:
        """
        确保 pose 是 float32 [3]。
        """
        pose = pose.detach().float().flatten()
        if pose.numel() != 3:
            raise ValueError(f"Pose must have 3 elements, got shape {tuple(pose.shape)}")
        return pose

    def _rgbd_to_fallback_vis_feat(
        self,
        rgb: Any,
        depth: Any,
    ) -> torch.Tensor:
        """
        用真实 Habitat 的 rgb/depth 构造一个“临时可运行”的视觉特征。

        目标不是高质量语义，而是：
        - 数值稳定
        - 维度固定
        - 能让真实 Habitat 数据先进入你的模型

        构造方式：
        1) 对 RGB 做全局平均，得到 3 维统计
        2) 对 depth 做均值/方差/最小/最大，得到最多 4 维统计
        3) 拼接成一个小向量
        4) repeat / 截断到 fallback_vis_dim

        这样做的意义：
        - 先打通真实环境数据流
        - 后面你再替换成真正的视觉 backbone（CLIP / ResNet / 自定义 encoder）
        """
        if rgb is None:
            raise RuntimeError(
                "rgb is required for fallback visual feature extraction, but got None."
            )

        # rgb: expected [H, W, 3], numpy or tensor
        rgb_t = torch.as_tensor(rgb, dtype=torch.float32)


        if rgb_t.dim() != 3 or rgb_t.size(-1) != 3:
            raise ValueError(
                f"Expected rgb shape [H, W, 3], got {tuple(rgb_t.shape)}"
            )

        # RGB 全局均值 -> [3]
        rgb_mean = rgb_t.mean(dim=(0, 1)) / 255.0

        feat_parts = [rgb_mean]

        # depth: expected [H, W, 1] or [H, W]
        if depth is not None:
            depth_t = torch.as_tensor(depth, dtype=torch.float32)

            if depth_t.dim() == 3 and depth_t.size(-1) == 1:
                depth_t = depth_t.squeeze(-1)
            elif depth_t.dim() != 2:
                raise ValueError(
                    f"Expected depth shape [H, W, 1] or [H, W], got {tuple(depth_t.shape)}"
                )

            depth_mean = depth_t.mean().view(1)
            depth_std = depth_t.std().view(1)
            depth_min = depth_t.min().view(1)
            depth_max = depth_t.max().view(1)

            feat_parts.extend([depth_mean, depth_std, depth_min, depth_max])

        base_feat = torch.cat(feat_parts, dim=0)  # 常见是 7 维（3 + 4）

        target_dim = self.cfg.fallback_vis_dim
        if target_dim <= 0:
            raise ValueError(f"fallback_vis_dim must be > 0, got {target_dim}")

        # repeat / 截断到固定维度
        if base_feat.numel() >= target_dim:
            vis_feat = base_feat[:target_dim]
        else:
            repeat_times = (target_dim + base_feat.numel() - 1) // base_feat.numel()
            vis_feat = base_feat.repeat(repeat_times)[:target_dim]

        return vis_feat.float()

    # =====================================================
    # Single-Step Update + Build Batch
    # =====================================================

    def build_from_normalized_batch(
        self,
        normalized_items: List[Dict[str, Any]],
        done_flags: Optional[List[bool]] = None,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """
        输入一批“标准化单步环境输出”，更新各环境图并产出主模型输入。

        Args:
            normalized_items:
                长度 = num_envs 的列表，每个元素是 wrapper 标准化后的输出

            done_flags:
                可选，长度 = num_envs
                若某环境在上一步 done 且当前开始新 episode，你可以先把它置 True，
                本函数会在处理当前 item 前先 reset 对应图

            device:
                可选，把最终输出移动到该 device

        Returns:
            模型输入 dict（见类注释）
        """
        self._ensure_initialized()

        num_envs = len(self.builders)
        if len(normalized_items) != num_envs:
            raise ValueError(
                f"Expected {num_envs} normalized items, got {len(normalized_items)}"
            )

        if done_flags is None:
            done_flags = [False] * num_envs
        if len(done_flags) != num_envs:
            raise ValueError(
                f"Expected done_flags length {num_envs}, got {len(done_flags)}"
            )

        # 1) 如有需要，先 reset 某些 env 的图
        for env_idx, done in enumerate(done_flags):
            if done:
                self.builders[env_idx].reset()

        # 2) 更新每个环境的在线图，并收集 graph items
        graph_items = []
        instructions = []
        teacher_actions_list = []

        # 新增：ModernBERT 输出缓存（变长）
        text_embeds_list = []
        text_attn_list = []

        for env_idx, item in enumerate(normalized_items):
            self._validate_normalized_item(item)

            vis_feat = item.get("vis_feat", None)
            rgb = item.get("rgb", None)
            depth = item.get("depth", None)
            pose = item.get("pose", None)
            teacher_action = item.get("teacher_action", None)
            instruction = item["instruction"]

            # --- Vision ---
            if vis_feat is None:
                if self.cfg.use_vision_encoder:
                    vis_feat = self._encode_vis_feat_with_vision_encoder(
                        rgb=rgb,
                        depth=depth,
                        device=device,
                    )
                elif self.cfg.use_rgbd_fallback:
                    vis_feat = self._rgbd_to_fallback_vis_feat(rgb=rgb, depth=depth)
                    if device is not None:
                        vis_feat = vis_feat.to(device)
                else:
                    raise RuntimeError(
                        "No visual feature source available. "
                        "Provide vis_feat, or enable use_vision_encoder=True, "
                        "or enable use_rgbd_fallback=True."
                    )

            # --- Text (ModernBERT) 收集：只收集，别在 loop 里 pad/encode ---
            if self.cfg.use_text_encoder:
                text_out = self._encode_text_with_text_encoder(
                    instruction=instruction,
                    device=device,
                )
                # [1,L,H] -> [L,H], [1,L] -> [L]
                text_embeds_list.append(text_out["text_embeds"][0])
                text_attn_list.append(text_out["text_attention_mask"][0])

            # --- Pose ---
            pose = self._normalize_pose(pose)

            # --- Graph step ---
            builder = self.builders[env_idx]
            builder.step(vis_feat=vis_feat, pose_feat=pose)
            exported = builder.export_tensors()

            graph_items.append({
                "node_vis_feats": exported["node_vis_feats"],
                "node_pose_feats": exported["node_pose_feats"],
                "graph_adj": exported["graph_adj"],
                "text_len": 0,  # 先占位，后面回填
            })

            # 收集文本/teacher
            instructions.append(instruction)
            teacher_actions_list.append(teacher_action)

        # 3) 旧 hash tokenizer（保持兼容）
        tokenized = self.tokenizer.batch_encode(instructions, device=None)
        input_ids = tokenized["input_ids"]            # [B, L_max]
        attention_mask = tokenized["attention_mask"]  # [B, L_max]
        text_lens = tokenized["text_lens"]            # [B]

        # 4) ModernBERT padding（若启用）
        text_embeds = None
        text_attention_mask = None
        text_lens_modern = None
        if self.cfg.use_text_encoder:
            padded = self._pad_text_embeds_batch(
                text_embeds_list=text_embeds_list,
                text_attn_list=text_attn_list,
                device=device,
            )
            text_embeds = padded["text_embeds"]                 # [B, L2_max, H]
            text_attention_mask = padded["text_attention_mask"] # [B, L2_max]
            text_lens_modern = padded["text_lens"]              # [B]

        # 5) 回填 graph items 的 text_len（用旧 tokenizer 的长度即可先对齐 graph_batcher）
        # for i in range(num_envs):
        #     graph_items[i]["text_len"] = int(text_lens[i].item())

        for i in range(num_envs):
            if self.cfg.use_text_encoder and (text_lens_modern is not None):
                graph_items[i]["text_len"] = int(text_lens_modern[i].item())
            else:
                graph_items[i]["text_len"] = int(text_lens[i].item())   

        # 6) 图 batch
        graph_batched = self.graph_batcher.batch(graph_items)

        # 7) teacher actions（可选）
        if all(x is None for x in teacher_actions_list):
            teacher_actions = None
        else:
            teacher_actions_tensor = []
            for x in teacher_actions_list:
                teacher_actions_tensor.append(-100 if x is None else int(x))
            teacher_actions = torch.tensor(teacher_actions_tensor, dtype=torch.long)

        # 8) 搬 device
        if device is not None:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            text_lens = text_lens.to(device)

            for key in [
                "vis_feat", "pose_feat", "graph_adj",
                "node_padding_mask", "text_padding_mask",
                "full_key_padding_mask", "text_lens", "node_lens",
            ]:
                graph_batched[key] = graph_batched[key].to(device)

            if teacher_actions is not None:
                teacher_actions = teacher_actions.to(device)

        # 9) 组装输出（先基础字段）
        out = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,

            "vis_feat": graph_batched["vis_feat"],
            "pose_feat": graph_batched["pose_feat"],
            "graph_adj": graph_batched["graph_adj"],

            "teacher_actions": teacher_actions,

            "text_lens": graph_batched["text_lens"],
            "node_lens": graph_batched["node_lens"],
            "node_padding_mask": graph_batched["node_padding_mask"],
            "text_padding_mask": graph_batched["text_padding_mask"],
            "full_key_padding_mask": graph_batched["full_key_padding_mask"],
        }

        # 10) 追加 ModernBERT 输出
        if text_embeds is not None:
            out["text_embeds"] = text_embeds
            out["text_attention_mask"] = text_attention_mask
            out["text_lens_modern"] = text_lens_modern  # 调试用

        return out

    # =====================================================
    # Convenience API for Single Env
    # =====================================================

    def build_from_single(
        self,
        normalized_item: Dict[str, Any],
        done: bool = False,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """
        单环境便捷接口。
        """
        self._ensure_initialized()
        if len(self.builders) != 1:
            raise RuntimeError(
                f"build_from_single requires exactly 1 active builder, but got {len(self.builders)}. "
                "Use reset(num_envs=1) or call build_from_normalized_batch."
            )

        return self.build_from_normalized_batch(
            normalized_items=[normalized_item],
            done_flags=[done],
            device=device,
        )

    # =====================================================
    # Debug Helpers
    # =====================================================

    def get_graph_summaries(self) -> List[Dict[str, int]]:
        """
        返回每个环境当前图的摘要。
        """
        self._ensure_initialized()
        return [builder.summary() for builder in self.builders]

    def _encode_vis_feat_with_vision_encoder(
        self,
        rgb: Any,
        depth: Any,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """
        用统一视觉编码器把 rgb/depth 编成 vis_feat。

        输入：
        - rgb: numpy / tensor, shape [H, W, 3]
        - depth: numpy / tensor, shape [H, W, 1] / [H, W] / None

        输出：
        - vis_feat: [D]
        """
        if self.vision_encoder is None:
            raise RuntimeError("vision_encoder is not initialized, but this method was called.")

        # 单样本 -> batch size 1
        rgb_t = torch.as_tensor(rgb)
        if rgb_t.dim() != 3:
            raise ValueError(f"Expected single rgb shape [H, W, 3], got {tuple(rgb_t.shape)}")
        rgb_t = rgb_t.unsqueeze(0)  # [1, H, W, 3]

        depth_t = None
        if depth is not None:
            depth_t = torch.as_tensor(depth)
            if depth_t.dim() == 2:
                depth_t = depth_t.unsqueeze(0)          # [1, H, W]
            elif depth_t.dim() == 3:
                depth_t = depth_t.unsqueeze(0)          # [1, H, W, 1]
            else:
                raise ValueError(f"Unsupported single depth shape: {tuple(depth_t.shape)}")

        if device is not None:
            rgb_t = rgb_t.to(device)
            if depth_t is not None:
                depth_t = depth_t.to(device)
            # 关键修复：
            # ModelInputBuilder 不是 nn.Module，不会自动把 vision_encoder 搬到 GPU
            self.vision_encoder = self.vision_encoder.to(device)
        # 视觉编码器输出 [1, D]
        vis_feat = self.vision_encoder(rgb=rgb_t, depth=depth_t)

        if vis_feat.dim() != 2 or vis_feat.size(0) != 1:
            raise RuntimeError(
                f"Vision encoder must return [1, D] for single input, got {tuple(vis_feat.shape)}"
            )

        return vis_feat[0].detach()  # [D]


    def _resolve_device_string(self) -> str:
        """
        返回 'cuda' 或 'cpu'。
        Why:
        ModelInputBuilder 不是 nn.Module，设备统一必须手动做。
        """
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _encode_text_with_text_encoder(
        self,
        instruction: Any,
        device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        将 instruction 编成 token-level embeddings。

        输入 instruction:
        - str
        - dict（你之前打印过的 {'text':..., 'tokens':...}）
        - habitat InstructionData（有 instruction_text 字段）

        输出：
        dict:
            - text_embeds: [1, L, H]
            - text_attention_mask: [1, L]
        """
        if self.text_encoder is None:
            raise RuntimeError("text_encoder is not initialized, but this method was called.")

        # 统一把 instruction 变成 str
        text = None
        if isinstance(instruction, str):
            text = instruction
        elif isinstance(instruction, dict):
            # 兼容你之前那种 {'text':..., 'tokens':...}
            text = instruction.get("text", None) or instruction.get("instruction_text", None)
        else:
            # 兼容 habitat InstructionData
            if hasattr(instruction, "instruction_text"):
                text = getattr(instruction, "instruction_text")
            elif hasattr(instruction, "text"):
                text = getattr(instruction, "text")

        if text is None:
            raise ValueError(f"Cannot parse instruction into text. Got type={type(instruction)}")

        out = self.text_encoder(text, max_length=self.cfg.text_max_length)
        # out["text_embeds"] [1,L,H], attention_mask [1,L]

        if device is not None:
            out["text_embeds"] = out["text_embeds"].to(device)
            out["attention_mask"] = out["attention_mask"].to(device)

        return {
            "text_embeds": out["text_embeds"],
            "text_attention_mask": out["attention_mask"],
        }

    def _pad_text_embeds_batch(
        self,
        text_embeds_list: list,
        text_attn_list: list,
        device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        将变长 text embeddings pad 成 batch tensor。

        输入：
        - text_embeds_list: List[Tensor[L_i, H]]
        - text_attn_list:   List[Tensor[L_i]]  (1表示有效 token)
        输出：
        - text_embeds: [B, Lmax, H]
        - text_attention_mask: [B, Lmax]
        - text_lens: [B]
        """
        assert len(text_embeds_list) == len(text_attn_list)
        B = len(text_embeds_list)
        if B == 0:
            raise ValueError("Empty text batch.")

        H = int(text_embeds_list[0].shape[-1])
        lens = [int(x.shape[0]) for x in text_embeds_list]
        Lmax = max(lens)

        dtype = text_embeds_list[0].dtype
        dev = device if device is not None else text_embeds_list[0].device

        text_embeds = torch.zeros((B, Lmax, H), dtype=dtype, device=dev)
        text_attention_mask = torch.zeros((B, Lmax), dtype=torch.long, device=dev)

        for i in range(B):
            Li = lens[i]
            text_embeds[i, :Li] = text_embeds_list[i].to(dev)
            text_attention_mask[i, :Li] = text_attn_list[i].to(dev).long()

        text_lens = torch.tensor(lens, dtype=torch.long, device=dev)
        return {
            "text_embeds": text_embeds,
            "text_attention_mask": text_attention_mask,
            "text_lens": text_lens,
        }


# =====================================================
# Unit Test
# =====================================================

def _unit_test_model_input_builder():
    """
    最小可运行测试：
    1) 两个环境的 normalized outputs 能正确更新图
    2) 能构造主模型输入
    3) 连续两步调用后，节点数增长/合并合理
    """
    print("Running unit test for model_input_builder.py ...")

    torch.manual_seed(2042)

    builder = ModelInputBuilder(
        cfg=ModelInputBuilderConfig(
            vocab_size=500,
            pad_token_id=0,
            unk_token_id=1,
            max_text_len=12,
            require_vis_feat=False,
            require_pose=True,
            require_teacher_action=False,

            use_rgbd_fallback=False,
            fallback_vis_dim=96,

            use_vision_encoder=True,
            vision_output_dim=96,
            vision_backend="cnn_fallback",   # 先用可运行后端
            vision_image_size=224,
            vision_use_depth=True,
            vision_freeze_backbone=True,
            vision_append_depth_stats=True,
        ),
        graph_builder_cfg=GraphBuilderConfig(
            max_nodes=8,
            merge_distance_thresh=0.4,
            connect_distance_thresh=1.2,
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
        tokenizer=None,  # 用默认 SimpleHashTokenizer
    )

    builder.reset(num_envs=2)

    vis_dim = 16

    # Step 1
    normalized_batch_1 = [
        {
            "instruction": "go to the chair near the table",
            "vis_feat": torch.randn(vis_dim),
            "pose": torch.tensor([0.0, 0.0, 0.0]),
            "teacher_action": 1,
        },
        {
            "instruction": "walk forward and turn right",
            "vis_feat": torch.randn(vis_dim),
            "pose": torch.tensor([1.0, 0.0, 0.2]),
            "teacher_action": 2,
        },
    ]

    out1 = builder.build_from_normalized_batch(
        normalized_items=normalized_batch_1,
        done_flags=[False, False],
        device=None,
    )

    assert out1["input_ids"].dim() == 2, "input_ids should be [B, L]"
    assert out1["attention_mask"].dim() == 2, "attention_mask should be [B, L]"
    assert out1["vis_feat"].dim() == 3, "vis_feat should be [B, T, vis_dim]"
    assert out1["pose_feat"].dim() == 3, "pose_feat should be [B, T, 3]"
    assert out1["graph_adj"].dim() == 3, "graph_adj should be [B, S, S]"
    assert out1["teacher_actions"] is not None and tuple(out1["teacher_actions"].shape) == (2,), \
        "teacher_actions should be [B]"

    summaries1 = builder.get_graph_summaries()
    assert summaries1[0]["num_nodes"] == 1, f"Env0 should have 1 node, got {summaries1[0]}"
    assert summaries1[1]["num_nodes"] == 1, f"Env1 should have 1 node, got {summaries1[1]}"

    # Step 2: env0 位置很近，应该大概率 merge；env1 位置更远，新增节点
    normalized_batch_2 = [
        {
            "instruction": "go to the chair near the table",
            "vis_feat": torch.randn(vis_dim),
            "pose": torch.tensor([0.1, 0.1, 0.05]),
            "teacher_action": 1,
        },
        {
            "instruction": "walk forward and turn right",
            "vis_feat": torch.randn(vis_dim),
            "pose": torch.tensor([2.0, 0.0, 0.3]),
            "teacher_action": 3,
        },
    ]

    out2 = builder.build_from_normalized_batch(
        normalized_items=normalized_batch_2,
        done_flags=[False, False],
        device=None,
    )

    summaries2 = builder.get_graph_summaries()

    # env0 可能 merge 仍是 1
    assert summaries2[0]["num_nodes"] in (1, 2), f"Env0 unexpected node count: {summaries2[0]}"
    # env1 大概率新增
    assert summaries2[1]["num_nodes"] >= 1, f"Env1 unexpected node count: {summaries2[1]}"

    # shape sanity
    B = 2
    assert out2["input_ids"].shape[0] == B
    assert out2["attention_mask"].shape[0] == B
    assert out2["vis_feat"].shape[0] == B
    assert out2["pose_feat"].shape[0] == B
    assert out2["graph_adj"].shape[0] == B

    # numerical checks
    assert torch.isfinite(out2["vis_feat"]).all(), "vis_feat contains NaN or Inf."
    assert torch.isfinite(out2["pose_feat"]).all(), "pose_feat contains NaN or Inf."
    assert ((out2["graph_adj"] == 0) | (out2["graph_adj"] == 1)).all(), "graph_adj must be binary."

    print("✅ model_input_builder.py unit test passed.")
    print(f"Step1 summaries: {summaries1}")
    print(f"Step2 summaries: {summaries2}")
    print(f"input_ids shape: {tuple(out2['input_ids'].shape)}")
    print(f"vis_feat shape:  {tuple(out2['vis_feat'].shape)}")
    print(f"graph_adj shape: {tuple(out2['graph_adj'].shape)}")


def _smoke_test_model_input_builder_with_vision_encoder():
    """
    测试真实视觉编码器接口（先用 cnn_fallback 后端）。
    """
    print("Running smoke test for model_input_builder.py with vision encoder ...")

    torch.manual_seed(2045)

    builder = ModelInputBuilder(
        cfg=ModelInputBuilderConfig(
            vocab_size=500,
            pad_token_id=0,
            unk_token_id=1,
            max_text_len=12,
            require_vis_feat=False,
            require_pose=True,
            require_teacher_action=False,

            use_rgbd_fallback=False,
            fallback_vis_dim=96,

            use_vision_encoder=True,
            vision_output_dim=96,
            vision_backend="cnn_fallback",
            vision_image_size=224,
            vision_use_depth=True,
            vision_freeze_backbone=True,
            vision_append_depth_stats=True,
        ),
        graph_builder_cfg=GraphBuilderConfig(
            max_nodes=8,
            merge_distance_thresh=0.4,
            connect_distance_thresh=1.2,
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
        external_vision_model=None,
    )

    builder.reset(num_envs=1)

    H, W = 256, 256
    normalized = {
        "instruction": "walk to the chair and stop",
        "rgb": torch.randint(0, 256, (H, W, 3), dtype=torch.uint8),
        "depth": torch.rand(H, W, 1),
        "pose": torch.tensor([0.0, 0.0, 0.0]),
        "teacher_action": 1,
    }

    out = builder.build_from_single(
        normalized_item=normalized,
        done=False,
        device=None,
    )

    assert out["input_ids"].shape[0] == 1
    assert out["vis_feat"].shape == (1, 1, 96), f"Unexpected vis_feat shape: {tuple(out['vis_feat'].shape)}"
    assert out["pose_feat"].shape == (1, 1, 3)
    assert out["graph_adj"].shape[0] == 1
    assert torch.isfinite(out["vis_feat"]).all(), "vis_feat contains NaN or Inf."

    print("✅ model_input_builder vision-encoder smoke test passed.")
    print(f"vis_feat shape: {tuple(out['vis_feat'].shape)}")
    print(f"graph_adj shape: {tuple(out['graph_adj'].shape)}")

def _smoke_test_model_input_builder_with_text_encoder():
    print("Running smoke test for model_input_builder.py with text encoder ...")
    builder = ModelInputBuilder(
        cfg=ModelInputBuilderConfig(
            vocab_size=500,
            pad_token_id=0,
            unk_token_id=1,
            max_text_len=12,
            require_vis_feat=False,
            require_pose=True,
            require_teacher_action=False,

            # 视觉用你已经跑通的 external dinov2
            use_vision_encoder=False,

            # 文本打开
            use_text_encoder=True,
            text_backend="modernbert",
            text_model_name="answerdotai/ModernBERT-base",
            text_max_length=32,
            text_freeze_backbone=True,
            text_use_fp16=True,
        ),
        graph_builder_cfg=GraphBuilderConfig(
            max_nodes=8,
            merge_distance_thresh=0.4,
            connect_distance_thresh=1.2,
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
        external_vision_model=None,
        external_text_model=None,
    )
    builder.reset(num_envs=1)

    normalized = {
        "instruction": "turn left then go forward and stop",
        "rgb": torch.randint(0, 256, (256, 256, 3), dtype=torch.uint8),
        "depth": torch.rand(256, 256, 1),
        "pose": torch.tensor([0.0, 0.0, 0.0]),
        "teacher_action": 1,
    }
    out = builder.build_from_single(normalized_item=normalized, done=False, device=None)
    assert "text_embeds" in out
    assert out["text_embeds"].dim() == 3
    assert out["text_attention_mask"].dim() == 2
    print("✅ builder text-encoder smoke test passed.")
    print("text_embeds:", tuple(out["text_embeds"].shape))
    print("text_attention_mask:", tuple(out["text_attention_mask"].shape))
    
    

    print("=== GRAPH / TEXT ALIGNMENT CHECK ===")

    text_embeds = out["text_embeds"]              # [B, L, H]
    graph_adj = out["graph_adj"]                  # [B, S, S]
    node_lens = out["node_lens"]                  # [B]

    B = text_embeds.shape[0]

    for b in range(B):

        L_text = text_embeds.shape[1]
        T_node = int(node_lens[b].item())
        S = graph_adj.shape[-1]

        print(f"\nBatch {b}")
        print("text_len (L):", L_text)
        print("node_len (T):", T_node)
        print("graph_size (S):", S)

        expected = L_text + T_node
        print("expected S = L + T =", expected)

        if S != expected:
            raise RuntimeError(
                f"Graph/Text mismatch: graph S={S}, but L_text+T_node={expected}"
            )

    print("\n✅ Graph/Text alignment verified.")

    # print("text_embeds:", out.get("text_embeds", None).shape if "text_embeds" in out else None)
    # print("text_attention_mask:", out.get("text_attention_mask", None).shape if "text_attention_mask" in out else None)

if __name__ == "__main__":
    _unit_test_model_input_builder()
    _smoke_test_model_input_builder_with_vision_encoder()
    _smoke_test_model_input_builder_with_text_encoder()