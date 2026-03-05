# src/models/encoders/instruction_encoder.py
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, logging

logging.set_verbosity_error()

class InstructionEncoder(nn.Module):
    """
    指令编码器。使用 DistilBERT。
    """
    def __init__(self, model_name: str = "distilbert-base-uncased", device: str = "cuda", fine_tune: bool = True):
        super().__init__()
        self.device = device
        print(f"👂 [Language] Loading Transformer: {model_name}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        
        if not fine_tune:
            for param in self.bert.parameters():
                param.requires_grad = False
        else:
            # 冻结 Embedding 和前两层，微调顶层，这是 VLN 的 SOTA 标配
            for module in [self.bert.embeddings, self.bert.transformer.layer[:2]]:
                for param in module.parameters():
                    param.requires_grad = False

        self.output_dim = self.bert.config.hidden_size 

    

    def forward(self, instructions):
        """
        [工业级双模态接口]
        兼容在线环境的 List[str] 和离线 HDF5 的 Tensor Token IDs。
        """
        if isinstance(instructions, torch.Tensor):
            # 🚀 极速离线模式：跳过 Tokenizer，直接用预处理好的 Token IDs
            input_ids = instructions.to(self.device).long()
            # 自动推断 Mask (0 为 Padding)
            attention_mask = (input_ids != 0).long()
            attention_mask[:, 0] = 1 # 强制让 [CLS] token 永远可见
            
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            ctx_embeds = outputs.last_hidden_state
            return ctx_embeds, attention_mask.bool()
            
        else:
            # 🐢 在线物理环境模式：接收原始字符串，需要过 Tokenizer
            tokenized_inputs = self.tokenizer(
                instructions, padding=True, truncation=True, return_tensors="pt"
            ).to(self.device)

            outputs = self.bert(**tokenized_inputs)
            ctx_embeds = outputs.last_hidden_state
            return ctx_embeds, tokenized_inputs.attention_mask.bool()
