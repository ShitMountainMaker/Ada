import os
import json
import torch
import torch.nn as nn

from fastchat.utils import str_to_torch_dtype
from transformers.models.llama import LlamaConfig

from kangaroo.adapter import AdapterModel
from kangaroo.earlyexit import EarlyExitLlamaForCausalLM
from kangaroo.moe_head import MoEHead

class KangarooModel(nn.Module):

    def __init__(
            self,
            base_model_name_or_path,
            adapter_model_path,
            args,
            EARLY_STOP_LAYER = 2,
            expert_intermediate_size = None,  # None = auto-detect from checkpoint or use 1024
    ):
        super().__init__()
        self.base_model = EarlyExitLlamaForCausalLM.from_pretrained(
            base_model_name_or_path,
            torch_dtype=str_to_torch_dtype(args.dtype),
            device_map="auto",
            EARLY_STOP_LAYER=EARLY_STOP_LAYER,
        )
        self.base_model = self.base_model.eval()

        config = LlamaConfig.from_pretrained(os.path.join(adapter_model_path, "config.json"))
        self.adapter_model = AdapterModel(config)

        self.adapter_model.load_state_dict(torch.load(os.path.join(adapter_model_path, "pytorch_model.bin"), map_location="cpu"), strict=False)
        self.adapter_model = self.adapter_model.eval().to(self.base_model.device)

        if args.dtype == "float16":
            self.adapter_model = self.adapter_model.half()

        self.head_model = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        with open(os.path.join(base_model_name_or_path, "pytorch_model.bin.index.json"), "r") as f:
            index_json = json.loads(f.read())
            head_path = index_json["weight_map"]["lm_head.weight"]
        weights = torch.load(os.path.join(base_model_name_or_path, head_path), map_location='cpu')
        tensor = weights["lm_head.weight"].float()
        self.head_model.weight.data = tensor
        self.head_model = self.head_model.eval().to(self.base_model.device)

        if args.dtype == "float16":
            self.head_model = self.head_model.half()

        # Store config for later MoE initialization
        self.config = config
        self.args = args
        self.expert_intermediate_size = expert_intermediate_size if expert_intermediate_size is not None else 1024
        
        # MoE head will be initialized in load_phase0_checkpoint with correct size
        self.moe_head = None

    def forward(self):
        raise NotImplementedError

    def load_phase0_checkpoint(self, checkpoint_path: str, strict: bool = True):
        """
        Load MoE head weights trained in Phase-0.
        Automatically initializes MoE head with correct expert_intermediate_size from checkpoint.

        The checkpoint is expected to be a dict with at least:
            - "moe_head": state_dict for MoEHead
            - "expert_intermediate_size": (optional) intermediate dim used during training
            - "num_experts": number of experts (default 8)
            - "top_k": top-k routing (default 2)
        """
        ckpt = torch.load(checkpoint_path, map_location=self.base_model.device)
        if not isinstance(ckpt, dict) or "moe_head" not in ckpt:
            raise ValueError("Phase-0 checkpoint must be a dict with key 'moe_head'.")

        # Get expert_intermediate_size from checkpoint (with fallback)
        ckpt_inter_size = ckpt.get("expert_intermediate_size", self.expert_intermediate_size)
        num_experts = ckpt.get("num_experts", 8)
        top_k = ckpt.get("top_k", 2)
        
        # Initialize MoE head with correct size if not already initialized
        if self.moe_head is None:
            print(f"[KangarooModel] Initializing MoE head: experts={num_experts}, top_k={top_k}, "
                  f"expert_inter_dim={ckpt_inter_size}")
            self.moe_head = MoEHead(
                hidden_size=self.config.hidden_size,
                vocab_size=self.config.vocab_size,
                num_experts=num_experts,
                top_k=top_k,
                expert_intermediate_size=ckpt_inter_size,
            ).to(self.base_model.device)
            
            if self.args.dtype == "float16":
                self.moe_head = self.moe_head.half()
            
            # Share lm_head weights with base lm_head
            self.moe_head.set_lm_head_weight(self.head_model.weight.data)
        else:
            # MoE head already exists, verify size matches
            current_inter_size = self.moe_head.expert_intermediate_size
            if ckpt_inter_size != current_inter_size:
                raise ValueError(
                    f"Expert intermediate size mismatch! "
                    f"Checkpoint was trained with {ckpt_inter_size}, "
                    f"but current model has {current_inter_size}. "
                    f"Please recreate KangarooModel without specifying expert_intermediate_size."
                )

        moe_state = ckpt["moe_head"]
        # Do not override shared lm_head weight inside MoE; it is set from base lm_head.
        moe_state = {k: v for k, v in moe_state.items() if not k.startswith("lm_head.")}
        
        missing_keys, unexpected_keys = self.moe_head.load_state_dict(moe_state, strict=False)
        
        # 🔥 修改：从 missing_keys 中剔除 lm_head.weight，因为这是预期的行为
        # lm_head.weight 是从 base model 共享的，不在 checkpoint 中保存
        if "lm_head.weight" in missing_keys:
            missing_keys.remove("lm_head.weight")

        if strict and (missing_keys or unexpected_keys):
            raise RuntimeError(
                f"Error loading MoEHead state_dict (missing={missing_keys}, unexpected={unexpected_keys})"
            )
        
        print(f"[KangarooModel] Successfully loaded Phase-0 checkpoint from {checkpoint_path}")