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

        # MoE head on top of adapter (L2 + MHA + MoE)
        self.moe_head = MoEHead(
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            num_experts=8,
            top_k=2,
            expert_intermediate_size=1024,  # Use smaller intermediate size (default 1024)
        ).to(self.base_model.device)

        if args.dtype == "float16":
            self.moe_head = self.moe_head.half()

        # Share lm_head weights with base lm_head
        self.moe_head.set_lm_head_weight(self.head_model.weight.data)

    def forward(self):
        raise NotImplementedError

    def load_phase0_checkpoint(self, checkpoint_path: str, strict: bool = True):
        """
        Load MoE head weights trained in Phase-0.

        The checkpoint is expected to be a dict with at least:
            - \"moe_head\": state_dict for MoEHead
        """
        ckpt = torch.load(checkpoint_path, map_location=self.base_model.device)
        if not isinstance(ckpt, dict) or "moe_head" not in ckpt:
            raise ValueError("Phase-0 checkpoint must be a dict with key 'moe_head'.")

        moe_state = ckpt["moe_head"]
        # Do not override shared lm_head weight inside MoE; it is set from base lm_head.
        moe_state = {k: v for k, v in moe_state.items() if not k.startswith("lm_head.")}
        missing_keys, unexpected_keys = self.moe_head.load_state_dict(moe_state, strict=False)
        if strict and (missing_keys or unexpected_keys):
            raise RuntimeError(
                f"Error loading MoEHead state_dict (missing={missing_keys}, unexpected={unexpected_keys})"
            )
