import argparse
import json
import os
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from transformers import AutoConfig
from transformers.models.llama import LlamaConfig

from kangaroo.adapter import AdapterModel
from kangaroo.moe_head import MoEHead


def list_files(path: str):
    datapath: List[str] = []
    for root, _dirs, files in os.walk(path):
        for file in files:
            if file.endswith(".ckpt"):
                datapath.append(os.path.join(root, file))
    return sorted(datapath)


class CustomDataset(Dataset):
    """
    Dataset over cached teacher hidden states (original Kangaroo format).

    Each .ckpt file is expected to contain:
      - input_ids: [T]
      - loss_mask: [T]
      - hidden_state: [T, H]                (final layer hidden)
      - hidden_state_layer{exit_layer}: [T, H] (early layer hidden)
    """

    def __init__(self, datapaths: List[str], max_len: int, exit_layer: int):
        self.paths = datapaths
        self.max_len = max_len
        self.exit_layer = exit_layer

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        data = torch.load(self.paths[index], map_location="cpu")

        hidden_state = data["hidden_state"][: self.max_len][None, :]  # [1, T, H]
        input_ids = data["input_ids"][: self.max_len][None, :]  # [1, T]
        loss_mask = data["loss_mask"][: self.max_len][None, :]  # [1, T]

        hidden_state_layer = data[f"hidden_state_layer{self.exit_layer}"][: self.max_len][None, :]

        length = hidden_state.shape[1]
        attention_mask = [1] * length
        loss_mask = loss_mask[0].tolist()
        loss_mask[-1] = 0

        # Shift targets by one position (next-token prediction),
        # following the original Kangaroo adapter training.
        input_ids_target = input_ids[:, 1:]
        zero_token = torch.tensor([[0]])
        input_ids_target = torch.cat((input_ids_target, zero_token), dim=1)

        target = hidden_state[:, 1:, :]
        zero_hidden = torch.zeros(1, 1, target.shape[2])
        target = torch.cat((target, zero_hidden), dim=1)

        hidden_state_layer = hidden_state_layer[:, 1:, :]
        zero_hidden_layer = torch.zeros(1, 1, target.shape[2])
        hidden_state_layer = torch.cat((hidden_state_layer, zero_hidden_layer), dim=1)

        loss_mask[-1] = 0

        new_data: Dict[str, Any] = {
            "attention_mask": attention_mask,
            "loss_mask": loss_mask,
            "target": target,  # [1, T, H] teacher hidden (shifted)
            "hidden_state_big": hidden_state,  # [1, T, H] original unshifted for reference
            "input_ids": input_ids_target,  # [1, T]
            "hidden_state_early": hidden_state_layer,  # [1, T, H] early hidden (shifted)
        }
        return new_data


class DataCollatorWithPadding:
    def paddingtensor(self, tensors: torch.Tensor, N: int):
        B, n, S = tensors.shape
        padding_tensor = torch.zeros(
            B,
            N - n,
            S,
            dtype=tensors.dtype,
            device=tensors.device,
        )
        outtensors = torch.cat((tensors, padding_tensor), dim=1)
        return outtensors

    def paddingtensor2D(self, tensors: torch.Tensor, N: int):
        B, n = tensors.shape
        padding_tensor = torch.zeros(
            B,
            N - n,
            dtype=tensors.dtype,
            device=tensors.device,
        )
        outtensors = torch.cat((tensors, padding_tensor), dim=1)
        return outtensors

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_length = max(item["hidden_state_big"].shape[1] for item in features)
        batch_input_ids = torch.cat(
            [self.paddingtensor2D(item["input_ids"], max_length) for item in features]
        )
        batch_hidden_states_early = torch.cat(
            [self.paddingtensor(item["hidden_state_early"], max_length) for item in features]
        )
        batch_hidden_states = torch.cat(
            [self.paddingtensor(item["target"], max_length) for item in features]
        )
        batch_loss_mask = torch.tensor(
            [item["loss_mask"] + [0] * (max_length - len(item["loss_mask"])) for item in features]
        )
        batch_attention_mask = torch.tensor(
            [item["attention_mask"] + [0] * (max_length - len(item["attention_mask"])) for item in features]
        )
        batch = {
            "input_ids": batch_input_ids,  # [B, T]
            "hidden_states": batch_hidden_states,  # [B, T, H] teacher (shifted)
            "hidden_states_early": batch_hidden_states_early,  # [B, T, H] early (shifted)
            "attention_mask": batch_attention_mask,  # [B, T]
            "loss_mask": batch_loss_mask,  # [B, T]
        }
        return batch


def build_head_from_base(basepath: str, device: torch.device):
    """
    Build a frozen lm_head linear layer from base model weights.
    """
    baseconfig = AutoConfig.from_pretrained(basepath)
    head = nn.Linear(baseconfig.hidden_size, baseconfig.vocab_size, bias=False)

    # Try safetensors first, then fall back to torch bin
    try:
        from safetensors import safe_open  # type: ignore

        with open(os.path.join(basepath, "model.safetensors.index.json"), "r") as f:
            index_json = json.loads(f.read())
        head_path = index_json["weight_map"]["lm_head.weight"]
        with safe_open(os.path.join(basepath, head_path), framework="pt", device="cpu") as f:
            tensor_slice = f.get_slice("lm_head.weight")
            vocab_size, hidden_dim = tensor_slice.get_shape()
            tensor = tensor_slice[:, :hidden_dim].float()
    except Exception:
        with open(os.path.join(basepath, "pytorch_model.bin.index.json"), "r") as f:
            index_json = json.loads(f.read())
        head_path = index_json["weight_map"]["lm_head.weight"]
        weights = torch.load(os.path.join(basepath, head_path), map_location="cpu")
        tensor = weights["lm_head.weight"].float()

    head.weight.data = tensor
    head = head.to(device).float().eval()
    for p in head.parameters():
        p.requires_grad = False
    return head, baseconfig.hidden_size, baseconfig.vocab_size


def train_phase0(args):
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
    device = accelerator.device

    os.makedirs(args.outdir, exist_ok=True)

    # 1) Dataset
    datapaths = list_files(args.tmpdir)
    if len(datapaths) == 0:
        raise ValueError(f"No .ckpt files found in {args.tmpdir}")

    dataset = CustomDataset(datapaths, max_len=args.max_len, exit_layer=args.exit_layer)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=DataCollatorWithPadding(),
    )

    # 2) Teacher head
    head, hidden_size, vocab_size = build_head_from_base(args.basepath, device)

    # 3) Adapter (frozen) – reuse original Kangaroo adapter
    adapter_config = LlamaConfig.from_pretrained(os.path.join(args.adapterpath, "config.json"))
    adapter_model = AdapterModel(adapter_config)
    adapter_model.load_state_dict(
        torch.load(os.path.join(args.adapterpath, "pytorch_model.bin"), map_location="cpu"),
        strict=False,
    )
    adapter_model = adapter_model.to(device).float()
    # ✅ Unfreeze adapter for differential learning rate training
    # (Adapter uses 1/10 learning rate to prevent catastrophic forgetting)

    # 4) MoE head on top of adapter output
    moe_head = MoEHead(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        num_experts=args.num_experts,
        top_k=args.top_k,
        use_residual=True,
        expert_intermediate_size=args.moe_inter_dim,
    ).to(device).float()
    moe_head.set_lm_head_weight(head.weight.data)
    # Freeze shared lm_head inside MoE
    for p in moe_head.lm_head.parameters():
        p.requires_grad = False

    # Prepare for multi-GPU / mixed precision with Accelerate
    # Note: optimizer will be created after wrapping to ensure it sees the DDP parameters
    head, adapter_model, moe_head, dataloader = accelerator.prepare(
        head, adapter_model, moe_head, dataloader
    )

    # ✅ Differential learning rates: Adapter (1e-5) + MoE (1e-4)
    optimizer_grouped_parameters = [
        {
            "params": [p for p in adapter_model.parameters() if p.requires_grad],
            "lr": args.adapter_lr,  # 1e-5: Fine-tune adapter slowly to prevent forgetting
        },
        {
            "params": [p for p in moe_head.parameters() if p.requires_grad],
            "lr": args.lr,  # 1e-4: Train MoE head normally for fast convergence
        },
    ]
    optimizer = optim.AdamW(optimizer_grouped_parameters, weight_decay=args.weight_decay)
    optimizer = accelerator.prepare(optimizer)

    # Optional assertion: check requested num_gpus vs actual processes
    if args.num_gpus > 0 and accelerator.num_processes != args.num_gpus and accelerator.is_local_main_process:
        print(
            f"[Phase0-Train][Warning] args.num_gpus={args.num_gpus} but "
            f"Accelerator is using {accelerator.num_processes} processes. "
            "Please launch via `accelerate launch --num_processes <num_gpus>` to match."
        )

    if accelerator.is_local_main_process:
        print(f"[Phase0-Train] Loaded {len(datapaths)} ckpt files from {args.tmpdir} (max_len={args.max_len}).")
        print(f"[Phase0-Train] Hidden size={hidden_size}, vocab size={vocab_size}")
        print(
            f"[Phase0-Train] MoE: num_experts={args.num_experts}, top_k={args.top_k}, "
            f"T_kd={args.kd_temperature}, weight_kd={args.weight_kd}, "
            f"weight_kd_e1_base={args.weight_kd_e1_base}, weight_kd_e1_rescue={args.weight_kd_e1_rescue}, "
            f"weight_cov={args.weight_cov}, weight_div={args.weight_div}"
        )
        if args.num_experts >= 2:
            print(
                "[STAT] Dynamic E0 vs E1 KD Target (Router-Based, Mixed Supervision):\n"
                "         - E0: Router's top-1 expert learns full teacher at ALL positions (weight=1.0, maintain R@1)\n"
                "         - E1 Base: Router's 2nd expert learns teacher at ALL positions (weight=0.2, prevent idle degradation)\n"
                "         - E1 Rescue: Router's 2nd expert focuses on E0 error positions (weight=3.0, complementary correction → R@K)\n"
                "         - Coverage loss: ONLY applied to router top-2 (E0+E1 union), NOT all 8 experts (weight=0.3)\n"
                "           * E0+E1 maximize teacher coverage together (inference uses their union)\n"
                "           * E2-E7 serve as pure backup (no forced coverage → less waste)\n"
                "         - Per-position union: Each position computes its own E0+E1 union independently"
            )

    global_step = 0
    
    # First step sanity check
    if accelerator.is_local_main_process:
        n_adapter = sum(p.numel() for p in adapter_model.parameters() if p.requires_grad)
        n_train_moe = sum(p.numel() for p in moe_head.parameters() if p.requires_grad)
        n_router = sum(p.numel() for p in moe_head.router.parameters() if p.requires_grad)
        n_experts = sum(p.numel() for p in moe_head.experts.parameters() if p.requires_grad)
        print(f"[Phase0-Train] Trainable Parameters:")
        print(f"         - Adapter: {n_adapter/1e6:.2f}M (lr={args.adapter_lr})")
        print(f"         - MoE Router: {n_router/1e6:.2f}M (lr={args.lr})")
        print(f"         - MoE Experts (8x): {n_experts/1e6:.2f}M (lr={args.lr})")
        print(f"         - Total trainable: {(n_adapter+n_train_moe)/1e6:.2f}M")
        print(f"         - Expert intermediate size: {moe_head.module.expert_intermediate_size if hasattr(moe_head, 'module') else moe_head.expert_intermediate_size}")
        print(f"[Phase0-Train] Training Strategy:")
        print(f"         - Adapter: UNFROZEN with differential LR (1/10 of MoE) to prevent forgetting")
        print(f"         - E1 Mixed Supervision: Base (weight={args.weight_kd_e1_base}) + Rescue (weight={args.weight_kd_e1_rescue})")
        print(f"         - Stage 1 (0-500): Focus on E0/E1 KD (cov=0, bal={args.weight_bal})")
        print(f"         - Stage 2 (500-5000): +Diversity (div={args.weight_div})")
        print(f"         - Stage 3 (5000+): +Coverage ramp (0.1→0.3 over 10k steps)")
    
    for epoch in range(args.epochs):
        moe_head.train()
        epoch_loss = 0.0
        num_batches = 0

        if accelerator.is_local_main_process:
            pbar = tqdm(dataloader, desc=f"Epoch {epoch}", dynamic_ncols=True)
            data_iter = pbar
        else:
            data_iter = dataloader

        for batch in data_iter:
            global_step += 1

            input_ids = batch["input_ids"].to(device)  # [B, T]
            h_early = batch["hidden_states_early"].to(device).float()  # [B, T, H]
            teacher_hidden = batch["hidden_states"].to(device).float()  # [B, T, H]
            attention_mask = batch["attention_mask"].to(device)  # [B, T]
            loss_mask = batch["loss_mask"].to(device).float()  # [B, T]

            # 1) Teacher distribution (frozen)
            with torch.no_grad():
                teacher_logits_raw = head(teacher_hidden)  # [B, T, V]
                # Argmax 用未缩放 logits，更贴近真实 teacher top1
                teacher_top1 = torch.argmax(teacher_logits_raw, dim=-1)  # [B, T]

                T_kd = args.kd_temperature
                teacher_logits = teacher_logits_raw / T_kd
                teacher_logprob = F.log_softmax(teacher_logits, dim=-1)  # [B, T, V]
                teacher_prob = teacher_logprob.exp()  # [B, T, V]

                # Teacher 熵（用于监控）
                H_teacher_pos = -(teacher_prob * teacher_logprob).sum(dim=-1)  # [B, T]
                H_teacher = float(
                    (H_teacher_pos * loss_mask).sum().item() / (loss_mask.sum().item() + 1e-8)
                )

            # 2) Adapter forward (trainable with gradient)
            h_adapter = adapter_model.forward_early_stop(
                inputs_embeds=h_early,
                attention_mask=attention_mask,
                use_cache=False,
            )  # [B, T, H]

            # 3) MoE head forward with dynamic routing
            expert_logits, router_probs = moe_head(h_adapter)  # [B, T, E, V], [B, T, E]
            B, T, E, V = expert_logits.shape

            # 4) Dynamic E0/E1 selection: use Router's top-2 experts (not hardcoded Expert #0/#1)
            with torch.no_grad():
                # Get top-2 experts per position based on router probs
                topk_vals, topk_indices = torch.topk(router_probs, k=min(2, E), dim=-1)  # [B, T, 2]
            
            # Gather logits for dynamically selected E0/E1
            # topk_indices: [B, T, 2] -> expand to [B, T, 2, V] for gather
            topk_idx_expanded = topk_indices.unsqueeze(-1).expand(-1, -1, -1, V)  # [B, T, 2, V]
            expert_logits_topk = torch.gather(expert_logits, dim=2, index=topk_idx_expanded)  # [B, T, 2, V]
            
            logits_e0 = expert_logits_topk[:, :, 0, :].float()  # [B, T, V] - Router's #1 expert
            logprob_e0 = F.log_softmax(logits_e0 / T_kd, dim=-1)

            # E0 KD: all valid positions (E0 = router's top-1 expert at each position)
            kd_e0_per_pos = -(teacher_prob * logprob_e0).sum(dim=-1)  # [B, T]
            kd_e0 = (kd_e0_per_pos * loss_mask).sum() / (loss_mask.sum() + 1e-8)
            kd_e0 = kd_e0 * (T_kd * T_kd)

            # ✅ E1 Mixed Supervision: Base (prevent forgetting) + Rescue (core mission)
            kd_e1_base = torch.tensor(0.0, device=device)
            kd_e1_rescue = torch.tensor(0.0, device=device)
            e0_err_rate = 0.0
            if E >= 2 and expert_logits_topk.size(2) >= 2:
                logits_e1 = expert_logits_topk[:, :, 1, :].float()  # [B, T, V]
                logprob_e1 = F.log_softmax(logits_e1 / T_kd, dim=-1)

                # E1 Base: Learn teacher at ALL positions (prevent idle degradation)
                kd_e1_base_per_pos = -(teacher_prob * logprob_e1).sum(dim=-1)  # [B, T]
                kd_e1_base = (kd_e1_base_per_pos * loss_mask).sum() / (loss_mask.sum() + 1e-8)
                kd_e1_base = kd_e1_base * (T_kd * T_kd)

                # E1 Rescue: Focus learning on E0 error positions (complementary correction)
                with torch.no_grad():
                    pred_e0 = torch.argmax(logits_e0, dim=-1)  # [B, T]
                    error_mask = ((pred_e0 != teacher_top1) & (loss_mask > 0)).float()  # [B, T]
                    err_tokens = error_mask.sum().item()
                    total_tokens = loss_mask.sum().item() + 1e-8
                    e0_err_rate = float(err_tokens / total_tokens)

                if error_mask.sum().item() > 0:
                    kd_e1_rescue_per_pos = -(teacher_prob * logprob_e1).sum(dim=-1)  # [B, T]
                    kd_e1_rescue = (kd_e1_rescue_per_pos * error_mask).sum() / (error_mask.sum() + 1e-8)
                    kd_e1_rescue = kd_e1_rescue * (T_kd * T_kd)

            # 🔥 Mixed KD Loss: E0 (full) + E1_base (0.1, maintain activity) + E1_rescue (5.0, core mission)
            kd_loss = (
                args.weight_kd * kd_e0
                + args.weight_kd_e1_base * kd_e1_base
                + args.weight_kd_e1_rescue * kd_e1_rescue
            )

            # 5) Coverage loss: Per-position union, ONLY for router top-2 (E0+E1)
            # 🎯 KEY CHANGE: Focus coverage on experts router actually uses (E0, E1)
            #    - E0: Router's favorite, learns most patterns (via KD)
            #    - E1: Router's 2nd choice, learns E0's blind spots (rescue)
            #    - E2-E7: Pure backup, no forced coverage (reduces waste)
            # Progressive ramp: 0 until step 5000, then 0.1→0.3 over 10k steps
            cov_loss = torch.tensor(0.0, device=device)
            weight_cov_effective = 0.0
            
            if args.weight_cov > 0.0 and E > 2 and global_step >= 5000:
                # Progressive ramp: 0.1 at step 5000 → 0.3 at step 15000
                cov_base, cov_max = 0.1, 0.3
                if global_step >= 15000:
                    weight_cov_effective = cov_max
                else:
                    # Linear ramp over 10k steps
                    ramp = (global_step - 5000) / 10000.0
                    weight_cov_effective = cov_base + (cov_max - cov_base) * ramp
                
                # Per-position union: E0 + E1 (router top-2)
                cov_per_pos_list = []
                
                # 🚀 Optimization: Sample at most 128 valid positions
                valid_indices = torch.nonzero(loss_mask, as_tuple=False)  # [N, 2] where each row is (b, t)
                if valid_indices.size(0) > 128:
                    perm = torch.randperm(valid_indices.size(0), device=device)
                    sampled_indices = valid_indices[perm[:128]]
                else:
                    sampled_indices = valid_indices
                
                for idx in sampled_indices:
                    b, t = idx[0].item(), idx[1].item()
                    
                    # Get router's top-2 expert indices
                    e0_idx = topk_indices[b, t, 0].item()
                    e1_idx = topk_indices[b, t, 1].item() if topk_indices.size(-1) >= 2 else e0_idx
                    
                    # Get discrete token predictions from E0 and E1
                    e0_token = torch.argmax(expert_logits[b, t, e0_idx, :], dim=-1).item()
                    e1_token = torch.argmax(expert_logits[b, t, e1_idx, :], dim=-1).item()
                    
                    # Union of E0 + E1 predictions
                    S_union = torch.tensor(list(set([e0_token, e1_token])), device=device, dtype=torch.long)
                    
                    # Get teacher's probability mass on this union
                    teacher_logprob_union = teacher_logprob[b, t, S_union]  # [|S_union|]
                    
                    # Maximize coverage: minimize negative logsumexp
                    coverage_logsum = torch.logsumexp(teacher_logprob_union, dim=0)  # scalar
                    cov_per_pos_list.append(-coverage_logsum)
                
                if len(cov_per_pos_list) > 0:
                    cov_loss = torch.stack(cov_per_pos_list).mean() * weight_cov_effective

            # 6) Diversity loss: Hidden-space instead of logits-space (more stable)
            # Encourage all experts (including E0) to specialize, but with lower weight for E0-E1 pair
            div_loss = torch.tensor(0.0, device=device)
            cosine_mean = 0.0
            if args.weight_div > 0.0 and E > 1:
                # Get all experts' hidden states (need to modify MoEHead to return this)
                # For now, use logits-space diversity but with weighted pairs
                expert_prob = F.softmax(expert_logits.float(), dim=-1)  # [B, T, E, V]
                BT = B * T
                probs_flat = expert_prob.view(BT, E, V)  # [BT, E, V]

                probs_norm = F.normalize(probs_flat, p=2, dim=-1)  # [BT, E, V]
                sim = torch.bmm(probs_norm, probs_norm.transpose(1, 2))  # [BT, E, E]

                # Create weight matrix: lower weight for E0-E1 pairs (they already have KD constraints)
                weight_matrix = torch.ones(E, E, device=device)
                # For each position, reduce weight for top-2 router pairs
                for bt in range(min(BT, 100)):  # Sample first 100 positions for efficiency
                    b_idx = bt // T
                    t_idx = bt % T
                    if b_idx >= B or t_idx >= T:
                        break
                    e0_idx = topk_indices[b_idx, t_idx, 0].item()
                    if topk_indices.size(-1) >= 2:
                        e1_idx = topk_indices[b_idx, t_idx, 1].item()
                        # Reduce E0-E1 pair weight (they're already constrained by KD)
                        # Note: Can't do per-position weighting in bmm, so use global average
                
                # Simplified: uniform diversity across all pairs
                mask = torch.triu(torch.ones(E, E, device=device, dtype=torch.bool), diagonal=1)
                pair_sims = sim[:, mask]  # [BT, E*(E-1)/2]

                cosine_mean = float(pair_sims.mean().item())
                div_loss = pair_sims.mean() * args.weight_div

            loss = kd_loss + cov_loss + div_loss
            
            # 7) Router load balance loss (optional, prevent router collapse)
            bal_loss = torch.tensor(0.0, device=device)
            if args.weight_bal > 0.0 and E > 1:
                # Compute expert usage histogram across all positions
                router_probs_flat = router_probs.view(-1, E)  # [B*T, E]
                loss_mask_flat = loss_mask.view(-1)  # [B*T]
                
                # Only count valid positions
                valid_router_probs = router_probs_flat[loss_mask_flat > 0]  # [M, E] where M = valid tokens
                
                if valid_router_probs.size(0) > 0:
                    # Average router probs across valid positions
                    avg_router_probs = valid_router_probs.mean(dim=0)  # [E]
                    
                    # Balance loss: minimize variance (encourage uniform distribution)
                    target_prob = 1.0 / E
                    bal_loss = ((avg_router_probs - target_prob) ** 2).sum() * args.weight_bal
            
            loss = kd_loss + cov_loss + div_loss + bal_loss

            optimizer.zero_grad()
            accelerator.backward(loss)
            # Clip gradients for all trainable parameters (adapter + MoE)
            all_train_params = list(adapter_model.parameters()) + list(moe_head.parameters())
            all_train_params = [p for p in all_train_params if p.requires_grad]
            accelerator.clip_grad_norm_(all_train_params, max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

            # ========== Enhanced Monitoring (every 100 steps) ==========
            if accelerator.is_local_main_process and global_step % 100 == 0:
                with torch.no_grad():
                    # 1) Teacher entropy monitoring (should be 2-5 for stability)
                    H_teacher_avg = H_teacher
                    
                    # 2) E0 error rate (should decrease over training)
                    e0_preds_all = torch.argmax(logits_e0, dim=-1)  # [B, T]
                    e0_errors = ((e0_preds_all != teacher_top1) & (loss_mask > 0)).float()
                    e0_err_rate_monitored = e0_errors.sum().item() / (loss_mask.sum().item() + 1e-8)
                    
                    # 3) E1 error rate (on positions where E1 is used)
                    e1_err_rate_monitored = 0.0
                    if E >= 2 and expert_logits_topk.size(2) >= 2:
                        logits_e1_mon = expert_logits_topk[:, :, 1, :].float()
                        e1_preds_all = torch.argmax(logits_e1_mon, dim=-1)  # [B, T]
                        e1_errors = ((e1_preds_all != teacher_top1) & (loss_mask > 0)).float()
                        e1_err_rate_monitored = e1_errors.sum().item() / (loss_mask.sum().item() + 1e-8)
                    
                    # 🎯 NEW: E1 Rescue Efficiency (核心指标：E1在E0错误时的救场成功率)
                    e1_rescue_efficiency = 0.0
                    if E >= 2 and expert_logits_topk.size(2) >= 2:
                        pred_e0 = torch.argmax(logits_e0, dim=-1)  # [B, T]
                        pred_e1 = torch.argmax(expert_logits_topk[:, :, 1, :], dim=-1)  # [B, T]
                        
                        # E0 错了吗？
                        e0_wrong_mask = (pred_e0 != teacher_top1) & (loss_mask > 0)
                        num_e0_wrong = e0_wrong_mask.sum().float() + 1e-8
                        
                        # 在 E0 错的时候，E1 对了吗？
                        e1_rescue_mask = e0_wrong_mask & (pred_e1 == teacher_top1)
                        num_e1_rescue = e1_rescue_mask.sum().float()
                        
                        # E1 救场成功率 (越高越好，目标>40%)
                        e1_rescue_efficiency = (num_e1_rescue / num_e0_wrong).item()
                    
                    # 4) Router entropy (should be ~log(E) for uniform, ~2.08 for E=8)
                    valid_router_probs = router_probs[loss_mask > 0]  # [M, E]
                    router_entropy = -(valid_router_probs * torch.log(valid_router_probs + 1e-9)).sum(dim=-1).mean().item()
                    router_entropy_max = torch.log(torch.tensor(E, dtype=torch.float32)).item()
                    
                    # 5) Expert load distribution
                    expert_usage = torch.zeros(E, device=device)
                    for b in range(B):
                        for t in range(T):
                            if loss_mask[b, t] > 0:
                                e0_idx = topk_indices[b, t, 0].item()
                                expert_usage[e0_idx] += 1
                    expert_usage = expert_usage / (expert_usage.sum() + 1e-8)
                    max_expert_load = expert_usage.max().item()
                    
                print(
                    f"[Metrics@{global_step}] H_teacher={H_teacher_avg:.3f} | H_router={router_entropy:.3f}/{router_entropy_max:.2f} | "
                    f"E0_err={e0_err_rate_monitored:.4f} E1_err={e1_err_rate_monitored:.4f} | "
                    f"E1_Rescue_Eff={e1_rescue_efficiency:.2%} | "
                    f"max_load={max_expert_load:.3f} | cov_w={weight_cov_effective:.3f}"
                )

            if accelerator.is_local_main_process and global_step == 1:
                print(
                    f"[Metrics] H_teacher={H_teacher:.3f} | "
                    f"KD_loss={kd_loss.item():.4f} (e0={kd_e0.item():.4f} + e1_base={kd_e1_base.item():.4f} + e1_rescue={kd_e1_rescue.item():.4f}) | "
                    f"E0_err_rate={e0_err_rate:.4f} | "
                    f"cos_sim={cosine_mean:.4f}"
                )

            if accelerator.is_local_main_process and global_step % args.log_interval == 0:
                # Compute router entropy (measure of exploration)
                valid_router_probs = router_probs[loss_mask > 0]  # [M, E]
                router_entropy = -(valid_router_probs * torch.log(valid_router_probs + 1e-9)).sum(dim=-1).mean().item()
                
                if 'pbar' in locals():
                    pbar.set_postfix(
                        {
                            "loss": f"{loss.item():.4f}",
                            "kd": f"{kd_loss.item():.4f}",
                            "cov": f"{cov_loss.item():.4f}(w={weight_cov_effective:.2f})",
                            "div": f"{div_loss.item():.4f}",
                            "bal": f"{bal_loss.item():.4f}",
                            "e0_err": f"{e0_err_rate:.4f}",
                            "rH": f"{router_entropy:.2f}",
                        }
                    )
                print(
                    f"[Phase0-Train][step {global_step}] | "
                    f"loss={loss.item():.4f} | "
                    f"kd_e0={kd_e0.item():.4f} kd_e1_base={kd_e1_base.item():.4f} kd_e1_rescue={kd_e1_rescue.item():.4f} | "
                    f"cov={cov_loss.item():.4f}(w={weight_cov_effective:.3f}) div={div_loss.item():.4f} bal={bal_loss.item():.4f} | "
                    f"H_teacher={H_teacher:.3f} E0_err={e0_err_rate:.4f} RouterH={router_entropy:.3f}"
                )
            
            # Log stage transitions and save checkpoints at key milestones
            if global_step == 500 and accelerator.is_local_main_process:
                print(f"[Phase0-Train][step {global_step}] ✓ Stage 1 complete: E0/E1 KD established")
                # Save checkpoint at stage 1 completion
                ckpt_path = os.path.join(args.outdir, f"phase0_moe_step{global_step}.pt")
                moe_head_to_save = moe_head.module if hasattr(moe_head, "module") else moe_head
                torch.save(
                    {
                        "moe_head": moe_head_to_save.state_dict(),
                        "hidden_size": hidden_size,
                        "vocab_size": vocab_size,
                        "num_experts": args.num_experts,
                        "top_k": args.top_k,
                        "kd_temperature": args.kd_temperature,
                        "global_step": global_step,
                        "expert_intermediate_size": args.moe_inter_dim,
                    },
                    ckpt_path,
                )
                print(f"[Phase0-Train] Saved checkpoint to {ckpt_path}")
            
            if global_step == 5000 and accelerator.is_local_main_process:
                print(f"[Phase0-Train][step {global_step}] → Stage 3: Coverage ramp begins (0.1→0.3 over 10k steps)")
                # Save checkpoint at stage 3 start
                ckpt_path = os.path.join(args.outdir, f"phase0_moe_step{global_step}.pt")
                moe_head_to_save = moe_head.module if hasattr(moe_head, "module") else moe_head
                torch.save(
                    {
                        "moe_head": moe_head_to_save.state_dict(),
                        "hidden_size": hidden_size,
                        "vocab_size": vocab_size,
                        "num_experts": args.num_experts,
                        "top_k": args.top_k,
                        "kd_temperature": args.kd_temperature,
                        "global_step": global_step,
                        "expert_intermediate_size": args.moe_inter_dim,
                    },
                    ckpt_path,
                )
                print(f"[Phase0-Train] Saved checkpoint to {ckpt_path}")
            
            if global_step == 15000 and accelerator.is_local_main_process:
                print(f"[Phase0-Train][step {global_step}] ✓ Coverage ramp complete (weight=0.3)")
                # Save checkpoint at coverage ramp completion
                ckpt_path = os.path.join(args.outdir, f"phase0_moe_step{global_step}.pt")
                moe_head_to_save = moe_head.module if hasattr(moe_head, "module") else moe_head
                torch.save(
                    {
                        "moe_head": moe_head_to_save.state_dict(),
                        "hidden_size": hidden_size,
                        "vocab_size": vocab_size,
                        "num_experts": args.num_experts,
                        "top_k": args.top_k,
                        "kd_temperature": args.kd_temperature,
                        "global_step": global_step,
                        "expert_intermediate_size": args.moe_inter_dim,
                    },
                    ckpt_path,
                )
                print(f"[Phase0-Train] Saved checkpoint to {ckpt_path}")
            
            # Regular checkpoint saving every save_interval steps
            if global_step % args.save_interval == 0 and accelerator.is_local_main_process:
                ckpt_path = os.path.join(args.outdir, f"phase0_moe_step{global_step}.pt")
                moe_head_to_save = moe_head.module if hasattr(moe_head, "module") else moe_head
                torch.save(
                    {
                        "moe_head": moe_head_to_save.state_dict(),
                        "hidden_size": hidden_size,
                        "vocab_size": vocab_size,
                        "num_experts": args.num_experts,
                        "top_k": args.top_k,
                        "kd_temperature": args.kd_temperature,
                        "global_step": global_step,
                        "expert_intermediate_size": args.moe_inter_dim,
                    },
                    ckpt_path,
                )
                print(f"[Phase0-Train] Saved regular checkpoint to {ckpt_path}")

        # Aggregate loss across processes for logging
        avg_loss = epoch_loss / max(num_batches, 1)
        avg_loss_tensor = torch.tensor(avg_loss, device=device)
        avg_loss_tensor = accelerator.gather(avg_loss_tensor).mean()
        if accelerator.is_local_main_process:
            print(f"[Phase0-Train] Epoch {epoch} | loss={avg_loss_tensor.item():.4f}")

            ckpt_path = os.path.join(args.outdir, f"phase0_moe_epoch{epoch}.pt")
            # Handle potential DistributedDataParallel wrapper when saving
            moe_head_to_save = moe_head.module if hasattr(moe_head, "module") else moe_head
            torch.save(
                {
                    "moe_head": moe_head_to_save.state_dict(),
                    "hidden_size": hidden_size,
                    "vocab_size": vocab_size,
                    "num_experts": args.num_experts,
                    "top_k": args.top_k,
                    "kd_temperature": args.kd_temperature,
                    "expert_intermediate_size": args.moe_inter_dim,  # Save for inference compatibility
                },
                ckpt_path,
            )
            print(f"[Phase0-Train] Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase-0 training for L2+MHA+MoE head (original Kangaroo adapter)")
    parser.add_argument("--basepath", type=str, required=True, help="Base model path (Vicuna, etc.)")
    parser.add_argument(
        "--adapterpath",
        type=str,
        required=True,
        help="Path to trained Kangaroo adapter (contains config.json and pytorch_model.bin)",
    )
    parser.add_argument(
        "--tmpdir",
        type=str,
        required=True,
        help="Directory containing cached .ckpt files with hidden_state, hidden_state_layerX, loss_mask, input_ids",
    )
    parser.add_argument("--outdir", type=str, default="./phase0_moe_out")
    parser.add_argument("--exit_layer", type=int, default=2)
    parser.add_argument("--max_len", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_gpus", type=int, default=1, help="Number of GPUs to use (DataParallel), default 1")

    parser.add_argument("--num_experts", type=int, default=8)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--moe_inter_dim", type=int, default=1024, help="Expert intermediate dimension (default 1024, much smaller than 4*4096=16384)")

    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for MoE head (default 1e-4)")
    parser.add_argument("--adapter_lr", type=float, default=1e-5, help="Learning rate for adapter (default 1e-5, 1/10 of MoE LR to prevent forgetting)")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--kd_temperature", type=float, default=1.7)
    parser.add_argument("--weight_kd", type=float, default=1.0, help="Weight for E0 KD loss (default 1.0)")
    parser.add_argument("--weight_kd_e1_base", type=float, default=0.2, help="E1 base KD weight at all positions to prevent forgetting (default 0.2)")
    parser.add_argument("--weight_kd_e1_rescue", type=float, default=3.0, help="E1 rescue KD weight at E0 error positions for complementary correction (default 3.0)")
    parser.add_argument("--weight_cov", type=float, default=0.3, help="Coverage loss weight (default 0.3, stronger than before to maximize E0+E1 union coverage)")
    parser.add_argument("--weight_div", type=float, default=0.01, help="Diversity loss weight (default 0.01, reduced since coverage already encourages differentiation)")
    parser.add_argument("--weight_bal", type=float, default=0.01, help="Router load balance loss weight")
    parser.add_argument("--cov_topk", type=int, default=8)
    parser.add_argument("--log_interval", type=int, default=1000)
    parser.add_argument("--save_interval", type=int, default=2000, help="Save checkpoint every N steps (default 2000)")

    args = parser.parse_args()
    train_phase0(args)
