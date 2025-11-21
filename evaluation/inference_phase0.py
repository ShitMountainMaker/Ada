"""Phase-0 MoE Inference with Recall@K Evaluation (L2+MHA+MoE)

Usage (aligned with original Kangaroo inference format):
python inference_phase0.py \
    --model-path lmsys/vicuna-7b-v1.5 \
    --adapter-path path/to/trained/adapter \
    --model-id phase0-vicuna-7b \
    --phase0-ckpt path/to/phase0_moe_epochX.pt \
    --question-file data/question.jsonl \
    --exitlayer 2 \
    --dtype float16

Output:
    - Answer files: data/{bench_name}/{model_id}/0.jsonl, 1.jsonl, 2.jsonl
    - Recall@K stats printed to console after each run
"""
import argparse
import os
import sys
import torch
from types import SimpleNamespace

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer
from evaluation.eval import run_eval, reorg_answer_file
from kangaroo.kangaroo_model import KangarooModel

# Global stats for Recall@K (accumulated across all samples)
global_recall_stats = {
    "hits_k": [],
    "hits_1": [],
    "distinct_ratios": [],
    "e0_correct": [],      # E0 (router top-1) 猜对
    "e1_rescue": [],       # E0 错 + E1 (router top-2) 对
    "other_rescue": [],    # E0/E1 都错，其他 expert 救场
    "total_accepted": [],  # 总接受步数 (R@K)
}


def phase0_forward(inputs, model, tokenizer, max_new_tokens, do_sample=False, max_length=2048, 
                   EARLY_STOP_LAYER=2, **kwargs):
    """
    Phase-0 forward function (compatible with original Kangaroo eval framework).
    Uses original Kangaroo adapter (L2 + MHA) plus MoEHead on top to form
    an L2+MHA+MoE drafter for single-step Recall@K evaluation.
    
    Args:
        inputs: tokenizer output with input_ids and attention_mask
        model: KangarooModel with Phase-0 MoE head loaded
        tokenizer: HF tokenizer
        max_new_tokens: max tokens to generate
        EARLY_STOP_LAYER: MoE insertion layer (default 2 for Vicuna-7B)
    
    Returns:
        output_ids: list of generated token ids (same format as kangaroo_forward)
        new_token: number of new tokens generated
        idx: inference steps (for compatibility)
        accept_length_list: list of recall stats per token (Phase-0 specific)
    """
    context_tokens = inputs.input_ids
    device = context_tokens.device
    token_eos = tokenizer.eos_token_id
    batch_size, context_length = context_tokens.shape
    
    # Debug: track token count for first 3 tokens across all samples
    if not hasattr(phase0_forward, 'debug_token_count'):
        phase0_forward.debug_token_count = 0
    
    # Output buffer
    global_tokens = torch.ones((batch_size, max_length), dtype=torch.long, device=device) * token_eos
    global_tokens[:, :context_length] = context_tokens

    # Recall@K stats per step
    accept_length_list = []  # 1 if hit, 0 if miss (binary for Phase-0)

    start_index = context_length
    max_infer_steps = min(max_length, start_index + max_new_tokens)

    with torch.no_grad():
        # Init: full teacher forward for KV-cache
        outputs = model.base_model(context_tokens, output_hidden_states=True)
        model.base_model.past_key_values = list(outputs.past_key_values)

        # Initialize adapter KV-cache using early layer hidden
        hidden_state_early = outputs.hidden_states[EARLY_STOP_LAYER]  # [B, T_ctx, H]
        adapter_out, adapter_past_key_values = model.adapter_model.forward_early_stop(
            inputs_embeds=hidden_state_early,
            attention_mask=None,
            use_cache=True,
        )  # [B, T_ctx, H], cache

        # Generate first token from teacher (no MoE stats for this step)
        teacher_logits = outputs.logits[:, -1, :]
        global_tokens[:, start_index] = torch.argmax(teacher_logits, dim=-1)
        start_index += 1

        # Autoregressive generation
        while start_index < max_infer_steps - 1:
            # Get last accepted token
            last_token = global_tokens[:, start_index - 1 : start_index]

            # Teacher forward (1 token, incremental with KV-cache)
            teacher_out = model.base_model(
                last_token,
                past_key_values=model.base_model.past_key_values,
                output_hidden_states=True,
                use_cache=True,
            )
            model.base_model.past_key_values = list(teacher_out.past_key_values)
            teacher_logits = teacher_out.logits[:, -1, :]  # [B, V]
            teacher_top1 = torch.argmax(teacher_logits, dim=-1)  # [B]

            # Early layer hidden for current token
            h_early_new = teacher_out.hidden_states[EARLY_STOP_LAYER]  # [B, 1, H]

            # Adapter forward (incremental, using KV-cache)
            adapter_out_new, adapter_past_key_values = model.adapter_model.forward_early_stop(
                inputs_embeds=h_early_new,
                attention_mask=None,
                past_key_values=adapter_past_key_values,
                use_cache=True,
            )  # [B, 1, H]

            # MoE head on adapter output (last token)
            expert_logits, router_probs = model.moe_head(adapter_out_new)  # [B, 1, E, V], [B, 1, E]
            B, _, E, V = expert_logits.shape
            expert_logits_last = expert_logits[:, -1, :, :]  # [B, E, V]
            router_probs_last = router_probs[:, -1, :]       # [B, E]

            # Per-expert top-1 tokens
            draft_tokens_k = torch.argmax(expert_logits_last, dim=-1)  # [B, E]

            # Union over experts for Recall@K (K = num_experts)
            S_K = []
            for b in range(B):
                S_K.append(torch.unique(draft_tokens_k[b]))
            # For current implementation batch_size is typically 1
            S_K_tokens = S_K[0]

            teacher_top1_token = teacher_top1[0].item()
            hit_k = (S_K_tokens == teacher_top1_token).any().item()
            
            # ✅ E0/E1 归因统计（新增，复杂度 O(E)）
            # 找到每个 unique token 对应的 router 最高概率的 expert
            unique_candidates = torch.unique(draft_tokens_k[0])  # [K_unique]
            expert_for_candidate = []
            for cand in unique_candidates:
                mask = (draft_tokens_k[0] == cand)
                expert_probs = router_probs_last[0].clone()
                expert_probs[~mask] = -float('inf')
                best_expert_idx = torch.argmax(expert_probs).item()
                expert_for_candidate.append(best_expert_idx)
            
            # Router 的 top-2 experts（E0/E1）
            top2_experts = torch.topk(router_probs_last[0], k=min(2, len(router_probs_last[0])), dim=-1).indices
            e0_idx = top2_experts[0].item()
            e1_idx = top2_experts[1].item() if len(top2_experts) > 1 else -1
            
            e0_token = draft_tokens_k[0, e0_idx].item()
            e1_token = draft_tokens_k[0, e1_idx].item() if e1_idx >= 0 else -1
            
            # Debug output for first 3 tokens globally
            if phase0_forward.debug_token_count < 3:
                print(f"\n{'='*70}", flush=True)
                print(f"🔍 Debug Token {phase0_forward.debug_token_count + 1}", flush=True)
                print(f"{'='*70}", flush=True)
                print(f"Teacher token: {tokenizer.decode([teacher_top1_token])} (id={teacher_top1_token})", flush=True)
                print(f"E0 (router top-1, expert {e0_idx}): {tokenizer.decode([e0_token])} (id={e0_token})", flush=True)
                print(f"E1 (router top-2, expert {e1_idx}): {tokenizer.decode([e1_token])} (id={e1_token})", flush=True)
                print(f"Router probs (top-2): E{e0_idx}={router_probs_last[0][e0_idx]:.3f}, E{e1_idx}={router_probs_last[0][e1_idx]:.3f}", flush=True)
                print(f"All candidates: {[tokenizer.decode([t.item()]) for t in unique_candidates]}", flush=True)
            
            # 判定谁猜中了（如果有人猜中）
            if hit_k:
                hit_idx = (unique_candidates == teacher_top1_token).nonzero(as_tuple=True)[0][0].item()
                hit_expert = expert_for_candidate[hit_idx]
                
                if hit_expert == e0_idx:
                    if phase0_forward.debug_token_count < 3:
                        print(f"✅ Result: E0 Correct (E{e0_idx} predicted correctly)", flush=True)
                        print(f"{'='*70}\n", flush=True)
                    global_recall_stats["e0_correct"].append(1.0)
                    global_recall_stats["e1_rescue"].append(0.0)
                    global_recall_stats["other_rescue"].append(0.0)
                elif hit_expert == e1_idx:
                    if e0_token != teacher_top1_token:  # E0 错 + E1 对
                        if phase0_forward.debug_token_count < 3:
                            print(f"✅ Result: E1 Rescue! (E{e0_idx} wrong, E{e1_idx} correct)", flush=True)
                            print(f"{'='*70}\n", flush=True)
                        global_recall_stats["e0_correct"].append(0.0)
                        global_recall_stats["e1_rescue"].append(1.0)
                        global_recall_stats["other_rescue"].append(0.0)
                    else:  # E0/E1 都对，功劳归 E0
                        if phase0_forward.debug_token_count < 3:
                            print(f"✅ Result: E0 Correct (E1 also correct)", flush=True)
                            print(f"{'='*70}\n", flush=True)
                        global_recall_stats["e0_correct"].append(1.0)
                        global_recall_stats["e1_rescue"].append(0.0)
                        global_recall_stats["other_rescue"].append(0.0)
                else:  # 其他 expert 救场
                    if phase0_forward.debug_token_count < 3:
                        print(f"✅ Result: Other Rescue (Expert {hit_expert} correct)", flush=True)
                        print(f"{'='*70}\n", flush=True)
                    global_recall_stats["e0_correct"].append(0.0)
                    global_recall_stats["e1_rescue"].append(0.0)
                    global_recall_stats["other_rescue"].append(1.0)
                
                global_recall_stats["total_accepted"].append(1.0)
            else:
                if phase0_forward.debug_token_count < 3:
                    print(f"❌ Result: MISS (no expert predicted correctly)", flush=True)
                    print(f"{'='*70}\n", flush=True)
                # 全错
                global_recall_stats["e0_correct"].append(0.0)
                global_recall_stats["e1_rescue"].append(0.0)
                global_recall_stats["other_rescue"].append(0.0)
                global_recall_stats["total_accepted"].append(0.0)
            
            phase0_forward.debug_token_count += 1
            
            # 原有的 R@1 统计（保持兼容）
            hit_1 = (e0_token == teacher_top1_token)

            # Record stats
            accept_length_list.append(1 if hit_k else 0)
            global_recall_stats["hits_k"].append(1.0 if hit_k else 0.0)
            global_recall_stats["hits_1"].append(1.0 if hit_1 else 0.0)
            if S_K_tokens.numel() > 0:
                global_recall_stats["distinct_ratios"].append(
                    float(S_K_tokens.numel()) / float(draft_tokens_k.size(1))
                )

            # Accept teacher token (greedy decoding)
            global_tokens[:, start_index] = teacher_top1
            start_index += 1

            # Stop if EOS
            if teacher_top1_token == token_eos:
                break

    output_ids = [global_tokens[0, :start_index].tolist()]
    new_token = start_index - context_length
    idx = len(accept_length_list)

    return output_ids, new_token, idx, accept_length_list


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase-0 MoE Inference with Recall@K")
    parser.add_argument("--model-path", type=str, required=True, help="Base model path")
    parser.add_argument("--adapter-path", type=str, required=True, help="Path to trained Kangaroo adapter")
    parser.add_argument("--model-id", type=str, required=True, help="Model identifier for output files")
    parser.add_argument("--phase0-ckpt", type=str, required=True, help="Path to Phase-0 MoE checkpoint (phase0_moe_*.pt)")
    parser.add_argument("--question-file", type=str, default="data/question.jsonl", help="Question file path")
    parser.add_argument("--bench-name", type=str, default="mt_bench", help="Benchmark name")
    parser.add_argument("--output-dir", type=str, default=None, help="Custom output directory (overrides default data/{bench_name}/{model_id}/)")
    parser.add_argument("--question-begin", type=int, help="Start question index (debug)")
    parser.add_argument("--question-end", type=int, help="End question index (debug)")
    parser.add_argument("--answer-file", type=str, help="Output answer file (optional)")
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="Max tokens to generate")
    parser.add_argument("--num-choices", type=int, default=1, help="Number of generation runs per question")
    parser.add_argument("--num-gpus-per-model", type=int, default=1)
    parser.add_argument("--num-gpus-total", type=int, default=1)
    parser.add_argument("--exitlayer", type=int, default=2, help="MoE insertion layer (L2 for L2+MHA+MoE)")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    args = parser.parse_args()
    
    # Question file
    question_file = args.question_file
    
    # Load model
    print(f"[Phase0-Eval] Loading base model: {args.model_path}")
    print(f"[Phase0-Eval] Loading Phase-0 checkpoint: {args.phase0_ckpt}")
    
    if not os.path.exists(args.phase0_ckpt):
        raise FileNotFoundError(f"Phase-0 checkpoint not found: {args.phase0_ckpt}")
    
    model_args = SimpleNamespace(dtype=args.dtype)
    # No need to specify expert_intermediate_size - it will be auto-detected from checkpoint
    model = KangarooModel(
        args.model_path, 
        args.adapter_path, 
        model_args, 
        EARLY_STOP_LAYER=args.exitlayer,
        # expert_intermediate_size not specified - auto-detect from checkpoint
    )
    
    # Load checkpoint (will auto-initialize MoE with correct size)
    model.load_phase0_checkpoint(args.phase0_ckpt)
    model.eval()
    
    # Verify evaluation settings
    print(f"[Phase0-Eval] Evaluation settings:")
    print(f"  - model.training: {model.training}")
    print(f"  - num_experts: {model.moe_head.num_experts}")
    print(f"  - top_k (MoEHead): {model.moe_head.top_k}")
    print(f"  - expert_intermediate_size: {model.moe_head.expert_intermediate_size}")
    print(f"  - exit_layer: {args.exitlayer}")
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    do_sample = False
    
    # Answer file setup: use custom output-dir if provided, otherwise default
    assert not args.answer_file
    if args.output_dir:
        output_base_dir = args.output_dir
    else:
        output_base_dir = f"data/{args.bench_name}/{args.model_id}"
    os.makedirs(output_base_dir, exist_ok=True)
    print(f"[Phase0-Eval] Output directory: {output_base_dir}")
    
    # Run evaluation (single run only)
    answer_file = os.path.join(output_base_dir, "answer.jsonl")
    print(f"[Phase0-Eval] Output to {answer_file}")
    
    # Reset global stats
    global_recall_stats["hits_k"].clear()
    global_recall_stats["hits_1"].clear()
    global_recall_stats["distinct_ratios"].clear()
    global_recall_stats["e0_correct"].clear()
    global_recall_stats["e1_rescue"].clear()
    global_recall_stats["other_rescue"].clear()
    global_recall_stats["total_accepted"].clear()
    
    run_eval(
        model=model,
        tokenizer=tokenizer,
        forward_func=phase0_forward,
        model_id=args.model_id,
        question_file=question_file,
        question_begin=args.question_begin,
        question_end=args.question_end,
        answer_file=answer_file,
        max_new_tokens=args.max_new_tokens,
        num_choices=args.num_choices,
        num_gpus_per_model=args.num_gpus_per_model,
        num_gpus_total=args.num_gpus_total,
        do_sample=do_sample,
        EARLY_STOP_LAYER=args.exitlayer,
    )
    
    reorg_answer_file(answer_file)
    
    # Print Recall@K stats
    if len(global_recall_stats["hits_k"]) > 0:
        recall_k = sum(global_recall_stats["hits_k"]) / len(global_recall_stats["hits_k"])
        recall_1 = sum(global_recall_stats["hits_1"]) / len(global_recall_stats["hits_1"])
        distinct = sum(global_recall_stats["distinct_ratios"]) / len(global_recall_stats["distinct_ratios"])
        
        # E0/E1 补位统计
        total_steps = len(global_recall_stats["total_accepted"])
        accepted_steps = sum(global_recall_stats["total_accepted"])
        e0_correct = sum(global_recall_stats["e0_correct"])
        e1_rescue = sum(global_recall_stats["e1_rescue"])
        other_rescue = sum(global_recall_stats["other_rescue"])
        
        print(f"\n{'='*70}")
        print(f"[Phase0-Eval] Final Results")
        print(f"{'='*70}")
        print(f"Recall@K:       {recall_k*100:.2f}%  (union 命中率)")
        print(f"Recall@1 (E0):  {recall_1*100:.2f}%  (router top-1 命中率)")
        print(f"Distinct:       {distinct:.3f}")
        print(f"\n📊 E0/E1 Contribution Breakdown:")
        print(f"  Total Steps:       {total_steps}")
        print(f"  Accepted:          {int(accepted_steps)} ({accepted_steps/total_steps*100:.2f}%)")
        print(f"    ├─ E0 Correct:   {int(e0_correct)} ({e0_correct/total_steps*100:.2f}%)")
        print(f"    ├─ E1 Rescue:    {int(e1_rescue)} ({e1_rescue/total_steps*100:.2f}%)")
        print(f"    └─ Other Rescue: {int(other_rescue)} ({other_rescue/total_steps*100:.2f}%)")
        
        if accepted_steps > 0:
            e1_contribution = e1_rescue / accepted_steps
            print(f"\n✅ E1 Contribution: {e1_contribution*100:.2f}% of accepted steps")
        print(f"{'='*70}\n")
    
    print(f"[Phase0-Eval] Evaluation complete. Check output at {output_base_dir}/")
