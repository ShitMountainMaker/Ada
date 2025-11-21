"""Stripe Inference: Parallel Verification of MoE Candidates

Stripe (条带) 推理模式：最简单的 Phase-1 验证逻辑
1. MoE 提出 K 个候选 token (e.g., E0='apple', E1='banana', ...)
2. Teacher 并行验证这 K 个序列（Batch 并行，不用树掩码）
3. 只要有一个对，就算这一步 Speculate 成功
4. 统计 E0/E1 的贡献（E1 救场率）

核心优势：
- 逻辑极简，绝对不会错
- 无需树掩码，直接 Batch 并行
- 完美验证 E1 补位机制是否有效

Usage:
python inference_stripe.py \
    --model-path lmsys/vicuna-7b-v1.5 \
    --adapter-path path/to/adapter \
    --phase0-ckpt path/to/phase0_moe_epochX.pt \
    --question-file data/question.jsonl \
    --output-dir ./stripe_results \
    --exitlayer 2 \
    --dtype float16
"""
import argparse
import os
import sys
import json
import torch
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer
from kangaroo.kangaroo_model import KangarooModel
from tqdm import tqdm


def stripe_forward(model, input_ids, tokenizer, max_new_tokens=512, EARLY_STOP_LAYER=None, debug=False, sample_id=0):
    """
    Stripe 推理：MoE 提案 K 个候选，Teacher 验证真实下一 token
    
    核心逻辑：
    1. 对当前 prefix 跑一次 teacher forward，得到真实的 next_token
    2. MoE 提案 K 个候选（去重后）
    3. 判定 teacher 的 next_token 是否在 MoE 的 union 里
    4. 统计是谁猜中的（E0/E1/其他）
    
    Args:
        debug: 是否打印详细 debug 信息（前 5 步）
        sample_id: 样本 ID（用于 debug 输出）
    
    Returns:
        output_ids: [1, T+N] 生成的完整序列
        stats: 统计信息 {
            "total_steps": 总推理步数,
            "accepted_steps": 接受的步数 (R@K),
            "e0_correct": E0 直接猜对的次数 (R@1),
            "e1_rescue": E0 错但 E1 救场的次数,
            "other_rescue": E0/E1 都错但别的 expert 救场的次数,
            "reject_steps": 所有 expert 都错的次数,
        }
    """
    device = input_ids.device
    token_eos = tokenizer.eos_token_id
    
    # 获取 EARLY_STOP_LAYER（优先级：参数 > model 属性 > 默认值 2）
    if EARLY_STOP_LAYER is None:
        EARLY_STOP_LAYER = getattr(model, "EARLY_STOP_LAYER", 
                                   getattr(model.base_model, "EARLY_STOP_LAYER", 2))
    
    # 统计信息
    stats = {
        "total_steps": 0,
        "accepted_steps": 0,
        "e0_correct": 0,
        "e1_rescue": 0,
        "other_rescue": 0,
        "reject_steps": 0,
    }
    
    curr_ids = input_ids.clone()
    
    with torch.no_grad():
        # 初始化：full forward 获取 KV-cache
        outputs = model.base_model(curr_ids, output_hidden_states=True)
        model.base_model.past_key_values = list(outputs.past_key_values)
        h_early = outputs.hidden_states[EARLY_STOP_LAYER]
        
        # 初始化 adapter KV-cache
        h_adapter, adapter_past_key_values = model.adapter_model.forward_early_stop(
            inputs_embeds=h_early,
            attention_mask=None,
            use_cache=True,
        )
        
        # 生成循环
        for step in range(max_new_tokens):
            stats["total_steps"] += 1
            
            # ================= 1. Teacher 真实下一 token 分布 =================
            # 对当前 prefix 做一次 forward，获取 teacher 的真实预测
            teacher_outputs = model.base_model(curr_ids, output_hidden_states=True)
            teacher_logits = teacher_outputs.logits[:, -1, :]  # [1, V] 最后一个位置的 logits
            true_next_token = torch.argmax(teacher_logits, dim=-1)[0].item()
            
            # 更新 KV-cache（为下一轮准备）
            model.base_model.past_key_values = list(teacher_outputs.past_key_values)
            h_early = teacher_outputs.hidden_states[EARLY_STOP_LAYER]
            
            # 更新 adapter KV-cache
            h_adapter, adapter_past_key_values = model.adapter_model.forward_early_stop(
                inputs_embeds=h_early,
                attention_mask=None,
                use_cache=True,
            )
            
            # ================= 2. MoE 提案 K 个候选 =================
            # MoE forward on last adapter hidden state
            expert_logits, router_probs = model.moe_head(h_adapter[:, -1:, :])  # [1, 1, E, V], [1, 1, E]
            
            # 取最后一个 token 的 logits
            next_token_logits = expert_logits[0, 0, :, :]  # [E, V]
            router_probs_last = router_probs[0, 0, :]      # [E]
            
            # 每个 Expert 的 Top-1 预测
            candidates = torch.argmax(next_token_logits, dim=-1)  # [E]
            
            # 去重 (Deduplication) - Phase-1 的核心优化
            unique_candidates, inverse_indices = torch.unique(candidates, return_inverse=True)
            k = len(unique_candidates)
            
            # 找到每个 unique candidate 对应的 router 最高概率的 expert
            # 用于判断 E0/E1 贡献
            expert_for_candidate = []
            for cand in unique_candidates:
                mask = (candidates == cand)
                expert_probs = router_probs_last.clone()
                expert_probs[~mask] = -float('inf')
                best_expert_idx = torch.argmax(expert_probs).item()
                expert_for_candidate.append(best_expert_idx)
            
            # 找出 Router 的 top-2 experts（用于判断 E0/E1）
            top2_experts = torch.topk(router_probs_last, k=min(2, len(router_probs_last)), dim=-1).indices
            e0_idx = top2_experts[0].item()
            e1_idx = top2_experts[1].item() if len(top2_experts) > 1 else -1
            
            e0_token = candidates[e0_idx].item()
            e1_token = candidates[e1_idx].item() if e1_idx >= 0 else -1
            
            # 🐛 Debug 输出（前 5 步 + 前 3 个样本）
            if debug and step < 5 and sample_id < 3:
                print(f"\n{'='*70}")
                print(f"[DEBUG] Sample #{sample_id} | Step {step}")
                print(f"{'='*70}")
                print(f"Teacher token:     {true_next_token} ({tokenizer.decode([true_next_token])})")
                print(f"Router Top-2:      E{e0_idx} (prob={router_probs_last[e0_idx]:.3f}), E{e1_idx} (prob={router_probs_last[e1_idx]:.3f})")
                print(f"E0 predicts:       {e0_token} ({tokenizer.decode([e0_token])})")
                print(f"E1 predicts:       {e1_token} ({tokenizer.decode([e1_token])})")
                print(f"\nAll experts' predictions:")
                for i in range(len(candidates)):
                    token = candidates[i].item()
                    print(f"  E{i}: {token:5d} ({tokenizer.decode([token]):10s}) | router_prob={router_probs_last[i]:.3f}")
                print(f"\nUnique candidates: {unique_candidates.tolist()}")
                print(f"  → Decoded: {[tokenizer.decode([t]) for t in unique_candidates.tolist()]}")
            
            # ================= 3. 判定：谁猜中了 Teacher =================
            accepted = False
            accepted_token = true_next_token  # 默认用 teacher 结果
            decision = "REJECT"
            counter_name = "reject_steps"
            
            if true_next_token in unique_candidates:
                # 有人猜对了！
                accepted = True
                accepted_token = true_next_token
                stats["accepted_steps"] += 1
                
                # 判断是谁的功劳
                hit_idx = (unique_candidates == true_next_token).nonzero(as_tuple=True)[0][0].item()
                hit_expert = expert_for_candidate[hit_idx]
                
                if hit_expert == e0_idx:
                    stats["e0_correct"] += 1
                    decision = "ACCEPT (E0 correct)"
                    counter_name = "e0_correct"
                elif hit_expert == e1_idx:
                    if e0_token != true_next_token:
                        # E0 猜错，E1 救场
                        stats["e1_rescue"] += 1
                        decision = "ACCEPT (E1 rescue!)"
                        counter_name = "e1_rescue"
                    else:
                        # E0 和 E1 都对（去重后只算一次）
                        stats["e0_correct"] += 1
                        decision = "ACCEPT (E0 correct, E1 also correct)"
                        counter_name = "e0_correct"
                else:
                    # E0/E1 都没对，其他 expert 救场
                    stats["other_rescue"] += 1
                    decision = f"ACCEPT (E{hit_expert} rescue)"
                    counter_name = "other_rescue"
            else:
                # 所有人都猜错了
                stats["reject_steps"] += 1
                decision = "REJECT (all wrong)"
                counter_name = "reject_steps"
            
            # 🐛 Debug 输出（判定结果）
            if debug and step < 5 and sample_id < 3:
                print(f"\n{'─'*70}")
                print(f"✅ Decision: {decision}")
                print(f"   Counter:  stats['{counter_name}'] += 1")
                print(f"   Accepted token: {accepted_token} ({tokenizer.decode([accepted_token])})")
                print(f"{'='*70}\n")
            
            # ================= 4. 更新状态 =================
            # 接受的 token（无论是否 accepted，都要继续生成）
            curr_ids = torch.cat([curr_ids, torch.tensor([[accepted_token]], device=device)], dim=1)
            
            # 终止条件
            if accepted_token == token_eos:
                break
            
            # 🧹 清理中间变量，防止显存累积
            del expert_logits, router_probs, teacher_outputs, teacher_logits
            if step % 50 == 0:  # 每 50 步清理一次显存（避免频繁清理拖慢速度）
                torch.cuda.empty_cache()
    
    return curr_ids, stats


def evaluate_stripe(model, tokenizer, question_file, output_dir, max_new_tokens=512, EARLY_STOP_LAYER=2, debug=False):
    """
    在整个数据集上跑 Stripe 推理，统计 E0/E1 贡献
    
    Args:
        debug: 是否打印前 3 个样本的 debug 信息
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取问题
    questions = []
    with open(question_file, "r") as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))
    
    # 全局统计
    global_stats = {
        "total_steps": 0,
        "accepted_steps": 0,
        "e0_correct": 0,
        "e1_rescue": 0,
        "other_rescue": 0,
        "reject_steps": 0,
    }
    
    results = []
    
    for idx, q in enumerate(tqdm(questions, desc="Stripe Inference")):
        # 构造 prompt（简单模式，直接用问题）
        prompt = q.get("text", q.get("turns", [""])[0])
        inputs = tokenizer(prompt, return_tensors="pt").to(model.base_model.device)
        
        # Stripe 推理（前 3 个样本开启 debug）
        output_ids, stats = stripe_forward(
            model, 
            inputs.input_ids, 
            tokenizer, 
            max_new_tokens=max_new_tokens,
            EARLY_STOP_LAYER=EARLY_STOP_LAYER,
            debug=debug,
            sample_id=idx
        )
        
        # 累积统计
        for key in global_stats:
            global_stats[key] += stats[key]
        
        # 生成的文本
        generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        
        # 保存结果
        results.append({
            "question_id": q.get("question_id", len(results)),
            "prompt": prompt,
            "generated": generated_text,
            "stats": stats,
        })
    
    # 计算比率
    total = global_stats["total_steps"]
    if total > 0:
        acceptance_rate = global_stats["accepted_steps"] / total
        e0_rate = global_stats["e0_correct"] / total
        e1_rescue_rate = global_stats["e1_rescue"] / total
        other_rescue_rate = global_stats["other_rescue"] / total
        reject_rate = global_stats["reject_steps"] / total
    else:
        acceptance_rate = e0_rate = e1_rescue_rate = other_rescue_rate = reject_rate = 0.0
    
    # 打印统计
    print("\n" + "="*60)
    print("📊 Stripe Inference Results")
    print("="*60)
    print(f"Total Steps:        {total}")
    print(f"Accepted Steps:     {global_stats['accepted_steps']} ({acceptance_rate*100:.2f}%) [R@K]")
    print(f"  ├─ E0 Correct:    {global_stats['e0_correct']} ({e0_rate*100:.2f}%) [R@1]")
    print(f"  ├─ E1 Rescue:     {global_stats['e1_rescue']} ({e1_rescue_rate*100:.2f}%) [E0 wrong, E1 saves]")
    print(f"  └─ Other Rescue:  {global_stats['other_rescue']} ({other_rescue_rate*100:.2f}%)")
    print(f"Rejected Steps:     {global_stats['reject_steps']} ({reject_rate*100:.2f}%) [All wrong]")
    print("="*60)
    
    # E1 的实际贡献
    if global_stats["accepted_steps"] > 0:
        e1_contribution = global_stats["e1_rescue"] / global_stats["accepted_steps"]
        print(f"✅ E1 Contribution: {e1_contribution*100:.2f}% of accepted steps")
    else:
        print("⚠️  No accepted steps")
    
    # 保存结果
    output_file = os.path.join(output_dir, "stripe_results.json")
    with open(output_file, "w") as f:
        json.dump({
            "global_stats": global_stats,
            "rates": {
                "acceptance_rate": acceptance_rate,
                "e0_rate": e0_rate,
                "e1_rescue_rate": e1_rescue_rate,
                "other_rescue_rate": other_rescue_rate,
                "reject_rate": reject_rate,
            },
            "results": results,
        }, f, indent=2)
    
    print(f"\n💾 Results saved to {output_file}")
    
    return global_stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stripe Inference: Parallel MoE Verification")
    parser.add_argument("--model-path", type=str, required=True, help="Base model path")
    parser.add_argument("--adapter-path", type=str, required=True, help="Kangaroo adapter path")
    parser.add_argument("--phase0-ckpt", type=str, required=True, help="Phase-0 MoE checkpoint")
    parser.add_argument("--question-file", type=str, default="data/question.jsonl")
    parser.add_argument("--output-dir", type=str, default="./stripe_results")
    parser.add_argument("--exitlayer", type=int, default=2)
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--debug", action="store_true", help="Enable debug output for first 3 samples (first 5 steps each)")
    args = parser.parse_args()
    
    print("🚀 Stripe Inference: Parallel MoE Verification")
    print("="*60)
    print(f"Model:        {args.model_path}")
    print(f"Adapter:      {args.adapter_path}")
    print(f"MoE Ckpt:     {args.phase0_ckpt}")
    print(f"Exit Layer:   {args.exitlayer}")
    print(f"Max Tokens:   {args.max_new_tokens}")
    print("="*60)
    print("⚠️  Performance Note: This is a stateless evaluation (recomputes full prefix each step).")
    print("    Useful for: Acceptance Rate & E1 Contribution analysis (accurate results)")
    print("    NOT for: TPS measurement (will be slow, O(T^2) complexity)")
    print("="*60)
    
    # 加载模型
    print("\n📦 Loading model...")
    model_args = SimpleNamespace(dtype=args.dtype)
    model = KangarooModel(
        args.model_path,
        args.adapter_path,
        model_args,
        EARLY_STOP_LAYER=args.exitlayer,
    )
    model.load_phase0_checkpoint(args.phase0_ckpt)
    model.eval()
    
    print(f"✅ Model loaded:")
    print(f"   - Num Experts:    {model.moe_head.num_experts}")
    print(f"   - Top-K:          {model.moe_head.top_k}")
    print(f"   - Expert InterDim: {model.moe_head.expert_intermediate_size}")
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    
    # 运行评测
    print(f"\n🔍 Running Stripe Inference on {args.question_file}...")
    if args.debug:
        print("🐛 Debug mode enabled: Will print detailed info for first 3 samples (first 5 steps each)")
    
    evaluate_stripe(
        model, 
        tokenizer, 
        args.question_file, 
        args.output_dir, 
        max_new_tokens=args.max_new_tokens,
        EARLY_STOP_LAYER=args.exitlayer,
        debug=args.debug
    )
    
    print("\n✨ Done!")
