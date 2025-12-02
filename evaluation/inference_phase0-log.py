"""L2 Adapter Top-K Recall@K Evaluation (no MoE, Kangaroo-style)

Usage (aligned with original Kangaroo inference format):
python inference_l2_recall.py \
    --model-path lmsys/vicuna-7b-v1.5 \
    --adapter-path path/to/trained/adapter \
    --model-id l2-topk-vicuna-7b \
    --question-file data/question.jsonl \
    --exitlayer 2 \
    --dtype float16 \
    --top-k 3

Output:
    - Answer file: data/{bench_name}/{model_id}/answer.jsonl
      （内容还是 teacher 的正常回答，用于 MT-Bench 那套 eval）
    - Token-level日志: logs/l2_tokens.jsonl
      每行一条：
        {
          "sample_id": ...,
          "step_idx": ...,
          "teacher": int,
          "l2_t1": int,
          "l2_topk": [int, ...],
          "H_teacher": float,
          "margin_teacher": float,
          "H_l2": float,
          "margin_l2": float
        }
    - 控制台打印 L2 top-k 的 Recall@K / Recall@1
"""
import argparse
import os
import sys
import torch
import json
from types import SimpleNamespace

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer
from evaluation.eval import run_eval, reorg_answer_file
from kangaroo.kangaroo_model import KangarooModel

# Global stats for Recall@K (accumulated across all samples)
global_recall_stats = {
    "hits_k": [],  # teacher token ∈ L2 top-k ?
    "hits_1": [],  # teacher token == L2 top-1 ?
}


def l2_recall_forward(
    inputs,
    model,
    tokenizer,
    max_new_tokens,
    do_sample=False,
    max_length=2048,
    EARLY_STOP_LAYER=2,
    sample_id=None,
    TOP_K=3,
    **kwargs,
):
    """
    Forward function for L2 adapter + head top-k Recall@K evaluation.

    和原 Kangaroo 框架兼容：
      - 真正生成的 token 仍然是 teacher greedy（base_model）
      - L2 只用来做 top-k oracle + logging，不参与采样
    """
    context_tokens = inputs.input_ids
    device = context_tokens.device
    token_eos = tokenizer.eos_token_id
    batch_size, context_length = context_tokens.shape

    # Output buffer（还是要给 run_eval 一个完整答案）
    global_tokens = torch.ones(
        (batch_size, max_length), dtype=torch.long, device=device
    ) * token_eos
    global_tokens[:, :context_length] = context_tokens

    # 每个 step 的 0/1 命中记录（只是为了兼容 run_eval 的返回格式）
    accept_length_list = []

    start_index = context_length
    max_infer_steps = min(max_length, start_index + max_new_tokens)

    with torch.no_grad():
        # 1) 先跑一遍完整 teacher，用来初始化 KV-cache + L2 adapter KV
        outputs = model.base_model(context_tokens, output_hidden_states=True)
        model.base_model.past_key_values = list(outputs.past_key_values)

        # L2 hidden
        hidden_state_early = outputs.hidden_states[EARLY_STOP_LAYER]  # [B, T_ctx, H]

        # 用 L2 hidden 初始化 adapter 的 KV-cache
        adapter_out, adapter_past_key_values = model.adapter_model.forward_early_stop(
            inputs_embeds=hidden_state_early,
            attention_mask=None,
            use_cache=True,
        )  # [B, T_ctx, H], cache

        # Teacher 先生成第一个 token（不做 L2 统计）
        teacher_logits = outputs.logits[:, -1, :]
        teacher_top1 = torch.argmax(teacher_logits, dim=-1)
        global_tokens[:, start_index] = teacher_top1
        start_index += 1

        # 2) 自回归循环：每步 teacher 生成 1 个 token，同时 L2 做一次 top-k oracle
        step_idx = 0
        while start_index < max_infer_steps - 1:
            last_token = global_tokens[:, start_index - 1 : start_index]

            # --- Teacher 前向（增量，带 KV） ---
            teacher_out = model.base_model(
                last_token,
                past_key_values=model.base_model.past_key_values,
                output_hidden_states=True,
                use_cache=True,
            )
            model.base_model.past_key_values = list(teacher_out.past_key_values)

            teacher_logits = teacher_out.logits[:, -1, :]  # [B, V]
            teacher_top1 = torch.argmax(teacher_logits, dim=-1)  # [B]

            # Teacher 难度指标（可选）
            logits_teacher = teacher_logits[0].float()  # [V]
            probs_teacher = torch.softmax(logits_teacher, dim=-1)
            H_teacher = float(
                (-(probs_teacher * torch.log(probs_teacher + 1e-9)).sum()).item()
            )
            top2_vals, _ = torch.topk(logits_teacher, k=2)
            margin_teacher = float((top2_vals[0] - top2_vals[1]).item())

            teacher_top1_token = int(teacher_top1[0].item())

            # --- L2 hidden（EARLY_STOP_LAYER） ---
            h_early_new = teacher_out.hidden_states[EARLY_STOP_LAYER]  # [B, 1, H]

            # Adapter 增量前向（带 KV）
            adapter_out_new, adapter_past_key_values = model.adapter_model.forward_early_stop(
                inputs_embeds=h_early_new,
                attention_mask=None,
                past_key_values=adapter_past_key_values,
                use_cache=True,
            )  # [B, 1, H]

            # L2 logits（用 shared lm_head）
            l2_logits = model.head_model(adapter_out_new)  # [B, 1, V]
            l2_logits_last = l2_logits[:, -1, :]           # [B, V]

            # L2 分布难度
            logits_l2 = l2_logits_last[0].float()          # [V]
            probs_l2 = torch.softmax(logits_l2, dim=-1)
            H_l2 = float(
                (-(probs_l2 * torch.log(probs_l2 + 1e-9)).sum()).item()
            )
            top2_vals_l2, _ = torch.topk(logits_l2, k=2)
            margin_l2 = float((top2_vals_l2[0] - top2_vals_l2[1]).item())

            # L2 top-k token 集合
            k = min(TOP_K, logits_l2.size(-1))
            topk_vals, topk_idx = torch.topk(logits_l2, k=k, dim=-1)  # [k]
            l2_top1_token = int(topk_idx[0].item())
            l2_topk_tokens = topk_idx.tolist()

            # Recall 统计
            hit_k = int(teacher_top1_token in l2_topk_tokens)
            hit_1 = int(teacher_top1_token == l2_top1_token)

            accept_length_list.append(hit_k)
            global_recall_stats["hits_k"].append(float(hit_k))
            global_recall_stats["hits_1"].append(float(hit_1))

            # Teacher 真正接受的 token（保持 lossless）
            global_tokens[:, start_index] = teacher_top1
            start_index += 1

            # 写日志（给后面 join Lk / 训练 gate 用）
            if sample_id is not None:
                os.makedirs("logs", exist_ok=True)
                record = {
                    "sample_id": sample_id,
                    "step_idx": step_idx,
                    "teacher": teacher_top1_token,
                    "l2_t1": l2_top1_token,
                    "l2_topk": [int(t) for t in l2_topk_tokens],
                    "H_teacher": H_teacher,
                    "margin_teacher": margin_teacher,
                    "H_l2": H_l2,
                    "margin_l2": margin_l2,
                }
                # 使用追加模式（因为 run_eval 前已清空文件）
                with open("logs/l2_tokens.jsonl", "a") as f:
                    f.write(json.dumps(record) + "\n")

            step_idx += 1

            # 遇到 EOS 提前停
            if teacher_top1_token == token_eos:
                break

    output_ids = [global_tokens[0, :start_index].tolist()]
    new_token = start_index - context_length
    idx = len(accept_length_list)

    return output_ids, new_token, idx, accept_length_list


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="L2 Adapter Top-K Recall@K Evaluation (no MoE)")
    parser.add_argument("--model-path", type=str, required=True, help="Base model path")
    parser.add_argument("--adapter-path", type=str, required=True, help="Path to trained Kangaroo adapter")
    parser.add_argument("--model-id", type=str, required=True, help="Model identifier for output files")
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
    parser.add_argument("--exitlayer", type=int, default=2, help="Early exit layer for L2 adapter (e.g., 2)")
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32"],
        help="Model dtype",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Top-k size for L2 recall@K evaluation (e.g., 3)",
    )
    args = parser.parse_args()

    # Question file
    question_file = args.question_file

    # Load model
    print(f"[L2-Recall] Loading base model: {args.model_path}")
    print(f"[L2-Recall] Using adapter: {args.adapter_path}")

    model_args = SimpleNamespace(dtype=args.dtype)
    model = KangarooModel(
        args.model_path,
        args.adapter_path,
        model_args,
        EARLY_STOP_LAYER=args.exitlayer,
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    do_sample = False

    # Answer file setup: use custom output-dir if provided, otherwise default
    assert not args.answer_file
    if args.output_dir:
        output_base_dir = args.output_dir
    else:
        output_base_dir = f"data/{args.bench_name}/{args.model_id}"
    os.makedirs(output_base_dir, exist_ok=True)
    print(f"[L2-Recall] Output directory: {output_base_dir}")

    answer_file = os.path.join(output_base_dir, "answer.jsonl")
    print(f"[L2-Recall] Answer output to {answer_file}")

    # Reset global stats
    global_recall_stats["hits_k"].clear()
    global_recall_stats["hits_1"].clear()

    # 清空之前的 L2 log 文件
    log_file = "logs/l2_tokens.jsonl"
    os.makedirs("logs", exist_ok=True)
    if os.path.exists(log_file):
        os.remove(log_file)
        print(f"[L2-Recall] Cleared existing log file: {log_file}")

    run_eval(
        model=model,
        tokenizer=tokenizer,
        forward_func=l2_recall_forward,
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
        TOP_K=args.top_k,
    )

    reorg_answer_file(answer_file)

    # Print Recall@K stats
    if len(global_recall_stats["hits_k"]) > 0:
        recall_k = sum(global_recall_stats["hits_k"]) / len(global_recall_stats["hits_k"])
        recall_1 = sum(global_recall_stats["hits_1"]) / len(global_recall_stats["hits_1"])

        print(f"\n{'='*70}")
        print(f"[L2-Recall] Final Results (adapter top-{args.top_k})")
        print(f"{'='*70}")
        print(f"Recall@{args.top_k}:  {recall_k*100:.2f}%  (teacher ∈ L2 top-{args.top_k})")
        print(f"Recall@1:       {recall_1*100:.2f}%  (teacher == L2 top-1)")
        print(f"{'='*70}\n")

    print(f"[L2-Recall] Evaluation complete. Check output at {output_base_dir}/")
    print(f"[L2-Recall] Token logs at {log_file}")
