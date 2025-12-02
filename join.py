#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Join L2 adapter top-k logs with Lk (deep layer) logs.

假设：
  - L2 日志 (l2_log) 每行类似：
      {
        "sample_id": ...,
        "step_idx": ...,
        "teacher": int,
        "l2_t1": int,
        "l2_topk": [int, ...],   # 至少有 1 个，建议 k>=2/3/4
        "H_teacher": float,
        "margin_teacher": float,
        "H_l2": float,
        "margin_l2": float
      }

  - Lk 日志 (lk_log) 每行类似：
      {
        "sample_id": ...,
        "step_idx": ...,
        "teacher": int,
        "lk": int                # Lk top-1 token
      }
    实际 key 兼容：
      - "lk"
      - f"l{draft_layer}".lower()  # 比如 "l6", "l8" 等

输出：
  - joined_xxx.jsonl，每行一条 joined record：
      {
        "sample_id": ...,
        "step_idx": ...,
        "teacher": int,
        "l2_t1": int,
        "l2_t2": int or null,
        "l2_t3": int or null,
        "l2_t4": int or null,
        "l2_topk": [...],
        "lk_t1": int,
        "draft_layer": int,         # 哪一层的深层 drafter

        "class": "A"/"B"/"C"/"D",   # A: L2@1, B: L2@2 rescue, C: Lk rescue, D: all wrong
        "pos": float,               # 相对位置 (0~1)
        "token_str": str,
        "token_type": str,          # word/number/code/punct/space/other

        "H_teacher": float or null,
        "margin_teacher": float or null,
        "H_l2": float or null,
        "margin_l2": float or null
      }

并在 stdout 打印：
  - L2@1, Lk@1
  - L2@2, L2@1 ∪ Lk@1
  - L2@2 ∪ Lk@1（3 路）
  - 如果有 top3/top4，则顺带打印 L2@3 / L2@4 / L2@3 ∪ Lk@1 / L2@4 ∪ Lk@1
  - ABCD 分类统计
  - pos / token_type / 难度指标分布（为 gate 和深层训练做准备）
"""

import argparse
import json
import re
import string
from collections import defaultdict

import pandas as pd
from transformers import AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Join L2 adapter top-k logs with Lk logs, "
            "compute A/B/C/D stats + fair path comparison metrics, "
            "and save an enriched joined file (覆盖写入)."
        )
    )
    parser.add_argument(
        "--l2-log",
        type=str,
        default="logs/l2_tokens.jsonl",
        help="Path to L2 adapter log file (default: logs/l2_tokens.jsonl)",
    )
    parser.add_argument(
        "--lk-log",
        type=str,
        default="logs/l8_tokens.jsonl",
        help="Path to deep-layer draft log file (e.g., L6/L8/L10). "
             "Default: logs/l8_tokens.jsonl",
    )
    parser.add_argument(
        "--draft-layer",
        type=int,
        default=8,
        help="Deep layer index used as fallback (e.g., 6, 8, 10). "
             "Only used for naming/printing. Default: 8",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="HF tokenizer model path (e.g., vicuna-7b-v1.3)",
    )
    parser.add_argument(
        "--out-path",
        type=str,
        default=None,
        help=(
            "Output joined jsonl path (覆盖写入). "
            "If not set, uses logs/joined_L{draft_layer}.jsonl"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    path_l2 = args.l2_log
    path_lk = args.lk_log
    draft_layer = args.draft_layer
    deep_label = f"L{draft_layer}"
    model_path = args.model_path

    if args.out_path is None:
        out_path = f"logs/joined_{deep_label}.jsonl"
    else:
        out_path = args.out_path

    print("===== Join & Path Comparison Analysis =====")
    print(f"L2 log:          {path_l2}")
    print(f"Deep log (Lk):   {path_lk}")
    print(f"Draft layer tag: {deep_label}")
    print(f"Model path:      {model_path}")
    print(f"Output (joined): {out_path}  (覆盖写入 'w')")
    print("=" * 60)

    # === 1. 读 L2 日志，建 dict & 统计每个 sample 的 max_step ===
    l2_dict = {}
    max_step = defaultdict(int)

    with open(path_l2, "r") as f:
        for line in f:
            rec = json.loads(line)
            sid = rec["sample_id"]
            sidx = rec["step_idx"]
            key = (sid, sidx)
            l2_dict[key] = rec
            if sidx > max_step[sid]:
                max_step[sid] = sidx

    print(f"L2 records: {len(l2_dict)}")
    print(f"Num samples: {len(max_step)}")

    # === 2. 遍历 Lk 日志，join & 做 A/B/C/D 分类 + 路径统计 ===
    rows = []
    total = 0
    mismatch_teacher = 0

    # ABCD 计数
    cnt_A = 0  # A: L2@1 命中
    cnt_B = 0  # B: L2@2 rescue (top1错, top2对)
    cnt_C = 0  # C: Lk rescue (L2@1/2都错, Lk@1对)
    cnt_D = 0  # D: all wrong

    # 单路径命中
    cnt_l2_1 = 0
    cnt_lk_1 = 0

    # L2@2 / @3 / @4
    total_l2_top2 = 0
    hit_l2_top2 = 0

    total_l2_top3 = 0
    hit_l2_top3 = 0

    total_l2_top4 = 0
    hit_l2_top4 = 0

    # 联合路径（候选集）
    hit_l2_1_or_lk_1 = 0   # {L2@1, Lk@1}
    hit_l2_2_or_lk_1 = 0   # {L2@1, L2@2, Lk@1}
    hit_l2_3_or_lk_1 = 0   # {L2@1, L2@2, L2@3, Lk@1}
    hit_l2_4_or_lk_1 = 0   # {L2@1, L2@2, L2@3, L2@4, Lk@1}

    with open(path_lk, "r") as f:
        for line in f:
            rec_lk = json.loads(line)
            key = (rec_lk["sample_id"], rec_lk["step_idx"])
            if key not in l2_dict:
                continue

            rec_l2 = l2_dict[key]

            teacher_lk = rec_lk["teacher"]
            teacher_l2 = rec_l2["teacher"]
            if teacher_lk != teacher_l2:
                mismatch_teacher += 1
                continue
            t = int(teacher_lk)

            # ====== L2 top-k 信息 ======
            l2_topk = rec_l2.get("l2_topk", [])
            # 兼容：如果有 l2_t1 字段，就用它；否则从 topk[0] 拿
            l2_t1 = rec_l2.get("l2_t1", None)
            if l2_t1 is None:
                if len(l2_topk) >= 1:
                    l2_t1 = int(l2_topk[0])
            else:
                l2_t1 = int(l2_t1)

            # top2/top3/top4（可能不存在）
            l2_t2 = int(l2_topk[1]) if len(l2_topk) >= 2 else None
            l2_t3 = int(l2_topk[2]) if len(l2_topk) >= 3 else None
            l2_t4 = int(l2_topk[3]) if len(l2_topk) >= 4 else None

            # ====== Lk top-1 ======
            deep_t1 = None
            # 优先用 "lk" 字段
            if "lk" in rec_lk:
                deep_t1 = int(rec_lk["lk"])
            else:
                # 尝试 f"l{draft_layer}".lower()，例如 "l8"
                cand_key = f"l{draft_layer}".lower()
                if cand_key in rec_lk:
                    deep_t1 = int(rec_lk[cand_key])
                else:
                    deep_t1 = rec_lk.get("deep_t1", None)
                    if deep_t1 is not None:
                        deep_t1 = int(deep_t1)

            if deep_t1 is None:
                # 格式不匹配，跳过
                continue

            total += 1

            # ====== 单路径命中 ======
            hit_l2_1 = (l2_t1 is not None and t == l2_t1)
            hit_l2_2 = (l2_t2 is not None and t == l2_t2)
            hit_lk_1 = (deep_t1 is not None and t == deep_t1)

            if hit_l2_1:
                cnt_l2_1 += 1
            if hit_lk_1:
                cnt_lk_1 += 1

            # ====== L2@2 / @3 / @4 ======
            if len(l2_topk) >= 2:
                total_l2_top2 += 1
                if t in (l2_t1, l2_t2):
                    hit_l2_top2 += 1

            if len(l2_topk) >= 3:
                total_l2_top3 += 1
                if t in (l2_t1, l2_t2, l2_t3):
                    hit_l2_top3 += 1

            if len(l2_topk) >= 4:
                total_l2_top4 += 1
                if t in (l2_t1, l2_t2, l2_t3, l2_t4):
                    hit_l2_top4 += 1

            # ====== 联合候选集 ======
            # {L2@1, Lk@1}
            if (hit_l2_1 or hit_lk_1):
                hit_l2_1_or_lk_1 += 1

            # {L2@1, L2@2, Lk@1}
            # 如果 top2 不存在，就退化为 {L2@1, Lk@1}
            if hit_l2_1 or hit_lk_1 or hit_l2_2:
                hit_l2_2_or_lk_1 += 1

            # {L2@1, L2@2, L2@3, Lk@1}（如果没有 top3，会退化）
            cond_l2_3 = (l2_t3 is not None and t == l2_t3)
            if hit_l2_1 or hit_lk_1 or hit_l2_2 or cond_l2_3:
                hit_l2_3_or_lk_1 += 1

            # {L2@1, L2@2, L2@3, L2@4, Lk@1}（如果没有 top4，会退化）
            cond_l2_4 = (l2_t4 is not None and t == l2_t4)
            if hit_l2_1 or hit_lk_1 or hit_l2_2 or cond_l2_3 or cond_l2_4:
                hit_l2_4_or_lk_1 += 1

            # ====== A/B/C/D 分类 ======
            # A: L2@1 命中
            # B: L2@1 错, L2@2 命中
            # C: L2@1/2 都错, Lk@1 命中
            # D: 上述都不中
            if hit_l2_1:
                cls = "A"
                cnt_A += 1
            elif hit_l2_2:
                cls = "B"
                cnt_B += 1
            elif hit_lk_1:
                cls = "C"
                cnt_C += 1
            else:
                cls = "D"
                cnt_D += 1

            # ====== 难度指标（从 L2 log 里读） ======
            H_teacher = rec_l2.get("H_teacher", None)
            margin_teacher = rec_l2.get("margin_teacher", None)
            H_l2 = rec_l2.get("H_l2", None)
            margin_l2 = rec_l2.get("margin_l2", None)

            rows.append({
                "sample_id": rec_l2["sample_id"],
                "step_idx": rec_l2["step_idx"],
                "teacher": t,

                "l2_t1": l2_t1,
                "l2_t2": l2_t2,
                "l2_t3": l2_t3,
                "l2_t4": l2_t4,
                "l2_topk": [int(x) for x in l2_topk],

                "lk_t1": deep_t1,
                "draft_layer": draft_layer,

                "class": cls,

                "H_teacher": H_teacher,
                "margin_teacher": margin_teacher,
                "H_l2": H_l2,
                "margin_l2": margin_l2,
            })

    print(f"Total matched positions: {total}")
    print(f"Teacher mismatch positions: {mismatch_teacher}")
    print(f"Total joined rows: {len(rows)}")

    # === 3. pos 字段：相对位置 ===
    for r in rows:
        sid = r["sample_id"]
        max_s = max_step.get(sid, 0)
        r["pos"] = r["step_idx"] / max_s if max_s > 0 else 0.0
    print("Added pos field (relative position in sequence)")

    # === 4. decode teacher token, 加 token_type ===
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)

    punct_set = set(string.punctuation)
    SPIECE_UNDERLINE = "▁"

    def get_token_type(t: str) -> str:
        t = t.replace(SPIECE_UNDERLINE, " ")
        t_stripped = t.strip()

        if t_stripped == "" or t.isspace():
            return "space"
        if t_stripped.isdigit():
            return "number"
        if any(sym in t_stripped for sym in ["{", "}", "(", ")", "[", "]", "==", "::", "->", "</", "/>"]):
            return "code"
        if all(ch in punct_set for ch in t_stripped):
            return "punct"
        if re.match(r"^[A-Za-z_]+$", t_stripped):
            return "word"
        return "other"

    print("Decoding tokens and adding token_type...")
    for r in rows:
        tok_id = r["teacher"]
        tok_str = tokenizer.decode([tok_id])
        r["token_str"] = tok_str
        r["token_type"] = get_token_type(tok_str)

    print("Token decoding completed")

    # === 5. 写出 joined 文件（覆盖写入） ===
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved enriched joined file to {out_path}  (覆盖写入完成)")

    # === 6. 打印路径 oracle + ABCD 统计 ===
    assert cnt_A + cnt_B + cnt_C + cnt_D == total, "ABCD 分类不完整！"

    if total > 0:
        print("\n=== Budget-1: 单路径 top-1 准确率 ===")
        print(f"L2@1 准确率:                 {cnt_l2_1:6d} / {total:6d} = {cnt_l2_1 / total * 100:6.2f}%")
        print(f"{deep_label}@1 准确率:            {cnt_lk_1:6d} / {total:6d} = {cnt_lk_1 / total * 100:6.2f}%")

        print("\n=== Budget-2: 2 个候选 (固定宽度) ===")
        if total_l2_top2 > 0:
            print(
                f"L2@2 准确率 (集合 {{L2@1, L2@2}}): "
                f"{hit_l2_top2:6d} / {total_l2_top2:6d} = {hit_l2_top2 / total_l2_top2 * 100:6.2f}%"
            )
        else:
            print("没有 L2 top-2 信息，无法计算 L2@2")

        print(
            f"L2@1 ∪ {deep_label}@1 (集合 {{L2@1, {deep_label}@1}}): "
            f"{hit_l2_1_or_lk_1:6d} / {total:6d} = {hit_l2_1_or_lk_1 / total * 100:6.2f}%"
        )

        print("\n=== Budget-3: 3 个候选 (L2 双路径 + Lk 单路径) ===")
        print(
            f"L2@2 ∪ {deep_label}@1 (集合 {{L2@1, L2@2, {deep_label}@1}}): "
            f"{hit_l2_2_or_lk_1:6d} / {total:6d} = {hit_l2_2_or_lk_1 / total * 100:6.2f}%"
        )
        if total_l2_top3 > 0:
            print(
                f"L2@3 准确率 (集合 {{L2@1, L2@2, L2@3}}): "
                f"{hit_l2_top3:6d} / {total_l2_top3:6d} = {hit_l2_top3 / total_l2_top3 * 100:6.2f}%"
            )
        else:
            print("没有 L2 top-3 信息，无法计算 L2@3")

        print("\n=== Budget-4: 4 个候选 (扩展用，不一定要写进论文) ===")
        if total_l2_top4 > 0:
            print(
                f"L2@4 准确率 (集合 {{L2@1..4}}): "
                f"{hit_l2_top4:6d} / {total_l2_top4:6d} = {hit_l2_top4 / total_l2_top4 * 100:6.2f}%"
            )
        else:
            print("没有 L2 top-4 信息，无法计算 L2@4")
        print(
            f"L2@4 ∪ {deep_label}@1 (集合 {{L2@1..4, {deep_label}@1}}): "
            f"{hit_l2_4_or_lk_1:6d} / {total:6d} = {hit_l2_4_or_lk_1 / total * 100:6.2f}%"
        )

        print("\n=== A/B/C/D 分类统计 ===")
        print(f"A (L2@1 命中):              {cnt_A:6d}  ({cnt_A / total * 100:6.2f}%)")
        print(f"B (L2@2 救回):              {cnt_B:6d}  ({cnt_B / total * 100:6.2f}%)")
        print(f"C ({deep_label}@1 救回):        {cnt_C:6d}  ({cnt_C / total * 100:6.2f}%)")
        print(f"D (全部错误):                {cnt_D:6d}  ({cnt_D / total * 100:6.2f}%)")
        print(f"  验证: A+B+C+D = {cnt_A + cnt_B + cnt_C + cnt_D} = {total}")

    print("\n" + "=" * 60)
    print(f"数据已保存到 {out_path}  (覆盖写入)")
    print("=" * 60)

    # === 7. 基于 joined_{deep_label} 的进一步分析（pandas） ===
    print(f"\n=== 基于 {out_path} 的进一步 A/B/C/D + 难度分析（为 gate 做准备） ===")

    df = pd.read_json(out_path, lines=True)

    print("\n--- 不同类别的位置分布 (pos) ---")
    print(df.groupby('class')['pos'].describe())

    print("\n--- 不同类别的 token 类型分布 ---")
    crosstab = pd.crosstab(df['class'], df['token_type'])
    print(crosstab)

    print("\n--- 各类别中 token 类型的占比 (%) ---")
    crosstab_pct = pd.crosstab(df['class'], df['token_type'], normalize='index') * 100
    print(crosstab_pct.round(2))

    print("\n--- 各类别的难度指标分布 (L2 视角) ---")
    for cls in ['A', 'B', 'C', 'D']:
        df_cls = df[df['class'] == cls]
        if len(df_cls) == 0:
            continue
        print(f"\n类别 {cls} (n={len(df_cls)}):")
        for metric in ['H_teacher', 'margin_teacher', 'H_l2', 'margin_l2']:
            vals = df_cls[metric].dropna()
            if len(vals) > 0:
                print(
                    f"  {metric:18s}: mean={vals.mean():.4f}, "
                    f"median={vals.median():.4f}, "
                    f"p25={vals.quantile(0.25):.4f}, "
                    f"p75={vals.quantile(0.75):.4f}"
                )

    print("\n" + "=" * 60)
    print("分析完成！后续可以在 Notebook 里直接：")
    print(f"  df = pd.read_json('{out_path}', lines=True)")
    print("=" * 60)


if __name__ == "__main__":
    main()
