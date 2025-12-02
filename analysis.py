#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
分析 joined_Lk.jsonl（适配当前 L2+Lk 结构）：
- A/B/C/D 的 H_teacher / margin_teacher / H_l2 / margin_l2 分布（直方图）
- teacher vs L2 的 H / margin 二维散点
- token_type × class 分布
- pos 分桶分布
- 每类随机 sample 上下文（从 token_str 重建前后窗口）
"""

import argparse
import os
import random

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # 非交互环境画图
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analysis script for joined_Lk.jsonl (A/B/C/D + difficulty + context sampling)"
    )
    parser.add_argument(
        "--joined-log",
        type=str,
        default="logs/joined_L8.jsonl",
        help="Path to joined_Lk jsonl (default: logs/joined_L8.jsonl)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output dir for figures & samples. "
             "If not set, will use the same dir as joined-log.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=30,
        help="How many random samples per class (A/B/C/D) for context dump.",
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=5,
        help="Number of tokens to show on each side of the target token.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling.",
    )
    return parser.parse_args()


# ------------------------
# 绘图辅助
# ------------------------

def plot_difficulty_hist(df, out_path):
    """
    在一张 2x2 子图中画 A/B/C/D 在 4 个难度指标上的直方图：
    - H_teacher, margin_teacher
    - H_l2,     margin_l2
    """
    metrics = ["H_teacher", "margin_teacher", "H_l2", "margin_l2"]
    titles = {
        "H_teacher": "Teacher entropy",
        "margin_teacher": "Teacher margin",
        "H_l2": "L2 entropy",
        "margin_l2": "L2 margin",
    }
    classes = ["A", "B", "C", "D"]
    colors = {
        "A": "tab:blue",
        "B": "tab:orange",
        "C": "tab:green",
        "D": "tab:red",
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for idx, col in enumerate(metrics):
        ax = axes[idx]
        if col not in df.columns:
            ax.text(0.5, 0.5, f"{col}\nnot available", ha="center", va="center")
            ax.set_title(col)
            continue

        for cls in classes:
            sub = df[df["class"] == cls][col].dropna()
            if len(sub) == 0:
                continue
            # 子采样防止过多
            if len(sub) > 20000:
                sub = sub.sample(20000, random_state=0)
            ax.hist(
                sub,
                bins=60,
                alpha=0.4,
                density=True,
                label=f"{cls} (n={len(sub)})",
                color=colors.get(cls, None),
            )

        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.set_title(titles.get(col, col))
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[Plot] Saved difficulty histograms to {out_path}")


def plot_scatter_H_margin(df, out_path):
    """
    在一张 1x2 子图中画：
    - 左：H_teacher vs margin_teacher
    - 右：H_l2      vs margin_l2
    按 A/B/C/D 着色
    """
    color_map = {
        "A": "tab:blue",
        "B": "tab:orange",
        "C": "tab:green",
        "D": "tab:red",
    }

    has_teacher = "H_teacher" in df.columns and "margin_teacher" in df.columns
    has_l2 = "H_l2" in df.columns and "margin_l2" in df.columns

    if not has_teacher and not has_l2:
        print("[WARN] No H/margin pairs available, skip scatter plot.")
        return

    ncols = int(has_teacher) + int(has_l2)
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 6))
    if ncols == 1:
        axes = [axes]

    ax_idx = 0

    # Teacher scatter
    if has_teacher:
        df_t = df.dropna(subset=["H_teacher", "margin_teacher"])
        if len(df_t) > 20000:
            df_t = df_t.sample(20000, random_state=0)

        ax = axes[ax_idx]
        for cls, sub in df_t.groupby("class"):
            ax.scatter(
                sub["H_teacher"],
                sub["margin_teacher"],
                s=5,
                alpha=0.4,
                label=f"{cls} (n={len(sub)})",
                color=color_map.get(cls, None),
            )
        ax.set_xlabel("H_teacher")
        ax.set_ylabel("margin_teacher")
        ax.set_title("H_teacher vs margin_teacher by class")
        ax.legend(markerscale=2, fontsize=8)
        ax_idx += 1

    # L2 scatter
    if has_l2:
        df_l = df.dropna(subset=["H_l2", "margin_l2"])
        if len(df_l) > 20000:
            df_l = df_l.sample(20000, random_state=0)

        ax = axes[ax_idx]
        for cls, sub in df_l.groupby("class"):
            ax.scatter(
                sub["H_l2"],
                sub["margin_l2"],
                s=5,
                alpha=0.4,
                label=f"{cls} (n={len(sub)})",
                color=color_map.get(cls, None),
            )
        ax.set_xlabel("H_l2")
        ax.set_ylabel("margin_l2")
        ax.set_title("H_l2 vs margin_l2 by class")
        ax.legend(markerscale=2, fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[Plot] Saved H vs margin scatter to {out_path}")


# ------------------------
# token_type / pos 分析
# ------------------------

def analyze_token_type_and_pos(df):
    print("\n=== token_type × class 频数表 ===")
    ct = pd.crosstab(df["class"], df["token_type"])
    print(ct)

    print("\n=== token_type × class 行内百分比（每行按 class 归一化） ===")
    ct_pct = pd.crosstab(df["class"], df["token_type"], normalize="index") * 100.0
    print(ct_pct.round(2))

    print("\n=== 每个 token_type 内 A/B/C/D 占比（列归一化） ===")
    ct_col_pct = pd.crosstab(df["class"], df["token_type"], normalize="columns") * 100.0
    print(ct_col_pct.round(2))

    print("\n=== 按 pos 分桶后，class 分布 ===")
    bins = [0.0, 0.1, 0.4, 0.6, 0.9, 1.000001]
    labels = ["[0,0.1]", "(0.1,0.4]", "(0.4,0.6]", "(0.6,0.9]", "(0.9,1.0]"]
    df = df.copy()
    df["pos_bin"] = pd.cut(df["pos"], bins=bins, labels=labels, include_lowest=True)

    ct_pos = pd.crosstab(df["pos_bin"], df["class"])
    print(ct_pos)

    print("\n=== pos 分桶内 A/B/C/D 百分比（每个 pos_bin 内归一化） ===")
    ct_pos_pct = pd.crosstab(df["pos_bin"], df["class"], normalize="index") * 100.0
    print(ct_pos_pct.round(2))

    return df


# ------------------------
# 上下文 sampling
# ------------------------

def build_group_index(df):
    """
    把 df 按 sample_id 分组，并对每个 group 按 step_idx 排序。
    返回一个 dict: sample_id -> group_df
    """
    groups = {}
    for sid, g in df.groupby("sample_id"):
        g_sorted = g.sort_values("step_idx").reset_index(drop=True)
        groups[sid] = g_sorted
    return groups


def get_context_for_row(row, groups, window=5):
    """
    给定一行 (含 sample_id & step_idx)，在对应 group 内取前后 window 个 token_str，构造上下文。
    """
    sid = row["sample_id"]
    step = row["step_idx"]
    if sid not in groups:
        return None

    g = groups[sid]
    idx_arr = np.where(g["step_idx"].values == step)[0]
    if len(idx_arr) == 0:
        return None
    i = int(idx_arr[0])

    start = max(0, i - window)
    end = min(len(g), i + window + 1)

    tokens = g["token_str"].tolist()
    left = tokens[start:i]
    center = tokens[i]
    right = tokens[i + 1:end]

    left_str = " ".join(left)
    right_str = " ".join(right)
    context_str = f"{left_str} [{center}] {right_str}".strip()
    return context_str


def sample_contexts_by_class(df, out_dir, samples_per_class=30, window=5, seed=42, lk_tag="Lk"):
    random.seed(seed)
    np.random.seed(seed)

    classes = ["A", "B", "C", "D"]
    groups = build_group_index(df)

    for cls in classes:
        df_cls = df[df["class"] == cls]
        if len(df_cls) == 0:
            print(f"[Sample] Class {cls} is empty, skip.")
            continue

        n_sample = min(samples_per_class, len(df_cls))
        df_sample = df_cls.sample(n_sample, random_state=seed).reset_index(drop=True)

        out_path = os.path.join(out_dir, f"samples_{lk_tag}_class{cls}.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            for _, row in df_sample.iterrows():
                ctx = get_context_for_row(row, groups, window=window)
                f.write(
                    f"[class={cls}] sample_id={row['sample_id']} step_idx={row['step_idx']}\n"
                )
                f.write(f"{ctx}\n\n")

        print(f"[Sample] Saved {n_sample} contexts for class {cls} to {out_path}")


# ------------------------
# main
# ------------------------

def main():
    args = parse_args()
    joined_path = args.joined_log

    if args.out_dir is None:
        out_dir = os.path.dirname(os.path.abspath(joined_path)) or "."
    else:
        out_dir = args.out_dir

    os.makedirs(out_dir, exist_ok=True)

    print("===== Joined Log Analysis =====")
    print(f"Joined log: {joined_path}")
    print(f"Out dir:    {out_dir}")
    print("================================")

    # 1. 读 joined_Lk.jsonl
    df = pd.read_json(joined_path, lines=True)
    print(f"Loaded {len(df)} rows from {joined_path}")
    print("Columns:", list(df.columns))

    if "class" not in df.columns:
        raise ValueError("joined log must contain a 'class' column (A/B/C/D).")

    valid_classes = {"A", "B", "C", "D"}
    df = df[df["class"].isin(valid_classes)].copy()
    print("\nClass distribution:")
    print(df["class"].value_counts())

    # 2. 难度直方图
    out_hist = os.path.join(out_dir, "difficulty_hist_teacher_l2.png")
    plot_difficulty_hist(df, out_hist)

    # 3. H vs margin 散点
    out_scatter = os.path.join(out_dir, "scatter_H_margin_teacher_l2.png")
    plot_scatter_H_margin(df, out_scatter)

    # 4. token_type / pos 分析
    if "token_type" in df.columns and "pos" in df.columns:
        df = analyze_token_type_and_pos(df)
    else:
        print("[WARN] token_type or pos not found in df, skip token_type/pos analysis.")

    # 5. 每类随机 sample 上下文
    lk_tag = "Lk"
    base = os.path.basename(joined_path)
    if base.startswith("joined_") and base.endswith(".jsonl"):
        tag = base[len("joined_"):-len(".jsonl")]
        if tag:
            lk_tag = tag
    print(f"\n[Context] Using tag '{lk_tag}' for sample files.")

    if "token_str" not in df.columns:
        print("[WARN] token_str not found in df, cannot sample contexts.")
    else:
        sample_contexts_by_class(
            df,
            out_dir=out_dir,
            samples_per_class=args.samples_per_class,
            window=args.context_window,
            seed=args.seed,
            lk_tag=lk_tag,
        )

    print("\n===== Analysis Done =====")


if __name__ == "__main__":
    main()
# ------------------------