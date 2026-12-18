# -*- coding: utf-8 -*-
"""生成论文与实验看板使用的全部图表（统一配色与版式）。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
import numpy as np

from common import RESULTS, FIGURES, load_json

# ---- 统一视觉规范（参考 dataviz 默认调色板，已通过 CVD / 对比度校验）----
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
MAGENTA = "#e87ba4"
GREEN = "#008300"
VIOLET = "#6250d6"
RED = "#e34948"
INK = "#0b0b0b"
INK2 = "#52514e"
INK3 = "#8a8984"
GRID = "#e7e6e2"
SURFACE = "#fcfcfb"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "font.sans-serif": ["Arial Unicode MS", "STHeiti", "Songti SC"],
    "axes.unicode_minus": False,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": "#b9b8b2",
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK2,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.labelsize": 9.5,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "legend.frameon": False,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "lines.linewidth": 2.0,
    "lines.markersize": 5.5,
    "figure.dpi": 150,
})


def style_ax(ax, grid_axis="y", spines=("top", "right")):
    for s in spines:
        ax.spines[s].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)


def save(fig, name, tight=True):
    if tight:
        fig.tight_layout()
    path = FIGURES / name
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("[figure]", path)


# ================================================================ 图 1：总体框架
def fig_framework():
    fig, ax = plt.subplots(figsize=(13.2, 6.6))
    ax.set_xlim(0, 13.2); ax.set_ylim(0, 6.6); ax.axis("off")

    def box(x, y, w, h, title, lines, color, title_size=11, body_size=8.6,
            fill_alpha=0.10):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                           linewidth=1.3, edgecolor=color, facecolor=color,
                           alpha=fill_alpha, zorder=1)
        ax.add_patch(p)
        p2 = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                            linewidth=1.3, edgecolor=color, facecolor="none", zorder=2)
        ax.add_patch(p2)
        ax.text(x + 0.16, y + h - 0.24, title, fontsize=title_size,
                fontweight="bold", color=INK, va="top", zorder=3)
        for i, ln in enumerate(lines):
            ax.text(x + 0.16, y + h - 0.62 - i * 0.30, ln, fontsize=body_size,
                    color=INK2, va="top", zorder=3)

    def arrow(x1, y1, x2, y2, color=INK3, style="-|>", lw=1.6, ls="-",
              connectionstyle="arc3,rad=0"):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                            mutation_scale=12, linewidth=lw, color=color,
                            linestyle=ls, connectionstyle=connectionstyle,
                            zorder=4, shrinkA=2, shrinkB=2)
        ax.add_patch(a)

    # 输入
    box(0.25, 4.55, 1.75, 1.15, "输入", ["多跳问句 q", "（起点 + 答案类型）"],
        INK3, title_size=10.5, body_size=8.4, fill_alpha=0.06)
    # 1 混合搜索
    box(2.35, 3.35, 5.75, 2.55, "① 结构引导的混合搜索",
        ["状态空间：状态 (实体, 深度, 已访问集) · 动作 = 沿关系走一步",
         "内核：BFS / A*(f=g+h) / MCTS(UCB1)",
         "启发：GA 优化五特征 h(n)=w₁·rem + w₂·(1−type) + w₃·(1−rel) + w₄·deg + w₅·depth",
         "约束：规则专家 E1–E4 · 路径价值分类器（逻辑回归）",
         "LLM 语义引导：动作合法性校验 + 路径 reward（不输出答案）"],
        BLUE)
    # 1b 护栏
    box(8.45, 4.02, 3.15, 1.88, "② LLM 护栏",
        ["权限限制：首跳 / 答案类型节点不可硬否决",
         "双重校验：两次一致否决才生效",
         "置信分级：低置信否决降级为软惩罚",
         "延迟否决 + 回放：隔离分支，失败时重试"],
        ORANGE)
    # 3 小样本校准
    box(0.25, 1.15, 4.10, 1.72, "③ 小样本校准",
        ["结构统计收缩：θ_cal = α·θ_support + (1−α)·θ_prior",
         "特征分布校准（FDC）：均值 / 方差向基模板记忆库收缩",
         "置信度校准：带恒等先验的 Platt（随 k 自适应）"],
        AQUA)
    # 4 对比式证据增强
    box(4.65, 1.15, 4.75, 1.72, "④ 对比式证据增强与幻觉校验",
        ["证据语料：KG 三元组口头化 + 四类构造噪声",
         "对比式重排（margin 损失）+ 相对阈值 δ 过滤",
         "claim 级支持度打分头 → KG 核验 → 修正回路 / 拒答"],
        VIOLET)
    # 输出
    box(9.70, 1.15, 3.25, 1.72, "输出",
        ["答案 / 拒答（abstain）",
         "可追溯推理路径 + 证据文档",
         "claim 级校验结果 + 校准置信度"],
        GREEN)

    # 箭头
    arrow(2.00, 5.12, 2.35, 5.12)
    arrow(8.10, 5.05, 8.45, 5.05, color=ORANGE)
    arrow(8.45, 4.55, 8.10, 4.55, color=ORANGE, style="-|>")
    arrow(5.55, 3.35, 5.55, 2.87, color=VIOLET)
    ax.text(5.68, 3.12, "候选路径", fontsize=8, color=INK2)
    arrow(9.40, 2.87, 9.70, 2.87, color=GREEN)
    arrow(4.35, 2.00, 4.65, 2.00, color=VIOLET, style="-|>")
    arrow(2.05, 2.87, 2.05, 3.35, color=AQUA, style="-|>", ls="--")
    ax.text(2.17, 3.06, "校准后验", fontsize=8, color=AQUA)

    # 底部闭环说明
    ax.text(0.25, 0.55,
            "闭环：搜索轨迹与证据 → 支持样例更新结构/特征记忆库与置信校准；失败时回放隔离分支并用证据修正 claim。",
            fontsize=8.8, color=INK2)
    ax.text(0.25, 0.22,
            "研究问题：低资源（少标注、有限算力）与噪声条件下，符号结构的可靠性与神经语义的泛化力如何耦合，使多跳推理既高效可溯源、又校准可信？",
            fontsize=8.8, color=INK, fontweight="bold")
    save(fig, "fig_framework.png", tight=False)


# ================================================================ 图 2：主对比
METHOD_ORDER = ["BFS", "A*(无启发)", "A*(手写h)", "A*(GA优化h)", "MCTS",
                "A*(无启发)+LLM", "A*(GA h)+LLM", "Hybrid", "Hybrid(无启发)",
                "TRACE-KG(全流水线)"]
METHOD_DISPLAY = {
    "BFS": "BFS", "A*(无启发)": "A*（无启发）", "A*(手写h)": "A*（手写 h）",
    "A*(GA优化h)": "A*（GA 优化 h）", "MCTS": "MCTS",
    "A*(无启发)+LLM": "A*+LLM（无启发）", "A*(GA h)+LLM": "A*+LLM（GA h）",
    "Hybrid": "Hybrid（报告3）", "Hybrid(无启发)": "Hybrid（无启发）",
    "TRACE-KG(全流水线)": "TRACE-KG（全流水线）",
}
METHOD_COLOR = {
    "BFS": BLUE, "A*(无启发)": BLUE, "A*(手写h)": BLUE, "MCTS": BLUE,
    "A*(GA优化h)": ORANGE,
    "A*(无启发)+LLM": AQUA, "A*(GA h)+LLM": AQUA,
    "Hybrid": YELLOW, "Hybrid(无启发)": YELLOW,
    "TRACE-KG(全流水线)": VIOLET,
}


def fig_main():
    d = load_json("main.json")
    methods = d["methods"]
    names = [m for m in METHOD_ORDER if m in methods]
    acc = [methods[m]["accuracy"] * 100 for m in names]
    exp = [methods[m]["avg_expanded"] for m in names]
    labels = [METHOD_DISPLAY.get(m, m) for m in names]
    colors = [METHOD_COLOR.get(m, BLUE) for m in names]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.05, 1]})
    y = np.arange(len(names))[::-1]
    for ax, vals, title, fmt in [
        (axes[0], acc, "（a）答案准确率（%）", lambda v: f"{v:.1f}"),
        (axes[1], exp, "（b）平均扩展节点数（越小越省算力）", lambda v: f"{v:.1f}"),
    ]:
        bars = ax.barh(y, vals, color=colors, height=0.62, zorder=2,
                       edgecolor=SURFACE, linewidth=1.2)
        ax.set_yticks(y)
        ax.set_yticklabels(labels if ax is axes[0] else [""] * len(labels))
        ax.set_title(title, loc="left", pad=10)
        style_ax(ax, grid_axis="x")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_width() + (1.4 if ax is axes[0] else 0.25),
                    bar.get_y() + bar.get_height() / 2, fmt(v),
                    va="center", fontsize=8.3, color=INK2)
        if ax is axes[0]:
            ax.set_xlim(0, 115)
        else:
            ax.set_xlim(0, 26)
    handles = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor=c, markersize=9,
               label=l)
        for l, c in [("盲目 / 启发搜索", BLUE), ("GA 优化启发", ORANGE),
                     ("LLM 引导", AQUA), ("规则+学习混合", YELLOW),
                     ("TRACE-KG 全流水线", VIOLET)]
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.035),
               handletextpad=0.4, columnspacing=1.4)
    fig.subplots_adjust(bottom=0.16, wspace=0.08)
    save(fig, "fig_main.png", tight=False)


# ================================================================ 图 3：按跳数热力图
def fig_byhop():
    d = load_json("main.json")
    methods = d["methods"]
    names = [m for m in METHOD_ORDER if m in methods]
    hops = ["2", "3", "4"]
    M = np.array([[methods[m]["by_hop"].get(h, {}).get("accuracy", 0.0) * 100
                   for h in hops] for m in names])
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=100)
    ax.set_xticks(range(len(hops)))
    ax.set_xticklabels([f"{h} 跳" for h in hops], fontsize=9.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([METHOD_DISPLAY.get(m, m) for m in names], fontsize=9)
    ax.set_title("不同跳数下的答案准确率（%）", loc="left", pad=12)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            color = "white" if v >= 68 else INK
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                    color=color, fontweight="bold")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, length=0, colors=INK2)
    save(fig, "fig_byhop.png")


# ================================================================ 图 4：GA 优化
def fig_ga():
    d = load_json("main.json")
    hist = d["ga"]["history"]
    gain = d["ga"]["gain"]
    w = d["ga"]["best_weights"]
    gens = [h["gen"] + 1 for h in hist]
    acc = [h["best_accuracy"] * 100 for h in hist]
    exp = [h["best_expanded"] for h in hist]

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    ax = axes[0]
    ax.plot(gens, acc, color=BLUE, marker="o", markersize=4, zorder=3)
    ax.axhline(gain["hand_dev"]["accuracy"] * 100, color=ORANGE, ls="--", lw=1.4)
    ax.text(gens[-1], gain["hand_dev"]["accuracy"] * 100 + 1.2,
            f"手工 h：{gain['hand_dev']['accuracy'] * 100:.1f}%", ha="right",
            fontsize=8, color=ORANGE)
    ax.set_ylim(55, 104); ax.set_xlabel("演化代数"); ax.set_ylabel("验证集准确率（%）")
    ax.set_title("（a）准确率收敛（dev）", loc="left")
    style_ax(ax, "y")
    ax.annotate(f"{acc[0]:.1f}%", (gens[0], acc[0]), xytext=(4, 6),
                textcoords="offset points", fontsize=8, color=BLUE)
    ax.annotate(f"{acc[-1]:.1f}%", (gens[-1], acc[-1]), xytext=(-4, 8),
                textcoords="offset points", fontsize=8, color=BLUE, ha="right")

    ax = axes[1]
    ax.plot(gens, exp, color=BLUE, marker="o", markersize=4, zorder=3)
    ax.axhline(gain["hand_dev"]["avg_expanded"], color=ORANGE, ls="--", lw=1.4)
    ax.text(gens[-1], gain["hand_dev"]["avg_expanded"] + 0.5,
            f"手工 h：{gain['hand_dev']['avg_expanded']:.1f}", ha="right",
            fontsize=8, color=ORANGE)
    ax.set_ylim(0, 18); ax.set_xlabel("演化代数"); ax.set_ylabel("平均扩展节点数")
    ax.set_title("（b）搜索代价同步下降", loc="left")
    style_ax(ax, "y")
    ax.annotate(f"{exp[0]:.1f}", (gens[0], exp[0]), xytext=(4, -12),
                textcoords="offset points", fontsize=8, color=BLUE)
    ax.annotate(f"{exp[-1]:.1f}", (gens[-1], exp[-1]), xytext=(-4, -14),
                textcoords="offset points", fontsize=8, color=BLUE, ha="right")

    ax = axes[2]
    keys = ["w_rem", "w_type", "w_rel", "w_deg", "w_depth"]
    wlabels = ["类型链剩余跳数", "类型匹配", "关系先验", "出度", "深度比"]
    vals = [w[k] for k in keys]
    yy = np.arange(len(keys))[::-1]
    bars = ax.barh(yy, vals, color=AQUA, height=0.58, zorder=2)
    ax.set_yticks(yy); ax.set_yticklabels(wlabels)
    ax.set_xlim(0, 1.35)
    ax.set_xlabel("学到的权重")
    ax.set_title("（c）GA 学到的启发权重", loc="left")
    style_ax(ax, "x")
    for b, v in zip(bars, vals):
        ax.text(b.get_width() + 0.03, b.get_y() + b.get_height() / 2,
                f"{v:.2f}", va="center", fontsize=8.2, color=INK2)
    save(fig, "fig_ga.png")


# ================================================================ 图 5：护栏鲁棒性
def fig_guard():
    d = load_json("guard.json")
    eps = d["eps_list"]
    variants = list(d["variants"].keys())
    colors = [BLUE, ORANGE, AQUA, YELLOW, VIOLET]
    markers = ["o", "s", "^", "D", "P"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    for ax, key, title, ylab in [
        (axes[0], "accuracy", "（a）答案准确率随幻觉率变化", "准确率（%）"),
        (axes[1], "avg_expanded", "（b）平均扩展节点数（含回放代价）", "扩展节点数"),
    ]:
        for v, c, mk in zip(variants, colors, markers):
            ys = [row[key] * (100 if key == "accuracy" else 1)
                  for row in d["variants"][v]]
            ax.plot(eps, ys, color=c, marker=mk, markersize=5.5, label=v,
                    markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=3)
        ax.set_xlabel("LLM 幻觉注入概率 ε")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
        style_ax(ax, "y")
        ax.set_xticks(eps)
        ax.set_xticklabels([f"{e:.2f}" for e in eps])
    axes[0].set_ylim(30, 105)
    axes[1].set_ylim(3.5, 6.8)
    # 关键点标注
    axes[0].annotate("无护栏 65.3%", (0.2, 65.3), xytext=(-58, -26),
                     textcoords="offset points", fontsize=8, color=BLUE,
                     arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8))
    axes[0].annotate("TRACE-KG Guard 100%", (0.2, 100), xytext=(8, 7),
                     textcoords="offset points", fontsize=8, color=VIOLET)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.04), columnspacing=1.2, handletextpad=0.4)
    fig.subplots_adjust(bottom=0.2, wspace=0.22)
    save(fig, "fig_guard.png", tight=False)


# ================================================================ 图 6：小样本校准
def fig_fewshot():
    d = load_json("fewshot.json")
    s25 = {r["k"]: r for r in d["structural"]["budgets"]["25"]}
    s12 = {r["k"]: r for r in d["structural"]["budgets"]["12"]}
    ks = sorted(s25.keys())
    feat = d["feature"]
    base_f1 = feat["base"]["macro_f1"]
    fk = [0] + [r["k"] for r in feat["adapt_curves"]]
    fv = [base_f1] + [r["macro_f1"] for r in feat["adapt_curves"]]

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.8), gridspec_kw={"width_ratios": [1, 1, 1]})
    ax = axes[0]
    ax.plot(ks, [s25[k]["accuracy"] * 100 for k in ks], color=BLUE, marker="o", label="预算 25")
    ax.plot(ks, [s12[k]["accuracy"] * 100 for k in ks], color=ORANGE, marker="s", label="预算 12")
    ax.set_xticks(ks); ax.set_xlabel("每个新模板的支持样例数 k")
    ax.set_ylabel("准确率（%）"); ax.set_ylim(55, 105)
    ax.set_title("（a）结构统计校准 · 准确率", loc="left")
    style_ax(ax, "y"); ax.legend(loc="lower right")
    for k in (0, 2, 6):
        ax.annotate(f"{s25[k]['accuracy'] * 100:.0f}%", (k, s25[k]["accuracy"] * 100),
                    xytext=(0, 8), textcoords="offset points", ha="center",
                    fontsize=8, color=BLUE)

    ax = axes[1]
    ax.plot(ks, [s25[k]["avg_expanded"] for k in ks], color=BLUE, marker="o", label="预算 25")
    ax.plot(ks, [s12[k]["avg_expanded"] for k in ks], color=ORANGE, marker="s", label="预算 12")
    ax.set_xticks(ks); ax.set_xlabel("每个新模板的支持样例数 k")
    ax.set_ylabel("平均扩展节点数"); ax.set_ylim(8, 15)
    ax.set_title("（b）结构统计校准 · 搜索代价", loc="left")
    style_ax(ax, "y"); ax.legend(loc="lower left")
    ax.annotate(f"{s25[0]['avg_expanded']:.1f}", (0, s25[0]["avg_expanded"]),
                xytext=(4, 6), textcoords="offset points", fontsize=8, color=BLUE)
    ax.annotate(f"{s25[6]['avg_expanded']:.1f}", (6, s25[6]["avg_expanded"]),
                xytext=(-4, 8), textcoords="offset points", ha="right",
                fontsize=8, color=BLUE)

    ax = axes[2]
    bars = ax.bar(range(len(fk)), [v * 100 for v in fv], color=[INK3] + [AQUA] * (len(fk) - 1),
                  width=0.62, zorder=2)
    ax.set_xticks(range(len(fk)))
    ax.set_xticklabels(["零样本"] + [f"k={k}" for k in fk[1:]])
    ax.set_ylim(0, 100); ax.set_ylabel("节点分类 macro-F1（%）")
    ax.set_title("（c）特征分布校准 · 分类器迁移", loc="left")
    style_ax(ax, "y")
    for b, v in zip(bars, fv):
        ax.text(b.get_x() + b.get_width() / 2, v * 100 + 2, f"{v * 100:.0f}",
                ha="center", fontsize=8, color=INK2)
    save(fig, "fig_fewshot.png")


# ================================================================ 图 7：置信校准
def fig_calibration():
    d = load_json("fewshot.json")["confidence"]
    curves = d["curves"]
    ks = [r["k"] for r in curves]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1), gridspec_kw={"width_ratios": [1, 1.05]})
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=INK3, ls="--", lw=1.2, label="理想校准")
    rows_c = d.get("rows", [])

    def quantile_curve(key, n_bins=6):
        s = sorted(rows_c, key=lambda r: r[key])
        out = []
        for i in range(n_bins):
            ch = s[i * len(s) // n_bins:(i + 1) * len(s) // n_bins]
            out.append((sum(r[key] for r in ch) / len(ch),
                        sum(1.0 if r["correct"] else 0.0 for r in ch) / len(ch)))
        return out

    for label, key, color, marker in [
        ("未校准（k=0）", "raw_conf", BLUE, "o"),
        ("Platt 校准（k=16）", "cal_conf", ORANGE, "s"),
    ]:
        pts = quantile_curve(key)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color,
                marker=marker, markersize=6.5, label=label, zorder=3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("预测置信度（分位数分箱，每箱 12 题）")
    ax.set_ylabel("实际准确率")
    ax.set_title("（a）可靠性曲线（测试集 72 题）", loc="left")
    style_ax(ax, "both"); ax.legend(loc="upper left")

    ax = axes[1]
    ax.plot(ks, [r["ece"] for r in curves], color=BLUE, marker="o", label="ECE")
    ax.plot(ks, [r["brier"] for r in curves], color=ORANGE, marker="s", label="Brier")
    ax.plot(ks, [r["nll"] for r in curves], color=AQUA, marker="^", label="NLL")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks([0, 1, 2, 4, 8, 16, 32, 48])
    ax.set_xticklabels(["0", "1", "2", "4", "8", "16", "32", "48"])
    ax.set_xlabel("校准支持样例数 k（对数刻度）")
    ax.set_ylabel("校准误差（越低越好）")
    ax.set_title("（b）校准误差随 k 的变化", loc="left")
    style_ax(ax, "y"); ax.legend(loc="upper right")
    ax.annotate(f"{curves[0]['ece']:.3f}", (0, curves[0]["ece"]),
                xytext=(6, 6), textcoords="offset points", fontsize=8, color=BLUE)
    ax.annotate(f"{curves[-1]['ece']:.3f}", (48, curves[-1]["ece"]),
                xytext=(-6, 10), textcoords="offset points", ha="right",
                fontsize=8, color=BLUE)
    save(fig, "fig_calibration.png")


# ================================================================ 图 8：对比式 RAG
def fig_rag():
    d = load_json("rag.json")
    sweep = d["delta_sweep_test"]
    deltas = [float(k) for k in sorted(sweep, key=float)]
    pol = [sweep[str(k)]["top3_noise_pollution"] * 100 for k in deltas]
    hit = [sweep[str(k)]["gold_hit_rate"] * 100 for k in deltas]
    variants = d["test"]
    vnames = list(variants.keys())
    short = ["通用 RAG", "+对比重排", "+相对过滤", "TRACE-KG"]
    gen = variants[vnames[0]]
    full = variants[vnames[-1]]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.0), gridspec_kw={"width_ratios": [1, 1.05, 1.05]})
    ax = axes[0]
    ax.plot(deltas, pol, color=BLUE, marker="o", label="top-3 噪声污染率")
    ax.plot(deltas, hit, color=ORANGE, marker="s", label="金标证据命中率")
    ax.axvline(d.get("chosen_delta", 0.4), color=INK3, ls="--", lw=1.1)
    ax.text(d.get("chosen_delta", 0.4) + 0.06, 42,
            f"选定 δ={d.get('chosen_delta', 0.4):.1f}", fontsize=8, color=INK2)
    ax.set_xlabel("相对阈值 δ"); ax.set_ylabel("比例（%）"); ax.set_ylim(0, 105)
    ax.set_title("（a）δ 的净化—可答性权衡", loc="left")
    style_ax(ax, "y"); ax.legend(loc="center right")

    ax = axes[1]
    x = np.arange(len(short)); w = 0.36
    b1 = ax.bar(x - w / 2, [variants[v]["top3_noise_pollution"] * 100 for v in vnames],
                width=w, color=BLUE, label="噪声污染率", zorder=2)
    b2 = ax.bar(x + w / 2, [variants[v]["gold_hit_rate"] * 100 for v in vnames],
                width=w, color=ORANGE, label="金标命中率", zorder=2)
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylim(0, 118); ax.set_ylabel("比例（%）")
    ax.set_title("（b）四种检索管线的最终证据质量", loc="left")
    style_ax(ax, "y"); ax.legend(loc="upper left", ncol=2, fontsize=8,
                                columnspacing=0.9, handletextpad=0.4)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                    f"{b.get_height():.1f}", ha="center", fontsize=7.6, color=INK2)

    ax = axes[2]
    types = ["subject_swap", "rel_violation", "concat", "negation"]
    type_labels = ["主语替换", "关系违规", "跨主题拼接", "否定"]
    rows = [gen, full]
    row_labels = ["通用 RAG", "TRACE-KG"]
    x = np.arange(len(types)); w = 0.36
    vgen = [gen.get("noise_type_counts", {}).get(t, 0) for t in types]
    vfull = [full.get("noise_type_counts", {}).get(t, 0) for t in types]
    b1 = ax.bar(x - w / 2, vgen, width=w, color=BLUE, label="通用 RAG", zorder=2)
    b2 = ax.bar(x + w / 2, vfull, width=w, color=ORANGE, label="TRACE-KG", zorder=2)
    ax.set_xticks(x); ax.set_xticklabels(type_labels, fontsize=8.5)
    ax.set_ylabel("残余噪声文档数")
    ax.set_ylim(0, 96)
    ax.set_title("（c）残余噪声类型构成", loc="left")
    style_ax(ax, "y"); ax.legend(loc="upper right", fontsize=8)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8,
                    f"{int(b.get_height())}", ha="center", fontsize=8, color=INK2)
    save(fig, "fig_rag.png")


# ================================================================ 图 9：幻觉校验
def fig_factcheck():
    d = load_json("factcheck.json")
    sweep = d["eps_sweep"]
    eps = [float(k) for k in sorted(sweep, key=float)]
    before = [sweep[str(e)]["answer"]["accuracy_before"] * 100 for e in eps]
    after = [sweep[str(e)]["answer"]["accuracy_after"] * 100 for e in eps]
    vc = d["verifier_compare"]
    ev_label = "仅证据校验（SupportHead+检索证据）"
    tr_label = "TRACE-KG（证据+KG+修正回路）"
    un = d["unanswerable"]

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1), gridspec_kw={"width_ratios": [1.05, 1, 0.92]})
    ax = axes[0]
    ax.plot(eps, before, color=BLUE, marker="o", label="修正前（直接输出）")
    ax.plot(eps, after, color=ORANGE, marker="s", label="修正后（TRACE-KG）")
    ax.set_xlabel("生成幻觉率 ε"); ax.set_ylabel("答案准确率（%）")
    ax.set_ylim(75, 103); ax.set_title("（a）修正回路恢复答案准确率", loc="left")
    style_ax(ax, "y"); ax.legend(loc="lower left")
    for i in (2, 4):
        ax.annotate(f"{before[i]:.1f}%", (eps[i], before[i]), xytext=(0, -14),
                    textcoords="offset points", ha="center", fontsize=8, color=BLUE)
        ax.annotate(f"{after[i]:.1f}%", (eps[i], after[i]), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8, color=ORANGE)

    ax = axes[1]
    metrics = ["precision", "recall", "f1"]
    mlabels = ["精确率", "召回率", "F1"]
    x = np.arange(3); w = 0.36
    evm = vc[ev_label]["claims"]; trm = vc[tr_label]["claims"]
    b1 = ax.bar(x - w / 2, [evm[m] * 100 for m in metrics], width=w, color=BLUE,
                label="仅证据校验", zorder=2)
    b2 = ax.bar(x + w / 2, [trm[m] * 100 for m in metrics], width=w, color=ORANGE,
                label="TRACE-KG", zorder=2)
    ax.set_xticks(x); ax.set_xticklabels(mlabels); ax.set_ylim(0, 135)
    ax.set_ylabel("幻觉检测指标（%）"); ax.set_title("（b）claim 级幻觉检测（ε=0.2）", loc="left")
    style_ax(ax, "y")
    ax.legend(loc="upper center", ncol=2, fontsize=8, columnspacing=0.9,
              handletextpad=0.4, bbox_to_anchor=(0.5, 1.0))
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2,
                    f"{b.get_height():.0f}", ha="center", fontsize=7.8, color=INK2)

    ax = axes[2]
    eps_u = ["0.5", "1.0"]
    naive = [un[e]["naive_fabrication_rate"] * 100 for e in eps_u]
    abst = [un[e]["verified_abstain_rate"] * 100 for e in eps_u]
    x = np.arange(2); w = 0.34
    b1 = ax.bar(x - w / 2, naive, width=w, color=RED, label="无校验：编造率", zorder=2)
    b2 = ax.bar(x + w / 2, abst, width=w, color=AQUA, label="TRACE-KG：拒答率", zorder=2)
    ax.set_xticks(x); ax.set_xticklabels([f"ε={e}" for e in eps_u])
    ax.set_ylim(0, 115); ax.set_ylabel("比例（%）")
    ax.set_title("（c）不可答问题（24 题）", loc="left")
    style_ax(ax, "y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
              fontsize=7.8, columnspacing=0.8, handletextpad=0.4)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2,
                    f"{b.get_height():.0f}%", ha="center", fontsize=7.8, color=INK2)
    save(fig, "fig_factcheck.png")


# ================================================================ 图 10：案例路径
def fig_case_path():
    """Q102 的四跳推理路径与搜索轨迹示意。"""
    d = load_json("cases.json")["clean_4hop"]
    out = d["pipeline"]
    path = out["search"]["path_entities"]
    rels = [r for r, _ in out["search"]["path"]]
    trace = out["trace"]["expanded"] if out.get("trace") else []
    mc = d.get("method_compare", {})
    bfs_exp = mc.get("BFS", {}).get("expanded", "—")
    astar_exp = mc.get("A*(GA优化h)", {}).get("expanded", len(trace))
    fig, ax = plt.subplots(figsize=(12.4, 3.6))
    ax.set_xlim(0, 12.4); ax.set_ylim(0, 3.6); ax.axis("off")
    xs = np.linspace(1.0, 11.4, len(path))
    colors = [BLUE, BLUE, AQUA, ORANGE, VIOLET]

    def short(ent, maxlen=9):
        return ent if len(ent) <= maxlen else ent[:maxlen - 1] + "…"

    for i, (x, ent) in enumerate(zip(xs, path)):
        is_end = i in (0, len(path) - 1)
        box = FancyBboxPatch((x - 0.78, 1.50), 1.56, 0.78,
                             boxstyle="round,pad=0.02,rounding_size=0.12",
                             facecolor=colors[i] if is_end else SURFACE,
                             edgecolor=colors[i], linewidth=1.8,
                             alpha=0.16 if is_end else 1.0, zorder=2)
        ax.add_patch(box)
        ax.text(x, 1.89, short(ent), ha="center", va="center",
                fontsize=8.6, color=INK, zorder=3)
        ax.text(x, 1.20, ["论文", "作者", "机构", "城市", "国家"][i]
                if len(path) == 5 else "", ha="center", va="center", fontsize=8, color=INK3)
        if i < len(rels):
            ax.annotate("", xy=(xs[i + 1] - 0.84, 1.89), xytext=(x + 0.84, 1.89),
                        arrowprops=dict(arrowstyle="-|>", color=INK3, lw=1.5))
            ax.text((x + xs[i + 1]) / 2, 2.05, rels[i], ha="center", va="bottom",
                    fontsize=8.5, color=INK2,
                    bbox=dict(boxstyle="round,pad=0.18", fc=SURFACE, ec="none"))
    ax.text(0.9, 3.15,
            f"Q102 的四跳推理路径：A*（GA 启发）仅扩展 {astar_exp} 个节点；"
            f"BFS 耗尽 {bfs_exp} 次预算仍失败",
            fontsize=10.3, color=INK, fontweight="bold")
    ax.text(0.9, 0.55,
            f"最终答案：{out['answer']} ｜ 证据支撑率 {out['verification']['grounding_rate'] * 100:.0f}% ｜ "
            f"置信度 {out['confidence']['calibrated'] * 100:.1f}%（{out['confidence']['level']}）",
            fontsize=9, color=INK2)
    if trace:
        n_pruned = len((out.get("trace") or {}).get("pruned", []))
        ax.text(0.9, 0.22,
                f"搜索轨迹记录：扩展 {len(trace)} 个节点，剪枝 {n_pruned} 条边（规则 / LLM 护栏）。",
                fontsize=8.5, color=INK3)
    save(fig, "fig_case_path.png", tight=False)


def main():
    fig_framework()
    fig_main()
    fig_byhop()
    fig_ga()
    fig_guard()
    fig_fewshot()
    fig_calibration()
    fig_rag()
    fig_factcheck()
    fig_case_path()


if __name__ == "__main__":
    main()
