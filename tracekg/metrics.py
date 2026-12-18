# -*- coding: utf-8 -*-
"""metrics.py —— 通用评价指标：准确率、校准误差、风险-覆盖与 bootstrap 置信区间。"""
import math
import random


def mean(xs):
    xs = list(xs)
    return sum(xs) / max(1, len(xs))


def accuracy(rows, key="correct"):
    return mean(1.0 if r[key] else 0.0 for r in rows)


def ece(y_true, probs, n_bins=10):
    """Expected Calibration Error：按置信度等宽分箱，|准确率 − 平均置信度| 的加权和。"""
    n = len(y_true)
    if n == 0:
        return 0.0
    bins = [[] for _ in range(n_bins)]
    for y, p in zip(y_true, probs):
        b = min(n_bins - 1, max(0, int(p * n_bins)))
        bins[b].append((float(y), float(p)))
    e = 0.0
    for b in bins:
        if not b:
            continue
        acc = sum(y for y, _ in b) / len(b)
        conf = sum(p for _, p in b) / len(b)
        e += len(b) / n * abs(acc - conf)
    return float(e)


def calibration_curve(y_true, probs, n_bins=10):
    bins = [[] for _ in range(n_bins)]
    for y, p in zip(y_true, probs):
        b = min(n_bins - 1, max(0, int(p * n_bins)))
        bins[b].append((float(y), float(p)))
    out = []
    for i, b in enumerate(bins):
        if b:
            out.append({"bin": i, "lo": i / n_bins, "hi": (i + 1) / n_bins,
                        "n": len(b),
                        "acc": sum(y for y, _ in b) / len(b),
                        "conf": sum(p for _, p in b) / len(b)})
    return out


def brier(y_true, probs):
    return float(mean((float(y) - float(p)) ** 2 for y, p in zip(y_true, probs)))


def nll(y_true, probs, eps=1e-9):
    s = 0.0
    for y, p in zip(y_true, probs):
        p = min(1 - eps, max(eps, float(p)))
        s += -(float(y) * math.log(p) + (1 - float(y)) * math.log(1 - p))
    return s / max(1, len(y_true))


def auroc(y_true, scores):
    """秩和法计算 AUROC（正确处理并列分数）。"""
    pairs = sorted(zip(scores, y_true), key=lambda x: x[0])
    n = len(pairs)
    n_pos = sum(int(y) for _, y in pairs)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            if int(pairs[k][1]) == 1:
                rank_sum += avg_rank
        i = j + 1
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def risk_coverage(y_true, probs, coverages=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)):
    """按置信度从高到低保留 top-k 比例样本，返回各覆盖率下的选择性准确率。"""
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    out = []
    n = len(order)
    for c in coverages:
        k = max(1, int(round(c * n)))
        chosen = order[:k]
        acc = sum(float(y_true[i]) for i in chosen) / k
        out.append({"coverage": c, "n": k, "accuracy": float(acc),
                    "threshold": float(probs[chosen[-1]]) if chosen else 1.0})
    return out


def bootstrap_ci(values, n_boot=1000, alpha=0.05, seed=0):
    values = list(values)
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(values)
    boots = []
    for _ in range(n_boot):
        s = sum(values[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    lo = boots[int(alpha / 2 * n_boot)]
    hi = boots[int((1 - alpha / 2) * n_boot)]
    return [float(lo), float(hi)]


def summarize_correctness(rows, probs=None, n_bins=8):
    """把一组逐题结果汇总为准确率、ECE、Brier、AUROC、风险-覆盖。"""
    y = [1.0 if r["correct"] else 0.0 for r in rows]
    out = {"n": len(rows), "accuracy": mean(y),
           "ci95": bootstrap_ci(y)}
    if probs is not None:
        out.update({
            "ece": ece(y, probs, n_bins=n_bins),
            "brier": brier(y, probs),
            "nll": nll(y, probs),
            "auroc": auroc(y, probs),
            "curve": calibration_curve(y, probs, n_bins=n_bins),
            "risk_coverage": risk_coverage(y, probs),
        })
    return out
