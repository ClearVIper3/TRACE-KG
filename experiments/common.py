# -*- coding: utf-8 -*-
"""experiments/common.py —— 实验公共工具。"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def save_json(name, obj):
    path = RESULTS / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    print(f"[saved] {path}")
    return path


def load_json(name):
    with open(RESULTS / name, encoding="utf-8") as f:
        return json.load(f)


def stats_of(rows, key="correct"):
    n = max(1, len(rows))
    return {
        "n": len(rows),
        "accuracy": sum(1 for r in rows if r[key]) / n,
        "avg_expanded": sum(r["expanded"] for r in rows) / n,
        "avg_steps": sum(r["steps"] for r in rows) / n,
        "redundant_ratio": sum(r["redundant"] for r in rows) / n,
        "avg_ms": sum(r["ms"] for r in rows) / n,
    }


def run_question_method(fn, questions):
    """逐题运行并汇总；fn(q) 需返回含 answer/expanded/steps/redundant 的对象。"""
    rows = []
    for q in questions:
        t0 = time.perf_counter()
        res = fn(q)
        ms = (time.perf_counter() - t0) * 1000.0
        rows.append({
            "qid": q["qid"],
            "template": q["template"],
            "hops": q["hops"],
            "gold": q["gold"],
            "pred": getattr(res, "answer", None),
            "correct": getattr(res, "answer", None) == q["gold"],
            "expanded": getattr(res, "expanded", 0),
            "steps": getattr(res, "steps", 0),
            "redundant": getattr(res, "redundant_ratio", 0.0),
            "ms": ms,
        })
    return rows


def by_hop(rows):
    out = {}
    for h in sorted(set(r["hops"] for r in rows)):
        sub = [r for r in rows if r["hops"] == h]
        out[str(h)] = {
            "n": len(sub),
            "accuracy": sum(1 for r in sub if r["correct"]) / len(sub),
            "avg_expanded": sum(r["expanded"] for r in sub) / len(sub),
        }
    return out
