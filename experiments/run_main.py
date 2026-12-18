# -*- coding: utf-8 -*-
"""实验一：主对比（复现报告 3 的九种推理方式 + TRACE-KG 全流水线）。"""
import random

from common import save_json, run_question_method, stats_of, by_hop

from tracekg.kg import get_graph
from tracekg.qa import get_qa
from tracekg.heuristic import Heuristic, HeuristicStats, DEFAULT_WEIGHTS, WEIGHT_KEYS
from tracekg.ga import GA, evaluate_weights
from tracekg.search import bfs, astar, mcts
from tracekg.rules import RuleEngine
from tracekg.ml import PathValueClassifier
from tracekg.llm import build_llm
from tracekg.hybrid import HybridSearcher, collect_training
from tracekg.guard import GuardedSearcher
from tracekg.pipeline import TraceKGPipeline

BUDGET = 25


def main():
    g = get_graph()
    allq, dev, test = get_qa()
    stats = HeuristicStats(g, dev)

    # ---- GA 优化启发函数 ----
    ga = GA(g, dev, stats, pop_size=24, generations=25, seed=2026, budget=BUDGET)
    best = ga.run(verbose=False)
    h_ga = Heuristic(g, stats, best["weights"])
    h_hand = Heuristic(g, stats, DEFAULT_WEIGHTS)
    h_zero = Heuristic(g, stats, {k: 0.0 for k in WEIGHT_KEYS})

    # ---- 路径价值分类器 ----
    X, y = collect_training(g, dev, stats)
    clf = PathValueClassifier().fit(X, y)
    Xt, yt = collect_training(g, test, stats)
    clf_train = clf.evaluate(X, y)
    clf_test = clf.evaluate(Xt, yt)

    llm = build_llm(g, stats, hallucination_rate=0.0)
    rules = RuleEngine(g, stats)

    def hybrid(use_rules=True, use_ml=True, use_llm=True, h=None, gamma=2.0):
        return GuardedSearcher(
            g, stats, h or h_ga, rules=rules, classifier=clf, llm=llm,
            gamma=gamma, use_rules=use_rules, use_ml=use_ml, use_llm=use_llm,
            protect_first_hop=False, protect_goal_type=False,
            double_check=False, conf_gate=0.0, replay=False,
            score_double_check=False)

    methods = {}
    methods["BFS"] = run_question_method(lambda q: bfs(g, q, budget=BUDGET), test)
    methods["A*(无启发)"] = run_question_method(
        lambda q: astar(g, q, h_zero, budget=BUDGET), test)
    methods["A*(手写h)"] = run_question_method(
        lambda q: astar(g, q, h_hand, budget=BUDGET), test)
    methods["A*(GA优化h)"] = run_question_method(
        lambda q: astar(g, q, h_ga, budget=BUDGET), test)
    methods["MCTS"] = run_question_method(
        lambda q: mcts(g, q, h_ga, budget=BUDGET, rng=random.Random(0)), test)

    weak_llm = hybrid(use_rules=False, use_ml=False, use_llm=True, h=h_zero)
    methods["A*(无启发)+LLM"] = run_question_method(
        lambda q: weak_llm.search(q, budget=BUDGET), test)
    h_llm = hybrid(use_rules=False, use_ml=False, use_llm=True, h=h_ga)
    methods["A*(GA h)+LLM"] = run_question_method(
        lambda q: h_llm.search(q, budget=BUDGET), test)
    h_full = hybrid(use_rules=True, use_ml=True, use_llm=True, h=h_ga)
    methods["Hybrid"] = run_question_method(
        lambda q: h_full.search(q, budget=BUDGET), test)
    h_noh = hybrid(use_rules=True, use_ml=True, use_llm=True, h=h_zero)
    methods["Hybrid(无启发)"] = run_question_method(
        lambda q: h_noh.search(q, budget=BUDGET), test)

    summary = {}
    for name, rows in methods.items():
        s = stats_of(rows)
        s["by_hop"] = by_hop(rows)
        summary[name] = s
        print(f"{name:<16} acc={s['accuracy']:.1%} exp={s['avg_expanded']:.2f} "
              f"steps={s['avg_steps']:.2f} red={s['redundant_ratio']:.1%} "
              f"ms={s['avg_ms']:.2f}")

    # ---- TRACE-KG 全流水线（干净输入）----
    pipe = TraceKGPipeline()
    rows_full = []
    for q in test:
        out = pipe.answer(qid=q["qid"], budget=BUDGET, search_eps=0.0,
                          gen_eps=0.0, guard=True, include_trace=False)
        rows_full.append({
            "qid": q["qid"], "template": q["template"], "hops": q["hops"],
            "gold": q["gold"], "pred": out["answer"],
            "search_pred": out["search_answer"],
            "correct": out["answer"] == q["gold"],
            "search_correct": out["search_answer"] == q["gold"],
            "expanded": out["search"]["expanded"],
            "steps": out["search"]["steps"],
            "redundant": out["search"]["redundant_ratio"],
            "ms": out["timing"]["total_ms"],
            "search_ms": out["timing"]["search_ms"],
            "evidence_ms": out["timing"]["evidence_ms"],
            "verify_ms": out["timing"]["verify_ms"],
            "confidence": out["confidence"]["calibrated"],
            "grounding": out["verification"]["grounding_rate"],
            "abstain": out["abstain"],
            "repair": out["verification"]["repaired"],
        })
    full_stats = {
        "n": len(rows_full),
        "accuracy": sum(r["correct"] for r in rows_full) / len(rows_full),
        "search_accuracy": sum(r["search_correct"] for r in rows_full) / len(rows_full),
        "avg_expanded": sum(r["expanded"] for r in rows_full) / len(rows_full),
        "avg_steps": sum(r["steps"] for r in rows_full) / len(rows_full),
        "redundant_ratio": sum(r["redundant"] for r in rows_full) / len(rows_full),
        "avg_ms": sum(r["ms"] for r in rows_full) / len(rows_full),
        "avg_search_ms": sum(r["search_ms"] for r in rows_full) / len(rows_full),
        "avg_evidence_ms": sum(r["evidence_ms"] for r in rows_full) / len(rows_full),
        "avg_verify_ms": sum(r["verify_ms"] for r in rows_full) / len(rows_full),
        "avg_grounding": sum(r["grounding"] for r in rows_full) / len(rows_full),
        "avg_confidence": sum(r["confidence"] for r in rows_full) / len(rows_full),
        "abstain_rate": sum(r["abstain"] for r in rows_full) / len(rows_full),
        "by_hop": by_hop([{**r, "correct": r["correct"]} for r in rows_full]),
    }
    summary["TRACE-KG(全流水线)"] = full_stats
    print(f"TRACE-KG(full)   acc={full_stats['accuracy']:.1%} "
          f"exp={full_stats['avg_expanded']:.2f} ms={full_stats['avg_ms']:.1f} "
          f"ground={full_stats['avg_grounding']:.1%}")

    # ---- GA 收益/过拟合（沿用报告 3 分析）----
    ga_gain = {
        "hand_dev": evaluate_weights(g, dev, stats, DEFAULT_WEIGHTS, budget=BUDGET),
        "hand_test": evaluate_weights(g, test, stats, DEFAULT_WEIGHTS, budget=BUDGET),
        "ga_dev": evaluate_weights(g, dev, stats, best["weights"], budget=BUDGET),
        "ga_test": evaluate_weights(g, test, stats, best["weights"], budget=BUDGET),
    }
    # 小样本 GA 过拟合对照（12 题验证集）
    small_dev = dev[:12]
    ga_small = GA(g, small_dev, HeuristicStats(g, small_dev), pop_size=24,
                  generations=25, seed=2026, budget=BUDGET)
    small_best = ga_small.run(verbose=False)
    h_small = Heuristic(g, HeuristicStats(g, small_dev), small_best["weights"])
    small_test_acc = sum(astar(g, q, h_small, budget=BUDGET).answer == q["gold"]
                         for q in test) / len(test)

    result = {
        "budget": BUDGET,
        "graph": {"entities": len(g.entities()), "triples": len(g.triples),
                  "relations": len(set(r for _, r, _ in g.triples))},
        "qa": {"total": len(allq), "dev": len(dev), "test": len(test),
               "by_hop": {str(k): sum(1 for q in allq if q["hops"] == k)
                          for k in (2, 3, 4)}},
        "methods": summary,
        "per_question": {k: v for k, v in methods.items()},
        "full_pipeline_rows": rows_full,
        "ga": {"hand_weights": DEFAULT_WEIGHTS, "best_weights": best["weights"],
               "history": ga.history, "gain": ga_gain,
               "small_sample": {"n_train": len(small_dev),
                                "weights": small_best["weights"],
                                "dev_acc": small_best["accuracy"],
                                "test_acc": small_test_acc}},
        "ml": {"train": clf_train, "test": clf_test,
               "weights": clf.weights(), "n_samples": len(y),
               "n_pos": int(sum(y))},
        "rules": rules.summary(),
        "hybrid_stats": {"llm_calls": h_full.llm_calls,
                         "llm_veto": h_full.llm_veto,
                         "ml_prune": h_full.ml_prune_cnt},
        "pipeline": pipe.summary(),
    }
    save_json("main.json", result)
    return result


if __name__ == "__main__":
    main()
