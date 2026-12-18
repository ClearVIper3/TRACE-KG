# -*- coding: utf-8 -*-
"""实验三：小样本结构校准 / 特征分布校准 / 置信度校准。"""
import random

import numpy as np

from common import save_json

from tracekg.kg import get_graph
from tracekg.qa import get_qa
from tracekg.qa_transfer import get_transfer_benchmark, NOVEL_TEMPLATES
from tracekg.heuristic import Heuristic, DEFAULT_WEIGHTS
from tracekg.ga import GA
from tracekg.search import astar
from tracekg.resources import train_search_resources
from tracekg.calibration import (TemplateStatBank, few_shot_stats,
                                 FeatureBank, FeatureCalibrator,
                                 collect_feature_stats, adapt_classifier,
                                 PlattCalibrator)
from tracekg.ml import PathValueClassifier
from tracekg.hybrid import collect_training
from tracekg.llm import MockLLM
from tracekg.rules import RuleEngine
from tracekg.guard import GuardedSearcher
from tracekg.metrics import ece, brier, nll, auroc, calibration_curve, risk_coverage


# ---------------------------------------------------------------- 工具
def eval_search(g, qs, h, budget=25):
    rows = []
    for q in qs:
        r = astar(g, q, h, budget=budget)
        rows.append({"qid": q["qid"], "template": q["template"], "hops": q["hops"],
                     "correct": r.answer == q["gold"], "expanded": r.expanded,
                     "steps": r.steps, "redundant": r.redundant_ratio,
                     "answer": r.answer})
    return rows


def summarize_rows(rows):
    n = max(1, len(rows))
    return {
        "n": len(rows),
        "accuracy": sum(r["correct"] for r in rows) / n,
        "avg_expanded": sum(r["expanded"] for r in rows) / n,
        "avg_steps": sum(r["steps"] for r in rows) / n,
        "redundant_ratio": sum(r["redundant"] for r in rows) / n,
        "by_template": {
            t: {
                "n": sum(1 for r in rows if r["template"] == t),
                "accuracy": sum(1 for r in rows if r["template"] == t and r["correct"])
                / max(1, sum(1 for r in rows if r["template"] == t)),
                "avg_expanded": sum(r["expanded"] for r in rows if r["template"] == t)
                / max(1, sum(1 for r in rows if r["template"] == t)),
            } for t in sorted(set(r["template"] for r in rows))
        },
    }


def sample_support(nsupp, k, seed):
    rng = random.Random(seed)
    sup = []
    for t in NOVEL_TEMPLATES:
        pool = [q for q in nsupp if q["template"] == t]
        sup += rng.sample(pool, min(k, len(pool)))
    return sup


def clf_node_metrics(g, clf, qs, stats):
    Xt, yt = collect_training(g, qs, stats)
    Xt, yt = np.asarray(Xt, dtype=float), np.asarray(yt, dtype=float)
    p = clf.predict_proba(Xt)
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (yt == 1)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {"precision": prec, "recall": rec, "f1": f1,
            "n": len(yt), "n_pos": int(yt.sum())}


# ---------------------------------------------------------------- A. 结构校准
def part_structural(g, bench, stats, h_base_weights, bank, lam=1.0):
    nsupp, nte = bench["novel_supp"], bench["novel_test"]
    out = {"lam": lam, "budget": 25, "budgets": {}, "lambda_sweep": {}}
    # 手工 h / 零样本 GA h
    h_hand = Heuristic(g, stats, DEFAULT_WEIGHTS)
    out["hand_h"] = summarize_rows(eval_search(g, nte, h_hand, 25))
    out["zero_shot"] = summarize_rows(
        eval_search(g, nte, Heuristic(g, stats, h_base_weights), 25))
    out["zero_shot_tight"] = summarize_rows(
        eval_search(g, nte, Heuristic(g, stats, h_base_weights), 12))

    for budget in (25, 12):
        curves = []
        for k in (0, 1, 2, 4, 6):
            seeds = [0] if k in (0, 6) else list(range(5))
            accs, exps, steps, reds = [], [], [], []
            for sd in seeds:
                if k == 0:
                    h = Heuristic(g, stats, h_base_weights)
                    rows = eval_search(g, nte, h, budget)
                else:
                    sup = sample_support(nsupp, k, sd)
                    rows = []
                    for q in nte:
                        sup_t = [x for x in sup if x["template"] == q["template"]]
                        st = few_shot_stats(g, bench["base_dev"], sup_t, q,
                                            bank=bank, k_neighbors=2, lam=lam)
                        h = Heuristic(g, st, h_base_weights)
                        r = astar(g, q, h, budget=budget)
                        rows.append({"qid": q["qid"], "template": q["template"],
                                     "hops": q["hops"],
                                     "correct": r.answer == q["gold"],
                                     "expanded": r.expanded, "steps": r.steps,
                                     "redundant": r.redundant_ratio,
                                     "answer": r.answer})
                s = summarize_rows(rows)
                accs.append(s["accuracy"]); exps.append(s["avg_expanded"])
                steps.append(s["avg_steps"]); reds.append(s["redundant_ratio"])
                if budget == 25 and k == 2 and sd == 0:
                    out["rows_k2"] = rows
            curves.append({
                "k": k, "n_seeds": len(seeds),
                "accuracy": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
                "avg_expanded": float(np.mean(exps)), "avg_expanded_std": float(np.std(exps)),
                "avg_steps": float(np.mean(steps)),
                "redundant_ratio": float(np.mean(reds)),
            })
            print(f"[struct] budget={budget} k={k} acc={curves[-1]['accuracy']:.3f}"
                  f"±{curves[-1]['accuracy_std']:.3f} exp={curves[-1]['avg_expanded']:.2f}")
        out["budgets"][str(budget)] = curves

    # 收缩强度 λ 敏感性（k=1,2,4）
    for lam2 in (0.5, 1.0, 2.0):
        row = {}
        for k in (1, 2, 4):
            sup = sample_support(nsupp, k, 0)
            rows = []
            for q in nte:
                sup_t = [x for x in sup if x["template"] == q["template"]]
                st = few_shot_stats(g, bench["base_dev"], sup_t, q,
                                    bank=bank, k_neighbors=2, lam=lam2)
                r = astar(g, q, Heuristic(g, st, h_base_weights), budget=25)
                rows.append({"correct": r.answer == q["gold"],
                             "expanded": r.expanded})
            row[str(k)] = {"accuracy": sum(x["correct"] for x in rows) / len(rows),
                           "avg_expanded": sum(x["expanded"] for x in rows) / len(rows)}
        out["lambda_sweep"][str(lam2)] = row
    return out


# ---------------------------------------------------------------- B. 特征校准
def part_feature(g, bench, stats, clf):
    nsupp, nte = bench["novel_supp"], bench["novel_test"]
    bank = FeatureBank(g, bench["base_dev"], stats)
    cal = FeatureCalibrator(bank, k_neighbors=2, lam_mean=2.0, lam_var=2.0)
    out = {}

    def macro_metrics(clf_obj):
        per = {t: clf_node_metrics(g, clf_obj,
                                   [q for q in nte if q["template"] == t], stats)
               for t in NOVEL_TEMPLATES}
        return {
            "macro_f1": float(np.mean([v["f1"] for v in per.values()])),
            "macro_recall": float(np.mean([v["recall"] for v in per.values()])),
            "macro_precision": float(np.mean([v["precision"] for v in per.values()])),
            "per_template": per,
        }

    out["base"] = macro_metrics(clf)
    print(f"[feature] base macro-F1={out['base']['macro_f1']:.3f}")
    curves = []
    for k in (1, 2, 4, 6):
        seeds = [0] if k == 6 else list(range(3))
        agg = {"f1": [], "recall": [], "precision": [], "f1_adapt": [],
               "recall_adapt": [], "precision_adapt": []}
        for sd in seeds:
            sup = sample_support(nsupp, k, sd)
            per_adapt = {}
            for t in NOVEL_TEMPLATES:
                sup_t = [x for x in sup if x["template"] == t]
                mu, sigma = cal.calibrate(sup_t[0], sup_t)
                Xs, ys = collect_training(g, sup_t, stats)
                c2 = adapt_classifier(clf, Xs, ys, mu, sigma, lam=0.1)
                per_adapt[t] = clf_node_metrics(
                    g, c2, [q for q in nte if q["template"] == t], stats)
            agg["f1_adapt"].append(np.mean([v["f1"] for v in per_adapt.values()]))
            agg["recall_adapt"].append(np.mean([v["recall"] for v in per_adapt.values()]))
            agg["precision_adapt"].append(np.mean([v["precision"] for v in per_adapt.values()]))
        curves.append({
            "k": k,
            "macro_f1": float(np.mean(agg["f1_adapt"])),
            "macro_f1_std": float(np.std(agg["f1_adapt"])),
            "macro_recall": float(np.mean(agg["recall_adapt"])),
            "macro_precision": float(np.mean(agg["precision_adapt"])),
        })
        print(f"[feature] k={k} adapt macro-F1={curves[-1]['macro_f1']:.3f}")
    out["adapt_curves"] = curves
    out["lam"] = 0.1
    return out


# ---------------------------------------------------------------- C. 置信校准
def _run_plain_hybrid(g, qs, stats, h, clf, rules, eps=0.2, budget=25, seed=0):
    llm = MockLLM(g, stats, hallucination_rate=eps, seed=seed)
    s = GuardedSearcher(g, stats, h, rules=rules, classifier=clf, llm=llm,
                        gamma=2.0, protect_first_hop=False,
                        protect_goal_type=False, double_check=False,
                        conf_gate=0.0, replay=False, score_double_check=False)
    rows = []
    for q in qs:
        r = s.search(q, budget=budget)
        rows.append({
            "qid": q["qid"], "correct": r.answer == q["gold"],
            "raw_conf": float((r.meta or {}).get("path_llm_mean", 0.0)),
            "found": r.answer is not None,
            "expanded": r.expanded,
        })
    return rows


def part_confidence(g, dev, test, stats, h, clf, rules):
    eps, budget = 0.2, 25
    trows = _run_plain_hybrid(g, test, stats, h, clf, rules, eps, budget)
    drows = _run_plain_hybrid(g, dev, stats, h, clf, rules, eps, budget)
    y = [1.0 if r["correct"] else 0.0 for r in trows]
    raw = [r["raw_conf"] for r in trows]
    dy = [1.0 if r["correct"] else 0.0 for r in drows]
    draw = [r["raw_conf"] for r in drows]

    # 5 折交叉验证选择正则强度（只用 dev，不看 test）
    regs = [0.5, 1.0, 2.0, 5.0, 10.0]
    cv = {}
    idx = list(range(len(dy)))
    for reg in regs:
        fold_scores = []
        for fold in range(5):
            val = [i for i in idx if i % 5 == fold]
            tr = [i for i in idx if i % 5 != fold]
            cal = PlattCalibrator(reg=reg).fit([draw[i] for i in tr],
                                               [dy[i] for i in tr])
            pred = cal.predict([draw[i] for i in val])
            fold_scores.append(ece([dy[i] for i in val], pred, n_bins=6))
        cv[str(reg)] = float(np.mean(fold_scores))
    best_reg = float(min(cv, key=cv.get))
    print(f"[conf] CV reg={best_reg} cv={cv}")

    curves = []
    rng = random.Random(42)
    for k in (0, 1, 2, 4, 8, 16, 32, 48):
        seeds = [0] if k in (0, 48) else list(range(10))
        eces, briers, nlls, aurocs = [], [], [], []
        for sd in seeds:
            if k == 0:
                pred = raw
            else:
                rr = random.Random(1000 + sd)
                idx_s = rr.sample(range(len(dy)), k)
                cal = PlattCalibrator(reg=best_reg).fit(
                    [draw[i] for i in idx_s], [dy[i] for i in idx_s])
                pred = cal.predict(raw)
            eces.append(ece(y, pred)); briers.append(brier(y, pred))
            nlls.append(nll(y, pred)); aurocs.append(auroc(y, pred))
        curves.append({
            "k": k, "reg": best_reg,
            "ece": float(np.mean(eces)), "ece_std": float(np.std(eces)),
            "brier": float(np.mean(briers)), "brier_std": float(np.std(briers)),
            "nll": float(np.mean(nlls)), "auroc": float(np.mean(aurocs)),
        })
        print(f"[conf] k={k:>2} ECE={curves[-1]['ece']:.3f} "
              f"Brier={curves[-1]['brier']:.3f} NLL={curves[-1]['nll']:.3f}")

    # 可靠性曲线与风险-覆盖：raw vs k=16 校准
    k_ref = 16
    rr = random.Random(1000)
    idx_s = rr.sample(range(len(dy)), k_ref)
    cal_ref = PlattCalibrator(reg=best_reg).fit([draw[i] for i in idx_s],
                                                [dy[i] for i in idx_s])
    pred_ref = cal_ref.predict(raw)
    out = {
        "regime": {"eps": eps, "budget": budget, "n_dev": len(dev),
                   "n_test": len(test), "acc_dev": float(np.mean(dy)),
                   "acc_test": float(np.mean(y))},
        "cv": cv, "best_reg": best_reg,
        "curves": curves,
        "raw": {"ece": ece(y, raw, n_bins=8), "brier": brier(y, raw),
                "nll": nll(y, raw), "auroc": auroc(y, raw),
                "curve": calibration_curve(y, raw, n_bins=8),
                "risk_coverage": risk_coverage(y, raw)},
        "calibrated_k16": {"ece": ece(y, pred_ref, n_bins=8),
                           "brier": brier(y, pred_ref), "nll": nll(y, pred_ref),
                           "auroc": auroc(y, pred_ref),
                           "curve": calibration_curve(y, pred_ref, n_bins=8),
                           "risk_coverage": risk_coverage(y, pred_ref),
                           "a": cal_ref.a, "b": cal_ref.b,
                           "thresholds": {"p>=0.5 coverage": float(np.mean(np.array(pred_ref) >= 0.5)),
                                          "p>=0.7 coverage": float(np.mean(np.array(pred_ref) >= 0.7)),
                                          "p>=0.7 selective_acc": float(np.mean(
                                              [yy for yy, pp in zip(y, pred_ref) if pp >= 0.7] or [0]))}},
        "rows": [{"qid": r["qid"], "correct": r["correct"],
                  "raw_conf": r["raw_conf"], "cal_conf": float(p)}
                 for r, p in zip(trows, pred_ref)],
    }
    return out


def main():
    g = get_graph()
    allq, dev, test = get_qa()
    bench = get_transfer_benchmark(g)
    print({k: len(v) for k, v in bench.items()})

    # 基模板资源
    base_res = train_search_resources(g, bench["base_dev"], budget=25,
                                      verbose=False)
    stats = base_res["stats"]
    h_weights = base_res["ga_weights"]
    clf = base_res["classifier"]
    bank = TemplateStatBank(g, bench["base_dev"])
    print("base GA weights:", {k: round(v, 2) for k, v in h_weights.items()})

    out = {
        "benchmark": {k: len(v) for k, v in bench.items()},
        "base_ga_weights": h_weights,
        "base_classifier_train": base_res["clf_train_metrics"],
        "structural": part_structural(g, bench, stats, h_weights, bank,
                                      lam=1.0),
        "feature": part_feature(g, bench, stats, clf),
    }

    # 置信校准用完整的 120 题基准（dev 48 / test 72）
    full_res = train_search_resources(g, dev, budget=25, verbose=False)
    out["confidence"] = part_confidence(
        g, dev, test, full_res["stats"], full_res["heuristic"],
        full_res["classifier"], RuleEngine(g, full_res["stats"]))

    save_json("fewshot.json", out)
    return out


if __name__ == "__main__":
    main()
