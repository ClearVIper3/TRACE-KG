# -*- coding: utf-8 -*-
"""实验二：大模型幻觉鲁棒性与护栏消融。"""
import time

from common import save_json, stats_of, by_hop

from tracekg.kg import get_graph
from tracekg.qa import get_qa
from tracekg.heuristic import HeuristicStats
from tracekg.rules import RuleEngine
from tracekg.ml import PathValueClassifier
from tracekg.hybrid import collect_training
from tracekg.llm import MockLLM
from tracekg.guard import GuardedSearcher
from tracekg.resources import train_search_resources

BUDGET = 25
EPS_LIST = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40]

VARIANTS = {
    "Hybrid(无护栏)": dict(),
    "+权限保护": dict(protect_first_hop=True, protect_goal_type=True),
    "+双重校验": dict(protect_first_hop=True, protect_goal_type=True,
                  double_check=True),
    "+置信分级": dict(protect_first_hop=True, protect_goal_type=True,
                  double_check=True, conf_gate=0.75),
    "TRACE-KG Guard": dict(protect_first_hop=True, protect_goal_type=True,
                           double_check=True, conf_gate=0.75, replay=True),
}


def run_variant(g, stats, h, clf, rules, qs, eps, kw):
    llm = MockLLM(g, stats, hallucination_rate=eps, seed=0)
    s = GuardedSearcher(g, stats, h, rules=rules, classifier=clf, llm=llm,
                        gamma=2.0, **kw)
    rows = []
    for q in qs:
        t0 = time.perf_counter()
        r = s.search(q, budget=BUDGET, record_trace=False)
        ms = (time.perf_counter() - t0) * 1000.0
        meta = r.meta or {}
        rows.append({
            "qid": q["qid"], "template": q["template"], "hops": q["hops"],
            "gold": q["gold"], "pred": r.answer,
            "correct": r.answer == q["gold"],
            "expanded": r.expanded, "steps": r.steps,
            "redundant": r.redundant_ratio, "ms": ms,
            "none": r.answer is None,
            "replay_used": bool(meta.get("replay_used")),
            "llm_calls": s.llm_calls, "llm_veto": s.llm_veto,
            "soft_veto": s.llm_soft_veto, "disagree": s.llm_disagree,
            "replayed_edges": s.replayed_edges,
            "injected": getattr(llm, "injected", 0),
        })
    meta_sum = {
        "llm_veto": s.llm_veto, "soft_veto": s.llm_soft_veto,
        "disagree": s.llm_disagree, "replay_used": s.replay_used,
        "replayed_edges": s.replayed_edges,
        "injected": getattr(llm, "injected", 0),
    }
    return rows, meta_sum


def main():
    g = get_graph()
    allq, dev, test = get_qa()
    res = train_search_resources(g, dev, budget=BUDGET, verbose=False)
    stats, h, clf = res["stats"], res["heuristic"], res["classifier"]
    rules = RuleEngine(g, stats)

    out = {"budget": BUDGET, "eps_list": EPS_LIST, "variants": {},
           "per_question": {}}
    for vname, kw in VARIANTS.items():
        curves = []
        for eps in EPS_LIST:
            rows, msum = run_variant(g, stats, h, clf, rules, test, eps, kw)
            s = stats_of(rows)
            s["eps"] = eps
            s["none_rate"] = sum(r["none"] for r in rows) / len(rows)
            s["stats"] = msum
            s["by_hop"] = by_hop(rows)
            curves.append(s)
            print(f"{vname:<14} eps={eps:.2f} acc={s['accuracy']:.1%} "
                  f"exp={s['avg_expanded']:.2f} none={s['none_rate']:.1%} "
                  f"veto={msum['llm_veto']} soft={msum['soft_veto']} "
                  f"disagree={msum['disagree']} replay={msum['replay_used']}")
            if vname == "TRACE-KG Guard" and abs(eps - 0.20) < 1e-9:
                out["per_question"]["guard_eps0.2"] = rows
            if vname == "TRACE-KG Guard" and abs(eps - 0.40) < 1e-9:
                out["per_question"]["guard_eps0.4"] = rows
            if vname == "Hybrid(无护栏)" and abs(eps - 0.20) < 1e-9:
                out["per_question"]["plain_eps0.2"] = rows
        out["variants"][vname] = curves

    # 救援案例：无护栏错、完整护栏对（eps=0.2）
    plain = {r["qid"]: r for r in out["per_question"]["plain_eps0.2"]}
    guards = {r["qid"]: r for r in out["per_question"]["guard_eps0.2"]}
    rescued = [qid for qid in plain
               if (not plain[qid]["correct"]) and guards[qid]["correct"]]
    out["rescued_qids_eps0.2"] = rescued
    print("rescued qids (eps0.2):", rescued[:10], "count", len(rescued))
    save_json("guard.json", out)
    return out


if __name__ == "__main__":
    main()
