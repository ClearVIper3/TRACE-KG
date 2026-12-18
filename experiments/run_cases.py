# -*- coding: utf-8 -*-
"""整理论文与系统演示用的典型案例（含完整轨迹）。"""
from common import save_json, load_json

from tracekg.kg import get_graph
from tracekg.qa import get_qa
from tracekg.resources import train_search_resources
from tracekg.rules import RuleEngine
from tracekg.guard import GuardedSearcher
from tracekg.llm import MockLLM
from tracekg.pipeline import TraceKGPipeline, GUARD_DEFAULTS


def main():
    g = get_graph()
    allq, dev, test = get_qa()
    qmap = {q["qid"]: q for q in allq}
    res = train_search_resources(g, dev, budget=25, verbose=False)
    stats, h, clf = res["stats"], res["heuristic"], res["classifier"]
    rules = RuleEngine(g, stats)
    pipe = TraceKGPipeline()
    main_res = load_json("main.json")

    cases = {}

    # ---- 1) 4 跳干净样例：Q102 ----
    qid = "Q102"
    q = qmap[qid]
    out = pipe.answer(qid=qid, budget=25, search_eps=0.0, gen_eps=0.0,
                      include_trace=True)
    per = {m: next((r for r in rows if r["qid"] == qid), None)
           for m, rows in main_res["per_question"].items()}
    cases["clean_4hop"] = {
        "qid": qid, "question": q["question"], "gold": q["gold"],
        "gold_path": q["gold_path"], "hops": q["hops"],
        "pipeline": out,
        "method_compare": {m: {"expanded": r["expanded"], "correct": r["correct"],
                               "pred": r["pred"]}
                           for m, r in per.items() if r is not None},
    }

    # ---- 2) 护栏救援案例：Q011（无护栏答错，护栏答对）----
    qid = "Q011"
    q = qmap[qid]
    s_plain = GuardedSearcher(
        g, stats, h, rules=rules, classifier=clf,
        llm=MockLLM(g, stats, hallucination_rate=0.2, seed=0), gamma=2.0,
        protect_first_hop=False, protect_goal_type=False, double_check=False,
        conf_gate=0.0, replay=False, score_double_check=False)
    r_plain = s_plain.search(q, budget=25, record_trace=True)
    s_guard = GuardedSearcher(
        g, stats, h, rules=rules, classifier=clf,
        llm=MockLLM(g, stats, hallucination_rate=0.2, seed=0), gamma=2.0,
        **GUARD_DEFAULTS)
    r_guard = s_guard.search(q, budget=25, record_trace=True)
    out_guard = pipe.answer(qid=qid, budget=25, search_eps=0.2, gen_eps=0.0,
                            guard=True, include_trace=True)
    cases["guard_rescue"] = {
        "qid": qid, "question": q["question"], "gold": q["gold"],
        "gold_path": q["gold_path"],
        "plain": {
            "answer": r_plain.answer, "correct": r_plain.answer == q["gold"],
            "expanded": r_plain.expanded,
            "veto": s_plain.llm_veto, "calls": s_plain.llm_calls,
            "pruned": (r_plain.trace or {}).get("pruned", []),
            "expanded_trace": (r_plain.trace or {}).get("expanded", []),
        },
        "guard": {
            "answer": r_guard.answer, "correct": r_guard.answer == q["gold"],
            "expanded": r_guard.expanded,
            "veto": s_guard.llm_veto, "soft_veto": s_guard.llm_soft_veto,
            "disagree": s_guard.llm_disagree,
            "replayed_edges": s_guard.replayed_edges,
            "pruned": (r_guard.trace or {}).get("pruned", []),
            "expanded_trace": (r_guard.trace or {}).get("expanded", []),
        },
        "pipeline": out_guard,
    }

    # ---- 3) 幻觉校验与修复案例：Q056（生成幻觉 + 投毒证据）----
    qid = "Q056"
    q = qmap[qid]
    out_fc = pipe.answer(qid=qid, budget=25, search_eps=0.0, gen_eps=0.2,
                         seed=7, include_trace=False)
    cases["factcheck_repair"] = {
        "qid": qid, "question": q["question"], "gold": q["gold"],
        "gold_path": q["gold_path"], "pipeline": out_fc,
    }

    save_json("cases.json", cases)
    print("cases saved. clean answer:", cases["clean_4hop"]["pipeline"]["answer"],
          "| guard:", cases["guard_rescue"]["plain"]["answer"], "→",
          cases["guard_rescue"]["guard"]["answer"],
          "| factcheck raw→final:", out_fc["generation"]["raw_answer"], "→",
          out_fc["answer"])
    return cases


if __name__ == "__main__":
    main()
