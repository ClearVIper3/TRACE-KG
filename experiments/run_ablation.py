# -*- coding: utf-8 -*-
"""实验六：端到端组合消融与效率分解。

在“搜索引导幻觉 ε=0.2 + 生成幻觉 ε=0.2”的组合压力场景下，逐层叠加组件：
    A. A*(GA h) + 无校验生成
    B. Hybrid（无护栏）+ 无校验生成
    C. Hybrid + TRACE-KG 护栏 + 无校验生成
    D. TRACE-KG（护栏 + 对比式 RAG + 证据/KG 校验 + 修正回路）
并比较“通用 RAG 证据”与“对比式 RAG 证据”对 grounding / 证据校验的影响。
"""
import time

from common import save_json

from tracekg.kg import get_graph
from tracekg.qa import get_qa
from tracekg.rules import RuleEngine
from tracekg.heuristic import Heuristic
from tracekg.resources import (train_search_resources, build_evidence_resources,
                               train_reranker, train_support_head,
                               retrieve_path_evidence)
from tracekg.guard import GuardedSearcher
from tracekg.llm import MockLLM
from tracekg.factcheck import MockGenerator, ClaimVerifier
from tracekg.pipeline import GUARD_DEFAULTS, TraceKGPipeline
from tracekg.search import astar
from tracekg.evidence import build_step_queries


def _gen_no_verify(g, cases, eps=0.2, seed=7):
    gen = MockGenerator(g, hallucination_rate=eps, seed=seed)
    n_claims = n_bad = n_correct = 0
    n = len(cases)
    for q, path, ans in cases:
        out = gen.generate(q, path, ans)
        n_correct += out["answer"] == q["gold"]
        for c in out["claims"]:
            n_claims += 1
            if c.get("corrupted") or c.get("fabricated"):
                n_bad += 1
    return {"accuracy": n_correct / n, "claim_false_rate": n_bad / max(1, n_claims),
            "n_claims": n_claims, "n_false": n_bad}


def _evidence_grounding(g, cases, verifier, ev_docs_list):
    """在给定证据列表下，统计真 claim 的证据支撑率。"""
    gen = MockGenerator(g, hallucination_rate=0.0, seed=7)
    n_true = grounded = 0
    for (q, path, ans), evs in zip(cases, ev_docs_list):
        out = gen.generate(q, path, ans, evidence_docs=evs)
        vr = verifier.verify(out["claims"], evs)
        for x in vr:
            n_true += 1
            grounded += x["grounded"]
    return {"n_claims": n_true, "grounding_rate": grounded / max(1, n_true)}


def main():
    g = get_graph()
    allq, dev, test = get_qa()
    res = train_search_resources(g, dev, budget=25, verbose=False)
    stats, h, clf = res["stats"], res["heuristic"], res["classifier"]
    rules = RuleEngine(g, stats)
    ev = build_evidence_resources(g)
    rr = train_reranker(g, dev, ev)
    head = train_support_head(g, dev, ev)
    verifier = ClaimVerifier(g, head=head, tau=0.5, use_kg=True)
    gen_eps = 0.2
    search_eps = 0.2

    # ---- 缓存三种配置的搜索路径 ----
    t0 = time.perf_counter()
    paths_A = []
    for q in test:
        r = astar(g, q, h, budget=25)
        paths_A.append((q, r.path, r.answer))
    ms_A = (time.perf_counter() - t0) * 1000 / len(test)

    llm_plain = MockLLM(g, stats, hallucination_rate=search_eps, seed=0)
    s_plain = GuardedSearcher(g, stats, h, rules=rules, classifier=clf,
                              llm=llm_plain, gamma=2.0,
                              protect_first_hop=False, protect_goal_type=False,
                              double_check=False, conf_gate=0.0, replay=False,
                              score_double_check=False)
    t0 = time.perf_counter()
    paths_B = []
    for q in test:
        r = s_plain.search(q, budget=25)
        paths_B.append((q, r.path, r.answer))
    ms_B = (time.perf_counter() - t0) * 1000 / len(test)

    llm_guard = MockLLM(g, stats, hallucination_rate=search_eps, seed=0)
    s_guard = GuardedSearcher(g, stats, h, rules=rules, classifier=clf,
                              llm=llm_guard, gamma=2.0, **GUARD_DEFAULTS)
    t0 = time.perf_counter()
    paths_C = []
    for q in test:
        r = s_guard.search(q, budget=25)
        paths_C.append((q, r.path, r.answer))
    ms_C = (time.perf_counter() - t0) * 1000 / len(test)

    out = {"regime": {"search_eps": search_eps, "gen_eps": gen_eps,
                      "budget": 25, "n_test": len(test)}, "configs": {}}

    # ---- 对照组：只生成、不校验 ----
    for name, cases, ms in [
        ("A* (GA h) + 无校验生成", paths_A, ms_A),
        ("Hybrid（无护栏）+ 无校验生成", paths_B, ms_B),
        ("Hybrid + 护栏 + 无校验生成", paths_C, ms_C),
    ]:
        m = _gen_no_verify(g, cases, eps=gen_eps)
        m["search_ms"] = ms
        m["total_ms"] = ms
        out["configs"][name] = m
        print(f"{name:<32} acc={m['accuracy']:.3f} false_claim={m['claim_false_rate']:.3f}")

    # ---- TRACE-KG 完整流水线 ----
    pipe = TraceKGPipeline()
    kg_set = set(g.triples)
    t0 = time.perf_counter()
    rows = []
    for q in test:
        o = pipe.answer(qid=q["qid"], budget=25, search_eps=search_eps,
                        gen_eps=gen_eps, guard=True, include_trace=False)
        rc = o.get("repaired_claims", [])
        n_false_after = sum(
            1 for c in rc
            if (c["subject"], c["relation"], c["object"]) not in kg_set
            or c.get("negated"))
        rows.append({
            "qid": q["qid"], "correct": o["answer"] == q["gold"],
            "abstain": o["abstain"], "expanded": o["search"]["expanded"],
            "grounding": o["verification"]["grounding_rate"],
            "repaired": o["verification"]["repaired"],
            "unresolved": o["verification"]["unresolved"],
            "n_claims_after": len(rc), "n_false_after": n_false_after,
            "timing": o["timing"],
        })
    total_ms = (time.perf_counter() - t0) * 1000 / len(test)
    n = len(rows)
    cfg_D = {
        "accuracy": sum(r["correct"] for r in rows) / n,
        "abstain_rate": sum(r["abstain"] for r in rows) / n,
        "avg_expanded": sum(r["expanded"] for r in rows) / n,
        "avg_grounding": sum(r["grounding"] for r in rows) / n,
        "claim_false_rate": sum(r["n_false_after"] for r in rows)
        / max(1, sum(r["n_claims_after"] for r in rows)),
        "n_claims_after": sum(r["n_claims_after"] for r in rows),
        "n_false_after": sum(r["n_false_after"] for r in rows),
        "repaired_total": sum(r["repaired"] for r in rows),
        "unresolved_total": sum(r["unresolved"] for r in rows),
        "search_ms": sum(r["timing"]["search_ms"] for r in rows) / n,
        "evidence_ms": sum(r["timing"]["evidence_ms"] for r in rows) / n,
        "verify_ms": sum(r["timing"]["verify_ms"] for r in rows) / n,
        "total_ms": total_ms,
    }
    out["configs"]["TRACE-KG（护栏+对比RAG+校验修正）"] = cfg_D
    print(f"TRACE-KG full                    acc={cfg_D['accuracy']:.3f} "
          f"ground={cfg_D['avg_grounding']:.3f} total_ms={cfg_D['total_ms']:.1f}")

    # ---- 证据质量影响：通用 RAG top3 vs 对比式 RAG ----
    # 通用 RAG：BM25+TFIDF 顺序 top3，不重排/不过滤
    steps_all = build_step_queries(g, ev["docs"], ev["triple_to_doc"], test)
    step_map = {x["qid"]: x["steps"] for x in steps_all}
    doc_by_id = ev["doc_by_id"]
    ev_generic, ev_contrastive = [], []
    for q, path, ans in paths_C:
        if ans is None:
            ev_generic.append([]); ev_contrastive.append([]); continue
        # generic
        generic, seen = [], set()
        for st in step_map[q["qid"]]:
            cand = ev["retriever"].search(st["query"], k=10)
            for j, sc, b, c in cand[:3]:
                d = ev["docs"][j]
                if d["doc_id"] not in seen:
                    seen.add(d["doc_id"]); generic.append(d)
        ev_generic.append(generic)
        # contrastive
        con, _ = retrieve_path_evidence(q, path, ev, rr, delta=0.4, topk=3, k=10)
        ev_contrastive.append(con)
    g_generic = _evidence_grounding(g, paths_C, verifier, ev_generic)
    g_contrast = _evidence_grounding(g, paths_C, verifier, ev_contrastive)
    # 通用 RAG 引入的噪声文档率
    def noise_ratio(evlist):
        tot = sum(len(x) for x in evlist)
        noise = sum(1 for x in evlist for d in x if d["is_noise"])
        return noise / max(1, tot)
    out["evidence_compare"] = {
        "generic_RAG": {**g_generic, "noise_ratio": noise_ratio(ev_generic)},
        "contrastive_RAG": {**g_contrast, "noise_ratio": noise_ratio(ev_contrastive)},
    }
    print("evidence compare:", out["evidence_compare"])

    save_json("ablation.json", out)
    return out


if __name__ == "__main__":
    main()
