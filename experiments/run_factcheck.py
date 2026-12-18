# -*- coding: utf-8 -*-
"""实验五：claim 级幻觉检测、修正回路与不可答问题拒答。"""
import random

from common import save_json

from tracekg.kg import get_graph
from tracekg.qa import get_qa, TEMPLATES
from tracekg.rules import RuleEngine
from tracekg.resources import (train_search_resources, build_evidence_resources,
                               train_reranker, train_support_head,
                               retrieve_path_evidence)
from tracekg.guard import GuardedSearcher
from tracekg.llm import MockLLM
from tracekg.factcheck import (MockGenerator, ClaimVerifier)
from tracekg.pipeline import GUARD_DEFAULTS

EPS_LIST = [0.0, 0.1, 0.2, 0.3, 0.4]
DELTA = 0.4


def confusion(rows, key_pred="pred"):
    tp = sum(1 for r in rows if r["truth"] and r[key_pred])
    fp = sum(1 for r in rows if (not r["truth"]) and r[key_pred])
    fn = sum(1 for r in rows if r["truth"] and (not r[key_pred]))
    tn = sum(1 for r in rows if (not r["truth"]) and (not r[key_pred]))
    p = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * p * rec / max(1e-9, p + rec)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": p, "recall": rec, "f1": f1}


def eval_verifier_on_cases(g, cases, gen_eps, verifier, allow_kg=True,
                           label="verifier", seed=7):
    """cases: [(q, path, answer, evidence)]；在固定生成结果上评估某校验器。"""
    gen = MockGenerator(g, hallucination_rate=gen_eps, seed=seed)
    claim_rows, q_rows = [], []
    for q, path, answer, ev in cases:
        out = gen.generate(q, path, answer, evidence_docs=ev)
        vr = verifier.verify(out["claims"], ev)
        rep = verifier.repair(out["claims"], ev, q, allow_kg=allow_kg)
        for c, r in zip(out["claims"], vr):
            truth = bool(c.get("corrupted") or c.get("fabricated"))
            claim_rows.append({
                "truth": truth, "pred": bool(r["hallucinated"]),
                "grounded": bool(r["grounded"]), "kg_exact": bool(r["kg_exact"]),
                "claim": c.get("text", ""), "qid": q["qid"],
                "evidence_score": r["evidence_score"],
                "evidence_doc": r["evidence_doc"],
                "corruption": c.get("corruption"),
                "fabricated": c.get("fabricated", False),
            })
        q_rows.append({
            "qid": q["qid"], "gold": q["gold"],
            "raw_answer": out["answer"], "final_answer": rep["answer"],
            "raw_correct": out["answer"] == q["gold"],
            "final_correct": rep["answer"] == q["gold"],
            "abstain": rep["abstain"], "fixed": rep["fixed"],
            "unresolved": rep["unresolved"],
            "injected": out.get("injected", False),
            "unanswerable": out.get("unanswerable", False),
            "raw_text": out["text"],
        })
    cm = confusion(claim_rows)
    n = max(1, len(q_rows))
    grounded_true = [r["grounded"] for r in claim_rows if not r["truth"]]
    return {
        "label": label,
        "claims": {
            **cm,
            "n_claims": len(claim_rows),
            "n_corrupted": sum(1 for r in claim_rows if r["truth"]),
            "grounding_rate_true_claims": (sum(grounded_true) / len(grounded_true))
            if grounded_true else 0.0,
            "hallucinated_rate_before": sum(1 for r in claim_rows if r["truth"]) / max(1, len(claim_rows)),
        },
        "answer": {
            "accuracy_before": sum(1 for r in q_rows if r["raw_correct"]) / n,
            "accuracy_after": sum(1 for r in q_rows if r["final_correct"]) / n,
            "abstain_rate": sum(1 for r in q_rows if r["abstain"]) / n,
            "fixed_total": sum(r["fixed"] for r in q_rows),
            "unresolved_total": sum(r["unresolved"] for r in q_rows),
        },
        "claim_rows": claim_rows,
        "q_rows": q_rows,
    }


def build_unanswerable(g):
    """构造 24 道不可答问题（不存在的起始实体，覆盖 6 个模板）。"""
    out, qid = [], 1
    for ti, (s_type, a_type, hops, tmpl, tname) in enumerate(TEMPLATES):
        for j in range(4):
            if s_type == "论文":
                start = f"不存在的论文（No.{900 + ti * 10 + j}）"
            elif s_type == "作者":
                start = f"虚构作者{ti}{j}"
            else:
                start = f"虚构机构{ti}{j}"
            out.append({
                "qid": f"U{qid:03d}", "start": start, "start_type": s_type,
                "answer_type": a_type, "hops": hops, "budget": 4,
                "gold": None, "gold_path": [],
                "question": tmpl.format(s=start), "template": tname,
                "unanswerable": True,
            })
            qid += 1
    return out


def eval_unanswerable(g, unans, searcher, verifier, eps_list=(0.5, 1.0), seed=7):
    out = {}
    for eps in eps_list:
        gen = MockGenerator(g, hallucination_rate=eps, seed=seed)
        naive_fab = verified_ans = verified_abstain = 0
        n_claims = n_flagged = n_injected = 0
        for q in unans:
            r = searcher.search(q, budget=25)
            ev = []
            if r.answer is not None:
                ev, _ = retrieve_path_evidence(q, r.path, None, None) if False else ([], [])
            gout = gen.generate(q, r.path, r.answer, evidence_docs=ev)
            vr = verifier.verify(gout["claims"], ev)
            rep = verifier.repair(gout["claims"], ev, q)
            naive_fab += gout["answer"] is not None
            verified_ans += rep["answer"] is not None
            verified_abstain += rep["abstain"]
            n_claims += len(gout["claims"])
            n_flagged += sum(1 for x in vr if x["hallucinated"])
            n_injected += bool(gout.get("injected"))
        n = max(1, len(unans))
        out[str(eps)] = {
            "n": len(unans),
            "naive_fabrication_rate": naive_fab / n,
            "verified_answer_rate": verified_ans / n,
            "verified_abstain_rate": verified_abstain / n,
            "n_claims": n_claims,
            "n_flagged_claims": n_flagged,
            "injected_rate": n_injected / n,
        }
        print(f"[unanswerable] eps={eps}: naive_fab={naive_fab/n:.1%} "
              f"verified_ans={verified_ans/n:.1%} abstain={verified_abstain/n:.1%}")
    return out


def main():
    g = get_graph()
    allq, dev, test = get_qa()
    res = train_search_resources(g, dev, budget=25, verbose=False)
    stats, h, clf = res["stats"], res["heuristic"], res["classifier"]
    rules = RuleEngine(g, stats)
    ev = build_evidence_resources(g)
    rr = train_reranker(g, dev, ev)
    head = train_support_head(g, dev, ev)
    print("support head weights:", {k: round(v, 2) for k, v in head.weights().items()})

    # 1) 干净搜索 + 证据缓存
    llm = MockLLM(g, stats, hallucination_rate=0.0, seed=0)
    searcher = GuardedSearcher(g, stats, h, rules=rules, classifier=clf,
                               llm=llm, gamma=2.0, **GUARD_DEFAULTS)
    cases = []
    for q in test:
        r = searcher.search(q, budget=25, record_trace=False)
        evs = []
        if r.answer is not None:
            evs, _ = retrieve_path_evidence(q, r.path, ev, rr, delta=DELTA,
                                            topk=3, k=10)
        cases.append((q, r.path, r.answer, evs))
    print("cases:", len(cases), "clean acc:", sum(1 for q, p, a, e in cases if a == q["gold"]) / len(cases))

    # 2) 校验器对比（eps=0.2）
    out = {"delta": DELTA, "support_head": {"weights": head.weights(),
                                             "train_meta": head._train_meta},
           "verifier_compare": {}, "eps_sweep": {}}

    ver_ev_only = ClaimVerifier(g, head=head, tau=0.5, use_kg=False)
    ver_kg_only = ClaimVerifier(g, head=None, tau=0.5, use_kg=True)
    ver_full = ClaimVerifier(g, head=head, tau=0.5, use_kg=True)

    for label, ver, allow_kg in [
        ("无校验（直接输出生成结果）", None, None),
        ("仅证据校验（SupportHead+检索证据）", ver_ev_only, False),
        ("仅KG精确核验", ver_kg_only, True),
        ("TRACE-KG（证据+KG+修正回路）", ver_full, True),
    ]:
        if ver is None:
            # 直接输出：不做标记与修正
            gen = MockGenerator(g, hallucination_rate=0.2, seed=7)
            claim_rows, q_rows = [], []
            for q, path, answer, evs in cases:
                go = gen.generate(q, path, answer, evidence_docs=evs)
                for c in go["claims"]:
                    claim_rows.append({"truth": bool(c.get("corrupted") or c.get("fabricated")),
                                       "pred": False, "grounded": False,
                                       "kg_exact": False, "claim": c.get("text", ""),
                                       "qid": q["qid"], "evidence_score": 0.0,
                                       "evidence_doc": None,
                                       "corruption": c.get("corruption"),
                                       "fabricated": c.get("fabricated", False)})
                q_rows.append({"qid": q["qid"], "gold": q["gold"],
                               "raw_answer": go["answer"], "final_answer": go["answer"],
                               "raw_correct": go["answer"] == q["gold"],
                               "final_correct": go["answer"] == q["gold"],
                               "abstain": False, "fixed": 0, "unresolved": 0,
                               "injected": go.get("injected", False),
                               "unanswerable": False, "raw_text": go["text"]})
            cm = confusion(claim_rows)
            m = {"label": label,
                 "claims": {**cm, "n_claims": len(claim_rows),
                            "n_corrupted": sum(1 for r in claim_rows if r["truth"]),
                            "grounding_rate_true_claims": 0.0,
                            "hallucinated_rate_before": sum(1 for r in claim_rows if r["truth"]) / max(1, len(claim_rows))},
                 "answer": {"accuracy_before": sum(1 for r in q_rows if r["raw_correct"]) / len(q_rows),
                            "accuracy_after": sum(1 for r in q_rows if r["final_correct"]) / len(q_rows),
                            "abstain_rate": 0.0, "fixed_total": 0, "unresolved_total": 0},
                 "claim_rows": claim_rows, "q_rows": q_rows}
        else:
            m = eval_verifier_on_cases(g, cases, 0.2, ver, allow_kg=allow_kg, label=label)
        out["verifier_compare"][label] = {k: v for k, v in m.items()
                                          if k not in ("claim_rows", "q_rows")}
        print(f"{label:<34} P={m['claims']['precision']:.3f} R={m['claims']['recall']:.3f} "
              f"F1={m['claims']['f1']:.3f} acc {m['answer']['accuracy_before']:.3f}→"
              f"{m['answer']['accuracy_after']:.3f} abstain={m['answer']['abstain_rate']:.3f} "
              f"ground={m['claims']['grounding_rate_true_claims']:.3f}")
        if label.startswith("TRACE-KG"):
            out["full_eps0.2_claim_rows"] = m["claim_rows"]
            out["full_eps0.2_q_rows"] = m["q_rows"]

    # 3) 完整校验器随幻觉率 ε 的扫描
    for eps in EPS_LIST:
        m = eval_verifier_on_cases(g, cases, eps, ver_full, allow_kg=True,
                                   label=f"eps={eps}")
        out["eps_sweep"][str(eps)] = {k: v for k, v in m.items()
                                      if k not in ("claim_rows", "q_rows")}
        print(f"[full] eps={eps:.1f} P={m['claims']['precision']:.3f} "
              f"R={m['claims']['recall']:.3f} F1={m['claims']['f1']:.3f} "
              f"acc {m['answer']['accuracy_before']:.3f}→{m['answer']['accuracy_after']:.3f} "
              f"fixed={m['answer']['fixed_total']} ground={m['claims']['grounding_rate_true_claims']:.3f}")

    # 4) 证据被投毒案例（仅证据校验的漏检）
    ev_rows = out.get("verifier_compare", {}).get(
        "仅证据校验（SupportHead+检索证据）", {})
    poisoned = []
    if ev_rows:
        # 重新获取 evidence-only 的 claim rows
        m_ev = eval_verifier_on_cases(g, cases, 0.2, ver_ev_only, allow_kg=False,
                                      label="ev")
        for r in m_ev["claim_rows"]:
            if r["truth"] and not r["pred"]:
                poisoned.append({"qid": r["qid"], "claim": r["claim"],
                                 "evidence_doc": r["evidence_doc"],
                                 "evidence_score": r["evidence_score"]})
    out["evidence_only_false_negatives"] = poisoned[:10]
    print("evidence-only FN count:", len(poisoned))

    # 5) 不可答问题
    unans = build_unanswerable(g)
    out["unanswerable"] = eval_unanswerable(g, unans, searcher, ver_full,
                                            eps_list=(0.5, 1.0), seed=7)

    save_json("factcheck.json", out)
    return out


if __name__ == "__main__":
    main()
