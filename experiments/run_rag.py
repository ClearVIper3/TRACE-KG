# -*- coding: utf-8 -*-
"""实验四：对比式证据检索、重排与相对阈值过滤。"""
import numpy as np

from common import save_json

from tracekg.kg import get_graph
from tracekg.qa import get_qa
from tracekg.resources import (build_evidence_resources, train_reranker)
from tracekg.evidence import build_step_queries


def eval_variant(g, ev, rr, step_items, mode="rerank_filter", delta=0.6,
                 top_k=3, k=10):
    docs = ev["docs"]
    retriever, featurizer = ev["retriever"], ev["featurizer"]
    doc_by_id = ev["doc_by_id"]
    rows = []
    for item in step_items:
        q = item["question"]
        for st in item["steps"]:
            featurizer.set_context(st["current"])
            rel = set(st["relevant_docs"])
            cand = retriever.search(st["query"], k=k)
            Xc = np.array([featurizer.vector(st["query"], docs[j], bm25=sc, cos=c, q=q)
                           for j, sc, b, c in cand])
            scores = rr.score(Xc) if rr is not None else np.array([sc for _, sc, _, _ in cand])
            items = [(docs[j], float(s)) for (j, sc, b, c), s in zip(cand, scores)]
            if mode == "plain":
                final = items[:top_k]
                ranked = items
            elif mode == "rerank":
                ranked = sorted(items, key=lambda x: -x[1])
                final = ranked[:top_k]
            elif mode == "filter":
                best = max(s for _, s in items)
                ranked = sorted(items, key=lambda x: -x[1])
                final = [it for it in items if it[1] >= best - delta][:top_k]
            else:  # rerank_filter
                ranked = sorted(items, key=lambda x: -x[1])
                best = ranked[0][1]
                final = [it for it in ranked if it[1] >= best - delta][:top_k]
            final_ids = [d["doc_id"] for d, _ in final]
            ranks = [i + 1 for i, (d, _) in enumerate(ranked) if d["doc_id"] in rel]
            top10 = [docs[j] for j, _, _, _ in cand]
            noise_types = [d["noise_type"] for d, _ in final if d["is_noise"]]
            rows.append({
                "qid": item["qid"], "step": st["step"],
                "n_final": len(final),
                "noise_pollution": (sum(1 for d, _ in final if d["is_noise"]) /
                                    max(1, len(final))),
                "gold_hit": any(x in rel for x in final_ids),
                "hit10": any(doc_by_id[did]["doc_id"] in rel for did in
                             [d["doc_id"] for d in top10]),
                "mrr": (1.0 / min(ranks)) if ranks else 0.0,
                "filtered": len(cand) - len(final),
                "top10_noise": np.mean([d["is_noise"] for d in top10]),
                "noise_types": noise_types,
            })
    n = max(1, len(rows))
    return {
        "n_steps": len(rows),
        "top10_noise_ratio": float(np.mean([r["top10_noise"] for r in rows])),
        "candidate_hit10": float(np.mean([r["hit10"] for r in rows])),
        "top3_noise_pollution": float(np.mean([r["noise_pollution"] for r in rows])),
        "gold_hit_rate": float(np.mean([r["gold_hit"] for r in rows])),
        "mrr_at10": float(np.mean([r["mrr"] for r in rows])),
        "avg_filtered": float(np.mean([r["filtered"] for r in rows])),
        "avg_final_docs": float(np.mean([r["n_final"] for r in rows])),
        "noise_type_counts": {
            t: sum(1 for r in rows for nt in r["noise_types"] if nt == t)
            for t in sorted(set(nt for r in rows for nt in r["noise_types"]))
        },
        "rows": rows,
    }


def main():
    g = get_graph()
    allq, dev, test = get_qa()
    ev = build_evidence_resources(g)
    rr = train_reranker(g, dev, ev)
    print("reranker weights:", {k: round(v, 2) for k, v in rr.weights().items()})
    dev_steps = build_step_queries(g, ev["docs"], ev["triple_to_doc"], dev)
    test_steps = build_step_queries(g, ev["docs"], ev["triple_to_doc"], test)

    # --- delta 扫描（dev 选参，test 报告）---
    sweep_dev, sweep_test = {}, {}
    for dlt in (0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0):
        sd = eval_variant(g, ev, rr, dev_steps, "rerank_filter", dlt)
        st = eval_variant(g, ev, rr, test_steps, "rerank_filter", dlt)
        sweep_dev[str(dlt)] = {k: v for k, v in sd.items() if k != "rows"}
        sweep_test[str(dlt)] = {k: v for k, v in st.items() if k != "rows"}
        print(f"[dev] delta={dlt:.1f} pollution={sd['top3_noise_pollution']:.3f} "
              f"hit={sd['gold_hit_rate']:.3f} filtered={sd['avg_filtered']:.2f}")
    # 选择依据：在 dev 上最大化 F1 = 2·hit·(1-pollution)/(hit+1-pollution)
    def utility(m):
        h, p = m["gold_hit_rate"], m["top3_noise_pollution"]
        return 2 * h * (1 - p) / max(1e-9, h + 1 - p)
    best_delta = max(sweep_dev, key=lambda d: utility(sweep_dev[d]))
    print("chosen delta:", best_delta)

    variants = {}
    for name, mode, dlt in [
        ("通用RAG（BM25+TFIDF top3）", "plain", 0.6),
        ("+对比重排（top3）", "rerank", 0.6),
        ("+相对阈值过滤（不重排）", "filter", float(best_delta)),
        ("对比重排+过滤（TRACE-KG）", "rerank_filter", float(best_delta)),
    ]:
        m = eval_variant(g, ev, rr, test_steps, mode, dlt)
        variants[name] = {k: v for k, v in m.items() if k != "rows"}
        print(f"{name:<28} pollution={m['top3_noise_pollution']:.1%} "
              f"hit={m['gold_hit_rate']:.1%} mrr={m['mrr_at10']:.3f} "
              f"filtered={m['avg_filtered']:.2f}")
        if name.startswith("对比重排+过滤"):
            full_rows = m["rows"]

    out = {
        "corpus": {
            "n_docs": len(ev["docs"]),
            "n_clean": sum(1 for d in ev["docs"] if not d["is_noise"]),
            "n_noise": sum(1 for d in ev["docs"] if d["is_noise"]),
            "noise_counts": {
                t: sum(1 for d in ev["docs"] if d["noise_type"] == t)
                for t in sorted(set(d["noise_type"] for d in ev["docs"]))
            },
        },
        "reranker": {
            "weights": rr.weights(), "train_meta": rr._train_meta,
            "n_features": len(rr.w),
        },
        "delta_sweep_dev": sweep_dev,
        "delta_sweep_test": sweep_test,
        "chosen_delta": float(best_delta),
        "test": variants,
        "full_rows": full_rows,
        "n_dev_steps": sum(len(x["steps"]) for x in dev_steps),
        "n_test_steps": sum(len(x["steps"]) for x in test_steps),
    }
    save_json("rag.json", out)
    return out


if __name__ == "__main__":
    main()
