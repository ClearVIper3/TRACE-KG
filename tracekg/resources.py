# -*- coding: utf-8 -*-
"""resources.py —— 共享资源构建：搜索组件、证据检索、对比重排、支持度打分头。

集中提供训练/加载逻辑，供实验脚本、Web 服务与论文复现共用。
"""
import json
import random
from pathlib import Path

import numpy as np

from .kg import get_graph
from .qa import get_qa
from .heuristic import HeuristicStats, Heuristic, DEFAULT_WEIGHTS
from .ga import GA
from .ml import PathValueClassifier
from .rules import RuleEngine
from .hybrid import collect_training
from .evidence import (get_corpus, HybridRetriever, PairFeaturizer,
                       ContrastiveReranker, build_step_queries, filter_relative,
                       FEATURE_NAMES)
from .factcheck import (claims_from_path, corrupt_claim, CLAIM_KINDS,
                        SupportHead, claim_vector)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
ARTIFACTS_PATH = RESULTS_DIR / "artifacts.json"


# ================================================================ 搜索组件
def train_search_resources(g, dev, budget=25, pop_size=24, generations=25,
                           seed=2026, verbose=False):
    stats = HeuristicStats(g, dev)
    ga = GA(g, dev, stats, pop_size=pop_size, generations=generations,
            seed=seed, budget=budget)
    best = ga.run(verbose=verbose)
    h = Heuristic(g, stats, best["weights"])
    X, y = collect_training(g, dev, stats)
    clf = PathValueClassifier().fit(X, y)
    return {
        "stats": stats,
        "ga_best": best,
        "ga_history": ga.history,
        "heuristic": h,
        "classifier": clf,
        "clf_train_metrics": clf.evaluate(X, y),
        "n_train_samples": len(y),
        "n_pos": int(sum(y)),
        "ga_weights": best["weights"],
    }


# ================================================================ 证据资源
def build_evidence_resources(g, rebuild=False):
    docs, triple_to_doc = get_corpus(g, rebuild=rebuild)
    doc_by_id = {d["doc_id"]: d for d in docs}
    retriever = HybridRetriever(docs)
    featurizer = PairFeaturizer(g, docs)
    return {
        "docs": docs,
        "triple_to_doc": triple_to_doc,
        "doc_by_id": doc_by_id,
        "retriever": retriever,
        "featurizer": featurizer,
    }


def _step_dataset(g, questions, ev, k=10):
    docs = ev["docs"]
    retriever, featurizer = ev["retriever"], ev["featurizer"]
    steps = build_step_queries(g, docs, ev["triple_to_doc"], questions)
    Xs, ys, meta = [], [], []
    for item in steps:
        for st in item["steps"]:
            featurizer.set_context(st["current"])
            rel = set(st["relevant_docs"])
            for i, sc, b, c in retriever.search(st["query"], k=k):
                d = docs[i]
                Xs.append(featurizer.vector(st["query"], d, bm25=sc, cos=c,
                                            q=item["question"]))
                ys.append(1.0 if d["doc_id"] in rel else 0.0)
                meta.append({"qid": item["qid"], "step": st["step"],
                             "doc_id": d["doc_id"], "is_noise": d["is_noise"],
                             "relevant": d["doc_id"] in rel})
    return np.array(Xs), np.array(ys), steps, meta


def train_reranker(g, dev, ev, margin=1.0, lr=0.03, l2=1e-3, epochs=120,
                   seed=0, k=10):
    X, y, steps, meta = _step_dataset(g, dev, ev, k=k)
    rr = ContrastiveReranker(margin=margin, lr=lr, l2=l2, epochs=epochs,
                             seed=seed).fit(X, y)
    rr._train_meta = {"n_pairs": len(y), "n_pos": int(y.sum()),
                      "loss_curve": rr.loss_curve, "steps": len(steps)}
    return rr


def train_support_head(g, dev, ev, seed=42, n_random_per_claim=4):
    docs = ev["docs"]
    t2d = ev["triple_to_doc"]
    doc_by_id = ev["doc_by_id"]
    rng = random.Random(seed)
    clean_docs = [d for d in docs if not d["is_noise"]]
    noise_docs = [d for d in docs if d["is_noise"]]
    X, y = [], []
    for q in dev:
        for c in claims_from_path(g, q["start"], q["gold_path"]):
            ds = t2d.get((c["subject"], c["relation"], c["object"]))
            if not ds:
                continue
            pos = doc_by_id[ds[0]]
            X.append(claim_vector(g, c, pos))
            y.append(1.0)
            for kind in CLAIM_KINDS:
                cc, _ = corrupt_claim(g, c, kind, rng)
                X.append(claim_vector(g, cc, pos))
                y.append(0.0)
            # 随机负例：干净但无关 + 噪声文档
            n_r = max(1, n_random_per_claim // 2)
            for d2 in rng.sample(clean_docs, min(n_r, len(clean_docs))) + \
                    rng.sample(noise_docs, min(n_r, len(noise_docs))):
                if (d2["subject"], d2["relation"], d2["object"]) == \
                        (c["subject"], c["relation"], c["object"]):
                    continue
                X.append(claim_vector(g, c, d2))
                y.append(0.0)
    head = SupportHead().fit(X, y)
    head._train_meta = {"n_pairs": len(y), "n_pos": int(sum(y))}
    return head


def retrieve_evidence_step(st, q, ev, reranker, delta=0.6, topk=3, k=10):
    """对单个检索步骤打分、过滤，返回候选与保留证据。"""
    docs = ev["docs"]
    retriever, featurizer = ev["retriever"], ev["featurizer"]
    featurizer.set_context(st["current"])
    cand = retriever.search(st["query"], k=k)
    if not cand:
        return {"step": st["step"], "query": st["query"],
                "current": st["current"], "candidates": [],
                "kept": [], "relevant_docs": st.get("relevant_docs", [])}
    if reranker is not None:
        Xc = np.array([featurizer.vector(st["query"], docs[j], bm25=sc, cos=c, q=q)
                       for j, sc, b, c in cand])
        scores = reranker.score(Xc)
    else:
        scores = np.array([sc for _, sc, _, _ in cand])
    scored = []
    for (j, sc, b, c), s in zip(cand, scores):
        d = docs[j]
        scored.append((d["doc_id"], float(s), float(sc), d))
    # 相对阈值过滤：低于本步最高分 − δ 的丢弃
    order = sorted(scored, key=lambda x: -x[1])
    best = order[0][1]
    kept = [x for x in order if x[1] >= best - delta][:topk]
    kept_ids = {x[0] for x in kept}
    cand_out = []
    for did, s, bm, d in order:
        cand_out.append({
            "doc_id": did, "text": d["text"], "score": round(s, 4),
            "bm25": round(bm, 4), "kept": did in kept_ids,
            "is_noise": d["is_noise"], "noise_type": d["noise_type"],
            "subject": d["subject"], "relation": d["relation"],
            "object": d["object"],
        })
    kept_out = [x[3] for x in kept]
    return {"step": st["step"], "query": st["query"],
            "current": st["current"], "candidates": cand_out,
            "kept": kept_out, "relevant_docs": st.get("relevant_docs", []),
            "filtered_count": len(cand) - len(kept)}


def retrieve_path_evidence(q, path, ev, reranker, delta=0.6, topk=3, k=10):
    """沿一条推理路径逐步取证；返回 (evidence_docs, steps_detail)。"""
    doc_by_id = ev["doc_by_id"]
    cur = q["start"]
    evidence, detail, seen = [], [], set()
    for i, (rel, nxt) in enumerate(path):
        query = q["question"] if i == 0 else f"{cur} {q['answer_type']}"
        st = {"step": i, "current": cur, "query": query,
              "relevant_docs": []}
        info = retrieve_evidence_step(st, q, ev, reranker, delta=delta,
                                      topk=topk, k=k)
        detail.append(info)
        for d in info["kept"]:
            if d["doc_id"] not in seen:
                seen.add(d["doc_id"])
                evidence.append(d)
        cur = nxt
    return evidence, detail


# ================================================================ 持久化
def _arr(x):
    return np.asarray(x, dtype=float).tolist()


def save_artifacts(path=None, **parts):
    path = Path(path or ARTIFACTS_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(parts, f, ensure_ascii=False, indent=1)


def load_artifacts(path=None):
    path = Path(path or ARTIFACTS_PATH)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def reranker_from_dict(d):
    rr = ContrastiveReranker()
    rr.w = np.asarray(d["w"], dtype=float)
    rr.b = float(d["b"])
    rr.mu = np.asarray(d["mu"], dtype=float)
    rr.sigma = np.asarray(d["sigma"], dtype=float)
    return rr


def support_head_from_dict(d):
    h = SupportHead()
    h.w = np.asarray(d["w"], dtype=float)
    h.b = float(d["b"])
    h.mu = np.asarray(d["mu"], dtype=float)
    h.sigma = np.asarray(d["sigma"], dtype=float)
    return h


def classifier_from_dict(d):
    c = PathValueClassifier()
    c.w = np.asarray(d["w"], dtype=float)
    c.b = float(d["b"])
    c.mu = np.asarray(d["mu"], dtype=float)
    c.sigma = np.asarray(d["sigma"], dtype=float)
    c.loss_curve = []
    return c
