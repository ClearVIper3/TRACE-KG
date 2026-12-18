# -*- coding: utf-8 -*-
"""pipeline.py —— TRACE-KG 统一推理流水线

    问题 → 解析 → 受护栏的混合搜索（A*/MCTS + GA 启发 + 规则 + 学习评估器 + LLM）
        → 沿路径的对比式证据检索（重排 + 相对阈值过滤）
        → 解释生成（可注入幻觉） → claim 级事实校验与修正 → 答案/拒答 + 置信度

系统前端与所有端到端实验都通过本模块调用，保证“论文—实验—系统”口径一致。
"""
import os
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .kg import get_graph
from .qa import get_qa
from .heuristic import Heuristic, HeuristicStats
from .ml import PathValueClassifier
from .rules import RuleEngine
from .llm import build_llm, MockLLM
from .guard import GuardedSearcher
from .hybrid import HybridSearcher, collect_training
from .evidence import verbalize
from .factcheck import (MockGenerator, ClaimVerifier, claims_from_path)
from .calibration import (ConfidenceModel, confidence_features, PlattCalibrator)
from .resources import (train_search_resources, build_evidence_resources,
                        train_reranker, train_support_head,
                        retrieve_path_evidence)
from .metrics import ece, auroc

ROOT = Path(__file__).resolve().parent.parent


# ================================================================ 问题解析
ANSWER_KEYWORDS = [("国家", ["哪个国家", "属于哪国", "国家"]),
                   ("城市", ["哪座城市", "哪个城市", "城市"]),
                   ("机构", ["哪个机构", "什么机构", "机构"])]

GUARD_DEFAULTS = {
    "protect_first_hop": True,
    "protect_goal_type": True,
    "double_check": True,
    "conf_gate": 0.75,
    "replay": True,
}


def parse_question(g, text, qid="USER"):
    """从自由文本解析 (起始实体, 答案类型, 跳数)，用于 Web 交互输入。"""
    entities_sorted = sorted(g.entities(), key=len, reverse=True)
    start = None
    start_type_guess = None
    for e in entities_sorted:
        if len(e) >= 2 and e in text:
            start = e
            break
    if start is None:
        # 自由文本中的虚构论文标题：抽出《…》作为起点，便于给出清晰的拒答解释
        m = re.search(r"《([^》]+)》", text)
        if m:
            start = m.group(1)
            start_type_guess = "论文"
        else:
            m2 = re.search(r"(?:作者|机构)\s*([\u4e00-\u9fffA-Za-z0-9]{2,12})", text)
            if m2:
                start = m2.group(1)
                start_type_guess = "机构" if "机构" in text[:m2.start() + 4] else "作者"
    answer_type = None
    for at, kws in ANSWER_KEYWORDS:
        if any(k in text for k in kws):
            answer_type = at
            break
    hops = 4
    if start is not None and answer_type is not None:
        from collections import deque
        dist = {start: 0}
        dq = deque([start])
        while dq:
            cur = dq.popleft()
            if dist[cur] >= 6:
                continue
            if g.type_of(cur) == answer_type and dist[cur] > 0:
                hops = dist[cur]
                break
            for _, nxt in g.out_edges(cur):
                if nxt not in dist:
                    dist[nxt] = dist[cur] + 1
                    dq.append(nxt)
    return {
        "qid": qid,
        "start": start,
        "start_type": g.type_of(start) if (start is not None and start in g.types) else start_type_guess,
        "answer_type": answer_type or "未知",
        "hops": hops,
        "budget": 4,
        "gold": None,
        "gold_path": [],
        "question": text,
        "template": f"{g.type_of(start) if start else '未知'}→{answer_type or '未知'}",
        "unanswerable": (start is None) or (start not in g.types) or (answer_type is None),
    }


# ================================================================ 置信度模型
def train_confidence_model(g, dev, h, clf, rules, seed=0):
    """在 dev 上跨多种扰动场景训练原始置信度模型。"""
    regimes = [
        (0.0, 25, True), (0.15, 25, False), (0.30, 25, False),
        (0.20, 12, False), (0.35, 12, False), (0.30, 8, False),
        (0.20, 12, True),
    ]
    X, y = [], []
    for eps, budget, guard in regimes:
        llm = build_llm(g, None, 0.0, prefer_http=False, seed=seed)  # placeholder
        llm = MockLLM(g, h.stats, hallucination_rate=eps, seed=seed)
        if guard:
            s = GuardedSearcher(g, h.stats, h, rules=rules, classifier=clf,
                                llm=llm, gamma=2.0, **GUARD_DEFAULTS)
        else:
            s = GuardedSearcher(g, h.stats, h, rules=rules, classifier=clf,
                                llm=llm, gamma=2.0)
        for q in dev:
            r = s.search(q, budget=budget)
            X.append(confidence_features(q, r, budget))
            y.append(1.0 if r.answer == q["gold"] else 0.0)
    cm = ConfidenceModel(l2=1e-2, lr=0.1, epochs=800).fit(X, y)
    return cm


# ================================================================ 主流水线
class TraceKGPipeline:
    def __init__(self, data_dir=None, build_confidence=True, verbose=False):
        t0 = time.perf_counter()
        self.g = get_graph(data_dir)
        self.allq, self.dev, self.test = get_qa(data_dir)
        # ---- 搜索组件 ----
        res = train_search_resources(self.g, self.dev, budget=25,
                                     pop_size=24, generations=25, seed=2026,
                                     verbose=verbose)
        self.stats = res["stats"]
        self.ga_best = res["ga_best"]
        self.heuristic = res["heuristic"]
        self.classifier = res["classifier"]
        self.rules = RuleEngine(self.g, self.stats)
        self.ga_weights = res["ga_weights"]
        # ---- 证据组件 ----
        self.ev = build_evidence_resources(self.g)
        self.reranker = train_reranker(self.g, self.dev, self.ev)
        self.support_head = train_support_head(self.g, self.dev, self.ev)
        self.verifier = ClaimVerifier(self.g, head=self.support_head, tau=0.5,
                                      use_kg=True)
        self.delta = 0.4
        self.topk = 3
        # ---- 置信度模型 ----
        self.confidence_model = None
        if build_confidence:
            try:
                self.confidence_model = train_confidence_model(
                    self.g, self.dev, self.heuristic, self.classifier, self.rules)
            except Exception:
                self.confidence_model = None
        self.build_seconds = time.perf_counter() - t0

    # ------------------------------------------------------------ 组件入口
    def make_searcher(self, eps=0.0, guard=True, budget=25, seed=0,
                      use_llm=True, guard_kwargs=None):
        llm = MockLLM(self.g, self.stats, hallucination_rate=eps, seed=seed)
        kw = dict(GUARD_DEFAULTS)
        if guard_kwargs:
            kw.update(guard_kwargs)
        if guard:
            return GuardedSearcher(self.g, self.stats, self.heuristic,
                                   rules=self.rules, classifier=self.classifier,
                                   llm=llm, gamma=2.0, **kw)
        return GuardedSearcher(self.g, self.stats, self.heuristic,
                               rules=self.rules, classifier=self.classifier,
                               llm=llm, gamma=2.0,
                               protect_first_hop=False, protect_goal_type=False,
                               double_check=False, conf_gate=0.0, replay=False,
                               score_double_check=False)

    def resolve_question(self, qid=None, question_text=None, question=None):
        if question is not None:
            return question
        if qid:
            for q in self.allq:
                if q["qid"] == qid:
                    return q
        if question_text:
            return parse_question(self.g, question_text)
        raise ValueError("需要 qid / question_text / question 之一")

    # ------------------------------------------------------------ 完整推理
    def answer(self, qid=None, question_text=None, question=None,
               budget=25, search_eps=0.0, gen_eps=0.0, guard=True,
               delta=None, topk=None, seed=0, include_trace=True):
        q = self.resolve_question(qid=qid, question_text=question_text,
                                  question=question)
        delta = self.delta if delta is None else delta
        topk = self.topk if topk is None else topk

        # 1) 搜索
        t0 = time.perf_counter()
        searcher = self.make_searcher(eps=search_eps, guard=guard, seed=seed)
        res = searcher.search(q, budget=budget, record_trace=include_trace)
        search_ms = (time.perf_counter() - t0) * 1000.0

        # 2) 证据检索
        t1 = time.perf_counter()
        evidence, steps_detail = [], []
        if res.answer is not None:
            evidence, steps_detail = retrieve_path_evidence(
                q, res.path, self.ev, self.reranker, delta=delta,
                topk=topk, k=10)
        evidence_ms = (time.perf_counter() - t1) * 1000.0

        # 3) 解释生成（离线 Mock；可注入生成幻觉）
        t2 = time.perf_counter()
        gen = MockGenerator(self.g, hallucination_rate=gen_eps,
                            seed=seed).generate(q, res.path, res.answer,
                                                evidence_docs=evidence)
        # 4) 事实一致性校验 + 修正
        vr = self.verifier.verify(gen["claims"], evidence)
        rep = self.verifier.repair(gen["claims"], evidence, q)
        verify_ms = (time.perf_counter() - t2) * 1000.0

        # 5) 汇总答案与解释
        final_answer = rep["answer"]
        abstain = bool(final_answer is None)
        if abstain:
            final_text = "证据不足，无法给出可靠答案（已拒答）。"
        elif rep["fixed"] > 0 or any(c.get("corrupted") for c in gen["claims"]):
            final_text = "".join(c["text"] for c in rep["claims"]) + \
                f"因此答案是「{final_answer}」。"
        else:
            final_text = gen["text"]

        # 6) 置信度
        ev_support = (sum(1 for x in vr if x["grounded"]) / len(vr)) if vr else 0.0
        conf_feat = confidence_features(q, res, budget,
                                        evidence_support=ev_support)
        if self.confidence_model is not None:
            conf = self.confidence_model.predict_one(conf_feat)
        else:
            conf = 1.0 if res.answer is not None else 0.0
        if abstain:
            conf = min(conf, 0.15)

        # 7) 序列化
        claims_out = []
        for c, x in zip(gen["claims"], vr):
            claims_out.append({
                "text": c.get("text", ""),
                "subject": c.get("subject"), "relation": c.get("relation"),
                "object": c.get("object"),
                "corrupted": bool(c.get("corrupted") or c.get("fabricated")),
                "corruption": c.get("corruption"),
                "supported": x["supported"],
                "hallucinated": x["hallucinated"],
                "grounded": x["grounded"],
                "kg_exact": x["kg_exact"],
                "evidence_score": x["evidence_score"],
                "evidence_doc": x["evidence_doc"],
                "evidence_exact": x["evidence_exact"],
            })
        evidence_out = []
        seen = set()
        for st in steps_detail:
            for cand in st["candidates"]:
                if cand["kept"] and cand["doc_id"] not in seen:
                    seen.add(cand["doc_id"])
                    evidence_out.append({**cand, "step": st["step"]})
        ev_result = {
            "steps": steps_detail,
            "evidence": evidence_out,
            "n_candidates": sum(len(s["candidates"]) for s in steps_detail),
            "n_kept": len(evidence_out),
            "filtered": sum(s.get("filtered_count", 0) for s in steps_detail),
        }
        trace = res.trace if include_trace else None
        result = {
            "question": q["question"],
            "qid": q.get("qid"),
            "parsed": {
                "start": q.get("start"),
                "start_type": q.get("start_type"),
                "answer_type": q.get("answer_type"),
                "hops": q.get("hops"),
                "template": q.get("template"),
                "unanswerable": q.get("unanswerable", False),
            },
            "answer": final_answer,
            "search_answer": res.answer,
            "abstain": abstain,
            "confidence": {
                "calibrated": round(float(conf), 4),
                "level": ("高" if conf >= 0.8 else ("中" if conf >= 0.5 else "低")),
                "llm_path_score": round(float(
                    (res.meta or {}).get("path_llm_mean", 0.0)), 4),
                "evidence_support": round(float(ev_support), 4),
            },
            "search": {
                "method": res.alg,
                "found": res.answer is not None,
                "path": [[r, n] for r, n in res.path],
                "path_entities": ([q["start"]] + [n for _, n in res.path])
                if q.get("start") else [],
                "expanded": res.expanded,
                "generated": res.generated,
                "steps": res.steps,
                "redundant_ratio": round(res.redundant_ratio, 4),
                "elapsed_ms": round(search_ms, 3),
                "tool_expanded": ("A* / 混合搜索" if res.alg != "BFS" else "BFS"),
                "guard_enabled": guard,
                "search_eps": search_eps,
                "stats": {k: v for k, v in (res.meta or {}).items()
                          if k in ("llm_calls", "llm_veto", "llm_soft_veto",
                                   "llm_disagree", "quarantine_size",
                                   "replayed_edges", "replay_used",
                                   "pass1_expanded", "total_expanded")},
            },
            "evidence": ev_result,
            "generation": {
                "raw_text": gen["text"],
                "raw_answer": gen["answer"],
                "final_text": final_text,
                "hallucination_rate": gen_eps,
                "hallucination_injected": bool(gen.get("injected")),
                "corruption_note": gen.get("corruption_note", ""),
            },
            "claims": claims_out,
            "repaired_claims": rep["claims"],
            "verification": {
                "n_claims": len(claims_out),
                "n_hallucinated": sum(1 for c in claims_out if c["hallucinated"]),
                "n_grounded": sum(1 for c in claims_out if c["grounded"]),
                "grounding_rate": round(float(ev_support), 4),
                "repaired": rep["fixed"],
                "unresolved": rep["unresolved"],
                "repair_methods": rep["methods"],
                "repair_answer": rep["answer"],
                "kg_used": True,
            },
            "timing": {
                "search_ms": round(search_ms, 3),
                "evidence_ms": round(evidence_ms, 3),
                "verify_ms": round(verify_ms, 3),
                "total_ms": round(search_ms + evidence_ms + verify_ms, 3),
            },
            "trace": trace,
        }
        return result

    # ------------------------------------------------------------ 便捷接口
    def answer_text(self, text, **kwargs):
        return self.answer(question_text=text, **kwargs)

    def summary(self):
        return {
            "graph": {"entities": len(self.g.entities()),
                      "triples": len(self.g.triples),
                      "relations": len(set(r for _, r, _ in self.g.triples))},
            "qa": {"total": len(self.allq), "dev": len(self.dev),
                   "test": len(self.test)},
            "ga_weights": self.ga_weights,
            "evidence_docs": len(self.ev["docs"]),
            "build_seconds": round(self.build_seconds, 2),
        }


if __name__ == "__main__":
    pipe = TraceKGPipeline()
    print(pipe.summary())
    out = pipe.answer(qid="Q120")
    print(out["answer"], out["confidence"], out["search"]["expanded"],
          out["timing"])
    print(out["generation"]["final_text"])
    print("claims:", [(c["text"], c["supported"]) for c in out["claims"]])
    out2 = pipe.answer(qid="Q120", search_eps=0.2, gen_eps=0.2, seed=3)
    print(out2["answer"], out2["generation"]["hallucination_injected"],
          out2["verification"]["repaired"], out2["verification"]["repair_methods"])
    print(out2["generation"]["raw_text"])
    print(out2["generation"]["final_text"])
