# -*- coding: utf-8 -*-
"""factcheck.py —— 事实一致性校验、claim 级幻觉检测与修正回路

对应课堂报告 5 的模块③，在 KG 多跳场景中落地为：
    1) 把推理路径/生成解释拆成结构化 claim： (subject, relation, object)；
    2) 对比式支持度打分头：在 (claim, 证据文档) 对上训练，
       判断证据是否支持该 claim（支持 → 高概率，被篡改/无关 → 低概率）；
    3) 结合“证据检索命中”与“KG 精确核验”两条通道做幻觉判定；
    4) 修正回路：对不支持的 claim 以最高支持证据替换；若最终答案仍无依据则拒答。

生成端提供 MockGenerator：由路径模板生成解释，并可按 hallucination_rate
注入四类事实错误（宾语替换 / 关系替换 / 主语替换 / 否定），用于受控评测。
真实 LLM 可通过 llm.HTTPLLM.explain 接入，校验逻辑不变。
"""
import math
import random
import re
from collections import defaultdict

import numpy as np

from .evidence import REL_TYPES, verbalize, _find_entities


CLAIM_KINDS = ["object_swap", "relation_swap", "subject_swap", "negation"]


def _bigrams(text):
    t = re.sub(r"[^一-鿿A-Za-z0-9]", "", text)
    return {t[i:i + 2] for i in range(max(0, len(t) - 1))}


def _jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _cos_set(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / math.sqrt(len(a) * len(b))


# ================================================================ claim 构造与篡改
def path_claims(g, path, answer=None):
    """把路径 (关系, 实体) 序列转成 claims。"""
    claims = []
    cur = None
    for i, (rel, nxt) in enumerate(path):
        # 路径不含起点，需由调用方提供 start；这里用 path 的前驱推断。
        prev = path[i - 1][1] if i > 0 else None
        if prev is None:
            continue
        claims.append({"subject": prev, "relation": rel, "object": nxt,
                       "text": verbalize(prev, rel, nxt)})
    return claims


def claims_from_path(g, start, path):
    claims = []
    cur = start
    for rel, nxt in path:
        claims.append({"subject": cur, "relation": rel, "object": nxt,
                       "text": verbalize(cur, rel, nxt)})
        cur = nxt
    return claims


def _same_type_entities(g, entity, exclude=()):
    t = g.type_of(entity)
    return [e for e in g.entities() if g.type_of(e) == t and e != entity and e not in exclude]


def corrupt_claim(g, claim, kind, rng):
    """返回 (corrupted_claim, description)。"""
    s, r, o = claim["subject"], claim["relation"], claim["object"]
    triple_set = set(g.triples)
    if kind == "object_swap":
        cands = [e for e in _same_type_entities(g, o)
                 if (s, r, e) not in triple_set]
        if not cands:
            return dict(claim), "noop"
        o2 = rng.choice(cands)
        return {"subject": s, "relation": r, "object": o2,
                "text": verbalize(s, r, o2)}, f"宾语 {o}→{o2}"
    if kind == "subject_swap":
        cands = [e for e in _same_type_entities(g, s)
                 if (e, r, o) not in triple_set]
        if not cands:
            return dict(claim), "noop"
        s2 = rng.choice(cands)
        return {"subject": s2, "relation": r, "object": o,
                "text": verbalize(s2, r, o)}, f"主语 {s}→{s2}"
    if kind == "relation_swap":
        s_type, o_type = g.type_of(s), g.type_of(o)
        cands = [rr for rr in REL_TYPES if REL_TYPES[rr] != (s_type, o_type)]
        r2 = rng.choice(cands)
        return {"subject": s, "relation": r2, "object": o,
                "text": verbalize(s, r2, o)}, f"关系 {r}→{r2}"
    if kind == "negation":
        text = claim["text"].rstrip("。") + "的说法并不成立。"
        return {"subject": s, "relation": r, "object": o,
                "text": text, "negated": True}, "否定改写"
    return dict(claim), "noop"


# ================================================================ 支持度特征与打分头
CLAIM_FEATURES = [
    "exact_match", "subject_match", "relation_match", "object_match",
    "relation_type_ok", "doc_type_valid", "subject_sim", "object_sim",
    "text_sim", "entity_overlap", "conflict", "claim_negation", "doc_negation",
    "doc_multi",
]


def claim_doc_features(g, claim, doc):
    s, r, o = claim["subject"], claim["relation"], claim["object"]
    ds, dr, do = doc["subject"], doc["relation"], doc["object"]
    text = doc["text"]
    claim_text = claim.get("text") or verbalize(s, r, o)
    ct_entities = {s, o}
    d_entities = _find_entities(text, g, sorted(g.entities(), key=len, reverse=True))
    ent_overlap = len(ct_entities & d_entities) / max(1, len(ct_entities))
    conflict = 1.0 if (ds == s and dr == r and do != o) or \
                    (do == o and dr == r and ds != s) else 0.0
    rel_ok = 1.0 if REL_TYPES.get(r) == (g.type_of(s), g.type_of(o)) else 0.0
    doc_type_ok = 1.0 if REL_TYPES.get(dr) == (g.type_of(ds), g.type_of(do)) else 0.0
    claim_neg = 1.0 if (claim.get("negated") or "不成立" in claim_text
                        or "并非" in claim_text or "不是" in claim_text) else 0.0
    return {
        "exact_match": 1.0 if (ds == s and dr == r and do == o) else 0.0,
        "subject_match": 1.0 if ds == s else 0.0,
        "relation_match": 1.0 if dr == r else 0.0,
        "object_match": 1.0 if do == o else 0.0,
        "relation_type_ok": rel_ok,
        "doc_type_valid": doc_type_ok,
        "subject_sim": _jaccard(_bigrams(s), _bigrams(ds)),
        "object_sim": _jaccard(_bigrams(o), _bigrams(do)),
        "text_sim": _cos_set(_bigrams(claim_text), _bigrams(text)),
        "entity_overlap": ent_overlap,
        "conflict": conflict,
        "claim_negation": claim_neg,
        "doc_negation": 1.0 if ("不成立" in text or "不是" in text or "并非" in text) else 0.0,
        "doc_multi": 1.0 if text.count("。") > 1 else 0.0,
    }


def claim_vector(g, claim, doc):
    f = claim_doc_features(g, claim, doc)
    return np.array([f[k] for k in CLAIM_FEATURES], dtype=float)


def _sigmoid(z):
    z = np.clip(z, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


class SupportHead:
    """对比式支持度打分头（二分类线性模型，在支持/不支持对上训练）。"""

    def __init__(self, l2=1e-2, lr=0.08, epochs=500, seed=0):
        self.l2 = l2
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.w = None
        self.b = 0.0
        self.mu = None
        self.sigma = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mu = X.mean(axis=0)
        self.sigma = X.std(axis=0) + 1e-6
        Z = (X - self.mu) / self.sigma
        self.w = np.zeros(Z.shape[1])
        self.b = 0.0
        n = len(y)
        if n == 0 or len(set(y.tolist())) < 2:
            self.w = np.zeros(Z.shape[1])
            return self
        for _ in range(self.epochs):
            p = _sigmoid((Z * self.w).sum(axis=1) + self.b)
            err = p - y
            gw = (Z * err[:, None]).sum(axis=0) / n + self.l2 * self.w
            gb = float(err.mean()) + self.l2 * self.b
            self.w -= self.lr * gw
            self.b -= self.lr * gb
        return self

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        Z = (X - self.mu) / self.sigma
        return _sigmoid((Z * self.w).sum(axis=1) + self.b)

    def weights(self):
        return dict(zip(CLAIM_FEATURES, [float(x) for x in self.w]))


# ================================================================ 校验器
class ClaimVerifier:
    def __init__(self, g, head=None, tau=0.5, use_kg=True):
        self.g = g
        self.head = head
        self.tau = tau
        self.use_kg = use_kg
        self.triple_set = set(g.triples)

    @staticmethod
    def _is_negated(claim):
        txt = claim.get("text", "")
        return bool(claim.get("negated") or "不成立" in txt
                    or "并非" in txt or "不是" in txt)

    def _score_one(self, claim, evidence_docs):
        """返回对某条 claim 的最强证据支持 (score, best_doc, exact_match)。"""
        if not evidence_docs:
            return 0.0, None, 0.0
        X = np.array([claim_vector(self.g, claim, d) for d in evidence_docs])
        if self.head is not None:
            scores = self.head.predict_proba(X)
        else:
            scores = np.array([
                1.0 if (d["subject"] == claim["subject"]
                        and d["relation"] == claim["relation"]
                        and d["object"] == claim["object"]) else 0.0
                for d in evidence_docs])
        j = int(np.argmax(scores))
        return float(scores[j]), evidence_docs[j], float(X[j][0])

    def verify(self, claims, evidence_docs, return_grounding=True):
        results = []
        for c in claims:
            negated = self._is_negated(c)
            kg_exact = ((c["subject"], c["relation"], c["object"]) in self.triple_set
                        and not negated)
            ev_score, best_doc, exact = self._score_one(c, evidence_docs)
            ev_support = bool((not negated) and ev_score >= self.tau)
            kg_support = bool(kg_exact) if self.use_kg else False
            # 评测中 KG 是可信知识源：当 use_kg=True 时以 KG 核验为准，
            # 证据支撑只作为“可溯源/grounding”指标；若证据本身被投毒，
            # 仅靠证据会误判，这一点在消融实验中单独量化。
            supported = kg_support if self.use_kg else ev_support
            results.append({
                "claim": c,
                "kg_exact": bool(kg_exact),
                "evidence_score": round(ev_score, 4),
                "evidence_doc": best_doc["doc_id"] if best_doc else None,
                "evidence_exact": bool(exact > 0.5) and not negated,
                "evidence_supported": ev_support,
                "supported": supported,
                "hallucinated": not supported,
                "grounded": bool(ev_support),
                "contradiction": bool(not kg_exact),
            })
        return results

    # ------------------------------------------------------------ 修正
    def _kg_candidates(self, claim):
        """沿 KG 查找与 claim 中任意两个字段一致的候选三元组。"""
        s, r, o = claim["subject"], claim["relation"], claim["object"]
        out = []
        # 主宾匹配：补关系
        for rr, tt in self.g.out_edges(s):
            if tt == o:
                out.append((s, rr, o, "relation"))
        # 主 + 关系匹配：补宾语
        for tt in self.g.neighbors(s, r):
            out.append((s, r, tt, "object"))
        # 关系 + 宾匹配：补主语
        for rr, hh in self.g.radj.get(o, []):
            if rr == r:
                out.append((hh, r, o, "subject"))
        # 去重、过滤类型合法
        seen, uniq = set(), []
        for s2, r2, o2, field in out:
            tri = (s2, r2, o2)
            if tri in seen:
                continue
            if REL_TYPES.get(r2) != (self.g.type_of(s2), self.g.type_of(o2)):
                continue
            seen.add(tri)
            uniq.append((tri, field))
        return uniq

    def _repair_one(self, claim, evidence_docs, allow_kg=True,
                    next_subject=None, prev_object=None):
        """尝试恢复一条被污染/不支持的 claim。

        返回 (fixed_claim 或 None, 方式)。优先级：
          0) 否定/同义改写 → 还原为肯定形式；
          1) KG 精确查找（主+关系 / 关系+宾 / 主+宾 任一组合）→ 补全被改字段；
             多候选时优先在检索证据中出现者、其次与 claim 重合字段多者；
          2) 证据文档中存在“主语+关系+宾语”全匹配的干净文档 → 采用；
          3) 证据文档中与 claim 共享主语+关系且类型合法的唯一文档 → 采用其宾语。
        """
        s, r, o = claim["subject"], claim["relation"], claim["object"]
        if self._is_negated(claim):
            # 否定噪声：若原三元组存在，还原为肯定句
            if (s, r, o) in self.triple_set:
                return ({"subject": s, "relation": r, "object": o,
                         "text": verbalize(s, r, o), "repaired": "negation"},
                        "否定还原")
            return None, "无法还原否定"
        if (s, r, o) in self.triple_set:
            return dict(claim), "无需修正"

        ev_triples = set()
        for d in evidence_docs:
            dt = d["text"]
            if "不成立" in dt or "不是" in dt or "并非" in dt or dt.count("。") > 1:
                continue
            if REL_TYPES.get(d["relation"]) == (self.g.type_of(d["subject"]),
                                                self.g.type_of(d["object"])):
                ev_triples.add((d["subject"], d["relation"], d["object"]))
        ev_claims = {(d["subject"], d["relation"], d["object"]) for d in evidence_docs}

        cands = self._kg_candidates(claim) if allow_kg else []
        if cands:
            def rank(item):
                (s2, r2, o2), field = item
                tri = (s2, r2, o2)
                # 优先保持与相邻 claim 的链式衔接（多作者/多路径时尤为关键），
                # 其次看是否出现在检索证据中、与原文重合字段数等。
                chain_bonus = ((2 if next_subject is not None and o2 == next_subject else 0)
                               + (2 if prev_object is not None and s2 == prev_object else 0))
                return (
                    chain_bonus,
                    1 if tri in ev_triples else 0,
                    (s2 == s) + (r2 == r) + (o2 == o),
                    (s2 == s) + (o2 == o),
                    float(self._score_one(
                        {"subject": s2, "relation": r2, "object": o2,
                         "text": verbalize(s2, r2, o2)}, evidence_docs)[0]),
                )
            cands.sort(key=rank, reverse=True)
            (s2, r2, o2), field = cands[0]
            return ({"subject": s2, "relation": r2, "object": o2,
                     "text": verbalize(s2, r2, o2), "repaired": field},
                    f"KG补全({field})")

        # 证据回退：仅接受非否定、类型合法、共享主+关系的文档
        scored = []
        for d in evidence_docs:
            if d["relation"] != r or d["subject"] != s:
                continue
            if REL_TYPES.get(d["relation"]) != (self.g.type_of(d["subject"]),
                                                self.g.type_of(d["object"])):
                continue
            scored.append(d)
        if len(scored) == 1:
            d = scored[0]
            return ({"subject": d["subject"], "relation": d["relation"],
                     "object": d["object"], "text": d["text"],
                     "repaired": "evidence"}, "证据补全")
        return None, "证据不足"

    def repair(self, claims, evidence_docs, q=None, tau=None, allow_kg=True):
        """逐条修正 claim；无法修正的丢弃。答案由修正后最后一条 claim 推导。

        allow_kg=False 时模拟“纯证据、无 KG 核验”的消融设置。
        """
        repaired, methods = [], []
        n_fixed, unresolved = 0, 0
        for idx, c in enumerate(claims):
            next_subject = claims[idx + 1]["subject"] if idx + 1 < len(claims) else None
            if idx > 0:
                prev_object = claims[idx - 1]["object"]
            else:
                prev_object = q.get("start") if q is not None else None
            ev_score, doc, exact = self._score_one(c, evidence_docs)
            if allow_kg:
                # 可信 KG 优先：三元组存在且未被否定才算保留；
                # 即便噪声证据恰好“支持”了该错误三元组，也不能推翻 KG 核验。
                is_ok = ((not self._is_negated(c))
                         and (c["subject"], c["relation"], c["object"]) in self.triple_set)
            else:
                is_ok = ((not self._is_negated(c))
                         and ev_score >= (self.tau if tau is None else tau))
            if is_ok:
                repaired.append(dict(c))
                methods.append("保留")
                continue
            fixed, how = self._repair_one(
                c, evidence_docs, allow_kg=allow_kg,
                next_subject=next_subject, prev_object=prev_object)
            if fixed is not None:
                repaired.append(fixed)
                methods.append(how)
                n_fixed += 1
            else:
                unresolved += 1
                methods.append("未修复：" + how)

        answer = None
        chain_valid = True
        if repaired and q is not None:
            # 链一致性：修正后的 claims 必须从问句起点首尾相接，否则视为推理链断裂；
            # 断裂时任何“补全”都不采信（避免把无关真实三元组当成修复结果）。
            cur = q.get("start")
            chain_valid = cur is not None
            for c in repaired:
                if c["subject"] != cur:
                    chain_valid = False
                    break
                cur = c["object"]
            if chain_valid and self.g.type_of(cur) == q["answer_type"]:
                answer = cur
            if not chain_valid:
                methods = ["保留" if m == "保留" else "未修复：链式一致性校验失败"
                           for m in methods]
                return {"claims": list(claims), "answer": None, "fixed": 0,
                        "unresolved": len(claims), "methods": methods,
                        "abstain": True, "chain_valid": False}
        elif repaired:
            last = repaired[-1]
            answer = last["object"]
        return {"claims": repaired, "answer": answer, "fixed": n_fixed,
                "unresolved": unresolved, "methods": methods,
                "abstain": answer is None, "chain_valid": chain_valid}


# ================================================================ Mock 生成器
class MockGenerator:
    """由推理路径生成解释，并按需注入 claim 级幻觉。

    - 有路径：正常输出路径 claims 与答案；以 eps 概率篡改一条 claim
      （若被篡改的是最后一跳的宾语/关系/主语，最终答案同步变为被篡改路径的终点）。
    - 无路径（不可答问题）：eps=0 时拒答；eps>0 时以该概率编造一条路径与答案，
      模拟“无知但自信”的大模型幻觉。
    """

    def __init__(self, g, hallucination_rate=0.0, seed=0):
        self.g = g
        self.eps = hallucination_rate
        self.seed = seed

    def _rng(self, qid, tag=""):
        return random.Random(f"{self.seed}|{qid}|{tag}")

    def generate(self, q, path, answer, evidence_docs=None, tag="gen"):
        rng = self._rng(q.get("qid", ""), tag)
        if not path:
            if self.eps > 0 and rng.random() < self.eps:
                fake = self._fabricate(q, rng)
                return fake
            return {"claims": [], "answer": None, "text": "证据不足，无法回答该问题。",
                    "injected": False, "unanswerable": True}

        claims = claims_from_path(self.g, q["start"], path)
        injected = False
        note = ""
        if self.eps > 0 and claims and rng.random() < self.eps:
            # 一半概率针对最后一跳（直接导致答案错误），一半概率随机选一条 claim，
            # 以便同时评估“过程性幻觉”与“结论性幻觉”。
            if rng.random() < 0.5:
                idx = len(claims) - 1
                kind = "object_swap"
            else:
                idx = rng.randrange(len(claims))
                kind = rng.choice(CLAIM_KINDS)
            cc, note = corrupt_claim(self.g, claims[idx], kind, rng)
            if note == "noop":
                kind = rng.choice([k for k in CLAIM_KINDS if k != kind])
                cc, note = corrupt_claim(self.g, claims[idx], kind, rng)
            claims[idx] = {**cc, "corrupted": True, "corruption": kind}
            injected = note != "noop"
            answer = claims[-1]["object"]
        text = "".join(c["text"] for c in claims)
        if answer is not None:
            text += f"因此答案是「{answer}」。"
        return {"claims": claims, "answer": answer, "text": text,
                "injected": injected, "corruption_note": note,
                "unanswerable": False}

    def _fabricate(self, q, rng):
        """为不可答问题编造一条看似合理的路径与答案。"""
        a_type = q["answer_type"]
        pool = [e for e in self.g.entities() if self.g.type_of(e) == a_type]
        ans = rng.choice(pool) if pool else "未知"
        # 构造一串与问句类型链大致相符的实体（虚构主语/中间实体）
        start = q["start"]
        claims = []
        if q.get("start_type") == "论文":
            rel1 = "作者"
            authors = [e for e in self.g.entities() if self.g.type_of(e) == "作者"]
            mid = rng.choice(authors) if authors else "某作者"
            claims.append({"subject": start, "relation": rel1, "object": mid,
                           "text": verbalize(start, rel1, mid), "fabricated": True})
            cur = mid
        else:
            cur = start
        if a_type == "机构":
            claims.append({"subject": cur, "relation": "所属机构", "object": ans,
                           "text": verbalize(cur, "所属机构", ans), "fabricated": True})
        elif a_type == "城市":
            claims.append({"subject": cur, "relation": "所在城市", "object": ans,
                           "text": verbalize(cur, "所在城市", ans), "fabricated": True})
        elif a_type == "国家":
            claims.append({"subject": cur, "relation": "位于国家", "object": ans,
                           "text": verbalize(cur, "位于国家", ans), "fabricated": True})
        text = "".join(c["text"] for c in claims) + f"因此答案是「{ans}」。"
        return {"claims": claims, "answer": ans, "text": text,
                "injected": True, "corruption_note": "编造路径与答案",
                "unanswerable": True, "fabricated": True}
