# -*- coding: utf-8 -*-
"""evidence.py —— 对比式检索增强的证据层

对应课堂报告 5 的“对比式语义约束检索增强”，并在 KG 多跳推理上做了三点改造：
    1) 证据语料不再依赖外部文档：把 KG 三元组口头化为自然语言事实句，
       再注入三类构造性噪声（主语替换 / 关系类型违规 / 跨主题拼接 / 否定），
       形成“干净事实 + 噪声”的小知识库。
    2) 多跳场景按步检索：每一步以“当前实体 + 原始问句”为查询，
       从全量语料中检索该步的支撑事实，评价噪声污染率与金标命中率。
    3) 对比式重排器：以 margin 对比损失在 (正例文档, 负例/噪声文档) 对上训练，
       输出相关性分数，并以相对阈值 δ 过滤低分噪声（报告 5 的核心设计）。

模块不依赖任何外部模型，全部用 numpy 实现，保证离线可复现。
"""
import json
import math
import os
import random
import re
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CORPUS_PATH = DATA_DIR / "evidence_corpus.json"


# ================================================================ 口头化模板
REL_TEMPLATES = {
    "作者": "《{h}》的作者是{t}。",
    "撰写": "{h}撰写了论文《{t}》。",
    "所属机构": "作者{h}的所属机构是{t}。",
    "成员": "机构{h}的成员包括{t}。",
    "所在城市": "机构{h}所在的城市是{t}。",
    "位于国家": "城市{h}位于{t}。",
    "研究主题": "论文《{h}》的研究主题是{t}。",
    "主题论文": "主题“{h}”的论文包括《{t}》。",
    "发表于": "论文《{h}》发表于{t}。",
    "收录论文": "会议{h}收录了论文《{t}》。",
    "引用": "论文《{h}》引用了论文《{t}》。",
}

# 关系头尾实体类型（用于计算“关系类型是否合法”特征；并非作弊标签，而是 KG 模式知识）
REL_TYPES = {
    "作者": ("论文", "作者"), "撰写": ("作者", "论文"),
    "所属机构": ("作者", "机构"), "成员": ("机构", "作者"),
    "所在城市": ("机构", "城市"), "位于国家": ("城市", "国家"),
    "研究主题": ("论文", "主题"), "主题论文": ("主题", "论文"),
    "发表于": ("论文", "会议"), "收录论文": ("会议", "论文"),
    "引用": ("论文", "论文"),
}

REL_KEYWORDS = {
    "作者": ["作者", "谁写", "撰写"],
    "撰写": ["论文", "写了"],
    "所属机构": ["机构", "单位", "哪家"],
    "成员": ["成员", "哪些人"],
    "所在城市": ["城市", "哪里"],
    "位于国家": ["国家", "哪个国家"],
    "研究主题": ["主题", "方向", "研究什么"],
    "主题论文": ["论文", "哪些文章"],
    "发表于": ["会议", "发表", "期刊"],
    "收录论文": ["论文", "收录"],
    "引用": ["引用", "参考文献"],
}

ENTITY_TYPES = ["论文", "作者", "机构", "城市", "国家", "主题", "会议"]


def verbalize(h, r, t):
    tmpl = REL_TEMPLATES.get(r, "{h}的{r}是{t}。")
    return tmpl.format(h=h, t=t, r=r)


# ================================================================ 构造证据语料
def _entities_by_type(g):
    pool = defaultdict(list)
    for e in g.entities():
        pool[g.type_of(e)].append(e)
    for k in pool:
        pool[k] = sorted(pool[k])
    return pool


def _valid_triples(g):
    return set(g.triples)


def build_corpus(g, n_subject_swap=220, n_rel_violation=220, n_concat=180,
                 n_negation=100, seed=20261218):
    """生成干净事实 + 构造性噪声的证据语料（确定性）。"""
    rng = random.Random(seed)
    triples = list(g.triples)
    valid = _valid_triples(g)
    pool = _entities_by_type(g)
    docs = []
    triple_to_doc = {}

    def add_doc(text, subject, relation, obj, is_noise, noise_type, tri=None):
        idx = len(docs)
        doc_id = ("D%05d" % (sum(1 for d in docs if not d["is_noise"]) + 1)) \
            if not is_noise else ("N%05d" % (sum(1 for d in docs if d["is_noise"]) + 1))
        docs.append({
            "doc_id": doc_id, "text": text, "subject": subject,
            "relation": relation, "object": obj,
            "is_noise": bool(is_noise), "noise_type": noise_type,
            "source_triple": list(tri) if tri is not None else None,
        })
        return doc_id

    # ---- 1) 干净事实 ----
    for (h, r, t) in triples:
        did = add_doc(verbalize(h, r, t), h, r, t, False, "clean", (h, r, t))
        triple_to_doc.setdefault((h, r, t), []).append(did)

    # ---- 2) 主语替换：保留关系与宾语，换掉主语（同类型） ----
    cand = list(triples)
    rng.shuffle(cand)
    made = 0
    for (h, r, t) in cand:
        if made >= n_subject_swap:
            break
        h_type = g.type_of(h)
        others = [e for e in pool[h_type] if e != h]
        if not others:
            continue
        h2 = rng.choice(others)
        if (h2, r, t) in valid:
            continue
        text = verbalize(h2, r, t)
        add_doc(text, h2, r, t, True, "subject_swap")
        made += 1

    # ---- 3) 关系类型违规：保留主宾，换成与类型不匹配的关系 ----
    rel_list = [r for r in REL_TYPES if any(x[1] == r for x in triples)]
    made = 0
    for (h, r, t) in cand:
        if made >= n_rel_violation:
            break
        ht, tt = g.type_of(h), g.type_of(t)
        bad = [rr for rr in rel_list if REL_TYPES[rr] != (ht, tt)]
        if not bad:
            continue
        r2 = rng.choice(bad)
        text = verbalize(h, r2, t)
        add_doc(text, h, r2, t, True, "rel_violation")
        made += 1

    # ---- 4) 跨主题拼接：两段无关事实拼成一段 ----
    made = 0
    for _ in range(n_concat * 4):
        if made >= n_concat:
            break
        (h1, r1, t1), (h2, r2, t2) = rng.sample(triples, 2)
        if h1 == h2:
            continue
        text = verbalize(h1, r1, t1) + verbalize(h2, r2, t2)
        add_doc(text, h1, r1, t1, True, "concat")
        made += 1

    # ---- 5) 否定噪声：对干净事实做否定 ----
    made = 0
    for (h, r, t) in cand:
        if made >= n_negation:
            break
        text = verbalize(h, r, t).rstrip("。") + "的说法并不成立。"
        add_doc(text, h, r, t, True, "negation")
        made += 1

    return docs, triple_to_doc


def save_corpus(docs, path=None):
    path = Path(path or CORPUS_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=1)


def load_corpus(path=None):
    path = Path(path or CORPUS_PATH)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_corpus(g, rebuild=False, path=None):
    docs = None if rebuild else load_corpus(path)
    if docs is None:
        docs, triple_to_doc = build_corpus(g)
        save_corpus(docs, path)
        return docs, triple_to_doc
    triple_to_doc = defaultdict(list)
    for d in docs:
        if not d["is_noise"] and d.get("source_triple"):
            triple_to_doc[tuple(d["source_triple"])].append(d["doc_id"])
    return docs, dict(triple_to_doc)


# ================================================================ 词法检索器
_TOKEN_RE = re.compile(r"[一-鿿A-Za-z0-9]+")
_CHAR_RE = re.compile(r"[一-鿿A-Za-z0-9]")


def tokenize(text, ns=(1, 2, 3)):
    """中文字符 n-gram 分词（无需外部词典）。"""
    toks = []
    for seg in _TOKEN_RE.findall(text):
        if re.fullmatch(r"[A-Za-z0-9]+", seg):
            toks.append(seg.lower())
            continue
        for n in ns:
            for i in range(len(seg) - n + 1):
                toks.append(seg[i:i + n])
    return toks


class BM25:
    def __init__(self, docs_text, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.N = len(docs_text)
        self.doc_tokens = [tokenize(t) for t in docs_text]
        self.doc_len = np.array([len(t) for t in self.doc_tokens], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if self.N else 1.0
        self.postings = defaultdict(dict)     # token -> {doc_idx: tf}
        for i, toks in enumerate(self.doc_tokens):
            tf = defaultdict(int)
            for tk in toks:
                tf[tk] += 1
            for tk, c in tf.items():
                self.postings[tk][i] = c
        self.idf = {tk: math.log(1.0 + (self.N - len(p) + 0.5) / (len(p) + 0.5))
                    for tk, p in self.postings.items()}

    def scores(self, query):
        q_toks = tokenize(query)
        sc = np.zeros(self.N, dtype=float)
        if not q_toks:
            return sc
        q_tf = defaultdict(int)
        for tk in q_toks:
            q_tf[tk] += 1
        for tk, qc in q_tf.items():
            if tk not in self.postings:
                continue
            idf = self.idf[tk]
            wt = 1.0 + math.log(qc)
            for i, tf in self.postings[tk].items():
                dl = self.doc_len[i]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                sc[i] += wt * idf * tf * (self.k1 + 1.0) / denom
        return sc


class HashedTFIDF:
    def __init__(self, docs_text, dim=4096, ns=(2, 3)):
        self.dim = dim
        self.ns = ns
        self.df = np.zeros(dim, dtype=float)
        rows = []
        for t in docs_text:
            v = self._raw_vec(t)
            rows.append(v)
            self.df += (v > 0).astype(float)
        self.idf = np.log((1.0 + len(docs_text)) / (1.0 + self.df)) + 1.0
        M = np.vstack(rows) if rows else np.zeros((0, dim))
        M = M * self.idf
        norms = np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
        self.M = (M / norms).astype(np.float32)

    def _raw_vec(self, text):
        v = np.zeros(self.dim, dtype=float)
        toks = tokenize(text, ns=self.ns)
        tf = defaultdict(int)
        for tk in toks:
            tf[tk] += 1
        for tk, c in tf.items():
            h = zlib.crc32(tk.encode("utf-8")) % self.dim
            v[h] += 1.0 + math.log(c)
        return v

    def encode(self, query):
        v = self._raw_vec(query) * self.idf
        n = np.linalg.norm(v) + 1e-12
        return (v / n).astype(np.float32)

    def scores(self, query):
        qv = self.encode(query)
        return (self.M * qv).sum(axis=1)


class HybridRetriever:
    """BM25 + hashed TF-IDF 余弦的一阶段召回。"""

    def __init__(self, docs):
        texts = [d["text"] for d in docs]
        self.docs = docs
        self.bm25 = BM25(texts)
        self.tfidf = HashedTFIDF(texts)

    def search(self, query, k=10, w_bm25=0.6, w_tfidf=0.4):
        b = self.bm25.scores(query)
        c = self.tfidf.scores(query)
        b = b / (b.max() + 1e-9)
        c = c / (c.max() + 1e-9) if c.max() > 0 else c
        total = w_bm25 * b + w_tfidf * c
        idx = np.argsort(-total)[:k]
        return [(int(i), float(total[i]), float(b[i]), float(c[i])) for i in idx]


# ================================================================ 多跳按步检索
def reverse_dist_to(g, target, max_depth=6):
    """从 target 沿反向边 BFS，返回 {node: 到 target 的最短跳数}。"""
    from collections import deque
    dist = {target: 0}
    dq = deque([target])
    while dq:
        cur = dq.popleft()
        if dist[cur] >= max_depth:
            continue
        for _, prev in g.radj.get(cur, []):
            if prev not in dist:
                dist[prev] = dist[cur] + 1
                dq.append(prev)
    return dist


def build_step_queries(g, docs, triple_to_doc, questions):
    """把每道多跳题拆成按步的检索请求。

    每步以当前实体（沿标准路径）与原始问句拼接为查询；相关文档定义为
    从当前实体出发、在剩余跳数内可到达标准答案的任意事实（等价路径也计入）。
    """
    doc_by_id = {d["doc_id"]: d for d in docs}
    out = []
    for q in questions:
        dist = reverse_dist_to(g, q["gold"], max_depth=q["hops"] + 1)
        cur = q["start"]
        k = q["hops"]
        steps = []
        for i, (rel, nxt) in enumerate(q["gold_path"]):
            remaining = k - i - 1
            # 从 cur 出发、下一跳即可走到“剩余跳数可达答案”的实体的所有三元组
            rel_docs = []
            for r, x in g.out_edges(cur):
                if dist.get(x, 99) == remaining:
                    rel_docs.extend(triple_to_doc.get((cur, r, x), []))
            rel_docs = sorted(set(rel_docs))
            # 第 0 步用原始问句；后续步骤以“当前实体 + 目标答案类型”为查询，
            # 模拟推理智能体沿路径推进时的逐步取证请求（避免原问句中的起点实体喧宾夺主）。
            query = q["question"] if i == 0 else f"{cur} {q['answer_type']}"
            steps.append({
                "step": i, "current": cur, "query": query,
                "relevant_docs": rel_docs,
                "gold_next": nxt, "relation": rel,
            })
            cur = nxt
        out.append({"qid": q["qid"], "question": q, "steps": steps})
    return out


# ================================================================ 对比式重排器特征
def _find_entities(text, g, entities_sorted):
    hits = set()
    for e in entities_sorted:
        if len(e) >= 2 and e in text:
            hits.add(e)
    return hits


class PairFeaturizer:
    """(query, doc) 对特征；全部来自文本与 KG 模式，不使用噪声类型标签。"""

    def __init__(self, g, docs):
        self.g = g
        self.docs = docs
        self.entities_sorted = sorted(g.entities(), key=len, reverse=True)

    def features(self, query, doc, bm25=0.0, cos=0.0, q=None):
        text = doc["text"]
        subj, rel, obj = doc["subject"], doc["relation"], doc["object"]
        ht, tt = self.g.type_of(subj), self.g.type_of(obj)
        expected = REL_TYPES.get(rel)
        type_valid = 1.0 if expected == (ht, tt) else 0.0

        q_entities = _find_entities(query, self.g, self.entities_sorted)
        d_entities = _find_entities(text, self.g, self.entities_sorted)
        overlap = len(q_entities & d_entities)
        subj_in_q = 1.0 if subj in query else 0.0
        obj_in_q = 1.0 if obj in query else 0.0
        rel_kw = 1.0 if any(k in query for k in REL_KEYWORDS.get(rel, [])) else 0.0
        start_match = 0.0
        if q is not None:
            # 当前步的当前实体（或起点）是否就是文档主语
            cur = getattr(self, "_current", None) or q["start"]
            start_match = 1.0 if subj == cur else 0.0
        n_sent = text.count("。")
        multi = 1.0 if n_sent > 1 else 0.0
        negation = 1.0 if ("不成立" in text or "不是" in text or "并非" in text) else 0.0
        len_norm = min(1.0, len(text) / 60.0)
        return {
            "bm25": min(1.0, float(bm25)),
            "cos": float(cos),
            "entity_overlap": min(3.0, float(overlap)) / 3.0,
            "subj_in_query": subj_in_q,
            "obj_in_query": obj_in_q,
            "rel_kw_match": rel_kw,
            "subject_match": start_match,
            "type_valid": type_valid,
            "multi_sentence": multi,
            "negation": negation,
            "len_norm": len_norm,
            "is_multi_entity": 1.0 if len(d_entities) >= 2 else 0.0,
        }

    def vector(self, query, doc, bm25=0.0, cos=0.0, q=None):
        f = self.features(query, doc, bm25=bm25, cos=cos, q=q)
        return np.array([f[k] for k in FEATURE_NAMES], dtype=float)

    def set_context(self, current=None):
        self._current = current


FEATURE_NAMES = [
    "bm25", "cos", "entity_overlap", "subj_in_query", "obj_in_query",
    "rel_kw_match", "subject_match", "type_valid", "multi_sentence",
    "negation", "len_norm", "is_multi_entity",
]


class ContrastiveReranker:
    """线性对比重排器：margin 对比损失训练 s(q, d+) − s(q, d−) ≥ margin。"""

    def __init__(self, margin=0.5, lr=0.05, l2=1e-3, epochs=300, seed=0):
        self.margin = margin
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.seed = seed
        self.w = None
        self.b = 0.0
        self.mu = None
        self.sigma = None
        self.loss_curve = []

    def fit(self, X, y):
        """X:[N,d], y in {0,1}；按 (正例, 负例) 对构造 margin 损失。

        若直接给成对样本，可令 y 为 +1/-1 的成对差特征，使用 fit_pairs。
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mu = X.mean(axis=0)
        self.sigma = X.std(axis=0) + 1e-6
        Z = (X - self.mu) / self.sigma
        # 构造正负对索引（若一侧为空则退化为 logistic）
        pos = np.where(y > 0.5)[0]
        neg = np.where(y <= 0.5)[0]
        self.w = np.zeros(Z.shape[1])
        self.b = 0.0
        rng = random.Random(self.seed)
        if len(pos) == 0 or len(neg) == 0:
            # logistic fallback
            for _ in range(self.epochs):
                p = 1.0 / (1.0 + np.exp(-np.clip((Z * self.w).sum(axis=1) + self.b, -30, 30)))
                err = p - y
                self.w -= self.lr * ((Z * err[:, None]).sum(0) / len(y) + self.l2 * self.w)
                self.b -= self.lr * float(err.mean())
            return self
        for ep in range(self.epochs):
            # 每一轮随机配对正负样本
            losses = []
            n_pairs = min(max(len(pos), 8), 256)
            for _ in range(n_pairs):
                i = pos[rng.randrange(len(pos))]
                j = neg[rng.randrange(len(neg))]
                sp = float((Z[i] * self.w).sum() + self.b)
                sn = float((Z[j] * self.w).sum() + self.b)
                margin_loss = self.margin - sp + sn
                losses.append(max(0.0, margin_loss))
                if margin_loss > 0:
                    # dL/dw = -z_pos + z_neg
                    self.w -= self.lr * (self.l2 * self.w - Z[i] + Z[j])
                    self.b -= self.lr
            self.loss_curve.append(float(np.mean(losses)) if losses else 0.0)
        return self

    def score(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        Z = (X - self.mu) / self.sigma
        # 稳定的逐元素点积（避免某些 BLAS 在极端小值上的警告）
        return (Z * self.w).sum(axis=1) + self.b

    def weights(self):
        return dict(zip(FEATURE_NAMES, [float(x) for x in self.w])) if self.w is not None else {}


# ================================================================ 相对阈值过滤
def filter_relative(scored, delta=0.6, top_k=3):
    """scored: [(doc_id, score, ...)]，按分数降序；低于 max_score − δ 的丢弃。

    返回 [(doc_id, score, ...)]，最多 top_k 条。
    """
    if not scored:
        return []
    ordered = sorted(scored, key=lambda x: -x[1])
    best_score = ordered[0][1]
    kept = [x for x in ordered if x[1] >= best_score - delta]
    return kept[:top_k]


def order_by_score_desc(scored):
    return sorted(scored, key=lambda x: -x[1])
