# -*- coding: utf-8 -*-
"""qa_transfer.py —— 小样本模板迁移评测集（实体不相交）

目的：检验“基模板上训练的结构先验/分类器”迁移到“未见模板 + 未见起始实体”时
的表现，以及少量支持样例（k-shot）的校准收益。

设计：
    - 基模板（3 个，均为 2 跳）：论文→机构、作者→城市、机构→国家
    - 新模板（3 个，3~4 跳）：论文→城市、作者→国家、论文→国家
    - 起始实体按类型 55%/45% 切分为基/新两组，两组完全不相交；
      问题由现有 QA 生成逻辑从图谱结构反推（保证最短路径唯一、答案唯一）。
    - base_dev：每基模板 6 题（共 18，用于 GA/分类器/记忆库）
    - base_test：每基模板 12 题（共 36）
    - novel_supp：每新模板 6 题（共 18，作为 k-shot 支持池）
    - novel_test：论文→城市 12、作者→国家 12、论文→国家 12、机构→国家 9（共 45）
"""
import json
import os
import random
from collections import defaultdict
from pathlib import Path

from .kg import get_graph
from .qa import TEMPLATES, bfs_distances

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TRANSFER_PATH = DATA_DIR / "qa_transfer.json"

BASE_TEMPLATES = ["论文→机构", "作者→城市", "机构→国家"]
NOVEL_TEMPLATES = ["论文→城市", "作者→国家", "论文→国家"]


def _gen_from_pool(g, by_type, start_pool, spec, per_n, rng, qid_prefix, qid_start):
    s_type, a_type, hops, tmpl, tname = spec
    pool = [e for e in by_type[s_type] if e in start_pool]
    rng.shuffle(pool)
    out = []
    qid = qid_start
    for start in pool:
        if len(out) >= per_n:
            break
        dist = bfs_distances(g, start, max_depth=hops)
        at = {n: v for n, v in dist.items() if g.type_of(n) == a_type}
        if not at:
            continue
        md = min(v[0] for v in at.values())
        if md != hops:
            continue
        cands = [n for n, v in at.items() if v[0] == md]
        if len(cands) != 1:
            continue
        gold = cands[0]
        gp = at[gold][1]
        if len(gp) != hops:
            continue
        out.append({
            "qid": f"{qid_prefix}{qid:03d}",
            "start": start, "start_type": s_type, "answer_type": a_type,
            "hops": hops, "budget": 4, "gold": gold,
            "gold_path": [[r, n] for r, n in gp],
            "question": tmpl.format(s=start), "template": tname,
        })
        qid += 1
    return out, qid


def generate_transfer_benchmark(g, seed=2027):
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for e in g.entities():
        by_type[g.type_of(e)].append(e)
    for t in by_type:
        by_type[t] = sorted(by_type[t])
        rng.shuffle(by_type[t])
    base_ents = {t: set(v[:max(1, int(len(v) * 0.55))]) for t, v in by_type.items()}
    novel_ents = {t: set(v) - base_ents[t] for t, v in by_type.items()}
    tmap = {t[4]: t for t in TEMPLATES}

    out = {"base_dev": [], "base_test": [], "novel_supp": [], "novel_test": []}
    qid = 1
    for t in BASE_TEMPLATES:
        spec = tmap[t]
        s_type = spec[0]
        qs, qid = _gen_from_pool(g, by_type, base_ents[s_type], spec, 18, rng,
                                 "BD", qid)
        out["base_dev"].extend(qs[:6])
        out["base_test"].extend(qs[6:18])
    for t in NOVEL_TEMPLATES:
        spec = tmap[t]
        s_type = spec[0]
        n_total = 21 if t == "机构→国家" else 24
        qs, qid = _gen_from_pool(g, by_type, novel_ents[s_type], spec, 40, rng,
                                 "NT", qid)
        # 前 6 题作支持池，其余（最多 12 题）作测试；机构→国家起始实体有限，取到多少算多少
        supp = qs[:6]
        test = qs[6:6 + 12]
        for q in supp:
            q["qid"] = q["qid"].replace("NT", "NS", 1)
        out["novel_supp"].extend(supp)
        out["novel_test"].extend(test)
    return out


def get_transfer_benchmark(g=None, path=None):
    path = Path(path or TRANSFER_PATH)
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    g = g or get_graph()
    bench = generate_transfer_benchmark(g)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(bench, f, ensure_ascii=False, indent=1)
    return bench


if __name__ == "__main__":
    g = get_graph()
    bench = get_transfer_benchmark(g)
    for k, v in bench.items():
        print(k, len(v), {t: sum(1 for q in v if q["template"] == t) for t in sorted(set(q["template"] for q in v))})
