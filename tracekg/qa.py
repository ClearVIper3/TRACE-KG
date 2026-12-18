# -*- coding: utf-8 -*-
"""
qa.py —— 多跳问答集构建

每条问题是一个五元组：
    (qid, 起始实体, 答案类型, 最大跳数预算 K, 标准答案, 标准路径, 问题文本, 模板名)

问题生成不是人工编的，而是从图谱结构反推：
   对每个候选起始实体，做 BFS 求出“首次到达某类型实体”的最短距离 k，
   只保留 2<=k<=4 且该距离上该类实体**恰好唯一**的样本 —— 这保证答案唯一，
   也保证该问题确实需要 k 跳才能回答（不可能在更短路径上答对）。
"""
import json
import os
import random
from collections import deque, defaultdict
from .kg import get_graph

# 模板：起始类型, 答案类型, 跳数, 问题文本模板
TEMPLATES = [
    ("论文", "机构", 2, "《{s}》这篇论文的作者来自哪个机构？", "论文→机构"),
    ("作者", "城市", 2, "作者{s}所在机构位于哪座城市？", "作者→城市"),
    ("机构", "国家", 2, "机构{s}所在的城市属于哪个国家？", "机构→国家"),
    ("论文", "城市", 3, "《{s}》这篇论文的作者所在机构位于哪座城市？", "论文→城市"),
    ("作者", "国家", 3, "作者{s}所在机构所在的城市属于哪个国家？", "作者→国家"),
    ("论文", "国家", 4, "《{s}》这篇论文的作者所在机构所在的城市属于哪个国家？", "论文→国家"),
]


def bfs_distances(g, start, max_depth=4):
    """返回 {节点: (距离, 路径)}，路径为 [(关系, 节点), ...]"""
    dist = {start: (0, [])}
    q = deque([start])
    while q:
        cur = q.popleft()
        d, path = dist[cur]
        if d >= max_depth:
            continue
        for rel, nxt in g.out_edges(cur):
            if nxt in dist:
                continue
            dist[nxt] = (d + 1, path + [(rel, nxt)])
            q.append(nxt)
    return dist


def generate(g, per_template=20, seed=7):
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for e in g.entities():
        by_type[g.type_of(e)].append(e)

    questions, qid = [], 0
    for s_type, a_type, hops, tmpl, tname in TEMPLATES:
        pool = sorted(by_type[s_type])
        rng.shuffle(pool)
        picked = 0
        for start in pool:
            if picked >= per_template:
                break
            dist = bfs_distances(g, start, max_depth=hops)
            # 该类型在最短距离上的节点
            at = {n: v for n, v in dist.items() if g.type_of(n) == a_type}
            if not at:
                continue
            min_d = min(v[0] for v in at.values())
            if min_d != hops:
                continue
            cands = [n for n, v in at.items() if v[0] == min_d]
            if len(cands) != 1:
                continue
            gold = cands[0]
            gold_path = at[gold][1]
            # 路径长度必须等于跳数（BFS 最短路径）
            if len(gold_path) != hops:
                continue
            qid += 1
            questions.append({
                "qid": f"Q{qid:03d}",
                "start": start,
                "start_type": s_type,
                "answer_type": a_type,
                "hops": hops,
                "budget": 4,
                "gold": gold,
                "gold_path": [[r, n] for r, n in gold_path],
                "question": tmpl.format(s=start),
                "template": tname,
            })
            picked += 1
    return questions


def split(questions, dev_ratio=0.4, seed=11):
    """按模板分层抽样，保证 dev/test 各跳数分布一致"""
    rng = random.Random(seed)
    by_t = defaultdict(list)
    for q in questions:
        by_t[q["template"]].append(q)
    dev, test = [], []
    for t, qs in by_t.items():
        qs = sorted(qs, key=lambda x: x["qid"])
        rng.shuffle(qs)
        n_dev = max(1, int(len(qs) * dev_ratio))
        dev.extend(qs[:n_dev])
        test.extend(qs[n_dev:])
    dev.sort(key=lambda x: x["qid"])
    test.sort(key=lambda x: x["qid"])
    return dev, test


def get_qa(data_dir=None, per_template=20):
    if data_dir is None:
        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    qa_path = os.path.join(data_dir, "qa_all.json")
    dev_path = os.path.join(data_dir, "qa_dev.json")
    te_path = os.path.join(data_dir, "qa_test.json")
    if os.path.exists(dev_path) and os.path.exists(te_path):
        with open(dev_path, encoding="utf-8") as f:
            dev = json.load(f)
        with open(te_path, encoding="utf-8") as f:
            test = json.load(f)
        with open(qa_path, encoding="utf-8") as f:
            allq = json.load(f)
        return allq, dev, test
    g = get_graph(data_dir)
    allq = generate(g, per_template=per_template)
    dev, test = split(allq)
    os.makedirs(data_dir, exist_ok=True)
    for path, obj in ((qa_path, allq), (dev_path, dev), (te_path, test)):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
    return allq, dev, test


if __name__ == "__main__":
    g = get_graph()
    allq, dev, test = get_qa()
    print(f"问答总数 {len(allq)}，dev {len(dev)}，test {len(test)}")
    by_hop = defaultdict(int)
    by_t = defaultdict(int)
    for q in allq:
        by_hop[q["hops"]] += 1
        by_t[q["template"]] += 1
    print("按跳数分布：", dict(sorted(by_hop.items())))
    print("按模板分布：", dict(by_t))
    print("\n示例：")
    for q in allq[:3] + allq[-3:]:
        print(f"  [{q['qid']}] {q['question']}")
        print(f"        答案={q['gold']}（{q['answer_type']}，{q['hops']}跳）")
        print(f"        标准路径：" + " -> ".join(f"{r}:{n}" for r, n in q["gold_path"]))
