# -*- coding: utf-8 -*-
"""
heuristic.py —— 特征化启发函数 h(n)

思路：h(n) 估计“从当前节点继续走到答案还需要多少代价”。
由于搜索者只知道答案的**类型**、不知道是哪个实体，h 不能用“到目标的真实距离”，
只能用可迁移的结构信号。这些信号来自 dev 集上对标准路径的统计（不接触 test 集）：

    f1  rem[A][type(n)] : 在答案类型为 A 的问题里，处在类型 type(n) 时平均还需几跳
    f2  type_match      : 当前类型是否已经是答案类型
    f3  rel_prior[A][r] : 走入本节点的关系 r 在标准路径中出现的频率
    f4  degree_norm     : 节点出度（越大越像枢纽，越不具区分度）
    f5  branch_norm     : 出度规模（同 f4 的平滑版本，用于区分轻/重枢纽）
    f6  depth_ratio     : 当前深度 / 预算

    h(n) = w1*rem + w2*(1-type_match) + w3*(1-rel_prior)
           + w4*degree_norm + w5*depth_ratio

手工版只用 w2=1（其余为0）；GA 会搜索全部 5 个权重。

w 就是“手工设定”与“遗传算法优化”的对象。h 越小越有希望，且保证 h >= 0。
"""
from collections import defaultdict

# 手工启发函数（朴素版）：只用“当前节点类型是否就是答案类型”这一个信号。
# 这正是人工写启发式时最自然的做法——知道答案类型，但不知道答案在哪。
# 其余 4 个特征的权重留给遗传算法去发现。
DEFAULT_WEIGHTS = {
    "w_rem": 0.0,
    "w_type": 1.0,
    "w_rel": 0.0,
    "w_deg": 0.0,
    "w_depth": 0.0,
}

WEIGHT_KEYS = list(DEFAULT_WEIGHTS.keys())


class HeuristicStats:
    """从 dev 集的标准路径统计类型-距离表与关系先验（只在训练侧统计）"""

    def __init__(self, g, dev_questions):
        self.g = g
        rem_sum = defaultdict(float)      # (答案类型, 类型) -> 剩余跳数累计
        rem_cnt = defaultdict(int)
        rel_cnt = defaultdict(int)        # (答案类型, 关系) -> 出现次数
        rel_tot = defaultdict(int)
        global_rem = defaultdict(float)   # 类型 -> 平均剩余（跨答案类型兜底）
        global_cnt = defaultdict(int)

        for q in dev_questions:
            a_type = q["answer_type"]
            path = q["gold_path"]         # [[rel, node], ...]
            n = len(path)
            types_seq = [g.type_of(q["start"])] + [g.type_of(node) for _, node in path]
            rels_seq = [rel for rel, _ in path]
            for i, t in enumerate(types_seq[:-1]):        # 不含答案节点本身
                remaining = n - i
                rem_sum[(a_type, t)] += remaining
                rem_cnt[(a_type, t)] += 1
                global_rem[t] += remaining
                global_cnt[t] += 1
            for r in rels_seq:
                rel_cnt[(a_type, r)] += 1
                rel_tot[a_type] += 1

        self.rem = {k: rem_sum[k] / rem_cnt[k] for k in rem_cnt}
        self.rel_prior = {}
        for a_type in rel_tot:
            for (at, r), c in rel_cnt.items():
                if at == a_type:
                    self.rel_prior[(at, r)] = c / rel_tot[a_type]
        self.global_rem = {t: global_rem[t] / global_cnt[t] for t in global_cnt}
        self.default_rem = sum(global_rem.values()) / max(1, sum(global_cnt.values()))
        self.max_deg = max([g.degree(e) for e in g.entities()] + [1])

    def remaining(self, a_type, t):
        if t == a_type:
            return 0.0
        if (a_type, t) in self.rem:
            return self.rem[(a_type, t)]
        if t in self.global_rem:
            return self.global_rem[t]
        return self.default_rem

    def rel_p(self, a_type, r):
        return self.rel_prior.get((a_type, r), 0.05)


class Heuristic:
    def __init__(self, g, stats: HeuristicStats, weights=None):
        self.g = g
        self.stats = stats
        self.w = dict(DEFAULT_WEIGHTS)
        if weights:
            self.w.update(weights)

    def features(self, node, q):
        e = node.entity
        a_type = q["answer_type"]
        t = self.g.type_of(e)
        type_match = 1.0 if t == a_type else 0.0
        rem = 0.0 if type_match else self.stats.remaining(a_type, t)
        rel = node.path[-1][0] if node.path else ""
        rel_prior = self.stats.rel_p(a_type, rel) if rel else 0.0
        deg = self.g.degree(e) / self.stats.max_deg
        depth_ratio = node.depth / max(1, q["budget"])
        return {
            "rem": rem,
            "type_match": type_match,
            "rel_prior": rel_prior,
            "deg": deg,
            "depth_ratio": depth_ratio,
        }

    def __call__(self, node, q):
        f = self.features(node, q)
        w = self.w
        h = (w["w_rem"] * f["rem"]
             + w["w_type"] * (1.0 - f["type_match"])
             + w["w_rel"] * (1.0 - f["rel_prior"])
             + w["w_deg"] * f["deg"]
             + w["w_depth"] * f["depth_ratio"])
        return max(0.0, h)


def make_heuristic(g, dev, weights=None):
    stats = HeuristicStats(g, dev)
    return Heuristic(g, stats, weights)
