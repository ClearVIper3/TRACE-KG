# -*- coding: utf-8 -*-
"""
rules.py —— 轻量专家规则系统（对高风险推理分支做硬约束）

规则来源是把领域常识写成 IF-THEN：
  E1 前驱类型约束：若从当前类型再走 1 跳就能到达答案类型，则下一步必须直接走向答案类型
  E2 噪声关系禁止：答案类型为地理类（城市/国家）时，禁止走“引用”边（引用不改变机构归属）
  E3 截止类型约束：不允许走到“与答案类型无类型链关系”的孤立类型（剩余跳数估计为无穷）
  E4 枢纽剪枝：深度已 >= 3 且节点出度超过阈值时不再展开（避免在会议/主题枢纽上扩散）

每条规则命中都会记录，便于统计“规则拦截了多少冗余分支”。
"""


class RuleEngine:
    def __init__(self, g, stats, hub_degree=10, enabled=None):
        self.g = g
        self.stats = stats
        self.hub_degree = hub_degree
        self.enabled = enabled or {"E1", "E2", "E3", "E4"}
        self.hits = {k: 0 for k in ("E1", "E2", "E3", "E4")}
        self.checks = 0

    def check(self, question, path, edge, depth):
        """返回 (allowed, rule, reason)"""
        self.checks += 1
        rel, nxt = edge
        a_type = question["answer_type"]
        cur = path[-1][1] if path else question["start"]
        cur_type = self.g.type_of(cur)
        nxt_type = self.g.type_of(nxt)
        rem_cur = self.stats.remaining(a_type, cur_type)
        rem_nxt = self.stats.remaining(a_type, nxt_type)

        # E1 前驱类型约束
        if "E1" in self.enabled and rem_cur <= 1.5 and nxt_type != a_type:
            self.hits["E1"] += 1
            return False, "E1", f"距答案仅约{rem_cur:.1f}跳，下一步必须走向{a_type}，而候选是{nxt_type}"

        # E2 噪声关系禁止
        if "E2" in self.enabled and a_type in ("城市", "国家") and rel in ("引用", "主题论文", "收录论文"):
            self.hits["E2"] += 1
            return False, "E2", f"答案类型为{a_type}，关系“{rel}”不携带地理归属信息"

        # E3 孤立类型抑制
        if "E3" in self.enabled and rem_nxt > 4.0 and nxt_type not in ("论文", "作者", "机构", "城市", "国家"):
            self.hits["E3"] += 1
            return False, "E3", f"类型{nxt_type}与答案类型{a_type}之间缺少类型链"

        # E4 枢纽剪枝
        if "E4" in self.enabled and depth >= 3 and self.g.degree(nxt) > self.hub_degree:
            self.hits["E4"] += 1
            return False, "E4", f"深度{depth}已较深，节点{nxt}出度{self.g.degree(nxt)}过大"

        return True, "", ""

    def summary(self):
        return {"检查次数": self.checks, **{f"{k}拦截": v for k, v in self.hits.items()}}
