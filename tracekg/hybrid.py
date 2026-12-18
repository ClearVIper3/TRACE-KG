# -*- coding: utf-8 -*-
"""hybrid.py —— “规则专家系统 + 学习评估器 + 启发搜索” 混合架构

与纯 A* 的区别：
    1) 规则层：RuleEngine 对高风险分支硬剪枝（E1~E4）
    2) 学习层：PathValueClassifier 给出“该前缀仍在正确路径上”的概率，
               作为启发值的第二信号（软排序 + 可选的极低概率软剪枝）
    3) LLM 层：对候选动作做合法性校验（可一票否决），并给出路径 reward
    4) 启发层：GA 优化后的 h(n) 仍是主排序信号

融合公式：
    val(n) = α · h(n) + β · (1 − P_ml(n)) − γ · r_llm(n)
    f(n)   = g(n) + val(n)
三项保持同一尺度（都以“扩展步数”为单位），避免归一化后深度项压过启发项。

该模块复现课堂报告 3 的混合架构，作为 TRACE-KG 的主干与对照基线；
LLM 护栏（双重校验 / 置信分级 / 延迟否决 / 回放）在 guard.py 中实现。
"""
import heapq
from collections import deque

from .search import Node, SearchResult, _children, _is_goal, _visited_of, relevant_set


class HybridSearcher:
    def __init__(self, g, stats, heuristic, rules=None, classifier=None, llm=None,
                 alpha=1.0, beta=0.8, gamma=2.0, ml_prune=0.0,
                 use_rules=True, use_ml=True, use_llm=True):
        self.g = g
        self.stats = stats
        self.h = heuristic
        self.rules = rules
        self.clf = classifier
        self.llm = llm
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.ml_prune = ml_prune
        self.use_rules = use_rules and rules is not None
        self.use_ml = use_ml and classifier is not None
        self.use_llm = use_llm and llm is not None
        self.llm_calls = 0
        self.llm_veto = 0
        self.ml_prune_cnt = 0
        self._v_cache = {}
        self._s_cache = {}

    # ---------- LLM 调用做缓存，避免重复请求 ----------
    def _edge_key(self, q, path, edge):
        return (q["qid"], tuple(path), edge[0], edge[1])

    def _llm_validate(self, q, path, edge):
        key = self._edge_key(q, path, edge)
        if key not in self._v_cache:
            self.llm_calls += 1
            self._v_cache[key] = self.llm.validate(q, path, edge)
        return self._v_cache[key]

    def _llm_score(self, q, path):
        if not path:
            return 0.0
        key = (q["qid"], tuple(path))
        if key not in self._s_cache:
            self.llm_calls += 1
            self._s_cache[key] = self.llm.score(q, path)
        return self._s_cache[key]

    def _priority(self, node, q):
        from .ml import node_features
        h = self.h(node, q)
        val = self.alpha * h
        if self.use_ml:
            x = node_features(self.g, self.stats, q, node)
            p = float(self.clf.predict_proba([x])[0])
            val += self.beta * (1.0 - p)
        else:
            p = 1.0
        s = 0.0
        if self.use_llm:
            s = self._llm_score(q, node.path)
            val -= self.gamma * s
        node.ml_p = p
        node.llm_s = s
        return val, p

    def _trace_entry(self, node, q, action="expand"):
        return {
            "qid": q["qid"], "action": action, "entity": node.entity,
            "type": self.g.type_of(node.entity), "depth": node.depth,
            "g": node.g, "h": round(getattr(node, "h", 0.0), 4),
            "f": round(getattr(node, "f", 0.0), 4),
            "ml_p": round(getattr(node, "ml_p", 1.0), 4),
            "llm_s": round(getattr(node, "llm_s", 0.0), 4),
            "path": [[r, n] for r, n in node.path],
        }

    def search(self, q, budget=600, record_trace=False):
        start = q["start"]
        a_type = q["answer_type"]
        gold_ents = relevant_set(self.g, q)
        root = Node(start, 0, ())
        root.h, _ = self._priority(root, q)
        root.f = root.g + root.h
        counter = 1
        heap = [(root.f, 0, root)]
        closed = set()
        expanded = generated = valid = 0
        trace = {"expanded": [], "pruned": [], "steps": []} if record_trace else None
        expanded_nodes = []
        while heap:
            f, _, node = heapq.heappop(heap)
            if node.entity in closed:
                continue
            closed.add(node.entity)
            if expanded >= budget:
                break
            expanded += 1
            valid += 1 if node.entity in gold_ents else 0
            expanded_nodes.append(node)
            if trace is not None:
                trace["expanded"].append(self._trace_entry(node, q))
            if _is_goal(self.g, node, a_type):
                if trace is not None:
                    trace["steps"] = [[r, n] for r, n in node.path]
                    trace["expanded_count"] = expanded
                meta = self._build_meta(expanded_nodes, node)
                return SearchResult(node.entity, list(node.path), expanded,
                                    generated, node.depth, valid, "Hybrid",
                                    trace=trace, meta=meta)
            for child in _children(self.g, node, _visited_of(node), q["budget"]):
                generated += 1
                if child.entity in closed:
                    continue
                edge = (child.path[-1][0], child.entity)
                if self.use_rules:
                    ok, rule, reason = self.rules.check(q, node.path, edge, child.depth)
                    if not ok:
                        if trace is not None:
                            trace["pruned"].append({
                                "entity": child.entity, "depth": child.depth,
                                "source": "rule", "rule": rule, "reason": reason,
                                "path": [[r, n] for r, n in child.path]})
                        continue
                if self.use_llm:
                    ok, reason = self._llm_validate(q, node.path, edge)
                    if not ok:
                        self.llm_veto += 1
                        if trace is not None:
                            trace["pruned"].append({
                                "entity": child.entity, "depth": child.depth,
                                "source": "llm_veto", "reason": reason,
                                "path": [[r, n] for r, n in child.path]})
                        continue
                if self.use_ml:
                    from .ml import node_features
                    x = node_features(self.g, self.stats, q, child)
                    p = float(self.clf.predict_proba([x])[0])
                    if p < self.ml_prune:
                        self.ml_prune_cnt += 1
                        continue
                child.h, _ = self._priority(child, q)
                child.f = child.g + child.h
                child.order = counter
                counter += 1
                heapq.heappush(heap, (child.f, child.order, child))
        meta = self._build_meta(expanded_nodes, None)
        return SearchResult(None, [], expanded, generated, 0, valid, "Hybrid",
                            trace=trace, meta=meta)

    def _build_meta(self, expanded_nodes, goal_node):
        """收集路径级信号，供置信校准与可视化使用。"""
        path = goal_node.path if goal_node is not None else []
        path_nodes = []
        if goal_node is not None:
            # 从 goal 回溯父链（Node 保留 parent）
            cur = goal_node
            while cur is not None:
                path_nodes.append(cur)
                cur = cur.parent
            path_nodes.reverse()
        ml_vals = [float(getattr(n, "ml_p", 1.0)) for n in path_nodes] or [1.0]
        llm_vals = [float(getattr(n, "llm_s", 0.0)) for n in path_nodes] or [0.0]
        return {
            "found": goal_node is not None,
            "path_nodes": len(path_nodes),
            "path_length": len(path),
            "path_ml_mean": sum(ml_vals) / len(ml_vals),
            "path_llm_mean": sum(llm_vals) / len(llm_vals),
            "final_h": round(float(getattr(goal_node, "h", 0.0)), 4) if goal_node else None,
            "final_f": round(float(getattr(goal_node, "f", 0.0)), 4) if goal_node else None,
            "expanded": len(expanded_nodes),
        }


def collect_training(g, questions, stats, llm=None, budget=600):
    """在 dev 集上用 BFS 采集“前缀路径好坏”样本，供分类器训练。"""
    from .ml import node_features
    from .search import bfs, Node
    X, y = [], []
    for q in questions:
        gold = {q["start"]} | {n for _, n in q["gold_path"]}
        root = Node(q["start"], 0, ())
        dq = deque([root])
        seen = {q["start"]}
        while dq:
            node = dq.popleft()
            sc = 0.0
            if llm is not None and node.path:
                sc = llm.score(q, node.path)
            X.append(node_features(g, stats, q, node, sc))
            y.append(1 if node.entity in gold else 0)
            if g.type_of(node.entity) == q["answer_type"]:
                continue
            for child in _children(g, node, _visited_of(node), q["budget"]):
                if child.entity in seen:
                    continue
                seen.add(child.entity)
                dq.append(child)
    return X, y
