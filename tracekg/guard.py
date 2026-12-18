# -*- coding: utf-8 -*-
"""guard.py —— 大模型语义引导的护栏（LLM Guard）

动机（来自课堂报告 3 的失败案例与报告 2 的“置信分级 / 软回退”思想）：
    在搜索回路中，LLM 的错误不是“答错一句话”，而是“把正确路径剪掉”；
    一票否决会让错误被搜索过程放大。本模块实现四条护栏：

    1) 权限限制：首跳不由 LLM 硬否决；答案类型节点不由 LLM 硬否决
       （前者保护入口，后者保护临门一脚）。
    2) 双重校验：同一动作独立校验两次，仅当两次一致否决时才硬否决；
       不一致时视为“存疑分支”，只施加软惩罚（允许继续竞争），
       把“一票否决”变成“延迟否决”。
    3) 置信分级：LLM 返回 confidence，低于阈值时只软惩罚、不硬否决。
    4) 延迟否决 + 回放：硬否决的分支进入隔离区（quarantine）；若主搜索失败，
       在开启隔离分支的第二次搜索中回放它们（回退重试）。

这些机制共同保证：任何单次 LLM 误判都不会让正确路径被不可恢复地删除。
"""
import heapq

from .search import Node, SearchResult, _children, _is_goal, _visited_of, relevant_set
from .hybrid import HybridSearcher


class GuardedSearcher(HybridSearcher):
    def __init__(self, g, stats, heuristic, rules=None, classifier=None, llm=None,
                 alpha=1.0, beta=0.8, gamma=2.0, ml_prune=0.0,
                 use_rules=True, use_ml=True, use_llm=True,
                 protect_first_hop=False, protect_goal_type=False,
                 double_check=False, conf_gate=0.0, replay=False,
                 soft_penalty=1.5, replay_penalty=0.0,
                 score_double_check=None):
        super().__init__(g, stats, heuristic, rules=rules, classifier=classifier,
                         llm=llm, alpha=alpha, beta=beta, gamma=gamma,
                         ml_prune=ml_prune, use_rules=use_rules, use_ml=use_ml,
                         use_llm=use_llm)
        self.protect_first_hop = protect_first_hop
        self.protect_goal_type = protect_goal_type
        self.double_check = double_check
        self.conf_gate = conf_gate
        self.replay = replay
        self.soft_penalty = soft_penalty
        self.replay_penalty = replay_penalty
        # 双重校验开启时，打分默认也取两次均值（可用参数单独关闭）
        self.score_double_check = double_check if score_double_check is None else score_double_check
        # 统计
        self.llm_veto = 0
        self.llm_soft_veto = 0
        self.llm_disagree = 0
        self.replay_used = 0
        self.replayed_edges = 0
        self._q_cache = {}

    # ------------------------------------------------------------ 单次/双重校验
    def _validate_once(self, q, path, edge, stream):
        if hasattr(self.llm, "validate_conf"):
            ok, conf, reason = self.llm.validate_conf(q, path, edge, stream=stream)
        else:
            ok, reason = self.llm.validate(q, path, edge)
            conf = 0.8
        return bool(ok), float(conf), reason

    def _assess(self, q, path, edge, child):
        """返回 dict: allow(bool), penalty(float), why(str), conf, hard(bool)。

        仅当“双重校验一致否决 + 权限允许 + 置信度足够”时才 hard veto。
        """
        key = (q["qid"], tuple(path), edge[0], edge[1])
        if key in self._q_cache:
            return self._q_cache[key]
        self.llm_calls += 1
        ok1, c1, r1 = self._validate_once(q, path, edge, 0)
        if self.double_check:
            ok2, c2, r2 = self._validate_once(q, path, edge, 1)
            conf = round((c1 + c2) / 2.0, 3)
            if ok1 and ok2:
                res = {"allow": True, "penalty": 0.0, "hard": False,
                       "why": "双检一致放行", "conf": conf}
            elif (not ok1) and (not ok2):
                res = {"allow": False, "penalty": 0.0, "hard": True,
                       "why": "双检一致否决：" + (r1 or r2), "conf": conf}
            else:
                self.llm_disagree += 1
                res = {"allow": True, "penalty": self.soft_penalty, "hard": False,
                       "why": "双检不一致，转为存疑分支（软惩罚）", "conf": conf}
        else:
            conf = c1
            if ok1:
                res = {"allow": True, "penalty": 0.0, "hard": False,
                       "why": "放行", "conf": conf}
            else:
                res = {"allow": False, "penalty": 0.0, "hard": True,
                       "why": "否决：" + r1, "conf": conf}

        # ---- 护栏 1：权限限制 ----
        if res["hard"]:
            protected = None
            if self.protect_first_hop and len(path) == 0:
                protected = "首跳受保护"
            elif self.protect_goal_type and self.g.type_of(child.entity) == q["answer_type"]:
                protected = "答案类型节点受保护"
            # ---- 护栏 3：置信分级 ----
            if protected is not None:
                res = {"allow": True, "penalty": self.soft_penalty, "hard": False,
                       "why": f"{protected}，原否决降级为软惩罚", "conf": conf}
                self.llm_soft_veto += 1
            elif self.conf_gate > 0 and conf < self.conf_gate:
                res = {"allow": True, "penalty": self.soft_penalty, "hard": False,
                       "why": f"置信度 {conf:.2f} 低于门限 {self.conf_gate:.2f}，降级为软惩罚",
                       "conf": conf}
                self.llm_soft_veto += 1
            else:
                self.llm_veto += 1
        elif res["penalty"] > 0 and not self.double_check:
            self.llm_soft_veto += 1
        elif res["penalty"] > 0 and self.double_check:
            self.llm_soft_veto += 1
        self._q_cache[key] = res
        return res

    def _llm_score_guarded(self, q, path):
        if not path:
            return 0.0
        key = (q["qid"], tuple(path))
        if key in self._s_cache:
            return self._s_cache[key]
        self.llm_calls += 1
        if self.score_double_check:
            s1 = self.llm.score(q, path, stream=0) if self._accepts_stream() else self.llm.score(q, path)
            s2 = self.llm.score(q, path, stream=1) if self._accepts_stream() else self.llm.score(q, path)
            s = 0.5 * (s1 + s2)
        else:
            s = self.llm.score(q, path, stream=0) if self._accepts_stream() else self.llm.score(q, path)
        self._s_cache[key] = s
        return s

    def _accepts_stream(self):
        try:
            import inspect
            return "stream" in inspect.signature(self.llm.score).parameters
        except Exception:
            return False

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
            s = self._llm_score_guarded(q, node.path)
            val -= self.gamma * s
        node.ml_p = p
        node.llm_s = s
        return val, p

    def _priority_with_penalty(self, node, q, penalty=0.0):
        val, p = self._priority(node, q)
        node.guard_penalty = penalty
        return val + penalty, p

    # ------------------------------------------------------------ 搜索主流程
    def search(self, q, budget=600, record_trace=False):
        """带护栏的搜索；若主搜索失败且 replay=True，则回放隔离分支一次。"""
        self_result = self._search_pass(q, budget, record_trace=record_trace,
                                        replay_set=None, pass_id=0)
        if self_result.answer is not None or not self.replay:
            return self_result
        quarantine = getattr(self, "_last_quarantine", set())
        if not quarantine:
            return self_result
        self.replay_used += 1
        second = self._search_pass(q, budget, record_trace=record_trace,
                                   replay_set=quarantine, pass_id=1)
        # 合并两次搜索的统计与轨迹
        total_expanded = self_result.expanded + second.expanded
        total_generated = self_result.generated + second.generated
        total_valid = self_result.valid_expanded + second.valid_expanded
        alg = "Hybrid+Guard" if second.answer is not None else "Hybrid+Guard"
        trace = second.trace
        if trace is not None:
            trace["replayed_pass"] = True
            trace["pass1_expanded"] = self_result.expanded
            trace["pass1_trace"] = self_result.trace
        meta = dict(second.meta or {})
        meta.update({"replay_used": True, "pass1_expanded": self_result.expanded,
                     "total_expanded": total_expanded})
        return SearchResult(second.answer, second.path, total_expanded,
                            total_generated, second.steps, total_valid, alg,
                            trace=trace, meta=meta)

    def _search_pass(self, q, budget, record_trace=False, replay_set=None, pass_id=0):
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
        quarantine = set()
        trace = ({"expanded": [], "pruned": [], "steps": [], "pass_id": pass_id}
                 if record_trace else None)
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
                self._last_quarantine = quarantine
                meta = self._build_meta(expanded_nodes, node)
                meta.update(self._guard_stats(quarantine, replay_set))
                return SearchResult(node.entity, list(node.path), expanded,
                                    generated, node.depth, valid,
                                    "Hybrid+Guard", trace=trace, meta=meta)
            for child in _children(self.g, node, _visited_of(node), q["budget"]):
                generated += 1
                if child.entity in closed:
                    continue
                edge = (child.path[-1][0], child.entity)
                edge_key = (tuple(node.path), edge)
                # 规则层
                if self.use_rules:
                    ok, rule, reason = self.rules.check(q, node.path, edge, child.depth)
                    if not ok:
                        if trace is not None:
                            trace["pruned"].append({
                                "entity": child.entity, "depth": child.depth,
                                "source": "rule", "rule": rule, "reason": reason,
                                "path": [[r, n] for r, n in child.path]})
                        continue
                penalty = 0.0
                if self.use_llm:
                    if replay_set is not None and edge_key in replay_set:
                        # 回放被隔离的分支：跳过 LLM 否决，但保留结构排序与少量惩罚
                        penalty = self.replay_penalty
                        self.replayed_edges += 1
                        if trace is not None:
                            trace["pruned"].append({
                                "entity": child.entity, "depth": child.depth,
                                "source": "replay", "reason": "回放隔离分支",
                                "path": [[r, n] for r, n in child.path]})
                    else:
                        assess = self._assess(q, node.path, edge, child)
                        if not assess["allow"]:
                            quarantine.add(edge_key)
                            if trace is not None:
                                trace["pruned"].append({
                                    "entity": child.entity, "depth": child.depth,
                                    "source": "llm_veto", "reason": assess["why"],
                                    "conf": assess["conf"],
                                    "path": [[r, n] for r, n in child.path]})
                            continue
                        penalty = assess["penalty"]
                        if penalty > 0 and trace is not None:
                            trace["pruned"].append({
                                "entity": child.entity, "depth": child.depth,
                                "source": "llm_soft", "reason": assess["why"],
                                "conf": assess["conf"],
                                "path": [[r, n] for r, n in child.path]})
                if self.use_ml:
                    from .ml import node_features
                    x = node_features(self.g, self.stats, q, child)
                    p = float(self.clf.predict_proba([x])[0])
                    if p < self.ml_prune:
                        self.ml_prune_cnt += 1
                        continue
                child.h, _ = self._priority_with_penalty(child, q, penalty)
                child.f = child.g + child.h
                child.order = counter
                counter += 1
                heapq.heappush(heap, (child.f, child.order, child))
        self._last_quarantine = quarantine
        meta = self._build_meta(expanded_nodes, None)
        meta.update(self._guard_stats(quarantine, replay_set))
        return SearchResult(None, [], expanded, generated, 0, valid,
                            "Hybrid+Guard", trace=trace, meta=meta)

    def _guard_stats(self, quarantine, replay_set):
        return {
            "quarantine_size": len(quarantine),
            "replayed_edges": self.replayed_edges,
            "llm_calls": self.llm_calls,
            "llm_veto": self.llm_veto,
            "llm_soft_veto": self.llm_soft_veto,
            "llm_disagree": self.llm_disagree,
        }
