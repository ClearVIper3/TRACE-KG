# -*- coding: utf-8 -*-
"""
search.py —— 把多跳问答建模为状态空间搜索，并给出三种搜索内核

状态空间建模：
    状态 s = (当前实体, 已走深度, 已访问实体集合)
    初始状态 s0 = (问题起始实体, 0, {起始实体})
    动作 A(s) = { 沿一条出边 (关系 r, 尾实体 e) 前进一步 | e 未被访问, depth < 预算 }
    转移 s' = (e, depth+1, visited ∪ {e})
    动作代价 = 1（每走一条边代价为 1）
    终止条件 = 当前实体类型 == 问题答案类型（找到答案），或深度用完/无可用动作（失败）
    解 = 从 s0 到终止状态的动作序列（一条关系路径）

三种内核：
    BFS  —— 盲目搜索，按深度逐层扩展
    A*   —— f = g + h，h 由启发函数给出“从该节点到达答案还需多少代价”的估计
    MCTS —— UCB1 选择 + 随机模拟 + 回溯更新，适合分支因子大、无可靠 h 的场景
"""
import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Node:
    entity: str
    depth: int
    path: tuple                 # ((关系, 实体), ...)
    parent: Optional["Node"] = None
    g: int = 0
    h: float = 0.0
    f: float = 0.0
    order: int = 0              # 入堆序号，保证 f 相同时稳定出队

    def path_entities(self):
        return [self.entity] if not self.path else [p[1] for p in self.path] + [self.entity]


@dataclass
class SearchResult:
    answer: Optional[str]
    path: list                  # [(关系, 实体), ...]
    expanded: int
    generated: int
    steps: int
    valid_expanded: int
    alg: str
    trace: Optional[dict] = None   # 可视化的扩展/剪枝轨迹（由具体搜索器填充）
    meta: Optional[dict] = None    # 额外统计（重放次数、置信信号等）

    @property
    def redundant_ratio(self):
        if self.expanded == 0:
            return 0.0
        return 1.0 - self.valid_expanded / self.expanded


def _is_goal(g, node, answer_type):
    return g.type_of(node.entity) == answer_type


def _children(g, node, visited, budget):
    """动作生成：一步转移的所有合法后继"""
    out = []
    if node.depth >= budget:
        return out
    for rel, nxt in g.out_edges(node.entity):
        if nxt in visited:
            continue
        new_path = node.path + ((rel, nxt),)
        out.append(Node(entity=nxt, depth=node.depth + 1, path=new_path,
                        parent=node, g=node.depth + 1))
    return out


def _visited_of(node):
    s = {node.entity}
    for _, e in node.path:
        s.add(e)
    return s


def _count_valid(g, node, gold_path_entities):
    return 1 if node.entity in gold_path_entities else 0



# ---------------------------------------------------------------- 有效扩展集合
_REL_CACHE = {}


def relevant_set(g, q):
    """
    “有效扩展”的严格定义：同时满足
      (1) 从起点沿关系边 k 跳内可达；
      (2) 沿反向边 k 跳内可到达标准答案。
    即该节点**可能**出现在某条正确推理路径上（多作者并列等另一条等价路径也算有效）。
    避免只按唯一一条标准路径统计而把等价路径误判成冗余。
    """
    key = q["qid"]
    if key in _REL_CACHE:
        return _REL_CACHE[key]
    k = q["hops"]
    fwd, frontier = {q["start"]}, {q["start"]}
    for _ in range(k):
        nxt = set()
        for n in frontier:
            for _, t in g.out_edges(n):
                if t not in fwd:
                    nxt.add(t)
        fwd |= nxt
        frontier = nxt
    bwd, frontier = {q["gold"]}, {q["gold"]}
    for _ in range(k):
        nxt = set()
        for n in frontier:
            for _, t in g.radj.get(n, []):
                if t not in bwd:
                    nxt.add(t)
        bwd |= nxt
        frontier = nxt
    rel = fwd & bwd
    _REL_CACHE[key] = rel
    return rel


# ---------------------------------------------------------------- BFS
def bfs(g, q, budget=600):
    start = q["start"]
    answer_type = q["answer_type"]
    gold_ents = relevant_set(g, q)
    root = Node(entity=start, depth=0, path=())
    frontier = [root]
    seen = {start}
    expanded = generated = valid = 0
    while frontier:
        node = frontier.pop(0)
        if expanded >= budget:
            break
        expanded += 1
        valid += _count_valid(g, node, gold_ents)
        if _is_goal(g, node, answer_type):
            return SearchResult(node.entity, list(node.path), expanded,
                                generated, node.depth, valid, "BFS")
        for child in _children(g, node, _visited_of(node), q["budget"]):
            generated += 1
            if child.entity in seen:
                continue
            seen.add(child.entity)
            frontier.append(child)
    return SearchResult(None, [], expanded, generated, 0, valid, "BFS")


# ---------------------------------------------------------------- A*
def astar(g, q, h_fn: Callable[[str, dict], float], budget=600):
    start = q["start"]
    answer_type = q["answer_type"]
    gold_ents = relevant_set(g, q)
    root = Node(entity=start, depth=0, path=())
    root.h = h_fn(root, q)
    root.f = root.g + root.h
    counter = 1
    heap = [(root.f, 0, root)]
    best_g = {start: 0}
    closed = set()
    expanded = generated = valid = 0
    while heap:
        f, _, node = heapq.heappop(heap)
        if node.entity in closed:
            continue
        closed.add(node.entity)
        if expanded >= budget:
            break
        expanded += 1
        valid += _count_valid(g, node, gold_ents)
        if _is_goal(g, node, answer_type):
            return SearchResult(node.entity, list(node.path), expanded,
                                generated, node.depth, valid, "A*")
        for child in _children(g, node, _visited_of(node), q["budget"]):
            generated += 1
            if child.entity in closed:
                continue
            if best_g.get(child.entity, 10 ** 9) <= child.g:
                continue
            best_g[child.entity] = child.g
            child.h = h_fn(child, q)
            child.f = child.g + child.h
            child.order = counter
            counter += 1
            heapq.heappush(heap, (child.f, child.order, child))
    return SearchResult(None, [], expanded, generated, 0, valid, "A*")


# ---------------------------------------------------------------- MCTS
class MCTSNode:
    __slots__ = ("entity", "depth", "path", "parent", "children", "visits",
                 "value", "untried", "prior")

    def __init__(self, entity, depth, path, parent=None, prior=0.5):
        self.entity = entity
        self.depth = depth
        self.path = path
        self.parent = parent
        self.children = []
        self.visits = 0
        self.value = 0.0
        self.prior = prior
        self.untried = []


def _path_entities(path):
    return {e for _, e in path}


def mcts(g, q, h_fn=None, budget=600, C=1.414, rng=None):
    """UCB1 选择 + 随机模拟 + 回溯；h 只用于给子节点一个先验（不是直接决策）"""
    rng = rng or random.Random(0)
    start = q["start"]
    answer_type = q["answer_type"]
    gold_ents = relevant_set(g, q)

    def prior(node):
        if h_fn is None:
            return 0.5
        v = h_fn(node, q)                  # h 越小越有希望
        return 1.0 / (1.0 + max(0.0, v))

    def node_visited(node):
        return _path_entities(node.path) | {node.entity}

    def untried_of(node):
        vis = node_visited(node)
        return [(r, n) for r, n in g.out_edges(node.entity) if n not in vis]

    root = MCTSNode(start, 0, (), None, prior(Node(start, 0, ())))
    root.untried = untried_of(root)
    expanded = generated = valid = 0
    best = None       # (深度, 实体, 路径)

    for _ in range(budget):
        if expanded >= budget:
            break
        # ---------- 1. 选择 ----------
        node = root
        while not node.untried and node.children:
            total = sum(ch.visits for ch in node.children) or 1
            node = max(node.children, key=lambda ch: (
                ch.value / max(1, ch.visits)
                + C * math.sqrt(math.log(total + 1) / max(1, ch.visits))
                + 0.2 * ch.prior))
        # ---------- 2. 扩展 ----------
        if node.untried and node.depth < q["budget"]:
            rel, nxt = node.untried.pop()
            child = MCTSNode(nxt, node.depth + 1, node.path + ((rel, nxt),),
                             node, prior(Node(nxt, node.depth + 1, node.path + ((rel, nxt),))))
            child.untried = untried_of(child)
            node.children.append(child)
            node = child
            expanded += 1
            generated += 1
            if child.entity in gold_ents:
                valid += 1
        # ---------- 3. 模拟 ----------
        reward = 0.0
        if g.type_of(node.entity) == answer_type:
            reward = 1.0
            if best is None or node.depth < best[0]:
                best = (node.depth, node.entity, node.path)
        else:
            cur, depth = node.entity, node.depth
            cur_path = node.path
            visited = node_visited(node)
            while depth < q["budget"]:
                cand = [(r, n) for r, n in g.out_edges(cur) if n not in visited]
                if not cand:
                    break
                rel, nxt = rng.choice(cand)
                visited.add(nxt)
                cur, depth = nxt, depth + 1
                cur_path = cur_path + ((rel, nxt),)
                generated += 1
                if g.type_of(cur) == answer_type:
                    reward = 1.0
                    if best is None or depth < best[0]:
                        best = (depth, cur, cur_path)
                    break
        # ---------- 4. 回溯 ----------
        cur_node = node
        while cur_node is not None:
            cur_node.visits += 1
            cur_node.value += reward
            cur_node = cur_node.parent

    if best is not None:
        depth, entity, path = best
        return SearchResult(entity, list(path), expanded, generated, depth,
                            min(valid, expanded), "MCTS")
    return SearchResult(None, [], expanded, generated, 0, valid, "MCTS")
