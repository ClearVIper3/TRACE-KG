# -*- coding: utf-8 -*-
"""
ga.py —— 用遗传算法自动优化启发函数 h(n) 的参数

染色体：5 个权重 [w_rem, w_type, w_rel, w_deg, w_depth]
适应度（在 dev 集上评估，越大约好）：
    fitness = 准确率 × 1000 − 平均扩展节点数
  即：先保证答对，再在同等准确率下压缩搜索规模。

算子：锦标赛选择(规模3) + 模拟二进制/算术交叉 + 高斯变异 + 精英保留
输出：最优权重、逐代适应度曲线（用于分析收敛性与过拟合）
"""
import random

from .heuristic import WEIGHT_KEYS, Heuristic, DEFAULT_WEIGHTS
from .search import astar


def evaluate_weights(g, questions, stats, weights, budget=600):
    h = Heuristic(g, stats, weights)
    correct = 0
    exp_total = 0
    steps_total = 0
    for q in questions:
        res = astar(g, q, h, budget=budget)
        if res.answer == q["gold"]:
            correct += 1
        exp_total += res.expanded
        steps_total += res.steps
    n = max(1, len(questions))
    acc = correct / n
    avg_exp = exp_total / n
    return {
        "accuracy": acc,
        "avg_expanded": avg_exp,
        "avg_steps": steps_total / n,
        "fitness": acc * 1000 - avg_exp,
    }


class GA:
    def __init__(self, g, dev, stats, pop_size=24, generations=25, seed=2026,
                 mut_sigma=0.18, mut_rate=0.25, elite=2, budget=600,
                 seed_weights=None):
        self.g = g
        self.dev = dev
        self.stats = stats
        self.pop_size = pop_size
        self.generations = generations
        self.rng = random.Random(seed)
        self.mut_sigma = mut_sigma
        self.mut_rate = mut_rate
        self.elite = elite
        self.budget = budget
        self.history = []          # [(gen, best_fit, mean_fit, best_acc, best_exp)]
        self.best = None
        # 初始种群以“手工启发函数”为种子，其余个体在其邻域随机扰动
        self.seed_vec = [DEFAULT_WEIGHTS[k] for k in WEIGHT_KEYS]
        if seed_weights:
            self.seed_vec = [seed_weights[k] for k in WEIGHT_KEYS]

    def _rand_ind(self):
        out = []
        for v in self.seed_vec:
            v = v + self.rng.gauss(0, 0.55)
            out.append(min(2.0, max(0.0, v)))
        return out

    def _to_dict(self, ind):
        return dict(zip(WEIGHT_KEYS, ind))

    def _fit(self, ind):
        return evaluate_weights(self.g, self.dev, self.stats, self._to_dict(ind),
                                budget=self.budget)

    def run(self, verbose=True):
        pop = [list(self.seed_vec)] + [self._rand_ind() for _ in range(self.pop_size - 1)]
        scored = [(self._fit(ind), ind) for ind in pop]
        for gen in range(self.generations):
            scored.sort(key=lambda x: -x[0]["fitness"])
            best = scored[0]
            self.history.append({
                "gen": gen,
                "best_fitness": best[0]["fitness"],
                "mean_fitness": sum(s[0]["fitness"] for s in scored) / len(scored),
                "best_accuracy": best[0]["accuracy"],
                "best_expanded": best[0]["avg_expanded"],
            })
            if verbose:
                print(f"  第{gen + 1:02d}代  最优适应度={best[0]['fitness']:7.1f}  "
                      f"准确率={best[0]['accuracy']:.3f}  平均扩展={best[0]['avg_expanded']:5.1f}")
            # 精英
            new_pop = [list(ind) for _, ind in scored[:self.elite]]
            while len(new_pop) < self.pop_size:
                p1 = self._tournament(scored)
                p2 = self._tournament(scored)
                child = self._crossover(p1, p2)
                child = self._mutate(child)
                new_pop.append(child)
            pop = new_pop
            scored = [(self._fit(ind), ind) for ind in pop]

        scored.sort(key=lambda x: -x[0]["fitness"])
        best_fit, best_ind = scored[0]
        self.best = {"weights": self._to_dict(best_ind), **best_fit}
        self.population = scored
        return self.best

    def _tournament(self, scored, k=3):
        cand = self.rng.sample(scored, min(k, len(scored)))
        return max(cand, key=lambda x: x[0]["fitness"])[1]

    def _crossover(self, a, b):
        alpha = self.rng.random()
        return [alpha * x + (1 - alpha) * y for x, y in zip(a, b)]

    def _mutate(self, ind):
        out = []
        for v in ind:
            if self.rng.random() < self.mut_rate:
                v = v + self.rng.gauss(0, self.mut_sigma)
            out.append(min(2.0, max(0.0, v)))
        return out
