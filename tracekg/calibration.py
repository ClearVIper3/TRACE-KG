# -*- coding: utf-8 -*-
"""calibration.py —— 小样本结构/特征校准与置信度校准

对应课堂报告 4 的“特征分布校准（FDC）+ shot 自适应”思想，在 TRACE-KG 中
落到两个校准对象上：

1) 结构统计校准（FSC-Struct）
   启发函数依赖类型链剩余跳数 rem[answer_type, entity_type] 与关系先验。
   当新模板/新领域只有 k 个标注样例时，用样例的 gold path 统计量向“结构相似
   基模板”的统计先验收缩：
       θ_cal = α·θ_support + (1−α)·θ_prior,   α = k / (k + λ)
   k=0 时完全使用基模板先验，k 增大时逐步信任支持集。

2) 特征分布校准（FSC-Feature）
   路径价值分类器的 7 维节点特征在新模板上存在分布漂移。为每个基模板维护
   特征均值/方差记忆库，检索结构最相似的基模板作先验，对支持集特征统计做
   均值-方差收缩后，再以“近似恒等”的方式迁移分类器参数并做近端微调。

3) 置信度校准（Shot-Adaptive Platt）
   把搜索给出的原始置信分数（logit）校准为“答对概率”。校准器以恒等映射
   (a=1,b=0) 为先验、以带 L2 收缩的 Newton 法在 k 个支持样例上拟合：
       p_cal = σ(a·logit(p_raw) + b)
   收缩强度固定，因此 k 越小越接近恒等、k 越大越贴近数据——样本复杂度自适应。
"""
import math
from collections import defaultdict

import numpy as np

from .heuristic import HeuristicStats
from .ml import PathValueClassifier

EPS = 1e-8


# ================================================================ 基础工具
def sigmoid(z):
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1.0 - p))


def _cos(a, b):
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


# ================================================================ 1) 结构统计校准
def support_stats(g, questions):
    """从少量支持样例的 gold path 统计类型链剩余跳数与关系先验。"""
    rem_sum, rem_cnt = defaultdict(float), defaultdict(int)
    rel_cnt, rel_tot = defaultdict(int), defaultdict(int)
    for q in questions:
        a_type = q["answer_type"]
        path = q["gold_path"]
        n = len(path)
        types = [g.type_of(q["start"])] + [g.type_of(node) for _, node in path]
        for i, t in enumerate(types[:-1]):
            rem_sum[(a_type, t)] += (n - i)
            rem_cnt[(a_type, t)] += 1
        for r, _ in path:
            rel_cnt[(a_type, r)] += 1
            rel_tot[a_type] += 1
    rem = {k: rem_sum[k] / rem_cnt[k] for k in rem_cnt}
    rel = {(a, r): rel_cnt[(a, r)] / rel_tot[a] for (a, r) in rel_cnt}
    return {"rem": rem, "rel": rel, "rem_cnt": dict(rem_cnt), "rel_cnt": dict(rel_cnt)}


START_TYPES = ["论文", "作者", "机构"]
ANSWER_TYPES = ["机构", "城市", "国家"]


def schema_vector(q, hops_max=4.0):
    s = q.get("start_type", "")
    a = q["answer_type"]
    return ([1.0 if s == t else 0.0 for t in START_TYPES]
            + [1.0 if a == t else 0.0 for t in ANSWER_TYPES]
            + [q["hops"] / hops_max])


def schema_sim(q1, q2):
    """结构相似度：起点类型/答案类型/跳数（高斯核）+ 同类型奖励。"""
    v1, v2 = schema_vector(q1), schema_vector(q2)
    base = _cos(v1, v2)
    bonus = 0.25 * (q1["answer_type"] == q2["answer_type"]) \
        + 0.15 * (q1.get("start_type") == q2.get("start_type")) \
        + 0.10 * (q1["hops"] == q2["hops"])
    return base + bonus


class TemplateStatBank:
    """结构先验记忆库：每个基模板保存其统计量与 schema。"""

    def __init__(self, g, base_questions):
        self.g = g
        self.groups = defaultdict(list)
        for q in base_questions:
            self.groups[q["template"]].append(q)
        self.templates = sorted(self.groups)
        self.stats = {t: HeuristicStats(g, qs) for t, qs in self.groups.items()}
        self.sample_q = {t: self.groups[t][0] for t in self.templates}
        self.global_stats = HeuristicStats(g, base_questions)

    def retrieve(self, q, k=2):
        scored = sorted(((schema_sim(q, self.sample_q[t]), t) for t in self.templates),
                        reverse=True)
        return [t for _, t in scored[:k]]

    def prior_stats(self, q, k=2):
        """返回结构最相似基模板合并后的统计视图；无基模板则返回全局统计。"""
        if not self.templates:
            return self.global_stats
        ts = self.retrieve(q, k=k)
        qs = [x for t in ts for x in self.groups[t]]
        return HeuristicStats(self.g, qs)


class CalibratedStats:
    """把支持集统计量向基模板先验收缩后的统计视图（接口与 HeuristicStats 兼容）。"""

    def __init__(self, g, prior_stats, support_questions=None, alpha=None, lam=2.0):
        self.g = g
        self.prior = prior_stats
        sup = support_questions or []
        ss = support_stats(g, sup)
        self.rem_s = ss["rem"]
        self.rel_s = ss["rel"]
        self.k = len(sup)
        self.alpha = self.k / (self.k + lam) if alpha is None else float(alpha)
        # 供 Heuristic 使用的字段
        self.max_deg = prior_stats.max_deg
        self.default_rem = prior_stats.default_rem
        self.global_rem = prior_stats.global_rem

    def remaining(self, a_type, t):
        if t == a_type:
            return 0.0
        prior = self.prior.remaining(a_type, t)
        if (a_type, t) in self.rem_s:
            return self.alpha * self.rem_s[(a_type, t)] + (1.0 - self.alpha) * prior
        return prior

    def rel_p(self, a_type, r):
        prior = self.prior.rel_p(a_type, r)
        if (a_type, r) in self.rel_s:
            return self.alpha * self.rel_s[(a_type, r)] + (1.0 - self.alpha) * prior
        return prior


def few_shot_stats(g, base_questions, support_questions, q, bank=None,
                   k_neighbors=2, lam=2.0, alpha=None):
    """为非基模板问题构造校准后的统计视图。

    bank 为 None 时退化为全局基统计；提供 bank 时先检索结构相似基模板作为先验。
    """
    if bank is not None:
        prior = bank.prior_stats(q, k=k_neighbors)
    else:
        prior = HeuristicStats(g, base_questions)
    return CalibratedStats(g, prior, support_questions, alpha=alpha, lam=lam)


# ================================================================ 2) 特征分布校准
def collect_feature_stats(g, questions, stats):
    from .hybrid import collect_training
    X, y = collect_training(g, questions, stats)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(X) == 0:
        return np.zeros(7), np.ones(7), X, y
    return X.mean(axis=0), X.var(axis=0), X, y


class FeatureBank:
    """每个基模板的节点特征均值/方差记忆库（对应报告 4 的基类分布记忆库）。"""

    def __init__(self, g, base_questions, stats):
        self.g = g
        self.stats = stats
        self.groups = defaultdict(list)
        for q in base_questions:
            self.groups[q["template"]].append(q)
        self.templates = sorted(self.groups)
        self.bank = {}
        for t in self.templates:
            mu, var, _, _ = collect_feature_stats(g, self.groups[t], stats)
            self.bank[t] = (mu, var)
        self.sample_q = {t: self.groups[t][0] for t in self.templates}
        mu_all, var_all, _, _ = collect_feature_stats(g, base_questions, stats)
        self.global_bank = (mu_all, var_all)

    def retrieve(self, q, k=2):
        scored = sorted(((schema_sim(q, self.sample_q[t]), t) for t in self.templates),
                        reverse=True)
        return [t for _, t in scored[:k]]

    def prior(self, q, k=2):
        if not self.templates:
            return self.global_bank
        ts = self.retrieve(q, k=k)
        mus = np.mean([self.bank[t][0] for t in ts], axis=0)
        vars_ = np.mean([self.bank[t][1] for t in ts], axis=0)
        return mus, vars_


class FeatureCalibrator:
    """FDC 式特征均值-方差校准。"""

    def __init__(self, bank, k_neighbors=2, lam_mean=2.0, lam_var=2.0):
        self.bank = bank
        self.k_neighbors = k_neighbors
        self.lam_mean = lam_mean
        self.lam_var = lam_var

    def calibrate(self, q, support_questions):
        mu_b, var_b = self.bank.prior(q, k=self.k_neighbors)
        if not support_questions:
            return mu_b, np.sqrt(var_b + EPS)
        mu_s, var_s, _, _ = collect_feature_stats(self.bank.g, support_questions,
                                                  self.bank.stats)
        k = len(support_questions)
        a = k / (k + self.lam_mean)
        b = k / (k + self.lam_var)
        mu_cal = a * mu_s + (1.0 - a) * mu_b
        var_cal = b * var_s + (1.0 - b) * var_b
        return mu_cal, np.sqrt(var_cal + EPS)


def adapt_classifier(clf, support_X, support_y, mu_cal, sigma_cal,
                     lam=0.5, lr=0.05, epochs=400, pos_weight=4.0,
                     transport=True):
    """把基类路径价值分类器迁移到新模板（特征重标定 + 近端微调）。

    transport=True 时先按标准化参数变化对 (w,b) 做解析搬运，使 mu_cal/sigma_cal
    下分类器仍近似等于原分类器；随后在支持集上以 L2 近端项微调。
    """
    X = np.asarray(support_X, dtype=float)
    y = np.asarray(support_y, dtype=float)
    w0, b0 = np.asarray(clf.w, dtype=float).copy(), float(clf.b)
    if len(y) == 0 or y.sum() == 0:
        new = PathValueClassifier()
        new.w, new.b = w0, b0
        new.mu, new.sigma = np.asarray(clf.mu), np.asarray(clf.sigma)
        new.loss_curve = []
        return new

    if transport:
        ratio = np.asarray(sigma_cal) / (np.asarray(clf.sigma) + EPS)
        w_init = w0 * ratio
        b_init = b0 + float(((w0 * (np.asarray(mu_cal) - np.asarray(clf.mu)))
                             / (np.asarray(clf.sigma) + EPS)).sum())
    else:
        w_init, b_init = w0.copy(), b0

    Z = (X - np.asarray(mu_cal)) / (np.asarray(sigma_cal) + EPS)
    w, b = w_init.copy(), b_init
    sw = np.where(y > 0.5, pos_weight, 1.0)
    sw = sw / sw.mean()
    n = len(y)
    for _ in range(epochs):
        p = sigmoid((Z * w).sum(axis=1) + b)
        err = sw * (p - y)
        gw = (Z * err[:, None]).sum(axis=0) / n + lam * (w - w_init)
        gb = float(np.mean(err)) + lam * 0.1 * (b - b_init)
        w -= lr * gw
        b -= lr * gb
    new = PathValueClassifier()
    new.w, new.b = w, b
    new.mu, new.sigma = np.asarray(mu_cal), np.asarray(sigma_cal)
    new.loss_curve = []
    return new


# ================================================================ 3) 置信度校准
class PlattCalibrator:
    """带恒等先验的 Platt 校准（Newton 法）。

        p_cal = σ(a · logit(p_raw) + b)

    目标：Σ NLL + (reg/2)·[(a−1)² + b²]。
    reg 固定时，支持样本 k 越大，数据项相对先验越强，校准越“敢”偏离恒等，
    因而天然实现随 shot 数自适应。k=0 时返回恒等映射。
    """

    def __init__(self, reg=2.0, max_iter=30):
        self.reg = float(reg)
        self.max_iter = max_iter
        self.a, self.b = 1.0, 0.0

    def fit(self, raw_probs, y_true):
        l = logit(raw_probs)
        y = np.asarray(y_true, dtype=float)
        a, b = 1.0, 0.0
        n = len(y)
        if n == 0:
            self.a, self.b = a, b
            return self

        def objective(a_, b_):
            z = a_ * l + b_
            return float(np.logaddexp(0.0, z).sum() - (y * z).sum()
                         + 0.5 * self.reg * ((a_ - 1.0) ** 2 + b_ ** 2))

        for _ in range(self.max_iter):
            z = np.clip(a * l + b, -30, 30)
            p = 1.0 / (1.0 + np.exp(-z))
            ga = float(((p - y) * l).sum() + self.reg * (a - 1.0))
            gb = float((p - y).sum() + self.reg * b)
            if abs(ga) + abs(gb) < 1e-7:
                break
            w = p * (1.0 - p)
            haa = float((w * l * l).sum() + self.reg)
            hab = float((w * l).sum())
            hbb = float(w.sum() + self.reg)
            det = haa * hbb - hab * hab
            if abs(det) < 1e-12:
                break
            da = (hbb * ga - hab * gb) / det
            db = (haa * gb - hab * ga) / det
            # 阻尼牛顿 + 回溯线搜索，避免可分/退化数据上的过冲
            cur = objective(a, b)
            step = 1.0
            improved = False
            for _ls in range(25):
                a2, b2 = a - step * da, b - step * db
                if objective(a2, b2) <= cur - 1e-12:
                    a, b = a2, b2
                    improved = True
                    break
                step *= 0.5
            if not improved:
                break
            if abs(step * da) + abs(step * db) < 1e-8:
                break
        self.a, self.b = float(a), float(b)
        return self

    def predict(self, raw_probs):
        return sigmoid(self.a * logit(raw_probs) + self.b)

    def as_dict(self):
        return {"a": self.a, "b": self.b, "reg": self.reg}


CONF_FEATURES = [
    "found", "step_ratio", "expanded_ratio", "h_ratio",
    "path_ml_mean", "path_llm_mean", "replay_used", "evidence_support",
]


def confidence_features(q, res, budget=25, evidence_support=None):
    """从搜索结果抽取置信度特征。"""
    m = res.meta or {}
    found = 1.0 if res.answer is not None else 0.0
    step_ratio = (res.steps / max(1, q["hops"])) if res.answer is not None else 0.0
    expanded_ratio = min(1.5, res.expanded / max(1.0, float(budget)))
    final_h = m.get("final_h")
    h_ratio = (float(final_h) / max(1, q["hops"])) if final_h is not None else 2.0
    return [
        found,
        step_ratio,
        expanded_ratio,
        h_ratio,
        float(m.get("path_ml_mean", 0.5)),
        float(m.get("path_llm_mean", 0.0)),
        1.0 if m.get("replay_used") else 0.0,
        0.5 if evidence_support is None else float(evidence_support),
    ]


class ConfidenceModel:
    """原始置信度模型：logistic 回归把搜索信号映射为“答对概率”。"""

    def __init__(self, l2=1e-2, lr=0.15, epochs=600, pos_weight=1.0):
        self.l2 = l2
        self.lr = lr
        self.epochs = epochs
        self.pos_weight = pos_weight
        self.w = None
        self.b = 0.0
        self.mu = None
        self.sigma = None
        self.base_rate = 0.5

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.base_rate = float(np.clip(y.mean() if len(y) else 0.5, 1e-4, 1 - 1e-4))
        self.mu = X.mean(axis=0)
        self.sigma = X.std(axis=0) + 1e-6
        Z = (X - self.mu) / self.sigma
        n, d = Z.shape
        self.w = np.zeros(d)
        self.b = 0.0
        if len(set(y.tolist())) < 2:
            # 只有单一类别：退化为常数概率
            self.w = np.zeros(d)
            self.b = float(logit(np.array([self.base_rate]))[0])
            return self
        sw = np.where(y > 0.5, self.pos_weight, 1.0)
        sw = sw / sw.mean()
        for _ in range(self.epochs):
            p = sigmoid((Z * self.w).sum(axis=1) + self.b)
            err = sw * (p - y)
            gw = (Z * err[:, None]).sum(axis=0) / n + self.l2 * self.w
            gb = float(np.mean(err)) + self.l2 * self.b
            self.w -= self.lr * gw
            self.b -= self.lr * gb
        return self

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        Z = (X - self.mu) / self.sigma
        return sigmoid((Z * self.w).sum(axis=1) + self.b)

    def predict_one(self, feat):
        return float(self.predict_proba([feat])[0])

    def weights(self):
        return dict(zip(CONF_FEATURES, [float(x) for x in self.w]))
