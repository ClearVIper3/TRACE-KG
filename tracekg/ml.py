# -*- coding: utf-8 -*-
"""
ml.py —— 路径价值分类器（机器学习模块）

任务：给定“问题 + 当前部分路径”，判断这条前缀路径是否仍走在通往答案的正确路径上。
标签来源：dev 集上 BFS 扩展出的每个节点，若其实体出现在该题标准路径上则为 1，否则为 0。
模型：逻辑回归（numpy 手写，标准化 + L2 正则 + 全批量梯度下降），可解释、训练快。

该分类器在混合架构中充当“学习评估器”：与启发函数一起给节点排序，
并可对低概率分支做软剪枝。
"""
import numpy as np

FEATURES = ["type_match", "rem", "rel_prior", "deg", "depth_ratio",
            "llm_score", "is_pred"]


def node_features(g, stats, question, node, llm_score=0.0):
    """把（问题, 节点）映射成特征向量"""
    e = node.entity
    a_type = question["answer_type"]
    t = g.type_of(e)
    type_match = 1.0 if t == a_type else 0.0
    rem = 0.0 if type_match else stats.remaining(a_type, t)
    rel = node.path[-1][0] if node.path else ""
    rel_prior = stats.rel_p(a_type, rel) if rel else 0.0
    deg = g.degree(e) / stats.max_deg
    depth_ratio = node.depth / max(1, question["budget"])
    is_pred = 1.0 if abs(stats.remaining(a_type, t) - 1.0) < 0.01 else 0.0
    return [type_match, rem / 4.0, rel_prior, deg, depth_ratio, llm_score, is_pred]


class PathValueClassifier:
    def __init__(self, lr=0.3, epochs=600, l2=1e-3, pos_weight=4.0):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.pos_weight = pos_weight
        self.w = None
        self.mu = None
        self.sigma = None
        self.loss_curve = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mu = X.mean(axis=0)
        self.sigma = X.std(axis=0) + 1e-8
        Z = (X - self.mu) / self.sigma
        n, d = Z.shape
        self.w = np.zeros(d)
        b = 0.0
        # 正例极少（约1.4%），按 pos_weight 放大正例权重，避免模型退化为“全判负”
        sw = np.where(y > 0.5, self.pos_weight, 1.0)
        sw = sw / sw.mean()
        for _ in range(self.epochs):
            z = np.clip((Z * self.w).sum(axis=1) + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            grad_w = (Z * (sw * (p - y))[:, None]).sum(axis=0) / n + self.l2 * self.w
            grad_b = float(np.mean(sw * (p - y)))
            self.w -= self.lr * grad_w
            b -= self.lr * grad_b
            loss = -np.mean(sw * (y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9)))
            self.loss_curve.append(float(loss))
        self.b = b
        return self

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        Z = (X - self.mu) / self.sigma
        z = np.clip((Z * self.w).sum(axis=1) + self.b, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def evaluate(self, X, y, thr=0.5):
        p = self.predict_proba(X)
        pred = (p >= thr).astype(int)
        y = np.asarray(y)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        acc = (tp + tn) / max(1, len(y))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
                "confusion": {"TP": tp, "FP": fp, "FN": fn, "TN": tn}}

    def weights(self):
        return dict(zip(FEATURES, [float(x) for x in self.w]))
