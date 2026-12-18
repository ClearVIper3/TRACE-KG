# -*- coding: utf-8 -*-
"""llm.py —— 大模型作为搜索助手（不直接给答案）

设计约束（与课堂报告 3 一致，并在 TRACE-KG 中加固）：
    LLM 只承担三件事，且不得输出答案实体：
        1) 动作合法性校验 validate(question, path, edge) -> (allowed, reason)
        2) 路径语义打分     score(question, path) -> [0, 1]
        3) 推理链自然语言解释 explain(question, path, answer) -> str

两种后端：
    MockLLM —— 离线确定性模拟器：以“关系词-问句语义匹配 + 类型链合理性”模拟
               LLM 判断，可通过 hallucination_rate 注入错误。为了支持“双重校验”
               与“延迟否决”，每次调用的错误注入由 (问题, 路径, 动作, 校验流)
               独立哈希决定：stream=0/1 两次校验的错误事件相互独立。
    HTTPLLM —— OpenAI 兼容接口。设置环境变量即启用：
               export LLM_BASE_URL=https://api.deepseek.com/v1
               export LLM_API_KEY=sk-xxx
               export LLM_MODEL=deepseek-chat
"""
import hashlib
import json
import os
import random
import re
import urllib.request


# ---------------------------------------------------------------- 接口
class BaseLLM:
    name = "base"

    def validate(self, question, path, edge):
        raise NotImplementedError

    def score(self, question, path):
        raise NotImplementedError

    def explain(self, question, path, answer):
        raise NotImplementedError


# ---------------------------------------------------------------- Mock
REL_KEYWORDS = {
    "作者": ["作者", "谁写的", "撰写"],
    "撰写": ["论文", "写了"],
    "所属机构": ["机构", "单位", "哪家"],
    "成员": ["成员", "有哪些人"],
    "所在城市": ["城市", "哪里"],
    "位于国家": ["国家", "哪个国家"],
    "研究主题": ["主题", "方向", "研究什么"],
    "主题论文": ["论文", "哪些文章"],
    "发表于": ["会议", "发表", "期刊"],
    "收录论文": ["论文", "收录"],
    "引用": ["引用", "参考文献"],
}


def _stable_seed(*parts):
    """把调用上下文映射为跨进程稳定的随机种子（不依赖 Python 的随机化 hash）。"""
    raw = "|".join(str(p) for p in parts)
    return int(hashlib.md5(raw.encode("utf-8")).hexdigest()[:16], 16)


class MockLLM(BaseLLM):
    """确定性的“语义合理性”打分器，模拟 LLM 的判断风格与幻觉行为。"""

    name = "mock"

    def __init__(self, g, stats, hallucination_rate=0.0, seed=0):
        self.g = g
        self.stats = stats
        self.eps = hallucination_rate
        self.seed = seed
        self.injected = 0          # 注入的幻觉次数（用于统计）
        self.calls = 0

    # ---- 内部工具 ----
    def _rng(self, kind, question, path, edge, stream):
        path_key = tuple((r, n) for r, n in path) if path else ()
        edge_key = tuple(edge) if edge is not None else ()
        return random.Random(_stable_seed(self.seed, kind, question.get("qid", ""),
                                          path_key, edge_key, stream))

    def _base_validate(self, question, path, edge):
        rel, nxt = edge
        a_type = question["answer_type"]
        nxt_type = self.g.type_of(nxt)
        remaining = self.stats.remaining(a_type, nxt_type)

        kw_hit = any(k in question["question"] for k in REL_KEYWORDS.get(rel, []))
        cur = path[-1][1] if path else question["start"]
        cur_type = self.g.type_of(cur)
        plausible = remaining <= self.stats.remaining(a_type, cur_type) + 0.5
        ok = bool(kw_hit or plausible)
        # 置信度：语义与类型链信号越强，模型越“自信”；注意它与是否被注入无关，
        # 因此错误判断也可能伴随高置信度——护栏必须依靠双重校验与回放，而不能只靠置信度。
        strength = 0.55 * float(kw_hit) + 0.45 * float(plausible)
        conf = round(0.55 + 0.40 * strength, 3)
        reason = (f"关系“{rel}”与问句语义{'匹配' if kw_hit else '无直接呼应'}，"
                  f"类型链剩余约{remaining:.1f}跳{'合理' if plausible else '变远'}")
        return ok, conf, reason

    # ---- 1) 动作合法性校验（带置信度） ----
    def validate_conf(self, question, path, edge, stream=0):
        self.calls += 1
        ok, conf, reason = self._base_validate(question, path, edge)
        if self.eps > 0:
            rng = self._rng("validate", question, path, edge, stream)
            if rng.random() < self.eps:
                ok = not ok
                conf = round(rng.uniform(0.55, 0.95), 3)
                self.injected += 1
                reason = "（幻觉）" + ("放行了不合理分支" if ok else "否定了合理分支")
        return ok, conf, reason

    def validate(self, question, path, edge, stream=0):
        ok, _, reason = self.validate_conf(question, path, edge, stream=stream)
        return ok, reason

    # ---- 2) 路径 reward 打分 ----
    def _base_score(self, question, path):
        a_type = question["answer_type"]
        last_rel, last_node = path[-1]
        t = self.g.type_of(last_node)
        rem = 0.0 if t == a_type else self.stats.remaining(a_type, t)
        rel_p = self.stats.rel_p(a_type, last_rel)
        kw_hit = any(k in question["question"] for k in REL_KEYWORDS.get(last_rel, []))
        s = 0.5 * max(0.0, 1.0 - rem / 4.0) + 0.3 * min(1.0, rel_p * 5) + 0.2 * float(kw_hit)
        return max(0.0, min(1.0, s))

    def score(self, question, path, stream=0):
        if not path:
            return 0.0
        self.calls += 1
        s = self._base_score(question, path)
        if self.eps > 0:
            rng = self._rng("score", question, path, None, stream)
            if rng.random() < self.eps:
                s = rng.random()
                self.injected += 1
        return max(0.0, min(1.0, s))

    # ---- 3) 自然语言解释 ----
    def explain(self, question, path, answer):
        if not path:
            return "未能找到通往答案的推理路径。"
        steps = []
        cur = question["start"]
        for rel, nxt in path:
            steps.append(f"由「{cur}」沿「{rel}」关系得到「{nxt}」")
            cur = nxt
        chain = "，".join(steps)
        return (f"问题：{question['question']}\n"
                f"推理链：{chain}，因此答案是「{answer}」。\n"
                f"共 {len(path)} 跳，终点实体类型为「{self.g.type_of(answer)}」，"
                f"与问句要求的答案类型一致。")


# ---------------------------------------------------------------- HTTP
PROMPT_VALIDATE = """你是知识图谱多跳推理的搜索助手。禁止回答最终答案，只判断“下一步动作是否合法”。
问题：{q}
当前路径：{path}
候选动作：沿关系“{rel}”走到实体“{nxt}”（类型：{ntype}）
只输出 JSON：{{"allowed": true/false, "confidence": 0到1之间的小数, "reason": "一句话"}}"""

PROMPT_SCORE = """你是知识图谱多跳推理的搜索助手。禁止回答最终答案，只给这条路径打分。
问题：{q}
当前路径：{path}
输出 JSON：{{"score": 0到1之间的小数, "reason": "一句话"}}"""

PROMPT_EXPLAIN = """把下面这条知识图谱推理链改写成通顺的中文解释（不要新增事实）：
问题：{q}
路径：{path}
答案：{ans}"""


class HTTPLLM(BaseLLM):
    name = "http"

    def __init__(self, g, stats, hallucination_rate=0.0, seed=0):
        self.g = g
        self.stats = stats
        self.eps = hallucination_rate
        self.seed = seed
        self.injected = 0
        self.calls = 0
        self.base = os.environ.get("LLM_BASE_URL", "").rstrip("/")
        self.key = os.environ.get("LLM_API_KEY", "")
        self.model = os.environ.get("LLM_MODEL", "deepseek-chat")
        if not (self.base and self.key):
            raise RuntimeError("未设置 LLM_BASE_URL / LLM_API_KEY")

    def _chat(self, prompt, max_tokens=160):
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
        }).encode()
        req = urllib.request.Request(
            self.base + "/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        return data["choices"][0]["message"]["content"]

    @staticmethod
    def _json_of(text):
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return {}
        try:
            return json.loads(m.group(0))
        except Exception:
            return {}

    def _path_str(self, question, path):
        seq = [question["start"]] + [f"--{r}--> {n}" for r, n in path]
        return " ".join(seq)

    def validate_conf(self, question, path, edge, stream=0):
        self.calls += 1
        rel, nxt = edge
        txt = self._chat(PROMPT_VALIDATE.format(
            q=question["question"], path=self._path_str(question, path),
            rel=rel, nxt=nxt, ntype=self.g.type_of(nxt)))
        obj = self._json_of(txt)
        ok = bool(obj.get("allowed", True))
        try:
            conf = float(obj.get("confidence", 0.8))
        except Exception:
            conf = 0.8
        conf = max(0.0, min(1.0, conf))
        reason = str(obj.get("reason", ""))[:120]
        if self.eps > 0:
            rng = random.Random(_stable_seed(self.seed, "http-validate",
                                             question.get("qid", ""), rel, nxt, stream))
            if rng.random() < self.eps:
                ok = not ok
                conf = rng.uniform(0.55, 0.95)
                self.injected += 1
                reason = "（注入幻觉）" + reason
        return ok, conf, reason

    def validate(self, question, path, edge, stream=0):
        ok, _, reason = self.validate_conf(question, path, edge, stream=stream)
        return ok, reason

    def score(self, question, path, stream=0):
        self.calls += 1
        txt = self._chat(PROMPT_SCORE.format(
            q=question["question"], path=self._path_str(question, path)))
        obj = self._json_of(txt)
        try:
            s = float(obj.get("score", 0.5))
        except Exception:
            s = 0.5
        s = max(0.0, min(1.0, s))
        if self.eps > 0:
            rng = random.Random(_stable_seed(self.seed, "http-score",
                                             question.get("qid", ""),
                                             tuple(path), stream))
            if rng.random() < self.eps:
                s = rng.random()
                self.injected += 1
        return s

    def explain(self, question, path, answer):
        return self._chat(PROMPT_EXPLAIN.format(
            q=question["question"], path=self._path_str(question, path), ans=answer),
            max_tokens=300)


def build_llm(g, stats, hallucination_rate=0.0, prefer_http=True, seed=0):
    """有密钥则用真实模型，否则回落到 Mock（保证离线可复现）。"""
    if prefer_http and os.environ.get("LLM_API_KEY") and os.environ.get("LLM_BASE_URL"):
        try:
            return HTTPLLM(g, stats, hallucination_rate, seed=seed)
        except Exception:
            pass
    return MockLLM(g, stats, hallucination_rate, seed=seed)
