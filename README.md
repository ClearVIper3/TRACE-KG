# TRACE-KG · 面向知识图谱多跳推理的可信混合搜索框架

> **T**rustworthy **R**easoning with **A**daptive **C**alibration and **E**vidence over **K**nowledge **G**raphs

[![Python](https://img.shields.io/badge/Python-3.9%2B-2a78d6)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-1baf7a)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-eb6834)](LICENSE)

课程：《人工智能》期末课程论文配套项目  
作者：吴启轩（202425220223） · 指导教师：王美华 副教授 · 华南农业大学 数学与信息学院（软件学院）  
课程论文：[`docs/TRACE-KG_课程论文_吴启轩.pdf`](docs/TRACE-KG_课程论文_吴启轩.pdf) · DEMO 视频：[`docs/TRACE-KG_DEMO.mp4`](docs/TRACE-KG_DEMO.mp4)（59 s，1440×900）

---

## 1. 项目简介

真实场景中的知识图谱多跳推理受三重约束：**算力预算有限**（盲目搜索到不了深层答案）、**标注稀缺**（新模板/新领域只有少量样例）、**噪声与幻觉**（LLM 的错误判断被搜索过程放大、生成解释缺乏证据支撑）。

TRACE-KG 把多跳问答形式化为状态空间搜索，并将五次课堂实践提炼为一个贯穿性研究问题：

> 低资源（少标注、有限算力）与噪声条件下，符号结构的可靠性与神经语义的泛化力如何耦合，使多跳推理既高效可溯源、又校准可信？

围绕该问题，框架由四层闭环构成：

| 层 | 核心模块 | 解决的问题 | 关键机制 |
|---|---|---|---|
| ① 结构引导的混合搜索 | `search.py` / `ga.py` / `heuristic.py` / `rules.py` / `ml.py` | 深层多跳在有限预算下到不了答案 | A*/MCTS + GA 优化五特征启发 h(n) + 规则专家 E1–E4 + 路径价值分类器 + LLM 语义引导 |
| ② LLM 护栏 | `guard.py` | LLM 幻觉让正确分支被一票否决 | 首跳/答案类型保护、双重校验、置信分级、延迟否决 + 隔离回放 |
| ③ 小样本校准 | `calibration.py` | 新模板分布漂移、置信过自信 | 结构统计收缩 α=k/(k+λ)、FDC 特征均值方差校准 + 近端微调、带恒等先验的 Platt 置信校准 |
| ④ 对比式证据增强与幻觉校验 | `evidence.py` / `factcheck.py` | 噪声证据与生成幻觉 | KG 事实口头化 + 四类构造噪声、margin 对比重排 + 相对阈值过滤、claim 级支持度打分头 + KG 核验 + 链式修正/拒答 |

系统实现：`tracekg/`（核心算法包）+ `server/`（FastAPI 后端）+ `web/`（零依赖静态前端）。全部实验离线可复现，LLM 默认使用确定性语义模拟器并可注入幻觉，同时提供 OpenAI 兼容的真实接口适配器。

---

## 2. 关键结果速览

**主对比（72 题测试集，单题扩展预算 25）**

| 方法 | 准确率 | 平均扩展节点 | 平均步数 | 冗余占比 |
|---|---:|---:|---:|---:|
| BFS | 59.7% | 15.12 | 1.29 | 52.4% |
| A*（无启发） | 59.7% | 15.12 | 1.29 | 52.4% |
| A*（手写 h） | 59.7% | 15.12 | 1.29 | 52.4% |
| MCTS | 56.9% | 22.17 | 1.72 | 61.6% |
| A* + LLM（无启发） | 83.3% | 8.35 | 2.00 | 15.4% |
| A*（GA 优化 h） | **100.0%** | **4.00** | 2.67 | 4.8% |
| Hybrid（规则 + 分类器 + LLM） | **100.0%** | **4.00** | 2.67 | 4.8% |
| TRACE-KG（全流水线） | **100.0%** | **4.00** | 2.67 | 4.8% |

> GA 学到的权重：`w_rem=1.13, w_type=0.68, w_rel=0.46, w_deg=0.06, w_depth=0.00`——算法自己发现了手工启发式忽略的“类型链剩余跳数”特征。全流水线平均耗时 16.7 ms（证据检索 15.4 ms + 校验 0.9 ms + 搜索 0.40 ms），证据支撑率 93.9%。

**LLM 护栏（幻觉注入 ε=0.2 / 0.4）**

| 配置 | ε=0.2 准确率 | ε=0.4 准确率 | ε=0.4 平均扩展 | ε=0.4 无解率 |
|---|---:|---:|---:|---:|
| Hybrid（无护栏） | 65.3% | 38.9% | 5.96 | 56.9% |
| + 权限保护 | 87.5% | 80.6% | 5.42 | 19.4% |
| + 双重校验 | 97.2% | 91.7% | 4.81 | 8.3% |
| + 置信分级 | 98.6% | 94.4% | 4.64 | 5.6% |
| **TRACE-KG Guard（+ 回放）** | **100.0%** | **100.0%** | **4.90** | **0.0%** |

**小样本校准（基模板 → 未见模板，实体不相交）**

- 结构统计校准：零样本 66.7% / 13.67 次扩展 → 每模板 k=2 个支持样例（共 6 题）即达 **100% / 10.28 次**；紧预算 12 下 66.7% → 77.8%。
- 特征分布校准：路径价值分类器跨模板 macro-F1 从 0.378 → k=1 0.778 → k=2 **0.839**。
- 置信校准：未校准 ECE 0.261 → k=8 0.096 → k=16 0.082 → k=48 **0.051**（Brier 0.131 → 0.033）。

**对比式证据检索（192 个检索步）**

| 检索管线 | top-3 噪声污染率 | 金标命中率 | MRR@10 | 平均保留文档 |
|---|---:|---:|---:|---:|
| 通用 RAG（BM25+TFIDF top-3） | 27.3% | 79.2% | 0.639 | 3.00 |
| + 对比重排 | 12.0% | 92.2% | 0.893 | 3.00 |
| + 相对阈值过滤（不重排） | 9.5% | 89.1% | 0.893 | 1.62 |
| **对比重排 + 过滤（TRACE-KG）** | **7.6%** | **92.2%** | **0.893** | 1.62 |

**幻觉校验与拒答**

- 生成幻觉 ε=0.2：直接输出答案准确率 87.5% → 修正后 **100%**；15 条被篡改 claim 全部检出并修复（P/R/F1 = 1.00）；ε=0.4 时 79.2% → **100%**。
- 仅证据校验（SupportHead）P=0.462/R=0.800/F1=0.585：证据缺失带来误报、投毒证据带来漏报（3 例），说明可信 KG 核验的必要性。
- 不可答问题（24 题，虚构起点）：无校验生成编造率 41.7%（ε=0.5）/ 100%（ε=1.0）；TRACE-KG 检出全部编造 claim，**拒答率 100%**。
- 证据质量对 grounding 的影响：通用 RAG 证据支撑率 78.1% / 噪声占比 27.8% → 对比式 RAG **93.2% / 10.2%**。

---

## 3. 快速开始

### 3.1 启动 Web 系统

```bash
# 项目根目录
pip install -r requirements.txt
uvicorn server.app:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

首次请求会初始化搜索引擎与证据模型（约 3 s），之后单题端到端推理约 15–20 ms。

### 3.2 一键复现全部实验

```bash
bash scripts/run_all.sh
```

依次运行主对比、护栏、小样本、RAG、事实校验、消融、案例、图表与汇总，并执行单元测试。全部实验在本机 CPU 上约 40 s 完成。

### 3.3 单独运行

```bash
python3 -m unittest discover -s tests -v     # 20 项单元测试
python3 experiments/run_main.py              # 实验一：主对比
python3 experiments/run_guard.py             # 实验二：护栏消融
python3 experiments/run_fewshot.py           # 实验三：小样本与置信校准
python3 experiments/run_rag.py               # 实验四：对比式证据检索
python3 experiments/run_factcheck.py         # 实验五：幻觉校验与拒答
python3 experiments/run_ablation.py          # 实验六：端到端组合消融
python3 experiments/run_cases.py             # 典型案例
python3 experiments/make_figures.py          # 生成全部图表
python3 experiments/build_summary.py         # 汇总 summary.json / artifacts.json
```

### 3.4 接入真实 LLM（可选）

默认使用离线 `MockLLM`（确定性、可注入幻觉、可复现）。设置以下环境变量后自动切换为 OpenAI 兼容接口：

```bash
export LLM_BASE_URL=https://api.deepseek.com/v1
export LLM_API_KEY=sk-xxx
export LLM_MODEL=deepseek-chat
```

LLM 在搜索中只承担动作合法性校验、路径打分与解释生成，**不被允许输出答案实体**。

---

## 4. 项目结构

```text
TRACE-KG/
├── tracekg/                 # 核心算法包
│   ├── kg.py                # 知识图谱构建 / 加载 / 邻接索引
│   ├── qa.py                # 120 道 2–4 跳问答构造与划分
│   ├── qa_transfer.py       # 实体不相交的模板迁移评测集
│   ├── search.py            # 状态空间与 BFS / A* / MCTS
│   ├── heuristic.py         # 五特征启发函数 h(n)
│   ├── ga.py                # 遗传算法优化启发权重
│   ├── rules.py             # 专家规则 E1–E4
│   ├── ml.py                # 路径价值分类器（逻辑回归）
│   ├── llm.py               # MockLLM / HTTPLLM 适配层
│   ├── hybrid.py            # 混合搜索基线
│   ├── guard.py             # LLM 护栏（双检 / 权限 / 置信分级 / 回放）
│   ├── calibration.py       # 结构校准 / FDC / Platt 置信校准
│   ├── evidence.py          # 证据语料 + BM25/TFIDF + 对比重排 + δ 过滤
│   ├── factcheck.py         # claim 级校验 / 支持度头 / 修正回路 / Mock 生成器
│   ├── metrics.py           # ECE / Brier / NLL / AUROC / 风险-覆盖
│   ├── pipeline.py          # TRACE-KG 端到端流水线
│   └── resources.py         # 共享资源训练与持久化
├── experiments/             # 全部实验与图表脚本
├── data/                    # 图谱、问答、迁移集、证据语料
├── results/                 # 实验 JSON、图表 PNG、summary、artifacts
├── server/app.py            # FastAPI 后端
├── web/                     # 前端（原生 HTML/CSS/JS，离线可用）
├── tests/test_core.py       # 20 项单元测试与端到端一致性检查
├── docs/DEMO_SCRIPT.md      # 1 分钟 DEMO 录制脚本
└── scripts/                 # run_all.sh / run_server.sh
```

---

## 5. 数据与评测协议

- **知识图谱**：自建人工智能学术图谱，372 实体（论文 200、作者 96、机构 33、城市 18、会议 12、主题 10、国家 3）、11 种关系、2116 条三元组；正反关系成对显式存储。
- **主问答集**：从图谱结构反推生成的 120 题（2 跳 60 / 3 跳 40 / 4 跳 20），按模板分层划分 dev 48 / test 72；每题保证最短路径唯一、答案唯一。
- **迁移评测集**（`qa_transfer.py`）：基模板（3 个 2 跳模板）与新模板（3 个 3–4 跳模板）起始实体按类型 55%/45% 完全不相交；base_dev 18 / base_test 36 / novel_supp 18 / novel_test 36。
- **证据语料**：KG 三元组口头化为 2116 篇干净事实 + 720 篇构造噪声（主语替换 220、关系类型违规 220、跨主题拼接 180、否定 100），共 2836 篇。
- **指标**：答案准确率、平均扩展节点数、冗余扩展占比、ECE/Brier/NLL/AUROC、top-3 噪声污染率、金标命中率、MRR@10、claim 级 P/R/F1、拒答率、端到端耗时。

---

## 6. 前端与 API

- **前端**：四个视图——推理演示（路径 SVG、搜索轨迹、证据过滤、claim 对比、置信度环）、实验看板（KPI + 图 + 表）、框架与方法、系统说明；支持 `?qid=Q102`、`?gen_eps=0.2&seed=7` 等深链参数；图表点击放大。
- **后端端点**：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 服务状态 |
| POST | `/api/reason` | 执行完整推理（`question_id` 或 `question`；`budget`、`search_eps`、`gen_eps`、`guard`、`seed`） |
| GET | `/api/examples` | 预设演示问题 |
| GET | `/api/summary` | 全部实验汇总 |
| GET | `/api/case/{name}` | 典型案例 |
| GET | `/api/figures` | 图表列表 |

示例：

```bash
curl -s -X POST http://127.0.0.1:8000/api/reason \
  -H 'Content-Type: application/json' \
  -d '{"question_id":"Q056","search_eps":0,"gen_eps":0.2,"seed":7}'
```

---

## 7. 复现说明与诚实声明

1. **离线 Mock LLM**：主实验使用确定性语义模拟器（关系关键词匹配 + 类型链合理性）并可控注入错误，保证逐次运行完全一致；真实 LLM 适配器已实现并可切换。论文中的 LLM 相关结论应理解为“在该受控语义模拟器下的机制验证”，开放域真实模型行为仍需进一步实验。
2. **受控幻觉注入**：`MockGenerator` 按 ε 注入主语/宾语/关系/否定四类 claim 错误，并以 50% 概率针对最后一跳以同时覆盖结论性幻觉；不可答问题通过虚构起点构造。
3. **统计口径**：全部数字来自 `experiments/*.py` 的真实输出（`results/*.json`），未人工填写；图中数值与表格一致。
4. **已知局限**：图谱与问答模板仍属课程级缩比；证据检索依赖实体词面与结构特征而非预训练语义编码器；噪声语料为构造性数据；跨域真实场景需进一步验证。

---

## 8. 参考文献（核心）

- Hart P E, Nilsson N J, Raphael B. A formal basis for the heuristic determination of minimum cost paths. *IEEE Trans. SSC*, 1968.
- Kocsis L, Szepesvári C. Bandit based Monte-Carlo planning. *ECML*, 2006.
- Holland J H. *Adaptation in Natural and Artificial Systems*. 1975.
- Lan Y, et al. Complex knowledge base question answering: A survey. *IEEE TKDE*, 2023.
- Snell J, Swersky K, Zemel R. Prototypical networks for few-shot learning. *NeurIPS*, 2017.
- Yang L, et al. Free lunch for few-shot learning: Distribution calibration. *ICLR*, 2021.
- Lewis P, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. *NeurIPS*, 2020.
- Ji Z, et al. Survey of hallucination in natural language generation. *ACM CSUR*, 2023.
- Gao Y, et al. Retrieval-augmented generation for large language models: A survey. 2023.
- Wang T, Isola P. Understanding contrastive representation learning through alignment and uniformity. *ICML*, 2020.

完整参考文献与实验细节见课程论文《面向知识图谱多跳推理的可信混合搜索框架：结构引导、小样本校准与对比式证据增强》。

---

## 9. License

MIT License · 见 [LICENSE](LICENSE)
