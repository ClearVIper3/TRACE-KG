# -*- coding: utf-8 -*-
"""汇总所有实验结果，生成前端/服务端使用的 summary.json 与可复现参数 artifacts.json。"""
import datetime

from common import RESULTS, save_json, load_json

from tracekg.kg import get_graph
from tracekg.qa import get_qa
from tracekg.resources import (train_search_resources, build_evidence_resources,
                               train_reranker, train_support_head, save_artifacts)


def _get_q(qid, allq):
    for q in allq:
        if q["qid"] == qid:
            return q
    return None


def main():
    main_r = load_json("main.json")
    guard_r = load_json("guard.json")
    few_r = load_json("fewshot.json")
    rag_r = load_json("rag.json")
    fact_r = load_json("factcheck.json")
    abl_r = load_json("ablation.json")
    case_r = load_json("cases.json")

    g = get_graph()
    allq, dev, test = get_qa()

    # ---- 实验主表 ----
    order = ["BFS", "A*(无启发)", "A*(手写h)", "A*(GA优化h)", "MCTS",
             "A*(无启发)+LLM", "A*(GA h)+LLM", "Hybrid", "Hybrid(无启发)",
             "TRACE-KG(全流水线)"]
    rows = []
    for m in order:
        if m not in main_r["methods"]:
            continue
        s = main_r["methods"][m]
        rows.append({
            "method": m, "accuracy": s["accuracy"],
            "avg_expanded": s["avg_expanded"], "avg_steps": s["avg_steps"],
            "redundant_ratio": s["redundant_ratio"], "avg_ms": s["avg_ms"],
            "by_hop": s.get("by_hop", {}),
        })

    # ---- 预设问题（用于 Web 演示）----
    presets = []
    preset_specs = [
        ("Q102", "四跳推理 · 干净输入", "4 跳题：BFS 耗尽 25 次预算仍失败，GA 启发 A* 仅 7 次扩展。",
         0.0, 0.0, 25, 0),
        ("Q011", "护栏救援 · 搜索幻觉", "2 跳题：无护栏时 LLM 误否决导致答错；双重校验 + 权限保护 + 回放后答对。",
         0.2, 0.0, 25, 0),
        ("Q056", "幻觉校验 · 投毒证据", "2 跳题：生成解释被篡改，且证据库中存在同句噪声文档；KG 核验识别并修正。",
         0.0, 0.2, 25, 7),
        ("Q120", "四跳推理 · 另一实例", "4 跳题，展示跨实体链的作者—机构—城市—国家推理。",
         0.0, 0.0, 25, 0),
        ("Q024", "护栏救援 · 无解恢复", "2 跳题：无护栏时搜索失败；护栏下恢复正确路径。",
         0.2, 0.0, 25, 0),
        ("Q001", "两跳推理 · 干净输入", "2 跳题，展示基础路径与证据检索。",
         0.0, 0.0, 25, 0),
    ]
    for qid, name, desc, seps, geps, budget, seed in preset_specs:
        q = _get_q(qid, allq)
        if q is None:
            continue
        presets.append({
            "qid": qid, "name": name, "desc": desc, "question": q["question"],
            "gold": q["gold"], "hops": q["hops"], "template": q["template"],
            "search_eps": seps, "gen_eps": geps, "budget": budget, "seed": seed,
        })
    unanswerable = {
        "name": "不可答问题 · 拒答演示",
        "question": "《不存在的论文（No.999）》这篇论文的作者来自哪个机构？",
        "desc": "起点实体不在知识图谱中；无校验生成可能编造，TRACE-KG 会拒答。",
    }

    summary = {
        "meta": {
            "title": "TRACE-KG：面向知识图谱多跳推理的可信混合搜索框架",
            "subtitle": "结构引导 · 小样本校准 · 对比式证据增强",
            "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "system": "离线可复现（Mock LLM 模拟器；支持 OpenAI 兼容接口）",
            "github": "https://github.com/ClearViper3/TRACE-KG",
        },
        "graph": main_r["graph"],
        "qa": main_r["qa"],
        "main": {
            "budget": main_r["budget"], "methods": rows,
            "full_pipeline": main_r["methods"].get("TRACE-KG(全流水线)"),
            "ga": {
                "best_weights": main_r["ga"]["best_weights"],
                "hand_weights": main_r["ga"]["hand_weights"],
                "history": main_r["ga"]["history"],
                "gain": main_r["ga"]["gain"],
                "small_sample": main_r["ga"]["small_sample"],
            },
            "ml": main_r["ml"],
            "rules": main_r["rules"],
        },
        "guard": {
            "eps_list": guard_r["eps_list"],
            "variants": {
                k: [{"eps": x["eps"], "accuracy": x["accuracy"],
                     "avg_expanded": x["avg_expanded"],
                     "none_rate": x.get("none_rate", 0.0),
                     "stats": x.get("stats", {})} for x in v]
                for k, v in guard_r["variants"].items()
            },
            "rescued_count": len(guard_r.get("rescued_qids_eps0.2", [])),
        },
        "fewshot": {
            "benchmark": few_r["benchmark"],
            "base_ga_weights": few_r["base_ga_weights"],
            "structural": {k: v for k, v in few_r["structural"].items()
                           if k != "rows_k2"},
            "feature": few_r["feature"],
            "confidence": {k: v for k, v in few_r["confidence"].items()
                           if k != "rows"},
        },
        "rag": {
            "corpus": rag_r["corpus"],
            "reranker": {"weights": rag_r["reranker"]["weights"],
                         "train_meta": rag_r["reranker"]["train_meta"]},
            "chosen_delta": rag_r["chosen_delta"],
            "delta_sweep_test": rag_r["delta_sweep_test"],
            "test": rag_r["test"],
            "n_test_steps": rag_r["n_test_steps"],
        },
        "factcheck": {
            "delta": fact_r.get("delta"),
            "verifier_compare": fact_r["verifier_compare"],
            "eps_sweep": fact_r["eps_sweep"],
            "unanswerable": fact_r["unanswerable"],
            "evidence_only_false_negatives": fact_r.get("evidence_only_false_negatives", []),
        },
        "ablation": abl_r,
        "cases": {
            "clean_4hop": {
                "qid": case_r["clean_4hop"]["qid"],
                "question": case_r["clean_4hop"]["question"],
                "gold": case_r["clean_4hop"]["gold"],
                "gold_path": case_r["clean_4hop"]["gold_path"],
                "method_compare": case_r["clean_4hop"]["method_compare"],
                "answer": case_r["clean_4hop"]["pipeline"]["answer"],
                "confidence": case_r["clean_4hop"]["pipeline"]["confidence"],
                "search": case_r["clean_4hop"]["pipeline"]["search"],
                "evidence": case_r["clean_4hop"]["pipeline"]["evidence"],
                "verification": case_r["clean_4hop"]["pipeline"]["verification"],
            },
            "guard_rescue": {
                "qid": case_r["guard_rescue"]["qid"],
                "question": case_r["guard_rescue"]["question"],
                "gold": case_r["guard_rescue"]["gold"],
                "plain": {k: v for k, v in case_r["guard_rescue"]["plain"].items()
                          if k in ("answer", "correct", "expanded", "veto", "calls")},
                "guard": {k: v for k, v in case_r["guard_rescue"]["guard"].items()
                          if k in ("answer", "correct", "expanded", "veto",
                                   "soft_veto", "disagree", "replayed_edges")},
            },
            "factcheck_repair": {
                "qid": case_r["factcheck_repair"]["qid"],
                "question": case_r["factcheck_repair"]["question"],
                "gold": case_r["factcheck_repair"]["gold"],
                "raw_answer": case_r["factcheck_repair"]["pipeline"]["generation"]["raw_answer"],
                "final_answer": case_r["factcheck_repair"]["pipeline"]["answer"],
                "raw_text": case_r["factcheck_repair"]["pipeline"]["generation"]["raw_text"],
                "final_text": case_r["factcheck_repair"]["pipeline"]["generation"]["final_text"],
                "claims": case_r["factcheck_repair"]["pipeline"]["claims"],
                "verification": case_r["factcheck_repair"]["pipeline"]["verification"],
            },
        },
        "presets": presets,
        "unanswerable_preset": unanswerable,
    }
    save_json("summary.json", summary)

    # ---- 可复现参数快照 ----
    res = train_search_resources(g, dev, budget=25, verbose=False)
    ev = build_evidence_resources(g)
    rr = train_reranker(g, dev, ev)
    head = train_support_head(g, dev, ev)
    artifacts = {
        "ga_weights": res["ga_weights"],
        "hand_weights": {"w_rem": 0.0, "w_type": 1.0, "w_rel": 0.0,
                         "w_deg": 0.0, "w_depth": 0.0},
        "classifier": {"w": res["classifier"].w.tolist(),
                       "b": float(res["classifier"].b),
                       "mu": res["classifier"].mu.tolist(),
                       "sigma": res["classifier"].sigma.tolist(),
                       "features": ["type_match", "rem", "rel_prior", "deg",
                                    "depth_ratio", "llm_score", "is_pred"]},
        "reranker": {"w": rr.w.tolist(), "b": float(rr.b),
                     "mu": rr.mu.tolist(), "sigma": rr.sigma.tolist(),
                     "features": list(rr.weights().keys())},
        "support_head": {"w": head.w.tolist(), "b": float(head.b),
                         "mu": head.mu.tolist(), "sigma": head.sigma.tolist()},
        "fewshot": {
            "structural_lambda": few_r["structural"]["lam"],
            "feature_lam": few_r["feature"]["lam"],
            "confidence_best_reg": few_r["confidence"]["best_reg"],
        },
        "rag_delta": rag_r["chosen_delta"],
        "guard_defaults": {
            "protect_first_hop": True, "protect_goal_type": True,
            "double_check": True, "conf_gate": 0.75, "replay": True,
        },
    }
    save_artifacts(**artifacts)
    print("summary & artifacts built")


if __name__ == "__main__":
    main()
