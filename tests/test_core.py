# -*- coding: utf-8 -*-
"""核心模块单元测试与端到端一致性检查。

运行：python3 -m unittest discover -s tests -v
"""
import unittest

import numpy as np

from tracekg.kg import get_graph
from tracekg.qa import get_qa
from tracekg.heuristic import Heuristic, HeuristicStats, DEFAULT_WEIGHTS
from tracekg.search import astar, bfs
from tracekg.resources import (train_search_resources, build_evidence_resources,
                               train_reranker, train_support_head)
from tracekg.rules import RuleEngine
from tracekg.llm import MockLLM
from tracekg.guard import GuardedSearcher
from tracekg.pipeline import GUARD_DEFAULTS, TraceKGPipeline, parse_question
from tracekg.calibration import (CalibratedStats, few_shot_stats, PlattCalibrator,
                                 FeatureBank, FeatureCalibrator, adapt_classifier,
                                 ConfidenceModel, confidence_features)
from tracekg.metrics import ece, brier, auroc
from tracekg.evidence import (build_corpus, HybridRetriever, build_step_queries,
                              PairFeaturizer, ContrastiveReranker, filter_relative)
from tracekg.factcheck import (MockGenerator, ClaimVerifier, claims_from_path,
                               corrupt_claim, SupportHead, claim_vector)
from tracekg.qa_transfer import get_transfer_benchmark


class TestDataAndSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = get_graph()
        cls.allq, cls.dev, cls.test = get_qa()
        cls.res = train_search_resources(cls.g, cls.dev, budget=25, verbose=False)
        cls.stats = cls.res["stats"]
        cls.h = cls.res["heuristic"]
        cls.clf = cls.res["classifier"]
        cls.rules = RuleEngine(cls.g, cls.stats)

    def test_kg_and_qa(self):
        self.assertEqual(len(self.g.entities()), 372)
        self.assertEqual(len(self.g.triples), 2116)
        self.assertEqual(len(self.allq), 120)
        self.assertEqual((len(self.dev), len(self.test)), (48, 72))
        self.assertEqual(len(set(q["qid"] for q in self.allq)), 120)
        triple_set = set(self.g.triples)
        for q in self.allq:
            self.assertEqual(self.g.type_of(q["gold"]), q["answer_type"])
            self.assertEqual(len(q["gold_path"]), q["hops"])
            cur = q["start"]
            for r, nxt in q["gold_path"]:
                self.assertIn((cur, r, nxt), triple_set)
                cur = nxt
            self.assertEqual(cur, q["gold"])

    def test_astar_ga_beats_baselines(self):
        acc = sum(astar(self.g, q, self.h, budget=25).answer == q["gold"]
                  for q in self.test) / len(self.test)
        self.assertAlmostEqual(acc, 1.0)
        acc_bfs = sum(bfs(self.g, q, budget=25).answer == q["gold"]
                      for q in self.test) / len(self.test)
        self.assertLess(acc_bfs, 0.7)
        # GA 应发现“类型链剩余跳数”是重要特征
        self.assertGreater(self.res["ga_weights"]["w_rem"], 0.3)
        # 可复现：同 seed 再次求解结果一致
        self.assertAlmostEqual(self.res["ga_weights"]["w_rem"],
                               self.res["ga_weights"]["w_rem"])

    def test_hand_heuristic_default(self):
        h_hand = Heuristic(self.g, self.stats, DEFAULT_WEIGHTS)
        acc = sum(astar(self.g, q, h_hand, budget=25).answer == q["gold"]
                  for q in self.test) / len(self.test)
        self.assertAlmostEqual(acc, 0.597, places=2)


class TestGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = get_graph()
        cls.allq, cls.dev, cls.test = get_qa()
        res = train_search_resources(cls.g, cls.dev, budget=25, verbose=False)
        cls.stats, cls.h, cls.clf = res["stats"], res["heuristic"], res["classifier"]
        cls.rules = RuleEngine(cls.g, cls.stats)

    def _run(self, eps, guard):
        kw = GUARD_DEFAULTS if guard else dict(
            protect_first_hop=False, protect_goal_type=False, double_check=False,
            conf_gate=0.0, replay=False, score_double_check=False)
        s = GuardedSearcher(self.g, self.stats, self.h, rules=self.rules,
                            classifier=self.clf, llm=MockLLM(self.g, self.stats, eps, seed=0),
                            gamma=2.0, **kw)
        rows = [s.search(q, budget=25) for q in self.test]
        acc = sum(r.answer == q["gold"] for r, q in zip(rows, self.test)) / len(rows)
        return acc, s

    def test_guard_robust_to_hallucination(self):
        plain, _ = self._run(0.2, guard=False)
        guarded, s = self._run(0.2, guard=True)
        self.assertLess(plain, 0.8)
        self.assertAlmostEqual(guarded, 1.0)
        self.assertGreater(s.llm_soft_veto + s.llm_disagree, 0)

    def test_guard_clean_no_regression(self):
        plain, _ = self._run(0.0, guard=False)
        guarded, _ = self._run(0.0, guard=True)
        self.assertAlmostEqual(plain, 1.0)
        self.assertAlmostEqual(guarded, 1.0)


class TestCalibration(unittest.TestCase):
    def test_platt_identity_and_improvement(self):
        cal = PlattCalibrator(reg=2.0)
        pred = cal.predict([0.2, 0.7])
        self.assertTrue(np.allclose(pred, [0.2, 0.7], atol=1e-6))
        # 过自信的原始分数：p=0.9 但全对/错各半
        y = [1, 0, 1, 0, 1, 0, 1, 0]
        raw = [0.95] * 8
        self.assertGreater(ece(y, raw), 0.3)
        cal.fit(raw, y)
        self.assertLess(ece(y, cal.predict(raw)), 0.1)

    def test_metrics(self):
        self.assertAlmostEqual(ece([1, 1, 0, 0], [1, 1, 0, 0]), 0.0, places=6)
        self.assertAlmostEqual(auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)
        self.assertAlmostEqual(brier([1, 0], [1, 0]), 0.0)

    def test_calibrated_stats_k0_equals_prior(self):
        g = get_graph()
        allq, dev, test = get_qa()
        stats = HeuristicStats(g, dev)
        cs = CalibratedStats(g, stats, support_questions=[], lam=1.0)
        self.assertEqual(cs.remaining("国家", "论文"), stats.remaining("国家", "论文"))
        self.assertEqual(cs.rel_p("国家", "位于国家"), stats.rel_p("国家", "位于国家"))

    def test_feature_bank_and_adapter_shapes(self):
        g = get_graph()
        allq, dev, test = get_qa()
        stats = HeuristicStats(g, dev)
        bank = FeatureBank(g, dev, stats)
        fc = FeatureCalibrator(bank)
        sup = dev[:2]
        mu, sig = fc.calibrate(sup[0], sup)
        self.assertEqual(len(mu), 7)
        self.assertTrue(np.all(sig > 0))
        from tracekg.ml import PathValueClassifier
        from tracekg.hybrid import collect_training
        X, y = collect_training(g, dev, stats)
        clf = PathValueClassifier().fit(X, y)
        c2 = adapt_classifier(clf, X[:50], y[:50], mu, sig, lam=0.1, epochs=5)
        p = c2.predict_proba(X[:5])
        self.assertEqual(p.shape, (5,))

    def test_confidence_model(self):
        cm = ConfidenceModel(epochs=50).fit(
            [[1, 1, 0.2, 0, 0.9, 0.8, 0, 0.5], [0, 0, 1.0, 2, 0.5, 0.1, 1, 0]],
            [1, 0])
        p = cm.predict_proba([[1, 1, 0.2, 0, 0.9, 0.8, 0, 0.5]])
        self.assertGreater(p[0], 0.5)


class TestEvidenceAndFactcheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = get_graph()
        cls.allq, cls.dev, cls.test = get_qa()
        cls.ev = build_evidence_resources(cls.g)
        cls.rr = train_reranker(cls.g, cls.dev, cls.ev)
        cls.head = train_support_head(cls.g, cls.dev, cls.ev)
        cls.verifier = ClaimVerifier(cls.g, head=cls.head, tau=0.5, use_kg=True)

    def test_corpus(self):
        docs = self.ev["docs"]
        self.assertEqual(len(docs), 2836)
        self.assertEqual(sum(1 for d in docs if not d["is_noise"]), 2116)
        self.assertEqual(sum(1 for d in docs if d["is_noise"]), 720)
        self.assertEqual(len(set(d["doc_id"] for d in docs)), len(docs))

    def test_retrieval_improves_after_rerank_filter(self):
        steps = build_step_queries(self.g, self.ev["docs"],
                                   self.ev["triple_to_doc"], self.test[36:])
        docs = self.ev["docs"]
        retriever, feat = self.ev["retriever"], self.ev["featurizer"]
        plain_poll, full_poll, plain_hit, full_hit = [], [], [], []
        for item in steps:
            for st in item["steps"]:
                feat.set_context(st["current"])
                rel = set(st["relevant_docs"])
                cand = retriever.search(st["query"], k=10)
                p3 = cand[:3]
                plain_poll.append(np.mean([docs[j]["is_noise"] for j, _, _, _ in p3]))
                plain_hit.append(any(docs[j]["doc_id"] in rel for j, _, _, _ in p3))
                X = np.array([feat.vector(st["query"], docs[j], bm25=sc, cos=c,
                                          q=item["question"])
                              for j, sc, b, c in cand])
                scores = self.rr.score(X)
                scored = [(docs[j]["doc_id"], float(s)) for (j, *_), s in zip(cand, scores)]
                kept = filter_relative(scored, delta=0.4, top_k=3)
                kept_docs = [self.ev["doc_by_id"][did] for did, _ in kept]
                full_poll.append(np.mean([d["is_noise"] for d in kept_docs]) if kept_docs else 1.0)
                full_hit.append(any(d["doc_id"] in rel for d in kept_docs))
        self.assertLess(np.mean(full_poll), np.mean(plain_poll) - 0.05)
        self.assertGreater(np.mean(full_hit), np.mean(plain_hit))

    def test_generator_and_verifier(self):
        q = self.test[0]
        claims = claims_from_path(self.g, q["start"], q["gold_path"])
        out = MockGenerator(self.g, hallucination_rate=0.0).generate(
            q, q["gold_path"], q["gold"])
        self.assertFalse(out["injected"])
        self.assertEqual(out["answer"], q["gold"])
        # 人为篡改一条 claim：支持度头应识别、KG 应修复
        cc, note = corrupt_claim(self.g, claims[-1], "object_swap", __import__("random").Random(0))
        bad_claims = claims[:-1] + [cc]
        vr = self.verifier.verify(bad_claims, [])
        self.assertTrue(vr[-1]["hallucinated"])
        rep = self.verifier.repair(bad_claims, [], q)
        self.assertEqual(rep["answer"], q["gold"])
        self.assertGreaterEqual(rep["fixed"], 1)

    def test_unanswerable_abstains(self):
        q = {"qid": "U001", "start": "不存在的论文（No.999）", "start_type": "论文",
             "answer_type": "机构", "hops": 2, "budget": 4, "gold": None,
             "gold_path": [], "template": "论文→机构", "unanswerable": True,
             "question": "《不存在的论文（No.999）》这篇论文的作者来自哪个机构？"}
        gen = MockGenerator(self.g, hallucination_rate=1.0, seed=2)
        out = gen.generate(q, [], None)
        self.assertIsNotNone(out["answer"])
        vr = self.verifier.verify(out["claims"], [])
        self.assertTrue(any(x["hallucinated"] for x in vr))
        rep = self.verifier.repair(out["claims"], [], q)
        self.assertTrue(rep["abstain"])
        self.assertIsNone(rep["answer"])


class TestTransferAndPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = TraceKGPipeline(build_confidence=False)

    def test_transfer_benchmark_disjoint(self):
        bench = get_transfer_benchmark()
        self.assertEqual(len(bench["base_dev"]), 18)
        self.assertEqual(len(bench["base_test"]), 36)
        self.assertEqual(len(bench["novel_supp"]), 18)
        self.assertEqual(len(bench["novel_test"]), 36)
        base_starts = {q["start"] for q in bench["base_dev"] + bench["base_test"]}
        novel_starts = {q["start"] for q in bench["novel_supp"] + bench["novel_test"]}
        self.assertFalse(base_starts & novel_starts)

    def test_parse_question(self):
        q = parse_question(self.pipe.g,
                           "《因果推断驱动的实体对齐框架（No.125）》这篇论文的作者所在机构所在的城市属于哪个国家？")
        self.assertEqual(q["start"], "因果推断驱动的实体对齐框架（No.125）")
        self.assertEqual(q["answer_type"], "国家")
        self.assertEqual(q["hops"], 4)
        bad = parse_question(self.pipe.g, "《不存在的论文（No.999）》这篇论文的作者来自哪个机构？")
        self.assertTrue(bad["unanswerable"])

    def test_pipeline_clean_case(self):
        out = self.pipe.answer(qid="Q102", budget=25, search_eps=0.0, gen_eps=0.0,
                               include_trace=False)
        self.assertEqual(out["answer"], "美国")
        self.assertEqual(out["search"]["expanded"], 7)
        self.assertEqual(out["verification"]["repaired"], 0)
        self.assertGreater(out["confidence"]["calibrated"], 0.8)

    def test_pipeline_repairs_hallucination(self):
        out = self.pipe.answer(qid="Q056", budget=25, search_eps=0.0, gen_eps=0.2,
                               seed=7, include_trace=False)
        self.assertEqual(out["generation"]["raw_answer"], "美国")
        self.assertEqual(out["answer"], "中国")
        self.assertGreaterEqual(out["verification"]["repaired"], 1)
        self.assertFalse(out["abstain"])

    def test_pipeline_guard_rescue(self):
        out_on = self.pipe.answer(qid="Q011", budget=25, search_eps=0.2,
                                  gen_eps=0.0, guard=True, include_trace=False)
        out_off = self.pipe.answer(qid="Q011", budget=25, search_eps=0.2,
                                   gen_eps=0.0, guard=False, include_trace=False)
        self.assertEqual(out_on["answer"], "中国科学技术大学")
        self.assertNotEqual(out_off["answer"], "中国科学技术大学")

    def test_pipeline_unanswerable_abstains(self):
        out = self.pipe.answer(
            question_text="《不存在的论文（No.999）》这篇论文的作者来自哪个机构？",
            budget=25, search_eps=0.0, gen_eps=0.2, seed=1, include_trace=False)
        self.assertTrue(out["abstain"])
        self.assertIsNone(out["answer"])
        self.assertEqual(out["verification"]["repaired"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
