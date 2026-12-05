import unittest

from retrieval_eval import (average_precision, evaluate, load_csv, ndcg_at_k,
                            precision_at_k, recall_at_k, reciprocal_rank)


class RetrievalMetricTests(unittest.TestCase):
    def test_precision_recall(self):
        retrieved, relevant = ["a", "b", "c", "d"], {"a", "c", "e"}
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 4), 0.5)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 4), 2 / 3)

    def test_rank_metrics(self):
        retrieved, relevant = ["x", "b", "a"], {"a", "b"}
        self.assertAlmostEqual(average_precision(retrieved, relevant), (0.5 + 2 / 3) / 2)
        self.assertAlmostEqual(reciprocal_rank(retrieved, relevant), 0.5)
        self.assertGreater(ndcg_at_k(retrieved, relevant, 3), 0.0)

    def test_no_relevant_results(self):
        self.assertEqual(average_precision(["a"], set()), 0.0)
        self.assertEqual(reciprocal_rank(["a"], {"b"}), 0.0)
        self.assertEqual(ndcg_at_k(["a"], set(), 1), 0.0)

    def test_evaluate_and_loader(self):
        rows = load_csv("data/ranking_results.csv")
        metrics = evaluate(rows, k=5)
        self.assertEqual(len(rows), 18)
        self.assertAlmostEqual(metrics["precision@k"], 0.4666666667, places=6)
        self.assertAlmostEqual(metrics["recall@k"], 0.8888888889, places=6)
        self.assertTrue(0.0 <= metrics["map"] <= 1.0)

    def test_validation(self):
        with self.assertRaises(ValueError): precision_at_k(["a"], {"a"}, 0)
        with self.assertRaises(ValueError): load_csv("/dev/null")


if __name__ == "__main__":
    unittest.main()
