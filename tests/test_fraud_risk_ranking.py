"""Tests for the fraud risk ranking (PBI 10). Synthetic data only; no MLflow server or RDS needed.

Run from the repository root:
    python -m unittest tests.test_fraud_risk_ranking -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fraud_risk_ranking as fr  # noqa: E402


class ScoreModel:
    """Stand-in classifier: the fraud probability is the 'signal' feature."""
    feature_names_in_ = np.array(["signal", "noise"])

    def predict_proba(self, X):
        p = np.clip(np.asarray(X["signal"], dtype=float), 0, 1)
        return np.column_stack([1 - p, p])


def make_orders(n_days=10, per_day=50, seed=0, start="2023-04-14"):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_days):
        day = pd.Timestamp(start) + pd.Timedelta(days=d)
        for i in range(per_day):
            fraud = int(rng.random() < 0.2)
            signal = rng.uniform(0.6, 1.0) if fraud else rng.uniform(0.0, 0.7)
            rows.append({"country_code": "MY", "order_id": f"s{seed}-o{d:02d}{i:03d}", "customer_id": f"c{i}",
                         "order_date": day.date().isoformat(), "signal": signal, "noise": rng.random(),
                         "is_fraud": fraud})
    return pd.DataFrame(rows)


class FakeClient:
    def __init__(self, tags):
        self.tags = tags

    def get_model_version_by_alias(self, name, alias):
        return SimpleNamespace(version=3, tags=self.tags)


class ChampionTests(unittest.TestCase):
    def test_resolves_model_and_threshold_together(self):
        champ = fr.resolve_champion(FakeClient({"decision_threshold": "0.78", "dataset_version": "safe",
                                                "source_run_name": "chu_extra_trees_safe_v1"}))
        self.assertEqual(champ["model_uri"], "models:/SP-buy-Fraud-Detector/3")
        self.assertAlmostEqual(champ["threshold"], 0.78)
        self.assertEqual(champ["source_run_name"], "chu_extra_trees_safe_v1")

    def test_rejects_missing_threshold_and_full_models(self):
        with self.assertRaises(ValueError):
            fr.resolve_champion(FakeClient({"dataset_version": "safe"}))
        with self.assertRaises(ValueError):
            fr.resolve_champion(FakeClient({"decision_threshold": "0.5", "dataset_version": "full"}))


class FeatureTests(unittest.TestCase):
    def test_uses_the_models_column_order(self):
        df = make_orders(1, 5)[["country_code", "order_id", "customer_id", "order_date", "noise", "signal", "is_fraud"]]
        X = fr.feature_matrix(ScoreModel(), df)
        self.assertEqual(list(X.columns), ["signal", "noise"])

    def test_refuses_leaky_or_unknown_features(self):
        df = make_orders(1, 5)
        with self.assertRaises(ValueError):
            fr.feature_matrix(ScoreModel(), df.assign(refund_value=1.0))
        with self.assertRaises(ValueError):
            fr.feature_matrix(ScoreModel(), df.assign(extra=1.0))
        with self.assertRaises(ValueError):
            fr.feature_matrix(ScoreModel(), df.drop(columns="noise"))


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.orders = make_orders()
        self.ranked = fr.score_and_rank(ScoreModel(), self.orders, threshold=0.8, medium=0.6)

    def test_ranked_from_highest_to_lowest_risk(self):
        self.assertTrue(self.ranked["risk_score"].is_monotonic_decreasing)
        self.assertEqual(self.ranked["rank"].tolist(), list(range(1, len(self.orders) + 1)))
        self.assertEqual(len(self.ranked), len(self.orders))

    def test_flag_daily_rank_and_bands(self):
        r = self.ranked
        self.assertTrue(((r["risk_score"] >= 0.8) == (r["flagged"] == 1)).all())
        self.assertTrue((r.loc[r["risk_score"] >= 0.8, "priority"] == "High").all())
        self.assertTrue((r.loc[(r["risk_score"] >= 0.6) & (r["risk_score"] < 0.8), "priority"] == "Medium").all())
        self.assertTrue((r.loc[r["risk_score"] < 0.6, "priority"] == "Low").all())
        for _, day in r.groupby(r["order_date"].dt.normalize()):
            self.assertEqual(sorted(day["daily_rank"]), list(range(1, len(day) + 1)))
            self.assertTrue(day.sort_values("daily_rank")["risk_score"].is_monotonic_decreasing)

    def test_precision_at_k_matches_a_manual_count(self):
        pak = fr.precision_at_k(self.ranked, [10, 50, 10_000])
        top10 = self.ranked.head(10)["is_fraud"].sum()
        self.assertEqual(pak.loc[0, "fraud_found"], top10)
        self.assertAlmostEqual(pak.loc[0, "precision"], top10 / 10)
        self.assertAlmostEqual(pak.loc[0, "lift"], (top10 / 10) / self.ranked["is_fraud"].mean())
        last = pak.iloc[-1]                                  # k larger than the data: everything reviewed
        self.assertEqual(last["reviewed"], len(self.ranked))
        self.assertAlmostEqual(last["recall"], 1.0)

    def test_daily_precision_reviews_k_orders_per_day(self):
        daily = fr.daily_precision_at_k(self.ranked, [5])
        self.assertEqual(daily.loc[0, "reviewed"], 5 * 10)
        manual = self.ranked[self.ranked["daily_rank"] <= 5]["is_fraud"].mean()
        self.assertAlmostEqual(daily.loc[0, "precision"], manual)

    def test_ranking_beats_the_base_rate(self):
        pak = fr.precision_at_k(self.ranked, [50])
        self.assertGreater(pak.loc[0, "lift"], 2)

    def test_medium_threshold_comes_from_validation_and_never_exceeds_high(self):
        validation = make_orders(seed=1, start="2023-03-20")
        medium = fr.medium_threshold(ScoreModel(), validation, high_threshold=0.9)
        self.assertLessEqual(medium, 0.9)
        scores = validation["signal"]
        self.assertGreaterEqual(validation.loc[scores >= medium, "is_fraud"].mean(), fr.MEDIUM_PRECISION)


class OutputTests(unittest.TestCase):
    def test_full_run_writes_the_review_list_and_reports(self):
        champion = {"model_uri": "models:/x/1", "registered_model": "SP-buy-Fraud-Detector", "alias": "champion",
                    "version": "1", "threshold": 0.8, "source_run_name": "test", "algorithm": "", "team_member": "",
                    "dataset_sha256": ""}
        train = make_orders(20, 30, seed=2, start="2023-01-01")
        validation = make_orders(10, 30, seed=3, start="2023-03-20")
        test = make_orders(10, 30, seed=4, start="2023-04-20")
        with tempfile.TemporaryDirectory() as folder:
            pd.concat([train, validation, test]).to_csv(Path(folder) / "features_base_safe.csv", index=False)
            out = Path(folder) / "out"
            result = fr.run_ranking(ScoreModel(), champion, data_dir=folder, output_dir=out,
                                    ks=[10, 100], daily_ks=[5], export_top=50)
            self.assertEqual(result["data"]["test_rows"], len(test))         # only held-out orders are ranked
            for name in ("review_list.csv", "precision_at_k.csv", "daily_precision_at_k.csv", "priority_bands.csv",
                         "precision_at_k.png", "summary.md", "metadata.json"):
                self.assertTrue((out / name).is_file() and (out / name).stat().st_size > 0, name)
            review = pd.read_csv(out / "review_list.csv")
            self.assertEqual(len(review), 50)
            self.assertEqual(list(review.columns[:5]), ["rank", "daily_rank", "priority", "risk_score", "flagged"])
            self.assertNotIn("signal", review.columns)                         # no features in the export
            meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["data"]["test_rows"], len(test))
            self.assertIn("Precision@k", (out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
