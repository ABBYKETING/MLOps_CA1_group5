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
        self.assertEqual(pak["k"].tolist(), [10, 50])        # k larger than the data is meaningless, so skipped

    def test_small_batches_use_proportional_k(self):
        small = self.ranked.head(40)
        pak = fr.precision_at_k(small, [100, 500])
        self.assertEqual(pak["k"].tolist(), [4, 8, 20])      # top 10%, 20%, 50%
        self.assertTrue(fr.daily_precision_at_k(small.head(3), [25]).empty)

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


def write_raw_batch(folder, postfix, n=40, seed=5, start="2023-04-20"):
    """Raw customers/orders/labels files in the operation team's format (with some messy values)."""
    rng = np.random.default_rng(seed)
    customers, orders, labels = [], [], []
    for i in range(n):
        fraud = int(rng.random() < 0.3)
        customers.append({"country_code": "my", "customer_id": f"c{i}", "mobile_verified": "TRUE" if i % 2 else "no",
                          "num_orders_last_50days": 5, "num_cancelled_orders_last_50days": 1,
                          "num_refund_orders_last_50days": 0, "total_payment_last_50days": 50.5,
                          "num_associated_customers": 2, "first_order_datetime": "2023-01-01 10:00:00"})
        orders.append({"country_code": "MY", "order_id": f"{postfix}{i:03d}", "collect_type": "delivery",
                       "payment_method": "credit card", "order_value": 30.0 if fraud else 5.0,
                       "num_items_ordered": "" if i == 0 else 2, "refund_value": 0.0,
                       "order_date": (pd.Timestamp(start) + pd.Timedelta(days=i % 5)).strftime("%Y/%m/%d")})
        labels.append({"country_code": "MY", "order_id": f"{postfix}{i:03d}", "customer_id": f"c{i}", "is_fraud": fraud})
    for name, rows in (("customers", customers), ("orders", orders), ("labels", labels)):
        pd.DataFrame(rows).to_csv(Path(folder) / f"{name}_{postfix}.csv", index=False)


class ValueModel:
    """Stand-in classifier on the team's Safe features: risk grows with log_order_value."""
    def predict_proba(self, X):
        p = np.clip(np.asarray(X["log_order_value"], dtype=float) / 4, 0, 1)
        return np.column_stack([1 - p, p])


class BatchTests(unittest.TestCase):
    def test_raw_batch_goes_through_team_cleaning_and_safe_features(self):
        with tempfile.TemporaryDirectory() as folder:
            write_raw_batch(folder, "new")
            frame, info = fr.prepare_batch(folder, "new")
            self.assertEqual(len(frame), 40)
            self.assertEqual(info["rejected"], {"customers": 0, "orders": 0, "labels": 0})
            self.assertNotIn("refund_value", frame.columns)
            self.assertNotIn("mobile_verified", frame.columns)            # snapshot features are not Safe
            self.assertTrue((frame["country_code"] == "MY").all())        # cleaned by the team's rules

    def test_new_batch_is_ranked_without_rewriting_the_logic(self):
        champion = {"model_uri": "m", "registered_model": "SP-buy-Fraud-Detector", "alias": "champion", "version": "1",
                    "threshold": 0.8, "medium_threshold": 0.6, "source_run_name": "test", "algorithm": "",
                    "team_member": "", "dataset_sha256": ""}
        with tempfile.TemporaryDirectory() as folder:
            write_raw_batch(folder, "new")
            result = fr.run_batch(ValueModel(), champion, folder, "new", data_dir=folder, output_dir=Path(folder) / "out")
            ranked = result["ranked"]
            self.assertTrue(ranked["risk_score"].is_monotonic_decreasing)
            self.assertEqual(ranked.head(int(ranked["is_fraud"].sum()))["is_fraud"].mean(), 1.0)
            self.assertIsNone(result["data"]["orders_seen_in_training"])   # no feature file in this folder
            self.assertTrue((Path(folder) / "out" / "batch_new" / "review_list.csv").is_file())

    def test_counts_batch_orders_that_were_in_the_training_data(self):
        with tempfile.TemporaryDirectory() as folder:
            known = make_orders(5, 10, seed=7, start="2023-01-02")         # Train period
            known.to_csv(Path(folder) / "features_base_safe.csv", index=False)
            batch = pd.concat([known.head(3), make_orders(1, 4, seed=8, start="2023-05-01")])
            self.assertEqual(fr.orders_seen_in_training(batch, folder), 3)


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
