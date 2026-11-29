"""Fraud risk ranking for Trust & Safety analysts (PBI 10, Emi).

Analysts have limited time each day, so instead of a yes/no flag they need a
list that puts the most suspicious orders first. This script:

    1. resolves the CHAMPION model from the MLflow registry
       (models:/SP-buy-Fraud-Detector@champion) and its decision threshold;
    2. scores the held-out TEST orders of the shared chronological split
       (never seen during training or threshold selection);
    3. ranks the orders from highest to lowest fraud risk and exports a
       review list (rank, order keys, risk score, flag, priority band);
    4. measures how useful the ranking is with precision@k (of the top k
       orders, how many are real fraud), recall@k and lift over the base rate,
       for the whole test period and for a fixed number of reviews per day.

The PO confirmed a real-time prediction system is not needed, so this is an
offline ranking on held-out data. Only Safe features are used (no refund_value).

It is reusable for NEW batches: raw customers_XXX / orders_XXX / labels_XXX
files go through the team's own cleaning and feature engineering
(data_processing.py, the same code the ETL and the models use) and are ranked
with the same functions (--batch-dir/--postfix).

Usage (from the repository root, with MLFLOW_TRACKING_URI set):

    python src/fraud_risk_ranking.py
    python src/fraud_risk_ranking.py --batch-dir <folder> --postfix test     # rank a new batch
    python src/fraud_risk_ranking.py --ks 100 500 1000 2000 5000 --daily-ks 50 100 200
    python src/fraud_risk_ranking.py --log-mlflow          # also log the results as an MLflow run
    python src/fraud_risk_ranking.py --model-uri runs:/<run_id>/model --threshold 0.78

Outputs go to outputs/risk_ranking/ (git-ignored):
    review_list.csv, precision_at_k.csv, daily_precision_at_k.csv,
    priority_bands.csv, precision_at_k.png, summary.md, metadata.json
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_processing as dp  # noqa: E402
import model_utils as mu  # noqa: E402
from data_split import create_split_labels  # noqa: E402

REGISTERED_MODEL_NAME = "SP-buy-Fraud-Detector"
CHAMPION_ALIAS = "champion"
DEFAULT_OUTPUT_DIR = mu.REPO_ROOT / "outputs" / "risk_ranking"
DEFAULT_KS = (100, 500, 1000, 2000, 5000, 10000)
DEFAULT_DAILY_KS = (25, 50, 100, 200)
DEFAULT_EXPORT_TOP = 5000
MEDIUM_PRECISION = 0.50      # Medium band: validation precision still at least 50% (1 in 2 is fraud)
KEY_COLS = ["country_code", "order_id", "customer_id", "order_date"]


# ---------------------------------------------------------------------------
# 1. Model
# ---------------------------------------------------------------------------
def resolve_champion(client, name=REGISTERED_MODEL_NAME, alias=CHAMPION_ALIAS):
    """Resolve the alias ONCE, so the model and its threshold always belong together."""
    version = client.get_model_version_by_alias(name, alias)
    tags = version.tags or {}
    if "decision_threshold" not in tags:
        raise ValueError(f"{name}@{alias} (version {version.version}) has no decision_threshold tag")
    if tags.get("dataset_version", "safe") != "safe":
        raise ValueError("Only models trained on the Safe features may be used for ranking")
    return {
        "model_uri": f"models:/{name}/{version.version}",
        "registered_model": name,
        "alias": alias,
        "version": str(version.version),
        "threshold": float(tags["decision_threshold"]),
        "source_run_name": tags.get("source_run_name", ""),
        "algorithm": tags.get("algorithm", ""),
        "team_member": tags.get("team_member", ""),
        "dataset_sha256": tags.get("dataset_sha256", ""),
    }


def load_model(model_uri):
    """Load a scikit-learn model from MLflow (registry or run URI)."""
    import mlflow
    return mlflow.sklearn.load_model(model_uri)


# ---------------------------------------------------------------------------
# 2. Data
# ---------------------------------------------------------------------------
def load_test_orders(data_dir=None, postfix="base"):
    """The held-out Test part of the shared split (plus Validation, used only to set the bands)."""
    path = mu.dataset_path("safe", data_dir, postfix)
    df = mu.load_feature_data(path)
    split = create_split_labels(df)
    test = df[split == "Test"].reset_index(drop=True)
    validation = df[split == "Validation"].reset_index(drop=True)
    if test.empty or test[mu.TARGET].nunique() < 2:
        raise ValueError("The Test split must contain both fraud and non-fraud orders")
    return test, {"path": str(path), "sha256": mu.file_sha256(path), "total_rows": len(df),
                  "test_rows": len(test),
                  "test_start": str(pd.to_datetime(test["order_date"]).min().date()),
                  "test_end": str(pd.to_datetime(test["order_date"]).max().date())}, validation


def feature_matrix(model, df):
    """Safe features in the exact column order the model was trained on."""
    features = mu.get_feature_columns(df)            # also rejects refund_value / ids / target
    expected = list(getattr(model, "feature_names_in_", features))
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Data is missing features the model needs: {missing}")
    extra = [c for c in features if c not in expected]
    if extra:
        raise ValueError(f"Data has features the model was not trained on: {extra}")
    return df[expected].astype("float32")


def prepare_batch(batch_dir, postfix):
    """Raw batch files -> cleaned, merged and Safe-feature rows, using the team's PBI 1 code unchanged."""
    customers, orders, labels = dp.load_raw(batch_dir, postfix)
    customers, rej_c = dp.clean_customers(customers)
    orders, rej_o = dp.clean_orders(orders)
    labels, rej_l = dp.clean_labels(labels)
    merged = dp.merge_datasets(customers, orders, labels)
    if merged.empty:
        raise ValueError(f"No usable orders in batch '{postfix}' after cleaning and merging")
    _, safe, y = dp.build_feature_sets(merged)                       # drops refund_value + snapshot features
    frame = merged[mu.META_COLS].copy().join(safe)
    frame[mu.TARGET] = y.astype(int)
    dates = pd.to_datetime(frame["order_date"])
    info = {"path": str(Path(batch_dir).resolve()), "postfix": postfix, "test_rows": len(frame),
            "raw_orders": len(orders) + len(rej_o),
            "rejected": {"customers": len(rej_c), "orders": len(rej_o), "labels": len(rej_l)},
            "test_start": str(dates.min().date()), "test_end": str(dates.max().date())}
    return frame.reset_index(drop=True), info


def orders_seen_in_training(frame, data_dir=None):
    """How many batch orders were already in the Train/Validation data of the shared split (None if unknown)."""
    try:
        df = mu.load_feature_data(mu.dataset_path("safe", data_dir))
    except FileNotFoundError:
        return None
    seen = df.loc[create_split_labels(df) != "Test", ["country_code", "order_id"]]
    return int(frame[["country_code", "order_id"]].merge(seen, on=["country_code", "order_id"]).shape[0])


# ---------------------------------------------------------------------------
# 3. Score and rank
# ---------------------------------------------------------------------------
def medium_threshold(model, validation, high_threshold, target=MEDIUM_PRECISION):
    """Lowest score cut-off whose VALIDATION precision is still >= target (never above the High cut-off).

    Chosen on validation only, so the test results stay an unbiased check of the bands.
    """
    if validation is None or validation.empty or validation[mu.TARGET].nunique() < 2:
        return high_threshold / 2
    scores = model.predict_proba(feature_matrix(model, validation))[:, 1]
    precision, _, thresholds = precision_recall_curve(validation[mu.TARGET], scores)
    ok = thresholds[precision[:-1] >= target]
    return float(min(ok.min(), high_threshold)) if len(ok) else high_threshold


def score_and_rank(model, df, threshold, medium=None):
    """Risk score per order, ranked from highest to lowest (ties: older order, then key)."""
    scores = model.predict_proba(feature_matrix(model, df))[:, 1]
    ranked = df[KEY_COLS + [mu.TARGET]].copy()
    ranked["risk_score"] = scores
    ranked["order_date"] = pd.to_datetime(ranked["order_date"])
    ranked = ranked.sort_values(["risk_score", "order_date", "country_code", "order_id"],
                                ascending=[False, True, True, True], kind="mergesort").reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    ranked["flagged"] = (ranked["risk_score"] >= threshold).astype(int)
    ranked["daily_rank"] = (ranked.groupby(ranked["order_date"].dt.normalize())["risk_score"]
                            .rank(method="first", ascending=False).astype(int))
    ranked["priority"] = priority_bands(ranked["risk_score"], threshold, medium)
    return ranked


def priority_bands(scores, threshold, medium=None):
    """High = at or above the champion's decision threshold (validation precision ~70%);
    Medium = at or above the validation 50%-precision cut-off; Low = the rest."""
    medium = threshold / 2 if medium is None else medium
    bands = np.where(scores >= threshold, "High", np.where(scores >= medium, "Medium", "Low"))
    return pd.Categorical(bands, categories=["High", "Medium", "Low"], ordered=True)


# ---------------------------------------------------------------------------
# 4. How useful is the ranking?
# ---------------------------------------------------------------------------
def precision_at_k(ranked, ks):
    """For the top k orders: precision, recall (share of all fraud caught) and lift over the base rate."""
    y = ranked[mu.TARGET].to_numpy()
    total_fraud, base_rate = int(y.sum()), float(y.mean())
    caught = np.cumsum(y)
    rows = []
    usable = sorted({int(k) for k in ks if 0 < int(k) < len(y)})
    if not usable:                                   # small batch: top 10%, 20% and 50% instead
        usable = sorted({max(1, round(len(y) * f)) for f in (0.1, 0.2, 0.5)})
    for k in usable:
        k_eff = min(k, len(y))
        tp = int(caught[k_eff - 1])
        precision = tp / k_eff
        rows.append({"k": k, "reviewed": k_eff, "fraud_found": tp, "precision": precision,
                     "recall": tp / total_fraud if total_fraud else np.nan,
                     "lift": precision / base_rate if base_rate else np.nan,
                     "min_risk_score": float(ranked["risk_score"].iloc[k_eff - 1])})
    return pd.DataFrame(rows)


def daily_precision_at_k(ranked, daily_ks):
    """If analysts review the top k orders of EACH day, how many are fraud? (pooled over all days)"""
    y = ranked[mu.TARGET]
    days = ranked["order_date"].dt.normalize().nunique()
    rows = []
    busiest = int(ranked["daily_rank"].max()) if len(ranked) else 0
    for k in sorted({int(k) for k in daily_ks if 0 < int(k) < busiest}):   # only if days have more than k orders
        top = ranked["daily_rank"] <= k
        reviewed, found = int(top.sum()), int(y[top].sum())
        rows.append({"orders_per_day": k, "days": days, "reviewed": reviewed, "fraud_found": found,
                     "precision": found / reviewed if reviewed else np.nan,
                     "recall": found / int(y.sum()) if y.sum() else np.nan,
                     "lift": (found / reviewed) / float(y.mean()) if reviewed and y.mean() else np.nan})
    return pd.DataFrame(rows, columns=["orders_per_day", "days", "reviewed", "fraud_found", "precision", "recall", "lift"])


def band_summary(ranked):
    """Orders, fraud and precision per priority band."""
    g = ranked.groupby("priority", observed=False)[mu.TARGET]
    out = pd.DataFrame({"orders": g.size(), "fraud": g.sum()}).reset_index()
    out["precision"] = out["fraud"] / out["orders"].where(out["orders"] > 0)
    out["share_of_all_fraud"] = out["fraud"] / ranked[mu.TARGET].sum()
    return out


def flagged_metrics(ranked):
    """The champion's yes/no flag on the test orders, for comparison with the ranking."""
    y, flag = ranked[mu.TARGET], ranked["flagged"]
    tp = int(((flag == 1) & (y == 1)).sum())
    alerts = int(flag.sum())
    return {"alerts": alerts, "fraud_found": tp,
            "precision": tp / alerts if alerts else float("nan"),
            "recall": tp / int(y.sum()) if y.sum() else float("nan")}


# ---------------------------------------------------------------------------
# 5. Outputs
# ---------------------------------------------------------------------------
def plot_precision_at_k(ranked, threshold_rank, path, max_k=None):
    """Precision and recall as analysts work further down the list."""
    y = ranked[mu.TARGET].to_numpy()
    n = len(y) if max_k is None else min(max_k, len(y))
    k = np.arange(1, n + 1)
    caught = np.cumsum(y[:n])
    show = k >= min(10, n)          # the first few ranks are too noisy to read
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(k[show], (caught / k * 100)[show], label="Precision@k (of the top k, % fraud)", color="#c0392b")
    ax.plot(k[show], (caught / y.sum() * 100)[show], label="Recall@k (% of all fraud found)", color="#2e86c1")
    ax.axhline(y.mean() * 100, color="grey", linestyle="--", linewidth=1,
               label=f"Base rate {y.mean() * 100:.1f}% (random order)")
    if 0 < threshold_rank <= n:
        ax.axvline(threshold_rank, color="black", linestyle=":", linewidth=1,
                   label=f"Champion threshold (top {threshold_rank:,})")
    ax.set_xscale("log")
    ax.set_xlabel("Number of orders reviewed, from the top of the list (log scale)")
    ax.set_ylabel("%")
    ax.set_ylim(0, 100)
    ax.set_title("Fraud risk ranking on held-out test orders")
    ax.legend(loc="center right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def summary_text(champion, data_info, ranked, pak, daily, bands, flag):
    """Plain-English summary for analysts."""
    base = ranked[mu.TARGET].mean()
    lines = [
        "# Fraud risk ranking (PBI 10)", "",
        f"Model: {champion['registered_model']}@{champion['alias']} (version {champion['version']}, "
        f"{champion['source_run_name'] or champion['model_uri']}), decision threshold {champion['threshold']:.3f}.",
        (f"Data: batch '{data_info['postfix']}': {data_info['test_rows']:,} orders after cleaning "
         if "postfix" in data_info else f"Data: {data_info['test_rows']:,} held-out test orders ") +
        f"({data_info['test_start']} to {data_info['test_end']}), "
        f"{int(ranked[mu.TARGET].sum()):,} of them fraud (base rate {base:.1%}).",
        f"Priority bands: High = risk score >= {champion['threshold']:.3f} (the champion's threshold); "
        f"Medium = risk score >= {champion.get('medium_threshold', champion['threshold'] / 2):.3f} "
        f"(validation precision still >= {MEDIUM_PRECISION:.0%}); Low = the rest.", "",
        "## Top of the list", "| Top k | Fraud found | Precision@k | Recall@k | Lift |", "|---:|---:|---:|---:|---:|",
    ]
    lines += [f"| {r.k:,} | {r.fraud_found:,} | {r.precision:.1%} | {r.recall:.1%} | {r.lift:.1f}x |" for r in pak.itertuples()]
    lines += ["", "## Fixed number of reviews per day",
              "| Orders per day | Reviewed | Fraud found | Precision | Recall | Lift |", "|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r.orders_per_day} | {r.reviewed:,} | {r.fraud_found:,} | {r.precision:.1%} | {r.recall:.1%} | {r.lift:.1f}x |"
              for r in daily.itertuples()] or ["| (too few orders per day) | | | | | |"]
    lines += ["", "## Priority bands", "| Band | Orders | Fraud | Precision | Share of all fraud |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {r.priority} | {r.orders:,} | {r.fraud:,} | {r.precision:.1%} | {r.share_of_all_fraud:.1%} |" for r in bands.itertuples()]
    if data_info.get("orders_seen_in_training"):
        lines += ["", f"Caution: {data_info['orders_seen_in_training']:,} of these orders were already in the data the "
                      "champion was trained or tuned on, so their scores (and the precision above) may be optimistic. "
                      "Use the held-out test split for an unbiased evaluation."]
    elif data_info.get("orders_seen_in_training") == 0:
        lines += ["", "None of these orders were in the data the champion was trained or tuned on."]
    if "postfix" in data_info and len(ranked) < 1000:
        lines += ["", f"Note: with only {len(ranked):,} orders, these percentages are rough "
                      "(one order more or less changes them by several points)."]
    lines += ["", f"The champion's yes/no flag raises {flag['alerts']:,} alerts with {flag['precision']:.1%} precision "
              f"and {flag['recall']:.1%} recall. The ranking lets analysts go further down the list when they have time, "
              "or stop earlier when they do not, instead of reviewing a fixed set of alerts.",
              "", "How to use the list: start at rank 1 (or daily_rank 1 for today's orders) and work down; "
              "High-priority orders first. risk_score is the model's fraud probability, not a confirmed label."]
    return "\n".join(lines)


def save_outputs(ranked, pak, daily, bands, flag, champion, data_info, output_dir, export_top=DEFAULT_EXPORT_TOP):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {name: out / name for name in ("review_list.csv", "precision_at_k.csv", "daily_precision_at_k.csv",
                                           "priority_bands.csv", "precision_at_k.png", "summary.md", "metadata.json")}
    export = ranked if not export_top else ranked.head(export_top)
    columns = ["rank", "daily_rank", "priority", "risk_score", "flagged"] + KEY_COLS + [mu.TARGET]
    export[columns].assign(order_date=export["order_date"].dt.date).to_csv(
        files["review_list.csv"], index=False, float_format="%.6f")
    pak.to_csv(files["precision_at_k.csv"], index=False, float_format="%.4f")
    daily.to_csv(files["daily_precision_at_k.csv"], index=False, float_format="%.4f")
    bands.to_csv(files["priority_bands.csv"], index=False, float_format="%.4f")
    plot_precision_at_k(ranked, flag["alerts"], files["precision_at_k.png"])
    files["summary.md"].write_text(summary_text(champion, data_info, ranked, pak, daily, bands, flag), encoding="utf-8")
    files["metadata.json"].write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "champion": champion, "data": data_info, "flagged": flag,
        "exported_rows": len(export), "is_fraud_in_review_list": "actual label, for evaluation only",
    }, indent=2), encoding="utf-8")
    return files


def log_to_mlflow(champion, pak, daily, flag, files, run_name=None):
    """Optional: record the ranking evaluation as its own run in the team experiment."""
    import mlflow
    mlflow.set_experiment(mu.DEFAULT_EXPERIMENT)
    with mlflow.start_run(run_name=run_name or f"emi_risk_ranking_champion_v{champion['version']}") as run:
        mlflow.set_tags({"team_member": "emi", "pbi": "PBI-10", "purpose": "fraud_risk_ranking",
                         "champion_version": champion["version"], "champion_run": champion["source_run_name"]})
        mlflow.log_param("decision_threshold", champion["threshold"])
        for r in pak.itertuples():
            mlflow.log_metric(f"test_precision_at_{r.k}", r.precision)
            mlflow.log_metric(f"test_recall_at_{r.k}", r.recall)
        for r in daily.itertuples():
            mlflow.log_metric(f"test_daily_precision_at_{r.orders_per_day}", r.precision)
        mlflow.log_metric("test_flag_precision", flag["precision"])
        mlflow.log_metric("test_flag_recall", flag["recall"])
        for name in ("precision_at_k.csv", "daily_precision_at_k.csv", "priority_bands.csv",
                     "precision_at_k.png", "summary.md", "metadata.json"):
            mlflow.log_artifact(str(files[name]), artifact_path="risk_ranking")
        return run.info.run_id


# ---------------------------------------------------------------------------
# Full run
# ---------------------------------------------------------------------------
def run_ranking(model, champion, data_dir=None, output_dir=DEFAULT_OUTPUT_DIR, ks=DEFAULT_KS,
                daily_ks=DEFAULT_DAILY_KS, export_top=DEFAULT_EXPORT_TOP):
    test, data_info, validation = load_test_orders(data_dir)
    champion = {**champion, "medium_threshold": medium_threshold(model, validation, champion["threshold"])}
    ranked = score_and_rank(model, test, champion["threshold"], champion["medium_threshold"])
    pak, daily = precision_at_k(ranked, ks), daily_precision_at_k(ranked, daily_ks)
    bands, flag = band_summary(ranked), flagged_metrics(ranked)
    files = save_outputs(ranked, pak, daily, bands, flag, champion, data_info, output_dir, export_top)
    return {"ranked": ranked, "precision_at_k": pak, "daily": daily, "bands": bands, "flag": flag,
            "files": files, "data": data_info, "champion": champion}


def medium_threshold_from_data(model, data_dir, high_threshold):
    """Medium cut-off from the shared Validation split, if the feature file is available."""
    try:
        _, _, validation = load_test_orders(data_dir)
    except FileNotFoundError:
        return high_threshold / 2
    return medium_threshold(model, validation, high_threshold)


def run_batch(model, champion, batch_dir, postfix, data_dir=None, output_dir=DEFAULT_OUTPUT_DIR, ks=DEFAULT_KS,
              daily_ks=DEFAULT_DAILY_KS, export_top=DEFAULT_EXPORT_TOP):
    """Rank a new batch of orders with the same functions; evaluate it too, because batches carry labels."""
    frame, data_info = prepare_batch(batch_dir, postfix)
    data_info["orders_seen_in_training"] = orders_seen_in_training(frame, data_dir)
    champion = {**champion, "medium_threshold": champion.get("medium_threshold")
                or medium_threshold_from_data(model, data_dir, champion["threshold"])}
    ranked = score_and_rank(model, frame, champion["threshold"], champion["medium_threshold"])
    pak, daily = precision_at_k(ranked, ks), daily_precision_at_k(ranked, daily_ks)
    bands, flag = band_summary(ranked), flagged_metrics(ranked)
    out = Path(output_dir) / f"batch_{postfix}"
    files = save_outputs(ranked, pak, daily, bands, flag, champion, data_info, out, export_top)
    return {"ranked": ranked, "precision_at_k": pak, "daily": daily, "bands": bands, "flag": flag,
            "files": files, "data": data_info, "champion": champion}


def main():
    parser = argparse.ArgumentParser(description="Rank held-out orders by fraud risk with the champion model (PBI 10)")
    parser.add_argument("--data-dir", help="Folder with features_base_safe.csv (default: FRAUD_DATA_DIR or data/processed)")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    parser.add_argument("--model-uri", help="Use this model instead of the registry champion (needs --threshold)")
    parser.add_argument("--threshold", type=float, help="Decision threshold for --model-uri")
    parser.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS), help="k values for precision@k")
    parser.add_argument("--daily-ks", type=int, nargs="+", default=list(DEFAULT_DAILY_KS), help="orders reviewed per day")
    parser.add_argument("--export-top", type=int, default=DEFAULT_EXPORT_TOP, help="rows in review_list.csv (0 = all)")
    parser.add_argument("--batch-dir", help="Rank a NEW batch: folder with customers_/orders_/labels_<postfix>.csv")
    parser.add_argument("--postfix", default="test", help="Batch postfix for --batch-dir (default: test)")
    parser.add_argument("--log-mlflow", action="store_true", help="Log the evaluation as an MLflow run")
    args = parser.parse_args()

    import mlflow
    if args.tracking_uri:
        mlflow.set_tracking_uri(args.tracking_uri)
    if args.model_uri:
        if args.threshold is None:
            parser.error("--model-uri needs --threshold")
        champion = {"model_uri": args.model_uri, "registered_model": "custom", "alias": "-", "version": "-",
                    "threshold": args.threshold, "source_run_name": args.model_uri, "algorithm": "",
                    "team_member": "", "dataset_sha256": ""}
    else:
        champion = resolve_champion(mlflow.MlflowClient())
    print(f"Model: {champion['model_uri']} ({champion['source_run_name']}), threshold {champion['threshold']:.4f}")

    model = load_model(champion["model_uri"])
    if args.batch_dir:
        result = run_batch(model, champion, args.batch_dir, args.postfix, args.data_dir, args.output_dir,
                           args.ks, args.daily_ks, args.export_top)
    else:
        result = run_ranking(model, champion, args.data_dir, args.output_dir, args.ks, args.daily_ks, args.export_top)
    if champion["dataset_sha256"] and champion["dataset_sha256"] != result["data"].get("sha256", champion["dataset_sha256"]):
        print("Note: this feature file differs from the one the champion was trained on "
              "(expected after new ETL batches; the test orders are still unseen by the model).")
    print(Path(result["files"]["summary.md"]).read_text(encoding="utf-8"))
    if args.log_mlflow:
        print("Logged to MLflow run", log_to_mlflow(result["champion"], result["precision_at_k"], result["daily"],
                                                   result["flag"], result["files"]))
    print(f"\nSaved to {Path(result['files']['summary.md']).parent.resolve()}")


if __name__ == "__main__":
    main()
