# Fraud risk ranking (PBI 10)

Trust & Safety analysts have limited review time each day. A yes/no flag tells them which orders
crossed the champion's threshold, but not which ones to open first, or how far to go when they
have more or less time than usual. The ranking gives every held-out order a risk score and sorts
them, so analysts start with the most suspicious orders and stop when their time runs out.

Script: [`src/fraud_risk_ranking.py`](../src/fraud_risk_ranking.py) · Tests:
[`tests/test_fraud_risk_ranking.py`](../tests/test_fraud_risk_ranking.py)

## Business rules

- The PO confirmed a real-time prediction system is not needed, so this is an **offline ranking on
  held-out data**: the Test part of the shared chronological split, which the model never saw during
  training or threshold selection.
- Scoring uses the **champion** from the registry (`models:/SP-buy-Fraud-Detector@champion`). The alias
  is resolved once, so the model and its `decision_threshold` tag always belong to the same version.
- Only **Safe** features are used. `refund_value`, IDs and the label are rejected, and the columns are
  passed in the exact order the model was trained on.
- Usefulness is measured with **precision@k**: of the top k orders, how many are real fraud.

## How it works

```mermaid
flowchart LR
    A[MLflow registry<br/>@champion + threshold] --> C[Score Test orders]
    B[features_base_safe.csv<br/>shared split: Test] --> C
    C --> D[Rank: highest risk first<br/>+ daily rank + priority band]
    D --> E[review_list.csv]
    D --> F[precision@k, daily precision@k,<br/>priority bands, chart, summary]
    F -. optional --log-mlflow .-> G[MLflow run<br/>emi_risk_ranking_champion_vN]
```

| Output (`outputs/risk_ranking/`) | What it is |
| --- | --- |
| `review_list.csv` | The prioritised list: `rank`, `daily_rank`, `priority`, `risk_score`, `flagged`, order keys and, for evaluation only, the actual `is_fraud` label. Top 5,000 by default (`--export-top 0` exports everything). |
| `precision_at_k.csv` | Precision, recall and lift for the top k orders of the whole test period |
| `daily_precision_at_k.csv` | The same if analysts review a fixed number of orders **per day** (rank within each order date) |
| `priority_bands.csv` | Orders, fraud and precision per band |
| `precision_at_k.png` | Precision and recall as analysts work down the list |
| `summary.md`, `metadata.json` | Plain-English summary; model version, threshold, data checksum and date range |

### Priority bands

| Band | Rule | Meaning |
| --- | --- | --- |
| High | `risk_score >=` champion `decision_threshold` | The champion's own alerts (validation precision about 70%, the team's selection target) |
| Medium | `risk_score >=` the lowest cut-off whose **validation** precision is still at least 50% | Worth reviewing when there is time left: on validation, at least 1 in 2 is fraud |
| Low | the rest | Not reviewed unless something else points to them |

Both cut-offs come from the model and the validation data, never from the test data, so the test
results below are an unbiased check of the bands.

## How an analyst uses the list

1. Open `review_list.csv` (or filter `daily_rank` for one day's orders) and start at rank 1.
2. Review all **High** orders first, then **Medium** orders while time allows.
3. Use `precision_at_k` to plan capacity: for example, reviewing the top 100 orders a day finds
   about 69% fraud (see below), against 12% if orders were picked at random.
4. `risk_score` is a model probability, not a confirmed label: the final decision stays with the analyst.

## Results on the held-out test period

Test period 14 Apr to 11 May 2023: 144,122 orders, 17,835 fraud (base rate 12.4%).
The numbers below come from the champion configuration (Chu's Extra Trees, `chu_extra_trees_safe_v1`,
threshold 0.781) refitted on the same feature file (same SHA-256 `656a05ca…`). It reproduces the
registered champion's validation result: 70.0% precision with 4,512 alerts, against 4,513.
Run `python src/fraud_risk_ranking.py --log-mlflow` against the team's MLflow server to produce the
same report from the registered model itself.

| Top k (whole period) | Fraud found | Precision@k | Recall@k | Lift |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 91 | 91.0% | 0.5% | 7.4x |
| 500 | 369 | 73.8% | 2.1% | 6.0x |
| 1,000 | 732 | 73.2% | 4.1% | 5.9x |
| 2,000 | 1,349 | 67.5% | 7.6% | 5.5x |
| 5,000 | 3,172 | 63.4% | 17.8% | 5.1x |
| 10,000 | 5,475 | 54.8% | 30.7% | 4.4x |

| Orders reviewed per day | Reviewed (28 days) | Fraud found | Precision | Recall |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 700 | 529 | 75.6% | 3.0% |
| 50 | 1,400 | 1,014 | 72.4% | 5.7% |
| 100 | 2,800 | 1,934 | 69.1% | 10.8% |
| 200 | 5,600 | 3,519 | 62.8% | 19.7% |

| Band | Orders | Fraud | Precision | Share of all fraud |
| --- | ---: | ---: | ---: | ---: |
| High | 6,277 | 3,805 | 60.6% | 21.3% |
| Medium | 18,692 | 6,340 | 33.9% | 35.5% |
| Low | 119,153 | 7,690 | 6.5% | 43.1% |

**What this shows**

- The ranking works: the top of the list is 5–7 times richer in fraud than a random pick, and
  precision falls steadily as analysts go further down, so the list order is meaningful.
- Reviewing a fixed number of orders **per day** keeps precision high (69% at 100 a day) and spreads the
  work evenly, which suits analysts with a fixed daily capacity better than one alert list for the month.
- Precision on the test period is lower than on validation (High 60.6% vs 70%; Medium 33.9% vs 50%).
  Part of the drop is that fraud is rarer in the test weeks (base rate 12.4%, against 13.6% in
  validation), and part is that fraud patterns shift over time. This is a reason to keep retraining on
  new batches (PBI 5) and to re-check the bands after each retraining.

## Run it

```powershell
$env:MLFLOW_TRACKING_URI = "<team MLflow URL>"     # plus MLflow login variables if the server needs them
python src/fraud_risk_ranking.py                    # champion from the registry
python src/fraud_risk_ranking.py --log-mlflow       # also log precision@k and the reports as an MLflow run
python src/fraud_risk_ranking.py --ks 100 500 1000 --daily-ks 50 100
python src/fraud_risk_ranking.py --model-uri runs:/<run_id>/model --threshold 0.78   # any other model
python -m unittest tests.test_fraud_risk_ranking -v
```

The data comes from `features_base_safe.csv` (`--data-dir`, `FRAUD_DATA_DIR` or `data/processed`).
When the file carries the PBI 5 retraining metadata, the same rolling split is used, so after a new
batch the newest 28 days become the held-out test period.
