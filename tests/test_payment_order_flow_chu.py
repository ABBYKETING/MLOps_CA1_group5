
"""Offline tests for Task #69 Prefect analytics flow."""

import json
import logging
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from prefect.testing.utilities import prefect_test_harness

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "flows"))

import payment_order_flow_chu as workflow


@pytest.fixture(scope="module", autouse=True)
def local_prefect():
    with prefect_test_harness():
        yield


@pytest.fixture(autouse=True)
def synthetic_customers(tmp_path, monkeypatch):
    """Exercise the customer SQL locally; never use the team's DB configuration."""
    url = f"sqlite:///{(tmp_path / 'customers.sqlite').as_posix()}"
    engine = create_engine(url)
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE customers (country_code TEXT, customer_id TEXT, "
            "PRIMARY KEY(country_code, customer_id))"
        ))
        connection.execute(text(
            "CREATE TABLE fraud_labels (country_code TEXT, order_id TEXT, customer_id TEXT)"
        ))
        # An identical customer ID in another country must not multiply matches
        # or conceal a missing customer in the correct country.
        connection.execute(text("INSERT INTO customers VALUES ('SG', 'same'), ('MY', 'same')"))
        connection.execute(text("INSERT INTO fraud_labels VALUES ('SG', :order_id, 'same')"),
                           [{"order_id": str(i)} for i in range(200)])
    engine.dispose()
    monkeypatch.setattr(workflow.analytics.db, "get_engine", lambda: create_engine(url))
    # Failure tests do not wait for real backoff; retry behaviour is tested below.
    monkeypatch.setattr(workflow, "retrieve_latest_data",
                        workflow.retrieve_latest_data.with_options(retries=0))
    return url


def sample_snapshot(frauds=10):
    groups = pd.DataFrame([
        {
            "country_code": "SG",
            "payment_method": "card",
            "collect_type": "Delivery",
            "value_band": "(10, 25]",
            "orders": 100,
            "frauds": frauds
        },
        {
            "country_code": "SG",
            "payment_method": "card",
            "collect_type": "Pickup",
            "value_band": "(10, 25]",
            "orders": 100,
            "frauds": 5
        }
    ])

    overview = {
        "source": "Synthetic test data",
        "retrieved_at": "2026-11-29T00:00:00+00:00",
        "orders": 200,
        "frauds": frauds + 5,
        "all_orders": 200,
        "unlabelled_orders": 0,
        "first_order_date": "2023-01-01",
        "last_order_date": "2023-05-11",
        "countries": ["SG"],
        "read_seconds": 0.01
    }

    return groups, overview


def test_flow_generates_outputs(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="prefect")
    with patch.object(
        workflow.analytics,
        "load_counts",
        return_value=sample_snapshot()
    ):
        result = workflow.payment_order_flow(str(tmp_path))

    folder = Path(result["output_dir"])

    assert result["status"] == "completed"
    assert result["orders"] == 200
    assert result["frauds"] == 15
    assert result["customer_linked_orders"] == 200
    assert result["missing_customer_links"] == 0

    expected_outputs = [
        "q1_payment_methods.csv",
        "q1_country_payment.csv",
        "q2_payment_value.csv",
        "q2_country_payment_value.csv",
        "q3_payment_collection.csv",
        "q3_country_payment_collection.csv",
        "q3_delivery_pickup_gaps.csv",
        "q3_country_delivery_pickup_gaps.csv",
        "q1_payment_methods.png",
        "q2_payment_value.png",
        "q3_payment_collection.png",
        "summary.md",
        "metadata.json"
    ]

    for filename in expected_outputs:
        assert (folder / filename).exists()
        assert (folder / filename).stat().st_size > 0

    for question in ("Q1: Payment Method Fraud Rates", "Q2: Payment and Order Value",
                     "Q3: Delivery vs Pickup"):
        assert question in caplog.text
    assert "Investigation findings:" in caplog.text
    assert "Customer links verified for 200 labelled orders" in caplog.text


def test_flow_retrieves_fresh_data(tmp_path):
    with patch.object(
        workflow.analytics,
        "load_counts",
        side_effect=[
            sample_snapshot(10),
            sample_snapshot(20)
        ]
    ) as mocked_load:

        first = workflow.payment_order_flow(str(tmp_path))
        second = workflow.payment_order_flow(str(tmp_path))

    assert mocked_load.call_count == 2
    assert first["run_id"] != second["run_id"]
    assert first["output_dir"] != second["output_dir"]
    assert first["frauds"] == 15
    assert second["frauds"] == 25

    first_table = pd.read_csv(
        Path(first["output_dir"]) / "q1_payment_methods.csv"
    )

    second_table = pd.read_csv(
        Path(second["output_dir"]) / "q1_payment_methods.csv"
    )

    assert first_table["frauds"].sum() == 15
    assert second_table["frauds"].sum() == 25
    assert first_table["fraud_rate_pct"].iloc[0] == 7.5
    assert second_table["fraud_rate_pct"].iloc[0] == 12.5
    assert ((Path(first["output_dir"]) / "summary.md").read_text(encoding="utf-8")
            != (Path(second["output_dir"]) / "summary.md").read_text(encoding="utf-8"))


def test_metadata_saved(tmp_path):
    with patch.object(
        workflow.analytics,
        "load_counts",
        return_value=sample_snapshot()
    ):
        result = workflow.payment_order_flow(str(tmp_path))

    metadata_path = Path(result["output_dir"]) / "metadata.json"

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    assert metadata["status"] == "completed"
    assert metadata["orders"] == 200
    assert metadata["duration_seconds"] >= 0
    assert "retrieved_at" in metadata
    assert metadata["source_tables"] == ["customers", "orders", "fraud_labels"]
    assert metadata["customer_linked_orders"] == metadata["orders"]


def test_retrieval_failure_blocks_analytics(tmp_path):
    with patch.object(
        workflow.analytics,
        "load_counts",
        side_effect=RuntimeError("Database unavailable")
    ), patch.object(
        workflow.analytics,
        "analyse"
    ) as mocked_analyse:

        with pytest.raises(
            RuntimeError,
            match="RDS retrieval failed"
        ):
            workflow.payment_order_flow(str(tmp_path))

        mocked_analyse.assert_not_called()

    assert not list(tmp_path.rglob("metadata.json"))


def test_wrong_country_customer_does_not_satisfy_link(tmp_path, synthetic_customers):
    engine = create_engine(synthetic_customers)
    with engine.begin() as connection:
        connection.execute(text("DELETE FROM customers WHERE country_code='SG'"))
    engine.dispose()
    with patch.object(workflow.analytics, "load_counts", return_value=sample_snapshot()), \
         patch.object(workflow.analytics, "analyse") as analyse:
        with pytest.raises(RuntimeError, match="RDS retrieval failed.*ValueError"):
            workflow.payment_order_flow(str(tmp_path))
    analyse.assert_not_called()
    assert not list(tmp_path.rglob("metadata.json"))


def test_retrieval_retries_without_logging_database_secrets(tmp_path, monkeypatch, caplog):
    secret = "test-only-private-database-detail"
    monkeypatch.setattr(workflow, "retrieve_latest_data",
                        workflow.retrieve_latest_data.with_options(retries=2, retry_delay_seconds=0))
    with patch.object(workflow.analytics, "load_counts", side_effect=RuntimeError(secret)) as load, \
         patch.object(workflow.analytics, "analyse") as analyse:
        with pytest.raises(RuntimeError, match="RDS retrieval failed"):
            workflow.payment_order_flow(str(tmp_path))
    assert load.call_count == 3
    analyse.assert_not_called()
    assert secret not in caplog.text


@pytest.mark.parametrize("component", ["analyse", "save_outputs"])
def test_failed_analysis_or_reporting_blocks_publication(tmp_path, component):
    with patch.object(workflow.analytics, "load_counts", return_value=sample_snapshot()), \
         patch.object(workflow.analytics, component, side_effect=ValueError("test-stage-failed")), \
         patch.object(workflow, "log_analytics_results") as publish:
        with pytest.raises(ValueError, match="test-stage-failed"):
            workflow.payment_order_flow(str(tmp_path))
    publish.assert_not_called()
    assert not list(tmp_path.rglob("metadata.json"))


def test_failed_publication_does_not_claim_completion(tmp_path):
    with patch.object(workflow.analytics, "load_counts", return_value=sample_snapshot()), \
         patch.object(workflow, "log_analytics_results", side_effect=RuntimeError("logging-failed")):
        with pytest.raises(RuntimeError, match="logging-failed"):
            workflow.payment_order_flow(str(tmp_path))
    assert list(tmp_path.rglob("summary.md"))
    assert not list(tmp_path.rglob("metadata.json"))
