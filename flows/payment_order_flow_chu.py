
"""Task #69: refresh Chu's three analyses from RDS through one Prefect flow.

Customers are checked for label linkage only. The payment/order analyses do not
use customer snapshot attributes. Database reads never reuse a cached result.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from prefect import flow, task, get_run_logger
from prefect.cache_policies import NO_CACHE
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import analytics_payment_order_chu as analytics

OUTPUT_DIR = ROOT / "outputs" / "prefect_analytics_chu"


def check_customer_links(engine, expected_orders):
    """Read the current customer/label relationship without exporting identifiers."""
    query = text("""
        SELECT COUNT(*) AS label_rows,
               COALESCE(SUM(CASE WHEN c.customer_id IS NULL THEN 1 ELSE 0 END), 0)
                   AS missing_customer_links
        FROM fraud_labels l
        LEFT JOIN customers c
          ON c.country_code = l.country_code AND c.customer_id = l.customer_id
    """)
    with engine.connect() as connection:
        audit = connection.execute(query).mappings().one()
    if audit["label_rows"] != expected_orders or audit["missing_customer_links"]:
        raise ValueError(
            "Customer/label counts are inconsistent or customer links are missing; "
            "check ETL completion before running analytics."
        )
    return {
        "customer_linked_orders": int(audit["label_rows"]),
        "missing_customer_links": int(audit["missing_customer_links"]),
    }


@task(
    name="Retrieve Latest RDS Data",
    retries=2,
    retry_delay_seconds=5,
    cache_policy=NO_CACHE,
    persist_result=False
)
def retrieve_latest_data():
    logger = get_run_logger()
    engine = None

    try:
        engine = analytics.db.get_engine()
        groups, overview = analytics.load_counts(engine)
        overview = {**overview, **check_customer_links(engine, overview["orders"])}
        overview["source_tables"] = ["customers", "orders", "fraud_labels"]
    except Exception as error:
        raise RuntimeError(
            f"RDS retrieval failed ({type(error).__name__}). Check database "
            "connectivity, configuration and data integrity."
        ) from None
    finally:
        if engine is not None:
            engine.dispose()

    logger.info(f"Labelled orders: {overview['orders']:,}")
    logger.info(f"Fraudulent orders: {overview['frauds']:,}")
    logger.info(f"Retrieved at: {overview['retrieved_at']}")
    logger.info(f"Latest order date: {overview['last_order_date']}")
    logger.info("Customer links verified for %s labelled orders.",
                f"{overview['customer_linked_orders']:,}")

    return groups, overview


@task(
    name="Execute Payment and Order Analytics",
    cache_policy=NO_CACHE,
    persist_result=False
)
def execute_analytics(groups):
    logger = get_run_logger()

    tables = analytics.analyse(groups)

    logger.info("Q1: Payment method analysis completed.")
    logger.info("Q2: Payment and order value analysis completed.")
    logger.info("Q3: Delivery and pickup analysis completed.")
    logger.info(f"Generated {len(tables)} analytical tables.")

    return tables


@task(
    name="Generate Reports and Visualisations",
    cache_policy=NO_CACHE,
    persist_result=False
)
def generate_reports(tables, overview, folder):
    logger = get_run_logger()

    summary = analytics.save_outputs(
        tables, overview, Path(folder)
    )

    logger.info("CSV tables generated.")
    logger.info("Three visualisations generated.")
    logger.info(f"Reports saved to: {folder}")

    return summary


@task(
    name="Log Analytical Results",
    cache_policy=NO_CACHE,
    persist_result=False
)
def log_analytics_results(tables, summary):
    logger = get_run_logger()

    questions = {
        "q1_payment_methods": "Q1: Payment Method Fraud Rates",
        "q2_payment_value": "Q2: Payment and Order Value",
        "q3_payment_collection": "Q3: Delivery vs Pickup"
    }

    for key, title in questions.items():
        table = tables[key]

        columns = [
            col for col in [
                "payment_method",
                "value_band",
                "collect_type",
                "orders",
                "frauds",
                "fraud_rate_pct"
            ]
            if col in table.columns
        ]

        logger.info(
            "%s\n%s",
            title,
            table[columns].to_string(index=False)
        )

    logger.info("Investigation findings:\n%s", summary)


@flow(
    name="chu-payment-order-analytics",
    persist_result=False
)
def payment_order_flow(output_dir: str = str(OUTPUT_DIR)):
    logger = get_run_logger()
    started = time.perf_counter()

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")
        + uuid4().hex[:8]
    )

    folder = Path(output_dir).resolve() / run_id
    folder.mkdir(parents=True, exist_ok=False)

    logger.info("Starting automated payment and order analytics.")

    groups, overview = retrieve_latest_data()

    tables = execute_analytics(groups)

    summary = generate_reports(
        tables, overview, str(folder)
    )

    log_analytics_results(tables, summary)

    metadata = dict(overview)

    metadata.update({
        "run_id": run_id,
        "status": "completed",
        "duration_seconds": time.perf_counter() - started,
        "output_dir": str(folder)
    })

    (folder / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    logger.info(
        f"Flow completed in "
        f"{metadata['duration_seconds']:.2f} seconds."
    )

    logger.info(f"Output directory: {folder}")

    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR),
                        help="Parent folder for this execution's tables, charts and metadata")
    args = parser.parse_args()
    payment_order_flow(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
