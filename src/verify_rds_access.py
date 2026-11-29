"""Verify read access to the team's AWS RDS database for business analytics (PBI 7, Task #60).

Each team member runs this once on their own laptop. It only reads (the session is
set to READ ONLY, so it cannot change any data) and checks that:

    1. the connection works with settings from environment variables (no credentials in code)
    2. the customers, orders and fraud_labels tables exist and hold data
    3. the tables join on order_id and customer_id (with country_code, the team's keys)
    4. a joined analytics query works (fraud rate per country)
    5. the latest ETL batch is in RDS, so analytics use current data, not old CSV copies

Usage (from the repository root, with DB_HOST, DB_USER and DB_PASSWORD set):

    python src/verify_rds_access.py --member emi
    python src/verify_rds_access.py --member emi --save docs/evidence/task60/emi.json

The saved evidence masks the database host and contains no password.
Exit code: 0 if every check passes, 1 otherwise.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parent))
import database as db  # noqa: E402

REQUIRED_TABLES = ["customers", "orders", "fraud_labels", "etl_batches"]

JOIN_QUERY = """
    SELECT COUNT(*) AS labels,
           SUM(o.order_id IS NOT NULL) AS labels_joined_to_orders,
           SUM(c.customer_id IS NOT NULL) AS labels_joined_to_customers
    FROM fraud_labels l
    LEFT JOIN orders o    ON o.country_code = l.country_code AND o.order_id = l.order_id
    LEFT JOIN customers c ON c.country_code = l.country_code AND c.customer_id = l.customer_id
"""

COUNTRY_QUERY = """
    SELECT l.country_code, COUNT(*) AS orders, SUM(l.is_fraud) AS frauds,
           ROUND(100 * AVG(l.is_fraud), 2) AS fraud_rate_pct
    FROM fraud_labels l
    JOIN orders o    ON o.country_code = l.country_code AND o.order_id = l.order_id
    JOIN customers c ON c.country_code = l.country_code AND c.customer_id = l.customer_id
    GROUP BY l.country_code
    ORDER BY l.country_code
"""

BATCH_QUERY = """
    SELECT batch_name, status, finished_at, labels_inserted, labels_updated, rows_rejected
    FROM etl_batches
    ORDER BY started_at
"""

ROWS_BY_BATCH_QUERY = """
    SELECT last_updated_batch AS batch_name, COUNT(*) AS labels
    FROM fraud_labels
    GROUP BY last_updated_batch
"""


def mask_host(host):
    """Keep only the AWS region part of an RDS endpoint (e.g. '***.us-east-1.rds.amazonaws.com')."""
    parts = str(host).split(".")
    return "***." + ".".join(parts[-4:]) if len(parts) > 4 else "***"


def _rows(conn, query):
    return [dict(row._mapping) for row in conn.execute(text(query))]


def verify(engine):
    """Run all checks on one read-only connection. Returns (checks, details)."""
    checks, details = [], {}

    def check(name, passed, info):
        checks.append({"check": name, "passed": bool(passed), "info": info})

    with engine.connect() as conn:
        conn.execute(text("SET SESSION TRANSACTION READ ONLY"))
        version, user, database = conn.execute(text("SELECT VERSION(), CURRENT_USER(), DATABASE()")).one()
        details["server_version"], details["database"] = version, database
        check("Connected with settings from environment variables", True,
              f"database '{database}', MySQL {version}")

        existing = {row[0] for row in conn.execute(text("SHOW TABLES"))}
        counts = {t: conn.execute(text(f"SELECT COUNT(*) FROM `{t}`")).scalar()
                  for t in REQUIRED_TABLES if t in existing}
        details["row_counts"] = counts
        missing = [t for t in REQUIRED_TABLES if t not in existing]
        empty = [t for t in REQUIRED_TABLES[:3] if counts.get(t, 0) == 0]
        check("customers, orders and fraud_labels exist and hold data", not missing and not empty,
              f"rows: {counts}" + (f"; missing: {missing}" if missing else "") + (f"; empty: {empty}" if empty else ""))

        joins = {k: int(v or 0) for k, v in _rows(conn, JOIN_QUERY)[0].items()}
        details["joins"] = joins
        check("Labels join to orders on (country_code, order_id)",
              joins["labels"] > 0 and joins["labels_joined_to_orders"] == joins["labels"],
              f"{joins['labels_joined_to_orders']:,} of {joins['labels']:,} labels")
        check("Labels join to customers on (country_code, customer_id)",
              joins["labels"] > 0 and joins["labels_joined_to_customers"] == joins["labels"],
              f"{joins['labels_joined_to_customers']:,} of {joins['labels']:,} labels")

        by_country = _rows(conn, COUNTRY_QUERY)
        for row in by_country:
            row["orders"], row["frauds"] = int(row["orders"]), int(row["frauds"])
            row["fraud_rate_pct"] = float(row["fraud_rate_pct"])
        details["fraud_rate_by_country"] = by_country
        check("Joined analytics query works (fraud rate per country)", len(by_country) > 0,
              ", ".join(f"{r['country_code']} {r['fraud_rate_pct']}%" for r in by_country))

        batches = _rows(conn, BATCH_QUERY)
        for row in batches:
            row["finished_at"] = str(row["finished_at"]) if row["finished_at"] else None
        rows_by_batch = {r["batch_name"]: int(r["labels"]) for r in _rows(conn, ROWS_BY_BATCH_QUERY)}
        details["etl_batches"], details["labels_by_last_updated_batch"] = batches, rows_by_batch
        completed = [b for b in batches if b["status"] == "completed"]
        latest = completed[-1] if completed else None
        check("Latest ETL batch is loaded in RDS (current data, not a local CSV copy)",
              latest is not None and all(b["status"] == "completed" for b in batches),
              (f"latest batch '{latest['batch_name']}' finished {latest['finished_at']}; "
               f"labels per batch: {rows_by_batch}") if latest else "no completed ETL batch found")
    return checks, details


def main():
    parser = argparse.ArgumentParser(description="Verify read access to the team's RDS database (Task #60)")
    parser.add_argument("--member", required=True, help="Your name, e.g. emi")
    parser.add_argument("--save", help="Write the evidence as JSON to this path")
    args = parser.parse_args()

    config = db.get_db_config()
    print(f"Checking RDS access for {args.member} ({mask_host(config['host'])}, database {config['database']})\n")
    checks, details = verify(db.get_engine(config=config))
    for c in checks:
        print(f"  {'PASS' if c['passed'] else 'FAIL'}  {c['check']}\n        {c['info']}")
    passed = all(c["passed"] for c in checks)
    print("\nAll checks passed." if passed else "\nSOME CHECKS FAILED.")

    if args.save:
        evidence = {"task": 60, "member": args.member, "checked_at": datetime.now().isoformat(timespec="seconds"),
                    "host": mask_host(config["host"]), "all_passed": passed, "checks": checks, **details}
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(evidence, indent=2, default=str), encoding="utf-8")
        print(f"Evidence saved to {args.save}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
