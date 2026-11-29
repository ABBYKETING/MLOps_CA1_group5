"""Tests for the RDS access check (Task #60).

The unit tests need no database:

    python -m unittest tests.test_verify_rds_access -v

The database test loads a tiny batch with the real ETL pipeline and then runs the
check. Like the ETL database test, it runs only when ETL_TEST_DATABASE names a
SEPARATE practice database (never the team's "spbuy"), with DB_HOST, DB_USER and
DB_PASSWORD set:

    $env:ETL_TEST_DATABASE = "spbuy_practice"
    python -m unittest tests.test_verify_rds_access -v
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

import verify_rds_access as check  # noqa: E402


class MaskHostTests(unittest.TestCase):
    def test_rds_endpoint_keeps_only_the_region_part(self):
        self.assertEqual(check.mask_host("spbuy-db.abc123xyz.us-east-1.rds.amazonaws.com"),
                         "***.us-east-1.rds.amazonaws.com")

    def test_short_hosts_are_fully_hidden(self):
        self.assertEqual(check.mask_host("localhost"), "***")
        self.assertEqual(check.mask_host("10.0.0.5"), "***")


@unittest.skipUnless(os.environ.get("ETL_TEST_DATABASE"),
                     "set ETL_TEST_DATABASE (a separate practice database) to run the database test")
class DatabaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import database as db
        from sqlalchemy import text
        name = os.environ["ETL_TEST_DATABASE"]
        if name == db.DEFAULT_DB_NAME:
            raise unittest.SkipTest("refusing to run tests against the team database 'spbuy'")
        os.environ["DB_NAME"] = name
        db.create_database()
        cls.engine = db.get_engine()
        with cls.engine.begin() as conn:                     # start from empty tables
            for table in ("fraud_labels", "orders", "customers", "rejected_records", "etl_batches"):
                conn.execute(text(f"DROP TABLE IF EXISTS {table}"))
        db.create_tables(cls.engine)

    def test_check_passes_after_an_etl_batch_and_cannot_write(self):
        import etl_pipeline as etl
        from sqlalchemy import text
        from tests.test_etl_pipeline import GOOD_CUSTOMERS, GOOD_LABELS, GOOD_ORDERS, write_batch

        with tempfile.TemporaryDirectory() as folder:
            sources = write_batch(folder, "t60", GOOD_CUSTOMERS, GOOD_ORDERS, GOOD_LABELS)
            etl.run_etl(sources, raw_dir=Path(folder) / "raw", engine=self.engine,
                        summary_dir=Path(folder) / "summary")

        checks, details = check.verify(self.engine)
        self.assertTrue(all(c["passed"] for c in checks), checks)
        self.assertEqual(details["joins"]["labels_joined_to_orders"], len(GOOD_LABELS))
        self.assertEqual(details["labels_by_last_updated_batch"], {"t60": len(GOOD_LABELS)})

        # The same READ ONLY session setting the check uses blocks any change
        with self.engine.connect() as conn:
            conn.execute(text("SET SESSION TRANSACTION READ ONLY"))
            with self.assertRaises(Exception):
                conn.execute(text("UPDATE fraud_labels SET is_fraud = 1 - is_fraud"))


if __name__ == "__main__":
    unittest.main()
