# AWS RDS Data Access for Business Analytics (Task #60)

All four team members read the latest customer, order and fraud label data straight from the team's AWS RDS MySQL database (`spbuy`), using connection settings from environment variables. This page lists the connection requirements, how to verify access, and the evidence for each acceptance criterion of #60. It contains no credentials.

## 1. What the database holds

The PBI 4 ETL pipeline (`src/etl_pipeline.py`, PR #110) cleans every batch with the team's rules and loads it into these tables (schema: `sql/schema.sql`):

| Table | One row per | Key |
| --- | --- | --- |
| `customers` | customer (latest record) | `(country_code, customer_id)` |
| `orders` | order (latest record) | `(country_code, order_id)` |
| `fraud_labels` | labelled order; links the order to its customer | `(country_code, order_id)` |
| `etl_batches` | ETL run, with status and row counts | `batch_name` |
| `rejected_records` | row rejected by the ETL, with the reason | `rejected_id` |

IDs are only unique within a country (team Assumption 11), so every join uses `country_code` together with `order_id` or `customer_id`. The orders file has no `customer_id`; `fraud_labels` connects an order to its customer.

## 2. Connection requirements

Connection settings are read from environment variables by `src/database.py` (`get_engine()`), never from code. The variables are listed in the project's `.env.example` and in `docs/resource_configuration.md` (#58).

| Variable | Value | Notes |
| --- | --- | --- |
| `DB_HOST` | RDS endpoint | Ask the database owner (Emi) privately |
| `DB_PORT` | `3306` | Optional; 3306 is the default |
| `DB_USER` | Database account | Ask the database owner privately |
| `DB_PASSWORD` | Account password | Ask the database owner privately; never commit it, post it in a group chat or show it in a screenshot |
| `DB_NAME` | `spbuy` | Optional; `spbuy` is the default |

In PowerShell, set them in the same terminal that runs the analytics:

```powershell
$env:DB_HOST = "<RDS endpoint>"
$env:DB_USER = "<username>"
$env:DB_PASSWORD = "<password>"
$env:DB_NAME = "spbuy"
```

Before connecting:

- **The database must be running.** `spbuy-db` lives in the database owner's AWS Academy Learner Lab; ask the owner to start it.
- **Network access.** The RDS security group allows MySQL connections (port 3306) from any IP address, so no per-member IP rule is needed. Access is protected by the account and password.
- **Analytics only read.** Business analytics run `SELECT` queries only and must never modify the team tables.

## 3. How to verify access

Each member runs one read-only check from the repository root:

```powershell
python src/verify_rds_access.py --member <your name> --save docs/evidence/task60/<your name>.json
```

The script sets its session to `READ ONLY`, so it cannot change any data. It checks that:

1. the connection works with the environment variables;
2. `customers`, `orders` and `fraud_labels` exist and hold data;
3. every fraud label joins to its order on `(country_code, order_id)`;
4. every fraud label joins to its customer on `(country_code, customer_id)`;
5. a joined analytics query works (fraud rate per country);
6. the latest ETL batch is in RDS and every batch completed.

It prints PASS or FAIL for each check and saves the result as JSON evidence, with the host masked and no username or password. Tests: `tests/test_verify_rds_access.py`.

## 4. Joining the tables

Every analytics module uses the same join (also used by `database.load_training_data()`, #50):

```sql
SELECT ...
FROM fraud_labels l
JOIN orders o    ON o.country_code = l.country_code AND o.order_id = l.order_id
JOIN customers c ON c.country_code = l.country_code AND c.customer_id = l.customer_id
```

The ETL only stores a label when its order and customer exist, so this join keeps every labelled order (the check in section 3 confirms it).

## 5. Current data, not local CSV copies

- Analytics read RDS at run time through `database.get_engine()`; no module reads the CSV files.
- When the ETL loads a new batch, existing customers, orders and labels are updated and new ones inserted ("latest wins", PO answers Q4 and Q5), so the next analytics run sees the new data automatically.
- `etl_batches` records each batch and every row stores `last_updated_batch`, so each run can show which batches it read. Example: after the base data (949,872 labels) the `test` batch added 97 labels, and the analytics runs on 28 and 29 November read 949,969 labelled orders, which includes them.

## 6. Evidence per member

| Member | Evidence that they read RDS independently | Verification file |
| --- | --- | --- |
| Emi | Loaded the base and test data with the ETL (PR #110); integrity check passed on RDS; new customer risk analytics and Prefect flow (PR #121) read 949,969 labelled orders from RDS in 53 s on 28 Nov | `docs/evidence/task60/emi.json` |
| Chu | Payment and order analytics: "Live RDS execution - 29 November 2026", 949,969 labelled orders (`docs/payment_order_analytics_chu.md`, PRs #129 and #131); automated retraining read RDS in the Task #53 verification (`docs/evidence/task53/`) | `docs/evidence/task60/chu.json` |
| Yue Liang | Geo and account analytics and Prefect flow read RDS through `database.get_engine()` (PR #125, 28 Nov) | `docs/evidence/task60/yueliang.json` |
| Abby | Connected to the same RDS instance with a dedicated account and TLS for the RDS-backed MLflow test (`docs/mlflow_architecture_reliability.md`, PBI 6); business analytics in #61 | `docs/evidence/task60/abby.json` |

A verification file is added when that member runs the command in section 3.

## 7. Acceptance criteria

| #60 acceptance criterion | Where it is met |
| --- | --- |
| RDS contains the required customer, order and fraud label data | Sections 1 and 3 (checks 2 and 6); `src/check_data_integrity.py` |
| Python connections use environment variables or configuration files | Section 2; `src/database.py`, `.env.example` |
| All four members can independently connect | Section 6 |
| Tables can be queried and joined using `customer_id` and `order_id` | Sections 3 (checks 3 to 5) and 4 |
| Newly loaded data is retrieved without outdated local CSV copies | Section 5; check 6 |
| Connection requirements documented without exposing credentials | This page; evidence files mask the host and contain no credentials |

## 8. Limitations

- The database only runs while the owner's Learner Lab session and `spbuy-db` are started, including on demo day.
- Because the security group accepts any IP address, the password is the only protection; it must stay private.
- Business analytics use the shared admin database account. A separate read-only account would be safer, but was not set up.
- Reading all ~950,000 rows across regions is slow (several minutes), so analytics should let MySQL do the counting and return summary rows, as the team's analytics modules do.
