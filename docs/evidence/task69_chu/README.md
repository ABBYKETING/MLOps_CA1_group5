# Task 69 - live Prefect execution evidence (Chu)

Verified on **29 November 2026**, against the team's live AWS RDS MySQL database
and the local Prefect server. The flow used read-only database queries; no ETL
load or database update was performed.

| Execution | Prefect name | Prefect flow run ID | Flow duration | Tasks |
|---|---|---|---|---|
| 1 | miraculous-swift | 1a8ed643-09f1-4806-87bd-6ef620837412 | 36.77 s | 4/4 Completed |
| 2 | peridot-goldfish | 9804e631-9426-4b67-9e34-2f373a4f48d2 | 35.25 s | 4/4 Completed |

Both executions independently retrieved **949,969 labelled orders**, including
**104,433 fraud labels (10.99%)**, and verified customer links for all 949,969
labelled orders. There were no missing customer links and 24 unlabelled orders
outside the fraud-rate denominator. The order dates span 12 November 2022 to
11 May 2023.

Each execution generated eight CSV tables, three PNG figures, a summary and
completed metadata. The query tables and findings were also verified in the
Prefect API logs. Run IDs, Prefect flow IDs, retrieval timestamps and output
folders differ between the two executions. Q1 values match across runs; no
data update was introduced between these read-only executions. Refreshed values
after changed data are covered separately by synthetic-data tests.

## Files

- `verification.json`: both executions, source hashes, dependency versions,
  retrieval metadata, task states and verification checks.
- `run_1_prefect_logs.txt` and `run_2_prefect_logs.txt`: query results and findings
  retrieved from the actual local Prefect API after log delivery completed.
- `01_completed_flow.png`: first completed live flow with retrieval logs.
- `02_completed_tasks.png`: all four completed Prefect tasks.
- `03_investigation_logs.png`: the investigation-summary log entry from the UI.
- `04_repeated_completed_flow.png`: second completed live execution.
- `ui_verification.json`: UI capture provenance.
- `q*.csv`, three question PNGs, `summary.md` and `metadata.json`: outputs from
  the second live execution. The first run's complete exports remain under its
  output directory recorded in `verification.json`.

## Local automated tests

The recorded local command was:

    .venv\Scripts\python.exe -m pytest tests/test_payment_order_flow_chu.py tests/test_analytics_payment_order_chu.py -q

Recorded result: **17 passed, 384 warnings in 33.52 seconds** (nine flow cases
and eight analytics cases). These tests use an isolated Prefect test server,
synthetic order aggregates and SQLite; they are separate from the live RDS
checks above. They verify refresh behaviour, composite customer links, retry
handling, result logging, report exports and failures blocking later stages.

## Submission use

For individual template A2, include the flow source, task sequence, completed
flow/task screenshots, query-result logs, charts and measured execution times.
The screenshots and logs are local evidence; localhost links refer to this
laptop and are not publicly hosted reports. Optional AWS Prefect deployment
is outside this verification.
