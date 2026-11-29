# Automated Payment & Order Analytics Flow — Chu

**PBI:** 08 — Automated Business Analytics  
**Task:** #69  
**Related task:** #63 — Payment and Order Pattern Analytics

## 1. Objective

The objective is to automate the three independently developed payment and order pattern analyses from PBI 07 using Prefect and the latest available data from AWS RDS MySQL.

The workflow eliminates the need to manually execute individual analytical queries and generates updated results whenever the flow is executed.

## 2. Analytics Questions

- Q1: Which payment methods have the highest fraud rates, taking transaction volumes into account?
- Q2: Within each payment method, how do fraud rates differ across order-value ranges?
- Q3: How do fraud rates differ between delivery and pickup orders across payment methods?

## 3. Workflow Architecture

The workflow consists of four Prefect tasks:

| Task | Responsibility |
|---|---|
| Retrieve Latest RDS Data | Retrieve fresh order/label aggregates and verify their customer links in AWS RDS. |
| Execute Payment and Order Analytics | Execute all three existing PBI 07 analyses. |
| Generate Reports and Visualisations | Generate updated CSV tables, charts and investigation findings. |
| Log Analytical Results | Display analytical results and findings through Prefect logs. |

## 4. Code Reusability

The workflow reuses the existing functions from `src/analytics_payment_order_chu.py`:

- `load_counts()`
- `analyse()`
- `save_outputs()`

This maintains consistency between the individual analytics implementation and the automated workflow while avoiding duplicated analytical logic.

The existing queries aggregate labelled orders using the `orders` and
`fraud_labels` tables. The retrieval task also reads the current `customers`
relationship and verifies that every labelled order has a matching customer.
Both joins use `country_code` plus the relevant identifier. A customer with the
same ID in another country cannot satisfy a missing link.

Customer snapshot attributes are not needed for these three payment/order
questions. The flow reads aggregate customer-link counts rather than downloading
unnecessary customer attributes or changing the original analysis. All database
queries are read-only. If the counts disagree, the flow stops before analysis.

## 5. Prefect Setup

Activate the project virtual environment and ensure Prefect 3 is installed using the team's agreed dependency version.

Start the local Prefect server:

```powershell
.venv\Scripts\prefect.exe server start
```

Configure the Prefect API in a separate terminal:

```powershell
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
```

Keep the server terminal open. Set the API URL and the existing database
environment variables in the terminal used to execute the flow. The API URL
above applies to that terminal session.

Access the dashboard at:

http://127.0.0.1:4200

## 6. Workflow Execution

Ensure the existing AWS RDS database environment variables are configured.

Execute the complete flow from the repository root:

```powershell
.venv\Scripts\python.exe flows/payment_order_flow_chu.py
```

To choose a different parent output folder:

```powershell
.venv\Scripts\python.exe flows/payment_order_flow_chu.py --output-dir outputs/task69_chu
```

All analytical tasks are executed automatically without manually running each query.

## 7. Generated Outputs

Each execution creates a unique output directory under `outputs/prefect_analytics_chu/`.

Generated outputs include:

- Payment method fraud rate tables.
- Payment and order-value tables.
- Delivery and pickup comparison tables.
- Country-level analytical breakdowns.
- Three analytical visualisations.
- Investigation findings in `summary.md`.
- Execution information in `metadata.json`.

## 8. Reliability and Error Handling

The RDS retrieval task supports two retries with a five-second delay.

Task caching is disabled to ensure that each execution retrieves fresh data and generates updated analytical results.

If data retrieval fails, subsequent analytical tasks are not executed. Database connection details are excluded from the reported retrieval error.

The task owns and disposes its database engine, including when retrieval or the
customer-link check fails. The reported error identifies the exception type
without including its potentially sensitive database message.

Failures during analysis or report generation prevent result publication.
`metadata.json` with `status=completed` is written only after all four tasks
succeed. An unsuccessful run can leave an empty folder or partial reports;
these are not completion evidence. The Prefect flow state and failed task logs
identify unsuccessful executions.

## 9. Testing

Run the automated tests using:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_payment_order_flow_chu.py tests/test_analytics_payment_order_chu.py -q
```

The tests verify:

- Successful workflow execution using synthetic data.
- Generation of analytical tables and visualisations.
- Fresh data retrieval on repeated executions.
- Unique output directories.
- Metadata generation.
- Failure propagation.
- Customer joins with identical IDs in different countries, including rejection of a missing correct-country customer.
- Three retrieval attempts when two retries are configured, without logging the original database error details.
- Q1, Q2 and Q3 result tables and investigation findings appearing in the Prefect logs.
- Analysis/reporting failures blocking publication and publication failures preventing a completed metadata record.

The flow tests start an isolated local Prefect test server. Order aggregates are
synthetic, and the customer-link SQL runs against a temporary SQLite database.
The separate analytics tests exercise the order/label SQL against SQLite too.
These tests do not connect to or modify the shared AWS RDS database, and they do
not replace a live RDS run or Prefect UI evidence.

**Local verification, 29 November 2026:** the combined command passed **17 tests**
(nine flow tests and eight analytics tests) with Prefect 3.9.5. The flow tests
executed the real Prefect task orchestration against the temporary test server;
RDS access was substituted with synthetic aggregates and a local SQLite
customer-link database. No live RDS execution or UI screenshots were collected
during this verification.

## 10. Live Verification and Evidence

Live verification completed on **29 November 2026**. The reviewed
[evidence folder](evidence/task69_chu/README.md) contains:

- Local Prefect dashboard.
- Completed flow execution.
- Completed individual Prefect tasks.
- RDS retrieval logs.
- Q1, Q2 and Q3 analytical results.
- Generated visualisations.
- Automated test results.
- Execution duration.
- Repeated execution; if an authorised database update is available, compare refreshed counts and results.

In the Prefect UI, open **Runs**, select `chu-payment-order-analytics`, then
inspect its completed tasks and **Logs**. The logs contain the Q1/Q2/Q3 tables,
investigation findings, customer-link count, data retrieval timestamp and local
report folder. Open that folder for the three PNG charts and full CSV tables.

Successive runs always have different run IDs and output directories. Their
analytical values can legitimately be identical when the underlying RDS records
have not changed; identical rates alone do not indicate cached results.

| Live execution | Prefect run | Flow duration | Task states |
|---|---|---:|---|
| First | `miraculous-swift` (`1a8ed643-09f1-4806-87bd-6ef620837412`) | 36.77 s | 4/4 Completed |
| Second | `peridot-goldfish` (`9804e631-9426-4b67-9e34-2f373a4f48d2`) | 35.25 s | 4/4 Completed |

Both runs read **949,969 labelled orders**, including **104,433 fraud labels**
(10.99%), and verified all 949,969 customer links. Neither run changed RDS
records. All three main analytical tables reconciled to the same order and
fraud counts; each run produced eight CSV tables, three figures, a summary
and completed metadata. Results and investigation findings were read back from
the local Prefect API and inspected in the UI.

The two run IDs, Prefect flow IDs, retrieval timestamps and output folders are
distinct. The Q1 values are identical because this check did not introduce a
database update. Changing-input refresh behaviour is verified by the separate
synthetic-data test, rather than by modifying the shared database.

| Task #69 criterion | Verification |
|---|---|
| Retrieve current customer, order and label data | Live order/label aggregation plus composite-key customer-link check; counts and retrieval timestamps logged |
| Integrate the three PBI 07 queries | Q1, Q2 and Q3 execute through the existing analysis module |
| Execute analytics automatically in a Prefect flow | Two actual flow runs; all four tasks Completed |
| Refresh results and figures | Eight tables and three PNGs generated independently in each run |
| Make results accessible | Q1/Q2/Q3 tables and findings in saved Prefect logs; CSV/PNG/summary files |
| Verify execution without running queries individually | Each flow call invoked retrieval, analysis, reporting and publication in order |
| Document implementation and execution evidence | This guide, recorded verification, source hashes, API logs and four reviewed UI screenshots |

## 11. Conclusion

The Prefect workflow integrates the existing payment and order analytics into a
reusable automated process. Seventeen local tests verify calculation, refresh
and failure behaviour, and two read-only live RDS executions verify the complete
workflow with local Prefect UI evidence. The code and evidence satisfy the
Task #69 criteria; the saved material can be used in the individual A2 submission.
