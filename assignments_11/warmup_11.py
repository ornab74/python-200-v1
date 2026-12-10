"""Week 11: Prefect orchestration and production patterns."""

from prefect import get_run_logger, task


# --- Prefect Question 1 ---
# A task is one unit of work that Prefect can track, log, and retry.
# A flow coordinates tasks and controls the overall workflow. I would leave
# a pure Celsius-to-Fahrenheit helper as an ordinary function because its
# in-memory calculation does not need separate orchestration or retries.

# --- Prefect Question 2 ---
# Decorator line (commented because a decorator needs a function below it):
# @task(retries=3, retry_delay_seconds=30)

# --- Prefect Question 3 ---
# I would open the failed flow run in the Prefect UI, select the transform
# task run, and inspect its logs and state details. The exception type, error
# message, traceback, and logs before the failure would help locate the bug.

# --- Production Question 1 ---
# raise_for_status() raises an HTTPError for a 4xx or 5xx response. A 500
# therefore fails the task, allowing configured retries; if they are exhausted,
# the sequential flow stops and downstream tasks do not run. Printing an error
# alone does not raise an exception, so Prefect may mark the task completed and
# downstream tasks may receive invalid or missing data.

# --- Production Question 2 ---
# Upsert with on_conflict="date" updates an existing date instead of inserting
# another row. Rerunning after a transform failure will not duplicate the raw
# records. A plain insert would violate the date primary key and could cause
# a duplicate-key error, preventing the rerun from progressing.

# --- Production Question 3 ---
@task
def log_enrichment(enrichment_records: list):
    get_run_logger().info(f"Upserted {len(enrichment_records)} enrichment records.")


# --- Production Question 4 ---
# The incremental check skips dates already enriched, so rerunning the flow
# does not repeat ML predictions or paid LLM requests for the same dates.
# Reprocessing all 365 rows would increase API cost and execution time, and
# new LLM responses might overwrite existing recommendations with different
# wording. The date-keyed upsert prevents duplicate rows, while the check
# avoids unnecessary processing and protects existing enrichment results.
