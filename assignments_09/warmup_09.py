"""Week 9 warmup: Supabase connection, CRUD, and idempotency."""

import os
from datetime import date, timedelta
from pathlib import Path

from dotenv import load_dotenv
from supabase import Client, create_client


LOCAL_ENV_PATH = Path(__file__).with_name(".env")
SHARED_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
ENV_PATH = LOCAL_ENV_PATH if LOCAL_ENV_PATH.exists() else SHARED_ENV_PATH


# --- Supabase Connection ---
# Q1
# supabase-py needs the project URL and an API key. Both are available in the
# Supabase dashboard under Project Settings and API Keys. They belong in an
# ignored .env file rather than source code because committed credentials can be
# copied and abused by anyone who can read the repository.


# Q2
def get_client() -> Client:
    """Load Supabase credentials and return an authenticated client."""
    load_dotenv(ENV_PATH)
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY") or os.getenv("SUPABASE_PUBLISHABLE_KEY")
    if not url or not key:
        raise RuntimeError(
            "Missing SUPABASE_URL or SUPABASE_KEY/SUPABASE_PUBLISHABLE_KEY in .env"
        )
    return create_client(url, key)


# Q3
# Row Level Security controls which rows each database role or user may read and
# change. It is disabled here so the course scripts can focus on the data pipeline
# without first building authentication policies. I would keep RLS enabled for a
# real multi-user application so one user could not read or edit another user's data.


# --- supabase-py CRUD ---
# Q1
def insert_test_record(supabase: Client) -> dict:
    """Insert one plausible weather record for today's date."""
    record = {
        "date": date.today().isoformat(),
        "temperature_2m_max": 18.5,
        "temperature_2m_min": 9.2,
        "precipitation_sum": 0.4,
        "wind_speed_10m_max": 21.0,
    }
    response = supabase.table("weather_raw").insert(record).execute()
    return response.data[0]


# Running insert_test_record twice on the same date causes a primary-key conflict.
# Replacing insert with upsert(..., on_conflict="date") makes it safe to repeat.


# Q2
def get_records_by_date_range(
    supabase: Client, start: str, end: str
) -> list[dict]:
    """Return weather rows whose dates fall within an inclusive range."""
    response = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", start)
        .lte("date", end)
        .order("date")
        .execute()
    )
    return response.data


# Q3
# insert creates a new row and fails if its primary key already exists. I would use
# it for a genuinely new account or event. upsert inserts a missing row but updates
# an existing row with the same conflict key. It fits daily weather loads because a
# corrected forecast for an existing date should replace that date instead of making
# a duplicate.
def safe_upsert(supabase: Client, records: list[dict]) -> None:
    """Idempotently insert or update weather records by date."""
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )
    print(f"Safe upsert affected {len(response.data)} row(s).")


# --- Idempotency ---
# Q1
# Idempotency lets a pipeline retry after a failure without duplicating data or
# changing an already-correct result. For example, a non-idempotent load might write
# six months of rows, crash, and then append those six months again when restarted.
# An upsert keyed by date safely replaces those rows and continues toward one row per
# day.


def main() -> None:
    """Run the Week 9 warmup checks against the live course table."""
    supabase = get_client()
    today = date.today()
    existing = get_records_by_date_range(
        supabase, today.isoformat(), today.isoformat()
    )
    if existing:
        test_record = existing[0]
        print("CRUD Q1: today's test record already exists; duplicate insert skipped.")
    else:
        test_record = insert_test_record(supabase)
        print("CRUD Q1 inserted:", test_record)

    start = (today - timedelta(days=1)).isoformat()
    end = (today + timedelta(days=1)).isoformat()
    records = get_records_by_date_range(supabase, start, end)
    print("CRUD Q2 date-range records:", records)

    safe_upsert(supabase, [test_record])


if __name__ == "__main__":
    main()
