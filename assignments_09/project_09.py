"""Extract 2023 New York City weather and load it into Supabase."""

# Video link: https://www.youtube.com/watch?v=YtiGLBGJjds

import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from supabase import Client, create_client


LOCAL_ENV_PATH = Path(__file__).with_name(".env")
SHARED_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
ENV_PATH = LOCAL_ENV_PATH if LOCAL_ENV_PATH.exists() else SHARED_ENV_PATH
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = "2023-01-01"
END_DATE = "2023-12-31"
DAILY_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]


def get_client() -> Client:
    """Return a Supabase client using credentials from the protected .env file."""
    load_dotenv(ENV_PATH)
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY") or os.getenv("SUPABASE_PUBLISHABLE_KEY")
    if not url or not key:
        raise RuntimeError(
            "Missing SUPABASE_URL or SUPABASE_KEY/SUPABASE_PUBLISHABLE_KEY in .env"
        )
    return create_client(url, key)


# --- Step 1: Extract ---
def extract_weather() -> dict:
    """Fetch a full year of daily New York City weather from Open-Meteo."""
    params = {
        "latitude": 40.7128,
        "longitude": -74.0060,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": "America/New_York",
    }
    response = requests.get(ARCHIVE_URL, params=params, timeout=30)
    response.raise_for_status()
    payload = response.json()
    daily = payload.get("daily", {})
    print(
        "Extracted response:",
        {
            "timezone": payload.get("timezone"),
            "date_count": len(daily.get("time", [])),
            "daily_fields": list(daily),
        },
    )
    return payload


# --- Step 2: Transform ---
def transform_weather(payload: dict) -> list[dict]:
    """Convert Open-Meteo's columnar daily data into row dictionaries."""
    daily = payload["daily"]
    dates = daily["time"]
    expected_length = len(dates)
    for variable in DAILY_VARIABLES:
        if len(daily[variable]) != expected_length:
            raise ValueError(f"Open-Meteo returned an incomplete {variable} column")

    records = []
    for index, day in enumerate(dates):
        record = {"date": day}
        for variable in DAILY_VARIABLES:
            record[variable] = daily[variable][index]
        records.append(record)

    print("First transformed record:", records[0])
    print("Last transformed record:", records[-1])
    print(f"Expected 365 records for 2023 and received {len(records)}.")
    return records


# A normal full year has 365 records. This run received all 365 dates from
# 2023-01-01 through 2023-12-31. A leap year has 366, while missing source
# observations or an API date-boundary difference could produce another count.


# --- Step 3: Load ---
def load_weather(supabase: Client, records: list[dict]) -> int:
    """Upsert weather records in manageable batches using date as the key."""
    loaded = 0
    for start in range(0, len(records), 100):
        batch = records[start : start + 100]
        response = (
            supabase.table("weather_raw")
            .upsert(batch, on_conflict="date")
            .execute()
        )
        loaded += len(response.data)
    print(f"Upserted {loaded} weather rows.")
    return loaded


# The first and second live runs both finished with 366 total rows: 365 dates from
# 2023 plus the warmup test row dated 2026-11-28. The unchanged second-run count
# proves that the date-keyed upsert is idempotent instead of appending duplicates.


# --- Step 4: Verify ---
def verify_weather(supabase: Client) -> dict:
    """Print the total count, date range, and July 4 record."""
    count_response = (
        supabase.table("weather_raw")
        .select("date", count="exact")
        .execute()
    )
    earliest_response = (
        supabase.table("weather_raw")
        .select("date")
        .order("date")
        .limit(1)
        .execute()
    )
    latest_response = (
        supabase.table("weather_raw")
        .select("date")
        .order("date", desc=True)
        .limit(1)
        .execute()
    )
    july_fourth_response = (
        supabase.table("weather_raw")
        .select("*")
        .eq("date", "2023-07-04")
        .limit(1)
        .execute()
    )
    result = {
        "total_rows": count_response.count,
        "earliest_date": earliest_response.data[0]["date"],
        "latest_date": latest_response.data[0]["date"],
        "july_4_record": july_fourth_response.data[0]
        if july_fourth_response.data
        else None,
    }
    print("Verification:", result)
    return result


def main() -> None:
    """Run the complete Extract + Load pipeline."""
    supabase = get_client()
    payload = extract_weather()
    records = transform_weather(payload)
    load_weather(supabase, records)
    verify_weather(supabase)


if __name__ == "__main__":
    main()
