"""Orchestrate the New York City running-weather ETL pipeline with Prefect."""

# Video link: https://www.youtube.com/watch?v=2ZFqgQWqhNE

import os
import re
from datetime import date, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv
from openai import OpenAI
from prefect import flow, task
from prefect.runtime import flow_run
from supabase import Client, create_client

from weather_model import WeatherClassifier

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "weather_classifier.pkl"
ENV_PATHS = [
    BASE_DIR / ".env",
    BASE_DIR.parent / "assignments_10" / ".env",
    BASE_DIR.parent / ".env",
    BASE_DIR.parents[1] / ".env",
]
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = "2023-01-01"
END_DATE = "2023-12-31"
FEATURES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]
FALLBACK_SUMMARY = "Recommendation unavailable."


def load_environment() -> None:
    """Reuse the protected environment files from the earlier assignments."""
    for path in ENV_PATHS:
        if path.is_file():
            load_dotenv(path, override=False)


def get_supabase_client() -> Client:
    load_environment()
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SECRET_KEY")
    if not url or not key:
        raise RuntimeError("Missing SUPABASE_URL or SUPABASE_SECRET_KEY")
    return create_client(url, key)


def upsert_batches(client: Client, table: str, records: list[dict]) -> int:
    """Use the date primary key and manageable batches for repeatable writes."""
    total = 0
    for start in range(0, len(records), 100):
        batch = records[start:start + 100]
        response = (
            client.table(table)
            .upsert(batch, on_conflict="date", default_to_null=False)
            .execute()
        )
        total += len(response.data)
    if total != len(records):
        raise RuntimeError(f"Expected {len(records)} upserted rows, got {total}")
    return total


def read_all(client: Client, table: str, columns: str) -> list[dict]:
    """Page through the table instead of relying on the API's default limit."""
    rows = []
    page_size = 500
    while True:
        response = (
            client.table(table).select(columns, count="exact").order("date")
            .range(len(rows), len(rows) + page_size - 1).execute()
        )
        page = response.data
        rows.extend(page)
        if response.count is not None and len(rows) >= response.count:
            return rows
        if not page:
            if response.count is not None and len(rows) < response.count:
                raise RuntimeError(f"Incomplete paginated read of {table}")
            return rows
        if response.count is None and len(page) < page_size:
            return rows


def recommendation(client: OpenAI, row: dict, label: str, probability: float) -> str:
    """Request a one-sentence recommendation; degrade gracefully on LLM errors."""
    verdict = "good for running" if label == "good" else "not ideal for running"
    prompt = (
        f"Date: {row['date']}\n"
        f"High: {row['temperature_2m_max']} C\n"
        f"Low: {row['temperature_2m_min']} C\n"
        f"Precipitation: {row['precipitation_sum']} mm\n"
        f"Maximum wind: {row['wind_speed_10m_max']} km/h\n"
        f"ML prediction: {verdict}\n"
        f"Probability of good running conditions: {probability:.0%}"
    )
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": (
                    "Write exactly one direct, practical sentence of running "
                    "advice that agrees with the ML prediction and uses only "
                    "the supplied weather facts. No bullets or headings."
                )},
                {"role": "user", "content": prompt},
            ],
            max_tokens=100,
            temperature=0.2,
        )
        text = " ".join((response.choices[0].message.content or "").split())
        if text and len(re.split(r"(?<=[.!?])\s+", text)) == 1:
            return text
        print(f"Invalid LLM summary for {row['date']}; using fallback.")
    except Exception as exc:
        # Print only the exception class: never log credentials or headers.
        print(f"LLM error for {row['date']}: {type(exc).__name__}; using fallback.")
    return FALLBACK_SUMMARY


@task(retries=2, retry_delay_seconds=10)
def extract() -> list[dict]:
    """Fetch and reshape the same NYC daily weather used in Week 9."""
    response = requests.get(
        ARCHIVE_URL,
        params={
            "latitude": 40.7128,
            "longitude": -74.0060,
            "start_date": START_DATE,
            "end_date": END_DATE,
            "daily": ",".join(FEATURES),
            "timezone": "America/New_York",
        },
        timeout=30,
    )
    response.raise_for_status()
    daily = response.json()["daily"]
    dates = daily["time"]
    start = date.fromisoformat(START_DATE)
    end = date.fromisoformat(END_DATE)
    expected = [(start + timedelta(days=i)).isoformat()
                for i in range((end - start).days + 1)]
    if dates != expected:
        raise ValueError("Open-Meteo returned an incomplete or unexpected date range")
    for feature in FEATURES:
        if len(daily[feature]) != len(dates) or any(v is None for v in daily[feature]):
            raise ValueError(f"Incomplete weather column: {feature}")
    records = [
        {"date": day, **{feature: daily[feature][i] for feature in FEATURES}}
        for i, day in enumerate(dates)
    ]
    print(f"Extracted {len(records)} NYC weather records.")
    return records


@task(retries=2, retry_delay_seconds=5)
def load_raw(records: list[dict]) -> None:
    loaded = upsert_batches(get_supabase_client(), "weather_raw", records)
    print(f"Upserted {loaded} rows into weather_raw.")


@task
def transform(raw_records: list[dict]) -> list[dict]:
    """Skip existing dates, then apply the ML classifier and LLM to new dates."""
    client = get_supabase_client()
    enriched_dates = {row["date"] for row in read_all(client, "weather_enriched", "date")}
    pending = [row for row in raw_records if row["date"] not in enriched_dates]
    print(f"Already enriched in requested dates: {len(raw_records) - len(pending)}")
    print(f"Records to process: {len(pending)}")
    if not pending:
        print("No new records need ML or LLM enrichment.")
        return []

    classifier = WeatherClassifier(MODEL_PATH)
    predictions = classifier.predict(pending)
    if len(predictions) != len(pending):
        raise ValueError("Classifier returned the wrong number of predictions")
    load_environment()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY")
    llm = OpenAI(api_key=api_key, timeout=30.0, max_retries=2)
    records = []
    for i, (row, prediction) in enumerate(zip(pending, predictions), start=1):
        records.append({
            "date": row["date"],
            "good_for_running": prediction.label == "good",
            "confidence": round(float(prediction.probability), 4),
            "llm_summary": recommendation(llm, row, prediction.label, prediction.probability),
        })
        if i % 50 == 0 or i == len(pending):
            print(f"Enriched {i}/{len(pending)} records.")
    fallbacks = sum(row["llm_summary"] == FALLBACK_SUMMARY for row in records)
    print(f"Transformation complete: {len(records)} rows, {fallbacks} fallback summaries.")
    return records


@task(retries=2, retry_delay_seconds=5)
def load_enriched(enrichment_records: list[dict]) -> None:
    if not enrichment_records:
        print("No new enrichment records to load.")
        return
    loaded = upsert_batches(get_supabase_client(), "weather_enriched", enrichment_records)
    print(f"Upserted {loaded} rows into weather_enriched.")


@flow(log_prints=True)
def etl_pipeline() -> None:
    print(f"WEEK11_FLOW_ID={flow_run.id}")
    raw_records = extract()
    load_raw(raw_records)
    enrichment_records = transform(raw_records)
    load_enriched(enrichment_records)
    print("ETL pipeline completed successfully!")


if __name__ == "__main__":
    etl_pipeline()
