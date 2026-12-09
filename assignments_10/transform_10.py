"""Prefect-orchestrated ML and LLM enrichment for weather records."""

# Video link: https://www.youtube.com/watch?v=gdyERok3swE

import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from prefect import flow, task
from supabase import Client, create_client

from weather_model import WeatherClassifier


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "weather_classifier.pkl"
ENV_PATHS = [
    BASE_DIR / ".env",
    BASE_DIR.parent / ".env",
    BASE_DIR.parents[1] / ".env",
]
FALLBACK_SUMMARY = "Recommendation unavailable."
SYSTEM_PROMPT = (
    "You write one-sentence recommendations for a daily running weather app. "
    "Use the supplied weather, ML prediction, and confidence. "
    "Write exactly one direct, practical sentence that agrees with the prediction. "
    "Do not use bullets, headings, or phrases such as 'Based on the data'."
)


def load_environment() -> None:
    """Load the first available assignment, repository, and shared env files."""
    for path in ENV_PATHS:
        if path.exists():
            load_dotenv(path, override=False)


def get_supabase_client() -> Client:
    """Create a Supabase client from protected environment variables."""
    load_environment()
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SECRET_KEY")
    if not url or not key:
        raise RuntimeError(
            "Missing SUPABASE_URL or SUPABASE_SECRET_KEY"
        )
    return create_client(url, key)


def get_openai_client() -> OpenAI:
    """Create an OpenAI client without exposing its API key."""
    load_environment()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY")
    return OpenAI(api_key=api_key)


def make_user_message(
    row: dict, good_for_running: bool, confidence: float
) -> str:
    """Format one day's weather and ML result for the LLM."""
    prediction = "good for running" if good_for_running else "not ideal for running"
    return (
        f"Date: {row['date']}\n"
        f"High: {row['temperature_2m_max']} C\n"
        f"Low: {row['temperature_2m_min']} C\n"
        f"Precipitation: {row['precipitation_sum']} mm\n"
        f"Maximum wind: {row['wind_speed_10m_max']} km/h\n"
        f"ML prediction: {prediction}\n"
        f"Confidence that conditions are good: {confidence:.0%}"
    )


def validate_summary(value: str | None) -> str | None:
    """Return a clean one-sentence summary, or None if validation fails."""
    if not value:
        return None
    text = " ".join(value.strip().split())
    if not text or "\n" in value.strip():
        return None
    sentences = [part for part in re.split(r"(?<=[.!?])\s+", text) if part]
    if len(sentences) != 1:
        return None
    return text


# --- Step 1: Incremental Read ---
@task
def read_records() -> list[dict]:
    """Return raw records whose dates are not already enriched."""
    supabase = get_supabase_client()
    raw_rows = supabase.table("weather_raw").select("*").order("date").execute().data
    enriched_rows = (
        supabase.table("weather_enriched").select("date").execute().data
    )
    enriched_dates = {row["date"] for row in enriched_rows}
    pending = [row for row in raw_rows if row["date"] not in enriched_dates]
    print(f"Raw records: {len(raw_rows)}")
    print(f"Already enriched: {len(enriched_rows)}")
    print(f"Processing this run: {len(pending)}")
    return pending


# --- Step 2: ML Transform ---
@task
def classify_records(raw_records: list[dict]) -> list[dict]:
    """Run the saved classifier and build partial enrichment records."""
    if not raw_records:
        print("No records need ML classification.")
        return []
    classifier = WeatherClassifier(MODEL_PATH)
    predictions = classifier.predict(raw_records)
    records = [
        {
            "date": row["date"],
            "good_for_running": prediction.label == "good",
            "confidence": round(prediction.probability, 4),
        }
        for row, prediction in zip(raw_records, predictions)
    ]
    good_count = sum(record["good_for_running"] for record in records)
    confidence_values = [record["confidence"] for record in records]
    print(f"ML good days: {good_count} / {len(records)}")
    print(
        "ML confidence range: "
        f"{min(confidence_values):.4f} to {max(confidence_values):.4f}"
    )
    return records


# --- Step 3: LLM Transform ---
@task
def enrich_records(
    enrichment_records: list[dict], raw_records: list[dict]
) -> list[dict]:
    """Add one validated LLM recommendation to every enrichment record."""
    if not enrichment_records:
        print("No records need LLM enrichment.")
        return []
    client = get_openai_client()
    raw_by_date = {row["date"]: row for row in raw_records}
    total = len(enrichment_records)
    for index, record in enumerate(enrichment_records, start=1):
        raw_row = raw_by_date[record["date"]]
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": make_user_message(
                            raw_row,
                            record["good_for_running"],
                            record["confidence"],
                        ),
                    },
                ],
                max_tokens=100,
                temperature=0.2,
            )
            raw_summary = response.choices[0].message.content
            record["llm_summary"] = (
                validate_summary(raw_summary) or FALLBACK_SUMMARY
            )
        except Exception as error:
            print(f"LLM error on {record['date']}: {error}")
            record["llm_summary"] = FALLBACK_SUMMARY
        if index % 50 == 0 or index == total:
            print(f"LLM progress: {index} / {total}")
    return enrichment_records


# --- Step 4: Load ---
@task
def load_records(enrichment_records: list[dict]) -> int:
    """Upsert completed enrichment records in batches."""
    if not enrichment_records:
        print("No enrichment records need loading.")
        return 0
    supabase = get_supabase_client()
    loaded = 0
    for start in range(0, len(enrichment_records), 100):
        batch = enrichment_records[start : start + 100]
        response = (
            supabase.table("weather_enriched")
            .upsert(batch, on_conflict="date")
            .execute()
        )
        loaded += len(response.data)
    print(f"Upserted {loaded} rows into weather_enriched.")
    return loaded


# --- Step 5: Verify ---
def verify_results() -> dict:
    """Print the total, five samples, and the good-for-running count."""
    supabase = get_supabase_client()
    total_response = (
        supabase.table("weather_enriched")
        .select("date", count="exact")
        .execute()
    )
    samples = (
        supabase.table("weather_enriched")
        .select("date,good_for_running,confidence,llm_summary")
        .order("date")
        .limit(5)
        .execute()
        .data
    )
    good_response = (
        supabase.table("weather_enriched")
        .select("date", count="exact")
        .eq("good_for_running", True)
        .execute()
    )
    result = {
        "total_rows": total_response.count,
        "good_days": good_response.count,
        "samples": samples,
    }
    print(f"Enriched total: {result['total_rows']}")
    print(f"Good-for-running days: {result['good_days']}")
    print("Five sample rows:")
    for row in samples:
        print(row)
    return result


# Summary review:
# January 2, 2023 was a good example. The LLM described the day as
# excellent for running with mild temperatures and minimal wind.
# The maximum temperature was 12.9 C, the minimum was 4.5 C,
# precipitation was 0.6 mm, and maximum wind speed was 9.0 km/h.
# The recommendation accurately reflects the weather measurements
# and agrees with the classifier's True prediction.
#
# January 15, 2023 was a weaker example. The LLM described the day
# as excellent for running with clear conditions and no precipitation.
# Although precipitation was 0.0 mm, the maximum temperature was
# only 5.2 C, the minimum was -1.7 C, and maximum wind speed was
# 33.8 km/h. The recommendation overlooked the cold and strong wind.
# Zero precipitation also does not necessarily mean clear skies.
# The classifier predicted True with a probability of 1.0.
# The LLM may have relied too heavily on that prediction and the
# absence of precipitation instead of considering all four features.
# A more specific prompt requiring consideration of temperature,
# precipitation, and wind could produce a more balanced recommendation.
# The LLM did not override the classifier's prediction.


# --- Step 7: Prefect Flow ---
@flow(log_prints=True)
def double_transform_flow() -> dict:
    """Run the four tracked stages and print verification output."""
    raw_records = read_records()
    classified = classify_records(raw_records)
    enriched = enrich_records(classified, raw_records)
    loaded = load_records(enriched)
    verification = verify_results()
    print(f"Flow loaded {loaded} new records.")
    return verification


# --- Step 8: Reflection ---
# The classifier was trained on Charlotte weather, while the Week 9 records describe
# New York City. I expect the predictions to be less reliable because the cities have
# different seasonal patterns and the new inputs may not match the training
# distribution. The LLM cannot override the classifier because the boolean prediction
# is calculated and stored before the recommendation is generated. It is purely
# additive, which preserves a clear source of truth but also means a wrong ML result
# can be expressed persuasively in natural language. At 50,000 records, sequential LLM
# latency would be my first concern, with API cost and rate limits close behind. I would
# retain incremental processing, use bounded concurrency or the Batch API, checkpoint
# completed batches, monitor fallbacks, and estimate spending before the full run.


if __name__ == "__main__":
    double_transform_flow()
