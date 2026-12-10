-- Week 11: Cloud ETL SQL Summary Report

-- Query 1: Raw table summary
SELECT
    COUNT(*) AS total_raw_records,
    MAX(loaded_at) AS most_recent_loaded_at
FROM weather_raw;

-- RAW_RESULT_BEGIN
-- Result (Supabase SQL Editor):
-- total_raw_records | most_recent_loaded_at
-- 366 | 2026-11-28 16:43:48.458747+00
-- RAW_RESULT_END

-- Query 2: Enriched table summary
SELECT
    COUNT(*) AS total_enriched_records,
    MAX(enriched_at) AS most_recent_enriched_at,
    ROUND(
        100.0 * (SELECT COUNT(*) FROM weather_enriched WHERE good_for_running = true)
        / NULLIF(COUNT(*), 0),
        1
    ) AS percentage_good_for_running
FROM weather_enriched;

-- ENRICHED_RESULT_BEGIN
-- Result (Supabase SQL Editor):
-- total_enriched_records | most_recent_enriched_at | percentage_good_for_running
-- 366 | 2026-12-09 03:46:22.162288+00 | 42.6
-- ENRICHED_RESULT_END

-- REFLECTION_BEGIN
-- Prefect flow start (UTC): 2026-12-10 11:43:16.550602+00:00
-- Prefect flow end (UTC): 2026-12-10 11:43:18.971107+00:00
-- MAX(loaded_at) predates this flow, consistent with existing rows retaining their insertion timestamp.
-- MAX(enriched_at) predates this flow, consistent with existing rows retaining their insertion timestamp.
-- DEFAULT now() applies on insert; ordinary upserts do not automatically refresh old timestamps.
-- The transform skipped 365 existing dates and processed 0 new dates.
-- Good-day percentage: 42.6%.
-- Yes, 42.6% seems reasonable for New York City because cold winters, hot summers, rain, and wind can limit favorable running conditions throughout the year.
-- REFLECTION_END
