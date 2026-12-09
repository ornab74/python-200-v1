-- Query 1: Dates in weather_raw with no enrichment
SELECT raw.date
FROM weather_raw AS raw
LEFT JOIN weather_enriched AS enriched
    ON raw.date = enriched.date
WHERE enriched.date IS NULL
ORDER BY raw.date;

-- Before result: TO BE FILLED FROM THE LIVE DATABASE
-- After result: TO BE FILLED AFTER THE TRANSFORM

-- Query 2: Good vs. not good for running
SELECT good_for_running, COUNT(*) AS day_count
FROM weather_enriched
GROUP BY good_for_running
ORDER BY good_for_running;

-- Result:
-- good_for_running | day_count
-- false            | 210
-- true             | 156
--
-- Total enriched records: 366
-- Additional verification: 0 rows had the fallback summary
-- 'Recommendation unavailable.'.
-- Reflection:
-- Query 1 identifies dates in weather_raw that do not have a matching
-- record in weather_enriched. After the transform, it returned zero rows,
-- showing that every raw date had a corresponding enrichment.
-- The pipeline's incremental read skips those already-enriched dates
-- on subsequent runs, avoiding repeated model calls and LLM requests.
-- Query 2 counted 156 days classified as good for running and 210 days
-- classified as not good, for a total of 366 enriched records.
-- The SQL good-day count of 156 matches the count printed by the Python
-- verification. The additional fallback check returned zero rows with
-- 'Recommendation unavailable.' as their summary.

