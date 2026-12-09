-- Query 1: Row count and date range
SELECT
    COUNT(*) AS total_rows,
    MIN(date) AS earliest_date,
    MAX(date) AS latest_date
FROM weather_raw;

-- Result:
-- total_rows | earliest_date | latest_date
-- 366        | 2023-01-01    | 2026-11-28

-- Query 2: Rows with a missing weather value
SELECT COUNT(*) AS rows_with_missing_values
FROM weather_raw
WHERE temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR precipitation_sum IS NULL
   OR wind_speed_10m_max IS NULL;

-- Result:
-- rows_with_missing_values
-- 0

-- Reflection:
-- The SQL results match the Python verification: 366 total rows, an earliest
-- date of 2023-01-01, and a latest date of 2026-11-28. The project extracted
-- the expected 365 daily records for 2023. The table has one additional row
-- because warmup_09.py inserted its required test record using today's date,
-- 2026-11-28. That test row also explains why the latest date is later than
-- 2023-12-31. Running the project twice did not increase the count.
