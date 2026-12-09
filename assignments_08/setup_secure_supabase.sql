-- Secure replacement schema for the Week 8-11 weather pipeline.
-- Run this once in the new Supabase project's SQL Editor.

CREATE TABLE IF NOT EXISTS weather_raw (
    date date PRIMARY KEY,
    temperature_2m_max double precision NOT NULL,
    temperature_2m_min double precision NOT NULL,
    precipitation_sum double precision NOT NULL,
    wind_speed_10m_max double precision NOT NULL
);

CREATE TABLE IF NOT EXISTS weather_enriched (
    date date PRIMARY KEY REFERENCES weather_raw(date),
    good_for_running boolean NOT NULL,
    confidence double precision NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    llm_summary text NOT NULL
);

ALTER TABLE weather_raw ENABLE ROW LEVEL SECURITY;
ALTER TABLE weather_enriched ENABLE ROW LEVEL SECURITY;

-- No public policies are created. The publishable/anon key therefore has no
-- data access. These explicit revocations also prevent accidental broad grants.
REVOKE ALL ON TABLE weather_raw FROM anon, authenticated;
REVOKE ALL ON TABLE weather_enriched FROM anon, authenticated;

-- The local Python pipeline is a trusted backend and uses SUPABASE_SECRET_KEY.
GRANT ALL ON TABLE weather_raw TO service_role;
GRANT ALL ON TABLE weather_enriched TO service_role;
