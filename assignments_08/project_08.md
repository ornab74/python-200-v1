# Week 8 Project

## Part A: Supabase Setup

The original `python200` Supabase project was provisioned with the required `weather_raw` and `weather_enriched` tables. That course configuration disabled Row Level Security and was later retired for security. The replacement setup in `setup_secure_supabase.sql` keeps the same schema while enabling RLS and denying public roles access.

The local `.env` file is stored outside the repository. The repository's `.gitignore` also excludes `.env` files. Backend scripts require the secret server key and never embed it in source or show it in the video. The publishable key cannot access either weather table.

## Part B: Cloud Cost Analysis

I used US East (N. Virginia), Linux on-demand pricing, and about 160 hours per month for Scenario A. The final AWS Pricing Calculator configuration estimated the `t3.micro` scenario at **$3.80 per month**.

For Scenario B, I used 730 hours of on-demand compute. The calculator estimated the `p3.2xlarge` GPU instance at **$2,233.80 per month**, the RDS `db.m5.large` configuration at **$254.26 per month**, and one terabyte of S3 Standard storage at **$23.55 per month**. The complete Scenario B estimate is **$2,511.61 per month**.

The difference surprised me because the lightweight server costs less for a whole month of part-time use than the GPU costs for one hour. A GPU instance is worth the price when it shortens a valuable training workload enough to justify the expense. It is a poor choice for ordinary API hosting or for work that can run efficiently on a small CPU instance. The safest pattern is to start it only for the job and stop it immediately afterward.

These estimates reflect the settings shown in my AWS Pricing Calculator recording. Actual charges can vary with usage and configuration.

## Video

Video link: [https://www.youtube.com/watch?v=2cMbIcE2TuU](https://www.youtube.com/watch?v=2cMbIcE2TuU)

The recording will show the Supabase project overview, both tables in the Table Editor, and the API settings page with the project URL visible and the key hidden. It will also show both AWS Pricing Calculator scenarios and briefly compare their monthly costs.
