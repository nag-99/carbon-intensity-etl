┌───────────────────────────────────────┐
│   NESO Carbon Intensity REST API      │  Public JSON endpoints (/intensity, /generation)
└───────────────────┬───────────────────┘
                    │ HTTPS GET (30-min settlement intervals)
                    ▼
┌───────────────────────────────────────┐
│   GitHub Actions Compute Runner       │  Triggered via Cron (2,32 * * * * UTC) / Manual Dispatch
│   • Extract: HTTP validation & fetch  │
│   • Transform: Pandas normalization   │
│   • Load: SQLAlchemy transactional    │
└───────────────────┬───────────────────┘
                    │ SSL / IPv4 Session Pooler (Port 5432)
                    ▼
┌───────────────────────────────────────┐
│   Supabase PostgreSQL Warehouse       │  • fact_carbon_intensity
│                                       │  • fact_generation_mix
│                                       │  • etl_pipeline_runs (audit log)
└───────────────────────────────────────┘







source : Gemini
