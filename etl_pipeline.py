import os
import logging
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry
from urllib.parse import unquote
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
BASE_URL = "https://api.carbonintensity.org.uk"

def create_resilient_session(retries: int = 3, backoff_factor: float = 1.0) -> requests.Session:
    session = requests.Session()
    session.headers.update({
        "User-Agent": os.getenv(
            "NESO_USER_AGENT",
            "Academic-ETL-Pipeline/1.0 (Purpose: Evaluation)"
        ),
        "Accept": "application/json"
    })
    retry_strategy = Retry(
        total=retries,
        backoff_factor=backoff_factor,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session

def fetch_json(session: requests.Session, endpoint: str) -> dict:
    url = f"{BASE_URL}/{endpoint.lstrip('/')}"
    response = session.get(url, timeout=(5.0, 15.0))
    response.raise_for_status()
    return response.json()

LONDON = "Europe/London"

def preprocess_intensity_data(raw_daily: dict) -> pd.DataFrame:
    records = [
        {
            "From Time": e["from"],
            "To Time": e["to"],
            "Forecast (gCO2/kWh)": e["intensity"].get("forecast"),
            "Actual (gCO2/kWh)": e["intensity"].get("actual"),
            "Index Rating": e["intensity"].get("index"),
        }
        for e in raw_daily.get("data", [])
    ]
    df = pd.DataFrame(
        records,
        columns=["From Time", "To Time", "Forecast (gCO2/kWh)",
                 "Actual (gCO2/kWh)", "Index Rating"],
    )

    df["From Time"] = pd.to_datetime(df["From Time"], errors="coerce", utc=True)
    df["To Time"] = pd.to_datetime(df["To Time"], errors="coerce", utc=True)

    # Option B: keep the fill, but record that it happened
    df["Is Imputed"] = df["Actual (gCO2/kWh)"].isna()
    df["Actual (gCO2/kWh)"] = df["Actual (gCO2/kWh)"].fillna(df["Forecast (gCO2/kWh)"])

    local = df["From Time"].dt.tz_convert(LONDON)
    df["Hour"] = local.dt.hour
    df["Day of Week"] = local.dt.day_name()
    df["Is Weekend"] = local.dt.day_of_week.isin([5, 6]).astype(int)
    df["Is Peak"] = np.where(
        (df["Hour"] >= 7) & (df["Hour"] <= 23) & (df["Is Weekend"] == 0),
        "Peak",
        "Off-Peak",
    )
    return df


def validate_intensity(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Validation failed: API returned no intensity records.")
    if df["From Time"].isna().any() or df["To Time"].isna().any():
        raise ValueError("Validation failed: unparseable timestamps present.")
    if df["Forecast (gCO2/kWh)"].isna().any():
        raise ValueError("Validation failed: null forecast values present.")
    if df["From Time"].duplicated().any():
        raise ValueError("Validation failed: duplicate From Time values.")


def validate_mix(mix_df: pd.DataFrame, tolerance: float = 1.0) -> None:
    if mix_df.empty:
        raise ValueError("Validation failed: empty generation mix.")
    total = mix_df["Percentage Contribution (%)"].sum()
    if abs(total - 100.0) > tolerance:
        raise ValueError(f"Validation failed: mix sums to {total:.1f}, expected ~100.")

def parse_generation_mix(raw_gen: dict) -> pd.DataFrame:
    generation_data = raw_gen.get("data")
    if isinstance(generation_data, dict):
        mix_records = generation_data.get("generationmix", [])
    elif isinstance(generation_data, list) and generation_data:
        mix_records = generation_data[0].get("generationmix", [])
    else:
        mix_records = []

    mix_df = pd.DataFrame(mix_records)
    if mix_df.empty:
        return pd.DataFrame(columns=["Fuel Source", "Percentage Contribution (%)"])
    return mix_df.rename(columns={"fuel": "Fuel Source", "perc": "Percentage Contribution (%)"})

def load_to_supabase(cleaned_df: pd.DataFrame, mix_df: pd.DataFrame, generation_raw: dict, engine=None) -> None:
    if engine is None:
        raw_url = os.getenv("SUPABASE_DB_URL", "").strip().strip('"').strip("'")
        if not raw_url or "://" not in raw_url or "@" not in raw_url:
            raise RuntimeError(
                f"Invalid SUPABASE_DB_URL (length={len(raw_url)}). "
                "Must be: postgresql+psycopg2://postgres.<ref>:<password>@<host>:5432/postgres?sslmode=require"
            )

        _, rest = raw_url.split("://", 1)
        creds, host_and_db = rest.rsplit("@", 1)
        user, password = creds.split(":", 1)
        host_port, db_and_query = host_and_db.split("/", 1)
        host, port = host_port.split(":", 1)
        dbname = db_and_query.split("?", 1)[0]

        db_object = URL.create(
            drivername="postgresql+psycopg2",
            username=user.strip(),
            password=unquote(password.strip()),
            host=host.strip(),
            port=int(port.strip()),
            database=dbname.strip(),
            query={"sslmode": "require"},
        )

        engine = create_engine(db_object, pool_pre_ping=True)

    upsert_intensity = text("""
    INSERT INTO public.fact_carbon_intensity (
        from_time_utc, to_time_utc, forecast_gco2, actual_gco2, index_rating,
        hour_of_day, day_of_week, is_weekend, peak_period, is_imputed, last_updated_utc
    )
    VALUES (
        :from_time, :to_time, :forecast, :actual, :rating,
        :hour, :dow, :weekend, :peak, :imputed, NOW()
    )
    ON CONFLICT (from_time_utc) DO UPDATE SET
        actual_gco2 = EXCLUDED.actual_gco2,
        forecast_gco2 = EXCLUDED.forecast_gco2,
        index_rating = EXCLUDED.index_rating,
        is_imputed = EXCLUDED.is_imputed,
        last_updated_utc = NOW();
""")

    upsert_mix = text("""
        INSERT INTO public.fact_generation_mix (
            recorded_at_utc, fuel_source, percentage_contribution
        )
        VALUES (:recorded_at, :fuel, :perc)
        ON CONFLICT (recorded_at_utc, fuel_source) DO UPDATE SET
            percentage_contribution = EXCLUDED.percentage_contribution;
    """)

    intensity_rows = [
        {
            "from_time": row["From Time"].to_pydatetime(),
            "to_time": row["To Time"].to_pydatetime(),
            "forecast": int(row["Forecast (gCO2/kWh)"]),
            "actual": int(row["Actual (gCO2/kWh)"]),
            "rating": str(row["Index Rating"]),
            "hour": int(row["Hour"]),
            "dow": str(row["Day of Week"]),
            "weekend": bool(row["Is Weekend"]),
            "peak": str(row["Is Peak"]),
            "imputed": bool(row["Is Imputed"]),
        }
        for _, row in cleaned_df.iterrows()
    ]

    generation_data = generation_raw.get("data")
    if isinstance(generation_data, list) and generation_data:
        generation_timestamp = generation_data[0].get("from")
    else:
        generation_timestamp = generation_data.get("from") if isinstance(generation_data, dict) else None
    recorded_dt = pd.to_datetime(generation_timestamp, utc=True).to_pydatetime()
    mix_rows = [
        {
            "recorded_at": recorded_dt,
            "fuel": str(row["Fuel Source"]),
            "perc": float(row["Percentage Contribution (%)"]),
        }
        for _, row in mix_df.iterrows()
    ]

    try:
        with engine.begin() as conn:
            conn.execute(upsert_intensity, intensity_rows)
            conn.execute(upsert_mix, mix_rows)
            conn.execute(
                text("""
                    INSERT INTO public.etl_pipeline_runs (intensity_rows_processed, mix_rows_processed, status)
                    VALUES (:i_count, :m_count, 'SUCCESS')
                """),
                {"i_count": len(intensity_rows), "m_count": len(mix_rows)}
            )
        logging.info(f"Success! Upserted {len(intensity_rows)} intensity rows and {len(mix_rows)} mix rows.")
    except Exception as e:
        with engine.begin() as conn:
            conn.execute(
                text("""
                    INSERT INTO public.etl_pipeline_runs (intensity_rows_processed, mix_rows_processed, status, error_message)
                    VALUES (0, 0, 'FAILED', :err)
                """),
                {"err": str(e)[:4000]}
            )
        raise

if __name__ == "__main__":
    with create_resilient_session() as session:
        daily_raw = fetch_json(session, "/intensity/date")
        gen_raw = fetch_json(session, "/generation")

    cleaned_df = preprocess_intensity_data(daily_raw)
    mix_df = parse_generation_mix(gen_raw)
    validate_intensity(cleaned_df)
    validate_mix(mix_df)
    load_to_supabase(cleaned_df, mix_df, gen_raw)