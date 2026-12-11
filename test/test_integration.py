"""Integration test: mocked API (front end) -> pipeline -> database (back end).

The database is an in-memory SQLite engine standing in for Supabase/Postgres.
SQLite is attached under the schema name 'public' and given a NOW() function so
the pipeline's real SQL runs unchanged. Known limitation: SQLite is not Postgres
(types and locking differ), so this does not prove Postgres-specific behaviour.
AI-assisted draft (Claude Sonnet 5.5, 12 Dec 2026) - review, adapt and cite.
"""
import sqlite3
from datetime import datetime, timezone

import pandas as pd
import pytest
import requests
import requests_mock
from sqlalchemy import create_engine, event, text
from sqlalchemy.pool import StaticPool

from etl_pipeline import (
    BASE_URL, create_resilient_session, fetch_json, load_to_supabase,
    parse_generation_mix, preprocess_intensity_data, validate_intensity, validate_mix,
)

sqlite3.register_adapter(datetime, lambda d: d.isoformat())  # explicit, avoids deprecated default

DDL = [
    """CREATE TABLE public.fact_carbon_intensity (
        from_time_utc TEXT PRIMARY KEY, to_time_utc TEXT, forecast_gco2 INTEGER,
        actual_gco2 INTEGER, index_rating TEXT, hour_of_day INTEGER, day_of_week TEXT,
        is_weekend INTEGER, peak_period TEXT, is_imputed INTEGER DEFAULT 0,
        last_updated_utc TEXT)""",
    """CREATE TABLE public.fact_generation_mix (
        recorded_at_utc TEXT, fuel_source TEXT, percentage_contribution REAL,
        PRIMARY KEY (recorded_at_utc, fuel_source))""",
    """CREATE TABLE public.etl_pipeline_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT, intensity_rows_processed INTEGER,
        mix_rows_processed INTEGER, status TEXT, error_message TEXT)""",
]


@pytest.fixture
def engine():
    eng = create_engine("sqlite://", poolclass=StaticPool,
                        connect_args={"check_same_thread": False})

    @event.listens_for(eng, "connect")
    def _setup(dbapi_conn, _):
        dbapi_conn.execute("ATTACH DATABASE ':memory:' AS public")
        dbapi_conn.create_function("NOW", 0, lambda: datetime.now(timezone.utc).isoformat())

    with eng.begin() as conn:
        for stmt in DDL:
            conn.execute(text(stmt))
    return eng


def api_payloads():
    intensity = {"data": [
        {"from": "2026-01-09T10:00Z", "to": "2026-01-09T10:30Z",
         "intensity": {"forecast": 120, "actual": 118, "index": "moderate"}},
        {"from": "2026-01-09T10:30Z", "to": "2026-01-09T11:00Z",
         "intensity": {"forecast": 110, "actual": None, "index": "moderate"}},
    ]}
    generation = {"data": {"from": "2026-01-09T10:00Z", "to": "2026-01-09T10:30Z",
                           "generationmix": [{"fuel": "wind", "perc": 60.0},
                                             {"fuel": "gas", "perc": 40.0}]}}
    return intensity, generation


def run_pipeline(m, engine):
    intensity, generation = api_payloads()
    m.get(f"{BASE_URL}/intensity/date", json=intensity)
    m.get(f"{BASE_URL}/generation", json=generation)
    session = create_resilient_session(retries=0)
    daily_raw = fetch_json(session, "/intensity/date")
    gen_raw = fetch_json(session, "/generation")
    df = preprocess_intensity_data(daily_raw)
    mix = parse_generation_mix(gen_raw)
    validate_intensity(df)
    validate_mix(mix)
    load_to_supabase(df, mix, gen_raw, engine=engine)


def count(engine, table):
    with engine.connect() as conn:
        return conn.execute(text(f"SELECT count(*) FROM public.{table}")).scalar()


def test_end_to_end_loads_rows_and_logs_success(engine):
    with requests_mock.Mocker() as m:
        run_pipeline(m, engine)
    assert count(engine, "fact_carbon_intensity") == 2
    assert count(engine, "fact_generation_mix") == 2
    with engine.connect() as conn:
        flags = conn.execute(text(
            "SELECT is_imputed FROM public.fact_carbon_intensity ORDER BY from_time_utc")).scalars().all()
        status = conn.execute(text("SELECT status FROM public.etl_pipeline_runs")).scalar()
    assert flags == [0, 1]       # second slot had no actual
    assert status == "SUCCESS"


def test_rerun_is_idempotent_no_duplicates(engine):
    with requests_mock.Mocker() as m:
        run_pipeline(m, engine)
        run_pipeline(m, engine)
    assert count(engine, "fact_carbon_intensity") == 2
    assert count(engine, "fact_generation_mix") == 2


def test_imputed_flag_flips_when_real_actual_arrives(engine):
    with requests_mock.Mocker() as m:
        run_pipeline(m, engine)
        intensity, generation = api_payloads()
        intensity["data"][1]["intensity"]["actual"] = 112  # actual now published
        m.get(f"{BASE_URL}/intensity/date", json=intensity)
        m.get(f"{BASE_URL}/generation", json=generation)
        s = create_resilient_session(retries=0)
        df = preprocess_intensity_data(fetch_json(s, "/intensity/date"))
        gen_raw = fetch_json(s, "/generation")
        load_to_supabase(df, parse_generation_mix(gen_raw), gen_raw, engine=engine)
    with engine.connect() as conn:
        row = conn.execute(text(
            "SELECT actual_gco2, is_imputed FROM public.fact_carbon_intensity "
            "ORDER BY from_time_utc DESC LIMIT 1")).one()
    assert tuple(row) == (112, 0)


def test_api_500_raises_and_nothing_is_loaded(engine):
    with requests_mock.Mocker() as m:
        m.get(f"{BASE_URL}/intensity/date", status_code=500)
        with pytest.raises(requests.HTTPError):
            fetch_json(create_resilient_session(retries=0), "/intensity/date")
    assert count(engine, "fact_carbon_intensity") == 0


def test_db_failure_rolls_back_and_logs_failed_run(engine):
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE public.fact_generation_mix"))  # force a mid-load failure
    with requests_mock.Mocker() as m:
        with pytest.raises(Exception):
            run_pipeline(m, engine)
    assert count(engine, "fact_carbon_intensity") == 0   # whole transaction rolled back
    with engine.connect() as conn:
        status, err = conn.execute(text(
            "SELECT status, error_message FROM public.etl_pipeline_runs")).one()
    assert status == "FAILED" and err
