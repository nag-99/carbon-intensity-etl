"""Unit tests for the transformation and validation functions.
AI-assisted draft (Claude Sonnet 5.5, 12 Dec 2026) - review, adapt and cite."""
import pandas as pd
import pytest

from etl_pipeline import (
    parse_generation_mix,
    preprocess_intensity_data,
    validate_intensity,
    validate_mix,
)


def make_raw(*entries):
    """Build an API-shaped dict. Each entry: (from_iso, forecast, actual)."""
    data = []
    for frm, forecast, actual in entries:
        data.append({
            "from": frm,
            "to": frm,  # 'to' value is irrelevant for these tests
            "intensity": {"forecast": forecast, "actual": actual, "index": "low"},
        })
    return {"data": data}


# ---------- preprocess_intensity_data ----------
def test_normal_row_keeps_actual_and_is_not_flagged():
    df = preprocess_intensity_data(make_raw(("2026-01-09T10:00Z", 120, 118)))
    row = df.iloc[0]
    assert row["Actual (gCO2/kWh)"] == 118
    assert not row["Is Imputed"]


def test_null_actual_is_filled_from_forecast_and_flagged():
    df = preprocess_intensity_data(make_raw(("2026-01-09T10:00Z", 120, None)))
    row = df.iloc[0]
    assert row["Actual (gCO2/kWh)"] == 120
    assert row["Is Imputed"]


def test_empty_response_gives_empty_frame_then_validation_error():
    df = preprocess_intensity_data({"data": []})
    assert df.empty
    with pytest.raises(ValueError, match="no intensity records"):
        validate_intensity(df)


def test_saturday_is_weekend_and_off_peak():
    df = preprocess_intensity_data(make_raw(("2026-01-10T12:00Z", 100, 100)))  # Saturday
    row = df.iloc[0]
    assert row["Day of Week"] == "Saturday"
    assert row["Is Weekend"] == 1
    assert row["Is Peak"] == "Off-Peak"


def test_weekday_daytime_is_peak():
    df = preprocess_intensity_data(make_raw(("2026-01-09T12:00Z", 100, 100)))  # Friday
    assert df.iloc[0]["Is Peak"] == "Peak"


def test_bst_shifts_hour_forward_in_summer_only():
    summer = preprocess_intensity_data(make_raw(("2026-07-03T22:30Z", 100, 100)))  # Fri, BST
    winter = preprocess_intensity_data(make_raw(("2026-01-09T22:30Z", 100, 100)))  # Fri, GMT
    assert summer.iloc[0]["Hour"] == 23
    assert winter.iloc[0]["Hour"] == 22


def test_bst_changes_weekend_day_at_midnight_boundary():
    # 23:30 UTC Saturday 4 July is 00:30 BST on Sunday 5 July... still weekend, but day name changes
    df = preprocess_intensity_data(make_raw(("2026-07-04T23:30Z", 100, 100)))
    assert df.iloc[0]["Day of Week"] == "Sunday"


def test_peak_window_edges_in_local_time():
    # 06:30Z in July = 07:30 BST -> Peak; 06:30Z in January = 06:30 GMT -> Off-Peak
    july = preprocess_intensity_data(make_raw(("2026-07-03T06:30Z", 100, 100)))
    jan = preprocess_intensity_data(make_raw(("2026-01-09T06:30Z", 100, 100)))
    assert july.iloc[0]["Is Peak"] == "Peak"
    assert jan.iloc[0]["Is Peak"] == "Off-Peak"


def test_timestamps_are_stored_as_utc():
    df = preprocess_intensity_data(make_raw(("2026-07-03T22:30Z", 100, 100)))
    assert str(df["From Time"].dt.tz) == "UTC"


# ---------- validate_intensity ----------
def test_validate_rejects_null_forecast():
    df = preprocess_intensity_data(make_raw(("2026-01-09T10:00Z", None, None)))
    with pytest.raises(ValueError, match="null forecast"):
        validate_intensity(df)


def test_validate_rejects_bad_timestamp():
    df = preprocess_intensity_data(make_raw(("not-a-date", 100, 100)))
    with pytest.raises(ValueError, match="timestamps"):
        validate_intensity(df)


def test_validate_rejects_duplicate_slots():
    raw = make_raw(("2026-01-09T10:00Z", 100, 100), ("2026-01-09T10:00Z", 101, 101))
    with pytest.raises(ValueError, match="duplicate"):
        validate_intensity(preprocess_intensity_data(raw))


def test_validate_accepts_good_data():
    validate_intensity(preprocess_intensity_data(make_raw(("2026-01-09T10:00Z", 100, 100))))


# ---------- generation mix ----------
def test_parse_generation_mix_renames_columns():
    raw = {"data": {"generationmix": [{"fuel": "wind", "perc": 40.0}]}}
    df = parse_generation_mix(raw)
    assert list(df.columns) == ["Fuel Source", "Percentage Contribution (%)"]


def test_validate_mix_accepts_total_near_100():
    validate_mix(pd.DataFrame({"Percentage Contribution (%)": [60.0, 39.8]}))


def test_validate_mix_rejects_bad_total():
    with pytest.raises(ValueError, match="sums to"):
        validate_mix(pd.DataFrame({"Percentage Contribution (%)": [50.0, 20.0]}))
