"""Data quality validation, provenance schema enforcement, and immutability guards."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

REQUIRED_PROVENANCE_COLUMNS: tuple[str, ...] = (
    "provisional_plot_id",
    "provisional_status",
    "geometry_mode",
    "source_id",
    "sensor_id",
    "collection_id",
    "acquisition_date",
    "processing_utc",
    "native_resolution_m",
    "effective_resolution_m",
    "spatial_support_tier",
    "qa_method",
    "valid_pixel_count",
    "expected_pixel_count",
    "usable_area_fraction",
    "is_interpolated",
    "missing_reason_code",
)


def now_utc_iso() -> str:
    """Return an ISO-8601 UTC timestamp for extraction provenance."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_observation_frame(df: pd.DataFrame, *, strict: bool = True) -> list[str]:
    """Validate provenance invariants and physical sanity without mutating data."""
    errors: list[str] = []
    missing = [col for col in REQUIRED_PROVENANCE_COLUMNS if col not in df.columns]
    if missing:
        errors.append(f"Missing required provenance columns: {missing}")

    if "is_interpolated" in df.columns and not df.empty:
        if bool((df["is_interpolated"] == True).any()):  # noqa: E712
            errors.append("Raw or derived observation table must never contain silently interpolated rows.")

    if "valid_pixel_count" in df.columns and not df.empty:
        if (df["valid_pixel_count"].fillna(0) < 0).any():
            errors.append("Negative valid_pixel_count detected.")

    if "usable_area_fraction" in df.columns and not df.empty:
        uaf = df["usable_area_fraction"].dropna()
        if ((uaf < -1e-6) | (uaf > 1.0001)).any():
            errors.append("usable_area_fraction outside [0, 1].")

    if strict and errors:
        raise ValueError("; ".join(errors))
    return errors


def build_provenance_record(
    *,
    provisional_plot_id: str,
    provisional_status: str,
    geometry_mode: str,
    source_id: str,
    sensor_id: str,
    collection_id: str,
    acquisition_date: str,
    native_resolution_m: float,
    effective_resolution_m: float,
    spatial_support_tier: str,
    qa_method: str,
    valid_pixel_count: int,
    expected_pixel_count: int,
    usable_area_fraction: float,
    missing_reason_code: str = "",
    uncertainty: float | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build a uniform provenance record adhering to REQUIRED_PROVENANCE_COLUMNS."""
    record: dict[str, Any] = {
        "provisional_plot_id": provisional_plot_id,
        "provisional_status": provisional_status,
        "geometry_mode": geometry_mode,
        "source_id": source_id,
        "sensor_id": sensor_id,
        "collection_id": collection_id,
        "acquisition_date": acquisition_date,
        "processing_utc": now_utc_iso(),
        "native_resolution_m": float(native_resolution_m),
        "effective_resolution_m": float(effective_resolution_m),
        "spatial_support_tier": spatial_support_tier,
        "qa_method": qa_method,
        "valid_pixel_count": int(valid_pixel_count),
        "expected_pixel_count": int(expected_pixel_count),
        "usable_area_fraction": float(usable_area_fraction),
        "is_interpolated": False,
        "missing_reason_code": missing_reason_code,
        "uncertainty": uncertainty,
    }
    record.update(extra)
    return record
