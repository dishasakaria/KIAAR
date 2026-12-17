from pathlib import Path
import json

import ee
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

PLOTS = PROC / "plots_master.geojson"
THERMAL = PROC / "landsat_thermal_enhanced.csv"

OUT = PROC / "disha_smap_features.csv"


# ============================================================
# SETTINGS
# ============================================================

PROJECT = "utopian-bonito-467617-p4"

SMAP_COLLECTION = "NASA/SMAP/SPL4SMGP/008"

START_YEAR = 2019
END_YEAR = 2025

# SMAP L4 native grid is approximately 9-11 km.
# We sample the centroid pixel rather than pretending
# SMAP provides field-scale spatial information.
SCALE = 11000


# ============================================================
# INITIALIZE EARTH ENGINE
# ============================================================

print(
    # ============================================================
    # BOUNDED MONTHLY SMAP EXTRACTION
    # ============================================================

    # The raw table is fetched once per month. Feature alignment is done locally
    # so Earth Engine evaluates one bounded image-sampling request per batch.
    MAX_HISTORICAL_GAP = pd.Timedelta(days=2)
    CURRENT_LOOKBACK = pd.Timedelta(days=8)


    def fetch_month_smap(month_thermal):
        first_timestamp = month_thermal["thermal_timestamp"].min()
        last_timestamp = month_thermal["thermal_timestamp"].max()

        extraction_start = first_timestamp - CURRENT_LOOKBACK
        extraction_end = last_timestamp + pd.Timedelta(milliseconds=1)

        collection = (
            ee.ImageCollection(SMAP_COLLECTION)
            .filterDate(
                extraction_start.strftime("%Y-%m-%dT%H:%M:%S"),
                extraction_end.strftime("%Y-%m-%dT%H:%M:%S"),
            )
            .select(SMAP_BANDS)
        )

        def sample_image(image):
            sampled = image.sampleRegions(
                collection=centroids,
                scale=SCALE,
                geometries=False,
            )
            return sampled.map(
                lambda feature: feature.set(
                    "smap_timestamp_ms",
                    image.get("system:time_start"),
                )
            )

        sampled_table = collection.map(sample_image).flatten()
        response = sampled_table.getInfo()
        raw_rows = [
            feature.get("properties", {})
            for feature in response.get("features", [])
        ]

        if not raw_rows:
            raise RuntimeError(
                "No SMAP observations returned for monthly batch."
            )

        return pd.DataFrame(raw_rows)


    def numeric_value(value):
        try:
            return float(value) if value is not None else float("nan")
        except (TypeError, ValueError):
            return float("nan")


    def latest_row(rows, timestamp, max_age=None):
        timestamps = rows["smap_timestamp"]
        position = timestamps.searchsorted(timestamp, side="left") - 1
        if position < 0:
            return None

        candidate = rows.iloc[position]
        age = timestamp - candidate["smap_timestamp"]
        if max_age is not None and age > max_age:
            return None
        return candidate


    def historical_row(rows, timestamp, days):
        target = timestamp - pd.Timedelta(days=days)
        candidate = latest_row(rows, target)
        if candidate is None:
            return None
        if target - candidate["smap_timestamp"] > MAX_HISTORICAL_GAP:
            return None
        return candidate


    def window_rows(rows, timestamp, days):
        start = timestamp - pd.Timedelta(days=days)
        return rows[
            (rows["smap_timestamp"] >= start)
            & (rows["smap_timestamp"] < timestamp)
        ]


    def mean_value(values, column):
        numeric = pd.to_numeric(values[column], errors="coerce")
        return numeric.mean() if numeric.notna().any() else float("nan")


    def build_feature_rows(month_thermal, raw_smap):
        raw_smap = raw_smap.copy()
        raw_smap["plot_id"] = raw_smap["plot_id"].astype(str).str.strip()
        raw_smap["smap_timestamp"] = pd.to_datetime(
            raw_smap["smap_timestamp_ms"],
            unit="ms",
            utc=True,
            errors="coerce",
        )
        for band in SMAP_BANDS:
            raw_smap[band] = pd.to_numeric(
                raw_smap.get(band),
                errors="coerce",
            )
        raw_smap = (
            raw_smap.dropna(subset=["plot_id", "smap_timestamp"])
            .sort_values(["plot_id", "smap_timestamp"])
            .drop_duplicates(["plot_id", "smap_timestamp"], keep="last")
        )

        grouped = {
            plot_id: group.reset_index(drop=True)
            for plot_id, group in raw_smap.groupby("plot_id")
        }
        records = []

        for row in month_thermal.itertuples(index=False):
            plot_id = str(row.plot_id).strip()
            timestamp = row.thermal_timestamp
            rows = grouped.get(plot_id)
            current = (
                latest_row(rows, timestamp, CURRENT_LOOKBACK)
                if rows is not None
                else None
            )
            previous = {
                days: (
                    historical_row(rows, timestamp, days)
                    if rows is not None
                    else None
                )
                for days in (1, 3, 7)
            }
            window_3d = (
                window_rows(rows, timestamp, 3)
                if rows is not None
                else pd.DataFrame(columns=SMAP_BANDS)
            )
            window_7d = (
                window_rows(rows, timestamp, 7)
                if rows is not None
                else pd.DataFrame(columns=SMAP_BANDS)
            )

            current_surface = numeric_value(
                current.get("sm_surface") if current is not None else None
            )
            current_rootzone = numeric_value(
                current.get("sm_rootzone") if current is not None else None
            )

            def previous_value(days, column):
                value = previous[days]
                return numeric_value(value.get(column) if value is not None else None)

            def change(days, column, current_value):
                historical = previous_value(days, column)
                return (
                    current_value - historical
                    if pd.notna(current_value) and pd.notna(historical)
                    else float("nan")
                )

            current_values = {
                output: numeric_value(
                    current.get(input_name) if current is not None else None
                )
                for output, input_name in {
                    "smap_surface_sm_latest": "sm_surface",
                    "smap_rootzone_sm_latest": "sm_rootzone",
                    "smap_surface_wetness_latest": "sm_surface_wetness",
                    "smap_rootzone_wetness_latest": "sm_rootzone_wetness",
                    "smap_surface_anomaly_latest": "sm_surface_anomaly",
                    "smap_rootzone_pctl_latest": "sm_rootzone_pctl",
                    "smap_profile_pctl_latest": "sm_profile_pctl",
                }.items()
            }
            record = {
                "plot_id": plot_id,
                "thermal_date": pd.to_datetime(row.thermal_date),
                "thermal_timestamp_utc": timestamp,
                **current_values,
                "smap_surface_sm_change_1d": change(1, "sm_surface", current_surface),
                "smap_surface_sm_change_3d": change(3, "sm_surface", current_surface),
                "smap_surface_sm_change_7d": change(7, "sm_surface", current_surface),
                "smap_rootzone_sm_change_3d": change(3, "sm_rootzone", current_rootzone),
                "smap_rootzone_sm_change_7d": change(7, "sm_rootzone", current_rootzone),
                "smap_surface_sm_mean_3d": mean_value(window_3d, "sm_surface"),
                "smap_surface_sm_mean_7d": mean_value(window_7d, "sm_surface"),
                "smap_rootzone_sm_mean_3d": mean_value(window_3d, "sm_rootzone"),
                "smap_rootzone_sm_mean_7d": mean_value(window_7d, "sm_rootzone"),
                "smap_surface_wetness_mean_7d": mean_value(
                    window_7d, "sm_surface_wetness"
                ),
                "smap_rootzone_wetness_mean_7d": mean_value(
                    window_7d, "sm_rootzone_wetness"
                ),
                "smap_valid_observations_24h": window_rows(
                    rows, timestamp, 1
                )["sm_surface"].notna().sum()
                if rows is not None
                else 0,
                "smap_valid_observations_72h": window_3d["sm_surface"].notna().sum(),
                "smap_valid_observations_7d": window_7d["sm_surface"].notna().sum(),
                "smap_hours_since_latest": (
                    (timestamp - current["smap_timestamp"]).total_seconds() / 3600.0
                    if current is not None
                    else float("nan")
                ),
            }
            records.append(record)

        return records


    # ============================================================
    # MONTH-BY-MONTH PROCESSING
    # ============================================================

    daily_rows = []
    for (year, month), month_thermal in thermal.groupby(
        [thermal["thermal_timestamp"].dt.year, thermal["thermal_timestamp"].dt.month]
    ):
        print(f"\n=== SMAP {year}-{month:02d} ===")
        print(f"  Thermal observations: {len(month_thermal)}")
        raw_smap = fetch_month_smap(month_thermal)
        print(f"  Returned SMAP samples: {len(raw_smap)}")
        daily_rows.extend(build_feature_rows(month_thermal, raw_smap))


    # ============================================================
    # FINAL TABLE AND VALIDATION
    # ============================================================

    out = pd.DataFrame(daily_rows)
    if out.empty:
        raise RuntimeError("No SMAP thermal-aligned observations were returned.")

    out = out.sort_values(
        ["thermal_timestamp_utc", "plot_id"]
    ).reset_index(drop=True)

    required_features = [
        "smap_surface_sm_latest",
        "smap_rootzone_sm_latest",
        "smap_surface_wetness_latest",
        "smap_rootzone_wetness_latest",
        "smap_surface_anomaly_latest",
        "smap_rootzone_pctl_latest",
        "smap_profile_pctl_latest",
        "smap_surface_sm_change_1d",
        "smap_surface_sm_change_3d",
        "smap_surface_sm_change_7d",
        "smap_rootzone_sm_change_3d",
        "smap_rootzone_sm_change_7d",
        "smap_surface_sm_mean_3d",
        "smap_surface_sm_mean_7d",
        "smap_rootzone_sm_mean_3d",
        "smap_rootzone_sm_mean_7d",
        "smap_surface_wetness_mean_7d",
        "smap_rootzone_wetness_mean_7d",
        "smap_valid_observations_24h",
        "smap_valid_observations_72h",
        "smap_valid_observations_7d",
        "smap_hours_since_latest",
    ]
    missing_features = sorted(set(required_features) - set(out.columns))
    if missing_features:
        raise RuntimeError(f"Missing required SMAP features: {missing_features}")

    feature_columns = [column for column in out.columns if column.startswith("smap_")]
    out[feature_columns] = out[feature_columns].apply(pd.to_numeric, errors="coerce")
    duplicate_keys = out.duplicated(["plot_id", "thermal_date"]).sum()
    future_rows = (
        out["smap_hours_since_latest"].notna()
        & (out["smap_hours_since_latest"] < 0)
    ).sum()

    print("\n==========================================")
    print("SMAP FEATURE VALIDATION")
    print("==========================================")
    print("Rows:", len(out))
    print("Plots:", out["plot_id"].nunique())
    print("Date:", out["thermal_date"].min(), "to", out["thermal_date"].max())
    print("\nFeature availability:")
    print(out[feature_columns].notna().sum().to_string())
    print("\nLatest SMAP age:")
    print(out["smap_hours_since_latest"].describe().to_string())
    print("\nLatest SMAP older than 24 hours:")
    print((out["smap_hours_since_latest"] > 24).sum())
    print("\nLatest SMAP older than 48 hours:")
    print((out["smap_hours_since_latest"] > 48).sum())
    print("\nDuplicate plot-date rows:", duplicate_keys)
    print("\nFuture SMAP rows:", future_rows)
    print("\nSelected summaries:")
    print(
        out[
            [
                "smap_surface_sm_latest",
                "smap_rootzone_sm_latest",
                "smap_surface_wetness_latest",
                "smap_rootzone_wetness_latest",
                "smap_surface_sm_change_1d",
                "smap_surface_sm_change_3d",
                "smap_surface_sm_change_7d",
                "smap_rootzone_sm_change_3d",
                "smap_rootzone_sm_change_7d",
                "smap_surface_sm_mean_7d",
                "smap_rootzone_sm_mean_7d",
                "smap_surface_anomaly_latest",
            ]
        ].describe().to_string()
    )

    if len(out) != 2294:
        raise RuntimeError(f"Expected 2294 rows, found {len(out)}")
    if out["plot_id"].nunique() != 77:
        raise RuntimeError(f"Expected 77 plots, found {out['plot_id'].nunique()}")
    if duplicate_keys > 0:
        raise RuntimeError("Duplicate plot/date rows detected.")
    if future_rows > 0:
        raise RuntimeError("SMAP observation at or after thermal timestamp detected.")
    if out[feature_columns].notna().sum().sum() == 0:
        raise RuntimeError("No SMAP observations were returned.")

    out.to_csv(OUT, index=False)
    print("\nOutput:", OUT)
                "valid_24h"
            )


            record[
                "smap_valid_observations_72h"
            ] = properties.get(
                "valid_72h"
            )


            record[
                "smap_valid_observations_7d"
            ] = properties.get(
                "valid_7d"
            )


            # ------------------------------------------------
            # Latest SMAP freshness
            # ------------------------------------------------

            latest_ms = properties.get(
                "current_timestamp_ms"
            )


            thermal_ms = properties.get(
                "thermal_timestamp_ms"
            )


            if (
                latest_ms is not None
                and thermal_ms is not None
            ):

                try:

                    record[
                        "smap_hours_since_latest"
                    ] = (
                        float(
                            thermal_ms
                            -
                            latest_ms
                        )
                        /
                        3600000.0
                    )

                except (
                    TypeError,
                    ValueError,
                ):

                    record[
                        "smap_hours_since_latest"
                    ] = None

            else:

                record[
                    "smap_hours_since_latest"
                ] = None


            daily_rows.append(
                record
            )


# ============================================================
# FINAL TABLE
# ============================================================

out = pd.DataFrame(
    daily_rows
)


if out.empty:

    raise RuntimeError(
        "No SMAP thermal-aligned observations "
        "were returned."
    )


out = (
    out
    .drop_duplicates(
        [
            "plot_id",
            "thermal_timestamp_utc"
        ]
    )
    .sort_values(
        [
            "thermal_timestamp_utc",
            "plot_id"
        ]
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# NUMERIC CONVERSION
# ============================================================

for column in out.columns:

    if column.startswith(
        "smap_"
    ):

        out[column] = pd.to_numeric(
            out[column],
            errors="coerce"
        )


# ============================================================
# VALIDATION
# ============================================================

print(
    "\n=========================================="
)

print(
    "SMAP FEATURE VALIDATION"
)

print(
    "=========================================="
)

print(
    "Rows:",
    len(out)
)

print(
    "Plots:",
    out["plot_id"].nunique()
)

print(
    "Date:",
    out["thermal_date"].min(),
    "to",
    out["thermal_date"].max()
)


feature_columns = [
    column
    for column in out.columns
    if column.startswith(
        "smap_"
    )
]


print(
    "\nFeature availability:"
)

print(
    out[
        feature_columns
    ]
    .notna()
    .sum()
    .to_string()
)


print(
    "\nLatest SMAP age:"
)

print(
    out[
        "smap_hours_since_latest"
    ]
    .describe()
    .to_string()
)


print(
    "\nLatest SMAP older than 24 hours:"
)

print(
    (
        out[
            "smap_hours_since_latest"
        ]
        > 24
    ).sum()
)


print(
    "\nLatest SMAP older than 48 hours:"
)

print(
    (
        out[
            "smap_hours_since_latest"
        ]
        > 48
    ).sum()
)


print(
    "\nSelected summaries:"
)

summary_columns = [

    "smap_surface_sm_latest",

    "smap_rootzone_sm_latest",

    "smap_surface_wetness_latest",

    "smap_rootzone_wetness_latest",

    "smap_surface_sm_change_1d",

    "smap_surface_sm_change_3d",

    "smap_surface_sm_change_7d",

    "smap_rootzone_sm_change_3d",

    "smap_rootzone_sm_change_7d",

    "smap_surface_sm_mean_7d",

    "smap_rootzone_sm_mean_7d",

    "smap_surface_anomaly_latest",
]


print(
    out[
        summary_columns
    ]
    .describe()
    .to_string()
)


# ============================================================
# QC: DUPLICATE OBSERVATION KEYS
# ============================================================

duplicate_keys = (
    out
    .duplicated(
        [
            "plot_id",
            "thermal_date"
        ]
    )
    .sum()
)


print(
    "\nDuplicate plot-date rows:",
    duplicate_keys
)


if duplicate_keys != 0:

    raise RuntimeError(
        "Duplicate plot-date rows detected."
    )


# ============================================================
# QC: EXPECTED THERMAL MATCH
# ============================================================

if len(out) != len(thermal):

    print(
        "\nWARNING:"
    )

    print(
        "SMAP output row count does not equal "
        "thermal observation count."
    )

    print(
        "Expected:",
        len(thermal)
    )

    print(
        "Returned:",
        len(out)
    )


# ============================================================
# SAVE
# ============================================================

out.to_csv(
    OUT,
    index=False
)


print(
    "\nOutput:",
    OUT
)