"""
KIAAR — STEP 02d
Weekly Sentinel-1 SAR enrichment (efficient version)

WHY THIS VERSION
----------------
The previous scene-by-scene script attempted roughly:

    345 scenes × 80 plots

using a synchronous Earth Engine getInfo() call for every scene.

That is unnecessarily slow for the variables KIAAR needs.

This version creates WEEKLY Sentinel-1 composites and reduces each
weekly composite over all 80 plots in one Earth Engine call.

Output:
    data/processed/sentinel1_plot_weekly.csv

Signals:
    VV mean / median
    VH mean / median
    VV-VH ratio
    valid pixel count
    plot-relative anomalies
    30-day change where observations are available

IMPORTANT
---------
This is NOT an absolute soil-moisture product.

It is a plot-relative SAR signal intended to complement:

    SoilGrids
    water balance
    rainfall
    ETc
    Sentinel-2 NDVI/NDMI
    thermal stress

Orbit handling:
    The script first checks whether ascending scenes exist.
    If both ascending and descending exist, it processes both separately
    so their geometry is not mixed.

The current project appears to have only descending observations, so
the script will normally process the descending orbit only.

Date range:
    2019-01-01 through 2025-12-31

Composite:
    weekly median

Resolution:
    10 m

Earth Engine:
    COPERNICUS/S1_GRD
"""

import csv
import os
from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd
from shapely import force_2d


# ======================================================================
# CONFIGURATION
# ======================================================================

PROJECT_ID = "utopian-bonito-467617-p4"

PLOTS_PATH = (
    "data/processed/plots_master.gpkg"
)

OUT_PATH = (
    "data/processed/"
    "sentinel1_plot_weekly.csv"
)

START_DATE = pd.Timestamp(
    "2019-01-01"
)

END_DATE = pd.Timestamp(
    "2025-12-31"
)

SCALE_M = 10

COMPOSITE_DAYS = 7

MIN_VALID_PIXELS = 5


# ======================================================================
# PLOT GEOMETRIES
# ======================================================================

def build_plot_feature_collection(plots):
    """
    Convert plot geometries to valid 2D WGS84 Earth Engine features.
    """

    plots = plots.to_crs(4326)

    features = []
    skipped = []

    for _, row in plots.iterrows():

        plot_id = str(
            row["plot_id"]
        )

        geometry = row.geometry

        if geometry is None:
            skipped.append(
                (plot_id, "geometry_none")
            )
            continue

        if geometry.is_empty:
            skipped.append(
                (plot_id, "geometry_empty")
            )
            continue

        try:
            geometry = force_2d(
                geometry
            )
        except Exception as exc:
            skipped.append(
                (
                    plot_id,
                    f"force_2d_failed:{exc}",
                )
            )
            continue

        if not geometry.is_valid:
            try:
                geometry = geometry.buffer(0)
            except Exception as exc:
                skipped.append(
                    (
                        plot_id,
                        f"repair_failed:{exc}",
                    )
                )
                continue

        if geometry.is_empty:
            skipped.append(
                (
                    plot_id,
                    "empty_after_repair",
                )
            )
            continue

        try:
            features.append(
                ee.Feature(
                    ee.Geometry(
                        geometry.__geo_interface__
                    ),
                    {
                        "plot_id": plot_id
                    },
                )
            )
        except Exception as exc:
            skipped.append(
                (
                    plot_id,
                    f"earth_engine_failed:{exc}",
                )
            )

    print(
        f"Valid plot geometries: {len(features)}"
    )

    if skipped:
        print(
            "Skipped geometries:"
        )
        for item in skipped:
            print(
                f"  {item[0]}: {item[1]}"
            )

        raise RuntimeError(
            "One or more plot geometries could "
            "not be converted safely."
        )

    return ee.FeatureCollection(
        features
    )


# ======================================================================
# SENTINEL-1 COLLECTION
# ======================================================================

def build_s1_collection(
    fc,
    orbit
):
    """
    Build a consistent Sentinel-1 GRD collection.

    Keeping orbit separate avoids mixing different acquisition
    geometries into one raw backscatter series.
    """

    return (
        ee.ImageCollection(
            "COPERNICUS/S1_GRD"
        )
        .filterBounds(fc)
        .filterDate(
            START_DATE.strftime(
                "%Y-%m-%d"
            ),
            (
                END_DATE
                + pd.Timedelta(days=1)
            ).strftime(
                "%Y-%m-%d"
            ),
        )
        .filter(
            ee.Filter.eq(
                "instrumentMode",
                "IW",
            )
        )
        .filter(
            ee.Filter.eq(
                "orbitProperties_pass",
                orbit,
            )
        )
        .filter(
            ee.Filter.listContains(
                "transmitterReceiverPolarisation",
                "VV",
            )
        )
        .filter(
            ee.Filter.listContains(
                "transmitterReceiverPolarisation",
                "VH",
            )
        )
        .select(
            [
                "VV",
                "VH",
            ]
        )
    )


# ======================================================================
# DERIVED SAR BANDS
# ======================================================================

def add_sar_features(image):

    vv = image.select(
        "VV"
    )

    vh = image.select(
        "VH"
    )

    ratio = (
        vv
        .subtract(vh)
        .rename("VV_VH_RATIO")
    )

    return image.addBands(
        ratio
    )


# ======================================================================
# WEEKLY WINDOWS
# ======================================================================

def weekly_windows():

    current = START_DATE

    while current <= END_DATE:

        window_end = min(
            current
            + pd.Timedelta(
                days=COMPOSITE_DAYS
            ),
            END_DATE
            + pd.Timedelta(days=1),
        )

        yield (
            current,
            window_end,
        )

        current = window_end


# ======================================================================
# FETCH ONE WEEK
# ======================================================================

def fetch_week(
    collection,
    fc,
    week_start,
    week_end,
):

    start_str = (
        week_start
        .strftime("%Y-%m-%d")
    )

    end_str = (
        week_end
        .strftime("%Y-%m-%d")
    )

    weekly = collection.filterDate(
        start_str,
        end_str,
    )

    scene_count = (
        weekly
        .size()
        .getInfo()
    )

    if scene_count == 0:
        return []

    # Median composite is robust to individual anomalous acquisitions.
    composite = (
        weekly
        .map(add_sar_features)
        .median()
        .set(
            {
                "week_start":
                    start_str,

                "scene_count":
                    scene_count,
            }
        )
    )

    # Count valid radar pixels separately.
    vv_count = (
        weekly
        .select("VV")
        .median()
    )

    reducer = (
        ee.Reducer.mean()
        .combine(
            reducer2=ee.Reducer.median(),
            sharedInputs=True,
        )
        .combine(
            reducer2=ee.Reducer.count(),
            sharedInputs=True,
        )
    )

    stats = (
        composite
        .reduceRegions(
            collection=fc,
            reducer=reducer,
            scale=SCALE_M,
            tileScale=4,
        )
        .getInfo()
        .get(
            "features",
            [],
        )
    )

    rows = []

    for feature in stats:

        props = feature[
            "properties"
        ]

        vv_median = props.get(
            "VV_median"
        )

        vh_median = props.get(
            "VH_median"
        )

        ratio_median = props.get(
            "VV_VH_RATIO_median"
        )

        valid_count = props.get(
            "VV_count"
        )

        if (
            vv_median is None
            or vh_median is None
            or valid_count is None
            or int(valid_count)
            < MIN_VALID_PIXELS
        ):
            continue

        rows.append(
            {
                "plot_id":
                    props.get(
                        "plot_id"
                    ),

                "week_start":
                    start_str,

                "week_end":
                    (
                        week_end
                        - pd.Timedelta(
                            days=1
                        )
                    ).strftime(
                        "%Y-%m-%d"
                    ),

                "orbit":
                    collection
                    .first()
                    .get(
                        "orbitProperties_pass"
                    )
                    .getInfo(),

                "scene_count":
                    scene_count,

                "vv_mean_db":
                    props.get(
                        "VV_mean"
                    ),

                "vv_median_db":
                    vv_median,

                "vh_mean_db":
                    props.get(
                        "VH_mean"
                    ),

                "vh_median_db":
                    vh_median,

                "vv_vh_ratio_mean_db":
                    props.get(
                        "VV_VH_RATIO_mean"
                    ),

                "vv_vh_ratio_median_db":
                    ratio_median,

                "valid_pixel_count":
                    valid_count,
            }
        )

    return rows


# ======================================================================
# PLOT-RELATIVE SIGNALS
# ======================================================================

def add_relative_features(
    df
):

    df = df.copy()

    df[
        "week_start"
    ] = pd.to_datetime(
        df["week_start"]
    )

    df = df.sort_values(
        [
            "plot_id",
            "orbit",
            "week_start",
        ]
    )

    for column in [
        "vv_median_db",
        "vh_median_db",
        "vv_vh_ratio_median_db",
    ]:

        baseline = (
            df.groupby(
                [
                    "plot_id",
                    "orbit",
                ]
            )[column]
            .transform(
                "median"
            )
        )

        mad = (
            df.groupby(
                [
                    "plot_id",
                    "orbit",
                ]
            )[column]
            .transform(
                lambda x:
                    (
                        x
                        - x.median()
                    )
                    .abs()
                    .median()
            )
        )

        mad = mad.replace(
            0,
            pd.NA,
        )

        df[
            f"{column}_delta_from_plot_median"
        ] = (
            df[column]
            - baseline
        )

        df[
            f"{column}_robust_z"
        ] = (
            df[column]
            - baseline
        ) / (
            1.4826
            * mad
        )

    # --------------------------------------------------------------
    # Approximate 28-day changes.
    # --------------------------------------------------------------

    for value_column, output_column in [
        (
            "vv_median_db",
            "vv_28d_change_db",
        ),
        (
            "vh_median_db",
            "vh_28d_change_db",
        ),
        (
            "vv_vh_ratio_median_db",
            "vv_vh_ratio_28d_change_db",
        ),
    ]:

        df[
            output_column
        ] = np.nan

        for (
            plot_id,
            orbit,
        ), group in df.groupby(
            [
                "plot_id",
                "orbit",
            ]
        ):

            group = group.sort_values(
                "week_start"
            )

            left = group[
                [
                    "week_start",
                    value_column,
                ]
            ].copy()

            right = group[
                [
                    "week_start",
                    value_column,
                ]
            ].rename(
                columns={
                    "week_start":
                        "reference_date",

                    value_column:
                        "reference_value",
                }
            )

            left[
                "target_date"
            ] = (
                left[
                    "week_start"
                ]
                - pd.Timedelta(
                    days=28
                )
            )

            merged = pd.merge_asof(
                left.sort_values(
                    "target_date"
                ),
                right.sort_values(
                    "reference_date"
                ),
                left_on="target_date",
                right_on="reference_date",
                direction="nearest",
                tolerance=pd.Timedelta(
                    days=14
                ),
            )

            merged[
                "change"
            ] = (
                merged[
                    value_column
                ]
                -
                merged[
                    "reference_value"
                ]
            )

            for _, row in merged.iterrows():

                mask = (
                    (
                        df["plot_id"]
                        == plot_id
                    )
                    &
                    (
                        df["orbit"]
                        == orbit
                    )
                    &
                    (
                        df["week_start"]
                        == row[
                            "week_start"
                        ]
                    )
                )

                df.loc[
                    mask,
                    output_column,
                ] = row[
                    "change"
                ]

    # Useful composite radar-moisture-change score.
    df[
        "sar_moisture_change_score"
    ] = (
        -df[
            "vv_28d_change_db"
        ].astype(float)
        * 0.5
        -
        df[
            "vh_28d_change_db"
        ].astype(float)
        * 0.5
    )

    return df


# ======================================================================
# RESUME
# ======================================================================

def load_completed_weeks():

    if not os.path.exists(
        OUT_PATH
    ):
        return set()

    try:
        existing = pd.read_csv(
            OUT_PATH,
            usecols=[
                "plot_id",
                "week_start",
                "orbit",
            ],
        )

        return set(
            zip(
                existing[
                    "plot_id"
                ].astype(str),

                existing[
                    "week_start"
                ].astype(str),

                existing[
                    "orbit"
                ].astype(str),
            )
        )

    except Exception:
        return set()


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 76)
    print(
        "KIAAR — STEP 02d"
    )
    print(
        "Weekly Sentinel-1 SAR enrichment"
    )
    print("=" * 76)

    if not os.path.exists(
        PLOTS_PATH
    ):
        raise FileNotFoundError(
            PLOTS_PATH
        )

    ee.Initialize(
        project=PROJECT_ID
    )

    plots = gpd.read_file(
        PLOTS_PATH
    )

    fc = build_plot_feature_collection(
        plots
    )

    # --------------------------------------------------------------
    # Build orbit-specific collections.
    # --------------------------------------------------------------

    collections = {}

    for orbit in [
        "ASCENDING",
        "DESCENDING",
    ]:

        col = build_s1_collection(
            fc,
            orbit,
        )

        count = (
            col.size()
            .getInfo()
        )

        print(
            f"{orbit}: "
            f"{count} scenes"
        )

        if count > 0:
            collections[
                orbit
            ] = col

    if not collections:

        raise RuntimeError(
            "No Sentinel-1 scenes found."
        )

    print()
    print(
        "Orbit strategy:"
    )

    for orbit, col in collections.items():

        print(
            f"  {orbit}: "
            f"weekly composites"
        )

    completed = (
        load_completed_weeks()
    )

    print()
    print(
        f"Existing weekly plot/orbit "
        f"records: {len(completed):,}"
    )

    fields = [
        "plot_id",
        "week_start",
        "week_end",
        "orbit",
        "scene_count",
        "vv_mean_db",
        "vv_median_db",
        "vh_mean_db",
        "vh_median_db",
        "vv_vh_ratio_mean_db",
        "vv_vh_ratio_median_db",
        "valid_pixel_count",
    ]

    write_header = not os.path.exists(
        OUT_PATH
    )

    with open(
        OUT_PATH,
        "a",
        newline="",
        encoding="utf-8",
    ) as output:

        writer = csv.DictWriter(
            output,
            fieldnames=fields,
        )

        if write_header:
            writer.writeheader()

        weeks = list(
            weekly_windows()
        )

        total_jobs = (
            len(weeks)
            *
            len(collections)
        )

        job_number = 0

        for orbit, collection in (
            collections.items()
        ):

            for week_start, week_end in weeks:

                job_number += 1

                # Skip only if ALL plots for this week/orbit were
                # already successfully written.
                existing_for_week = sum(
                    1
                    for plot_id in plots[
                        "plot_id"
                    ].astype(str)
                    if (
                        plot_id,
                        week_start.strftime(
                            "%Y-%m-%d"
                        ),
                        orbit,
                    )
                    in completed
                )

                if existing_for_week == len(
                    plots
                ):

                    print(
                        f"[{job_number}/{total_jobs}] "
                        f"{orbit} "
                        f"{week_start.date()} "
                        f"already complete"
                    )
                    continue

                try:

                    rows = fetch_week(
                        collection,
                        fc,
                        week_start,
                        week_end,
                    )

                    for row in rows:
                        writer.writerow(
                            row
                        )

                    output.flush()

                    print(
                        f"[{job_number}/{total_jobs}] "
                        f"{orbit} "
                        f"{week_start.date()} "
                        f"→ "
                        f"{len(rows)} plots"
                    )

                except Exception as exc:

                    print(
                        f"[{job_number}/{total_jobs}] "
                        f"{orbit} "
                        f"{week_start.date()} "
                        f"FAILED: {exc}"
                    )

    # --------------------------------------------------------------
    # Post-process the complete weekly file.
    # --------------------------------------------------------------

    result = pd.read_csv(
        OUT_PATH,
        low_memory=False,
    )

    result[
        "plot_id"
    ] = result[
        "plot_id"
    ].astype(str)

    result = add_relative_features(
        result
    )

    result.to_csv(
        OUT_PATH,
        index=False,
    )

    print()
    print("=" * 76)
    print(
        "STEP 02d COMPLETED"
    )
    print("=" * 76)

    print(
        f"Output: {OUT_PATH}"
    )

    print(
        f"Rows: {len(result):,}"
    )

    print(
        f"Plots: "
        f"{result['plot_id'].nunique()}"
    )

    print(
        f"Orbit(s): "
        f"{', '.join(sorted(result['orbit'].dropna().unique()))}"
    )

    print(
        f"Weekly dates: "
        f"{result['week_start'].nunique()}"
    )

    print()
    print(
        result.groupby(
            "orbit"
        ).size()
    )


if __name__ == "__main__":
    main()