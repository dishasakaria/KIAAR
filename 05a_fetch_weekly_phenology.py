"""
KIAAR — Step 05a
Weekly Sentinel-2 phenology data for crop-cycle inference.

Purpose:
    Produce a higher-temporal-resolution NDVI/NDWI series specifically
    for crop-cycle detection.

This does NOT replace:
    data/processed/ndvi_ndwi_monthly.csv

The existing monthly dataset remains the official input for 02c/03b.

This weekly dataset is used only to estimate:
    - crop establishment
    - rapid canopy development
    - maturity
    - harvest/crop-cycle transitions

Sentinel-2:
    COPERNICUS/S2_SR_HARMONIZED

Cloud masking:
    COPERNICUS/S2_CLOUD_PROBABILITY

Cloud probability threshold:
    40%

Indices:
    NDVI = (NIR - RED) / (NIR + RED)
    NDWI = (GREEN - NIR) / (GREEN + NIR)

Output:
    data/processed/ndvi_ndwi_weekly_phenology.csv
"""

import csv
import os

import ee
import geopandas as gpd
import pandas as pd
from shapely import force_2d


PROJECT_ID = "utopian-bonito-467617-p4"

PLOTS_PATH = (
    "data/processed/plots_master.gpkg"
)

OUT_PATH = (
    "data/processed/"
    "ndvi_ndwi_weekly_phenology.csv"
)

START_DATE = "2019-01-01"
END_DATE = "2025-12-31"

S2_COLLECTION = (
    "COPERNICUS/S2_SR_HARMONIZED"
)

CLOUD_COLLECTION = (
    "COPERNICUS/S2_CLOUD_PROBABILITY"
)

CLOUD_THRESHOLD = 40

SCALE = 10


def build_plot_feature_collection(
    plots
):

    plots_wgs84 = plots.to_crs(4326)

    features = []

    for _, row in plots_wgs84.iterrows():

        geom_2d = force_2d(
            row.geometry
        )

        geom = ee.Geometry(
            geom_2d.__geo_interface__
        )

        feature = ee.Feature(
            geom,
            {
                "plot_id": str(
                    row["plot_id"]
                )
            },
        )

        features.append(feature)

    return ee.FeatureCollection(
        features
    )


def mask_clouds(image):

    cloud_probability = (
        ee.Image(
            image.get("cloud_mask")
        )
        .select("probability")
    )

    clear = (
        cloud_probability
        .lt(CLOUD_THRESHOLD)
    )

    # Also remove opaque/cirrus clouds where
    # QA60 is available.
    qa = image.select("QA60")

    cloud_bit = 1 << 10
    cirrus_bit = 1 << 11

    qa_clear = (
        qa.bitwiseAnd(cloud_bit)
        .eq(0)
        .And(
            qa.bitwiseAnd(cirrus_bit)
            .eq(0)
        )
    )

    return (
        image
        .updateMask(clear)
        .updateMask(qa_clear)
        .divide(10000)
    )


def add_indices(image):

    ndvi = (
        image
        .normalizedDifference(
            ["B8", "B4"]
        )
        .rename("NDVI")
    )

    ndwi = (
        image
        .normalizedDifference(
            ["B3", "B8"]
        )
        .rename("NDWI")
    )

    return image.addBands(
        [ndvi, ndwi]
    )


def make_joined_collection(
    start,
    end
):

    s2 = (
        ee.ImageCollection(
            S2_COLLECTION
        )
        .filterDate(
            start,
            end
        )
        .filterBounds(
            ee.FeatureCollection(
                []
            )
        )
    )

    # The spatial filter is added by the caller.
    return s2


def fetch_week(
    fc,
    start_date
):

    start = ee.Date(
        start_date
    )

    end = start.advance(
        7,
        "day"
    )

    s2 = (
        ee.ImageCollection(
            S2_COLLECTION
        )
        .filterDate(
            start,
            end
        )
        .filterBounds(fc)
    )

    cloud = (
        ee.ImageCollection(
            CLOUD_COLLECTION
        )
        .filterDate(
            start,
            end
        )
        .filterBounds(fc)
    )

    # Match Sentinel-2 SR images with their
    # corresponding cloud-probability images.
    joined = ee.Join.saveFirst(
        "cloud_mask"
    ).apply(
        primary=s2,
        secondary=cloud,
        condition=ee.Filter.equals(
            leftField="system:index",
            rightField="system:index",
        ),
    )

    joined = (
        ee.ImageCollection(joined)
        .filter(
            ee.Filter.notNull(
                ["cloud_mask"]
            )
        )
        .map(mask_clouds)
        .map(add_indices)
    )

    count = joined.size().getInfo()

    if count == 0:

        return []

    composite = (
        joined
        .select(
            ["NDVI", "NDWI"]
        )
        .median()
    )

    reducer = (
        ee.Reducer.mean()
        .combine(
            reducer2=ee.Reducer.count(),
            sharedInputs=True,
        )
    )

    stats = composite.reduceRegions(
        collection=fc,
        reducer=reducer,
        scale=SCALE,
        tileScale=4,
    )

    features = (
        stats
        .getInfo()
        ["features"]
    )

    rows = []

    for feature in features:

        props = feature[
            "properties"
        ]

        rows.append(
            {
                "week_start": start_date,
                "plot_id": props.get(
                    "plot_id"
                ),
                "ndvi_mean": props.get(
                    "NDVI_mean"
                ),
                "ndvi_count": props.get(
                    "NDVI_count"
                ),
                "ndwi_mean": props.get(
                    "NDWI_mean"
                ),
                "ndwi_count": props.get(
                    "NDWI_count"
                ),
                "source_image_count": count,
            }
        )

    return rows


def week_ranges(
    start_date,
    end_date
):

    start = pd.Timestamp(
        start_date
    )

    end = pd.Timestamp(
        end_date
    )

    current = start

    while current < end:

        yield current.strftime(
            "%Y-%m-%d"
        )

        current += pd.Timedelta(
            days=7
        )


def main():

    print(
        "=" * 70
    )

    print(
        "KIAAR — STEP 05a"
    )

    print(
        "Weekly Sentinel-2 phenology"
    )

    print(
        "=" * 70
    )

    print(
        f"Initializing Earth Engine "
        f"with project {PROJECT_ID}..."
    )

    ee.Initialize(
        project=PROJECT_ID
    )

    plots = gpd.read_file(
        PLOTS_PATH
    )

    fc = (
        build_plot_feature_collection(
            plots
        )
    )

    existing = set()

    if os.path.exists(
        OUT_PATH
    ):

        old = pd.read_csv(
            OUT_PATH,
            usecols=[
                "week_start"
            ]
        )

        existing = set(
            old[
                "week_start"
            ]
            .astype(str)
        )

        print(
            f"Found {len(existing)} "
            "weekly periods already fetched."
        )

    fieldnames = [
        "week_start",
        "plot_id",
        "ndvi_mean",
        "ndvi_count",
        "ndwi_mean",
        "ndwi_count",
        "source_image_count",
    ]

    write_header = not os.path.exists(
        OUT_PATH
    )

    weeks = list(
        week_ranges(
            START_DATE,
            END_DATE,
        )
    )

    print(
        f"Total weekly periods: "
        f"{len(weeks)}"
    )

    with open(
        OUT_PATH,
        "a",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        if write_header:
            writer.writeheader()

        for i, week in enumerate(
            weeks,
            start=1,
        ):

            if week in existing:
                continue

            print(
                f"[{i}/{len(weeks)}] "
                f"{week} ...",
                end=" "
            )

            try:

                rows = fetch_week(
                    fc,
                    week
                )

                for row in rows:

                    writer.writerow(
                        row
                    )

                f.flush()

                print(
                    f"{len(rows)} plots"
                )

            except Exception as e:

                print(
                    "FAILED:"
                )

                print(
                    str(e)
                )

    print()
    print(
        f"Done. Written to:"
    )
    print(
        OUT_PATH
    )


if __name__ == "__main__":
    main()