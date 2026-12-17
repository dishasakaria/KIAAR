from pathlib import Path
import csv

import ee
import geopandas as gpd
from shapely import force_2d


# ============================================================
# CONFIG
# ============================================================

PROJECT_ID = "utopian-bonito-467617-p4"

BASE = Path(__file__).resolve().parent

PLOTS_PATH = BASE / "data" / "processed" / "plots_master.gpkg"
OUTPUT_PATH = BASE / "data" / "processed" / "disha_s2_lai_monthly.csv"

START_YEAR = 2019
START_MONTH = 1

END_YEAR = 2025
END_MONTH = 12

CLOUD_PROBABILITY_THRESHOLD = 40


# ============================================================
# HELPERS
# ============================================================

def month_range(start_year, start_month, end_year, end_month):
    y, m = start_year, start_month

    while (y, m) <= (end_year, end_month):
        yield y, m

        m += 1

        if m > 12:
            m = 1
            y += 1


def build_plot_feature_collection(plots):
    plots_wgs84 = plots.to_crs(4326)

    features = []

    for _, row in plots_wgs84.iterrows():
        geom_2d = force_2d(row.geometry)

        geom = ee.Geometry(
            geom_2d.__geo_interface__
        )

        features.append(
            ee.Feature(
                geom,
                {
                    "plot_id": row["plot_id"]
                }
            )
        )

    return ee.FeatureCollection(features)


# ============================================================
# SENTINEL-2 CLOUD PROBABILITY JOIN
# ============================================================

def join_s2_cloud_probability(sr_collection, cloud_collection):

    joined = ee.Join.saveFirst("cloud_probability").apply(
        primary=sr_collection,
        secondary=cloud_collection,
        condition=ee.Filter.equals(
            leftField="system:index",
            rightField="system:index"
        )
    )

    return ee.ImageCollection(joined)


def mask_and_add_lai(image):

    cloud_probability = ee.Image(
        image.get("cloud_probability")
    ).select("probability")

    # Cloud probability mask
    cloud_mask = cloud_probability.lt(
        CLOUD_PROBABILITY_THRESHOLD
    )

    # Sentinel-2 reflectance scaling
    image_scaled = image.divide(10000)

    # Apply cloud mask
    image_scaled = image_scaled.updateMask(
        cloud_mask
    )

    # --------------------------------------------------------
    # EVI
    #
    # EVI = 2.5 * (NIR - RED) /
    #       (NIR + 6*RED - 7.5*BLUE + 1)
    # --------------------------------------------------------

    evi = image_scaled.expression(
        """
        2.5 * (NIR - RED) /
        (NIR + 6 * RED - 7.5 * BLUE + 1)
        """,
        {
            "NIR": image_scaled.select("B8"),
            "RED": image_scaled.select("B4"),
            "BLUE": image_scaled.select("B2"),
        }
    ).rename("EVI")

    # --------------------------------------------------------
    # LAI empirical relationship
    # --------------------------------------------------------

    lai = (
        evi
        .multiply(3.618)
        .subtract(0.118)
        .max(0)
        .rename("LAI")
    )

    return image_scaled.addBands(
        [
            evi,
            lai
        ]
    )


# ============================================================
# MONTHLY LAI EXTRACTION
# ============================================================

def fetch_month_lai(fc, year, month):

    start = ee.Date.fromYMD(
        year,
        month,
        1
    )

    end = start.advance(
        1,
        "month"
    )

    sr = (
        ee.ImageCollection(
            "COPERNICUS/S2_SR_HARMONIZED"
        )
        .filterBounds(fc)
        .filterDate(start, end)
    )

    cloud_probability = (
        ee.ImageCollection(
            "COPERNICUS/S2_CLOUD_PROBABILITY"
        )
        .filterBounds(fc)
        .filterDate(start, end)
    )

    joined = join_s2_cloud_probability(
        sr,
        cloud_probability
    )

    print(
        f"    Sentinel-2 SR scenes: "
        f"{joined.size().getInfo()}"
    )

    if joined.size().getInfo() == 0:
        return []

    processed = joined.map(
        mask_and_add_lai
    )

    composite = (
        processed
        .select("LAI")
        .median()
    )

    reducer = (
        ee.Reducer.mean()
        .combine(
            reducer2=ee.Reducer.count(),
            sharedInputs=True
        )
    )

    stats = composite.reduceRegions(
        collection=fc,
        reducer=reducer,
        scale=10,
        tileScale=4
    )

    rows = []

    for feature in stats.getInfo()["features"]:

        properties = feature["properties"]

        rows.append(
            {
                "plot_id":
                    properties.get("plot_id"),

                "year":
                    year,

                "month":
                    month,

                "lai_mean":
                    properties.get("mean"),

                "lai_count":
                    properties.get("count"),
            }
        )

    return rows


# ============================================================
# MAIN
# ============================================================

def main():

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

    fc = build_plot_feature_collection(
        plots
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "plot_id",
        "year",
        "month",
        "lai_mean",
        "lai_count",
    ]

    # Start fresh intentionally.
    # This avoids carrying over the all-NaN old LAI file.
    with open(
        OUTPUT_PATH,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for year, month in month_range(
            START_YEAR,
            START_MONTH,
            END_YEAR,
            END_MONTH
        ):

            print(
                f"  {year}-{month:02d} ...",
                end=" "
            )

            try:

                rows = fetch_month_lai(
                    fc,
                    year,
                    month
                )

                valid = sum(
                    row["lai_mean"] is not None
                    for row in rows
                )

                for row in rows:
                    writer.writerow(row)

                f.flush()

                print(
                    f"{len(rows)} plots, "
                    f"{valid} valid LAI"
                )

            except Exception as exc:

                print(
                    f"FAILED: {exc}"
                )

    print()
    print(
        f"Finished: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()