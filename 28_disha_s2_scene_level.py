TEST_MODE = False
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

PLOTS_PATH = (
    BASE
    / "data"
    / "processed"
    / "plots_master.gpkg"
)

OUTPUT_PATH = (
    BASE
    / "data"
    / "processed"
    / "disha_s2_scene_level.csv"
)

START_DATE = "2019-01-01"
END_DATE = "2025-12-31"

CLOUD_PROBABILITY_THRESHOLD = 40


# ============================================================
# INITIALIZE
# ============================================================

print(
    f"Initializing Earth Engine "
    f"with project {PROJECT_ID}..."
)

ee.Initialize(
    project=PROJECT_ID
)


# ============================================================
# LOAD PLOTS
# ============================================================

plots = (
    gpd.read_file(PLOTS_PATH)
    .to_crs(4326)
)

print(
    "Plots:",
    len(plots)
)


features = []

for _, row in plots.iterrows():

    geom = ee.Geometry(
        force_2d(
            row.geometry
        ).__geo_interface__
    )

    features.append(
        ee.Feature(
            geom,
            {
                "plot_id": str(
                    row["plot_id"]
                )
            }
        )
    )


fc = ee.FeatureCollection(
    features
)


# ============================================================
# JOIN S2 SR + CLOUD PROBABILITY
# ============================================================

def get_joined_collection(
    start_date,
    end_date
):

    sr = (
        ee.ImageCollection(
            "COPERNICUS/S2_SR_HARMONIZED"
        )
        .filterBounds(fc)
        .filterDate(
            start_date,
            end_date
        )
        .filter(
            ee.Filter.lt(
                "CLOUDY_PIXEL_PERCENTAGE",
                80
            )
        )
    )

    cloud = (
        ee.ImageCollection(
            "COPERNICUS/S2_CLOUD_PROBABILITY"
        )
        .filterBounds(fc)
        .filterDate(
            start_date,
            end_date
        )
    )

    joined = ee.Join.saveFirst(
        "cloud_probability"
    ).apply(
        primary=sr,
        secondary=cloud,
        condition=ee.Filter.equals(
            leftField="system:index",
            rightField="system:index"
        )
    )

    return ee.ImageCollection(
        joined
    )


# ============================================================
# PROCESS ONE IMAGE
# ============================================================

def process_image(image):
    image = ee.Image(image)
    cloud_obj = image.get("cloud_probability")

    cloud_image = ee.Image(
        cloud_obj
    )

    probability = cloud_image.select(
        "probability"
    )

    mask = probability.lt(
        CLOUD_PROBABILITY_THRESHOLD
    )

    sr = (
        image
        .select(
            [
                "B2",
                "B3",
                "B4",
                "B5",
                "B6",
                "B7",
                "B8",
            ]
        )
        .divide(10000)
        .updateMask(mask)
    )

    ndvi = (
        sr.normalizedDifference(
            ["B8", "B4"]
        )
        .rename("NDVI")
    )

    ndwi = (
        sr.normalizedDifference(
            ["B3", "B8"]
        )
        .rename("NDWI")
    )

    ndre_b5 = (
        sr.normalizedDifference(
            ["B8", "B5"]
        )
        .rename("NDRE_B5")
    )

    ndre_b6 = (
        sr.normalizedDifference(
            ["B8", "B6"]
        )
        .rename("NDRE_B6")
    )

    ndre_b7 = (
        sr.normalizedDifference(
            ["B8", "B7"]
        )
        .rename("NDRE_B7")
    )

    evi = sr.expression(
        """
        2.5 * (NIR - RED) /
        (NIR + 6 * RED - 7.5 * BLUE + 1)
        """,
        {
            "NIR": sr.select("B8"),
            "RED": sr.select("B4"),
            "BLUE": sr.select("B2"),
        }
    ).rename("EVI")

    lai = (
        evi
        .multiply(3.618)
        .subtract(0.118)
        .max(0)
        .rename("LAI")
    )

    output = ee.Image.cat(
        [
            ndvi,
            ndwi,
            ndre_b5,
            ndre_b6,
            ndre_b7,
            evi,
            lai,
        ]
    )

    output = output.addBands(
        probability.rename(
            "cloud_probability"
        )
    )

    output = output.copyProperties(
        image,
        [
            "system:index",
            "system:time_start",
            "CLOUDY_PIXEL_PERCENTAGE",
        ]
    )

    return ee.Image(output)


# ============================================================
# REDUCER
# ============================================================

reducer = (
    ee.Reducer.mean()
    .combine(
        reducer2=ee.Reducer.count(),
        sharedInputs=True
    )
)


# ============================================================
# OUTPUT SETUP
# ============================================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

fieldnames = [
    "plot_id",
    "acquisition_date",
    "scene_id",

    "ndvi_mean",
    "ndvi_count",

    "ndwi_mean",
    "ndwi_count",

    "ndre_b5_mean",
    "ndre_b5_count",

    "ndre_b6_mean",
    "ndre_b6_count",

    "ndre_b7_mean",
    "ndre_b7_count",

    "evi_mean",
    "evi_count",

    "lai_mean",
    "lai_count",

    "cloud_probability_mean",
    "cloud_probability_count",

    "scene_cloud_cover",
]


# ============================================================
# RESUME SUPPORT
# ============================================================

existing_scene_ids = set()

if OUTPUT_PATH.exists():

    try:

        with open(
            OUTPUT_PATH,
            "r",
            newline=""
        ) as existing_file:

            reader = csv.DictReader(
                existing_file
            )

            for row in reader:

                scene_id = row.get("scene_id")

                if scene_id:
                    existing_scene_ids.add(
                        scene_id
                    )

        print(
            "Existing completed scenes:",
            len(existing_scene_ids)
        )

    except Exception as exc:

        print(
            "Could not read existing output:",
            exc
        )

        existing_scene_ids = set()


file_exists = OUTPUT_PATH.exists()

with open(
    OUTPUT_PATH,
    "a",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    if not file_exists:
        writer.writeheader()

    # ========================================================
    # YEAR LOOP
    # ========================================================

    for year in range(
        2019,
        2026
    ):

        year_start = f"{year}-01-01"
        year_end = f"{year + 1}-01-01"

        print(
            f"\n=== {year} ==="
        )

        collection = get_joined_collection(
            year_start,
            year_end
        )

        scene_count = collection.size().getInfo()

        print(
            "Scenes:",
            scene_count
        )

        if scene_count == 0:

            continue

        scene_ids = collection.aggregate_array(
            "system:index"
        ).getInfo()
        if TEST_MODE:
            scene_ids = scene_ids[:1]

        for scene_number, scene_id in enumerate(
            scene_ids,
            start=1
        ):
            if scene_id in existing_scene_ids:
                print(
            f"  Scene "
            f"{scene_number}/{scene_count}: "
            f"{scene_id} "
            f"→ already processed, skipping"
                )
                continue
            print(
                f"  Scene "
                f"{scene_number}/{scene_count}: "
                f"{scene_id}"
            )

            image = ee.Image(
                collection
                .filter(
                    ee.Filter.eq(
                        "system:index",
                        scene_id
                    )
                )
                .first()
            )

            processed = process_image(
                image
            )

            # ------------------------------------------------
            # Date
            # ------------------------------------------------

            timestamp = image.get(
                "system:time_start"
            ).getInfo()

            acquisition_date = (
                ee.Date(timestamp)
                .format("YYYY-MM-dd")
                .getInfo()
            )

            # ------------------------------------------------
            # Scene cloud cover
            # ------------------------------------------------

            scene_cloud_cover = image.get(
                "CLOUDY_PIXEL_PERCENTAGE"
            ).getInfo()

            # ------------------------------------------------
            # Reduce all plots
            # ------------------------------------------------

            
            stats = processed.reduceRegions(
                collection=fc,
                reducer=reducer,
                scale=10,
                tileScale=4
            )

            result_features = (
                stats
                .getInfo()
                ["features"]
            )

            rows_written = 0

            for feature in result_features:

                p = feature[
                    "properties"
                ]

                row = {
                    "plot_id":
                        p.get("plot_id"),

                    "acquisition_date":
                        acquisition_date,

                    "scene_id":
                        scene_id,

                    "ndvi_mean":
                        p.get("NDVI_mean"),

                    "ndvi_count":
                        p.get("NDVI_count"),

                    "ndwi_mean":
                        p.get("NDWI_mean"),

                    "ndwi_count":
                        p.get("NDWI_count"),

                    "ndre_b5_mean":
                        p.get("NDRE_B5_mean"),

                    "ndre_b5_count":
                        p.get("NDRE_B5_count"),

                    "ndre_b6_mean":
                        p.get("NDRE_B6_mean"),

                    "ndre_b6_count":
                        p.get("NDRE_B6_count"),

                    "ndre_b7_mean":
                        p.get("NDRE_B7_mean"),

                    "ndre_b7_count":
                        p.get("NDRE_B7_count"),

                    "evi_mean":
                        p.get("EVI_mean"),

                    "evi_count":
                        p.get("EVI_count"),

                    "lai_mean":
                        p.get("LAI_mean"),

                    "lai_count":
                        p.get("LAI_count"),

                    "cloud_probability_mean":
                        p.get(
                            "cloud_probability_mean"
                        ),

                    "cloud_probability_count":
                        p.get(
                            "cloud_probability_count"
                        ),

                    "scene_cloud_cover":
                        scene_cloud_cover,
                }

                writer.writerow(
                    row
                )

                rows_written += 1

            f.flush()

            print(
                "    Plot rows:",
                rows_written
            )


print(
    "\nFinished:"
)

print(
    OUTPUT_PATH
)