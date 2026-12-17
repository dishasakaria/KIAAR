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

OUT = PROC / "disha_chirps_features.csv"


# ============================================================
# SETTINGS
# ============================================================

PROJECT = "utopian-bonito-467617-p4"

CHIRPS = "UCSB-CHG/CHIRPS/DAILY"

START_YEAR = 2019
END_YEAR = 2025

RAIN_THRESHOLD_MM = 1.0

SCALE = 5000


# ============================================================
# INITIALIZE EARTH ENGINE
# ============================================================

print(
    f"Initializing Earth Engine with project {PROJECT}..."
)

ee.Initialize(
    project=PROJECT
)


# ============================================================
# LOAD CANONICAL PLOTS
# ============================================================

print(
    "\nLoading canonical plot geometry..."
)

with open(
    PLOTS,
    "r",
    encoding="utf-8"
) as f:

    geojson = json.load(f)


features = geojson[
    "features"
]


if len(features) != 80:

    raise RuntimeError(
        f"Expected 80 plots, found {len(features)}"
    )


plot_features = []


for feature in features:

    props = feature.get(
        "properties",
        {}
    )

    plot_id = props.get(
        "plot_id"
    )

    if plot_id is None:

        raise RuntimeError(
            "Plot is missing plot_id."
        )


    geom = feature.get(
        "geometry"
    )

    if not geom:

        raise RuntimeError(
            f"Missing geometry for {plot_id}"
        )


    geom_type = geom.get(
        "type"
    )

    coordinates = geom.get(
        "coordinates"
    )


    if geom_type == "Polygon":

        coords = [
            [
                [
                    float(coord[0]),
                    float(coord[1])
                ]
                for coord in ring
            ]
            for ring in coordinates
        ]

        ee_geometry = ee.Geometry.Polygon(
            coords,
            proj="EPSG:4326",
            geodesic=False
        )


    elif geom_type == "MultiPolygon":

        polygons = []

        for polygon in coordinates:

            rings = [
                [
                    [
                        float(coord[0]),
                        float(coord[1])
                    ]
                    for coord in ring
                ]
                for ring in polygon
            ]

            polygons.append(
                rings
            )

        ee_geometry = ee.Geometry.MultiPolygon(
            polygons,
            proj="EPSG:4326",
            geodesic=False
        )


    else:

        raise RuntimeError(
            f"Unsupported geometry type "
            f"{geom_type} for {plot_id}"
        )


    plot_features.append(
        ee.Feature(
            ee_geometry,
            {
                "plot_id":
                    str(plot_id)
            }
        )
    )


plots = ee.FeatureCollection(
    plot_features
)


print(
    "Canonical plots:",
    len(plot_features)
)


# ============================================================
# LOAD THERMAL OBSERVATIONS
# ============================================================

print(
    "\nLoading thermal observation dates..."
)

thermal = pd.read_csv(
    THERMAL,
    low_memory=False,
    usecols=[
        "plot_id",
        "acquisition_date"
    ]
)


thermal["plot_id"] = (
    thermal["plot_id"]
    .astype(str)
    .str.strip()
)


thermal["acquisition_date"] = pd.to_datetime(
    thermal["acquisition_date"],
    errors="coerce"
)


thermal = thermal.dropna(
    subset=[
        "plot_id",
        "acquisition_date"
    ]
).copy()


thermal["thermal_date"] = (
    thermal["acquisition_date"]
    .dt.normalize()
)


thermal = (
    thermal[
        [
            "plot_id",
            "thermal_date"
        ]
    ]
    .drop_duplicates()
    .sort_values(
        [
            "thermal_date",
            "plot_id"
        ]
    )
    .reset_index(drop=True)
)


print(
    "Thermal observations:",
    len(thermal)
)

print(
    "Thermal plots:",
    thermal["plot_id"].nunique()
)


# ============================================================
# CHIRPS DAILY EXTRACTION FUNCTION
# ============================================================

def extract_year(year):

    print(
        f"\n=== CHIRPS {year} ==="
    )

    start = f"{year}-01-01"
    end = f"{year + 1}-01-01"

    collection = (
        ee.ImageCollection(
            CHIRPS
        )
        .filterDate(
            start,
            end
        )
        .select(
            "precipitation"
        )
    )

    count = collection.size().getInfo()

    print(
        "CHIRPS scenes:",
        count
    )

    daily_rows = []

    image_list = collection.toList(count)

    # --------------------------------------------------------
    # Use plot CENTROIDS.
    #
    # CHIRPS is much coarser than our individual farm plots.
    # A centroid-pixel extraction is therefore more stable
    # than trying to average a tiny polygon.
    # --------------------------------------------------------

    centroid_features = plots.map(
        lambda feature:
            ee.Feature(
                feature.geometry().centroid(
                    maxError=100
                )
            ).set(
                "plot_id",
                feature.get("plot_id")
            )
    )

    for i in range(count):

        image = ee.Image(
            image_list.get(i)
        )

        date_string = (
            image.date()
            .format(
                "YYYY-MM-dd"
            )
            .getInfo()
        )

        sampled = image.sampleRegions(
            collection=centroid_features,
            scale=SCALE,
            geometries=False
        )

        info = sampled.getInfo()

        for feature in info.get(
            "features",
            []
        ):

            props = feature.get(
                "properties",
                {}
            )

            plot_id = props.get(
                "plot_id"
            )

            precipitation = props.get(
                "precipitation"
            )

            if plot_id is None:
                continue

            daily_rows.append(
                {
                    "plot_id":
                        str(plot_id),

                    "date":
                        pd.to_datetime(
                            date_string
                        ),

                    "precipitation":
                        (
                            float(
                                precipitation
                            )
                            if precipitation is not None
                            else None
                        )
                }
            )

        if (
            i == 0
            or (i + 1) % 20 == 0
            or i == count - 1
        ):

            print(
                f"  Processed "
                f"{i + 1}/{count} days"
            )

    return pd.DataFrame(
        daily_rows
    )

# ============================================================
# EXTRACT ALL YEARS
# ============================================================

yearly = []


for year in range(
    START_YEAR,
    END_YEAR + 1
):

    year_df = extract_year(
        year
    )

    if not year_df.empty:

        yearly.append(
            year_df
        )


if not yearly:

    raise RuntimeError(
        "No CHIRPS data returned."
    )


daily = pd.concat(
    yearly,
    ignore_index=True
)


daily = (
    daily
    .drop_duplicates(
        [
            "plot_id",
            "date"
        ]
    )
    .sort_values(
        [
            "plot_id",
            "date"
        ]
    )
    .reset_index(drop=True)
)


print(
    "\n=========================================="
)

print(
    "DAILY CHIRPS TABLE"
)

print(
    "=========================================="
)

print(
    "Rows:",
    len(daily)
)

print(
    "Plots:",
    daily["plot_id"].nunique()
)

print(
    "Date:",
    daily["date"].min(),
    "to",
    daily["date"].max()
)


# ============================================================
# FEATURE CALCULATION
# ============================================================

def calculate_features(
    thermal_date,
    group
):

    prior = group[
        group["date"]
        < thermal_date
    ].copy()


    if prior.empty:

        return {
            "chirps_valid_days_3d": 0,
            "chirps_valid_days_7d": 0,
            "chirps_valid_days_14d": 0,
            "chirps_valid_days_30d": 0,

            "chirps_precip_sum_3d": None,
            "chirps_precip_sum_7d": None,
            "chirps_precip_sum_14d": None,
            "chirps_precip_sum_30d": None,

            "chirps_precip_days_3d": None,
            "chirps_precip_days_7d": None,
            "chirps_precip_days_14d": None,
            "chirps_precip_days_30d": None,

            "chirps_max_daily_precip_7d": None,
            "chirps_max_daily_precip_30d": None,

            "chirps_days_since_rain": None,
            "chirps_consecutive_dry_days": None
        }


    def window(
        days
    ):

        start = (
            thermal_date
            -
            pd.Timedelta(
                days=days
            )
        )

        x = prior[
            prior["date"]
            >= start
        ]["precipitation"]

        return x.dropna()


    x3 = window(3)

    x7 = window(7)

    x14 = window(14)

    x30 = window(30)


    rain_history = prior[
        prior["precipitation"]
        >= RAIN_THRESHOLD_MM
    ]


    if rain_history.empty:

        days_since_rain = None

    else:

        last_rain = (
            rain_history[
                "date"
            ].max()
        )

        days_since_rain = int(
            (
                thermal_date
                -
                last_rain
            ).days
        )


    # --------------------------------------------------------
    # Consecutive dry days.
    # --------------------------------------------------------

    ordered = (
        prior
        .sort_values(
            "date"
        )
        .dropna(
            subset=[
                "precipitation"
            ]
        )
    )


    consecutive_dry = 0


    for value in reversed(
        ordered[
            "precipitation"
        ].tolist()
    ):

        if value < RAIN_THRESHOLD_MM:

            consecutive_dry += 1

        else:

            break


    return {

        "chirps_valid_days_3d":
            int(len(x3)),

        "chirps_valid_days_7d":
            int(len(x7)),

        "chirps_valid_days_14d":
            int(len(x14)),

        "chirps_valid_days_30d":
            int(len(x30)),


        "chirps_precip_sum_3d":
            float(x3.sum())
            if len(x3)
            else None,

        "chirps_precip_sum_7d":
            float(x7.sum())
            if len(x7)
            else None,

        "chirps_precip_sum_14d":
            float(x14.sum())
            if len(x14)
            else None,

        "chirps_precip_sum_30d":
            float(x30.sum())
            if len(x30)
            else None,


        "chirps_precip_days_3d":
            int(
                (
                    x3
                    >= RAIN_THRESHOLD_MM
                ).sum()
            )
            if len(x3)
            else None,

        "chirps_precip_days_7d":
            int(
                (
                    x7
                    >= RAIN_THRESHOLD_MM
                ).sum()
            )
            if len(x7)
            else None,

        "chirps_precip_days_14d":
            int(
                (
                    x14
                    >= RAIN_THRESHOLD_MM
                ).sum()
            )
            if len(x14)
            else None,

        "chirps_precip_days_30d":
            int(
                (
                    x30
                    >= RAIN_THRESHOLD_MM
                ).sum()
            )
            if len(x30)
            else None,


        "chirps_max_daily_precip_7d":
            float(x7.max())
            if len(x7)
            else None,

        "chirps_max_daily_precip_30d":
            float(x30.max())
            if len(x30)
            else None,


        "chirps_days_since_rain":
            days_since_rain,

        "chirps_consecutive_dry_days":
            consecutive_dry
    }


# ============================================================
# GROUP DAILY DATA
# ============================================================

daily_groups = {
    plot_id:
        group
        .sort_values(
            "date"
        )
        .reset_index(drop=True)

    for plot_id, group
    in daily.groupby(
        "plot_id"
    )
}


# ============================================================
# BUILD THERMAL-DATE FEATURES
# ============================================================

print(
    "\nCalculating CHIRPS antecedent features..."
)


rows = []


for i, row in thermal.iterrows():

    plot_id = row[
        "plot_id"
    ]

    thermal_date = row[
        "thermal_date"
    ]


    group = daily_groups.get(
        plot_id
    )


    if group is None:

        features = {
            "chirps_valid_days_3d": 0,
            "chirps_valid_days_7d": 0,
            "chirps_valid_days_14d": 0,
            "chirps_valid_days_30d": 0,

            "chirps_precip_sum_3d": None,
            "chirps_precip_sum_7d": None,
            "chirps_precip_sum_14d": None,
            "chirps_precip_sum_30d": None,

            "chirps_precip_days_3d": None,
            "chirps_precip_days_7d": None,
            "chirps_precip_days_14d": None,
            "chirps_precip_days_30d": None,

            "chirps_max_daily_precip_7d": None,
            "chirps_max_daily_precip_30d": None,

            "chirps_days_since_rain": None,
            "chirps_consecutive_dry_days": None
        }

    else:

        features = calculate_features(
            thermal_date,
            group
        )


    rows.append(
        {
            "plot_id":
                plot_id,

            "thermal_date":
                thermal_date,

            **features
        }
    )


    if (
        i == 0
        or (i + 1) % 250 == 0
        or i == len(thermal) - 1
    ):

        print(
            f"  Processed "
            f"{i + 1}/"
            f"{len(thermal)}"
        )


out = pd.DataFrame(
    rows
)


# ============================================================
# VALIDATION
# ============================================================

print(
    "\n=========================================="
)

print(
    "CHIRPS FEATURE VALIDATION"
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


feature_cols = [
    c
    for c in out.columns
    if c.startswith("chirps_")
]


print(
    "\nFeature availability:"
)

print(
    out[
        feature_cols
    ]
    .notna()
    .sum()
    .to_string()
)


print(
    "\nSelected summaries:"
)

print(
    out[
        [
            "chirps_precip_sum_3d",
            "chirps_precip_sum_7d",
            "chirps_precip_sum_14d",
            "chirps_precip_sum_30d",
            "chirps_precip_days_7d",
            "chirps_max_daily_precip_7d",
            "chirps_days_since_rain",
            "chirps_consecutive_dry_days"
        ]
    ]
    .describe()
    .to_string()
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