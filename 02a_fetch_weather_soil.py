"""
KIAAR — Step 02a
Fetch historical NASA POWER weather and SoilGrids soil properties.

SOIL STRATEGY
-------------
The SoilGrids REST API is currently unavailable/paused.

This implementation uses the official SoilGrids WCS service instead.

For each soil property:
    - obtain the official SoilGrids "mean" prediction
    - for 0-5 cm, 5-15 cm and 15-30 cm
    - request a small geographic subset covering all KIAAR plots
    - extract the raster value at each plot centroid
    - convert SoilGrids stored integer units to conventional units
    - calculate a thickness-weighted 0-30 cm value

IMPORTANT
---------
The final soil_properties.csv is written ONLY after:
    1. all expected plots are present
    2. all eight soil properties are present
    3. no value is NaN
    4. no value is infinite
    5. all values pass basic physical sanity checks

The old REST-generated file is backed up before replacement.

Output:
    data/processed/weather_daily.csv
    data/processed/soil_properties.csv

Intermediate WCS rasters:
    data/processed/soilgrids_wcs/
"""

import os
import shutil
import time
from io import BytesIO

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import rasterio
from rasterio.io import MemoryFile


# ============================================================
# PATHS
# ============================================================

PLOTS_PATH = "data/processed/plots_master.gpkg"
OUT_DIR = "data/processed"
WCS_DIR = os.path.join(OUT_DIR, "soilgrids_wcs")

WEATHER_PATH = os.path.join(OUT_DIR, "weather_daily.csv")
SOIL_PATH = os.path.join(OUT_DIR, "soil_properties.csv")

BACKUP_SOIL_PATH = os.path.join(
    OUT_DIR,
    "soil_properties_rest_backup.csv"
)


# ============================================================
# WEATHER CONFIGURATION
# ============================================================

WEATHER_START = "20190101"
WEATHER_END = "20251231"

NASA_POWER_URL = (
    "https://power.larc.nasa.gov/api/temporal/daily/point"
)

NASA_POWER_PARAMS = [
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "PRECTOTCORR",
    "WS2M",
    "ALLSKY_SFC_SW_DWN",
    "PS",
]


# ============================================================
# SOILGRIDS CONFIGURATION
# ============================================================

SOILGRIDS_PROPERTIES = [
    "phh2o",
    "soc",
    "clay",
    "sand",
    "silt",
    "bdod",
    "cec",
    "nitrogen",
]

DEPTHS = [
    ("0-5cm", 5),
    ("5-15cm", 10),
    ("15-30cm", 15),
]

# SoilGrids maps use the official "mean" prediction.
QUANTILE = "mean"

# SoilGrids official conversion factors.
# Source:
# https://docs.isric.org/globaldata/soilgrids/SoilGrids_faqs_01.html

SOILGRIDS_SCALE = {
    "phh2o": 10,
    "soc": 10,
    "clay": 10,
    "sand": 10,
    "silt": 10,
    "bdod": 100,
    "cec": 10,
    "nitrogen": 100,
}


# SoilGrids WCS.
WCS_BASE = (
    "https://maps.isric.org/mapserv"
)

# SoilGrids officially supports EPSG:4326 for WCS access.
SUBSETTING_CRS = (
    "http://www.opengis.net/def/crs/EPSG/0/4326"
)

OUTPUT_CRS = (
    "http://www.opengis.net/def/crs/EPSG/0/4326"
)


# Add a small geographic margin around the plot extent.
# This ensures edge pixels are included.
BBOX_MARGIN_DEG = 0.01


# ============================================================
# HTTP SESSION
# ============================================================

def build_session():

    session = requests.Session()

    session.headers.update({
        "User-Agent": "KIAAR-research-pipeline/1.0"
    })

    return session


# ============================================================
# NASA POWER
# ============================================================

def fetch_nasa_power(
    session,
    lat,
    lon
):

    params = {
        "parameters": ",".join(NASA_POWER_PARAMS),
        "community": "AG",
        "longitude": float(lon),
        "latitude": float(lat),
        "start": WEATHER_START,
        "end": WEATHER_END,
        "format": "JSON",
    }

    response = session.get(
        NASA_POWER_URL,
        params=params,
        timeout=120,
    )

    response.raise_for_status()

    data = response.json()["properties"]["parameter"]

    df = pd.DataFrame(data)

    df.index = pd.to_datetime(
        df.index,
        format="%Y%m%d"
    )

    df.index.name = "date"

    df = df.replace(
        -999,
        np.nan
    )

    return df.reset_index()


# ============================================================
# SOILGRIDS WCS
# ============================================================

def build_wcs_url(
    property_name,
    depth,
    west,
    south,
    east,
    north
):

    coverage_id = (
        f"{property_name}_{depth}_{QUANTILE}"
    )

    params = [
        ("map", f"/map/{property_name}.map"),
        ("SERVICE", "WCS"),
        ("VERSION", "2.0.1"),
        ("REQUEST", "GetCoverage"),
        ("COVERAGEID", coverage_id),
        ("FORMAT", "GEOTIFF_INT16"),

        ("SUBSET", f"X({west},{east})"),
        ("SUBSET", f"Y({south},{north})"),

        ("SUBSETTINGCRS", SUBSETTING_CRS),
        ("OUTPUTCRS", OUTPUT_CRS),
    ]

    # Build manually so repeated SUBSET parameters survive.
    query = "&".join(
        f"{key}={value}"
        for key, value in params
    )

    return f"{WCS_BASE}?{query}"


def fetch_wcs_raster(
    session,
    property_name,
    depth,
    bbox
):

    west, south, east, north = bbox

    url = build_wcs_url(
        property_name,
        depth,
        west,
        south,
        east,
        north,
    )

    print(
        f"  WCS: {property_name} / {depth}"
    )

    response = session.get(
        url,
        timeout=180,
    )

    response.raise_for_status()

    content_type = response.headers.get(
        "Content-Type",
        ""
    ).lower()

    if "xml" in content_type:
        raise RuntimeError(
            "SoilGrids WCS returned XML instead "
            "of a GeoTIFF. The server may have "
            "rejected the request."
        )

    return MemoryFile(
        BytesIO(response.content)
    )


# ============================================================
# RASTER EXTRACTION
# ============================================================

def sample_raster(
    memory_file,
    points
):

    with memory_file.open() as src:

        values = []

        for lon, lat in points:

            sample = next(
                src.sample(
                    [(float(lon), float(lat))],
                    indexes=1,
                )
            )[0]

            nodata = src.nodata

            if nodata is not None:
                if sample == nodata:
                    values.append(np.nan)
                    continue

            if np.ma.is_masked(sample):
                values.append(np.nan)
                continue

            values.append(float(sample))

    return values


# ============================================================
# SOIL DATA COLLECTION
# ============================================================

def collect_soil_data(
    plots,
    session
):

    required_columns = [
        "plot_id",
        "centroid_lat",
        "centroid_lon",
    ]

    missing = [
        c
        for c in required_columns
        if c not in plots.columns
    ]

    if missing:
        raise RuntimeError(
            f"plots_master.gpkg is missing required "
            f"columns: {missing}"
        )

    # --------------------------------------------------------
    # Validate plot IDs
    # --------------------------------------------------------

    if plots["plot_id"].isna().any():

        raise RuntimeError(
            "One or more plots have missing plot_id."
        )

    if plots["plot_id"].duplicated().any():

        duplicates = plots.loc[
            plots["plot_id"].duplicated(),
            "plot_id"
        ].tolist()

        raise RuntimeError(
            f"Duplicate plot IDs found: {duplicates}"
        )

    # --------------------------------------------------------
    # Validate coordinates
    # --------------------------------------------------------

    if plots[
        ["centroid_lat", "centroid_lon"]
    ].isna().any().any():

        raise RuntimeError(
            "One or more plots have missing "
            "centroid coordinates."
        )

    # --------------------------------------------------------
    # Expected plot list
    # --------------------------------------------------------

    expected_plot_ids = (
        plots["plot_id"]
        .astype(str)
        .tolist()
    )

    print(
        f"\nValidated {len(expected_plot_ids)} "
        f"plot records."
    )

    # --------------------------------------------------------
    # Geographic bounding box
    # --------------------------------------------------------

    west = (
        plots["centroid_lon"].min()
        - BBOX_MARGIN_DEG
    )

    east = (
        plots["centroid_lon"].max()
        + BBOX_MARGIN_DEG
    )

    south = (
        plots["centroid_lat"].min()
        - BBOX_MARGIN_DEG
    )

    north = (
        plots["centroid_lat"].max()
        + BBOX_MARGIN_DEG
    )

    bbox = (
        west,
        south,
        east,
        north,
    )

    print("\nSoilGrids WCS bounding box:")
    print(f"  west : {west}")
    print(f"  south: {south}")
    print(f"  east : {east}")
    print(f"  north: {north}")

    points = list(
        zip(
            plots["centroid_lon"],
            plots["centroid_lat"],
        )
    )

    # Raw values by property and depth.
    raw = {
        plot_id: {}
        for plot_id in expected_plot_ids
    }

    os.makedirs(
        WCS_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 8 properties × 3 depths = 24 WCS requests
    # --------------------------------------------------------

    total_requests = (
        len(SOILGRIDS_PROPERTIES)
        * len(DEPTHS)
    )

    request_number = 0

    for property_name in SOILGRIDS_PROPERTIES:

        scale = SOILGRIDS_SCALE[
            property_name
        ]

        for depth, depth_weight in DEPTHS:

            request_number += 1

            print(
                f"\n[{request_number}/{total_requests}] "
                f"{property_name} {depth}"
            )

            memory_file = None

            try:

                memory_file = fetch_wcs_raster(
                    session,
                    property_name,
                    depth,
                    bbox,
                )

                raster_values = sample_raster(
                    memory_file,
                    points,
                )

                if len(raster_values) != len(
                    expected_plot_ids
                ):

                    raise RuntimeError(
                        "Raster sampling returned "
                        "the wrong number of values."
                    )

                for plot_id, raw_value in zip(
                    expected_plot_ids,
                    raster_values,
                ):

                    if np.isnan(raw_value):

                        raw[
                            plot_id
                        ][
                            f"{property_name}_{depth}"
                        ] = np.nan

                    else:

                        raw[
                            plot_id
                        ][
                            f"{property_name}_{depth}"
                        ] = (
                            raw_value / scale
                        )

            finally:

                if memory_file is not None:
                    memory_file.close()

            # Small pause between WCS requests.
            time.sleep(1)

    # --------------------------------------------------------
    # Build final table
    # --------------------------------------------------------

    records = []

    for plot_id in expected_plot_ids:

        record = {
            "plot_id": plot_id
        }

        for property_name in SOILGRIDS_PROPERTIES:

            weighted_sum = 0.0
            total_weight = 0.0

            for depth, weight in DEPTHS:

                key = (
                    f"{property_name}_{depth}"
                )

                value = raw[
                    plot_id
                ].get(key)

                if value is None or np.isnan(value):

                    weighted_sum = np.nan
                    break

                weighted_sum += (
                    value * weight
                )

                total_weight += weight

            if np.isnan(weighted_sum):

                record[property_name] = np.nan

            else:

                record[property_name] = (
                    weighted_sum / total_weight
                )

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# VALIDATION
# ============================================================

def validate_soil_dataframe(
    soil,
    expected_plot_ids
):

    expected_columns = [
        "plot_id",
        "phh2o",
        "soc",
        "clay",
        "sand",
        "silt",
        "bdod",
        "cec",
        "nitrogen",
    ]

    print("\nValidating soil dataset...")

    # Column validation
    if list(soil.columns) != expected_columns:

        raise RuntimeError(
            "\nIncorrect soil CSV schema.\n"
            f"Expected: {expected_columns}\n"
            f"Found:    {list(soil.columns)}"
        )

    # Plot count
    if len(soil) != len(expected_plot_ids):

        raise RuntimeError(
            f"Expected {len(expected_plot_ids)} "
            f"soil records but found {len(soil)}."
        )

    # Missing plot IDs
    actual_ids = (
        soil["plot_id"]
        .astype(str)
        .tolist()
    )

    if set(actual_ids) != set(expected_plot_ids):

        missing = sorted(
            set(expected_plot_ids)
            - set(actual_ids)
        )

        extra = sorted(
            set(actual_ids)
            - set(expected_plot_ids)
        )

        raise RuntimeError(
            f"Plot ID mismatch.\n"
            f"Missing: {missing}\n"
            f"Extra: {extra}"
        )

    # Duplicate IDs
    if soil["plot_id"].duplicated().any():

        raise RuntimeError(
            "Duplicate plot IDs found."
        )

    # Numeric columns
    numeric_columns = expected_columns[1:]

    for column in numeric_columns:

        soil[column] = pd.to_numeric(
            soil[column],
            errors="coerce"
        )

    # Missing values
    missing_counts = (
        soil[numeric_columns]
        .isna()
        .sum()
    )

    if missing_counts.any():

        bad = missing_counts[
            missing_counts > 0
        ]

        raise RuntimeError(
            "\nMISSING SoilGrids values detected:\n"
            f"{bad.to_string()}\n\n"
            "The final CSV will NOT be written."
        )

    # Infinite values
    if np.isinf(
        soil[numeric_columns].to_numpy()
    ).any():

        raise RuntimeError(
            "Infinite soil values detected."
        )

    # --------------------------------------------------------
    # Physical sanity checks
    # --------------------------------------------------------

    checks = {
        "phh2o": (
            soil["phh2o"].between(2, 12)
        ),
        "soc": (
            soil["soc"] >= 0
        ),
        "clay": (
            soil["clay"].between(0, 100)
        ),
        "sand": (
            soil["sand"].between(0, 100)
        ),
        "silt": (
            soil["silt"].between(0, 100)
        ),
        "bdod": (
            soil["bdod"].between(0.5, 2.5)
        ),
        "cec": (
            soil["cec"] >= 0
        ),
        "nitrogen": (
            soil["nitrogen"] >= 0
        ),
    }

    for column, valid in checks.items():

        if not valid.all():

            bad_ids = soil.loc[
                ~valid,
                "plot_id"
            ].tolist()

            raise RuntimeError(
                f"Sanity check failed for "
                f"{column}: {bad_ids}"
            )

    # Texture closure check.
    texture_sum = (
        soil["clay"]
        + soil["sand"]
        + soil["silt"]
    )

    # SoilGrids models texture compositionally,
    # but after aggregation and conversion we allow
    # a small tolerance around 100%.
    if not texture_sum.between(
        98,
        102
    ).all():

        bad = soil.loc[
            ~texture_sum.between(98, 102),
            [
                "plot_id",
                "clay",
                "sand",
                "silt",
            ],
        ].copy()

        bad["texture_sum"] = (
            bad["clay"]
            + bad["sand"]
            + bad["silt"]
        )

        raise RuntimeError(
            "\nTexture fractions failed "
            "98-102% closure:\n"
            f"{bad.to_string(index=False)}"
        )

    print(
        "Validation PASSED."
    )

    print(
        f"  plots       : {len(soil)}"
    )

    print(
        f"  properties  : {len(numeric_columns)}"
    )

    print(
        "  missing     : 0"
    )

    print(
        "  infinite    : 0"
    )

    return soil


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("KIAAR — STEP 02a")
    print("Weather + SoilGrids WCS")
    print("=" * 70)

    os.makedirs(
        OUT_DIR,
        exist_ok=True
    )

    plots = gpd.read_file(
        PLOTS_PATH
    )

    session = build_session()

    # ========================================================
    # WEATHER
    # ========================================================

    if os.path.exists(WEATHER_PATH):

        print(
            f"\n{WEATHER_PATH} already exists "
            "— skipping weather fetch."
        )

    else:

        print(
            "\nFetching NASA POWER weather "
            "per village..."
        )

        village_centroids = (
            plots.groupby(
                "village"
            )[
                [
                    "centroid_lat",
                    "centroid_lon",
                ]
            ]
            .mean()
            .reset_index()
        )

        weather_frames = []

        for _, row in village_centroids.iterrows():

            print(
                f"  {row['village']} "
                f"({row['centroid_lat']:.6f}, "
                f"{row['centroid_lon']:.6f})"
            )

            wdf = fetch_nasa_power(
                session,
                row["centroid_lat"],
                row["centroid_lon"],
            )

            wdf.insert(
                0,
                "village",
                row["village"]
            )

            weather_frames.append(wdf)

            time.sleep(1)

        weather = pd.concat(
            weather_frames,
            ignore_index=True
        )

        weather.to_csv(
            WEATHER_PATH,
            index=False
        )

        print(
            f"Wrote {WEATHER_PATH} "
            f"({len(weather)} rows)"
        )

    # ========================================================
    # SOIL
    # ========================================================

    print(
        "\nIMPORTANT:"
    )

    print(
        "The existing REST-based soil CSV will "
        "not be mixed with WCS results."
    )

    print(
        "All plots will be regenerated using "
        "one consistent SoilGrids WCS method."
    )

    soil = collect_soil_data(
        plots,
        session,
    )

    expected_plot_ids = (
        plots["plot_id"]
        .astype(str)
        .tolist()
    )

    soil = validate_soil_dataframe(
        soil,
        expected_plot_ids,
    )

    # ========================================================
    # BACKUP OLD SOIL FILE
    # ========================================================

    if os.path.exists(SOIL_PATH):

        if os.path.exists(BACKUP_SOIL_PATH):

            os.remove(
                BACKUP_SOIL_PATH
            )

        shutil.copy2(
            SOIL_PATH,
            BACKUP_SOIL_PATH
        )

        print(
            f"\nOld soil file backed up to:"
            f"\n{BACKUP_SOIL_PATH}"
        )

    # ========================================================
    # WRITE FINAL CSV
    # ========================================================

    temp_path = (
        SOIL_PATH
        + ".tmp"
    )

    soil.to_csv(
        temp_path,
        index=False,
        float_format="%.10f"
    )

    # Atomic replacement after validation.
    os.replace(
        temp_path,
        SOIL_PATH
    )

    print(
        f"\nFINAL soil dataset written:"
        f"\n{SOIL_PATH}"
    )

    print(
        "\nKIAAR Step 02a completed successfully."
    )


if __name__ == "__main__":
    main()