"""
======================================================================
KIAAR — STEP 08 v3
Locally Calibrated, VPD-Aware Thermal Stress Model
======================================================================

USES EXISTING LANDSAT OBSERVATIONS
----------------------------------
data/processed/landsat_lst_observations.csv

ADDITIONAL INPUTS
-----------------
data/processed/master_daily.csv
data/processed/plots_master.gpkg

OUTPUTS
-------
data/processed/landsat_thermal_enhanced.csv
data/processed/landsat_cwsi_monthly.csv
data/processed/master_daily.csv

======================================================================

WHY v3?
-------

The previous CWSI calculation used:

    LL = -2 C
    UL = +5 C

and:

    CWSI = (DeltaT - LL) / (UL - LL)

Your actual Landsat observations show DeltaT around +10 C on average,
which causes almost every observation to saturate at CWSI = 1.

This version therefore DOES NOT use those fixed limits as the
authoritative CWSI.

Instead it computes:

    DeltaT = LST - Tair

and models the observed DeltaT distribution against atmospheric
demand (VPD).

A lower thermal envelope represents relatively cool / low-stress
conditions.

An upper thermal envelope represents relatively hot / high-stress
conditions.

The resulting index is:

    relative_cwsi =
        (DeltaT - lower_baseline)
        /
        (upper_baseline - lower_baseline)

then clipped to [0,1].

This is a LOCAL RELATIVE thermal stress index.

It is NOT equivalent to a field-calibrated absolute CWSI unless
well-watered and stressed reference observations are available.

======================================================================

WEATHER SOURCE
--------------

Primary:
    Open-Meteo Historical Weather API
    ECMWF IFS
    ~9 km
    hourly
    available from 2017 onward

Fallback:
    existing Open-Meteo ERA5-Land values already present in the
    Landsat observation file

Additional fallback:
    master_daily T2M / RH2M where available

Variables used:

    temperature_2m
    relative_humidity_2m
    dew_point_2m
    vapour_pressure_deficit
    wind_speed_10m
    surface_pressure
    soil_moisture_0_to_7cm
    soil_moisture_7_to_28cm
    soil_moisture_28_to_100cm

======================================================================

THERMAL QUALITY
---------------

Quality considers:

    thermal uncertainty
    valid thermal pixel count
    Landsat / weather time mismatch
    NDVI canopy state

We do NOT discard every imperfect observation.

Instead:

    high quality       -> full weight
    usable             -> reduced weight
    low quality        -> excluded from baseline fitting
                           but retained in final table

======================================================================

CANOPY STATE
------------

LST is a land-surface temperature, not pure canopy temperature.

Therefore NDVI is used to distinguish:

    sparse / mixed surface
    transitional canopy
    closed canopy

The thermal-stress baseline is preferentially learned from more
closed-canopy observations.

======================================================================

BASELINE METHOD
---------------

For each observation:

    DeltaT = LST - Tair

For the baseline:

    1. filter good thermal observations
    2. prefer NDVI >= MIN_CANOPY_NDVI
    3. divide VPD into bins
    4. calculate lower and upper DeltaT quantiles in each bin
    5. fit robust linear envelopes

Lower envelope:
    approximately 20th percentile

Upper envelope:
    approximately 85th percentile

These are empirical envelopes, NOT physiological constants.

======================================================================
"""

import os
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests


# ======================================================================
# PATHS
# ======================================================================

MASTER_PATH = (
    "data/processed/master_daily.csv"
)

PLOTS_PATH = (
    "data/processed/plots_master.gpkg"
)

LANDSAT_PATH = (
    "data/processed/"
    "landsat_lst_observations.csv"
)

THERMAL_OUTPUT = (
    "data/processed/"
    "landsat_thermal_enhanced.csv"
)

MONTHLY_OUTPUT = (
    "data/processed/"
    "landsat_cwsi_monthly.csv"
)

WEATHER_CACHE_DIR = Path(
    "data/processed/"
    "thermal_weather_ifs"
)


# ======================================================================
# DATE RANGE
# ======================================================================

START_DATE = "2019-01-01"
END_DATE = "2025-12-31"


# ======================================================================
# OPEN-METEO
# ======================================================================

OPEN_METEO_URL = (
    "https://archive-api.open-meteo.com/v1/archive"
)

WEATHER_MODEL = "ecmwf_ifs"

WEATHER_TIMEOUT = 60

MAX_RETRIES = 4

MAX_WEATHER_TIME_OFFSET_HOURS = 1.5


# ======================================================================
# THERMAL QUALITY
# ======================================================================

MAX_LST_UNCERTAINTY_C = 2.0

MIN_THERMAL_PIXELS = 5

VERY_LOW_PIXEL_COUNT = 10


# ======================================================================
# CANOPY QUALITY
# ======================================================================

MIN_CANOPY_NDVI = 0.45

TRANSITION_NDVI = 0.30

# Very sparse observations are retained for reporting, but not used
# to learn the thermal baselines.
BASELINE_MIN_NDVI = 0.45


# ======================================================================
# VPD ENVELOPE
# ======================================================================

MIN_VPD_KPA = 0.05

MAX_VPD_KPA = 5.0

NUMBER_OF_VPD_BINS = 8

LOWER_QUANTILE = 0.20

UPPER_QUANTILE = 0.85

MIN_BIN_OBSERVATIONS = 12


# ======================================================================
# QUALITY WEIGHTS
# ======================================================================

def thermal_quality_weight(
    uncertainty,
    pixel_count,
    time_offset,
    ndvi,
):
    """
    Continuous quality weight, 0..1.

    This avoids throwing away all imperfect observations.
    """

    if pd.isna(
        uncertainty
    ):

        uncertainty_score = 0.5

    else:

        uncertainty_score = np.clip(
            (
                MAX_LST_UNCERTAINTY_C
                - float(uncertainty)
            )
            /
            MAX_LST_UNCERTAINTY_C,
            0.0,
            1.0,
        )

    if pd.isna(
        pixel_count
    ):

        pixel_score = 0.3

    else:

        pixel_score = np.clip(
            float(pixel_count)
            /
            20.0,
            0.0,
            1.0,
        )

    if pd.isna(
        time_offset
    ):

        time_score = 0.5

    else:

        time_score = np.clip(
            1.0
            -
            (
                float(time_offset)
                /
                MAX_WEATHER_TIME_OFFSET_HOURS
            ),
            0.0,
            1.0,
        )

    if pd.isna(
        ndvi
    ):

        canopy_score = 0.5

    elif ndvi >= MIN_CANOPY_NDVI:

        canopy_score = 1.0

    elif ndvi >= TRANSITION_NDVI:

        canopy_score = 0.7

    else:

        canopy_score = 0.4

    return float(
        (
            uncertainty_score
            * 0.35
            +
            pixel_score
            * 0.25
            +
            time_score
            * 0.20
            +
            canopy_score
            * 0.20
        )
    )


# ======================================================================
# REQUEST HELPER
# ======================================================================

def get_json(
    url,
    params,
):

    last_error = None

    for attempt in range(
        1,
        MAX_RETRIES + 1,
    ):

        try:

            response = requests.get(
                url,
                params=params,
                timeout=WEATHER_TIMEOUT,
            )

            response.raise_for_status()

            return response.json()

        except Exception as exc:

            last_error = exc

            if attempt < MAX_RETRIES:

                time.sleep(
                    2 ** attempt
                )

    raise RuntimeError(
        f"Request failed: {last_error}"
    )


# ======================================================================
# WEATHER LOCATIONS
# ======================================================================

def build_weather_locations(
    plots,
):

    if (
        "village" in plots.columns
        and
        "centroid_lat" in plots.columns
        and
        "centroid_lon" in plots.columns
    ):

        locations = (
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

        locations = locations.rename(
            columns={
                "centroid_lat":
                    "latitude",
                "centroid_lon":
                    "longitude",
            }
        )

    else:

        plots = plots.to_crs(4326)

        centroids = (
            plots.geometry
            .centroid
        )

        locations = pd.DataFrame(
            {
                "village":
                    ["all_plots"],

                "latitude":
                    [centroids.y.mean()],

                "longitude":
                    [centroids.x.mean()],
            }
        )

    locations[
        "weather_id"
    ] = (
        locations[
            "village"
        ]
        .astype(str)
        .str.lower()
        .str.replace(
            " ",
            "_",
            regex=False,
        )
    )

    return locations


# ======================================================================
# FETCH IFS WEATHER
# ======================================================================

def fetch_ifs_weather(
    latitude,
    longitude,
    weather_id,
):

    WEATHER_CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_path = (
        WEATHER_CACHE_DIR
        /
        f"{weather_id}_ifs.csv"
    )

    if cache_path.exists():

        print(
            f"  Using IFS cache: "
            f"{cache_path.name}"
        )

        df = pd.read_csv(
            cache_path,
            parse_dates=["time"],
        )

        df["time"] = pd.to_datetime(
            df["time"],
            utc=True,
        )

        return df

    print(
        f"  Downloading ECMWF IFS "
        f"weather for {weather_id}..."
    )

    hourly_variables = [
        "temperature_2m",
        "relative_humidity_2m",
        "dew_point_2m",
        "vapour_pressure_deficit",
        "wind_speed_10m",
        "surface_pressure",
        "soil_moisture_0_to_7cm",
        "soil_moisture_7_to_28cm",
        "soil_moisture_28_to_100cm",
        "et0_fao_evapotranspiration",
        "precipitation",
    ]

    params = {
        "latitude":
            latitude,

        "longitude":
            longitude,

        "start_date":
            START_DATE,

        "end_date":
            END_DATE,

        "hourly":
            ",".join(
                hourly_variables
            ),

        "models":
            WEATHER_MODEL,

        "timezone":
            "GMT",

        "temperature_unit":
            "celsius",

        "wind_speed_unit":
            "ms",

        "precipitation_unit":
            "mm",

        "cell_selection":
            "land",
    }

    payload = get_json(
        OPEN_METEO_URL,
        params,
    )

    hourly = payload.get(
        "hourly"
    )

    if not hourly:

        raise RuntimeError(
            "Open-Meteo returned no hourly "
            f"IFS data for {weather_id}."
        )

    df = pd.DataFrame(
        hourly
    )

    df["time"] = pd.to_datetime(
        df["time"],
        utc=True,
    )

    rename_map = {
        "temperature_2m":
            "ifs_tair_c",

        "relative_humidity_2m":
            "ifs_rh_pct",

        "dew_point_2m":
            "ifs_dewpoint_c",

        "vapour_pressure_deficit":
            "ifs_vpd_kpa",

        "wind_speed_10m":
            "ifs_wind_ms",

        "surface_pressure":
            "ifs_pressure_hpa",

        "soil_moisture_0_to_7cm":
            "ifs_sm_0_7",

        "soil_moisture_7_to_28cm":
            "ifs_sm_7_28",

        "soil_moisture_28_to_100cm":
            "ifs_sm_28_100",

        "et0_fao_evapotranspiration":
            "ifs_et0_mm",

        "precipitation":
            "ifs_precip_mm",
    }

    df = df.rename(
        columns=rename_map
    )

    df.to_csv(
        cache_path,
        index=False,
    )

    print(
        f"  Cached {len(df):,} hourly "
        "weather rows."
    )

    return df


# ======================================================================
# MATCH WEATHER TO LANDSAT OBSERVATION
# ======================================================================

def match_weather(
    obs,
    weather,
):

    obs = obs.copy()

    obs["acquisition_time_utc"] = (
        pd.to_datetime(
            obs[
                "acquisition_time_utc"
            ],
            utc=True,
            errors="coerce",
        )
    )

    weather = weather.copy()

    weather["time"] = pd.to_datetime(
        weather["time"],
        utc=True,
    )

    obs = obs.sort_values(
        "acquisition_time_utc"
    )

    weather = weather.sort_values(
        "time"
    )

    matched = pd.merge_asof(
        obs,
        weather,
        left_on="acquisition_time_utc",
        right_on="time",
        direction="nearest",
        tolerance=pd.Timedelta(
            hours=MAX_WEATHER_TIME_OFFSET_HOURS
        ),
    )

    matched[
        "ifs_weather_offset_hours"
    ] = (
        (
            matched[
                "acquisition_time_utc"
            ]
            -
            matched[
                "time"
            ]
        )
        .abs()
        .dt.total_seconds()
        / 3600.0
    )

    return matched


# ======================================================================
# FIND WATER-BALANCE COLUMNS
# ======================================================================

def find_column(
    columns,
    candidates,
):

    lookup = {
        c.lower():
            c
        for c in columns
    }

    for candidate in candidates:

        if candidate.lower() in lookup:

            return lookup[
                candidate.lower()
            ]

    return None


def attach_water_balance_context(
    obs,
    master,
):

    master = master.copy()

    master["date"] = pd.to_datetime(
        master["date"],
        errors="coerce",
    )

    master["plot_id"] = (
        master["plot_id"]
        .astype(str)
    )

    obs["acquisition_date"] = pd.to_datetime(
        obs[
            "acquisition_date"
        ],
        errors="coerce",
    )

    obs["plot_id"] = (
        obs["plot_id"]
        .astype(str)
    )

    # --------------------------------------------------------------
    # Candidate KIAAR water-balance fields.
    #
    # We dynamically detect whichever fields the current 03d script
    # created, so this enhancement remains compatible with the current
    # pipeline.
    # --------------------------------------------------------------

    water_deficit_col = find_column(
        master.columns,
        [
            "soil_water_deficit_mm",
            "soil_water_depletion_mm",
            "root_zone_depletion_mm",
            "water_deficit_mm",
            "depletion_mm",
            "soil_depletion_mm",
        ],
    )

    soil_storage_col = find_column(
        master.columns,
        [
            "soil_water_storage_mm",
            "root_zone_water_mm",
            "soil_water_mm",
            "water_storage_mm",
        ],
    )

    irrigation_col = find_column(
        master.columns,
        [
            "irrigation_net_mm",
            "irrigation_mm",
            "irrigation_event_mm",
        ],
    )

    rainfall_col = find_column(
        master.columns,
        [
            "PRECTOTCORR",
            "rain_mm",
            "precipitation_mm",
        ],
    )

    cols = [
        "plot_id",
        "date",
    ]

    for column in [
        water_deficit_col,
        soil_storage_col,
        irrigation_col,
        rainfall_col,
    ]:

        if column is not None:
            cols.append(column)

    context = (
        master[
            cols
        ]
        .drop_duplicates(
            [
                "plot_id",
                "date",
            ]
        )
    )

    rename = {}

    if water_deficit_col:

        rename[
            water_deficit_col
        ] = "water_deficit_mm"

    if soil_storage_col:

        rename[
            soil_storage_col
        ] = "soil_storage_mm"

    if irrigation_col:

        rename[
            irrigation_col
        ] = "irrigation_event_mm"

    if rainfall_col:

        rename[
            rainfall_col
        ] = "rainfall_mm"

    context = context.rename(
        columns=rename
    )

    obs = obs.merge(
        context,
        left_on=[
            "plot_id",
            "acquisition_date",
        ],
        right_on=[
            "plot_id",
            "date",
        ],
        how="left",
    )

    if "date" in obs.columns:

        obs = obs.drop(
            columns=["date"]
        )

    obs[
        "water_context_available"
    ] = False

    water_fields = [
        c
        for c in [
            "water_deficit_mm",
            "soil_storage_mm",
            "irrigation_event_mm",
            "rainfall_mm",
        ]
        if c in obs.columns
    ]

    if water_fields:

        obs[
            "water_context_available"
        ] = (
            obs[
                water_fields
            ]
            .notna()
            .any(axis=1)
        )

    return obs


# ======================================================================
# BUILD LOCAL THERMAL FEATURES
# ======================================================================

def build_features(
    obs,
    master,
):

    obs = obs.copy()

    master = master.copy()

    # --------------------------------------------------------------
    # Basic numeric conversion.
    # --------------------------------------------------------------

    numeric_columns = [
        "lst_median_c",
        "lst_mean_c",
        "lst_uncertainty_median_c",
        "thermal_pixel_count",
        "tair_c",
        "delta_t_c",
        "cwsi",
        "ndvi",
        "ndvi_filled",
        "gdd_accumulated",
        "days_since_cycle_onset",
        "growth_stage_code",
    ]

    for column in numeric_columns:

        if column in obs.columns:

            obs[
                column
            ] = pd.to_numeric(
                obs[column],
                errors="coerce",
            )

    # --------------------------------------------------------------
    # Merge current KIAAR daily physiological state.
    # --------------------------------------------------------------

    master[
        "plot_id"
    ] = master[
        "plot_id"
    ].astype(str)

    master[
        "date"
    ] = pd.to_datetime(
        master[
            "date"
        ],
        errors="coerce",
    )

    obs[
        "plot_id"
    ] = obs[
        "plot_id"
    ].astype(str)

    obs[
        "acquisition_date"
    ] = pd.to_datetime(
        obs[
            "acquisition_date"
        ],
        errors="coerce",
    )

    state_columns = [
        "plot_id",
        "date",
        "cycle_id",
        "cycle_type",
        "cycle_qc_status",
        "growth_stage",
        "growth_stage_code",
        "ndvi_filled",
        "gdd_accumulated",
        "days_since_cycle_onset",
        "theta_fc",
        "theta_wp",
    ]

    state_columns = [
        c
        for c in state_columns
        if c in master.columns
    ]

    state = (
        master[
            state_columns
        ]
        .drop_duplicates(
            [
                "plot_id",
                "date",
            ]
        )
    )

    state = state.rename(
        columns={
            c:
                f"state_{c}"
            for c in state.columns
            if c not in [
                "plot_id",
                "date",
            ]
        }
    )

    obs = obs.merge(
        state,
        left_on=[
            "plot_id",
            "acquisition_date",
        ],
        right_on=[
            "plot_id",
            "date",
        ],
        how="left",
    )

    if "date" in obs.columns:

        obs = obs.drop(
            columns=["date"]
        )

    # --------------------------------------------------------------
    # Use NDVI from state.
    # --------------------------------------------------------------

    if (
        "state_ndvi_filled"
        in obs.columns
    ):

        obs[
            "canopy_ndvi"
        ] = obs[
            "state_ndvi_filled"
        ]

    elif (
        "ndvi"
        in obs.columns
    ):

        obs[
            "canopy_ndvi"
        ] = obs[
            "ndvi"
        ]

    else:

        obs[
            "canopy_ndvi"
        ] = np.nan

    # --------------------------------------------------------------
    # Tair.
    # --------------------------------------------------------------

    # IFS is primary, but retain the original weather values.
    obs[
        "tair_selected_c"
    ] = obs[
        "ifs_tair_c"
    ]

    obs[
        "tair_selected_source"
    ] = np.where(
        obs[
            "ifs_tair_c"
        ].notna(),
        "ecmwf_ifs_9km",
        "existing_landsat_weather_fallback",
    )

    fallback = (
        obs[
            "tair_selected_c"
        ].isna()
    )

    if fallback.any():

        obs.loc[
            fallback,
            "tair_selected_c"
        ] = pd.to_numeric(
            obs.loc[
                fallback,
                "tair_c",
            ],
            errors="coerce",
        )

    # --------------------------------------------------------------
    # VPD.
    # --------------------------------------------------------------

    obs[
        "vpd_kpa"
    ] = pd.to_numeric(
        obs.get(
            "ifs_vpd_kpa",
            np.nan,
        ),
        errors="coerce",
    )

    # Fallback VPD calculation.
    vpd_missing = (
        obs[
            "vpd_kpa"
        ].isna()
    )

    if vpd_missing.any():

        T = pd.to_numeric(
            obs.loc[
                vpd_missing,
                "tair_selected_c",
            ],
            errors="coerce",
        )

        RH = pd.to_numeric(
            obs.loc[
                vpd_missing,
                "ifs_rh_pct",
            ],
            errors="coerce",
        )

        es = (
            0.6108
            *
            np.exp(
                (
                    17.27 * T
                )
                /
                (
                    T + 237.3
                )
            )
        )

        ea = (
            es
            *
            RH
            / 100.0
        )

        obs.loc[
            vpd_missing,
            "vpd_kpa"
        ] = (
            es - ea
        )

    obs[
        "vpd_kpa"
    ] = obs[
        "vpd_kpa"
    ].clip(
        MIN_VPD_KPA,
        MAX_VPD_KPA,
    )

    # --------------------------------------------------------------
    # Use IFS soil moisture context.
    # --------------------------------------------------------------

    sm_columns = [
        c
        for c in [
            "ifs_sm_0_7",
            "ifs_sm_7_28",
            "ifs_sm_28_100",
        ]
        if c in obs.columns
    ]

    if sm_columns:

        obs[
            "ifs_rootzone_sm_index"
        ] = (
            obs[
                sm_columns
            ]
            .apply(
                pd.to_numeric,
                errors="coerce",
            )
            .mean(axis=1)
        )

    else:

        obs[
            "ifs_rootzone_sm_index"
        ] = np.nan

    # --------------------------------------------------------------
    # Delta T recomputed with selected IFS air temperature.
    # --------------------------------------------------------------

    obs[
        "delta_t_c"
    ] = (
        obs[
            "lst_median_c"
        ]
        -
        obs[
            "tair_selected_c"
        ]
    )

    # --------------------------------------------------------------
    # Thermal quality weight.
    # --------------------------------------------------------------

    obs[
        "thermal_quality_weight"
    ] = [
        thermal_quality_weight(
            uncertainty,
            pixels,
            time_offset,
            ndvi,
        )
        for uncertainty, pixels,
        time_offset, ndvi
        in zip(
            obs[
                "lst_uncertainty_median_c"
            ],
            obs[
                "thermal_pixel_count"
            ],
            obs[
                "ifs_weather_offset_hours"
            ],
            obs[
                "canopy_ndvi"
            ],
        )
    ]

    # --------------------------------------------------------------
    # Canopy class.
    # --------------------------------------------------------------

    def canopy_class(
        value
    ):

        if pd.isna(value):

            return "unknown"

        if value < TRANSITION_NDVI:

            return "sparse"

        if value < MIN_CANOPY_NDVI:

            return "transition"

        return "closed_canopy"

    obs[
        "thermal_canopy_class"
    ] = obs[
        "canopy_ndvi"
    ].apply(
        canopy_class
    )

    return obs


# ======================================================================
# BUILD REFERENCE SET
# ======================================================================

def select_baseline_observations(
    obs,
):

    # --------------------------------------------------------------
    # General thermal quality.
    # --------------------------------------------------------------

    good = (
        obs[
            "lst_median_c"
        ].notna()
        &
        obs[
            "tair_selected_c"
        ].notna()
        &
        obs[
            "vpd_kpa"
        ].notna()
        &
        (
            obs[
                "lst_uncertainty_median_c"
            ]
            <= MAX_LST_UNCERTAINTY_C
        )
        &
        (
            obs[
                "thermal_pixel_count"
            ]
            >= MIN_THERMAL_PIXELS
        )
        &
        (
            obs[
                "ifs_weather_offset_hours"
            ].isna()
            |
            (
                obs[
                    "ifs_weather_offset_hours"
                ]
                <= MAX_WEATHER_TIME_OFFSET_HOURS
            )
        )
        &
        (
            obs[
                "canopy_ndvi"
            ]
            >= BASELINE_MIN_NDVI
        )
    )

    baseline = obs[
        good
    ].copy()

    # --------------------------------------------------------------
    # Prefer observations from cycles that are not explicitly
    # low-confidence in the crop-cycle model.
    # --------------------------------------------------------------

    if (
        "state_cycle_qc_status"
        in baseline.columns
    ):

        high_quality_cycle = (
            baseline[
                "state_cycle_qc_status"
            ]
            .isin(
                [
                    "validated",
                    "probable",
                    "uncertain",
                ]
            )
        )

        baseline = baseline[
            high_quality_cycle
        ]

    # --------------------------------------------------------------
    # Optional water-context refinement.
    #
    # We do NOT require it because the historical water-balance
    # model is itself estimated.
    # --------------------------------------------------------------

    baseline[
        "pseudo_wet_candidate"
    ] = False

    # Low NDVI? already excluded.
    # Low deltaT is the most directly observable "cool canopy" signal.
    #
    # Mark lower 30% of DeltaT within VPD ranges as candidate wet
    # reference observations.
    #

    baseline[
        "pseudo_wet_candidate"
    ] = (
        baseline[
            "thermal_quality_weight"
        ]
        >= 0.60
    )

    # Add optional water-balance support.
    if (
        "water_deficit_mm"
        in baseline.columns
    ):

        deficit = pd.to_numeric(
            baseline[
                "water_deficit_mm"
            ],
            errors="coerce",
        )

        valid = deficit.notna()

        if valid.any():

            cutoff = (
                deficit[
                    valid
                ]
                .quantile(
                    0.35
                )
            )

            baseline.loc[
                valid,
                "pseudo_wet_candidate"
            ] &= (
                deficit[
                    valid
                ]
                <= cutoff
            )

    baseline[
        "pseudo_dry_candidate"
    ] = False

    if (
        "water_deficit_mm"
        in baseline.columns
    ):

        deficit = pd.to_numeric(
            baseline[
                "water_deficit_mm"
            ],
            errors="coerce",
        )

        valid = deficit.notna()

        if valid.any():

            cutoff = (
                deficit[
                    valid
                ]
                .quantile(
                    0.65
                )
            )

            baseline.loc[
                valid,
                "pseudo_dry_candidate"
            ] = (
                deficit[
                    valid
                ]
                >= cutoff
            )

    return baseline


# ======================================================================
# FIT EMPIRICAL VPD ENVELOPES
# ======================================================================

def fit_vpd_envelope(
    baseline,
):

    """
    Fit simple linear envelopes:

        DeltaT_low  = a_low  + b_low  * VPD
        DeltaT_high = a_high + b_high * VPD

    The coefficients are estimated from per-bin quantiles.

    We use bins first so one atmospheric region does not dominate the
    fit simply because there are more observations there.
    """

    usable = baseline[
        baseline[
            "delta_t_c"
        ].notna()
        &
        baseline[
            "vpd_kpa"
        ].between(
            MIN_VPD_KPA,
            MAX_VPD_KPA,
        )
    ].copy()

    if len(usable) < (
        NUMBER_OF_VPD_BINS
        *
        MIN_BIN_OBSERVATIONS
    ):

        raise RuntimeError(
            "Not enough high-quality thermal "
            "observations to estimate local VPD "
            "envelopes."
        )

    edges = np.linspace(
        MIN_VPD_KPA,
        MAX_VPD_KPA,
        NUMBER_OF_VPD_BINS + 1,
    )

    rows = []

    for low, high in zip(
        edges[:-1],
        edges[1:],
    ):

        subset = usable[
            (
                usable[
                    "vpd_kpa"
                ]
                >= low
            )
            &
            (
                usable[
                    "vpd_kpa"
                ]
                < high
            )
        ]

        if len(subset) < MIN_BIN_OBSERVATIONS:

            continue

        rows.append(
            {
                "vpd_mid_kpa":
                    float(
                        subset[
                            "vpd_kpa"
                        ].median()
                    ),

                "delta_t_low_c":
                    float(
                        subset[
                            "delta_t_c"
                        ].quantile(
                            LOWER_QUANTILE
                        )
                    ),

                "delta_t_high_c":
                    float(
                        subset[
                            "delta_t_c"
                        ].quantile(
                            UPPER_QUANTILE
                        )
                    ),

                "n":
                    len(subset),
            }
        )

    envelope = pd.DataFrame(
        rows
    )

    if len(envelope) < 3:

        raise RuntimeError(
            "Fewer than 3 valid VPD bins were "
            "available for the empirical thermal "
            "envelope."
        )

    # --------------------------------------------------------------
    # Weighted linear fits.
    # --------------------------------------------------------------

    weights = np.sqrt(
        envelope[
            "n"
        ].to_numpy()
    )

    x = envelope[
        "vpd_mid_kpa"
    ].to_numpy()

    low_y = envelope[
        "delta_t_low_c"
    ].to_numpy()

    high_y = envelope[
        "delta_t_high_c"
    ].to_numpy()

    low_coef = np.polyfit(
        x,
        low_y,
        1,
        w=weights,
    )

    high_coef = np.polyfit(
        x,
        high_y,
        1,
        w=weights,
    )

    return (
        envelope,
        low_coef,
        high_coef,
    )


# ======================================================================
# APPLY LOCAL CWSI
# ======================================================================

def apply_local_cwsi(
    obs,
    low_coef,
    high_coef,
):

    vpd = obs[
        "vpd_kpa"
    ].to_numpy(
        dtype=float
    )

    low_baseline = (
        low_coef[0]
        * vpd
        +
        low_coef[1]
    )

    high_baseline = (
        high_coef[0]
        * vpd
        +
        high_coef[1]
    )

    # --------------------------------------------------------------
    # Ensure upper > lower.
    # --------------------------------------------------------------

    minimum_span = 1.0

    span = (
        high_baseline
        -
        low_baseline
    )

    high_baseline = np.where(
        span >= minimum_span,
        high_baseline,
        low_baseline + minimum_span,
    )

    delta_t = obs[
        "delta_t_c"
    ].to_numpy(
        dtype=float
    )

    relative_cwsi_raw = (
        delta_t
        -
        low_baseline
    ) / (
        high_baseline
        -
        low_baseline
    )

    relative_cwsi = np.clip(
        relative_cwsi_raw,
        0.0,
        1.0,
    )

    obs[
        "cwsi_lower_baseline_c"
    ] = low_baseline

    obs[
        "cwsi_upper_baseline_c"
    ] = high_baseline

    obs[
        "cwsi_relative_raw"
    ] = relative_cwsi_raw

    obs[
        "cwsi_relative"
    ] = relative_cwsi

    # --------------------------------------------------------------
    # Stress percentile.
    #
    # This is a distributional signal independent of the exact
    # envelope width.
    # --------------------------------------------------------------

    obs[
        "thermal_stress_percentile"
    ] = np.nan

    valid = (
        obs[
            "delta_t_c"
        ].notna()
    )

    if valid.any():

        values = (
            obs.loc[
                valid,
                "delta_t_c",
            ]
            .rank(
                pct=True
            )
            * 100.0
        )

        obs.loc[
            valid,
            "thermal_stress_percentile"
        ] = values

    # --------------------------------------------------------------
    # Thermal quality class.
    # --------------------------------------------------------------

    def quality(
        row
    ):

        weight = row[
            "thermal_quality_weight"
        ]

        pixel_count = row[
            "thermal_pixel_count"
        ]

        uncertainty = row[
            "lst_uncertainty_median_c"
        ]

        if pd.isna(
            row[
                "cwsi_relative"
            ]
        ):

            return "unusable"

        if (
            weight >= 0.75
            and
            pixel_count >= 10
            and
            (
                pd.isna(uncertainty)
                or
                uncertainty <= 1.8
            )
        ):

            return "high"

        if weight >= 0.55:

            return "medium"

        return "low"

    obs[
        "cwsi_quality_v3"
    ] = obs.apply(
        quality,
        axis=1,
    )

    # --------------------------------------------------------------
    # Stress class.
    # --------------------------------------------------------------

    def stress_class(
        value
    ):

        if pd.isna(value):

            return "unavailable"

        if value < 0.20:

            return "low"

        if value < 0.40:

            return "mild"

        if value < 0.60:

            return "moderate"

        if value < 0.80:

            return "high"

        return "very_high"

    obs[
        "thermal_stress_class"
    ] = obs[
        "cwsi_relative"
    ].apply(
        stress_class
    )

    return obs


# ======================================================================
# MONTHLY SUMMARY
# ======================================================================

def monthly_summary(
    obs,
):

    data = obs.copy()

    data[
        "acquisition_date"
    ] = pd.to_datetime(
        data[
            "acquisition_date"
        ],
        errors="coerce",
    )

    data[
        "year"
    ] = data[
        "acquisition_date"
    ].dt.year

    data[
        "month"
    ] = data[
        "acquisition_date"
    ].dt.month

    monthly = (
        data
        .groupby(
            [
                "plot_id",
                "year",
                "month",
            ],
            as_index=False,
        )
        .agg(
            thermal_observation_count=(
                "acquisition_date",
                "nunique",
            ),

            lst_mean_c=(
                "lst_median_c",
                "mean",
            ),

            lst_median_c=(
                "lst_median_c",
                "median",
            ),

            delta_t_mean_c=(
                "delta_t_c",
                "mean",
            ),

            delta_t_median_c=(
                "delta_t_c",
                "median",
            ),

            vpd_mean_kpa=(
                "vpd_kpa",
                "mean",
            ),

            cwsi_relative_mean=(
                "cwsi_relative",
                "mean",
            ),

            cwsi_relative_median=(
                "cwsi_relative",
                "median",
            ),

            thermal_stress_percentile_mean=(
                "thermal_stress_percentile",
                "mean",
            ),

            high_quality_observations=(
                "cwsi_quality_v3",
                lambda s:
                    int(
                        (
                            s
                            == "high"
                        ).sum()
                    ),
            ),

            mean_canopy_ndvi=(
                "canopy_ndvi",
                "mean",
            ),

            mean_thermal_pixels=(
                "thermal_pixel_count",
                "mean",
            ),
        )
    )

    return monthly


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 76)
    print(
        "KIAAR — STEP 08 v3"
    )
    print(
        "Locally Calibrated VPD-Aware Thermal Stress"
    )
    print("=" * 76)

    # --------------------------------------------------------------
    # Check files.
    # --------------------------------------------------------------

    for path in [
        MASTER_PATH,
        LANDSAT_PATH,
        PLOTS_PATH,
    ]:

        if not os.path.exists(
            path
        ):

            raise FileNotFoundError(
                f"Required file not found:\n"
                f"{path}"
            )

    # --------------------------------------------------------------
    # Load.
    # --------------------------------------------------------------

    print(
        "\nLoading Landsat observations..."
    )

    obs = pd.read_csv(
        LANDSAT_PATH,
        low_memory=False,
    )

    master = pd.read_csv(
        MASTER_PATH,
        parse_dates=["date"],
        low_memory=False,
    )

    plots = gpd.read_file(
        PLOTS_PATH
    )

    print(
        f"Raw thermal observations: "
        f"{len(obs):,}"
    )

    # --------------------------------------------------------------
    # Weather locations.
    # --------------------------------------------------------------

    locations = (
        build_weather_locations(
            plots
        )
    )

    all_weather = []

    for _, location in (
        locations.iterrows()
    ):

        weather = (
            fetch_ifs_weather(
                location[
                    "latitude"
                ],
                location[
                    "longitude"
                ],
                location[
                    "weather_id"
                ],
            )
        )

        weather[
            "weather_id"
        ] = location[
            "weather_id"
        ]

        all_weather.append(
            weather
        )

    weather = pd.concat(
        all_weather,
        ignore_index=True,
    )

    # --------------------------------------------------------------
    # Map plot -> weather location.
    # --------------------------------------------------------------

    plot_weather = {}

    for _, row in plots.iterrows():

        plot_weather[
            str(
                row["plot_id"]
            )
        ] = (
            str(
                row["village"]
            )
            .lower()
            .replace(
                " ",
                "_",
            )
        )

    obs[
        "weather_id"
    ] = obs[
        "plot_id"
    ].astype(str).map(
        plot_weather
    )

    # --------------------------------------------------------------
    # Match weather one observation at a time.
    # --------------------------------------------------------------

    enriched = []

    for weather_id, group in obs.groupby(
        "weather_id"
    ):

        w = weather[
            weather[
                "weather_id"
            ]
            == weather_id
        ].copy()

        if w.empty:

            enriched.append(
                group
            )

            continue

        enriched.append(
            match_weather(
                group,
                w,
            )
        )

    obs = pd.concat(
        enriched,
        ignore_index=True,
    )

    # --------------------------------------------------------------
    # Attach crop and water context.
    # --------------------------------------------------------------

    obs = attach_water_balance_context(
        obs,
        master,
    )

    obs = build_features(
        obs,
        master,
    )

    # --------------------------------------------------------------
    # Build thermal reference sample.
    # --------------------------------------------------------------

    print()
    print(
        "Building local VPD thermal reference..."
    )

    baseline = (
        select_baseline_observations(
            obs
        )
    )

    print(
        f"Reference observations: "
        f"{len(baseline):,}"
    )

    if len(baseline) < 100:

        raise RuntimeError(
            "Too few high-quality canopy observations "
            "to build a defensible local thermal "
            "baseline."
        )

    (
        envelope,
        low_coef,
        high_coef,
    ) = fit_vpd_envelope(
        baseline
    )

    print()
    print(
        "-- Empirical VPD baseline bins --"
    )

    print(
        envelope.round(3).to_string(
            index=False
        )
    )

    print()
    print(
        "Lower-envelope equation:"
    )

    print(
        f"DeltaT_low = "
        f"{low_coef[0]:.4f} * VPD "
        f"+ {low_coef[1]:.4f}"
    )

    print(
        "Upper-envelope equation:"
    )

    print(
        f"DeltaT_high = "
        f"{high_coef[0]:.4f} * VPD "
        f"+ {high_coef[1]:.4f}"
    )

    # --------------------------------------------------------------
    # Calculate enhanced index.
    # --------------------------------------------------------------

    obs = apply_local_cwsi(
        obs,
        low_coef,
        high_coef,
    )

    # --------------------------------------------------------------
    # Preserve explicit raw/original CWSI.
    # --------------------------------------------------------------

    if "cwsi" in obs.columns:

        obs[
            "cwsi_fixed_baseline_original"
        ] = obs[
            "cwsi"
        ]

    # --------------------------------------------------------------
    # Add reference metadata.
    # --------------------------------------------------------------

    obs[
        "cwsi_method_version"
    ] = "v3_vpd_local_envelope"

    obs[
        "cwsi_lower_quantile"
    ] = LOWER_QUANTILE

    obs[
        "cwsi_upper_quantile"
    ] = UPPER_QUANTILE

    obs[
        "cwsi_baseline_ndvi_min"
    ] = BASELINE_MIN_NDVI

    obs[
        "cwsi_weather_model"
    ] = WEATHER_MODEL

    # --------------------------------------------------------------
    # Save enhanced thermal observations.
    # --------------------------------------------------------------

    obs.to_csv(
        THERMAL_OUTPUT,
        index=False,
    )

    # --------------------------------------------------------------
    # Monthly summary.
    # --------------------------------------------------------------

    monthly = monthly_summary(
        obs
    )

    monthly.to_csv(
        MONTHLY_OUTPUT,
        index=False,
    )

    # --------------------------------------------------------------
    # Merge new fields into master_daily.
    #
    # IMPORTANT:
    #
    # These are actual Landsat observation dates only.
    # No daily interpolation.
    # --------------------------------------------------------------

    thermal_day = (
        obs[
            [
                "plot_id",
                "acquisition_date",
                "cwsi_relative",
                "thermal_stress_percentile",
                "thermal_stress_class",
                "cwsi_quality_v3",
                "delta_t_c",
                "vpd_kpa",
                "lst_median_c",
            ]
        ]
        .drop_duplicates(
            [
                "plot_id",
                "acquisition_date",
            ]
        )
        .rename(
            columns={
                "acquisition_date":
                    "date",

                "cwsi_relative":
                    "cwsi_v3",

                "thermal_stress_percentile":
                    "thermal_stress_percentile_v3",

                "thermal_stress_class":
                    "thermal_stress_class_v3",

                "cwsi_quality_v3":
                    "cwsi_quality_v3",

                "delta_t_c":
                    "thermal_delta_t_v3_c",

                "vpd_kpa":
                    "thermal_vpd_kpa",

                "lst_median_c":
                    "thermal_lst_median_v3_c",
            }
        )
    )

    master["plot_id"] = (
        master[
            "plot_id"
        ].astype(str)
    )

    master["date"] = pd.to_datetime(
        master[
            "date"
        ],
        errors="coerce",
    )

    master = master.merge(
        thermal_day,
        on=[
            "plot_id",
            "date",
        ],
        how="left",
        suffixes=(
            "",
            "_new",
        ),
    )

    # --------------------------------------------------------------
    # Validation.
    # --------------------------------------------------------------

    print()
    print("=" * 76)
    print(
        "STEP 08 v3 VALIDATION"
    )
    print("=" * 76)

    print()
    print(
        "-- Weather model --"
    )

    print(
        WEATHER_MODEL
    )

    print()
    print(
        "-- IFS weather matching --"
    )

    print(
        obs[
            "ifs_weather_offset_hours"
        ]
        .describe()
        .round(3)
    )

    print()
    print(
        "-- VPD --"
    )

    print(
        obs[
            "vpd_kpa"
        ]
        .describe()
        .round(3)
    )

    print()
    print(
        "-- Delta-T using IFS air temperature --"
    )

    print(
        obs[
            "delta_t_c"
        ]
        .describe()
        .round(3)
    )

    print()
    print(
        "-- Canopy classes --"
    )

    print(
        obs[
            "thermal_canopy_class"
        ]
        .value_counts(
            dropna=False
        )
    )

    print()
    print(
        "-- Thermal quality --"
    )

    print(
        obs[
            "cwsi_quality_v3"
        ]
        .value_counts(
            dropna=False
        )
    )

    print()
    print(
        "-- Enhanced relative CWSI --"
    )

    print(
        obs[
            "cwsi_relative"
        ]
        .describe()
        .round(3)
    )

    print()
    print(
        "-- Enhanced stress classes --"
    )

    print(
        obs[
            "thermal_stress_class"
        ]
        .value_counts(
            dropna=False
        )
    )

    print()
    print(
        "-- Original fixed-baseline CWSI --"
    )

    if (
        "cwsi_fixed_baseline_original"
        in obs.columns
    ):

        print(
            obs[
                "cwsi_fixed_baseline_original"
            ]
            .describe()
            .round(3)
        )

    print()
    print(
        "-- Enhanced CWSI by growth stage --"
    )

    if (
        "state_growth_stage"
        in obs.columns
    ):

        print(
            obs
            .groupby(
                "state_growth_stage"
            )[
                "cwsi_relative"
            ]
            .agg(
                [
                    "count",
                    "mean",
                    "median",
                    "min",
                    "max",
                ]
            )
            .round(3)
        )

    print()
    print(
        "-- Enhanced CWSI by cycle type --"
    )

    if (
        "state_cycle_type"
        in obs.columns
    ):

        print(
            obs
            .groupby(
                "state_cycle_type"
            )[
                "cwsi_relative"
            ]
            .agg(
                [
                    "count",
                    "mean",
                    "median",
                    "min",
                    "max",
                ]
            )
            .round(3)
        )

    # --------------------------------------------------------------
    # Save master.
    # --------------------------------------------------------------

    master.to_csv(
        MASTER_PATH,
        index=False,
    )

    print()
    print(
        "=" * 76
    )

    print(
        f"Enhanced observations:\n"
        f"{THERMAL_OUTPUT}"
    )

    print(
        f"Monthly thermal summary:\n"
        f"{MONTHLY_OUTPUT}"
    )

    print(
        f"Updated master:\n"
        f"{MASTER_PATH}"
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "cwsi_fixed_baseline_original preserves "
        "the old ±2/+5 reference method."
    )

    print(
        "cwsi_relative is the new preferred "
        "VPD-aware local thermal-stress index."
    )

    print(
        "Neither should be described as an "
        "absolute field-calibrated CWSI without "
        "well-watered/stressed ground references."
    )


if __name__ == "__main__":
    main()