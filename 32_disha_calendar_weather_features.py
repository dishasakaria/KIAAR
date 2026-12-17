from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

THERMAL = PROC / "disha_irrigation_observations.csv"
MASTER = PROC / "master_daily.csv"

OUT = PROC / "disha_calendar_weather_features.csv"


# ============================================================
# LOAD THERMAL OBSERVATIONS
# ============================================================

print("Loading Disha thermal observations...")

thermal = pd.read_csv(
    THERMAL,
    low_memory=False
)

thermal["plot_id"] = (
    thermal["plot_id"]
    .astype(str)
    .str.strip()
)

thermal["thermal_date"] = pd.to_datetime(
    thermal["thermal_date"],
    errors="coerce"
)

thermal = thermal.dropna(
    subset=["plot_id", "thermal_date"]
).copy()

print(
    "Thermal observations:",
    len(thermal)
)


# ============================================================
# LOAD REQUIRED DAILY WEATHER DATA
# ============================================================

print("Loading master daily data...")

master = pd.read_csv(
    MASTER,
    low_memory=False,
    usecols=[
        "plot_id",
        "date",
        "T2M",
        "T2M_MAX",
        "RH2M",
        "PRECTOTCORR",
        "eto_mm",
    ]
)

master["plot_id"] = (
    master["plot_id"]
    .astype(str)
    .str.strip()
)

master["date"] = pd.to_datetime(
    master["date"],
    errors="coerce"
)

master = master.dropna(
    subset=["plot_id", "date"]
).copy()


# ============================================================
# NUMERIC CONVERSION
# ============================================================

numeric_cols = [
    "T2M",
    "T2M_MAX",
    "RH2M",
    "PRECTOTCORR",
    "eto_mm",
]

for c in numeric_cols:

    master[c] = pd.to_numeric(
        master[c],
        errors="coerce"
    )


# ============================================================
# REMOVE DUPLICATE PLOT-DAY RECORDS
# ============================================================

duplicates = master.duplicated(
    ["plot_id", "date"]
).sum()

print(
    "Duplicate plot-day rows:",
    duplicates
)

if duplicates:

    master = (
        master
        .groupby(
            ["plot_id", "date"],
            as_index=False
        )[numeric_cols]
        .mean()
    )


# ============================================================
# DAILY VPD
# ============================================================

# Tetens formulation:
#
# es = 0.6108 * exp(17.27*T / (T+237.3))
#
# VPD = es - ea
#
# ea = es * RH/100
# ============================================================

master["es_kpa"] = (
    0.6108
    * np.exp(
        (17.27 * master["T2M"])
        / (master["T2M"] + 237.3)
    )
)

master["ea_kpa"] = (
    master["es_kpa"]
    * master["RH2M"]
    / 100.0
)

master["vpd_kpa"] = (
    master["es_kpa"]
    - master["ea_kpa"]
)

master.loc[
    master["vpd_kpa"] < 0,
    "vpd_kpa"
] = np.nan


# ============================================================
# SORT
# ============================================================

master = master.sort_values(
    ["plot_id", "date"]
).reset_index(drop=True)


# ============================================================
# DAILY STATE FEATURES
# ============================================================

print("\nCalculating daily rolling weather features...")

master["rain_event"] = (
    master["PRECTOTCORR"]
    .fillna(0)
    > 0.1
)

master["high_vpd"] = (
    master["vpd_kpa"]
    >= 1.5
)

master["heat_day"] = (
    master["T2M_MAX"]
    >= 35
)


# ============================================================
# LAST RAIN DATE
# ============================================================

# Record the date on rainy days, then carry it forward.

master["rain_event_date"] = master[
    "date"
].where(
    master["rain_event"]
)

master["last_rain_date"] = (
    master
    .groupby("plot_id")["rain_event_date"]
    .ffill()
)

master["days_since_last_rain_daily"] = (
    master["date"]
    - master["last_rain_date"]
).dt.days


# ============================================================
# CONSECUTIVE DRY DAYS
# ============================================================

# Count consecutive dry days from the beginning of each plot
# record. This is kept as a diagnostic state variable; unlike
# days_since_last_rain, it can be defined even if the plot has
# not yet experienced measurable rain in the available record.

def dry_run(group):

    dry = (
        ~group["rain_event"]
    ).astype(int)

    # Increment during dry periods; reset on rain.
    run = (
        dry.groupby(
            dry.eq(0).cumsum()
        ).cumsum()
    )

    return run


master["consecutive_dry_days_daily"] = (
    master
    .groupby("plot_id", group_keys=False)
    .apply(dry_run)
    .reset_index(
        level=0,
        drop=True
    )
)


# ============================================================
# CALENDAR-DAY ROLLING FEATURES
# ============================================================

def rolling_weather(group):

    group = group.sort_values(
        "date"
    ).copy()

    # Date index for true calendar windows.
    group = group.set_index("date")

    # STRICTLY PRIOR DAYS:
    # shift(1) excludes the current date.
    precip = group[
        "PRECTOTCORR"
    ].shift(1)

    et0 = group[
        "eto_mm"
    ].shift(1)

    vpd = group[
        "vpd_kpa"
    ].shift(1)

    high_vpd = group[
        "high_vpd"
    ].shift(1)

    heat = group[
        "heat_day"
    ].shift(1)

    for days in [3, 7, 14, 30]:

        window = f"{days}D"

        # ----------------------------------------------------
        # Rainfall
        # ----------------------------------------------------

        group[
            f"precip_sum_{days}d"
        ] = precip.rolling(
            window,
            min_periods=1
        ).sum()

        group[
            f"precip_days_{days}d"
        ] = precip.gt(
            0.1
        ).rolling(
            window,
            min_periods=1
        ).sum()

        # ----------------------------------------------------
        # ET0
        # ----------------------------------------------------

        group[
            f"et0_sum_{days}d"
        ] = et0.rolling(
            window,
            min_periods=1
        ).sum()

        # ----------------------------------------------------
        # VPD
        # ----------------------------------------------------

        group[
            f"vpd_mean_{days}d"
        ] = vpd.rolling(
            window,
            min_periods=1
        ).mean()

        group[
            f"vpd_max_{days}d"
        ] = vpd.rolling(
            window,
            min_periods=1
        ).max()

        group[
            f"vpd_high_days_{days}d"
        ] = high_vpd.rolling(
            window,
            min_periods=1
        ).sum()

        # ----------------------------------------------------
        # Heat
        # ----------------------------------------------------

        group[
            f"heat_days_{days}d"
        ] = heat.rolling(
            window,
            min_periods=1
        ).sum()

        group[
            f"mean_tmax_{days}d"
        ] = (
            group["T2M_MAX"]
            .shift(1)
            .rolling(
                window,
                min_periods=1
            )
            .mean()
        )

        # ----------------------------------------------------
        # Rainfall minus ET0
        # ----------------------------------------------------

        group[
            f"precip_minus_et0_{days}d"
        ] = (
            group[
                f"precip_sum_{days}d"
            ]
            - group[
                f"et0_sum_{days}d"
            ]
        )

        group[
            f"et0_minus_precip_{days}d"
        ] = (
            group[
                f"et0_sum_{days}d"
            ]
            - group[
                f"precip_sum_{days}d"
            ]
        )

    group = group.reset_index()

    return group


parts = []

for plot_id, group in master.groupby(
    "plot_id",
    sort=False
):

    parts.append(
        rolling_weather(group)
    )

weather = pd.concat(
    parts,
    ignore_index=True
)


# ============================================================
# SELECT THERMAL-DATE WEATHER RECORD
# ============================================================

weather_lookup = thermal[
    [
        "plot_id",
        "thermal_date"
    ]
].copy()

# Match exactly to the prior daily weather date.
# The thermal date itself must not be used.

weather_lookup["weather_date"] = (
    weather_lookup["thermal_date"]
    - pd.Timedelta(days=1)
)


# ============================================================
# AS-OF DAILY WEATHER MATCH
# ============================================================

print("\nAligning daily weather to thermal observations...")

weather = weather.sort_values(
    ["plot_id", "date"]
)

weather_lookup = weather_lookup.sort_values(
    ["plot_id", "weather_date"]
)

# Per-plot as-of merge avoids pandas global-sort issues.

aligned_parts = []

for plot_id, target_plot in weather_lookup.groupby(
    "plot_id",
    sort=False
):

    target_plot = target_plot.sort_values(
        "weather_date"
    ).copy()

    weather_plot = weather[
        weather["plot_id"] == plot_id
    ].sort_values(
        "date"
    ).copy()

    if weather_plot.empty:
        continue

    right = weather_plot.drop(
        columns=["plot_id"]
    )

    merged = pd.merge_asof(
        target_plot,
        right,
        left_on="weather_date",
        right_on="date",
        direction="backward",
        allow_exact_matches=True
    )

    merged["plot_id"] = plot_id

    aligned_parts.append(
        merged
    )


if not aligned_parts:

    raise RuntimeError(
        "No weather observations could be aligned."
    )


result = pd.concat(
    aligned_parts,
    ignore_index=True
)


# ============================================================
# RENAME / SELECT
# ============================================================

result["weather_days_available"] = (
    result["weather_date"]
    - result["date"]
).dt.days.abs()
result["weather_days_available"] = (
    result["weather_days_available"]
    .fillna(np.nan)
)


# The as-of match is expected to be exact because
# weather_date is the day immediately preceding thermal_date.
result["days_before_weather"] = (
    result["thermal_date"]
    - result["date"]
).dt.days


keep = [
    "plot_id",
    "thermal_date",

    "date",

    "precip_sum_3d",
    "precip_days_3d",
    "et0_sum_3d",
    "vpd_mean_3d",
    "vpd_max_3d",
    "vpd_high_days_3d",
    "heat_days_3d",
    "mean_tmax_3d",
    "precip_minus_et0_3d",
    "et0_minus_precip_3d",

    "precip_sum_7d",
    "precip_days_7d",
    "et0_sum_7d",
    "vpd_mean_7d",
    "vpd_max_7d",
    "vpd_high_days_7d",
    "heat_days_7d",
    "mean_tmax_7d",
    "precip_minus_et0_7d",
    "et0_minus_precip_7d",

    "precip_sum_14d",
    "precip_days_14d",
    "et0_sum_14d",
    "vpd_mean_14d",
    "vpd_max_14d",
    "vpd_high_days_14d",
    "heat_days_14d",
    "mean_tmax_14d",
    "precip_minus_et0_14d",
    "et0_minus_precip_14d",

    "precip_sum_30d",
    "precip_days_30d",
    "et0_sum_30d",
    "vpd_mean_30d",
    "vpd_max_30d",
    "vpd_high_days_30d",
    "heat_days_30d",
    "mean_tmax_30d",
    "precip_minus_et0_30d",
    "et0_minus_precip_30d",

    "days_since_last_rain_daily",
    "consecutive_dry_days_daily",
]

keep = [
    c for c in keep
    if c in result.columns
]

result = result[
    keep
].copy()


# ============================================================
# VALIDATION
# ============================================================

print(
    "\n=== CALENDAR WEATHER VALIDATION ==="
)

print(
    "Rows:",
    len(result)
)

print(
    "Plots:",
    result["plot_id"].nunique()
)

print(
    "\nRows with prior daily weather:",
    result["date"].notna().sum()
)

print(
    "\n7-day rainfall:",
    result["precip_sum_7d"].notna().sum()
)

print(
    "7-day ET0:",
    result["et0_sum_7d"].notna().sum()
)

print(
    "7-day VPD:",
    result["vpd_mean_7d"].notna().sum()
)

print(
    "30-day rainfall:",
    result["precip_sum_30d"].notna().sum()
)

print(
    "30-day ET0:",
    result["et0_sum_30d"].notna().sum()
)

print(
    "\nDays since last rain:"
)

print(
    result[
        "days_since_last_rain_daily"
    ].describe().to_string()
)

print(
    "\nConsecutive dry days:"
)

print(
    result[
        "consecutive_dry_days_daily"
    ].describe().to_string()
)

print(
    "\nSample:"
)

print(
    result[
        [
            "plot_id",
            "thermal_date",
            "date",
            "precip_sum_7d",
            "et0_sum_7d",
            "vpd_mean_7d",
            "precip_minus_et0_7d",
            "days_since_last_rain_daily",
            "consecutive_dry_days_daily",
        ]
    ]
    .head(10)
    .to_string(index=False)
)


# ============================================================
# SAVE
# ============================================================

result = result.sort_values(
    [
        "plot_id",
        "thermal_date"
    ]
).reset_index(drop=True)

result.to_csv(
    OUT,
    index=False
)

print(
    "\nOutput:"
)

print(
    OUT
)