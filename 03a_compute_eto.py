"""
Step 3a — Compute daily reference evapotranspiration (ETo) using the
FAO-56 Penman-Monteith equation — the standard method worldwide for
this, and the foundation everything in Phase 3 builds on.

ETo is "how much water a well-watered reference grass surface would
lose to the atmosphere on a given day" — from Phase 3b onward we scale
this by a sugarcane-specific crop coefficient (derived from your NDVI
data) to get actual crop water use, then use that to drive the water
balance / irrigation simulation.

Reads:  data/processed/master_daily.csv
Writes: data/processed/master_daily.csv  (adds an `eto_mm` column)

Inputs used from NASA POWER: T2M, T2M_MAX, T2M_MIN, RH2M, WS2M,
ALLSKY_SFC_SW_DWN (solar radiation), PS (surface pressure).
Note: NASA POWER gives daily MEAN relative humidity, not RH max/min —
FAO-56 recommends estimating actual vapour pressure from mean RH in
that case, which is what's done here (a standard, documented FAO-56
fallback, slightly less precise than having RHmax/RHmin, but the
accepted approach when that's all you have).
"""

import math

import numpy as np
import pandas as pd

MASTER_PATH = "data/processed/master_daily.csv"

STEFAN_BOLTZMANN = 4.903e-9  # MJ K^-4 m^-2 day^-1
SOLAR_CONSTANT = 0.0820  # MJ m^-2 min^-1
ALBEDO = 0.23  # FAO-56 reference crop albedo


def saturation_vapor_pressure(temp_c):
    return 0.6108 * np.exp((17.27 * temp_c) / (temp_c + 237.3))


def slope_svp_curve(temp_c):
    es = saturation_vapor_pressure(temp_c)
    return (4098 * es) / (temp_c + 237.3) ** 2


def extraterrestrial_radiation(lat_deg, day_of_year):
    lat_rad = np.radians(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * math.pi / 365 * day_of_year)
    decl = 0.409 * np.sin(2 * math.pi / 365 * day_of_year - 1.39)
    ws = np.arccos(np.clip(-np.tan(lat_rad) * np.tan(decl), -1, 1))
    ra = (
        (24 * 60 / math.pi)
        * SOLAR_CONSTANT
        * dr
        * (ws * np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.sin(ws))
    )
    return ra  # MJ m^-2 day^-1


def elevation_from_pressure(pressure_kpa):
    # inverse of the standard barometric formula FAO-56 uses (Eq. 7)
    return 44330 * (1 - (pressure_kpa / 101.3) ** (1 / 5.26))


def compute_eto_row(row):
    tmean, tmax, tmin = row["T2M"], row["T2M_MAX"], row["T2M_MIN"]
    rh_mean = row["RH2M"]
    u2 = row["WS2M"]
    rs = row["ALLSKY_SFC_SW_DWN"]  # already in MJ/m^2/day from NASA POWER
    lat = row["centroid_lat"]
    doy = row["day_of_year"]

    gamma = 0.665e-3 * row["PS"]  # psychrometric constant, PS already in kPa
    delta = slope_svp_curve(tmean)

    es = (saturation_vapor_pressure(tmax) + saturation_vapor_pressure(tmin)) / 2
    ea = saturation_vapor_pressure(tmean) * (rh_mean / 100)  # FAO-56 fallback for mean-RH-only data

    elevation = elevation_from_pressure(row["PS"])
    ra = extraterrestrial_radiation(lat, doy)
    rso = (0.75 + 2e-5 * elevation) * ra

    rns = (1 - ALBEDO) * rs
    rso_safe = max(rso, 0.1)
    cloud_factor = np.clip(1.35 * (rs / rso_safe) - 0.35, 0.05, 1.0)
    rnl = (
        STEFAN_BOLTZMANN
        * ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4)
        / 2
        * (0.34 - 0.14 * math.sqrt(max(ea, 0)))
        * cloud_factor
    )
    rn = rns - rnl

    numerator = 0.408 * delta * rn + gamma * (900 / (tmean + 273)) * u2 * (es - ea)
    denominator = delta + gamma * (1 + 0.34 * u2)
    eto = numerator / denominator
    return max(eto, 0)


def main():
    print("Loading master_daily.csv...")
    df = pd.read_csv(MASTER_PATH, parse_dates=["date"])
    df["day_of_year"] = df["date"].dt.dayofyear

    print(f"Computing ETo for {len(df):,} rows (this can take a minute)...")
    df["eto_mm"] = df.apply(compute_eto_row, axis=1)

    df.to_csv(MASTER_PATH, index=False)
    print(f"Wrote eto_mm column back into {MASTER_PATH}")

    print("\n-- ETo sanity check (semi-arid Karnataka: expect roughly 2.5-7 mm/day) --")
    print(df["eto_mm"].agg(["min", "max", "mean"]).round(2))
    print("\nBy month (mm/day average):")
    print(df.groupby(df["date"].dt.month)["eto_mm"].mean().round(2))


if __name__ == "__main__":
    main()
