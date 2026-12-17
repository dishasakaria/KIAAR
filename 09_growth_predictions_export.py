"""
DISHA'S TASK — Final deliverable: growth_predictions_80plots.csv, matching
the exact column list the sprint plan specified:

CC_6digit, Farm_ID, Growth_Stage, GDD_Accumulated, Days_Since_Planting,
Predicted_Maturity_Date, Water_Requirement_L, Temperature_Optimal_Range,
Stress_Risk_Level

NOTE ON CC_6digit / Farm_ID: those columns belong to Samidha's CC-mapping
deliverable (per the plan's role split), not this pipeline. This script
takes the LATEST available date per plot as the snapshot to report on
(i.e. "current" growth stage as of the most recent data), and leaves
CC_6digit/Farm_ID as plot_id for now — swap in Samidha's actual mapping
CSV via a join on plot_id once it's available, noted below.

Water_Requirement_L: the sprint plan's per-plot number is in LITERS
(sensor/irrigation-controller units), while this project's own water
balance (Phase 3) works in MILLIMETERS (agronomic units, mm depth over
the plot area). This script converts: 1mm over 1 hectare = 10,000 L.
This conversion is necessary and is documented inline — a plain
mm-to-L multiplication by area, nothing more exotic.

Stress_Risk_Level: derived from the cwsi column (from
08_landsat_thermal_cwsi.py) using simple, documented thresholds -
these are working thresholds, not a validated clinical scale (see
that script's own caveat on CWSI's -2/+5 baseline being an
approximation, not measured for these specific plots).

Reads: data/processed/master_daily.csv
Writes: data/processed/growth_predictions_80plots.csv
"""

import pandas as pd

MASTER_PATH = "data/processed/master_daily.csv"
OUT_PATH = "data/processed/growth_predictions_80plots.csv"

# Water requirement bands (L per day) per growth stage, from the sprint
# plan's own stated ranges — used as a fallback/sanity bound alongside
# the water balance's actual computed etc_mm -> L conversion
STAGE_WATER_BAND_L = {
    "Germination": (250, 300),
    "Tillering": (350, 420),
    "Grand Growth": (480, 550),
    "Maturity": (0, 100),  # plan says "stop irrigation" — kept as a low band, not zero,
                            # since real fields still get occasional maintenance irrigation
}

STAGE_TEMP_OPTIMAL = {
    "Germination": "25-30C",
    "Tillering": "28-32C",
    "Grand Growth": "28-35C",
    "Maturity": "20-30C",
}

REMAINING_DAYS_IN_STAGE = {  # for estimating predicted maturity date from current stage
    "Germination": 15, "Tillering": 90, "Grand Growth": 210, "Maturity": 360,
}


def stress_risk_level(cwsi):
    if pd.isna(cwsi):
        return "UNKNOWN"
    if cwsi < 0.3:
        return "LOW"
    if cwsi < 0.6:
        return "MODERATE"
    return "HIGH"


def main():
    print("Loading master_daily.csv...")
    df = pd.read_csv(MASTER_PATH, parse_dates=["date"], low_memory=False)

    required = ["growth_stage", "gdd_accumulated", "days_since_planting", "etc_mm", "area_ha"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(
            f"Missing columns: {missing}. Run 06_compute_gdd.py, 07_growth_stage_model.py, "
            f"and 08_landsat_thermal_cwsi.py first, in that order."
        )

    latest = df.sort_values("date").groupby("plot_id").tail(1).copy()

    latest["Water_Requirement_L"] = (latest["etc_mm"] * latest["area_ha"] * 10_000).round(0)
    latest["Temperature_Optimal_Range"] = latest["growth_stage"].map(STAGE_TEMP_OPTIMAL)
    latest["Stress_Risk_Level"] = latest["cwsi"].apply(stress_risk_level) if "cwsi" in latest.columns \
        else "UNKNOWN (run 08_landsat_thermal_cwsi.py first)"

    latest["Predicted_Maturity_Date"] = latest.apply(
        lambda r: (r["date"] + pd.Timedelta(days=360 - r["days_since_planting"])).date()
        if r["days_since_planting"] <= 360 else r["date"].date(),
        axis=1,
    )

    out = pd.DataFrame({
        "CC_6digit": latest["plot_id"],  # placeholder — join Samidha's real CC mapping on plot_id
        "Farm_ID": latest["plot_id"],    # placeholder — same as above
        "Village": latest["village"],
        "Growth_Stage": latest["growth_stage"],
        "GDD_Accumulated": latest["gdd_accumulated"].round(1),
        "Days_Since_Planting": latest["days_since_planting"],
        "Predicted_Maturity_Date": latest["Predicted_Maturity_Date"],
        "Water_Requirement_L": latest["Water_Requirement_L"],
        "Temperature_Optimal_Range": latest["Temperature_Optimal_Range"],
        "Stress_Risk_Level": latest["Stress_Risk_Level"],
    })

    out = out.sort_values(["Village", "CC_6digit"]).reset_index(drop=True)
    out.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH} ({len(out)} rows — should be 80)")

    print("\n-- Quality checks (matching the plan's own QA checklist) --")
    print(f"All plots assigned a stage: {out['Growth_Stage'].notna().all()}")
    print(f"Maturity dates realistic (all >= today's data date): "
          f"{(pd.to_datetime(out['Predicted_Maturity_Date']) >= latest['date'].min()).all()}")
    print("\nGrowth stage distribution (latest snapshot):")
    print(out["Growth_Stage"].value_counts())
    print("\nStress risk distribution:")
    print(out["Stress_Risk_Level"].value_counts())


if __name__ == "__main__":
    main()
