"""
Step 3c — Convert soil texture (clay/sand/silt %, organic carbon) into
the two numbers the water balance actually needs: field capacity
(how much water the soil holds when "full") and wilting point (how
little water is left before the crop can't extract any more).

Method: Saxton-Rawls (2006) pedotransfer function — the standard way
to estimate these from texture + organic matter when you don't have
lab measurements of your actual soil (which you don't, hence using
SoilGrids texture as the input). This is a well-established equation
set, but it IS an estimate, not a lab measurement — if you ever get
even a few real soil samples tested, swapping in lab values for those
plots would be a meaningful accuracy upgrade later.

Reads / writes: data/processed/master_daily.csv
  Adds columns: theta_fc (field capacity, volumetric fraction),
                theta_wp (wilting point, volumetric fraction)
"""

import pandas as pd

MASTER_PATH = "data/processed/master_daily.csv"


def saxton_rawls(sand_pct, clay_pct, soc_g_per_kg):
    S = sand_pct / 100  # sand fraction, 0-1
    C = clay_pct / 100  # clay fraction, 0-1
    OC_pct = soc_g_per_kg / 10  # SoilGrids soc is g/kg -> convert to %
    OM = OC_pct * 1.724  # organic carbon -> organic matter, van Bemmelen factor

    wp_t = (
        -0.024 * S + 0.487 * C + 0.006 * OM
        + 0.005 * (S * OM) - 0.013 * (C * OM) + 0.068 * (S * C) + 0.031
    )
    theta_wp = wp_t + (0.14 * wp_t - 0.02)

    fc_t = (
        -0.251 * S + 0.195 * C + 0.011 * OM
        + 0.006 * (S * OM) - 0.027 * (C * OM) + 0.452 * (S * C) + 0.299
    )
    theta_fc = fc_t + (1.283 * fc_t**2 - 0.374 * fc_t - 0.015)

    return theta_fc, theta_wp


def main():
    print("Loading master_daily.csv...")
    df = pd.read_csv(MASTER_PATH, parse_dates=["date"], low_memory=False)

    theta_fc, theta_wp = saxton_rawls(df["sand"], df["clay"], df["soc"])
    df["theta_fc"] = theta_fc
    df["theta_wp"] = theta_wp

    # a plot's soil texture doesn't change day to day, so these should be
    # constant per plot -- if not, something upstream joined soil wrong
    per_plot_unique = df.groupby("plot_id")[["theta_fc", "theta_wp"]].nunique()
    inconsistent = per_plot_unique[(per_plot_unique["theta_fc"] > 1) | (per_plot_unique["theta_wp"] > 1)]
    if len(inconsistent):
        print(f"WARNING: {len(inconsistent)} plot(s) have non-constant soil values — check the soil join.")

    df.to_csv(MASTER_PATH, index=False)
    print(f"Wrote theta_fc, theta_wp columns back into {MASTER_PATH}")

    print("\n-- Field capacity / wilting point sanity check --")
    print("(typical: sandy ~0.15-0.20 FC / 0.05-0.08 WP, loam ~0.25-0.32 FC / 0.10-0.15 WP,")
    print(" clay ~0.35-0.40 FC / 0.20-0.25 WP — FC should always be well above WP)")
    plot_level = df.drop_duplicates("plot_id")[["plot_id", "village", "theta_fc", "theta_wp"]]
    print(plot_level[["theta_fc", "theta_wp"]].agg(["min", "max", "mean"]).round(3))

    bad = plot_level[plot_level["theta_fc"] <= plot_level["theta_wp"]]
    print(f"\nPlots where FC <= WP (would break the water balance): {len(bad)}")
    if len(bad):
        print(bad)


if __name__ == "__main__":
    main()
