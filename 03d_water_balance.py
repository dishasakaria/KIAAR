"""
Step 3d — The actual digital twin: a day-by-day root-zone water balance
per plot. This is what finally answers "irrigate on this date, this
many mm" — everything since Phase 1 has been building the inputs this
step needs.

How it works, per plot, day by day (standard FAO-56 depletion accounting):
  1. Root zone "depletion" (Dr) tracks how far below field capacity the
     soil is, in mm. Starts at 0 (assume full) on day one.
  2. Each day: Dr goes up by that day's crop water use (etc_mm), down
     by that day's rainfall.
  3. If rainfall pushes Dr below 0 (soil wetter than it can hold), the
     excess is deep percolation (drains away, wasted) — Dr is floored
     at 0.
  4. If Dr climbs past the "readily available water" threshold (RAW —
     a fraction of the total the crop can comfortably extract before
     stress sets in), that's the irrigation trigger: irrigate enough
     to refill the root zone back to field capacity, and Dr resets to 0.

Root zone depth (which affects how much water the soil can store) is
tied to how developed the canopy is (via Kc) — shallow just after
planting/harvest, deeper at full growth. Simplification worth knowing:
without real crop-calendar dates, this uses Kc as a proxy for root
development, which can understate root depth right after a harvest
where NDVI drops fast but the (ratoon) root system doesn't actually
vanish. Fine for a first version; a real crop calendar per plot would
sharpen this.

Irrigation numbers here are NET requirement (water the crop needs at
the root zone) — not what you'd actually apply through a flood/furrow/
drip system, which loses some water to inefficiency. A gross column is
included using a placeholder 65% efficiency (typical flood irrigation);
swap this per plot once you know each plot's actual irrigation method.

Reads / writes: data/processed/master_daily.csv
  Adds columns: root_depth_m, taw_mm, raw_mm, depletion_mm,
                deep_percolation_mm, irrigation_net_mm, irrigation_gross_mm
"""

import numpy as np
import pandas as pd

MASTER_PATH = "data/processed/master_daily.csv"

MAD = 0.60          # management allowed depletion fraction (FAO-56 sugarcane guidance ~0.5-0.65)
ZR_MIN_M = 0.3       # root depth at low Kc (just planted / just harvested), meters
ZR_MAX_M = 1.5       # root depth at full canopy, meters
DEFAULT_IRRIGATION_EFFICIENCY = 0.65  # placeholder — replace per plot once irrigation method is known


def simulate_plot(etc, rain, taw):
    """Runs the day-by-day depletion loop for one plot. All inputs are
    same-length numpy arrays, one value per day, in date order."""
    n = len(etc)
    raw = MAD * taw
    depletion = np.zeros(n)
    deep_perc = np.zeros(n)
    irrigation_net = np.zeros(n)

    dr_prev = 0.0
    for i in range(n):
        dr = dr_prev - rain[i] + etc[i]

        if dr < 0:
            deep_perc[i] = -dr
            dr = 0.0

        if dr > raw[i]:
            irrigation_net[i] = dr
            dr = 0.0

        depletion[i] = dr
        dr_prev = dr

    return depletion, deep_perc, irrigation_net


def main():
    print("Loading master_daily.csv...")
    df = pd.read_csv(MASTER_PATH, parse_dates=["date"], low_memory=False)
    df = df.sort_values(["plot_id", "date"]).reset_index(drop=True)

    growth_frac = ((df["kc"] - df["kc"].min()) / (df["kc"].max() - df["kc"].min())).clip(0, 1)
    df["root_depth_m"] = ZR_MIN_M + growth_frac * (ZR_MAX_M - ZR_MIN_M)
    df["taw_mm"] = (df["theta_fc"] - df["theta_wp"]) * df["root_depth_m"] * 1000
    df["raw_mm"] = MAD * df["taw_mm"]

    print(f"Running water balance for {df['plot_id'].nunique()} plots...")
    depletion_all, deep_perc_all, irr_net_all = [], [], []
    for plot_id, g in df.groupby("plot_id", sort=False):
        depletion, deep_perc, irr_net = simulate_plot(
            g["etc_mm"].to_numpy(),
            g["PRECTOTCORR"].to_numpy(),
            g["taw_mm"].to_numpy(),
        )
        depletion_all.append(depletion)
        deep_perc_all.append(deep_perc)
        irr_net_all.append(irr_net)

    df["depletion_mm"] = np.concatenate(depletion_all)
    df["deep_percolation_mm"] = np.concatenate(deep_perc_all)
    df["irrigation_net_mm"] = np.concatenate(irr_net_all)
    df["irrigation_gross_mm"] = df["irrigation_net_mm"] / DEFAULT_IRRIGATION_EFFICIENCY

    df.to_csv(MASTER_PATH, index=False)
    print(f"Wrote water balance columns back into {MASTER_PATH}")

    print("\n-- Simulated irrigation summary --")
    events = df[df["irrigation_net_mm"] > 0]
    per_plot_events = events.groupby("plot_id").size()
    print(f"Plots with at least one simulated irrigation event: {per_plot_events.gt(0).sum()} / {df['plot_id'].nunique()}")
    print(f"Average irrigation events per plot over the full period: {per_plot_events.mean():.1f}")

    per_plot_days = df.groupby("plot_id")["date"].agg(lambda s: (s.max() - s.min()).days)
    avg_interval = (per_plot_days / per_plot_events).mean()
    print(f"Average days between simulated irrigations: {avg_interval:.1f}")
    print("  (sanity: flood/furrow-irrigated sugarcane in similar semi-arid Deccan climates")
    print("   is typically irrigated roughly every 10-20 days depending on season)")

    print("\n-- Net irrigation depth per event, mm (sanity: typically 40-100mm per event) --")
    print(events["irrigation_net_mm"].agg(["min", "max", "mean"]).round(1))

    annual_totals = df.groupby([df["plot_id"], df["date"].dt.year])["irrigation_net_mm"].sum()
    print("\n-- Annual net irrigation total per plot, mm (sanity: full-season sugarcane is")
    print("   often cited around 1500-2500mm/year including rainfall contribution) --")
    print(annual_totals.groupby(level=1).mean().round(0))


if __name__ == "__main__":
    main()
