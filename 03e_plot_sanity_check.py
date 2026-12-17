"""
Step 3e — Visual sanity check: plot one plot's simulated year so you can
eyeball whether the digital twin's behavior makes physical sense, not
just read summary numbers.

Produces a 3-panel chart for one plot, one year:
  1. Rainfall (bars) vs crop water use ETc (line) — do irrigation
     triggers make sense relative to these?
  2. Root zone depletion vs the irrigation trigger threshold (RAW),
     with each simulated irrigation event marked — depletion should
     saw-tooth: climbing during dry spells, dropping to 0 at each
     irrigation/rain event, never exceeding TAW (total capacity).
  3. NDVI / Kc growth curve — should show a plausible crop growth
     trajectory (low -> rising -> peak -> possibly falling at harvest),
     not noise.

Set PLOT_ID and YEAR below to whichever plot/year you want to check —
defaults to the first plot alphabetically and 2023 (the year that
stood out with higher irrigation total in your run).

Output: data/processed/sanity_check_<plot_id>_<year>.png
"""

import matplotlib.pyplot as plt
import pandas as pd

MASTER_PATH = "data/processed/master_daily.csv"
PLOT_ID = None  # None = auto-pick the first plot alphabetically
YEAR = 2023


def main():
    df = pd.read_csv(MASTER_PATH, parse_dates=["date"], low_memory=False)

    plot_id = PLOT_ID or sorted(df["plot_id"].unique())[0]
    d = df[(df["plot_id"] == plot_id) & (df["date"].dt.year == YEAR)].sort_values("date")

    if d.empty:
        available_years = sorted(df[df["plot_id"] == plot_id]["date"].dt.year.unique())
        raise SystemExit(
            f"No data for {plot_id} in {YEAR}. Available years for this plot: {available_years}"
        )

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    ax = axes[0]
    ax.bar(d["date"], d["PRECTOTCORR"], color="tab:blue", alpha=0.5, label="Rainfall (mm)")
    ax2 = ax.twinx()
    ax2.plot(d["date"], d["etc_mm"], color="tab:red", label="ETc (mm/day)")
    ax.set_ylabel("Rainfall (mm)")
    ax2.set_ylabel("ETc (mm/day)")
    ax.set_title(f"{plot_id} — {YEAR}: Rainfall vs crop water use")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    ax = axes[1]
    ax.plot(d["date"], d["depletion_mm"], color="tab:brown", label="Root zone depletion (mm)")
    ax.plot(d["date"], d["raw_mm"], color="orange", linestyle="--", label="Irrigation trigger (RAW)")
    ax.plot(d["date"], d["taw_mm"], color="gray", linestyle=":", label="Total capacity (TAW)")
    irrigated = d[d["irrigation_net_mm"] > 0]
    ax.scatter(
        irrigated["date"], [0] * len(irrigated), color="tab:green", marker="^", s=80,
        zorder=5, label="Simulated irrigation event",
    )
    ax.set_ylabel("mm")
    ax.set_title("Root zone depletion vs irrigation trigger")
    ax.legend(loc="upper right")

    ax = axes[2]
    ax.plot(d["date"], d["ndvi_filled"], color="tab:green", label="NDVI (filled)")
    ax2 = ax.twinx()
    ax2.plot(d["date"], d["kc"], color="tab:purple", linestyle="--", label="Kc")
    ax.set_ylabel("NDVI")
    ax2.set_ylabel("Kc")
    ax.set_title("Canopy growth curve")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    plt.tight_layout()
    out_path = f"data/processed/sanity_check_{plot_id}_{YEAR}.png"
    plt.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")
    print(f"\nSimulated irrigation events for {plot_id} in {YEAR}: {len(irrigated)}")
    if len(irrigated):
        print(irrigated[["date", "irrigation_net_mm"]].to_string(index=False))


if __name__ == "__main__":
    main()
