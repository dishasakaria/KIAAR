"""
Step 5 — Fetch a live weather forecast per village, for driving a
real-time irrigation advisory (as opposed to the historical backtesting
everything up to now has used).

Uses Open-Meteo (https://open-meteo.com) — free, no signup, no API key.
Conveniently, it provides `et0_fao_evapotranspiration` directly in its
daily forecast — the same FAO-56 reference ET we hand-built in Phase
3a, already computed for the forecast period. That means the forward
advisory step doesn't need to reimplement Penman-Monteith for forecast
data, just consume this number the same way etc_mm was built in
Phase 3b (multiply by Kc).

Note on Kc for future days: satellite imagery obviously can't see the
future, so this fetch script doesn't touch Kc at all — the advisory
step that consumes this forecast should hold each plot's most recent
known Kc flat across the forecast horizon. That's a simplification
(canopy will keep developing in reality), reasonable for a ~16 day
window, worth revisiting if you ever want to push the forecast horizon
much longer.

Free tier gives up to 16 days ahead — plenty for irrigation scheduling.

Output:
  data/processed/weather_forecast.csv
    columns: village, date, eto_mm, rain_mm_forecast
  Overwritten fresh every run (this is live data, not history — no
  resumability needed the way the historical pulls had).
"""

import geopandas as gpd
import pandas as pd
import requests

PLOTS_PATH = "data/processed/plots_master.gpkg"
OUT_PATH = "data/processed/weather_forecast.csv"

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
FORECAST_DAYS = 16  # Open-Meteo's free-tier max


def fetch_forecast(lat: float, lon: float) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "et0_fao_evapotranspiration,precipitation_sum",
        "forecast_days": FORECAST_DAYS,
        "timezone": "auto",
    }
    resp = requests.get(OPEN_METEO_URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()["daily"]

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(data["time"]),
            "eto_mm": data["et0_fao_evapotranspiration"],
            "rain_mm_forecast": data["precipitation_sum"],
        }
    )
    return df


def main():
    plots = gpd.read_file(PLOTS_PATH)
    village_centroids = (
        plots.groupby("village")[["centroid_lat", "centroid_lon"]].mean().reset_index()
    )

    print("Fetching Open-Meteo forecast per village...")
    frames = []
    for _, row in village_centroids.iterrows():
        print(f"  {row['village']} ({row['centroid_lat']:.4f}, {row['centroid_lon']:.4f})")
        fdf = fetch_forecast(row["centroid_lat"], row["centroid_lon"])
        fdf.insert(0, "village", row["village"])
        frames.append(fdf)

    forecast = pd.concat(frames, ignore_index=True)
    forecast.to_csv(OUT_PATH, index=False)
    print(f"\nWrote {OUT_PATH} ({len(forecast)} rows)")

    print("\n-- Forecast sanity check --")
    print(f"Date range: {forecast['date'].min().date()} to {forecast['date'].max().date()}")
    print(forecast[["eto_mm", "rain_mm_forecast"]].agg(["min", "max", "mean"]).round(2))


if __name__ == "__main__":
    main()
