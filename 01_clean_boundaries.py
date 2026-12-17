"""
Step 1 — Clean and unify farm plot boundaries.

Reads every .shp file in data/raw/shapefiles_2018_19/, one file per village,
and produces a single clean plot-level boundary file used by every later
step (weather/soil/satellite pulls, digital twin, features, ML).

What this fixes:
  - Duplicate polygons (same Name/ID appearing twice) — found in the
    original data (Bisnal: BE8, Nagaral: NH4).
  - Inconsistent CRS across files — reprojects everything to a single
    metric CRS (EPSG:32643, UTM 43N) for area math, plus keeps a
    WGS84 (EPSG:4326) centroid for every plot, since that's what the
    weather/soil APIs in later steps need (lat/lon, not UTM).
  - Invalid geometries (self-intersections etc.) via buffer(0) repair.
  - Gives every plot a single global ID: <village>_<local_id> —
    later steps key off this, not the original Name column, since
    Name isn't unique within a village (see BD7_8, KC3_4_5 etc.).

Output:
  data/processed/plots_master.gpkg   (GeoPackage, keeps full precision)
  data/processed/plots_master.geojson (for quick inspection / web maps)
  data/processed/plots_summary.csv    (one row per plot: id, village,
                                        survey_no, area_ha, centroid lat/lon)
"""

import glob
import os

import geopandas as gpd
import pandas as pd

RAW_DIR = "data/raw/shapefiles_2018_19"
OUT_DIR = "data/processed"
METRIC_CRS = "EPSG:32643"  # UTM zone 43N — correct for this longitude band (72-78E)
GEOGRAPHIC_CRS = "EPSG:4326"


def load_all_shapefiles(raw_dir: str) -> gpd.GeoDataFrame:
    shp_paths = sorted(glob.glob(os.path.join(raw_dir, "*.shp")))
    if not shp_paths:
        raise FileNotFoundError(f"No .shp files found under {raw_dir}")

    frames = []
    for path in shp_paths:
        village = os.path.splitext(os.path.basename(path))[0]
        gdf = gpd.read_file(path)
        gdf["village"] = village.strip().title()
        frames.append(gdf)
        print(f"  loaded {village}: {len(gdf)} features, CRS={gdf.crs}")

    combined = pd.concat(frames, ignore_index=True)
    combined = gpd.GeoDataFrame(combined, geometry="geometry", crs=frames[0].crs)
    return combined


def repair_and_dedupe(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    before = len(gdf)

    # Fix invalid geometries (self-intersections etc.)
    gdf["geometry"] = gdf["geometry"].apply(
        lambda geom: geom if geom.is_valid else geom.buffer(0)
    )

    # Drop exact duplicate polygons within the same village
    # (catches the BE8 / NH4 repeats found in the raw data)
    gdf["_geom_wkt"] = gdf["geometry"].apply(lambda g: g.wkt)
    dupe_mask = gdf.duplicated(subset=["village", "_geom_wkt"], keep="first")
    n_dupes = int(dupe_mask.sum())
    if n_dupes:
        dupe_rows = gdf.loc[dupe_mask, ["village", "Name", "ID"]]
        print(f"  dropping {n_dupes} duplicate polygon(s):")
        print(dupe_rows.to_string(index=False))
    gdf = gdf.loc[~dupe_mask].drop(columns="_geom_wkt").reset_index(drop=True)

    print(f"  {before} -> {len(gdf)} plots after cleanup")
    return gdf


def add_ids_and_geometry_fields(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.to_crs(METRIC_CRS)

    # Global unique ID: <village>_<3-digit running number>, stable regardless
    # of the original (non-unique) Name field
    gdf["plot_id"] = (
        gdf["village"].str.lower()
        + "_"
        + (gdf.groupby("village").cumcount() + 1).astype(str).str.zfill(3)
    )

    gdf["area_ha"] = gdf.geometry.area / 10_000

    centroids_wgs84 = gdf.geometry.centroid.to_crs(GEOGRAPHIC_CRS)
    gdf["centroid_lon"] = centroids_wgs84.x
    gdf["centroid_lat"] = centroids_wgs84.y

    # keep a tidy set of columns; original Name/Survey_No kept for traceability
    cols = [
        "plot_id",
        "village",
        "Name",
        "Survey_No",
        "area_ha",
        "centroid_lat",
        "centroid_lon",
        "geometry",
    ]
    gdf = gdf.rename(columns={"Name": "orig_name", "Survey_No": "survey_no"})
    gdf = gdf[
        [c.replace("Name", "orig_name").replace("Survey_No", "survey_no") for c in cols]
    ]
    return gdf


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading raw shapefiles...")
    raw = load_all_shapefiles(RAW_DIR)

    print("\nRepairing geometries and removing duplicates...")
    clean = repair_and_dedupe(raw)

    print("\nAssigning plot IDs and computing area/centroids...")
    final = add_ids_and_geometry_fields(clean)

    gpkg_path = os.path.join(OUT_DIR, "plots_master.gpkg")
    geojson_path = os.path.join(OUT_DIR, "plots_master.geojson")
    csv_path = os.path.join(OUT_DIR, "plots_summary.csv")

    final.to_file(gpkg_path, driver="GPKG")
    final.to_crs(GEOGRAPHIC_CRS).to_file(geojson_path, driver="GeoJSON")
    final.drop(columns="geometry").to_csv(csv_path, index=False)

    print(f"\nWrote {gpkg_path}")
    print(f"Wrote {geojson_path}")
    print(f"Wrote {csv_path}")

    print("\n--- Summary ---")
    print(f"Total plots: {len(final)}")
    print(f"Total area: {final['area_ha'].sum():.2f} ha")
    print(final.groupby("village")["area_ha"].agg(["count", "sum", "mean"]).round(2))


if __name__ == "__main__":
    main()
