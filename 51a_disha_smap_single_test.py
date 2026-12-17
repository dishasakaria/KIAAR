from pathlib import Path
import json

import ee


BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"

PLOTS = PROC / "plots_master.geojson"

PROJECT = "utopian-bonito-467617-p4"

ee.Initialize(
    project=PROJECT
)


# ------------------------------------------------------------
# Load first Disha plot
# ------------------------------------------------------------

with open(
    PLOTS,
    "r",
    encoding="utf-8"
) as f:
    geojson = json.load(f)

feature = geojson["features"][0]

plot_id = feature[
    "properties"
]["plot_id"]

coords = feature[
    "geometry"
]["coordinates"][0]

coords2d = [
    [
        float(pt[0]),
        float(pt[1])
    ]
    for pt in coords
]

geometry = ee.Geometry.Polygon(
    [coords2d],
    proj="EPSG:4326",
    geodesic=False
)

centroid = geometry.centroid(
    maxError=100
)


# ------------------------------------------------------------
# SMAP L4
# ------------------------------------------------------------

date = "2024-04-01"

image = (
    ee.ImageCollection(
        "NASA/SMAP/SPL4SMGP/008"
    )
    .filterDate(
        date,
        "2024-04-02"
    )
    .first()
)


print(
    "Plot:",
    plot_id
)

print(
    "Date:",
    date
)


# ------------------------------------------------------------
# Bands
# ------------------------------------------------------------

print(
    "\nBands:"
)

print(
    image.bandNames().getInfo()
)


# ------------------------------------------------------------
# Projection
# ------------------------------------------------------------

print(
    "\nProjection:"
)

print(
    image.select(
        "sm_surface"
    ).projection().getInfo()
)


# ------------------------------------------------------------
# Sample at centroid
# ------------------------------------------------------------

print(
    "\nSample at centroid:"
)

sample = image.sample(
    region=centroid,
    scale=11000,
    numPixels=1,
    geometries=True
)

print(
    sample.getInfo()
)


# ------------------------------------------------------------
# Selected soil-moisture bands
# ------------------------------------------------------------

selected = image.select(
    [
        "sm_surface",
        "sm_rootzone",
        "sm_surface_wetness",
        "sm_rootzone_wetness",
    ]
)

print(
    "\nSelected-band sample:"
)

print(
    selected.sample(
        region=centroid,
        scale=11000,
        numPixels=1,
        geometries=True
    ).getInfo()
)

