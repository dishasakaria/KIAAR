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


# ============================================================
# LOAD FIRST PLOT
# ============================================================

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
        float(p[0]),
        float(p[1])
    ]
    for p in coords
]

geometry = ee.Geometry.Polygon(
    [coords2d],
    proj="EPSG:4326",
    geodesic=False
)

centroid = geometry.centroid(
    maxError=1
)


# ============================================================
# GET CHIRPS IMAGE
# ============================================================

date = "2024-04-01"

image = (
    ee.ImageCollection(
        "UCSB-CHG/CHIRPS/DAILY"
    )
    .filterDate(
        date,
        "2024-04-02"
    )
    .select(
        "precipitation"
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


# ============================================================
# IMAGE INFO
# ============================================================

print(
    "\nImage ID:"
)

print(
    image.id().getInfo()
)


print(
    "\nImage projection:"
)

print(
    image.select(
        "precipitation"
    ).projection().getInfo()
)


print(
    "\nImage footprint:"
)

print(
    image.geometry().bounds().getInfo()
)


# ============================================================
# CENTROID
# ============================================================

print(
    "\nCentroid:"
)

print(
    centroid.getInfo()
)


# ============================================================
# SAMPLE AT CENTROID
# ============================================================

print(
    "\nSample at centroid:"
)

sample = image.sample(
    region=centroid,
    scale=5566,
    numPixels=10,
    geometries=True
)

print(
    sample.getInfo()
)


# ============================================================
# SAMPLE WITH SMALL BUFFER
# ============================================================

print(
    "\nSample with 10 km buffer:"
)

buffered = centroid.buffer(
    10000
)

sample_buffer = image.sample(
    region=buffered,
    scale=5566,
    numPixels=10,
    geometries=True
)

print(
    sample_buffer.getInfo()
)


# ============================================================
# REDUCE LARGE BUFFER
# ============================================================

print(
    "\nMean precipitation over 10 km buffer:"
)

buffer_result = image.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=buffered,
    scale=5566,
    maxPixels=1e8
)

print(
    buffer_result.getInfo()
)


# ============================================================
# BAND MASK
# ============================================================

print(
    "\nMask value at centroid:"
)

mask = image.mask()

mask_result = mask.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=buffered,
    scale=5566,
    maxPixels=1e8
)

print(
    mask_result.getInfo()
)