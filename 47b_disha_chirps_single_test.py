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
# Load first plot and explicitly construct 2D geometry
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

coords3d = feature[
    "geometry"
]["coordinates"]


coords2d = [
    [
        [
            float(pt[0]),
            float(pt[1])
        ]
        for pt in ring
    ]
    for ring in coords3d
]


geometry = ee.Geometry.Polygon(
    coords2d,
    proj="EPSG:4326",
    geodesic=False
)


plot = ee.Feature(
    geometry,
    {
        "plot_id": str(plot_id)
    }
)


# ------------------------------------------------------------
# Pick one known CHIRPS day
# ------------------------------------------------------------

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


print(
    "\nImage bands:"
)

print(
    image.bandNames().getInfo()
)


# ------------------------------------------------------------
# Direct reduceRegion
# ------------------------------------------------------------

result = image.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=geometry,
    scale=5566,
    maxPixels=1e8
)


print(
    "\nDirect reduceRegion:"
)

print(
    result.getInfo()
)


# ------------------------------------------------------------
# reduceRegions test
# ------------------------------------------------------------

fc = ee.FeatureCollection([
    plot
])


reduced = image.reduceRegions(
    collection=fc,
    reducer=ee.Reducer.mean(),
    scale=5566,
    tileScale=4
)


print(
    "\nreduceRegions:"
)

print(
    reduced.getInfo()
)