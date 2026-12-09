
# -*- coding: utf-8 -*-
"""
Created on Tue Sep  1 10:51:24 2026

@author: oljb
"""

import math
from pathlib import Path

import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import requests

import rasterio
from rasterio.merge import merge
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.plot import show

from matplotlib.colors import LightSource
from matplotlib_scalebar.scalebar import ScaleBar
from matplotlib_map_utils import north_arrow
import contextily as ctx




# ============================================================
# SETTINGS
# ============================================================

SHP = (
    r"C:\Users\oljb\OneDrive - Multiconsult\oppdrag"
    r"\Albania 2\Moglice 2026\SHP\regionsClipped.shp"
)

# Folder where Copernicus GLO-30 tiles are downloaded/cached
DEM_CACHE = Path(
    r"C:\Users\oljb\OneDrive - Multiconsult\oppdrag\Albania 2\Moglice 2026\Computed raster"
)

DEM_CACHE.mkdir(
    parents=True,
    exist_ok=True
)

savepath = r"C:\Users\oljb\OneDrive - Multiconsult\oppdrag\Albania 2\Moglice 2026\Plots\mapRegions.png"

# ============================================================
# HILLSHADE SETTINGS
# ============================================================

AZIMUTH = 315
ALTITUDE = 45

# Vertical exaggeration
VERT_EXAG = 1.0

# Hillshade transparency
HILLSHADE_ALPHA = 0.3


# ============================================================
# COPERNICUS GLO-30
# ============================================================

BASE_URL = (
    "https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com"
)


def tile_name(lat, lon):
    """
    Generate the Copernicus GLO-30 tile name.

    Examples
    --------
    59, 10   -> N59_00_E010_00
    59, -10  -> N59_00_W010_00
    -1, 10   -> S01_00_E010_00
    """

    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"

    return (
        f"{ns}{abs(lat):02d}_00_"
        f"{ew}{abs(lon):03d}_00"
    )


def download_glo30_tile(lat, lon, download_dir):
    """
    Download one Copernicus GLO-30 COG.

    Parameters
    ----------
    lat : int
        Southern latitude of the 1 x 1 degree tile.

    lon : int
        Western longitude of the 1 x 1 degree tile.

    download_dir : Path
        Directory where the tile should be stored.

    Returns
    -------
    Path
        Local path to the downloaded GeoTIFF.
    """

    tile = tile_name(lat, lon)

    directory = (
        f"Copernicus_DSM_COG_10_{tile}_DEM"
    )

    filename = (
        f"Copernicus_DSM_COG_10_{tile}_DEM.tif"
    )

    url = (
        f"{BASE_URL}/"
        f"{directory}/"
        f"{filename}"
    )

    local_file = download_dir / filename

    # --------------------------------------------------------
    # Already downloaded?
    # --------------------------------------------------------

    if local_file.exists():

        print(
            f"Already downloaded: {filename}"
        )

        return local_file


    # --------------------------------------------------------
    # Download
    # --------------------------------------------------------

    print(
        f"Downloading: {filename}"
    )

    response = requests.get(
        url,
        stream=True,
        timeout=120
    )

    if response.status_code != 200:

        raise RuntimeError(
            f"Could not download tile:\n"
            f"{url}\n"
            f"HTTP {response.status_code}"
        )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    with open(
        local_file,
        "wb"
    ) as f:

        for chunk in response.iter_content(
            chunk_size=1024 * 1024
        ):

            if chunk:
                f.write(chunk)


    print(
        f"Saved: {local_file}"
    )

    return local_file


# ============================================================
# LOAD SHAPEFILE
# ============================================================

gdf = gpd.read_file(
    SHP
)

print(
    gdf.head()
)

print(
    "Original CRS:",
    gdf.crs
)


# ============================================================
# FIND DEM TILES
# ============================================================

# Convert only for determining the required
# geographic DEM tiles.

gdf_wgs84 = gdf.to_crs(
    "EPSG:4326"
)


min_lon, min_lat, max_lon, max_lat = (
    gdf_wgs84.total_bounds
)


# Small margin around the plotting area.
#
# This means the hillshade extends slightly beyond
# the polygon extent.

margin = 0.02

min_lon -= margin
min_lat -= margin
max_lon += margin
max_lat += margin


# ============================================================
# DETERMINE 1 x 1 DEGREE TILES
# ============================================================

min_lon_tile = math.floor(
    min_lon
)

max_lon_tile = math.floor(
    max_lon
)

min_lat_tile = math.floor(
    min_lat
)

max_lat_tile = math.floor(
    max_lat
)


print()
print("Required DEM tiles:")
print(
    f"Longitude: {min_lon_tile} to {max_lon_tile}"
)
print(
    f"Latitude:  {min_lat_tile} to {max_lat_tile}"
)
print()


# ============================================================
# DOWNLOAD TILES
# ============================================================

tile_files = []


for lat in range(
    min_lat_tile,
    max_lat_tile + 1
):

    for lon in range(
        min_lon_tile,
        max_lon_tile + 1
    ):

        try:

            tile_file = download_glo30_tile(
                lat,
                lon,
                DEM_CACHE
            )

            tile_files.append(
                tile_file
            )

        except RuntimeError as e:

            print(e)

            print(
                f"Skipping tile "
                f"{lat}, {lon}"
            )


if not tile_files:

    raise RuntimeError(
        "No Copernicus GLO-30 tiles were "
        "successfully downloaded."
    )


# ============================================================
# OPEN DEM TILES
# ============================================================

src_datasets = []


for filename in tile_files:

    src_datasets.append(
        rasterio.open(filename)
    )


# ============================================================
# MOSAIC DEM TILES
# ============================================================

print(
    "Mosaicking DEM tiles..."
)


dem, dem_transform = merge(
    src_datasets
)


# First band
dem = dem[0]


# CRS
dem_crs = src_datasets[0].crs


print(
    "DEM CRS:",
    dem_crs
)

print(
    "DEM shape:",
    dem.shape
)


# ============================================================
# CONVERT NODATA TO NaN
# ============================================================

dem = dem.astype(
    "float32"
)


nodata = src_datasets[0].nodata


if nodata is not None:

    dem[
        dem == nodata
    ] = np.nan


# ============================================================
# REPROJECT ENTIRE DEM TO WEB MERCATOR
# ============================================================

#
# IMPORTANT:
#
# We do NOT clip the DEM to the shapefile.
#
# The entire DEM mosaic is reprojected.
#

dst_crs = "EPSG:3857"


left, bottom, right, top = (
    rasterio.transform.array_bounds(
        dem.shape[0],
        dem.shape[1],
        dem_transform
    )
)


dst_transform, dst_width, dst_height = (
    calculate_default_transform(
        dem_crs,
        dst_crs,
        dem.shape[1],
        dem.shape[0],
        left,
        bottom,
        right,
        top
    )
)


print(
    "Reprojecting DEM..."
)


dem_3857 = np.full(
    (dst_height, dst_width),
    np.nan,
    dtype="float32"
)


reproject(
    source=dem,
    destination=dem_3857,
    src_transform=dem_transform,
    src_crs=dem_crs,
    dst_transform=dst_transform,
    dst_crs=dst_crs,
    resampling=Resampling.bilinear,
    src_nodata=np.nan,
    dst_nodata=np.nan
)


# ============================================================
# CALCULATE HILLSHADE
# ============================================================

print(
    "Calculating hillshade..."
)


valid = np.isfinite(
    dem_3857
)


# Fill invalid areas temporarily.
#
# These areas are outside the valid DEM coverage.
# They will be restored to NaN afterwards.

if not np.all(valid):

    mean_elevation = np.nanmean(
        dem_3857
    )

    dem_for_hillshade = np.where(
        valid,
        dem_3857,
        mean_elevation
    )

else:

    dem_for_hillshade = dem_3857


# ------------------------------------------------------------
# Hillshade
# ------------------------------------------------------------

ls = LightSource(
    azdeg=AZIMUTH,
    altdeg=ALTITUDE
)


hillshade = ls.hillshade(
    dem_for_hillshade,
    vert_exag=VERT_EXAG
)


# Restore areas without DEM data.
hillshade[
    ~valid
] = np.nan


# ============================================================
# REPROJECT VECTOR DATA
# ============================================================

gdf = gdf.to_crs(
    "EPSG:3857"
)


# ============================================================
# PLOT
# ============================================================

fig, ax = plt.subplots(
    figsize=(10, 8)
)



# ============================================================
# HILLSHADE BACKGROUND
# ============================================================

show(
    hillshade,
    ax=ax,
    transform=dst_transform,
    cmap="gray",
    vmin=0,
    vmax=1,
    alpha=HILLSHADE_ALPHA,
    zorder=1
)



# ============================================================
# SATELLITE / AERIAL IMAGERY
# ============================================================

ctx.add_basemap(
    ax,
    source=ctx.providers.Esri.WorldImagery,
    crs=gdf.crs,
    attribution="© Esri",
    zorder=1,
    alpha = 0.3
)

# ============================================================
# POLYGONS
# ============================================================

gdf.plot(
    ax=ax,
    column="region",
    categorical=True,
    cmap="Set2",
    edgecolor="black",
    linewidth=0.8,
    alpha=0.55,
    legend=True,
    legend_kwds={
        "title": "Regions",
        "loc": "lower right",
        "frameon": True,
        "framealpha": 0.9,
    },
    zorder=3
)


# ============================================================
# MAP EXTENT WITH BUFFER
# ============================================================

xmin, ymin, xmax, ymax = gdf.total_bounds

width = xmax - xmin
height = ymax - ymin

# Buffer as percentage of map dimensions
BUFFER = 0.08

xmin -= width * BUFFER
xmax += width * BUFFER
ymin -= height * BUFFER
ymax += height * BUFFER

ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

# ============================================================
# SCALE BAR
# ============================================================

scalebar = ScaleBar(
    dx=1,
    units="m",
    location="lower left",
    box_alpha=0.85
)

ax.add_artist(
    scalebar
)


# ============================================================
# NORTH ARROW
# ============================================================

north_arrow(
    ax=ax,
    location="upper left",
    scale=0.2,
    rotation={
        "crs": gdf.crs
    },
    fancy=True,
    shadow=False,
    label={
        "text": "N"
    }
)


# ============================================================
# FINAL APPEARANCE
# ============================================================

ax.set_axis_off()

plt.tight_layout()

plt.savefig(savepath, dpi = 300)

plt.show()


# ============================================================
# CLOSE DEM FILES
# ============================================================

for dataset in src_datasets:

    dataset.close()

