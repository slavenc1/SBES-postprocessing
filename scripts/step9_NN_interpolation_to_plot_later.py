# -*- coding: utf-8 -*-
"""
Created on Thu Nov 13 13:42:32 2025

@author: oljb
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from rasterio.transform import from_origin
from scipy.interpolate import griddata
from shapely.geometry import Point, mapping

from sbes.config import load_config

config = load_config()
paths = config["paths"]
variables = config["variables"]
# -----------------------------------


def interpolate_points_to_raster(
    point_shp,
    polygon_shp,
    value_field,
    resolution,
    output_raster,
    target_epsg=None
):
    """
    Interpolates point data to a raster surface and clips it using a polygon.

    Parameters:
        point_shp (str): Path to point shapefile with values.
        polygon_shp (str): Path to polygon shapefile for clipping.
        value_field (str): Attribute name in point shapefile to interpolate.
        resolution (float): Output raster cell size (in same units as target CRS).
        output_raster (str): Path to save the output raster (GeoTIFF).
        target_epsg (int, optional): EPSG code to reproject data before interpolation.
                                     Useful if data are in degrees but resolution is in meters.
    """

    # --- Load data ---
    points = gpd.read_file(point_shp)
    polygon = gpd.read_file(polygon_shp)
    

    # --- Clean data ---
    #points = points.dropna(subset=[value_field])

    # --- Reproject if needed ---
    if target_epsg is not None:
        points = points.to_crs(epsg=target_epsg)
        polygon = polygon.to_crs(epsg=target_epsg)
    elif points.crs != polygon.crs:
        points = points.to_crs(polygon.crs)
    
    #make shure the points are valid
    points = points[~points.geometry.is_empty]
    points = points[points.geometry.notna()]
    points = points[np.isfinite(points[value_field])]

    # --- Merge polygons if multiple ---
    poly = polygon.unary_union

    # --- Prepare grid for interpolation ---
    minx, miny, maxx, maxy = poly.bounds
    grid_x, grid_y = np.mgrid[minx:maxx:resolution, miny:maxy:resolution]

    # --- Extract point coordinates and values ---
    values = points[value_field].values
    coords = np.array([points.geometry.x, points.geometry.y]).T
    valid = np.isfinite(coords).all(axis=1)
    
    coords = coords[valid]
    values = values[valid]


    # --- Perform linear interpolation ---
    grid_z = griddata(coords, values, (grid_x, grid_y), method='nearest')

    # Flip grid to match raster coordinate system (top-down)
    grid_z = np.flipud(grid_z.T)

    # --- Define raster metadata ---
    transform = from_origin(minx, maxy, resolution, resolution)
    out_meta = {
        'driver': 'GTiff',
        'height': grid_z.shape[0],
        'width': grid_z.shape[1],
        'count': 1,
        'dtype': 'float32',
        'crs': polygon.crs,
        'transform': transform,
        'nodata': np.nan
    }

    # --- Save temporary raster ---
    temp_raster = output_raster.replace('.tif', '_temp.tif')
    with rasterio.open(temp_raster, 'w', **out_meta) as dst:
        dst.write(grid_z.astype('float32'), 1)

    # --- Clip raster with polygon ---
    with rasterio.open(temp_raster) as src:
        out_image, out_transform = mask(src, [mapping(poly)], crop=True)
        out_meta = src.meta.copy()
        out_meta.update({
            "height": out_image.shape[1],
            "width": out_image.shape[2],
            "transform": out_transform,
            "nodata": np.nan
        })

    # --- Save final clipped raster ---
    with rasterio.open(output_raster, 'w', **out_meta) as dest:
        dest.write(out_image)

    print(f"✅ Interpolated and clipped raster saved to: {output_raster}")
# ---------------


# Read attribute data from CSV
Excel = pd.read_csv(paths["echoData_with_WL"])

# Create geometry column from longitude and latitude
geometry = [Point(xy) for xy in zip(Excel["longitude"], Excel["latitude"])]


# Create GeoDataFrame
gdf = gpd.GeoDataFrame(Excel, geometry=geometry)

# Set coordinate reference system (WGS84: EPSG 4326)
gdf.set_crs(epsg=4326, inplace=True)

# Dry bulk density (DBD)
gdf["DBD"] = variables["dbd_slope"] * gdf["SvE1"] + variables["dbd_intercept"]

# Wet bulk density (WBD)
gdf["WBD"] = variables["wbd_slope"] * gdf["SvE1"] + variables["wbd_intercept"]

# DWO
gdf["DWO"] = variables["dwo_slope"] * gdf["SvE1"] + variables["dwo_intercept"]

# D50 from SvE2
gdf["D50"] = variables["d50_slope"] * gdf["SvE2"] + variables["d50_intercept"]

output_shp = paths["interpolation_points_shp"]
Path(output_shp).parent.mkdir(parents=True, exist_ok=True)
gdf.to_file(output_shp)

outline = paths["interpolation_outline_shp"]
raster_directory = Path(paths["computed_raster_directory"])
raster_directory.mkdir(parents=True, exist_ok=True)

interpolate_points_to_raster(
    output_shp,
    outline,
    "D50",
    5,
    str(raster_directory / "D50.tif"),
    target_epsg=32634,
)
interpolate_points_to_raster(
    output_shp, outline, "DBD", 5, str(raster_directory / "DBD.tif")
)
interpolate_points_to_raster(
    output_shp, outline, "WBD", 5, str(raster_directory / "WBD.tif")
)
interpolate_points_to_raster(
    output_shp, outline, "DWO", 5, str(raster_directory / "DWO.tif")
)

