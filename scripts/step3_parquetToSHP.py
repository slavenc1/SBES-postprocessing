# -*- coding: utf-8 -*-
"""
Created on Wed Sep 24 14:07:58 2025

@author: oljb
"""

# -*- coding: utf-8 -*-
"""
Created on Sat May 31 20:45:08 2025

@author: oljb
"""
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from sbes.config import load_config


if __name__ != "__main__":
    raise RuntimeError("step3_parquetToSHP.py must be run as a script.")

config = load_config()
parquet_file = config["paths"]["merged_parquet"]
output_shp = config["paths"]["merged_shp"]

# Read parquet file
df = pd.read_parquet(parquet_file)

# Keep only required columns
columns_to_keep = [
    "longitude",
    "latitude",
    "water_depth",
]
df_filtered = df[columns_to_keep]

# Create geometry from longitude/latitude
geometry = [
    Point(xy)
    for xy in zip(df_filtered["longitude"], df_filtered["latitude"])
]

# Create GeoDataFrame
gdf = gpd.GeoDataFrame(
    df_filtered.drop(["longitude", "latitude"], axis=1),
    geometry=geometry
)

# Set CRS to WGS84
gdf.set_crs(epsg=4326, inplace=True)

# Save as shapefile
gdf.to_file(output_shp)

print(f"Shapefile saved to: {output_shp}")