# -*- coding: utf-8 -*-
"""
Created on Wed Sep 2 10:40:22 2025

@author: oljb
"""

import geopandas as gpd
import pandas as pd

from sbes.config import load_config

config = load_config()
paths = config["paths"]
variables = config["variables"]

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------
shp2 = paths["interpolation_points_shp"]
shp1 = paths["all_echo_data_with_WL_without_Sv_shp"]

output_shp = paths["merged_all_points_w_Sv_sediment_properties_bed_elev"]

# Field used for prioritization
priority_field = "SvE1"

# Optional specific value to prioritize
priority_value = None

# Duplicate tolerance (metres)
tolerance = 0.01

# Working CRS for distance calculations
working_crs = variables["target_crs"]

# --------------------------------------------------
# READ FILES
# --------------------------------------------------
gdf1 = gpd.read_file(shp1)
gdf2 = gpd.read_file(shp2)

# Store original CRS
original_crs = gdf1.crs

# --------------------------------------------------
# ENSURE PRIORITY FIELD EXISTS
# --------------------------------------------------
if priority_field not in gdf1.columns:
    gdf1[priority_field] = pd.NA

if priority_field not in gdf2.columns:
    gdf2[priority_field] = pd.NA

# --------------------------------------------------
# MATCH CRS
# --------------------------------------------------
if gdf1.crs != gdf2.crs:
    gdf2 = gdf2.to_crs(gdf1.crs)

# --------------------------------------------------
# REMOVE INVALID GEOMETRIES
# --------------------------------------------------
def clean_wgs84(gdf, name):

    initial_count = len(gdf)

    # Remove null/empty geometries
    gdf = gdf[
        gdf.geometry.notna() &
        ~gdf.geometry.is_empty
    ].copy()

    # Only check coordinate limits when CRS is geographic
    x = gdf.geometry.x
    y = gdf.geometry.y

    valid = (
        x.between(-180, 180) &
        y.between(-90, 90)
    )

    removed = (~valid).sum()

    print(f"{name}: removed {removed} invalid WGS84 points")
    print(f"{name}: kept {valid.sum()} of {initial_count} points")

    return gdf.loc[valid].copy()

# --------------------------------------------------
# CLEAN INPUT DATA
# --------------------------------------------------
if gdf1.crs.is_geographic:

    print(f"Input CRS is geographic ({gdf1.crs})")

    gdf1 = clean_wgs84(gdf1, "gdf1")
    gdf2 = clean_wgs84(gdf2, "gdf2")

    print(f"Reprojecting to {working_crs} for tolerance calculations")

    gdf1 = gdf1.to_crs(working_crs)
    gdf2 = gdf2.to_crs(working_crs)

# --------------------------------------------------
# MERGE FILES
# --------------------------------------------------
gdf = pd.concat([gdf1, gdf2], ignore_index=True, sort=False)
gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs=gdf1.crs)

# --------------------------------------------------
# CREATE LOCATION GROUPS
# --------------------------------------------------
if tolerance == 0:

    gdf["group_x"] = gdf.geometry.x
    gdf["group_y"] = gdf.geometry.y

else:

    gdf["group_x"] = (
        gdf.geometry.x.div(tolerance)
        .round()
        .astype("Int64")
    )

    gdf["group_y"] = (
        gdf.geometry.y.div(tolerance)
        .round()
        .astype("Int64")
    )

# --------------------------------------------------
# CREATE PRIORITY FLAG
# --------------------------------------------------
if priority_value is None:

    # Prioritize features having a value in SvE1
    gdf["_priority"] = gdf[priority_field].notna().astype(int)

else:

    gdf["_priority"] = (
        gdf[priority_field] == priority_value
    ).astype(int)

# --------------------------------------------------
# SORT BY PRIORITY
# --------------------------------------------------
gdf = gdf.sort_values(
    by="_priority",
    ascending=False
)

# --------------------------------------------------
# REMOVE DUPLICATES
# --------------------------------------------------
attribute_columns = [
    column for column in gdf.columns
    if column not in {
        "geometry",
        "group_x",
        "group_y",
        "_priority",
    }
    and pd.api.types.is_numeric_dtype(gdf[column])
]

for column in attribute_columns:
    gdf[column] = gdf.groupby(
        ["group_x", "group_y"],
        sort=False,
        dropna=False
    )[column].transform("mean")

result = gdf.drop_duplicates(
    subset=["group_x", "group_y"],
    keep="first"
)

# --------------------------------------------------
# CLEANUP
# --------------------------------------------------
result = result.drop(
    columns=["group_x", "group_y", "_priority"]
)

# --------------------------------------------------
# REPROJECT BACK
# --------------------------------------------------
if result.crs != original_crs:
    result = result.to_crs(original_crs)

# --------------------------------------------------
# SAVE OUTPUT
# --------------------------------------------------
result.to_file(output_shp)

print(f"Input points after cleaning: {len(gdf)}")
print(f"Output points: {len(result)}")
print(f"Saved to: {output_shp}")
