# -*- coding: utf-8 -*-
"""
Created on Mon Aug 25 13:43:09 2025

@author: oljb
"""

import geopandas as gpd
import pandas as pd
from sbes.config import load_config


config = load_config()

filtered_parquet = config["paths"]["filtered_parquet"]
merged_parquet = config["paths"]["merged_parquet"]
filtered_shp = config["paths"]["filtered_shp"]
buffer_shp = config["paths"]["buffer_shp"]

keep_columns = ["name", "water_depth_m"]

def filter_parquet_inside_buffer(
        parquet_path,
        buffer_shp,
        output_parquet,
        output_shapefile,
        keep_columns=None,        # list of column names to keep in shapefile
        lon_col="longitude",
        lat_col="latitude"
    ):
    """
    Reads a parquet file with lon/lat columns, converts to points,
    selects only those inside the buffer shapefile, and exports:

        • filtered parquet
        • shapefile with selected columns

    Parameters
    ----------
    keep_columns : list or None
        Columns to keep in the output shapefile.
        If None → keep all original columns.
    """

    # 1. Read buffer polygon(s)
    gdf_buffer = gpd.read_file(buffer_shp)

    # 2. Read parquet
    df = pd.read_parquet(parquet_path)

    # 3. Convert lon/lat → geometry
    gdf_points = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
        crs="EPSG:4326"  # modify if necessary
    )

    # 4. Reproject if needed
    if gdf_points.crs != gdf_buffer.crs:
        gdf_points = gdf_points.to_crs(gdf_buffer.crs)

    # 5. Select points inside buffer (fast unary union)
    gdf_selected = gdf_points[gdf_points.within(gdf_buffer.unary_union)]

    # 6. Save to parquet (drop geometry column)
    gdf_selected.drop(columns="geometry").to_parquet(output_parquet, index=False)

    # 7. Export shapefile with selected columns
    if keep_columns is not None:
        cols = [c for c in keep_columns if c in gdf_selected.columns]
        cols.append("geometry")
        gdf_selected[cols].to_file(output_shapefile)
    else:
        gdf_selected.to_file(output_shapefile)

    print("---------------")
    print(f"Rows before filtering: {len(df)}")
    print(f"Rows inside buffer:   {len(gdf_selected)}")
    print("Saved:")
    print(f"  • Parquet   → {output_parquet}")
    print(f"  • Shapefile → {output_shapefile}")

    return gdf_selected


# ----- fix this part --------
filter_parquet_inside_buffer(
        merged_parquet,
        buffer_shp,
        filtered_parquet,
        filtered_shp,
        keep_columns=None,        # list of column names to keep in shapefile
        lon_col="longitude",
        lat_col="latitude"
    )
