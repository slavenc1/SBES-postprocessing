# -*- coding: utf-8 -*-
"""
Created on Tue Aug 25 16:43:05 2026

@author: oljb
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from scipy.ndimage import gaussian_filter1d
from sbes.config import load_config

# -------------------------------------------------------
# INPUTS
# -------------------------------------------------------

config = load_config()
paths = config["paths"]
line_buffer_widths = config["variables"]["line_buffer_widths"]

POINTS = paths["interpolation_points_shp"]
REGIONS = paths["longitudinal_regions_shp"]
REGION_ATTRIBUTE = "region"
LINE_DIRECTORY = Path(paths["longitudinal_lines_directory"])
listeLines = sorted(
    str(line_file)
    for line_file in LINE_DIRECTORY.glob("*.shp")
)

PROFILE_OUTPUT_DIRECTORY = Path(paths["longitudinal_profile_directory"])
LINE_REGION_OUTPUT_DIRECTORY = Path(paths["longitudinal_line_regions_directory"])

PROFILE_ATTRIBUTES = ["R.W.L", "Bed elev", "DBD", "D50"]

if len(line_buffer_widths) != len(listeLines):
    raise ValueError(
        "The number of line_buffer_widths must match the number of input shapefiles."
    )

def select_closest_point_per_interval(
    points_gdf,
    interval_m=10
):
    """
    Divide the profile into intervals along the line and
    keep only the point closest to the line within each
    interval.

    Requires columns:
        distance_m
        offset_m

    Parameters
    ----------
    points_gdf : GeoDataFrame
    interval_m : float
        Length of interval along profile (m)

    Returns
    -------
    GeoDataFrame
    """

    gdf = points_gdf.copy()

    # Create interval number along profile
    gdf["interval_id"] = (
        np.floor(gdf["distance_m"] / interval_m)
    ).astype(int)

    # Find point with minimum offset in each interval
    idx = (
        gdf.groupby("interval_id")["offset_m"]
        .idxmin()
    )

    return (
        gdf.loc[idx]
        .sort_values("distance_m")
        .drop(columns=["interval_id"])
        .copy()
    )


def export_line_sections_by_region(
    line_file,
    regions_file,
    region_attribute,
    output_folder
):
    """
    Splits a profile line by region polygons and exports
    the line segments inside each region.

    Example output:
        lengdesnitt1_Upstream.shp
        lengdesnitt1_MidRiver.shp
    """

    line_gdf = gpd.read_file(line_file)
    regions = gpd.read_file(regions_file)

    # CRS
    if regions.crs != line_gdf.crs:
        regions = regions.to_crs(line_gdf.crs)

    line = line_gdf.geometry.union_all()

    line_name = Path(line_file).stem

    exported_files = {}

    for _, region in regions.iterrows():

        region_geom = region.geometry

        if not line.intersects(region_geom):
            continue

        line_part = line.intersection(region_geom)

        if line_part.is_empty:
            continue

        region_name = (
            str(region[region_attribute])
            .replace("/", "_")
            .replace("\\", "_")
            .replace(" ", "_")
        )

        output_file = (
            Path(output_folder)
            / f"{line_name}_{region_name}.shp"
        )

        gdf_out = gpd.GeoDataFrame(
            {
                region_attribute: [region_name]
            },
            geometry=[line_part],
            crs=line_gdf.crs
        )

        gdf_out.to_file(output_file)

        exported_files[region_name] = str(output_file)

        print(
            f"Exported: {line_name} | {region_name}"
        )

    return exported_files

def create_profile_points(
    points_file,
    line_file,
    output_points,
    output_plot=None,
    attributes=None,
    buffer_width=30
):
    """
    Creates profile points along a line.

    Output attributes:
        - chosen attributes
        - distance_m (distance along line)
        - offset_m (perpendicular distance to line)

    Parameters
    ----------
    points_file : str
    line_file : str
    output_points : str
    output_buffer : str, optional
    output_plot : str, optional
    attributes : list[str]
    buffer_width : float
    """

    if attributes is None:
        attributes = ["water_dept"]

    # --------------------------------------------------
    # Read data
    # --------------------------------------------------
    points = gpd.read_file(points_file)
    line_gdf = gpd.read_file(line_file)

    if points.crs is None:
        raise ValueError("Point dataset has no CRS.")

    if line_gdf.crs is None:
        raise ValueError("Line dataset has no CRS.")

    # --------------------------------------------------
    # Match CRS
    # --------------------------------------------------
    if points.crs != line_gdf.crs:
        points = points.to_crs(line_gdf.crs)

    # --------------------------------------------------
    # Use projected CRS for distance calculations
    # --------------------------------------------------
    if line_gdf.crs.is_geographic:
        projected_crs = line_gdf.estimate_utm_crs()

        points = points.to_crs(projected_crs)
        line_gdf = line_gdf.to_crs(projected_crs)

    else:
        projected_crs = line_gdf.crs

    # --------------------------------------------------
    # Merge lines
    # --------------------------------------------------
    line = line_gdf.geometry.union_all()

    # --------------------------------------------------
    # Buffer
    # --------------------------------------------------
    buffer = line.buffer(buffer_width)

    # --------------------------------------------------
    # Select points
    # --------------------------------------------------
    points_profile = points[
        points.geometry.within(buffer)
    ].copy()

    # --------------------------------------------------
    # Distance along line
    # --------------------------------------------------
    points_profile["distance_m"] = (
        points_profile.geometry.apply(
            lambda p: line.project(p)
        )
    )

    # --------------------------------------------------
    # Perpendicular distance to line
    # --------------------------------------------------
    points_profile["offset_m"] = (
        points_profile.geometry.distance(line)
    )

    # --------------------------------------------------
    # Sort along profile
    # --------------------------------------------------
    points_profile = points_profile.sort_values(
        "distance_m"
    )

    # --------------------------------------------------
    # Build output field list
    # --------------------------------------------------
    fields = [
        field
        for field in attributes
        if field in points_profile.columns
    ]

    output_gdf = points_profile[
        fields + ["distance_m", "offset_m", "geometry"]
    ].copy()

    # --------------------------------------------------
    # Save points
    # --------------------------------------------------
    output_gdf.to_file(output_points)


    print("--------------------------------")
    print("Projected CRS:", projected_crs)
    print("Points selected:", len(output_gdf))
    print("Output:", output_points)
    print("Columns:", list(output_gdf.columns))
    print("--------------------------------")

    return output_gdf



def create_profile_points_by_region(
    points_file,
    line_file,
    regions_file,
    region_attribute,
    output_base,
    attributes=None,
    buffer_width=30
):
    """
    Creates one profile shapefile per region intersected by the line.

    Output filenames become:

        output_base_<region_attribute>.shp

    Example:

        lengdesnitt_punkter1_Upstream.shp
        lengdesnitt_punkter1_MidRiver.shp

    Returns
    -------
    dict

        {
            region_name: output_shp_path
        }
    """

    if attributes is None:
        attributes = ["water_dept"]

    points = gpd.read_file(points_file)
    line_gdf = gpd.read_file(line_file)
    regions = gpd.read_file(regions_file)

    # ------------------------------------------
    # CRS handling
    # ------------------------------------------
    if points.crs != line_gdf.crs:
        points = points.to_crs(line_gdf.crs)

    if regions.crs != line_gdf.crs:
        regions = regions.to_crs(line_gdf.crs)

    if line_gdf.crs.is_geographic:

        projected_crs = line_gdf.estimate_utm_crs()

        points = points.to_crs(projected_crs)
        line_gdf = line_gdf.to_crs(projected_crs)
        regions = regions.to_crs(projected_crs)

    else:
        projected_crs = line_gdf.crs

    # ------------------------------------------
    # Merge line geometry
    # ------------------------------------------
    line = line_gdf.geometry.union_all()

    outputs = {}

    # ------------------------------------------
    # Loop through regions
    # ------------------------------------------
    for idx, region in regions.iterrows():

        region_geom = region.geometry

        if not line.intersects(region_geom):
            continue

        line_part = line.intersection(region_geom)

        if line_part.is_empty:
            continue

        buffer_geom = line_part.buffer(buffer_width)

        # --------------------------------------
        # Select points only near line segment
        # --------------------------------------
        selected_points = points[
            points.geometry.within(buffer_geom)
        ].copy()

        if len(selected_points) == 0:
            continue

        # --------------------------------------
        # Distance along ORIGINAL line
        # --------------------------------------
        selected_points["distance_m"] = (
            selected_points.geometry.apply(
                lambda p: line.project(p)
            )
        )

        selected_points["offset_m"] = (
            selected_points.geometry.distance(line_part)
        )
        
        selected_points = select_closest_point_per_interval(
        selected_points,
        interval_m=5
        )

        selected_points = selected_points.sort_values(
            "distance_m"
        )
        
        selected_points = selected_points.sort_values(
            "distance_m"
        )

        fields = [
            field
            for field in attributes
            if field in selected_points.columns
        ]

        output_gdf = selected_points[
            fields +
            ["distance_m", "offset_m", "geometry"]
        ].copy()

        region_name = str(region[region_attribute])

        region_name = (
            region_name
            .replace("/", "_")
            .replace("\\", "_")
            .replace(" ", "_")
        )

        output_file = (
            Path(output_base).with_suffix("")
        )

        output_file = (
            str(output_file)
            + "_"
            + region_name
            + ".shp"
        )

        output_gdf.to_file(output_file)

        outputs[region_name] = output_file

        print("--------------------------------")
        print("Region:", region_name)
        print("Points:", len(output_gdf))
        print("Output:", output_file)
        print("--------------------------------")

    return outputs

def extract_raster_profile(
    line_file,
    raster_file,
    sample_spacing=5
):
    """
    Sample raster values along a line.
    Returns DataFrame with:
        distance_m
        raster_value
    """

    line_gdf = gpd.read_file(line_file)

    with rasterio.open(raster_file) as src:

        if line_gdf.crs != src.crs:
            line_gdf = line_gdf.to_crs(src.crs)

        line = line_gdf.geometry.union_all()

        distances = np.arange(
            0,
            line.length,
            sample_spacing
        )

        points = [
            line.interpolate(d)
            for d in distances
        ]

        coords = [
            (p.x, p.y)
            for p in points
        ]

        values = [
            val[0]
            for val in src.sample(coords)
        ]

    df = pd.DataFrame({
        "distance_m": distances,
        "raster_value": values
    })
    
    # Remove negative values
    df = df[df["raster_value"] >= 0]
    
    return df



def smooth_profile(
    df,
    value_col="raster_value",
    smooth_length_m=50,
    grid_spacing_m=None,
):
    """
    Smooth profile values along distance, handling irregularly spaced
    points by interpolating onto a regular distance grid.

    Parameters
    ----------
    df : DataFrame
        Must contain 'distance_m' and value_col.
    value_col : str
        Column to smooth.
    smooth_length_m : float
        Approximate smoothing length (FWHM) in metres.
    grid_spacing_m : float, optional
        Spacing of the regular plotting grid. Defaults to the median
        spacing of the input points.

    Returns
    -------
    DataFrame
        Regularly spaced profile with columns:
        distance_m, distance_km, <value_col>_smooth
    """

    df = df.sort_values("distance_m")

    x = df["distance_m"].to_numpy(dtype=float)
    y = df[value_col].to_numpy(dtype=float)

    # Remove invalid values
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    # Remove duplicate distances
    x, idx = np.unique(x, return_index=True)
    y = y[idx]

    if len(x) < 2:
        raise ValueError("Need at least two valid points.")

    # Regular grid
    if grid_spacing_m is None:
        grid_spacing_m = np.median(np.diff(x))

    x_grid = np.arange(
        x.min(),
        x.max() + grid_spacing_m,
        grid_spacing_m
    )

    # Interpolate onto regular grid
    y_grid = np.interp(x_grid, x, y)

    # FWHM -> Gaussian sigma
    sigma_m = smooth_length_m / 2.355
    sigma_samples = sigma_m / grid_spacing_m

    # Smooth
    y_smooth = gaussian_filter1d(
        y_grid,
        sigma=sigma_samples,
        mode="nearest"
    )

    # Output
    return pd.DataFrame({
        "distance_m": x_grid,
        "distance_km": x_grid / 1000.0,
        value_col + "_smooth": y_smooth,
    })


# ------------------------------------------------------
# ------------------------------------------------------
# PRODUCE SHPs
# ------------------------------------------------------
# ------------------------------------------------------

PROFILE_OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
LINE_REGION_OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

profile_regions = []

for i, line_file in enumerate(listeLines):
    outputs = create_profile_points_by_region(
        points_file=POINTS,
        line_file=line_file,
        regions_file=REGIONS,
        region_attribute=REGION_ATTRIBUTE,
        output_base=str(PROFILE_OUTPUT_DIRECTORY / f"lengdesnitt_punkter{i + 1}.shp"),
        attributes=PROFILE_ATTRIBUTES,
        buffer_width=line_buffer_widths[i],
    )
    profile_regions.append(outputs)

line_region_outputs = []

for line_file in listeLines:

    outputs = export_line_sections_by_region(
        line_file=line_file,
        regions_file=REGIONS,
        region_attribute=REGION_ATTRIBUTE,
        output_folder=str(LINE_REGION_OUTPUT_DIRECTORY),
    )

    line_region_outputs.append(outputs)
    
    
