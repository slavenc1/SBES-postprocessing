# -*- coding: utf-8 -*-
"""
Created on Tue Aug 25 16:43:05 2026

@author: oljb
"""

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from scipy.ndimage import gaussian_filter1d

# -------------------------------------------------------
# INPUTS
# -------------------------------------------------------

PROJECT_DIRECTORY = Path(
    r"C:\Users\oljb\OneDrive - Multiconsult\oppdrag\Albania 2\Moglice oct 2026"
)
REGIONS = str(PROJECT_DIRECTORY / "Input" / "regions" / "regions.shp")
REGION_ATTRIBUTE = "region"
LINE_FILES = [
    str(PROJECT_DIRECTORY / "Input" / "lengdesnitt" / f"lengdesnitt{i}.shp")
    for i in range(1, 5)
]

# These are independent so surveys can be compared against any raster.
RASTER_PATH = (
    r"W:/O10260/10260703-01/10260703-01-03 ARBEIDSOMRAADE/"
    r"10260703-01 TVF/10260703-01-03 TEKNISKE PROGRAMFILER/OJB/"
    r"inndata/Measurements august 2026/Raster/Moglice/Combined_Bathymetry_2025.tif"
)
RASTER_LABEL = "DTM 2025 (moh.)"

# Profile files are produced by step9. Set optional sources to None to omit them.
SBES_2026_PROFILE_BASES = [
    str(PROJECT_DIRECTORY / "SHP" / f"lengdesnitt_punkter{i}.shp")
    for i in range(1, 5)
]
SBES_2025_PROFILE_BASES = None
ADCP_PROFILE_BASES = None

SBES_2026_FIELDS = {
    "elevation": "Bed elev",
    "density": "DBD",
    "d50": "D50",
}
SBES_2025_FIELDS = {
    "elevation": "Bed elev",
    "density": "DBD25",
    "d50": "D5025",
}
ADCP_ELEVATION_FIELD = "ELEV"

PLOT_OUTPUT_DIRECTORY = PROJECT_DIRECTORY / "Plots"
OUTPUT_LINE_REGIONS = PROJECT_DIRECTORY / "SHP" / "LineRegions"
LINE_NAMES = {
    "lengdesnitt1_Combined_Inlet_south_(1.5_km)": "Inlet south (1.5 km)",
    "lengdesnitt1_Combined_Near_dam": "Near dam 1",
    "lengdesnitt1_Combined_South_arm": "South arm",

    "lengdesnitt2_Combined_Inlet_north_(2_km)": "Inlet north (2 km)",
    "lengdesnitt2_Combined_Near_dam": "Near dam 2",
    "lengdesnitt2_Combined_North_arm": "North arm",

    "lengdesnitt3_Combined_Tributary_arm_1": "Tributary arm 1",
    "lengdesnitt4_Combined_Tributary_arm_2": "Tributary arm 2",
}

def generate_title(filename: str) -> str:

    stem = Path(filename).stem

    parts = stem.split("_")

    idx = next(
        i for i, p in enumerate(parts)
        if p.startswith("lengdesnitt")
    )

    line_key = "_".join(parts[idx:])

    return LINE_NAMES.get(line_key, line_key)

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
    line_file,
    regions_file,
    region_attribute,
    output_base,
):

    line_gdf = gpd.read_file(line_file)
    regions = gpd.read_file(regions_file)

    # CRS handling
    if regions.crs != line_gdf.crs:
        regions = regions.to_crs(line_gdf.crs)

    line = line_gdf.geometry.union_all()

    outputs = {}

    for _, region in regions.iterrows():

        region_geom = region.geometry

        if not line.intersects(region_geom):
            continue

        line_part = line.intersection(region_geom)

        if line_part.is_empty:
            continue

        region_name = str(region[region_attribute])
        region_name = (
            region_name
            .replace("/", "_")
            .replace("\\", "_")
            .replace(" ", "_")
        )

        output_file = str(Path(output_base).with_suffix("")) + "_" + region_name + ".shp"

        outputs[region_name] = output_file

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
    # Remove invalid raster elevations
    df = df[
        np.isfinite(df["raster_value"]) &
        (df["raster_value"] > 100)
    ].copy()
    
    return df

def plot_profile_split_raster(
    profile_file26,
    profile_file25,
    profile_fileADCP26,
    line_file,
    raster_file,
    raster_label,
    line_attribute26,
    line_attribute25,
    line_attributeADCP26,

    density_attribute26,
    density_attribute25,

    d50_attribute26,
    d50_attribute25,

    xlegend,
    ylegend_line,

    density_ylabel,
    density_label_2026,
    density_label_2025,
    density_ymin,
    density_ymax,

    d50_ylabel,
    d50_label_2026,
    d50_label_2025,
    d50_ymin,
    d50_ymax,

    output_plot,
    smooth_length_m,
    figsize=(12, 10.67)
):
    

    # -----------------------------------------
    # Read data
    # -----------------------------------------

    gdf26 = gpd.read_file(profile_file26)
    
    gdf25 = None
    if profile_file25 is not None:
        gdf25 = gpd.read_file(profile_file25)
    
    gdfADCP26 = None
    if profile_fileADCP26 is not None:
        gdfADCP26 = gpd.read_file(profile_fileADCP26)

    

    # -----------------------------------------
    # Raster profile
    # -----------------------------------------
    raster_df = extract_raster_profile(
        line_file=line_file,
        raster_file=raster_file,
        sample_spacing=5
    )

    raster_df_smooth = smooth_profile(
        raster_df,
        value_col="raster_value",
        smooth_length_m=smooth_length_m
    )

    # -----------------------------------------
    # -----------------------------------------
    # Point profile extent
    # -----------------------------------------
    plot_data26 = gdf26.copy()
    plot_data25 = gdf25.copy() if gdf25 is not None else None
    plot_dataADCP26 = (
        gdfADCP26.copy() if gdfADCP26 is not None else None
    )
    point_profiles = [plot_data26]
    if plot_data25 is not None:
        point_profiles.append(plot_data25)
    if plot_dataADCP26 is not None:
        point_profiles.append(plot_dataADCP26)

    profile_min_m = min(
        profile["distance_m"].min() for profile in point_profiles
    )
    profile_max_m = max(
        profile["distance_m"].max() for profile in point_profiles
    )
    # -----------------------------------------
    # Clip raster to the same extent as points
    # -----------------------------------------
    raster_df = raster_df[
        (raster_df["distance_m"] >= profile_min_m) &
        (raster_df["distance_m"] <= profile_max_m)
    ].copy()
    
    raster_df_smooth = raster_df_smooth[
        (raster_df_smooth["distance_m"] >= profile_min_m) &
        (raster_df_smooth["distance_m"] <= profile_max_m)
    ].copy()
    
    # -----------------------------------------
    # Reverse distance so zero is at the maximum profile distance.
    for profile in point_profiles:
        profile["distance_km"] = (
            profile_max_m - profile["distance_m"]
        ) / 1000.0

    raster_df["distance_km"] = (
        profile_max_m - raster_df["distance_m"]
    ) / 1000.0
    
    raster_df_smooth["distance_km"] = (
        profile_max_m - raster_df_smooth["distance_m"]
    ) / 1000.0
    # -----------------------------------------
    # Sort
    # -----------------------------------------
    plot_data26 = plot_data26.sort_values("distance_km")
    if plot_data25 is not None:
        plot_data25 = plot_data25.sort_values("distance_km")
    if plot_dataADCP26 is not None:
        plot_dataADCP26 = plot_dataADCP26.sort_values("distance_km")

    raster_df = raster_df.sort_values("distance_km")
    raster_df_smooth = raster_df_smooth.sort_values("distance_km")


    # -----------------------------------------
    # Smoothed profiles
    # -----------------------------------------
    plot_data26_smoothed = smooth_profile(
        plot_data26,
        value_col=line_attribute26,
        smooth_length_m=smooth_length_m
    )

    if gdf25 is not None:
        plot_data25_smoothed = smooth_profile(
            plot_data25,
            value_col=line_attribute25,
            smooth_length_m=smooth_length_m
        )

    plot_dataADCP26_smoothed = None
    if plot_dataADCP26 is not None:
        plot_dataADCP26_smoothed = smooth_profile(
            plot_dataADCP26,
            value_col=line_attributeADCP26,
            smooth_length_m=smooth_length_m,
        )

    smoothed_profiles = [plot_data26_smoothed]
    if plot_data25 is not None:
        smoothed_profiles.append(plot_data25_smoothed)
    if plot_dataADCP26_smoothed is not None:
        smoothed_profiles.append(plot_dataADCP26_smoothed)
    for profile in smoothed_profiles:
        profile["distance_km"] = (
            profile_max_m - profile["distance_m"]
        ) / 1000.0

    plot_data26_smoothed = plot_data26_smoothed.sort_values("distance_km")
    if plot_data25 is not None:
        plot_data25_smoothed = plot_data25_smoothed.sort_values("distance_km")
    if plot_dataADCP26_smoothed is not None:
        plot_dataADCP26_smoothed = plot_dataADCP26_smoothed.sort_values(
            "distance_km"
        )

    # -----------------------------------------
    # Figure
    # -----------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(
        3,
        1,
        figsize=figsize,
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1, 1]}
    )

    title = generate_title(output_plot)

    fig.suptitle(
        title,
        fontsize=14,
        fontweight="bold"
    )

    # ==================================================
    # ELEVATION
    # ==================================================

    if plot_dataADCP26 is not None:
        ax1.scatter(
            plot_dataADCP26["distance_km"],
            plot_dataADCP26[line_attributeADCP26],
            color="tab:red",
            s=0.5,
            alpha=0.3,
            label="Bed elevation ADCP 2026 (moh.)"
        )

    ax1.scatter(
        plot_data26["distance_km"],
        plot_data26[line_attribute26],
        color="tab:blue",
        s=2,
        alpha=0.2,
        label="Bed elevation SBES 2026 (moh.)"
    )

    ax1.plot(
        plot_data26_smoothed["distance_km"],
        plot_data26_smoothed[line_attribute26 + "_smooth"],
        color="tab:blue",
        linewidth=1,
        linestyle="--",
        label="Bed elevation SBES 2026 smoothed (moh.)"
    )
    
    ax1.plot(
        raster_df["distance_km"],
        raster_df["raster_value"],
        color="black",
        linewidth=1.5,
        linestyle="-",
        label=raster_label
    )
        
    # if os.path.basename(output_plot).endswith("Near_dam.png"):
    #     # Plot raster instead of green smoothed line
    #     ax1.plot(
    #         raster_df_smooth["distance_km"],
    #         raster_df_smooth["raster_value_smooth"],
    #         color="black",
    #         linewidth=1.5,
    #         linestyle="-",
    #         label="Raster profile"
    #     )
    
    #     legend_loc = "upper right"
    
#    else:
    if gdf25 is not None:
        ax1.scatter(
            plot_data25["distance_km"],
            plot_data25[line_attribute25],
            color="tab:green",
            s=2,
            alpha=0.2,
            label="Bed elevation SBES 2025 (moh.)"
        )
    
        ax1.plot(
            plot_data25_smoothed["distance_km"],
            plot_data25_smoothed[line_attribute25 + "_smooth"],
            color="tab:green",
            linewidth=1,
            linestyle="--",
            label="Bed elevation SBES 2025 smoothed (moh.)"
        )
        
        # Plot raster instead of green smoothed line
        # ax1.plot(
        #     raster_df_smooth["distance_km"],
        #     raster_df_smooth["raster_value_smooth"],
        #     color="black",
        #     linewidth=1.5,
        #     linestyle="-",
        #     label="DTM 2025 smoothed (moh.)"
        # )
        
        # Plot raster instead of green smoothed line

            
    
    legend_loc = "upper left"

    ax1.set_ylabel(ylegend_line)
    #ax1.set_ylim(bottom=530)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc=legend_loc)

    # ==================================================
    # DENSITY
    # ==================================================

    ax2.scatter(
        plot_data26["distance_km"],
        plot_data26[density_attribute26],
        color="tab:blue",
        s=4,
        label=density_label_2026
    )
    
    if gdf25 is not None:
        ax2.scatter(
            plot_data25["distance_km"],
            plot_data25[density_attribute25],
            color="tab:green",
            s=4,
            label=density_label_2025
        )

    ax2.set_ylim(density_ymin, density_ymax)
    ax2.set_ylabel(density_ylabel)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left")

    # ==================================================
    # D50
    # ==================================================

    ax3.scatter(
        plot_data26["distance_km"],
        plot_data26[d50_attribute26],
        color="tab:blue",
        s=4,
        label=d50_label_2026
    )
    
    
    if gdf25 is not None:
        ax3.scatter(
            plot_data25["distance_km"],
            plot_data25[d50_attribute25],
            color="tab:green",
            s=4,
            label=d50_label_2025
        )

    ax3.set_ylim(d50_ymin, d50_ymax)
    ax3.set_ylabel(d50_ylabel)
    ax3.set_xlabel(xlegend)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    
    plt.savefig(
        Path(output_plot),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Plot saved: {output_plot}")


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

def profile_files_by_region(profile_bases):
    if profile_bases is None:
        return None
    if len(profile_bases) != len(LINE_FILES):
        raise ValueError("Provide one profile base path per line file.")

    return [
        create_profile_points_by_region(
            line_file=line_file,
            regions_file=REGIONS,
            region_attribute=REGION_ATTRIBUTE,
            output_base=profile_base,
        )
        for line_file, profile_base in zip(LINE_FILES, profile_bases)
    ]


profile26_regions = profile_files_by_region(SBES_2026_PROFILE_BASES)
profile25_regions = profile_files_by_region(SBES_2025_PROFILE_BASES)
adcp_regions = profile_files_by_region(ADCP_PROFILE_BASES)

OUTPUT_LINE_REGIONS.mkdir(parents=True, exist_ok=True)
PLOT_OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
line_region_outputs = [
    export_line_sections_by_region(
        line_file=line_file,
        regions_file=REGIONS,
        region_attribute=REGION_ATTRIBUTE,
        output_folder=OUTPUT_LINE_REGIONS,
    )
    for line_file in LINE_FILES
]

for i, line_file in enumerate(LINE_FILES):
    common_regions = set(profile26_regions[i])
    if profile25_regions is not None:
        common_regions.intersection_update(profile25_regions[i])
    if adcp_regions is not None:
        common_regions.intersection_update(adcp_regions[i])

    for region in common_regions:
        output_plot = PLOT_OUTPUT_DIRECTORY / (
            f"DBD_lengdesnitt{i + 1}_Combined_{region}.png"
        )

        plot_profile_split_raster(
            profile_file26=profile26_regions[i][region],
            profile_file25=(
                profile25_regions[i][region]
                if profile25_regions is not None
                else None
            ),
            profile_fileADCP26=(
                adcp_regions[i][region]
                if adcp_regions is not None
                else None
            ),
            line_file=line_file,
            raster_file=RASTER_PATH,
            raster_label=RASTER_LABEL,
            line_attribute26=SBES_2026_FIELDS["elevation"],
            line_attribute25=SBES_2025_FIELDS["elevation"],
            line_attributeADCP26=ADCP_ELEVATION_FIELD,
            density_attribute26=SBES_2026_FIELDS["density"],
            density_attribute25=SBES_2025_FIELDS["density"],
            d50_attribute26=SBES_2026_FIELDS["d50"],
            d50_attribute25=SBES_2025_FIELDS["d50"],
            xlegend="Distance from the dam (km)",
            ylegend_line="Bed elevation (moh.)",
            density_ylabel="Density (kg/m$^3$)",
            density_label_2026="Dry bulk density 2026 (kg/m$^3$)",
            density_label_2025="Dry bulk density 2025 (kg/m$^3$)",
            density_ymin=500,
            density_ymax=1500,
            d50_ylabel="Sediment diameter (μm)",
            d50_label_2026="D50 2026 (μm)",
            d50_label_2025="D50 2025 (μm)",
            d50_ymin=0,
            d50_ymax=40,
            output_plot=str(output_plot),
            smooth_length_m=50,
            figsize=(12, 10.67),
        )
        