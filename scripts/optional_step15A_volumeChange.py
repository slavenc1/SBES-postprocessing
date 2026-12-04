# -*- coding: utf-8 -*-
"""
Created on Wed Sep  2 19:27:42 2026

@author: oljb
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Aug 27 16:21:02 2026

@author: oljb
"""

import geopandas as gpd
import rasterio
import numpy as np
from scipy.spatial import cKDTree
from rasterio.features import geometry_mask
import pandas as pd
import rasterio.mask
from sbes.config import load_config


def calculate_elevation_difference(
    points_path,
    dem_path,
    z_field,
    output_path=None,
    excluded_output_path=None
):
    """
    Calculate elevation difference:

        dZ = Z_2026 - Z_2025

    Only points that fall inside the 2025 raster and have valid
    elevation values are retained.

    Parameters
    ----------
    points_path : str
        Path to 2026 point shapefile.

    dem_path : str
        Path to 2025 elevation raster.

    z_field : str
        Attribute field containing 2026 elevation.

    output_path : str, optional
        Path for output valid points.

    excluded_output_path : str, optional
        Path for points excluded because they are outside the
        raster or have invalid elevation values.

    Returns
    -------
    geopandas.GeoDataFrame
        Valid points with z_2025, z_2026 and dz fields.
    """

    # ---------------------------------------------------------
    # Read point data
    # ---------------------------------------------------------

    points = gpd.read_file(points_path)

    if z_field not in points.columns:
        raise ValueError(
            f"Field '{z_field}' was not found in the shapefile."
        )

    # Check geometry
    points = points[
        points.geometry.notna() &
        ~points.geometry.is_empty
    ].copy()

    # ---------------------------------------------------------
    # Open DEM
    # ---------------------------------------------------------

    with rasterio.open(dem_path) as src:

        # Reproject points to DEM CRS
        points = points.to_crs(src.crs)

        # Raster bounds
        bounds = src.bounds

        # -----------------------------------------------------
        # Check which points are inside raster extent
        # -----------------------------------------------------

        x = points.geometry.x.to_numpy()
        y = points.geometry.y.to_numpy()

        inside = (
            (x >= bounds.left) &
            (x <= bounds.right) &
            (y >= bounds.bottom) &
            (y <= bounds.top)
        )

        valid_extent = points[inside].copy()
        excluded_extent = points[~inside].copy()

        print(
            f"Total points: {len(points)}"
        )

        print(
            f"Inside raster extent: {len(valid_extent)}"
        )

        print(
            f"Outside raster extent: {len(excluded_extent)}"
        )

        # -----------------------------------------------------
        # Sample 2025 DEM
        # -----------------------------------------------------

        coordinates = [
            (geom.x, geom.y)
            for geom in valid_extent.geometry
        ]

        sampled = list(src.sample(coordinates))

        z_2025 = np.array(
            [v[0] for v in sampled],
            dtype=float
        )

        # -----------------------------------------------------
        # Identify valid DEM values
        # -----------------------------------------------------

        valid_dem = (
        np.isfinite(z_2025)
        & (z_2025 != 0)
        )

        # Also handle raster NoData
        if src.nodata is not None:
            valid_dem &= ~np.isclose(
                z_2025,
                src.nodata
            )

        valid_points = valid_extent[valid_dem].copy()
        excluded_nodata = valid_extent[~valid_dem].copy()

        print(
            f"Valid DEM values: {len(valid_points)}"
        )

        print(
            f"Outside/NoData DEM: {len(excluded_nodata)}"
        )

        # -----------------------------------------------------
        # Add 2025 elevation
        # -----------------------------------------------------

        valid_points["z_2025"] = z_2025[valid_dem]

    # ---------------------------------------------------------
    # Convert 2026 elevation to numeric
    # ---------------------------------------------------------

    z_2026 = np.asarray(
        valid_points[z_field],
        dtype=float
    )

    valid_z2026 = np.isfinite(z_2026)

    # Remove invalid 2026 elevations
    excluded_z2026 = valid_points[~valid_z2026].copy()

    valid_points = valid_points[valid_z2026].copy()
    z_2026 = z_2026[valid_z2026]

    # ---------------------------------------------------------
    # Calculate difference
    # ---------------------------------------------------------

    valid_points["z_2026"] = z_2026

    valid_points["dz"] = (
        valid_points["z_2026"] -
        valid_points["z_2025"]
    )

    # ---------------------------------------------------------
    # Final safety check
    # ---------------------------------------------------------

    valid_points = valid_points[
        np.isfinite(valid_points["z_2025"]) &
        np.isfinite(valid_points["z_2026"]) &
        np.isfinite(valid_points["dz"])
    ].copy()

    # ---------------------------------------------------------
    # Save valid points
    # ---------------------------------------------------------

    if output_path is not None:
        valid_points.to_file(output_path)

    # ---------------------------------------------------------
    # Save excluded points if requested
    # ---------------------------------------------------------

    if excluded_output_path is not None:

        excluded = gpd.GeoDataFrame(
            pd.concat(
                [
                    excluded_extent,
                    excluded_nodata,
                    excluded_z2026
                ],
                ignore_index=True
            ),
            crs=points.crs
        )

        excluded.to_file(excluded_output_path)

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    print("\nFinal result:")
    print(f"Valid points: {len(valid_points)}")

    if len(valid_points) > 0:
        print(
            f"Mean dZ: {valid_points['dz'].mean():.3f}"
        )

        print(
            f"Median dZ: {valid_points['dz'].median():.3f}"
        )

    return valid_points


# =============================================================
# CALCULATE AREA AT AVERAGE ELEVATION PER REGION
# =============================================================

def calculate_area_at_average_height(
    points_gdf,
    regions_path,
    raster_path,
    output_shp,
    output_excel
):
    """
    Calculate area within each region below the average elevation.

    For each region:

        mean_z_2025 = mean z_2025 from points
        mean_z_2026 = mean z_2026 from points

        mean_z = (mean_z_2025 + mean_z_2026) / 2

    The raster is then used to calculate the area of cells
    with elevation <= mean_z.

    Parameters
    ----------
    points_gdf : GeoDataFrame
        Output from calculate_elevation_difference().
        Must contain:
            z_2025
            z_2026
            dz

    regions_path : str
        Path to region polygon Shapefile.

    raster_path : str
        Path to elevation raster used for area calculation.

    output_shp : str
        Output region Shapefile.

    output_excel : str
        Output Excel attribute table.

    Returns
    -------
    GeoDataFrame
        Regions with calculated statistics and area.
    """

    print("\n")
    print("==============================================")
    print("CALCULATING AREA AT AVERAGE HEIGHT")
    print("==============================================")

    # ---------------------------------------------------------
    # Read regions
    # ---------------------------------------------------------

    regions = gpd.read_file(regions_path)

    # Give every region a unique ID
    regions = regions.copy()
    regions["region_id"] = regions.index

    print(f"Number of regions: {len(regions)}")

    # ---------------------------------------------------------
    # Ensure point and region CRS match
    # ---------------------------------------------------------

    points = points_gdf.copy()

    points = points.to_crs(regions.crs)

    # ---------------------------------------------------------
    # Spatial join
    # ---------------------------------------------------------

    joined = gpd.sjoin(
        points,
        regions[["region_id", "geometry"]],
        how="inner",
        predicate="within"
    )

    print(f"Points assigned to regions: {len(joined)}")

    # ---------------------------------------------------------
    # Calculate statistics per region
    # ---------------------------------------------------------

    region_stats = (
        joined
        .groupby("region_id")
        .agg(
            mean_z_2025=("z_2025", "mean"),
            mean_z_2026=("z_2026", "mean"),
            mean_dz=("dz", "mean"),
            median_dz=("dz", "median"),
            min_z=("dz", "min"),
            max_z=("dz", "max"),
            n_points=("dz", "count")
        )
        .reset_index()
    )

    # ---------------------------------------------------------
    # Calculate average height
    # ---------------------------------------------------------

    region_stats["mean_z"] = (
        region_stats["mean_z_2025"]
        + region_stats["mean_z_2026"]
    ) / 2.0

    # ---------------------------------------------------------
    # Merge statistics into regions
    # ---------------------------------------------------------

    regions = regions.merge(
        region_stats,
        on="region_id",
        how="left"
    )

    # ---------------------------------------------------------
    # Open raster
    # ---------------------------------------------------------

    with rasterio.open(raster_path) as src:

        print("\n==============================================")
        print("RASTER INFO")
        print("==============================================")

        print(f"Raster CRS : {src.crs}")
        print(f"Raster size: {src.width} x {src.height}")
        print(f"Raster nodata: {src.nodata}")

        pixel_area = abs(
            src.transform.a * src.transform.e
        )

        print(
            f"Pixel area: {pixel_area:.3f} m²"
        )

        # Reproject regions to raster CRS
        regions_raster = regions.to_crs(src.crs)

        areas = []

        # -----------------------------------------------------
        # Process each region
        # -----------------------------------------------------

        print("\n==============================================")
        print("REGION PROCESSING")
        print("==============================================")

        for idx, row in regions_raster.iterrows():

            mean_z = row["mean_z"]

            print("\n----------------------------------------------")
            print(
                f"Region {row['region_id']}"
            )

            # No points / no calculated elevation
            if not np.isfinite(mean_z):

                print(
                    "No valid average elevation."
                )

                areas.append(np.nan)
                continue

            geom = [row.geometry]

            try:

                # -------------------------------------------------
                # Mask raster to region
                # -------------------------------------------------

                # -------------------------------------------------
                # Mask raster to region
                # -------------------------------------------------
                
                out_image, _ = rasterio.mask.mask(
                    src,
                    geom,
                    crop=True,
                    filled=False
                )
                
                data = out_image[0]
                
                # Only pixels actually inside the region
                valid_pixels = data.compressed()
                
                # Remove NaN / infinite values
                valid_pixels = valid_pixels[
                    np.isfinite(valid_pixels)
                ]
                
                # Remove raster NoData values
                if src.nodata is not None:
                    valid_pixels = valid_pixels[
                        ~np.isclose(valid_pixels, src.nodata)
                    ]
                
                # -------------------------------------------------
                # Calculate area below average elevation
                # -------------------------------------------------
                
                if len(valid_pixels) == 0:
                
                    area_at_mean_z = 0.0
                
                    print(
                        "No valid raster cells."
                    )
                
                else:
                
                    cells_below = (
                        valid_pixels <= mean_z
                    )
                
                    n_cells = cells_below.sum()
                
                    area_at_mean_z = (
                        n_cells * pixel_area
                    )
                
                    print(
                        f"Mean z                 : "
                        f"{mean_z:.3f}"
                    )
                
                    print(
                        f"Valid raster cells     : "
                        f"{len(valid_pixels):,}"
                    )
                
                    print(
                        f"Cells <= mean z        : "
                        f"{n_cells:,}"
                    )
                
                    print(
                        f"Area at mean z         : "
                        f"{area_at_mean_z:,.2f} m²"
                    )
                
                areas.append(area_at_mean_z)

            except Exception as e:

                print(
                    f"FAILED: {e}"
                )

                areas.append(np.nan)

    # ---------------------------------------------------------
    # Add area to regions
    # ---------------------------------------------------------

    regions["A_mean_z"] = areas

    # ---------------------------------------------------------
    # Print final summary
    # ---------------------------------------------------------

    print("\n==============================================")
    print("FINAL REGION SUMMARY")
    print("==============================================")

    summary_fields = [
        "region_id",
        "mean_z_2025",
        "mean_z_2026",
        "mean_z",
        "mean_dz",
        "median_dz",
        "min_z",
        "max_z",
        "n_points",
        "A_mean_z"
    ]

    print(
        regions[
            summary_fields
        ]
        .round(1)
        .to_string(index=False)
    )

    # ---------------------------------------------------------
    # Prepare Shapefile field names
    # ---------------------------------------------------------

    # ESRI Shapefile field names are limited to 10 characters.

    shapefile_field_map = {

        "region_id": "region_id",

        "region": "region",

        "mean_z_2025": "mean_z25",

        "mean_z_2026": "mean_z26",

        "mean_z": "mean_z",

        "mean_dz": "mean_dz",

        "median_dz": "med_dz",

        "min_z": "min_z",

        "max_z": "max_z",

        "n_points": "n_points",

        "A_mean_z": "A_mean_z"
    }

    # Keep only fields that actually exist
    shapefile_field_map = {
        old: new
        for old, new in shapefile_field_map.items()
        if old in regions.columns
    }

    regions_shp = regions.rename(
        columns=shapefile_field_map
    ).copy()

    # ---------------------------------------------------------
    # Save Shapefile
    # ---------------------------------------------------------
    

    regions_shp.to_file(
        output_shp,
        driver="ESRI Shapefile"
    )

    print("\nSaved Shapefile:")
    print(output_shp)

    # ---------------------------------------------------------
    # Export Excel attribute table
    # ---------------------------------------------------------

    attributes = regions.drop(
        columns="geometry"
    ).copy()

    # Round numerical columns
    numeric_columns = attributes.select_dtypes(
        include=[np.number]
    ).columns

    attributes[numeric_columns] = (
        attributes[numeric_columns].round(1)
    )

    attributes.to_excel(
        output_excel,
        index=False,
        engine="openpyxl"
    )

    print("\nSaved Excel attribute table:")
    print(output_excel)

    return regions

# =============================================================
# MOGLICE INPUTS AND OUTPUTS
# =============================================================

config = load_config()
paths = config["paths"]


# =============================================================
# RUN
# =============================================================
bathymetry_2025_raster = r"c:\Users\oljb\OneDrive - Multiconsult\oppdrag\Albania 2\Banja oct 2026\Input\raster\Banje_ALL_NN.tif"
points_dz = calculate_elevation_difference(
    points_path=paths["merged_all_points_w_Sv_sediment_properties_bed_elev"],
    dem_path=bathymetry_2025_raster,
    z_field="Bed elev",
    output_path=paths["volume_difference_points_shp"],
)

print(points_dz[["z_2025", "z_2026", "dz"]])

regions_gdf = calculate_area_at_average_height(
    points_gdf=points_dz,
    regions_path=paths["regions_clipped_shp"],
    raster_path=bathymetry_2025_raster,
    output_shp=paths["regions_volume_change_shp"],
    output_excel=paths["regions_volume_change_excel"],
)
