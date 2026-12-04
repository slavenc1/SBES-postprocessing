# -*- coding: utf-8 -*-

import geopandas as gpd
import pandas as pd
import numpy as np
import rasterio
from rasterio.mask import mask
from sbes.config import load_config



# -*- coding: utf-8 -*-

import geopandas as gpd
import pandas as pd
import numpy as np
import rasterio
from rasterio.mask import mask


def calculate_volume_change(
    points_path,
    regions_path,
    raster_path,
    output_path,
    excel_path,
    dz_field,
    median_fields=None
):
    """
    Calculate volume change per region using raster elevations.

    Workflow
    --------
    1. Spatially join points to regions.
    2. Compute median values for the requested fields.
    3. Compute min_z and max_z from dz_field.
    4. Calculate mean_z from the median 2025 and 2026 elevations.
    5. Clip reservoir raster to each region.
    6. Calculate raster area below mean_z.
    7. Volume change = median dz * area_at_mean_z.
    8. Save results as Shapefile and Excel attribute table.

    Notes
    -----
    ESRI Shapefile field names are limited to 10 characters.
    Explicit short field names are therefore used when saving.
    """

    print("\nReading data...")

    points = gpd.read_file(points_path)
    regions = gpd.read_file(regions_path)

    target_crs = "EPSG:32634"

    points = points.to_crs(target_crs)
    regions = regions.to_crs(target_crs)

    regions = regions.copy()
    regions["region_id"] = regions.index

    print(f"Number of points : {len(points)}")
    print(f"Number of regions: {len(regions)}")

    # ---------------------------------------------------------
    # Spatial join
    # ---------------------------------------------------------

    joined = gpd.sjoin(
        points,
        regions[["region_id", "geometry"]],
        how="inner",
        predicate="within"
    )

    required_fields = {"z_2026", "z_2025", dz_field}
    if median_fields is None:
        median_fields = ["z_2026", "z_2025", dz_field]
    else:
        median_fields = list(median_fields)

    if dz_field not in median_fields:
        median_fields.append(dz_field)
    missing_fields = required_fields.difference(median_fields)
    if missing_fields:
        raise ValueError(
            "median_fields must include z_2026, z_2025, and "
            f"{dz_field!r}; missing: {sorted(missing_fields)}"
        )

    # ---------------------------------------------------------
    # Median statistics
    # ---------------------------------------------------------

    median_stats = (
        joined
        .groupby("region_id")[median_fields]
        .median()
        .reset_index()
    )

    median_stats.rename(
        columns={column: f"med_{column}" for column in median_fields},
        inplace=True
    )

    # ---------------------------------------------------------
    # Min and max z
    #
    # These are calculated from dz_field for each region.
    # ---------------------------------------------------------

    min_max_stats = (
        joined
        .groupby("region_id")[dz_field]
        .agg(
            min_z="min",
            max_z="max"
        )
        .reset_index()
    )

    # ---------------------------------------------------------
    # Merge statistics into regions
    # ---------------------------------------------------------

    regions = regions.merge(
        median_stats,
        on="region_id",
        how="left"
    )

    regions = regions.merge(
        min_max_stats,
        on="region_id",
        how="left"
    )

    # ---------------------------------------------------------
    # Mean z
    # ---------------------------------------------------------

    regions["mean_z"] = (
        regions["med_z_2026"]
        + regions["med_z_2025"]
    ) / 2.0

    # ---------------------------------------------------------
    # Open raster
    # ---------------------------------------------------------

    with rasterio.open(raster_path) as src:

        pixel_area = abs(
            src.transform.a * src.transform.e
        )

        print("\n===================================")
        print("RASTER INFO")
        print("===================================")
        print(f"Raster CRS      : {src.crs}")
        print(f"Pixel area      : {pixel_area:.3f} m²")
        print(f"Nodata          : {src.nodata}")

        # Ensure CRS match
        regions_raster = regions.to_crs(src.crs)

        areas = []
        volumes = []

        print("\n===================================")
        print("REGION PROCESSING")
        print("===================================")

        for idx, row in regions_raster.iterrows():

            mean_z = row["mean_z"]

            print("\n-----------------------------------")
            print(f"Region {row['region_id']}")

            geom = [row.geometry]

            try:

                out_image, _ = mask(
                    src,
                    geom,
                    crop=True
                )

                data = out_image[0]

                if src.nodata is not None:
                    valid_mask = data != src.nodata
                else:
                    valid_mask = np.isfinite(data)

                valid_pixels = data[valid_mask]

                if len(valid_pixels) == 0:

                    area_at_level = 0.0

                    print("No valid raster cells.")

                else:

                    inundated_cells = (
                        valid_pixels <= mean_z
                    )

                    n_cells = inundated_cells.sum()

                    area_at_level = (
                        n_cells * pixel_area
                    )

                    print(
                        f"Mean z                : "
                        f"{mean_z:.3f}"
                    )

                    print(
                        f"Min z                 : "
                        f"{row['min_z']:.3f}"
                    )

                    print(
                        f"Max z                 : "
                        f"{row['max_z']:.3f}"
                    )

                    print(
                        f"Valid cells           : "
                        f"{len(valid_pixels):,}"
                    )

                    print(
                        f"Cells <= mean_z       : "
                        f"{n_cells:,}"
                    )

                    print(
                        f"Area at elevation     : "
                        f"{area_at_level:,.2f} m²"
                    )

                # Median dz
                dz_field_output = f"med_{dz_field}"

                dz = row[dz_field_output]

                volume = dz * area_at_level

                print(
                    f"Median dz             : "
                    f"{dz:.3f}"
                )

                print(
                    f"Volume change         : "
                    f"{volume:,.2f} m³"
                )

                areas.append(area_at_level)
                volumes.append(volume)

            except Exception as e:

                print(f"FAILED: {e}")

                areas.append(np.nan)
                volumes.append(np.nan)

    # ---------------------------------------------------------
    # Add calculated fields
    # ---------------------------------------------------------

    regions["A_mean_z"] = areas
    regions["vol_change"] = volumes

    # ---------------------------------------------------------
    # Final summary
    # ---------------------------------------------------------

    print("\n===================================")
    print("FINAL SUMMARY")
    print("===================================")

    summary_fields = [
        "region_id",
        "region",
        "min_z",
        "max_z",
        "mean_z",
        f"med_{dz_field}",
        "A_mean_z",
        "vol_change"
    ]

    print(
        regions[
            summary_fields
        ]
        .round(1)
        .to_string(index=False)
    )

    # ---------------------------------------------------------
    # Total volume
    # ---------------------------------------------------------

    total_volume = regions["vol_change"].sum()

    print("\n===================================")
    print("TOTALS")
    print("===================================")

    print(
        f"Total volume change = "
        f"{total_volume:,.2f} m³"
    )

    # ---------------------------------------------------------
    # Shapefile field names
    # ---------------------------------------------------------

    # ESRI Shapefile maximum field name length = 10 characters.

    shapefile_field_map = {
        "region_id": "region_id",
        "region": "region",
        "mean_z": "mean_z",
        "min_z": "min_z",
        "max_z": "max_z",
        "med_z_2026": "med_z_2026",
        "med_z_2025": "med_z_2025",
        "med_dz": "med_dz",
        "A_mean_z": "A_mean_z",
        "vol_change": "vol_change",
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
        output_path,
        driver="ESRI Shapefile"
    )

    print("\nSaved Shapefile:")
    print(output_path)

    # ---------------------------------------------------------
    # Export complete attribute table to Excel
    # ---------------------------------------------------------

    attributes = regions.drop(
        columns="geometry"
    ).copy()

    numeric_columns = attributes.select_dtypes(
        include=[np.number]
    ).columns

    attributes[numeric_columns] = (
        attributes[numeric_columns].round(1)
    )

    attributes.to_excel(
        excel_path,
        index=False,
        engine="openpyxl"
    )

    print("\nSaved Excel attribute table:")
    print(excel_path)

    return regions


# =============================================================
# MOGLICE INPUTS AND OUTPUTS
# =============================================================

config = load_config()
paths = config["paths"]


# =============================================================
# RUN
# =============================================================
bathymetry_older_raster =  r"c:\Users\oljb\OneDrive - Multiconsult\oppdrag\Albania 2\Moglice oct 2026\Input\raster\Combined_Bathymetry_2025.tif"
regions_gdf = calculate_volume_change(
    points_path=paths["volume_difference_points_shp"],
    regions_path=paths["regions_clipped_shp"],
    raster_path=bathymetry_older_raster,
    output_path=paths["regions_volume_change_shp"],
    excel_path=paths["regions_volume_change_excel"],
    dz_field="dz",
    median_fields=[
        "z_2026",
        "z_2025",
        "dz",
    ]
)