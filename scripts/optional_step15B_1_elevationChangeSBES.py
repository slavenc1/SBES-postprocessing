import geopandas as gpd

from sbes.config import load_config


def spatial_median_difference(
    shapefile1,
    shapefile2,
    attribute,
    output_shapefile=None,
    buffer_distance=0.5,
    duplicate_tolerance=0.01
):
    """
    Compare an attribute between two point shapefiles spatially.

    For every point in shapefile1:
      1. Create a buffer around the point.
      2. Find all points from shapefile2 inside the buffer.
      3. Calculate the median value of the specified attribute
         from those points.
      4. Calculate:
             shapefile1 attribute - median shapefile2 attribute
      5. Exclude shapefile1 points that have no shapefile2 points
         inside their buffer.

    Both input shapefiles are assumed to be in EPSG:4326 and are
    reprojected to EPSG:32634 for the spatial calculation.

    Parameters
    ----------
    shapefile1 : str
        Path to the first point shapefile.
    shapefile2 : str
        Path to the second point shapefile.

    attribute : str
        Name of the float attribute present in both shapefiles.

    output_shapefile : str, optional
        Path where the output shapefile should be saved.
        If None, the result is only returned.

    buffer_distance : float, default=0.5
        Buffer radius in meters.

    Returns
    -------
    geopandas.GeoDataFrame
        Points from shapefile1 that have at least one point from
        shapefile2 within the buffer, with median and difference
        attributes added.
    """

    # ---------------------------------------------------------
    # 1. Read the shapefiles
    # ---------------------------------------------------------
    gdf1 = gpd.read_file(shapefile1)
    gdf2 = gpd.read_file(shapefile2)

    # ---------------------------------------------------------
    # 2. Check the attribute exists in both files
    # ---------------------------------------------------------
    if attribute not in gdf1.columns:
        raise ValueError(
            f"Attribute '{attribute}' not found in shapefile 1."
        )

    if attribute not in gdf2.columns:
        raise ValueError(
            f"Attribute '{attribute}' not found in shapefile 2."
        )

    # ---------------------------------------------------------
    # 3. Reproject to EPSG:32634
    # ---------------------------------------------------------
    target_crs = "EPSG:32634"

    gdf1 = gdf1.to_crs(target_crs)
    gdf2 = gdf2.to_crs(target_crs)

    # ---------------------------------------------------------
    # 4. Make sure geometries are points
    # ---------------------------------------------------------
    if not all(gdf1.geometry.geom_type == "Point"):
        raise ValueError(
            "Shapefile 1 must contain only Point geometries."
        )

    if not all(gdf2.geometry.geom_type == "Point"):
        raise ValueError(
            "Shapefile 2 must contain only Point geometries."
        )

    # ---------------------------------------------------------
    # 5. Remove empty geometries
    # ---------------------------------------------------------
    gdf1 = gdf1[gdf1.geometry.notna()].copy()
    gdf2 = gdf2[gdf2.geometry.notna()].copy()

    # ---------------------------------------------------------
    # 6. Convert attribute fields to numeric
    # ---------------------------------------------------------
    gdf1[attribute] = gdf1[attribute].astype(float)
    gdf2[attribute] = gdf2[attribute].astype(float)

    # ---------------------------------------------------------
    # 7. Create 0.5 m buffers around points in shapefile 1
    # ---------------------------------------------------------
    buffers = gdf1[[attribute, "geometry"]].copy()

    buffers["geometry"] = buffers.geometry.buffer(buffer_distance)

    # Keep the original geometry of shapefile 1 separately
    original_geometry = gdf1.geometry.copy()

    # ---------------------------------------------------------
    # 8. Spatial join
    #
    # Find every point in gdf2 that falls inside a buffer
    # ---------------------------------------------------------
    joined = gpd.sjoin(
        buffers,
        gdf2[[attribute, "geometry"]],
        how="inner",
        predicate="contains"
    )

    # ---------------------------------------------------------
    # 9. Calculate median value from shapefile 2
    #    for each point in shapefile 1
    # ---------------------------------------------------------
    median_values = (
        joined
        .groupby(joined.index)[attribute + "_right"]
        .median()
    )

    # ---------------------------------------------------------
    # 10. Keep only points that had at least one match
    # ---------------------------------------------------------
    result = gdf1.loc[median_values.index].copy()

    # ---------------------------------------------------------
    # ---------------------------------------------------------
    # 11. Add bed elevations from both years
    # ---------------------------------------------------------
    
    # 2026 value (from shapefile1)
    result["bed26"] = result[attribute]
    
    # 2025 median value (from shapefile2)
    result["bed25_med"] = median_values
    
    # ---------------------------------------------------------
    # 12. Calculate difference
    # ---------------------------------------------------------
    result["bed_diff"] = (
        result["bed26"] - result["bed25_med"]
    )

    # ---------------------------------------------------------
    # 13. Ensure original point geometry is retained
    # ---------------------------------------------------------
    result.geometry = original_geometry.loc[result.index]
    
    # ---------------------------------------------------------
    # 14. Remove identical / almost identical points
    # ---------------------------------------------------------
    # Keep only one point when multiple points are within
    # duplicate_tolerance metres of each other.
    #
    # Points are processed in their existing order, so the
    # first point is retained and subsequent nearby points
    # are removed.
    
    kept_indices = []
    
    for idx, geom in result.geometry.items():
    
        if not kept_indices:
            kept_indices.append(idx)
            continue
    
        # Check distance to already retained points
        too_close = any(
            geom.distance(result.loc[kept_idx].geometry)
            <= duplicate_tolerance
            for kept_idx in kept_indices
        )
    
        if not too_close:
            kept_indices.append(idx)
    
    result = result.loc[kept_indices].copy()

    # ---------------------------------------------------------
    # 14. Save output
    # ---------------------------------------------------------
    if output_shapefile is not None:
        result.to_file(output_shapefile)

    return result


# ---------------------
config = load_config()
paths = config["paths"]

points26 = paths["merged_all_points_w_Sv_sediment_properties_bed_elev"]
points25 = r"C:\Users\oljb\OneDrive - Multiconsult\oppdrag\Albania 2\Banja 2025\Map/allePunkterMedSvE1SvE2.shp"

output_shp = r"C:\Users\oljb\OneDrive - Multiconsult\oppdrag\Albania 2\Banja oct 2026\SHP/bed_elev_difference.shp"

result = spatial_median_difference(
    points26,
    points25,
    attribute="Bed elev",
    output_shapefile=output_shp,
    buffer_distance = 0.5
)

