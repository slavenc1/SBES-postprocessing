import geopandas as gpd
from shapely.ops import unary_union
from shapely.geometry import Polygon, MultiPolygon
import numpy as np
import pandas as pd
from sbes.config import load_config


def read_data(regions_shp, outline_shp, target_crs):
    """Read shapefiles and ensure same projected CRS."""
    
    regions = gpd.read_file(regions_shp)
    outline = gpd.read_file(outline_shp)

    if regions.crs is None:
        raise ValueError("Region shapefile has no CRS.")

    if outline.crs is None:
        raise ValueError("Outline shapefile has no CRS.")

    regions = regions.to_crs(target_crs)
    outline = outline.to_crs(target_crs)

    return regions, outline


def create_reservoir_polygon(outline):
    """Merge outline features into a single geometry."""

    return unary_union(outline.geometry)


def clip_regions_to_outline(regions, reservoir_geom):
    """Clip regions to reservoir outline."""

    result = regions.copy()

    result["geometry"] = result.geometry.intersection(reservoir_geom)

    result = result[
        (~result.geometry.is_empty)
        & (result.geometry.notnull())
    ]

    return result


def resolve_overlaps(regions, id_field="ID"):
    """
    Resolve overlaps by priority.
    Lowest ID wins.
    """

    regions = regions.sort_values(id_field).reset_index(drop=True)

    processed_rows = []
    occupied = None

    for _, row in regions.iterrows():

        geom = row.geometry

        if occupied is not None:
            geom = geom.difference(occupied)

        if geom.is_empty:
            continue

        occupied = geom if occupied is None else occupied.union(geom)

        row = row.copy()
        row.geometry = geom

        processed_rows.append(row)

    return gpd.GeoDataFrame(
        processed_rows,
        crs=regions.crs
    )


def find_gaps(regions, reservoir_geom):
    """Find uncovered areas within reservoir."""

    covered = unary_union(regions.geometry)

    gaps = reservoir_geom.difference(covered)

    if gaps.is_empty:
        return gpd.GeoDataFrame(
            geometry=[],
            crs=regions.crs
        )

    if isinstance(gaps, Polygon):
        gap_geometries = [gaps]

    elif isinstance(gaps, MultiPolygon):
        gap_geometries = list(gaps.geoms)

    else:
        gap_geometries = []

    return gpd.GeoDataFrame(
        geometry=gap_geometries,
        crs=regions.crs
    )


def assign_gaps_to_nearest_region(regions, gaps):
    """Assign each gap to nearest region."""

    if len(gaps) == 0:
        return regions

    regions = regions.copy()

    region_centroids = regions.geometry.centroid

    for gap in gaps.geometry:

        gap_centroid = gap.centroid

        distances = region_centroids.distance(gap_centroid)

        nearest_idx = distances.idxmin()

        regions.loc[nearest_idx, "geometry"] = (
            regions.loc[nearest_idx, "geometry"].union(gap)
        )

    return regions


def explode_multipart(regions):
    """Convert multipart features to singlepart."""

    return regions.explode(index_parts=False).reset_index(drop=True)


def calculate_area(regions):
    """Calculate area in m² and ha."""

    regions = regions.copy()

    regions["AREA_M2"] = regions.geometry.area
    regions["AREA_KM"] = regions["AREA_M2"] / 1000.0 / 1000.0

    return regions

def remove_small_polygons(regions, min_area_m2=1e-6):
    """
    Remove tiny sliver polygons.
    """

    regions = regions.copy()

    areas = regions.geometry.area

    removed = (areas < min_area_m2).sum()

    if removed > 0:
        print(f"Removing {removed} polygons smaller than {min_area_m2} m²")

    return regions.loc[areas >= min_area_m2].copy()


def merge_point_shapefiles(shp1: str, shp2: str) -> gpd.GeoDataFrame:
    """
    Merge two point shapefiles by appending features.

    Parameters
    ----------
    shp1 : str
        Path to the first shapefile.
    shp2 : str
        Path to the second shapefile.

    Returns
    -------
    geopandas.GeoDataFrame
        Merged GeoDataFrame containing features from both shapefiles.
    """
    gdf1 = gpd.read_file(shp1)
    gdf2 = gpd.read_file(shp2)

    # Ensure both datasets use the same CRS
    if gdf1.crs != gdf2.crs:
        gdf2 = gdf2.to_crs(gdf1.crs)

    merged_gdf = gpd.GeoDataFrame(
        pd.concat([gdf1, gdf2], ignore_index=True),
        crs=gdf1.crs
    )

    return merged_gdf



def compute_region_attribute_median(
    regions,
    points,
    point_attribute,
    region_id_field="ID",
    suffix=None,
    region_filter_field=None,
    region_filter_value=None
):
    """
    Compute filtered median of a point attribute inside selected regions.

    Filtering:
        1. Remove NULL values
        2. Remove negative values
        3. Compute median
        4. Compute std
        5. Remove values outside median ± 3*std
        6. Recompute median

    Parameters
    ----------
    regions : GeoDataFrame
        Region polygons.

    points : GeoDataFrame
        Point dataset.

    point_attribute : str
        Point field to compute median from.

    region_id_field : str
        Region ID field.

    suffix : str, optional
        Suffix appended to output field name.

    region_filter_field : str, optional
        Region field used for filtering.

    region_filter_value : any, optional
        Region value used for filtering.

    Returns
    -------
    GeoDataFrame
    """

    # Match CRS
    if points.crs != regions.crs:
        points = points.to_crs(regions.crs)

    # Filter regions if requested
    if region_filter_field is not None:
        regions_subset = regions[
            regions[region_filter_field] == region_filter_value
        ].copy()

        print(
            f"Processing {len(regions_subset)} region(s) "
            f"where {region_filter_field} = {region_filter_value}"
        )
    else:
        regions_subset = regions.copy()

    if len(regions_subset) == 0:
        print("No matching regions found.")
        return regions

    # Spatial join
    points_joined = gpd.sjoin(
        points,
        regions_subset[[region_id_field, "geometry"]],
        how="inner",
        predicate="within"
    )

    # Output field name
    if suffix:
        output_field = f"{point_attribute}_{suffix}"
    else:
        output_field = point_attribute

    def filtered_median(series):

        values = series.dropna()

        # Remove negative values
        values = values[values >= 0]

        if len(values) == 0:
            return np.nan

        median_1 = values.median()
        std_1 = values.std()

        if pd.notna(std_1) and std_1 > 0:

            lower = median_1 - 3 * std_1
            upper = median_1 + 3 * std_1

            values = values[
                (values >= lower) &
                (values <= upper)
            ]

        if len(values) == 0:
            return np.nan

        return values.median()

    # Calculate medians
    medians = (
        points_joined
        .groupby(region_id_field)[point_attribute]
        .apply(filtered_median)
        .reset_index(name=output_field)
    )

    # Create field if it does not exist
    if output_field not in regions.columns:
        regions[output_field] = np.nan

    # Update only matching rows
    median_lookup = dict(
        zip(
            medians[region_id_field],
            medians[output_field]
        )
    )

    mask = regions[region_id_field].isin(median_lookup.keys())

    regions.loc[mask, output_field] = (
        regions.loc[mask, region_id_field]
        .map(median_lookup)
    )

    return regions


def process_regions(
    regions_shp,
    outline_shp,
    output_shp,
    target_crs,
    id_field="ID",
):
    """Main workflow."""

    print("Reading data...")
    regions, outline = read_data(
        regions_shp,
        outline_shp,
        target_crs,
    )

    print("Creating reservoir polygon...")
    reservoir_geom = create_reservoir_polygon(outline)

    print("Clipping regions...")
    regions = clip_regions_to_outline(
        regions,
        reservoir_geom
    )

    print("Resolving overlaps...")
    regions = resolve_overlaps(
        regions,
        id_field=id_field
    )

    print("Finding gaps...")
    gaps = find_gaps(
        regions,
        reservoir_geom
    )

    print(f"Found {len(gaps)} gap(s)")

    print("Assigning gaps...")
    regions = assign_gaps_to_nearest_region(
        regions,
        gaps
    )

    print("Exploding multiparts...")
    regions = explode_multipart(regions)
    
    print("Removing slivers...")
    regions = remove_small_polygons(regions,min_area_m2=10)
    
    print("Calculating areas...")
    regions = calculate_area(regions)

  

    print("Saving...")
    regions.to_file(output_shp)

    print(f"Finished: {output_shp}")


if __name__ == "__main__":
    config = load_config()
    paths = config["paths"]

    # Need to change this: 
    #1) only use the longitudinal section points - they are close and therefore representative to compare
    #2) remove outlier (remove minus-values, compute mean, remove 3*outlier, compute mean).
    
    process_regions(
        regions_shp=paths["longitudinal_regions_shp"],
        outline_shp=paths["interpolation_outline_shp"],
        output_shp=paths["regions_clipped_shp"],
        target_crs=config["variables"]["target_crs"],
        id_field="id"
    )
    


