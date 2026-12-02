import geopandas as gpd
from sbes.config import load_config

config = load_config()


# === Parameters ===
""" input_shapefile = r"c:/Users/oljb/OneDrive - Multiconsult/oppdrag/Albania 2/Moglice oct 2026/Input/shp/Moglice_oct_26_location_with_data.shp"
output_shapefile =  input_path = config["paths"]["buffer_shp"]

name_in_shp = "id"
# Dictionary mapping Sample_Nam to buffer distance in meters
buffer_distances = {
    "1": 15,
    "23": 15,
    "5": 30,
    "10": 30,
    "21": 50,
    "22": 30,
}
 """

# === Parameters ===
input_shapefile = r"c:/Users/oljb/OneDrive - Multiconsult/oppdrag/Albania 2/Banja oct 2026/Input/shp/Banja_oct_26_location_with_data.shp"
output_shapefile =  input_path = config["paths"]["buffer_shp"]

name_in_shp = "id"
# Dictionary mapping Sample_Nam to buffer distance in meters
buffer_distances = {
    "7": 10,
    "21":15,
    "5": 12,
    "4": 10,
    "1": 15,
    "3": 20,
}


# === Load the shapefile ===
gdf = gpd.read_file(input_shapefile)

# === Reproject to a metric CRS (e.g., UTM zone 33N for Albania) ===
gdf_metric = gdf.to_crs(epsg=32633)

# === Apply buffer to selected polygons ===
def apply_custom_buffer(row):
    name = str(row[name_in_shp])  # Ensure the name is treated as a string
    if name in buffer_distances:
        return row.geometry.buffer(buffer_distances[name])
    else:
        return row.geometry

gdf_metric["geometry"] = gdf_metric.apply(apply_custom_buffer, axis=1)

# === Reproject back to original CRS ===
gdf_buffered = gdf_metric.to_crs(gdf.crs)

# === Save the modified shapefile ===
gdf_buffered.to_file(output_shapefile)

