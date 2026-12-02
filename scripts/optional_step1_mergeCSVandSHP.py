import pandas as pd
import geopandas as gpd
from sbes.config import load_config


# # Load CSV file
# csv_file = r"c:\Users\oljb\OneDrive - Multiconsult\oppdrag\Albania 2\Moglice oct 2026\Input\csv\Core_samples.csv"
# csv_data = pd.read_csv(csv_file)

# # Load SHP file
# shp_file = r"c:/Users/oljb/OneDrive - Multiconsult/oppdrag/Albania 2/Moglice oct 2026/Input/shp/Moglice_oct_26_location.shp"
# shp_data = gpd.read_file(shp_file)

# # Merge CSV and SHP files on 'id' column
# merged_data = shp_data.merge(csv_data, on="id")

# # Save the merged data to a new file
# output_file = r"c:/Users/oljb/OneDrive - Multiconsult/oppdrag/Albania 2/Moglice oct 2026/Input/shp/Moglice_oct_26_location_with_data.shp"
# merged_data.to_file(output_file)

# print(f"Merged file saved as {output_file}")


# Load CSV file

csv_file = r"c:\Users\oljb\OneDrive - Multiconsult\oppdrag\Albania 2\Banja oct 2026\Input\csv\Core_samples.csv"
csv_data = pd.read_csv(csv_file)

# Load SHP file
shp_file = r"c:/Users/oljb/OneDrive - Multiconsult/oppdrag/Albania 2/Banja oct 2026/Input/shp/Banja_oct_26_location.shp"
shp_data = gpd.read_file(shp_file)

# Merge CSV and SHP files on 'id' column
merged_data = shp_data.merge(csv_data, on="id")

# Save the merged data to a new file
output_file = r"c:/Users/oljb/OneDrive - Multiconsult/oppdrag/Albania 2/Banja oct 2026/Input/shp/Banja_oct_26_location_with_data.shp"
merged_data.to_file(output_file)

print(f"Merged file saved as {output_file}")