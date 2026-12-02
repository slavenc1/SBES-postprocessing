# -*- coding: utf-8 -*-
"""
Created on Fri Mar 13 13:43:39 2026

@author: oljb
"""

import pandas as pd
from sbes.config import load_config

# Load configuration
config = load_config()


def addWaterLevel(csv_file, output_file, water_levels, submergence):
    # Load CSV
    df = pd.read_csv(csv_file)
    
    # Assign water level based on name
    df["R.W.L"] = df["name"].map(water_levels)

    # Calculate bed elevation
    df["water_depth_m"] = pd.to_numeric(df["water_depth_m"], errors="coerce")
    df["Bed elev"] = df["R.W.L"] - df["water_depth_m"] - submergence

    # Save output
    df.to_csv(output_file, index=False)

    print(f"Output saved to: {output_file}")

csv_file = config["paths"]["echo_csv"]
output_file = config["paths"]["echoData_with_WL"]
water_levels = config["variables"]["water_levels"]
submergence = config["variables"]["submergence"]

addWaterLevel(csv_file, output_file, water_levels, submergence)