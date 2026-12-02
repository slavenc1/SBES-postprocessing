# -*- coding: utf-8 -*-
"""
Created on Thu Jan 29 12:34:42 2026

@author: oljb
"""


import pandas as pd
import glob
import os
from sbes.config import load_config


def merge(folder_path, output_path):
    # Search pattern for all .parquet files in the folder
    parquet_files = glob.glob(os.path.join(folder_path, "*.parquet"))
    
    print(f"Found {len(parquet_files)} parquet files.")
    
    # Merge all parquet files vertically
    merged_df = pd.concat((pd.read_parquet(f) for f in parquet_files), ignore_index=True)
    
    # Save merged dataframe to a new file
    merged_df.to_parquet(output_path)
    
    print(f"Merged file saved to: {output_path}")

if __name__ == "__main__":
    config = load_config()
    input_path = config["paths"]["processedSingleSL2"]
    output_path = config["paths"]["merged_parquet"]
    merge(input_path, output_path)
