# -*- coding: utf-8 -*-
"""
Created on Tue Sep  1 18:42:25 2026

@author: oljb
"""

# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd

from sbes.config import load_config


def create_echo_data_no_sv(parquet_file, output):
    """
    Reads the parquet file and exports the same basic metadata
    without calculating Sv, E1, E2, Peak, or any acoustic metrics.
    """

    df = pd.read_parquet(parquet_file)

    bad_rows = []

    for idx, row in df.iterrows():

        # bottom index must exist
        if pd.isna(row["bottom_index"]):
            bad_rows.append(idx)
            continue

        try:
            frames = np.fromstring(row["frames"], sep=" ")
            bottom_idx = int(row["bottom_index"])
            dr = row["pixM"]

            # same validation as original code
            if (
                bottom_idx < 0
                or bottom_idx >= len(frames)
                or pd.isna(dr)
                or dr <= 0
            ):
                bad_rows.append(idx)
                continue

        except Exception:
            bad_rows.append(idx)
            continue

    # Remove bad rows
    df = df.drop(index=bad_rows).reset_index(drop=True)

    # Keep only the same basic columns
    columns_to_keep = [
        "name",
        "longitude",
        "latitude",
        "water_depth_m",
        "bottom_index",
        "pixM",
    ]

    df.to_csv(output, columns=columns_to_keep, index=False)

    return df

if __name__ == "__main__":
    paths = load_config()["paths"]
    create_echo_data_no_sv(
        parquet_file=paths["merged_parquet"],
        output=paths["all_echo_data_without_Sv"],
    )