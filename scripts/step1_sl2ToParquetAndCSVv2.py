# -*- coding: utf-8 -*-
"""
Created on Mon Mar 16 16:17:49 2026

@author: oljb
"""

import csv
import glob
import os
from pathlib import Path
import logging
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sllib import Reader
import numpy as np
from sbes.config import load_config



logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ===== CONFIG =====
# Path to SL2 file or directory
store_all = True  # store all records even if position is unchanged
strict_mode = False  # enable strict interpretation




def create_csv_with_header(csvfile, fields):
    writer = csv.DictWriter(
        csvfile,
        fields,
        dialect="excel",
        extrasaction="ignore",
        delimiter=","
    )
    writer.writeheader()
    return writer



def bottom_index(df):

    # Coerce required inputs to numeric; bad strings -> NaN
    for c in ("packetsize", "lower_limit", "upper_limit", "water_depth", "water_depth_m"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Compute as float (avoid divide-by-zero warnings)
    with np.errstate(divide="ignore", invalid="ignore"):
        bi = (df["packetsize"] /
              (df["lower_limit"] - df["upper_limit"]) *
              df["water_depth"])

    # Normalize invalids to NaN
    bi = pd.to_numeric(bi, errors="coerce").replace([np.inf, -np.inf], np.nan)

    # ROUND to nearest, then convert to nullable Int64 safely
    bi_round = np.rint(bi)  # nearest integer as float (banker’s rounding: .5 -> even)
    mask = np.isfinite(bi_round)  # True where value is a real number
    out = pd.Series(pd.NA, index=bi_round.index, dtype="Int64")
    out[mask] = bi_round[mask].astype(np.int64)  # safe now: floats are whole numbers
    df["bottom_index"] = out

    # pixM = water_depth_m / bottom_index  (as float; NA propagates)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["pixM"] = (df["water_depth_m"] / df["bottom_index"].astype(float)) \
                        .replace([np.inf, -np.inf], np.nan)

    return df


def make_parquet_safe(df):
    """
    Normalize DataFrame columns for Parquet writing.
    - NumPy scalars → Python scalars
    - frames (lists/arrays) → space-separated strings
    - tuples/lists/dicts → string
    - None / corrupted values → NaN
    """
    for col in df.columns:

        def clean_value(x):
            # Handle frames column specially
            if col == "frames":
                try:
                    if isinstance(x, (list, np.ndarray)):
                        return " ".join(map(str, x))
                    else:
                        return np.nan
                except Exception:
                    return np.nan

            # Convert NumPy scalars to Python scalars
            if isinstance(x, np.generic):
                return x.item()

            # Convert other complex types → string
            if isinstance(x, (tuple, list, dict)):
                return str(x)

            # Preserve missing values
            if x is None or (isinstance(x, float) and pd.isna(x)):
                return np.nan

            return x

        df[col] = df[col].apply(clean_value)

    return df

FRAME_HEAD_SIZE = {2: 144, 3: 168}

def process_file(filename, outpath, store_all=False, strict_mode=False):
    """
    Iterate sllib frames and attach echo samples extracted from the file payload.
    Writes CSV + Parquet with a 'frames' column as a list of uint8 values.
    """
    name = Path(filename).stem
    csv_file = os.path.join(outpath, f"{name}.csv")
    parquet_file = os.path.join(outpath, f"{name}.parquet")

    rows = []
    last_point = None

    # Open a dedicated handle for random-access payload slicing
    with open(filename, "rb") as rawf:
        # And a separate handle (or stream position) for the Reader iterator
        with open(filename, "rb") as stream:
            reader = Reader(stream, strict=strict_mode)
            logger.info(f"Processing {filename}, format: {reader.header.format}")
            fields = reader.fields  # original field ordering from the source

            # Pick header length from format (2=SL2, 3=SL3)
            fmt = reader.header.format
            head_len = FRAME_HEAD_SIZE.get(fmt, 144)  # default to 144 if unknown

            for frame in reader:
                point = (frame.longitude, frame.latitude)

                # Skip duplicates unless user asks to store all
                if not store_all and point == last_point:
                    continue

                # Base dict for metadata (sllib won't include sample array)
                dct = frame.to_dict(fields=fields, format=reader.header.format)

                # ---- Slice echo payload right after the frame header ----
                # We rely on sllib exposing byte offset and frame size on the frame
                # (as you did in your working snippet).
                try:
                    frame_start = frame.offset       # first byte of this frame
                    frame_size  = frame.framesize    # header + payload
                except AttributeError:
                    # Fallback if attributes differ on your build; bail out gracefully
                    logger.debug("Frame lacks offset/framesize; skipping echo extraction for this frame.")
                    dct["frames"] = []
                    rows.append(dct)
                    last_point = point
                    continue

                payload_offset = frame_start + head_len
                payload_size   = frame_size - head_len

                if payload_size > 0:
                    rawf.seek(payload_offset)
                    payload = rawf.read(payload_size)
                    # Most SL2/SL3 pings are stored as 8-bit intensity values
                    echoes = np.frombuffer(payload, dtype=np.uint8)
                    dct["frames"] = echoes.tolist()
                else:
                    dct["frames"] = []

                rows.append(dct)
                last_point = point

    if not rows:
        logger.info(f"No rows to write for {filename}")
        return

    # ---- Transform BEFORE writing any output ----
    df = pd.DataFrame(rows)
    
    # add bottom index and PixM.
    df = bottom_index(df)

    # Keep only Primary channel if desired
    if "channel" in df.columns:
        df = df[df["channel"] == 0]  # Primary = 0 (typical labeling)
    
    #add the filename
    df["name"] = str(name)
    df["name"] = df["name"].astype("string")
    
    
    #got erros when writing to parquet earlier
    df = make_parquet_safe(df)
    
    # ---- Write CSV ----
    df_csv = df.drop(columns=["frames"])
    df_csv.to_csv(csv_file, index=False)

    # ---- Write Parquet ----
    print("Before parquet write")
    df.to_parquet(parquet_file, engine="pyarrow", index=False)
    print("After parquet write")
    
    logger.info(f"Saved CSV: {csv_file} and Parquet: {parquet_file}")
    
    del df
    del rows

    

config = load_config()
output_dir = config["paths"]["processedSingleSL2"]


# ------------------------
path = config["paths"]["echosounder_input"]
output_dir = config["paths"]["processedSingleSL2"]


# ===== PROCESS PATH =====
if os.path.isfile(path):
    logger.info("Processing single file")
    process_file(path, output_dir, store_all, strict_mode)
elif os.path.isdir(path):
    logger.info("Processing directory")
    pattern = os.path.join(path, "*.sl2")
    for filename in glob.iglob(pattern):
        process_file(filename, output_dir, store_all, strict_mode)
else:
    logger.error(f'Error! Path "{path}" is neither a file nor a directory.')
