# -*- coding: utf-8 -*-
"""
Created on Mon Aug 25 16:28:47 2025

@author: oljb
"""

import numpy as np
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Point
import geopandas as gpd
import math
import polars as pl
import pyarrow.parquet as pq
import tempfile
import gc
import pyarrow as pa
import os 

# Acoustic system parameters (WASSP S3 or your system)
FREQUENCY_KHZ = 200          # Operating frequency [kHz]
FREQUENCY_HZ = FREQUENCY_KHZ * 1000
BEAM_WIDTH_DEG = 20          # Beam width [degrees]
PULSE_LENGTH_S = 0.0001      # Pulse length [seconds] - adjust for your system
TRANSDUCER_SIZE_M = 0.15     # Transducer dimension [m]
TRANSMIT_POWER_W = 500       # Transmit power [Watts]

# Source Level - This should come from calibration or manufacturer specs
# Typical MBES: 200-230 dB re 1 µPa at 1m
SOURCE_LEVEL_DB = 220        # dB re 1 µPa at 1m SHOULD IT BE 230?

# Environmental parameters
SOUND_SPEED = 1440           # Sound speed [m/s]
TEMPERATURE_C = 17.2         # Water temperature [°C] 
SALINITY_PSU = 0            # Salinity [PSU] - 0 for freshwater
PH = 7                    # pH 

# Suspended sediment parameters (for attenuation calculation)
SSC_KG_M3 = 0.010            # Suspended sediment concentration [kg/m³]
D50_SUSPENDED_M = 15.3e-6    # Mean suspended particle size [m]
SED_DENSITY_KG_M3 = 2650     # Sediment grain density [kg/m³]

# Processing parameters
MAX_STD_DEVIATIONS = 3       # For outlier filtering
MIN_PINGS_FOR_AVERAGE = 2   # Minimum pings required for valid average

#echo sounder
freq_khz = 200

def free_memory():
    # 1. Drop references
    globals_to_delete = ["table", "df_pl", "df", "arrow_batch"]
    for name in globals_to_delete:
        if name in globals():
            del globals()[name]

    # 2. Force garbage collection
    gc.collect()

    # 3. Reset Arrow memory pool
    pa.default_memory_pool().release_unused()

    # 4. Clear leftover temp files (safe)
    temp_dir = tempfile.gettempdir()
    for filename in os.listdir(temp_dir):
        if filename.startswith("arrow") or filename.startswith("polars") or filename.endswith(".tmp"):
            try:
                os.remove(os.path.join(temp_dir, filename))
            except:
                pass

    # 5. Small pause for OS cleanup
    import time
    time.sleep(0.1)





def raw_to_sv(echo_amplitude, depth_m, source_level_db, freq_khz, 
              beam_width_deg, pulse_length_s, temp_c, salinity_psu, ph,
              ssc_kg_m3=0, d50_suspended_m=15e-6):
    """
    Convert raw echo amplitude to Volume Backscattering Strength (Sv).
    
    Sonar Equation (simplified for bottom Sv):
    Sv = EL - SL + 2*TL - 10*log10(A)
    
    Where:
    - EL = Echo Level (received) = 20*log10(amplitude) + receiver sensitivity
    - SL = Source Level
    - TL = Transmission Loss = 20*log10(R) + alpha*R
    - A = Insonified area
    
    Parameters:
    -----------
    echo_amplitude : array
        Raw echo amplitude (linear, e.g., 0-255 or voltage)
    depth_m : float or array
        Water depth [m]
    source_level_db : float
        Source level [dB re 1µPa at 1m]
    ... (other parameters as defined above)
    
    Returns:
    --------
    Sv : array
        Volume backscattering strength [dB re 1 m⁻¹]
    """
    # Convert to numpy arrays
    echo_amplitude = np.asarray(echo_amplitude, dtype=float)
    depth_m = np.asarray(depth_m, dtype=float)
    
    # Ensure positive values for log
    echo_amplitude = np.maximum(echo_amplitude, 1e-10)
    depth_m = np.maximum(np.abs(depth_m), 0.1)
    
    # Echo Level (assuming 8-bit data scaled 0-255)
    # If your data is different, adjust this scaling
    # For calibrated systems, this would include receiver sensitivity
    EL = 10 * np.log10(echo_amplitude / 255.0)  # Normalize to reference
    
    # Absorption coefficients [dB/m]
    #alpha_w = calculate_water_absorption(depth_m, freq_khz, temp_c, salinity_psu, ph)
    #alpha_s = calculate_sediment_attenuation(freq_khz * 1000, ssc_kg_m3, d50_suspended_m, temp_c)
    #alpha_total = alpha_w #+ alpha_s
    
    # Transmission Loss (two-way)
    # TL = spreading + absorption
    #TL =  alpha_total * depth_m
    #TL = 20 * np.log10(depth_m) + alpha_total * depth_m
    #TL_twoway = 2 * TL
    
    # Insonified area
    #A = calculate_insonified_area(depth_m, beam_width_deg, pulse_length_s)
    
    # Sonar equation for Sv (bottom backscatter)
    # Sv = EL - SL + 2*TL - 10*log10(A)
    # Rearranged: Sv = EL - SL + 40*log10(R) + 2*alpha*R - 10*log10(A)
    
    #CONSIDER the most important line! 
    Sv = EL #+ TL_twoway #- 10 * np.log10(A)
    
    #R2 = 0.25 with TL =  alpha_total * depth_m and alpha_total = alpha_w for X1 = 53 og dec1 = X1*pulse....
    return Sv


def hilgert_db_average(sv_samples, MIN_PINGS_FOR_AVERAGE):
    """
    Proper dB averaging as per Hilgert et al. (2016) / Sonar5-Pro.
    
    Convert to linear, average, convert back to dB.
    
    Sv_mean = 10 * log10( (1/N) * sum(10^(Sv_i/10)) )
    
    Parameters:
    -----------
    sv_samples : array
        Individual Sv values in dB
        
    Returns:
    --------
    sv_mean : float
        Properly averaged Sv in dB
    """
    sv_samples = np.asarray(sv_samples)
    
    # Remove NaN and invalid values
    sv_valid = sv_samples[np.isfinite(sv_samples)]
    
    if len(sv_valid) < MIN_PINGS_FOR_AVERAGE:
        return np.nan
    
    # Convert to linear (intensity), average, convert back
    intensity = 10 ** (sv_valid / 10)
    mean_intensity = np.mean(intensity)
    sv_mean = 10 * np.log10(mean_intensity)
    
    return sv_mean





def compute_E1_E2_kloser(parquet_file, X1, X2, output):
    
    #read data
    df = pd.read_parquet(parquet_file)

    SvE1_vals, SvE2_vals = [], []
    
    SvE1_vals_att, SvE2_vals_att  = [], []
    SvE1_vals_dec, SvE2_vals_dec  = [], []
    
    start_E1_vals, end_E1_vals = [], []
    start_E2_vals, end_E2_vals = [], []
    SvPeak_vals = []
    
    E1_vals, E2_vals = [], []


    bad_rows = []
    
    for idx, row in df.iterrows():
        
                
        if pd.isna(row["bottom_index"]):
            bad_rows.append(idx)
            continue  # or log it

        frames = np.fromstring(row["frames"], sep=' ')
        bottom_idx = int(row["bottom_index"])
        dr = row["pixM"]
        water_depth = row.get("water_depth_m", np.nan)
            


        # Validate bottom_idx
        if (pd.isna(bottom_idx) or
            bottom_idx < 0 or
            bottom_idx >= len(frames) or
            pd.isna(dr) or
            dr <= 0):
            bad_rows.append(idx)
            continue
        
        
        clipped = frames[bottom_idx:]
        local_max_idx = np.argmax(clipped)
        peak_idx = bottom_idx + local_max_idx
        pulseLength = peak_idx - bottom_idx
        

        try:
            clipped = frames[bottom_idx:]
            local_max_idx = np.argmax(clipped)
            peak_idx = bottom_idx + local_max_idx
            pulseLength = peak_idx - bottom_idx
            
            
            # Bottom depth in meters
            bottom_depth = bottom_idx * dr
            
            #OBOBSOBS! REMEMBER to CONSIDER THESE
            att1 = pulseLength*dr
            
            #OBS choose one
            #dec1 = min(pulseLength*X1*dr,bottom_depth)
            #dec1 = bottom_depth
            #dec1 =  min(X1*pulseLength*dr, bottom_depth)
            #dec1 =  min(X1*dr, bottom_depth)
            #dec1 =  min(10, bottom_depth)
            #dec1 = min(X1, bottom_depth) # R2 = 0.3
            #dec1 = bottom_depth*0.345
            dec1 = X1
            #print("bottom_depth", bottom_depth)
            #print("X1*pulseLength*dr", X1*pulseLength*dr)
            #print("pulseLength", pulseLength)
            #print("dr", dr)

            #OBS choose one
            #att2 = pulseLength*dr
                
        except: 
            #print("skipping pulse")
            #att1 = 0
            #dec1 = 0
            bad_rows.append(idx)
            continue

        


    
        
        try:
            clipped2 = frames[int(2*bottom_idx):]
            local_max_idx2 = np.argmax(clipped2)
            peak_idx2 = 2*bottom_idx + local_max_idx2
            pulseLength2 = peak_idx2 - 2*bottom_idx
            att2 = pulseLength2*dr
            
            #dec2 = X2*pulseLength*dr
            #dec2 = min(X2*dr, bottom_depth)
            dec2 = X2
        except:
            bad_rows.append(idx)
            continue
            #print("skipping pulse")
            #att2 = 0
            #dec2 = 0
            
        #print("pulseLength*X1*dr", pulseLength*dr*X1, "depth", bottom_depth, "decay", dec1)
        
        # ---- E1 bounds (indices) ----
        start_E1 = int(np.round((bottom_depth) / dr))
        
        #testing this as well
        #end_E1   = int(np.round((bottom_depth + att1 + dec1) / dr))
        end_E1   = int(np.round((bottom_depth + dec1) / dr))
        
        # ---- E1 _att bounds (indices) ----
        start_E1_att = int(np.round((bottom_depth) / dr))
        end_E1_att   = int(np.round((bottom_depth + att1) / dr))
        
        # ---- E1 _dec bounds (indices) ----
        start_E1_dec = int(np.round((bottom_depth + att1) / dr))
        end_E1_dec   = int(np.round((bottom_depth + att1 + dec1) / dr))
        
        
        # ---- E2 bounds (indices) ----
        start_E2 = int(np.round((2.0 * bottom_depth ) / dr))
        end_E2   = int(np.round((2.0 * bottom_depth + att2 + dec2) / dr))
        
        # ---- E2 bounds (indices) ----
        start_E2_att = int(np.round((2.0 * bottom_depth) / dr))
        end_E2_att   = int(np.round((2.0 * bottom_depth + att2) / dr))
        
        # ---- E2 bounds (indices) ----
        start_E2_dec = int(np.round((2.0 * bottom_depth + att2) / dr))
        end_E2_dec   = int(np.round((2.0 * bottom_depth + att2 + dec2) / dr))
        
        
        # Clip to array bounds
        start_E1 = max(0, min(start_E1, len(frames)))
        end_E1   = max(0, min(end_E1,   len(frames)))
        
        start_E1_att = max(0, min(start_E1_att, len(frames)))
        end_E1_dec   = max(0, min(end_E1_dec,   len(frames)))
        
        start_E1_dec = max(0, min(start_E1_dec, len(frames)))
        end_E1_att   = max(0, min(end_E1_att,   len(frames)))
        
        
        start_E2 = max(0, min(start_E2, len(frames)))
        end_E2   = max(0, min(end_E2,   len(frames)))

        start_E2_att = max(0, min(start_E2_att, len(frames)))
        end_E2_dec   = max(0, min(end_E2_dec,   len(frames)))
        
        start_E2_dec = max(0, min(start_E2_dec, len(frames)))
        end_E2_att   = max(0, min(end_E2_att,   len(frames)))
        
        # Integration helper (sum with NaN support)
        def integrate(p):
            if p.size == 0 or np.all(np.isnan(p)):
                return np.nan
            return np.nansum(p)


        # Peak on raw frames from bottom to end (keep your previous behavior)
        Peak = np.nan
        if bottom_idx < len(frames):
            tail = frames[bottom_idx:]
            if tail.size > 0:
                Peak = np.nanmax(tail)

        # ----- Extract slices -----
        x_E1 = frames[start_E1:end_E1].astype(float, copy=False)
        x_E1_att = frames[start_E1_att:end_E1_att].astype(float, copy=False)
        x_E1_dec = frames[start_E1_dec:end_E1_dec].astype(float, copy=False)
        
        x_E2 = frames[start_E2:end_E2].astype(float, copy=False)
        x_E2_att = frames[start_E2_att:end_E2_att].astype(float, copy=False)
        x_E2_dec = frames[start_E2_dec:end_E2_dec].astype(float, copy=False)
        
        
        #depth
        R = water_depth
        
        E1 = np.mean(x_E1)
        E2 = np.mean(x_E2)
        
        
        # Calculate Sv for each ping
        SvE1i = raw_to_sv(
            x_E1, R,
            source_level_db = SOURCE_LEVEL_DB,
            freq_khz = freq_khz,
            beam_width_deg = BEAM_WIDTH_DEG,
            pulse_length_s = pulseLength,
            temp_c = TEMPERATURE_C,
            salinity_psu = SALINITY_PSU,
            ph = PH,
            ssc_kg_m3 = SSC_KG_M3,
            d50_suspended_m = D50_SUSPENDED_M
        )
        
        SvE1_att = raw_to_sv(
            x_E1_att, R,
            source_level_db = SOURCE_LEVEL_DB,
            freq_khz = freq_khz,
            beam_width_deg = BEAM_WIDTH_DEG,
            pulse_length_s = pulseLength,
            temp_c = TEMPERATURE_C,
            salinity_psu = SALINITY_PSU,
            ph = PH,
            ssc_kg_m3 = SSC_KG_M3,
            d50_suspended_m = D50_SUSPENDED_M
        )
        
        SvE1_dec = raw_to_sv(
            x_E1_dec, R,
            source_level_db = SOURCE_LEVEL_DB,
            freq_khz = freq_khz,
            beam_width_deg = BEAM_WIDTH_DEG,
            pulse_length_s = pulseLength,
            temp_c = TEMPERATURE_C,
            salinity_psu = SALINITY_PSU,
            ph = PH,
            ssc_kg_m3 = SSC_KG_M3,
            d50_suspended_m = D50_SUSPENDED_M
        )
        

        # Calculate Sv for each ping
        SvE2i = raw_to_sv(
            x_E2, 2*R,
            source_level_db = SOURCE_LEVEL_DB,
            freq_khz = freq_khz,
            beam_width_deg = BEAM_WIDTH_DEG,
            pulse_length_s = pulseLength,
            temp_c = TEMPERATURE_C,
            salinity_psu = SALINITY_PSU,
            ph = PH,
            ssc_kg_m3 = SSC_KG_M3,
            d50_suspended_m = D50_SUSPENDED_M
        )
        
        SvE2_att = raw_to_sv(
            x_E2_att, 2*R,
            source_level_db = SOURCE_LEVEL_DB,
            freq_khz = freq_khz,
            beam_width_deg = BEAM_WIDTH_DEG,
            pulse_length_s = pulseLength,
            temp_c = TEMPERATURE_C,
            salinity_psu = SALINITY_PSU,
            ph = PH,
            ssc_kg_m3 = SSC_KG_M3,
            d50_suspended_m = D50_SUSPENDED_M
        )
        
        SvE2_dec = raw_to_sv(
            x_E2_dec, 2*R,
            source_level_db = SOURCE_LEVEL_DB,
            freq_khz = freq_khz,
            beam_width_deg = BEAM_WIDTH_DEG,
            pulse_length_s = pulseLength,
            temp_c = TEMPERATURE_C,
            salinity_psu = SALINITY_PSU,
            ph = PH,
            ssc_kg_m3 = SSC_KG_M3,
            d50_suspended_m = D50_SUSPENDED_M
        )
        
        Sv_Peak_i = raw_to_sv(
            Peak, R,
            source_level_db = SOURCE_LEVEL_DB,
            freq_khz = freq_khz,
            beam_width_deg = BEAM_WIDTH_DEG,
            pulse_length_s = pulseLength,
            temp_c = TEMPERATURE_C,
            salinity_psu = SALINITY_PSU,
            ph = PH,
            ssc_kg_m3 = SSC_KG_M3,
            d50_suspended_m = D50_SUSPENDED_M
        )
                

        # Proper dB averaging (Hilgert method)
        Sv_E1_mean = hilgert_db_average(SvE1i, MIN_PINGS_FOR_AVERAGE)
        Sv_E1_att_mean = hilgert_db_average(SvE1_att, MIN_PINGS_FOR_AVERAGE)
        Sv_E1_dec_mean = hilgert_db_average(SvE1_dec, MIN_PINGS_FOR_AVERAGE)
        
        Sv_E2_mean = hilgert_db_average(SvE2i, MIN_PINGS_FOR_AVERAGE)
        Sv_E2_att_mean = hilgert_db_average(SvE2_att, MIN_PINGS_FOR_AVERAGE)
        Sv_E2_dec_mean = hilgert_db_average(SvE2_dec, MIN_PINGS_FOR_AVERAGE)
        
        Sv_Peak_mean = hilgert_db_average(Sv_Peak_i, 1)
        
        
        # Before storing, ensure ALL values exist and are not None / NaN
        
        
        def _valid(v):
            # Rejects None and NaN (works for float NaNs; for arrays/series, adjust)
            return v is not None and not (isinstance(v, float) and math.isnan(v))


        values_ok = all([
            _valid(Sv_E1_mean),
            _valid(Sv_E2_mean),
            _valid(Sv_E1_att_mean),
            _valid(Sv_E2_att_mean),
            _valid(Sv_E1_dec_mean),
            _valid(Sv_E2_dec_mean),
            _valid(start_E1),
            _valid(end_E1),
            _valid(start_E2),
            _valid(end_E2),
            _valid(Sv_Peak_mean),
            _valid(E1),
            _valid(E2),
        ])
        
        if not values_ok:
            # optionally track this row index so you can drop it later
            # bad_rows.append(i)  # if you know the df index here
            bad_rows.append(idx)
            continue

        

        # Store
        SvE1_vals.append(Sv_E1_mean)
        SvE2_vals.append(Sv_E2_mean)
        
        SvE1_vals_att.append(Sv_E1_att_mean)
        SvE2_vals_att.append(Sv_E2_att_mean)
        
        SvE1_vals_dec.append(Sv_E1_dec_mean)
        SvE2_vals_dec.append(Sv_E2_dec_mean)
        
        start_E1_vals.append(start_E1)
        end_E1_vals.append(end_E1)
        start_E2_vals.append(start_E2)
        end_E2_vals.append(end_E2)
        
        SvPeak_vals.append(Sv_Peak_mean)
        
        #E
        E1_vals.append(E1)
        E2_vals.append(E2)
    
    df = df.drop(index=bad_rows).reset_index(drop=True)
    
    #print("df len:", len(df))
    #print("SvE1_vals_att len:", len(SvE1_vals_att))
    #print("SvE2_vals_att len:", len(SvE2_vals_att))
    #print("SvE1_vals len:", len(SvE1_vals))
    #print("SvE2_vals len:", len(SvE2_vals))
        
    # Assign to dataframe
    df["SvE1"] = SvE1_vals
    df["SvE2"] = SvE2_vals
    df["SvE1_att"] = SvE1_vals_att
    df["SvE2_att"] = SvE2_vals_att
    df["SvE1_dec"] = SvE1_vals_dec
    df["SvE2_dec"] = SvE2_vals_dec
    df["start_E1"] = start_E1_vals
    df["end_E1"] = end_E1_vals
    df["start_E2"] = start_E2_vals
    df["end_E2"] = end_E2_vals
    df["Peak"] = SvPeak_vals
    df["E1"] = E1_vals
    df["E2"] = E2_vals
    
    
    columns_to_keep = ["name", "longitude", "latitude", "water_depth_m", "bottom_index", "pixM", "SvE1", "SvE2", "Peak", "SvE1_att", "SvE1_dec", "SvE2_att", "SvE2_dec", "E1", "E2"]
    df.to_csv(output, columns=columns_to_keep, index=False)

    return df



if __name__ == "__main__":
    from sbes.config import load_config
    config = load_config()
    filtered_parquet = config["paths"]["merged_parquet"]
    output = config["paths"]["echo_csv"]
    
    # Load E1 and E2 values from the config
    E1_value = config["variables"]["E1_value"]
    E2_value = config["variables"]["E2_value"]

    df = compute_E1_E2_kloser(filtered_parquet, E1_value, E2_value, output)
