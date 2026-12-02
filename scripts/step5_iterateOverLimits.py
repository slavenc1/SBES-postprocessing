# -*- coding: utf-8 -*-
"""
Created on Thu Oct  2 12:27:58 2025

@author: oljb
"""

import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from collections.abc import Mapping, Sequence
from shapely.geometry import Point
import math
from sbes.config import load_config



# Load start_vals, stop_vals, and n from the config

#For dec1 = min(X1, bottom_depth) -> start stop mellom 1 og 20, 100 iterasjoner. R2 = 0.32 mellom SvE1 og DBD for X1 = 7.14
#Og for SvE2: R2 = 0.5 for 5 (dec2 = X2) D50. 
#For dec1 = X1, bottom_depth -> start stop mellom 7 og 12, 5 iterasjoner. R2 = 0.38 mellom SvE1 og DBD for X1 = 9.5


config = load_config()
filtered_parquet = config["paths"]["filtered_parquet"]
output = config["paths"]["echo_inside_buffer_csv"]
buffer_shp = config["paths"]["buffer_shp"]
shp_of_points = config["paths"]["shp_of_points"]
optimization_folder = config["paths"]["optimization_folder"]
column_id_buffer_shp = config["variables"]["column_id_buffer_shp"]
cols_to_keep_dict = config["variables"]["column_headers"]

start_vals = config["variables"]["start_values_E1E2"]
stop_vals = config["variables"]["stop_values_E1E2"]
n = config["variables"]["number_of_iterations"]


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

#use pulse = from bottom detection to peak!
def calculate_water_absorption(depth_m, freq_khz, temp_c, salinity_psu, ph):
    """
    Calculate absorption coefficient of sound in water.
    
    Uses Francois-Garrison equation (valid for seawater).
    For freshwater (S=0), simplifies significantly.
    
    Parameters:
    -----------
    depth_m : float or array
        Water depth [m]
    freq_khz : float
        Frequency [kHz]
    temp_c : float
        Temperature [°C]
    salinity_psu : float
        Salinity [PSU]
    ph : float
        pH value
        
    Returns:
    --------
    alpha_db_per_m : float
        Absorption coefficient [dB/m]
    """
    f = freq_khz
    T = temp_c
    S = salinity_psu
    c = SOUND_SPEED
    
    # Boric acid contribution (negligible in freshwater)
    A1 = (8.86 / c) * (10 ** (0.78 * ph - 5))
    f1 = 2.8 * np.sqrt(S / 35) * 10 ** (4 - 1245 / (T + 273)) if S > 0 else 0
    
    # Magnesium sulfate contribution (negligible in freshwater)
    A2 = 21.44 * (S / c) * (1 + 0.025 * T)
    f2 = (8.17 * 10 ** (8 - 1990 / (T + 273))) / (1 + 0.0018 * (S - 35)) if S > 0 else 1
    
    # Pure water contribution (dominant in freshwater)
    A3 = (4.937e-4) - (2.59e-5) * T + (9.11e-7) * T**2 - (1.5e-8) * T**3
    
    # Depth correction factors
    H = np.abs(depth_m) if np.isscalar(depth_m) else np.abs(np.mean(depth_m))
    P1 = 1
    P2 = 1 - (1.37e-4) * H + (6.2e-9) * H**2
    P3 = 1 - (3.83e-5) * H + (4.9e-10) * H**2
    
    # Total absorption [dB/km]
    alpha_db_km = ((A1 * P1 * f1 * f**2) / (f**2 + f1**2 + 1e-10) + 
                   (A2 * P2 * f2 * f**2) / (f**2 + f2**2 + 1e-10) + 
                   (A3 * P3 * f**2))
    
    # Convert to dB/m
    alpha_db_per_m = alpha_db_km / 1000
    
    return alpha_db_per_m


def calculate_sediment_attenuation(freq_hz, ssc_kg_m3, d50_m, temp_c):
    """
    Calculate acoustic attenuation due to suspended sediment.
    
    Based on Thorne & Meral (2008) viscous absorption model.
    
    Parameters:
    -----------
    freq_hz : float
        Frequency [Hz]
    ssc_kg_m3 : float
        Suspended sediment concentration [kg/m³]
    d50_m : float
        Median particle diameter [m]
    temp_c : float
        Temperature [°C]
        
    Returns:
    --------
    alpha_s_db_per_m : float
        Sediment attenuation coefficient [dB/m]
    """
    if ssc_kg_m3 <= 0:
        return 0.0
    
    # Water kinematic viscosity [m²/s]
    nu = (1.773e-3 / (1 + 0.0337 * temp_c + 0.00022 * temp_c**2)) / \
         (999.457 * (1 + 5.2939e-5 * temp_c - 6.5322e-6 * temp_c**2 + 1.445e-8 * temp_c**3))
    
    # Angular frequency
    omega = 2 * np.pi * freq_hz
    
    # Viscous skin depth
    delta = np.sqrt(2 * nu / omega)
    
    # Particle radius
    a = d50_m / 2
    
    # Density ratio
    sigma = SED_DENSITY_KG_M3 / 1000  # relative to water
    
    # Viscous absorption parameters (Urick 1948, Thorne & Meral 2008)
    s = a / delta  # ratio of particle radius to skin depth
    
    # For s << 1 (small particles, high viscosity regime)
    # For s >> 1 (large particles, inertial regime)
    # General case:
    tau = 0.5 + (9 / (4 * s + 1e-10))
    S_visc = (9 / (4 * s + 1e-10)) * (1 + 1/(s + 1e-10))
    
    # Viscous attenuation coefficient
    k = omega / SOUND_SPEED
    
    # Volume concentration
    M_vol = ssc_kg_m3 / SED_DENSITY_KG_M3
    
    # Attenuation [Np/m] - viscous component
    alpha_visc = (k / 2) * M_vol * (sigma - 1)**2 * (S_visc / (S_visc**2 + (sigma + tau)**2))
    
    # Convert Np/m to dB/m
    alpha_s_db_per_m = alpha_visc * 8.686
    
    return alpha_s_db_per_m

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
    alpha_w = calculate_water_absorption(depth_m, freq_khz, temp_c, salinity_psu, ph)
    #alpha_s = calculate_sediment_attenuation(freq_khz * 1000, ssc_kg_m3, d50_suspended_m, temp_c)
    alpha_total = alpha_w #+ alpha_s
    
    # Transmission Loss (two-way)
    # TL = spreading + absorption
    TL =  alpha_total * depth_m
    #TL = 20 * np.log10(depth_m) + alpha_total * depth_m
    TL_twoway = 2 * TL
    
    # Insonified area
    #A = calculate_insonified_area(depth_m, beam_width_deg, pulse_length_s)
    
    # Sonar equation for Sv (bottom backscatter)
    # Sv = EL - SL + 2*TL - 10*log10(A)
    # Rearranged: Sv = EL - SL + 40*log10(R) + 2*alpha*R - 10*log10(A)
    #CONSIDER the most important line! 
    Sv = EL  #+ TL_twoway #- 10 * np.log10(A)
    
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


def calculate_insonified_area(depth_m, beam_width_deg, pulse_length_s, grazing_angle_deg=90):
    """
    Calculate insonified area on the seafloor.
    
    Parameters:
    -----------
    depth_m : float or array
        Water depth [m]
    beam_width_deg : float
        Beam width [degrees]
    pulse_length_s : float
        Pulse length [seconds]
    grazing_angle_deg : float
        Grazing angle [degrees], 90 = nadir
        
    Returns:
    --------
    area_m2 : float or array
        Insonified area [m²]
    """
    c = SOUND_SPEED
    theta = np.radians(beam_width_deg)
    phi = np.radians(grazing_angle_deg)
    
    # Beam-limited footprint radius
    r_beam = depth_m * np.tan(theta / 2)
    
    # Pulse-limited footprint (half-width)
    r_pulse = np.sqrt(c * pulse_length_s * depth_m / (2 * np.sin(phi)))
    
    # Use smaller of the two (transition depends on geometry)
    # At nadir, typically beam-limited
    if grazing_angle_deg > 70:
        # Near-nadir: beam-limited
        area = np.pi * r_beam**2
    else:
        # Oblique: pulse-limited
        area = np.pi * r_pulse**2
    
    return area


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

            #Moglice:
            dec1 = X1

            #Banja:
            #dec1 =  min(X1*dr, bottom_depth)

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

            #Moglice:
            dec2 = X2

            #Banja:
            #dec2 =  min(X2*dr, bottom_depth)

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


def plot_frames_with_vlines(parquet_file, name_substring, vlines, output_file):
    """
    vlines: list of numeric x positions to draw vertical lines
    """
    # Read parquet
    df = pd.read_parquet(parquet_file)

    # Filter rows where "name" contains the substring
    filtered = df[df["name"].str.contains(name_substring, na=False)]
    
    if filtered.empty:
        print(f"No rows found containing '{name_substring}'")
        return

    # Take the first matching row
    first_row = filtered.iloc[10]

    # Extract the Frames list
    frames = first_row["frames"]

    # Make a plot
    plt.figure(figsize=(10,6))
    plt.plot(frames, alpha=0.6, color="grey")

    # Add vertical lines
    for x in vlines:
        plt.axvline(x=x, color='red', linestyle='--', alpha=0.8)

    plt.title(f'{name_substring}')
    plt.xlabel("Frame index")
    plt.ylabel("Frame value")
    plt.grid(True)

    # Save figure
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.show()





def multi_linear_regression(csv_file, x_cols, y_cols, plot=True):
    """
    Perform linear regression for multiple X and Y columns from a CSV file.

    Parameters:
        csv_file (str): Path to the CSV file.
        x_cols (list): List of column names to use as independent variables.
        y_cols (list): List of column names to use as dependent variables.
        plot (bool): Whether to plot the regression results.

    Returns:
        dict: Dictionary with keys as Y columns and values as dictionaries containing 'model', 'R2', 'predictions'.
    """
    # Load data
    df = pd.read_csv(csv_file)
    
    # Drop rows with NaNs in X or Y columns
    df = df.dropna(subset=x_cols + y_cols)
    
    X = df[x_cols].values
    print(X)
    results = {}
    
    for y_col in y_cols:
        y = df[y_col].values
        
        # Fit linear regression
        model = LinearRegression()
        model.fit(X, y)
        y_pred = model.predict(X)
        
        # Compute R^2
        r2 = r2_score(y, y_pred)
        
        results[y_col] = {
            'model': model,
            'R2': r2,
            'predictions': y_pred
        }

    return results


def regress_and_plot(df, x_columns, y_columns):
    df.columns = df.columns.str.strip()
    results = []
    
    for x, x_col in enumerate(x_columns):
        if x_col not in df.columns:
            print(f"Warning: {x_col} not found. Skipping.")
            continue
        
        for i, y_col in enumerate(y_columns):
            if y_col not in df.columns:
                print(f"Warning: {y_col} not found. Skipping.")
                continue
            
            # Drop NaNs safely
            pair = df[[x_col, y_col]].dropna()
            if len(pair) == 0:
                print(f"Skipping {x_col} vs {y_col}: no valid data.")
                continue
            
            X_pair = pair[[x_col]].values
            y_pair = pair[y_col].values
            
            model = LinearRegression().fit(X_pair, y_pair)
            y_pred = model.predict(X_pair)
            r2 = r2_score(y_pair, y_pred)
            
            results.append({
                'X': x_col,
                'Y': y_col,
                'R_squared': r2,
                "A*x": model.coef_[0],
                "B": model.intercept_
            })
    
    return pd.DataFrame(results)


def sort_by_r_squared_within_y(df):
    """
    Sorts the DataFrame by R_squared within each Y group, keeping all X values.

    Parameters:
    df (pd.DataFrame): Input DataFrame with columns ['X', 'Y', 'R_squared']

    Returns:
    pd.DataFrame: Sorted DataFrame
    """
    # Sort by Y and then by R_squared descending within each Y
    sorted_df = df.sort_values(by=['Y', 'R_squared'], ascending=[True, False])
    return sorted_df


def generate_2d_list(start_values, stop_values, num_lists):
    if len(start_values) != 2 or len(stop_values) != 2:
        raise ValueError("Both start_values and stop_values must contain exactly 3 elements.")
    
    result = []
    for i in range(num_lists):
        inner_list = []
        for start, stop in zip(start_values, stop_values):
            step = (stop - start) / (num_lists - 1)
            value = start + step * i
            inner_list.append(round(value, 2))  # rounding for cleaner output
        result.append(inner_list)
    
    return result


def best_r2_to_csv(
    dfs,
    out_path: str,
    index_col_name: str = "source"
) -> pd.DataFrame:

    # Normalize input to a dict of {name: df}
    if isinstance(dfs, Mapping):
        keyed = dict(dfs)
    elif isinstance(dfs, Sequence) and not isinstance(dfs, (str, bytes)):
        keyed = {str(i): df for i, df in enumerate(dfs)}
    else:
        raise TypeError("dfs must be a Mapping[name -> DataFrame] or a Sequence[DataFrame].")

    # Validate required columns and build a cleaned list
    cleaned = []
    for name, df in keyed.items():
        missing = {"X", "Y", "R_squared",  "limits"} - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame '{name}' is missing required columns: {missing}")
        sub = df[["X", "Y", "R_squared", "limits"]].copy()

        # Ensure R_squared is numeric for proper comparison
        sub["R_squared"] = pd.to_numeric(sub["R_squared"], errors="coerce")
        sub["limits"] = sub["limits"].apply(lambda x: tuple(x) if isinstance(x, list) else x)
        # Attach the source/run name as a column
        sub[index_col_name] = name
        cleaned.append(sub)

    #if not cleaned:
        # Nothing to do
        #out = pd.DataFrame(columns=["X", "Y", "R_squared", "limits", index_col_name])
        #out.to_csv(out_path, index=False)
        #return out

    combined = pd.concat(cleaned, ignore_index=True)

    # Drop rows with NaN R_squared before selecting max
    combined = combined.dropna(subset=["R_squared"])

    #if combined.empty:
    #    out = pd.DataFrame(columns=["X", "Y", "R_squared", "limits", index_col_name])
    #    out.to_csv(out_path, index=False)
    #    return out

    # For each (X, Y), find the index of the row with the highest R_squared
    idx = combined.groupby(["X", "Y"], sort=False)["R_squared"].idxmax()
    best = (
        combined.loc[idx, ["X", "Y", "R_squared", "limits", index_col_name]]
        .sort_values(["X", "Y", "limits"])
        .reset_index(drop=True)
    )

    # Write exactly these columns to CSV
    best.to_csv(out_path, index=False)
    return best



def assignBufferIDFilterAndMedian(df, buff_shp, buffer_name):
    # Convert the DataFrame to a GeoDataFrame
    geometry = [Point(xy) for xy in zip(df["longitude"], df["latitude"])]
    gdf_points = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
    
    # Load the shapefile with polygon features
    gdf_polygons = gpd.read_file(buff_shp)  # Replace with your actual SHP filename
    
    # Ensure both GeoDataFrames use the same CRS
    gdf_polygons = gdf_polygons.to_crs(gdf_points.crs)
    
    # Spatial join: assign polygon attribute to each point
    gdf_joined = gpd.sjoin(gdf_points, gdf_polygons[[buffer_name, "geometry"]], how="left", predicate="within")
    
    # ----- Save to a new median CSV file ------

    cols_to_keep = [buffer_name, "SvE1", "SvE2", "Peak", "SvE1_att", "SvE1_dec", "SvE2_att", "SvE2_dec", "E1", "E2", "water_depth_m"]
    gdf_joined = gdf_joined[cols_to_keep]
   
    cols = ["SvE1", "SvE2", "Peak", "SvE1_att", "SvE1_dec", "SvE2_att", "SvE2_dec", "E1", "E2"]
    
    #filter away values 3 times the std away from the median.
    med = gdf_joined.groupby(buffer_name)[cols].transform("median")
    std = gdf_joined.groupby(buffer_name)[cols].transform("std")
    
    mask = (gdf_joined[cols] - med).abs() > 3 * std
    
    gdf_filtered = gdf_joined.copy()
    gdf_filtered[cols] = gdf_filtered[cols].mask(mask)
        
    # Compute the median after outlier removal
    gdf_joined = gdf_filtered.groupby(buffer_name, as_index=False).median(numeric_only=True)
    
    return gdf_joined


integrals = generate_2d_list(start_vals, stop_vals, n)
print(integrals)

dfs = []

for i in range(len(integrals)):
    
    # ------------------------- compute integral---------------------------------------------------------------------------------------

    df = compute_E1_E2_kloser(filtered_parquet, integrals[i][0], integrals[i][1], output)
    E1_start_idx, E1_end_idx, E2_start_idx, E2_end_idx = df["start_E1"], df["end_E1"], df["start_E2"], df["end_E2"]
    

    gdf_joined = assignBufferIDFilterAndMedian(df, buffer_shp, column_id_buffer_shp)
    
    
    # JOIN THE DENSITY AND D10, D50, D90
    gdf_shp = gpd.read_file(shp_of_points)
    
    # Drop unwanted columns from second CSV
    cols_to_keep = [column_id_buffer_shp] + list(cols_to_keep_dict.values())

    gdf_shp = gdf_shp[cols_to_keep]
    
    # rename columns
    gdf_shp = gdf_shp.rename(columns={
        "DBD": "DBD",
        "WBD": "WBD",
        "DWO": "DwOBD",
    })
    
    #merged_gdf has the geoemtry and the density samples
    merged_df = gdf_joined.merge(gdf_shp, left_on=column_id_buffer_shp, right_on=column_id_buffer_shp, how="left")
    
    #merged_df = merged_df[merged_df[columnNameBuffer] != "MOG3"]

    #x_columns = ["E1", "E2", "SvE1_att", "SvE1_dec", "SvE1", "SvE2", "Peak", "water_depth_m"]
    #y_columns = ["WET  bulk density", "Dry (with organics)", "Dry Bulk density", "D10", "D50", "D90", "median depth"]
    
    x_columns = ["E1", "E2", "SvE1_att", "SvE1_dec", "SvE1", "SvE2_att", "SvE2_dec", "SvE2", "Peak", "water_depth_m"]
    y_columns = ["DBD", "WBD", "DwOBD", "D10", "D50", "D90", "water_depth_m"]
    
    results_df = regress_and_plot(merged_df, x_columns, y_columns)
    
    # Access R^2 for a specific Y column
    print(results_df)
    
    sorted_result = sort_by_r_squared_within_y(results_df)
    print(sorted_result)
    
    
    sorted_result["limits"] = [integrals[i]] * len(sorted_result)
    result_csv = optimization_folder + "/RegressionResultsNr"+ str(i) + ".csv"
    sorted_result.to_csv(result_csv, index=False)
    #compute best integrals
    dfs.append(sorted_result[["X", "Y", "R_squared", "limits"]].copy())

runs = {f"{i}": df for i, df in enumerate(dfs)}
best = best_r2_to_csv(runs, optimization_folder + "/best_r_squared_by_XY.csv", index_col_name="run")