# -*- coding: utf-8 -*-
"""
Created on Tue Sep  2 16:49:10 2025

@author: oljb
"""

# -*- coding: utf-8 -*-
"""
Created on Tue Sep  2 13:04:44 2025

@author: oljb
"""

import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import r2_score
from shapely.geometry import Point
import geopandas as gpd
from sbes.config import load_config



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

def regress_and_plot(csv_file, x_columns, y_columns, x_names, y_names, fontX, fontsize, plot=True, save_path=None):
    # Load CSV
    df = pd.read_csv(csv_file)
    df.columns = df.columns.str.strip()  # remove extra spaces
    
    results = []  # to store R² and column names
    
    for x, x_col in enumerate(x_columns):
        if x_col not in df.columns:
            print(f"Warning: {x_col} not found in CSV columns. Skipping.")
            continue
        
        X = df[[x_col]].values  # 2D array
        
        for i, y_col in enumerate(y_columns):
            if y_col not in df.columns:
                print(f"Warning: {y_col} not found in CSV columns. Skipping.")
                continue
            
            # Drop NaNs for this pair
            mask = df[[x_col, y_col]].notna().all(axis=1)
            X_pair = X[mask]
            y_pair = df[y_col].values[mask]
            
            # Fit regression
            model = LinearRegression()
            model.fit(X_pair, y_pair)
            y_pred = model.predict(X_pair)
            
            # R^2
            r2 = r2_score(y_pair, y_pred)
            results.append({'X': x_col, 'Y': y_col, 'R_squared': r2, "A*x": model.coef_[0], "B":model.intercept_})
            
            # Plot if requested
            if plot:
                plt.figure(figsize=(6,4))
                plt.scatter(X_pair, y_pair, color='blue', label='Data')
                plt.plot(X_pair, y_pred, color='red',
                         label=f'y={model.coef_[0]:.3f}x + {model.intercept_:.3f}')
                plt.xlabel(x_names[x])
                plt.ylabel(y_names[i])
                plt.title(f'{y_names[i]} vs {x_names[x]} (R²={r2:.3f})')
                plt.legend()
                plt.grid()
                if save_path:
                    plt.savefig(save_path, dpi=300)
                plt.show()
                
    
    # Convert results to DataFrame
    results_df = pd.DataFrame(results)
    return results_df

def regress_and_merged_plot(df, x_columns, y_columns, x_names, y_names,
                            nrows, ncols, fontsize,
                            figsize=(12, 8),
                            save_path=None):
    """
    Creates a merged grid of regression plots.

    Parameters:
        csv_file (str): Path to CSV file.
        x_columns, y_columns (list): Column names to regress.
        x_names, y_names (list): Axis labels corresponding to the columns.
        nrows, ncols (int): Layout of the subplot grid.
        figsize (tuple): Size of the full figure.
        save_path (str): Optional path to save the combined figure.
    """

    # Load CSV
    
    df.columns = df.columns.str.strip()

    results = []

    # Prepare subplot grid
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
    axes = axes.flatten()  # Easier indexing

    plot_index = 0  # Which subplot we are filling

    for x, x_col in enumerate(x_columns):

        if x_col not in df.columns:
            print(f"Warning: {x_col} not found in CSV. Skipping.")
            continue

        X = df[[x_col]].values

        for i, y_col in enumerate(y_columns):

            if y_col not in df.columns:
                print(f"Warning: {y_col} not found in CSV. Skipping.")
                continue

            # Ensure we don't exceed subplot count
            if plot_index >= len(axes):
                print("Warning: More plots than available subplots. Stopping early.")
                break

            # Drop rows with NaNs
            mask = df[[x_col, y_col]].notna().all(axis=1)
            X_pair = X[mask]
            y_pair = df[y_col].values[mask]

            # Regression
            model = LinearRegression()
            model.fit(X_pair, y_pair)
            y_pred = model.predict(X_pair)

            # R² value
            r2 = r2_score(y_pair, y_pred)
            results.append({
                'X': x_col,
                'Y': y_col,
                'R_squared': r2,
                "A*x": model.coef_[0],
                "B": model.intercept_
            })

            # Plot into subplot
            ax = axes[plot_index]
            ax.scatter(X_pair, y_pair, color='blue', s=10)
            
            #sort the trend line 
            order = np.argsort(X_pair.flatten())
            X_sorted = X_pair.flatten()[order]
            y_pred_sorted = y_pred[order]
            # end of sorting 
            
            ax.plot(X_pair, y_pred, color='red',
                    label=f"y={model.coef_[0]:.2f}x+{model.intercept_:.2f}")

            ax.set_xlabel(x_names[x], fontsize=fontsize)
            ax.set_ylabel(y_names[i], fontsize=fontsize)
            ax.set_title(f'R$^2$ = {r2:.2f}', fontsize=fontsize)
            ax.grid(True)
            ax.legend(fontsize=fontsize)
            ax.tick_params(axis='both', labelsize=fontsize-2)

            plot_index += 1

    # Hide unused axes
    for j in range(plot_index, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()

    # Save merged figure
    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.show()

    # Return regression table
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



def addLabDataToDataFrame(csv_file, buffer_shp, shp_of_points, columnNameBuffer):
    df = pd.read_csv(csv_file)
    gdf_joined = assignBufferIDFilterAndMedian(df, buffer_shp, columnNameBuffer)
    
    
    # JOIN THE DENSITY AND D10, D50, D90
    gdf_shp = gpd.read_file(shp_of_points)
    
    # Drop unwanted columns from second CSV
    cols_to_keep = [columnNameBuffer, "D10", "D50", "D90", "DBD", "WBD", "DWO"]
    gdf_shp = gdf_shp[cols_to_keep]
    

    # List of columns to convert
    cols_to_convert = ["DBD", "WBD", "D10", "D50", "D90"]
    
    for col in cols_to_convert:
        # Convert to string, replace comma decimal separators, strip spaces, convert to float
        gdf_shp[col] = (
            gdf_shp[col]
            .astype(str)
            .str.replace(",", ".", regex=False)
            .str.strip()
            .replace(["", "nan", "None"], None)
        )
        gdf_shp[col] = pd.to_numeric(gdf_shp[col], errors="coerce")
    


    #merged_gdf has the geoemtry and the density samples
    merged_df = gdf_joined.merge(gdf_shp, left_on=columnNameBuffer, right_on=columnNameBuffer, how="left")
    
    
    
    return merged_df


def regress_and_merged_plot_with_labels(df, x_columns, y_columns, label_columns,
                                        x_names, y_names,
                                        nrows, ncols, fontsize,
                                        figsize=(12, 8),
                                        save_path=None):

    df.columns = df.columns.str.strip()


    results = []

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
    axes = axes.flatten()

    plot_index = 0

    for x_idx, x_col in enumerate(x_columns):

        if x_col not in df.columns:
            print(f"Warning: {x_col} not found. Skipping.")
            continue

        X_full = df[[x_col]].values

        for y_idx, y_col in enumerate(y_columns):

            if y_col not in df.columns:
                print(f"Warning: {y_col} not found. Skipping.")
                continue

            if plot_index >= len(axes):
                print("Warning: Too many plots for grid. Stopping.")
                break

            label_col = label_columns[plot_index]

            if label_col not in df.columns:
                print(f"Warning: Label column {label_col} not found. Skipping labels.")
                label_col = None

            # Mask valid rows
            mask = df[[x_col, y_col]].notna().all(axis=1)
            X = X_full[mask]
            y = df[y_col].values[mask]

            # Extract label values
            labels = df[label_col].astype(str).values[mask] if label_col else None

            # Regression
            model = LinearRegression()
            model.fit(X, y)
            y_pred = model.predict(X)
            r2 = r2_score(y, y_pred)

            results.append({
                "X": x_col,
                "Y": y_col,
                "R_squared": r2,
                "Slope (A)": model.coef_[0],
                "Intercept (B)": model.intercept_
            })

            ax = axes[plot_index]
            ax.scatter(X, y, color="blue", s=15)

            # Sort regression line
            order = np.argsort(X.flatten())
            X_sorted = X.flatten()[order]
            y_pred_sorted = y_pred[order]
            ax.plot(X_sorted, y_pred_sorted, color="red",
                    label=f"y={model.coef_[0]:.2f}x+{model.intercept_:.2f}")

            # Add labels next to points
            if labels is not None:
                for (xv, yv, lab) in zip(X.flatten(), y, labels):
                    ax.text(xv, yv,
                            str(lab),
                            fontsize=fontsize-8,
                            color="darkgreen",
                            ha="left", va="bottom")

            # Axis options
            ax.set_xlabel(x_names[x_idx], fontsize=fontsize)
            ax.set_ylabel(y_names[y_idx], fontsize=fontsize)
            ax.set_title(f"R² = {r2:.2f}", fontsize=fontsize)
            ax.tick_params(axis="both", labelsize=fontsize-2)
            ax.grid(True)
            ax.legend(fontsize=fontsize-2)

            plot_index += 1

    # Remove unused axes
    for i in range(plot_index, len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.show()

    return pd.DataFrame(results)


if __name__ == "__main__":
    config = load_config()
    paths = config["paths"]
    variables = config["variables"]

    #2025
    csv_file = paths["echo_inside_buffer_csv"]
    buffer_shp = paths["buffer_shp"]
    shp_of_points = paths["shp_of_points"]
    columnNameBuffer = variables["column_id_buffer_shp"]
    dfEchoAndLabData = addLabDataToDataFrame(
        csv_file,
        buffer_shp,
        shp_of_points,
        columnNameBuffer,
    )

    # --------
    #density
    x_columns = ["SvE1_att", "SvE1_dec", "SvE1"]
    y_columns = ["WBD", "DWO", "DBD"]
    x_names = ["median SvE1 attack (dB)", "median SvE1 decay (dB)", "median SvE1 (dB)"]
    y_names = ["Wet bulk density (kg/m$^3$)", "Dry bulk density (with organics) (kg/m$^3$)", "Dry bulk density (kg/m$^3$)"]

    nrows = 3
    ncols = 3
    fontsize = 20
    save_path = paths["correlation_density_plot"]
    results_df = regress_and_merged_plot(
        dfEchoAndLabData,
        x_columns,
        y_columns,
        x_names,
        y_names,
        nrows,
        ncols,
        fontsize,
        figsize=(20, 24),
        save_path=save_path,
    )

    # --------
    #D10, D50, D90
    x_columns = ["SvE2"]
    y_columns = ["D10", "D50", "D90"]
    x_names = ["median SvE2 (dB)"]
    y_names = ["D10 (micrometer)", "D50 (micrometer)", "D90 (micrometer)"]
    save_path = paths["correlation_diameter_plot"]
    nrows = 1
    ncols = 3
    fontsize = 20

    results_df = regress_and_merged_plot(
        dfEchoAndLabData,
        x_columns,
        y_columns,
        x_names,
        y_names,
        nrows,
        ncols,
        fontsize,
        figsize=(20, 6),
        save_path=save_path,
    )

    # results_df = regress_and_merged_plot_with_labels(
    #     dfEchoAndLabData,
    #     x_columns,
    #     y_columns,
    #     [columnNameBuffer, columnNameBuffer, columnNameBuffer],
    #     x_names,
    #     y_names,
    #     nrows,
    #     ncols,
    #     fontsize,
    # )