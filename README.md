# SBES

Processing scripts for single-beam echo-sounder (SBES) surveys. The workflow converts
Lowrance `.sl2` profiles into acoustic and sediment-property point data, estimates bed
elevation, prepares longitudinal profiles and regions, and optionally calculates
survey-to-survey elevation and volume changes.

The repository contains reusable code in `src/sbes/` and numbered pipeline entry points
in `scripts/`. The scripts are designed for an exploratory survey workflow; start with
the configuration, then run the steps in the order below.

## Setup

```powershell
Copy-Item config\project.example.toml config\project.toml
uv sync
```

Update [config/project.toml](config/project.toml) with machine-specific input and output
paths. The active project TOML is intended to be local and is ignored by Git.
The project configuration is divided into:

- `roots`: the main survey directory.
- `paths`: input and output shapefiles, CSV files, parquet files, rasters and directories.
- `variables`: target coordinate system, buffer widths, sediment-property columns,
  integration limits, water levels, submergence and regression coefficients.

Run a pipeline step from the repository root:

```powershell
python scripts\step2_merge_parquet.py
```

Prefer TOML for survey-specific paths and variables. Constants that belong to one
algorithm may remain in code.

## Repository layout

- `src/sbes/`: reusable package code shared by scripts.
- `scripts/`: pipeline entry points, numbered approximately in execution order.
- `config/`: machine-specific runtime configuration.
- `tests/`: automated tests.
- `data/`: optional small, versioned reference data. Large survey data should stay outside Git.

## Workflow overview

The main pipeline has three stages:

1. **Prepare echo and sediment data** (`optional_step1` through `step6`)
   - Merge sediment samples with locations.
   - Convert `.sl2` files to parquet and CSV.
   - Select echo profiles in the sediment sampling buffers.
   - Determine and apply the integration limits used to calculate acoustic parameters.
2. **Calculate properties and bed elevation** (`step7` through `step14`)
   - Correlate acoustic parameters with measured sediment properties.
   - Estimate bulk density and D50 from regression equations.
   - Add reservoir water level and bed elevation.
   - Merge complete Sv-derived points with points retained only for bed-elevation estimation.
3. **Prepare plots and calculate change** (`step10`, `step11`, `optional_step15A/B`)
   - Divide the reservoir into non-overlapping regions.
   - Prepare longitudinal profile lines and points.
   - Compare surveys or compare SBES bed elevations with a reference raster.

Not every step is always required. Optional steps 1 and 2 prepare sampling buffers,
while optional steps 15A and 15B provide alternative volume/elevation-change workflows.

## Project configuration

`Project.toml` defines the data locations and survey variables used throughout the scripts.
The first value to update for a new survey is `roots.main_dir`. It points to the project's
main folder. The main folder contains the data input subfolders and the location where
the scripts create their output folders and files.

### Input folder

Place the source data in these folders under `main_dir/Input`:

- `Input/sl2`: the original Lowrance `.sl2` echo-sounder files.
- `Input/csv`: sediment-property CSV data, normally with a Core Samples or equivalent table.
- `Input/shp`: sediment sampling locations. This shapefile must have one feature per
  sample location and an ID that matches the sediment CSV.
- `Input/outline`: the reservoir outline shapefile.
- `Input/lengdesnitt`: longitudinal line shapefiles used for profile plots.
- `Input/regions`: the coarse region polygon shapefile used to divide the reservoir.

Update these input paths in `project.toml` if the filenames or folders differ:
`echosounder_input`, `shp_of_points`, `interpolation_outline_shp`,
`longitudinal_lines_directory`, and `regions_shp`.

All output paths are already listed in the `[paths]` section of `project.toml`.
They normally do not need to be changed individually when `main_dir` is changed.

### Variables to update

- `line_buffer_widths`: one buffer width in metres for each longitudinal line, in the
  same filename order as the files in `longitudinal_lines_directory`.
- `target_crs`: projected CRS used for metre-based calculations, for example `EPSG:32634`.
- `column_id_buffer_shp`: the common ID column shared by the sediment points and buffers.
- `column_headers`: names of D10, D50, D90, DBD, WBD and DWO in the sediment point
  shapefile. Change the values if these columns have other names.
- `start_values_E1E2`, `stop_values_E1E2`, and `number_of_iterations`: the lower limits,
  upper limits and number of integration-limit combinations tested by step 5.
- `E1_value` and `E2_value`: the integration limits selected after step 5 produces the
  best R-squared results.
- `water_levels`: one reservoir water level for every `.sl2` filename, using the filename
  without `.sl2`.
- `submergence`: depth below water level that is added to bed-elevation calculations.
- `dbd_slope`, `dbd_intercept`, `wbd_slope`, `wbd_intercept`, `d50_slope`,
  `d50_intercept`, `dwo_slope`, and `dwo_intercept`: the slope and intercept used to
  convert acoustic values to sediment properties in step 9.

The slopes and intercepts can be updated after step 7. They follow the simple equation
`y = Ax + B`, where `A` is the slope and `B` is the intercept.

## Script reference

### `optional_step1_mergeCSVandSHP.py`

Joins a sediment-property CSV table to a point shapefile using a common ID column.
The result is a point shapefile containing sample locations and sediment attributes such
as D10, D50, D90, dry bulk density and wet bulk density.

**Output:** sediment sample point shapefile with the measured properties in its attribute table.

### `optional_step2_createBuffer.py`

Creates a polygon buffer around each sediment sample location. The buffer width is used
to limit which echo profiles are associated with a sediment sample.

**Output:** polygon shapefile containing one buffer for each sample location.

### `step1_sl2ToParquetAndCSVv2.py`

Processes all `.sl2` files in the configured input directory with `sllib`. Echo profiles
with missing or invalid data are skipped. Each echo profile may contain ping-level frames,
bottom depth, longitude and latitude.

The script exports:

- One parquet file per `.sl2` file containing detailed echo-profile/ping data.
- A CSV summary containing fields such as bottom depth, `pixM`, latitude and longitude.

`pixM` is the distance in metres between values in the echo profile. It is calculated
from `packetsize`, `lower_limit`, `upper_limit`, `water_depth` and `water_depth_m`
when these values are obtained from `sllib`. Earlier workflows used `sonarlight` or
`pingMapper`, which returned water depth and `pixM` more directly.

### `step2_merge_parquet.py`

Reads all processed parquet files and combines them into one survey-level parquet file.

**Output:** one merged parquet file.

### `step3_parquetToSHP.py`

Converts the merged parquet data to a point shapefile.

**Output:** merged point shapefile.

### `step4_selectWithinBuffer.py`

Uses the merged echo points and the sediment-sample buffer polygons to retain only echo
profiles associated with the sampling locations.

**Output:** filtered parquet and/or point data inside the configured buffers.

### `step5_iterateOverLimits.py`

Attempts combinations of the E1/E2 integration limits. For each combination,
`compute_E1_E2_kloser` calculates SvE1, SvE2, SvE1 decay and related acoustic metrics,
then correlates them with measured sediment properties.

The optimization retains the integration-limit combination with the highest R-squared.

**Output:** `best_r_squared_by_XY.csv`, containing the best limits and regression results.

### `step6_computeE1E2Epeak.py`

Run `step5_iterateOverLimits.py` first. It tests the integration-limit range set by
`start_values_E1E2`, `stop_values_E1E2`, and `number_of_iterations`, and writes the
results to `best_r_squared_by_XY.csv` in the folder defined by `optimization_folder`.

Open that CSV and find the row that represents the sediment property you want to use.
For example, look at the `X` and `Y` columns to find the DBD result for `SvE1`, or the
D50 result for `SvE2`. The `limits` column contains the two integration numbers in the
form `[X1, X2]`.

- Copy the first number, `X1`, to `E1_value` in `project.toml`.
- Copy the second number, `X2`, to `E2_value` in `project.toml`.

The numbers to copy are the integration limits in the `limits` column, not the R-squared
value, the run number or the row number. The user may need to test several integration
ranges first by changing `start_values_E1E2`, `stop_values_E1E2`, and
`number_of_iterations`, rerunning step 5, and comparing the results.

After selecting the limits, run this script. It applies `E1_value` and `E2_value` to the
echo data and exports the acoustic metrics for every point for which the calculation
succeeded.

**Output:** CSV with longitude, latitude, SvE1, SvE2, SvE1 decay and related values.

### `step7_plot linearRegression.py`

Provides linear-regression plotting and R-squared calculations for comparing acoustic
parameters with sediment properties. It is used to inspect regressions and extract
model coefficients rather than to create the final interpolation point shapefile.

### `step8_CoupleDateAndDepthToGetWL.py`

Matches each SL2 file name in `echoData_all.csv` to a water level from
`variables.water_levels`. The script adds the reservoir water level and calculates bed
elevation as:

```text
Bed elevation = reservoir water level - water depth - submergence
```

Submergence is commonly 0.55 m for the Moglice/Banja surveys.

**Output:** `echoData_with_WL.csv`, which retains the echo metrics and adds `R.W.L` and
`Bed elev`.

### `step9_NN_interpolation_to_plot_later.py`

Uses the echo CSV and the 2025 regression equations to estimate sediment properties from
the acoustic values:

- Dry bulk density (DBD) from `SvE1`.
- Wet bulk density (WBD) from `SvE1`.
- Dry bulk density with organics (DWO) from `SvE1`.
- D50 from `SvE2`.

The equations use the simple form `y = Ax + B`:

- `y` is the sediment property, such as DBD or D50.
- `x` is the acoustic value, usually `SvE1` or `SvE2`.
- `A` is the slope.
- `B` is the intercept.

The required `A` and `B` values must be entered in `project.toml`:

- `dbd_slope` and `dbd_intercept` for dry bulk density.
- `wbd_slope` and `wbd_intercept` for wet bulk density.
- `dwo_slope` and `dwo_intercept` for dry bulk density with organics.
- `d50_slope` and `d50_intercept` for D50.

For example, `dbd_slope = 149.2` means `A = 149.2`, and
`dbd_intercept = 1736.72` means `B = 1736.72`, giving
`DBD = 149.2 * SvE1 + 1736.72`.

These values can be found from the regression plots produced by
`step7_plot linearRegression.py`, or from a regression result containing the same slope
and intercept. Copy the plot's slope to the matching `_slope` variable and its intercept
to the matching `_intercept` variable.

The script creates a point shapefile containing the estimated properties and
nearest-neighbour rasters for DBD, WBD, DWO and D50. The rasters are clipped to the
reservoir outline.

**Output:** sediment-property point shapefile and clipped GeoTIFF rasters.

### `step10_regions.py`

Takes a coarse polygon shapefile containing overlapping reservoir regions and resolves
it into a non-overlapping region dataset. It clips the regions to the reservoir outline,
removes overlaps, assigns uncovered gaps to the nearest region and calculates area fields.

The target projected CRS is used for area calculations instead of WGS84, whose degrees
cannot be interpreted directly as metres.

**Output:** `regions_clipped.shp`, with one region per feature and no overlaps.

#### Why the region shapefile is needed

The region shapefile divides a reservoir into meaningful analysis zones such as inlet,
main river or downstream parts. The regions are used for longitudinal-profile sectioning
and for aggregating bed-elevation or volume changes. Without the region division, results
could be interpolated or summed over the whole reservoir but could not be reported per
local area.

### `step11_prepare_for_longitudinal_plotting.py`

Creates longitudinal-profile points and line sections for each configured line shapefile.

For every line, the script:

1. Creates a buffer of the configured width around the line.
2. Retains points in the buffer.
3. Calculates along-line distance and perpendicular offset.
4. Divides the line into 5 m intervals.
5. Keeps only the closest point in each interval.

Two filtering stages are used deliberately. A line buffer removes distant points from
the selection, but is not itself enough to limit the final interval sampling. Conversely,
selecting the closest point for every 5 m interval could choose a point outside the intended
buffer if the buffer filtering happened only after interval selection.

The script also intersects each longitudinal line with the region polygons and exports
one line segment per region.

**Names such as `lengdesnitt_punkter1_Inlet` come from two separate identifiers:**

- `1` is the 1-based index of the longitudinal line shapefile in the sorted input list.
- `Inlet` is the name of the intersected region.

For example, `lengdesnitt_punkter1_Inlet.shp` contains points selected along the first
line and inside the `Inlet` region. `lengdesnitt_punkter2_Inlet.shp` uses the second line.
The region name is normalized for filenames by replacing spaces and path separators.

**Outputs:** buffered, distance-coded point shapefiles and line shapefiles split by region.

### `step12_exportAllPointsAsCSV.py`

Exports metadata for all valid points in the merged survey parquet file without
calculating Sv or other acoustic metrics. Invalid echo rows are excluded. The exported
fields include file name, longitude, latitude, water depth, bottom index and `pixM`.

**Output:** `all_points.csv`.

### `step13_CoupleDateAndDepthToGetWL_withouth_Sv.py`

Uses the all-point CSV to estimate bed elevation even for profiles that could not be used
for successful Sv calculations. It matches SL2 file names to reservoir water levels,
calculates `R.W.L` and `Bed elev`, and exports both CSV and point-shapefile versions.

This step is needed because steps 1--6 intentionally focus on Sv values and may filter
out invalid or unsuitable echo profiles. Step 13 retains those additional profiles where
the basic depth and location are usable, producing a more complete bed-elevation map.

**Outputs:** `echoData_all_without_Sv_with_WL.csv` and
`all_points_w_bed_elev.shp`.

### `step14_merge_points_w_and_without_Sv.py`

Merges:

- points with successful Sv-derived sediment properties and bed elevation, and
- points retained in step 13 without Sv-derived values.

Locations within 0.01 m are treated as duplicates. Numeric attributes are averaged within
each location group, and a point with an available `SvE1` value is preferred as the
representative feature.

**Output:** one merged point shapefile for the survey. It contains the best available
properties for each location while preserving points that could contribute only bed elevation.

## Optional volume and elevation workflows

### `optional_step15A_volumeChange.py`

Compares all SBES points with bed elevation against a reference elevation raster,
interpolates the difference with IDW over the reservoir, and calculates volume change
inside each region polygon.

**Inputs:** current SBES point shapefile, reference elevation raster and region shapefile.

**Outputs:** elevation-difference points, an interpolated difference surface and
region-level volume-change attributes.

The raster path and other project-specific inputs must be reviewed because this step may
contain hardcoded survey paths.

### `optional_step15B_1_elevationChangeSBES.py`

Compares bed elevation between two point surveys instead of comparing against a raster.
For each current-survey point, it creates a small buffer and calculates the median bed
elevation of comparison-survey points inside the buffer.

The elevation difference is:

```text
dZ = current bed elevation - median comparison-survey bed elevation
```

The output may contain substantially fewer points because only nearby points from both
surveys are retained.

**Inputs:** current and comparison Survey point shapefiles.

**Outputs:** matching points with `bed26`, `bed25_med` and `bed_diff` fields.

### `optional_step15B_2_volumeChangeAlt4.py`

Uses the bed-elevation difference points and region polygons to calculate volume change
per region. It calculates median 2025 and 2026 elevations and median difference,
determines the mean elevation, and uses a reservoir raster to estimate the area below
that elevation in each region.

The regional volume is the median elevation difference multiplied by the area at the mean
elevation.

**Outputs:** region shapefile with volume statistics and an Excel workbook containing
the regional totals and summary.
