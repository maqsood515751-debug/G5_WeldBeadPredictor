# Data dictionary

**Source of all data:** R. Thompson Martinez, G. Alvarez Bestard and S. C. Absi Alfaro, "Two gas metal arc welding process dataset of arc parameters and input parameters," *Data in Brief*, 35, 106790, 2021. Dataset: https://doi.org/10.17632/2nyjpb89bf.1 (CC BY 4.0).

No data from any other source is used. Raw files are never edited; every cleaned file is written by `notebooks/analysis.ipynb`.

## data/raw/ (original files, unchanged)

| File | Contents |
|---|---|
| `aws_a5_1_all.csv` | Experiment 1, as downloaded from Mendeley Data |
| `aws_a5_2_all.csv` | Experiment 2, as downloaded from Mendeley Data |
| `G5_dataset.csv` | (optional) The instructor's copy, used instead of the two files above if present |

Both raw files are identical to the Mendeley originals (SHA-256: `4b8a098f…69df7b` and `791b5e5f…f24f6a45`, as published on Mendeley Data). Experiment 1 has 1,006 rows; experiment 2 has 1,164 rows (2,170 in total).

| Raw column (Mendeley file) | Name in the article | Meaning | Unit | Type |
|---|---|---|---|---|
| `num` | – | Row number inside the file | – | int |
| `cputime_dif` | – | Processing time per frame | s | float |
| `image` | – | Camera frame number | – | int |
| `time` | – | Time since the start of the experiment | s | float |
| `velocity` | wirev | Wire feed speed (takes the place of welding current) | m/min | float |
| `weld_velocity` | weldv | Travel (welding) speed | mm/s | float |
| `tension` | voltage | Arc voltage ("tensão" = voltage) | V | float |
| `wire_l` | wirel | Unmelted wire length (stick-out) | mm | float |
| `volume` | volume | Molten volume | mm³ | float |
| `depth` | depth | Penetration depth, stored as a **negative** number (below the plate surface) | mm | float |
| `high` | height | Bead reinforcement height | mm | float |
| `width` | width | Bead width | mm | float |

## data/clean/welds.csv (one row per observation)

| Column | Meaning | Unit | Type | Source |
|---|---|---|---|---|
| `experiment` | Experiment the row comes from (1 or 2) | – | int | raw file name |
| `time_index` | Recording order inside the experiment (0, 1, 2, …) | – | int | row order of the raw file |
| `wire_feed_m_min` | Wire feed speed (model input) | m/min | float | raw `velocity` |
| `speed_mm_s` | Travel speed (model input) | mm/s | float | raw `weld_velocity` |
| `voltage_v` | Arc voltage (model input) | V | float | raw `tension` |
| `width_mm` | Bead width (model output) | mm | float | raw `width` |
| `height_mm` | Bead height (model output) | mm | float | raw `high` |
| `depth_mm` | Penetration depth as a positive number (model output) | mm | float | raw `depth` × (−1) |
| `unmelted_wire_mm` | Unmelted wire length (not used by the model) | mm | float | raw `wire_l` |
| `volume_mm3` | Molten volume (not used by the model) | mm³ | float | raw `volume` |
| `time_s` | Time since the start of the experiment | s | float | raw `time` |
| `source` | Citation of the dataset | – | text | – |

Cleaning (see `cleaning_log.csv`): depth is converted from negative to positive; no values are filled in; 15 rows with a zero width, height or depth (no measurable bead) are removed, leaving **2,155 rows**.

## Other files in data/clean/

| File | Columns | Meaning |
|---|---|---|
| `cleaning_log.csv` | step, rows | Rows before and after each cleaning step |
| `summary_statistics.csv` | statistics per experiment | count, mean, std, min, quartiles, max |
| `correlation_matrix.csv` | inputs × outputs | Pearson correlation coefficients (–) |
| `welding_conditions.csv` | experiment, wire_feed_m_min, speed_mm_s, voltage_v, n_rows, width_mean_mm, height_mean_mm, depth_mean_mm | The 13 distinct parameter combinations and the mean bead geometry at each |
| `training_range.csv` | input, min, max, unit | Range of each input in the training data; used for the app's out-of-range warning |
| `model_results.csv` | target, model, split_method, r2_test, mae_test_mm, physics_check_speed, physics_check_wfs | Test performance per model and split method (pooled over folds, then per fold); R² (–), MAE (mm), physics check PASS/FAIL |
| `model_results_per_fold.csv` | target, model, split_method, n_train, n_test, r2_test, mae_test_mm | Score of every single fold |
| `feature_importance.csv` | target, input, importance | Random Forest impurity-based importance (–, sums to 1 per target) |
| `linear_coefficients.csv` | target, wire_feed_m_min, speed_mm_s, voltage_v, intercept | Linear model coefficients (mm per unit of input) |
| `physics_checks.csv` | target, model, input, expected, change_over_range_mm, share_of_steps_in_expected_direction, result | Whether predictions follow welding physics |

## app/

| File | Meaning |
|---|---|
| `model_<target>_<linear|rf>.joblib` | Final models, trained on all clean data |
| `model_meta.json` | Inputs, training ranges, parameter levels, expected MAE and R² per model (blocked split, used for the uncertainty range) and experiment-split scores |
| `example_upload.csv` | Upload template for the batch check: `wirev, weldv, voltage, depth, height, width` (real rows from the dataset) |
