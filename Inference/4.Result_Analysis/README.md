# Inference Result Analysis (`4.Result_Analysis`)

Parses all Step 3+4 inference outputs (`*_DmdAllocated_Featured_Predicted.h5` in `3.Featured_and_ForwardPast/`) into two Excel workbooks saved in this folder by default:

1. **`inference_results_per_grid.xlsx`** — One row per parsed grid (~85k rows, streamed via `openpyxl` write-only mode for speed and low memory).
2. **`inference_results_summary.xlsx`** — Multi-sheet summary workbook with:
   - `DSO_Summary`: Per-DSO + Bavaria total transformer overload counts, percentages, driver breakdown, and thermal persistence metrics.
   - `RegioStaR_Summary`: Breakdown by `regiostar_class`.
   - `Trafo_Size_Summary`: Breakdown by transformer capacity (`trafo_capacity_mva`).
   - `Incomplete_or_Missing`: Audit sheet listing any incomplete `.h5` files and any Step-1 grids missing from Step 3.

---

## Usage

### On LRZ Linux Cluster (recommended for all ~85.6k grids)
```bash
cd Inference/4.Result_Analysis

# Preview SLURM submission
./run_parse_results.sh ALL --dry-run

# Run full Bavaria parse (56 CPUs on cm4_tiny, ~2-4 min)
./run_parse_results.sh ALL

# Run for specific DSO(s)
./run_parse_results.sh SWM,RegB
```

### Direct Python CLI (local testing)
```bash
python3 parse_inference_results.py ALL \
    --input-dir ../3.From_Feature_generation_to_Forward_Pass/verification \
    --output-dir /tmp/test_result_analysis \
    --no-ref-check \
    --n-cpu 4
```

---

## Completeness Check Logic
Each `.h5` file in `--input-dir` is flagged `is_complete = True` only if all of the following pass:
1. Filename ends with `_DmdAllocated_Featured_Predicted.h5`.
2. All 5 expected HDF5 tables exist: `/surrogate_in/features_raw` (8760x19), `/surrogate_in/features_scaled` (8760x45), `/surrogate_out/demand_import` (8760x4), `/surrogate_out/summary` (>=1 row), and `/performance` (>=1 row).
3. No `NaN` or `Inf` values in feature or prediction tables, and `trafo_sn_mva > 0`.

Any failure is recorded in `completeness_notes` and listed on `Incomplete_or_Missing`. By default, the script also cross-checks against `1.Cheap_Ground_Truthed/` to list grids missing from `3.Featured_and_ForwardPast/`.

---

## Per-Grid Columns
- **ID & Completeness**: `grid_id`, `dso`, `plz`, `is_complete`, `completeness_notes`
- **Grid Info**: `regiostar_class`, `n_occupants`, `n_flats`, `n_cars`, `n_res_buildings`, `n_comm_buildings`, `n_mixed_buildings`, `n_hp_buildings`
- **Transformer & Baseline**: `trafo_capacity_mva`, `pre_peak_p_mw`
- **Import (`p_mw >= 0`, using `s_mva`)**: `import_peak_load_mva`, `import_max_loading_pct`, `import_ts_gt_80pct`, `import_ts_gt_100pct`, `import_ts_gt_110pct`
- **Feed-in (`p_mw < 0`, using `s_mva`)**: `feedin_peak_load_mva`, `feedin_max_loading_pct`, `feedin_ts_gt_80pct`, `feedin_ts_gt_100pct`, `feedin_ts_gt_110pct`
- **Overall & Thermal Stress**: `max_loading_pct`, `p99_loading_pct`, `max_consecutive_hours_gt_100pct`, `overload_driver` (`none` / `import` / `feed_in` / `both`)
