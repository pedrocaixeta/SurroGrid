# Step 1.5: Assign Buildings to District Heating (DH) vs. Heat Pump (HP)

This folder implements the 3-Loop building heat-source assignment algorithm (`DH` vs. `HP`) per Distribution System Operator (DSO) to align SurroGrid's building heat sources with the 2045 German *Netzausbauplan* (NAP) / *Regionalszenario Bayern* assumptions.

Because of disk quota constraints on LRZ DSS, this step does **not** duplicate the `.h5` grid files. Instead, it reads the Step 1 `*_DmdAllocated.h5` files in parallel and writes one compact building assignment table per DSO.

---

## Files in This Folder

- `assign_dh_hp.py` — Multi-CPU Python orchestrator that extracts all building metrics from `*_DmdAllocated.h5`, projects coordinates (`WGS84 -> EPSG:3035`), matches Zensus 2022 `100m` and `1km` cells, executes Loops 1–3, and saves the per-DSO building tables.
- `run_assign_dh_hp.sh` — Self-submitting SLURM launcher script for the LRZ Linux Cluster (`cm4_tiny`, `cm4_inter`, or `serial_long`).
- `Gebaeude_mit_Wohnraum_nach_Energietraeger_der_Heizung.zip` — Official Zensus 2022 heating energy carrier archive containing the `100m` and `1km` CSVs (`assign_dh_hp.py` reads the `.csv` files directly if unzipped, or streams directly from this `.zip` archive if the unzipped `.csv` files are not present).
- `Datensatzbeschreibung_Gebaeude_nach_Energietraeger_der_Heizung.xlsx` — Zensus 2022 dataset documentation.
- `ALL_buildings_FLH_infere_installed_Capacity.xlsx` — Reference workbook from which the piecewise HP+HR capacity inference formula was derived.
- `Grids_for_testing/` — Sample `*_DmdAllocated.h5` grids for local testing.

---

## Algorithm Summary

1. **Initialization & MV Filtering:**
   - Active LV buildings (`in_service == True` and `total_heat_demand_kwh > 0`) are initialized to `"HP"`.
   - Disconnected MV buildings (`in_service == False` or `total_heat_demand_kwh <= 0`) are labeled `"MV building"` and excluded from Loops 1–3.
2. **Suitability Score (`S_i`):**
   ```text
   S_i = w1 * (d_min / d_i)
       + w2 * min(1.0, Q_i / Q_p95)
       + w3 * min(1.0, q_spec_i / q_spec_p95)
   ```
   with `w1 = 0.65`, `w2 = 0.25`, `w3 = 0.10`, `d_i = max(min_dist_m, dist_to_nearest_DH_building_in_area)` (`--min-dist-m`, default `20.0 m`), `d_min = min(d_i across active candidates in area)`, and 95th-percentile normalization (`--norm-percentile 95`, capped at `1.0`) so extreme outliers do not crush Terms 2 & 3 toward `0`. When seeding an area with `0` existing DH buildings, the distance term (`w1 * ...`) is `0`.
3. **Loop 1 (`100m x 100m` Zensus 2022 Rasters with `Fernwaerme > 0`):**
   - Considers active LV residential buildings (`residential_floor_area >= 0.7 * floors * area`).
   - Iterates through candidates in descending `S_i` order, sampling DH connection with `90%` probability (`--imperfection-prob 0.90`).
   - `10%` rejections are permanently marked `"Processed and rejected in Loop 1"` (keeping their HP); `90%` successes are marked `"Connected to DH in Loop 1"`.
4. **Loop 2 (`1km x 1km` Zensus 2022 Rasters with `Fernwaerme > synthetic_connections`):**
   - Counts buildings already connected in Loop 1 inside each `1km` cell and connects remaining `"HP"` residential buildings (`residential_floor_area >= 0.7 * floors * area`) via `S_i` and `90%` sampling (`"Connected to DH in Loop 2"` / `"Processed and rejected in Loop 2"`).
5. **Loop 3 (DSO-Wide 2045 Installed HP+HR Capacity Target):**
   - Infers per-building installed HP+HR capacity (kW) and multiplies by the operation factor (`x 1.53`).
   - Sums adjusted HP+HR capacity across all active LV buildings not connected to DH (`"HP"` plus buildings rejected in Loops 1–3).
   - Considers all remaining `"HP"` active LV buildings (both residential and non-residential) across the DSO.
   - While total DSO inferred HP+HR capacity exceeds the 2045 DSO target (MW), connects batches of up to `x = 10` (`--loop3-batch-size 10`) highest-`S_i` buildings with `90%` sampling (`"Connected to DH in Loop 3"` / `"Processed and rejected in Loop 3"`) and incrementally updates nearest-DH distances.

### 2045 DSO Target Capacities (HP + HR, MW)

| DSO Code | DSO Name | 2045 Target (MW) | Number of Grids |
| :--- | :--- | ---: | ---: |
| `SWU` | Stadtwerke Ulm/Neu-Ulm Netze | 122 | 356 |
| `MFrak` | Mainfranken Netze | 442 | 841 |
| `RegB` | Regensburg Netz | 244 | 858 |
| `SWA` | swa Netze | 132 | 880 |
| `AllgN` | AllgäuNetz | 162 | 1,651 |
| `SWM` | SWM Infrastruktur | 1,180 | 4,230 |
| `Nrgie` | N-ERGIE Netz | 1,150 | 6,446 |
| `LEW` | LEW Verteilnetz | 3,014 | 7,011 |
| `nVNB` | Nachgelagerte VNB | 3,402 | 24,469 |
| `ByWrk` | Bayernwerk Netz | 5,098 | 38,871 |

---

## How to Run on the LRZ Linux Cluster (HPC)

Run the self-submitting launcher directly from the login node (do **not** prefix with `sbatch`). It automatically submits a SLURM job that activates the `inference` conda environment and runs `assign_dh_hp.py` on the compute node:

```bash
cd Inference/2.Assing_building_to_DHxHP
./run_assign_dh_hp.sh ALL --dry-run
./run_assign_dh_hp.sh ALL
./run_assign_dh_hp.sh SWM
```

### Additional Useful Commands

```bash
# Run a comma-separated group of DSOs (default output format is .xlsx):
./run_assign_dh_hp.sh SWU,MFrak,RegB,SWA,AllgN

# Use the interactive partition (inter / cm4_inter, 56 CPUs) or serial_long (8 CPUs):
./run_assign_dh_hp.sh SWM --preset cm4_inter
./run_assign_dh_hp.sh SWU --preset serial_long

# Also output CSV alongside Excel (.xlsx):
./run_assign_dh_hp.sh SWM --format xlsx,csv

# Run locally / interactively without SLURM (e.g. on Grids_for_testing):
python3 assign_dh_hp.py ALL --input-dir Grids_for_testing --output-dir Grids_for_testing/test_output --n-cpu 4

# Re-run Loops 1-3 locally from already-downloaded DSO Excel/CSV/H5 tables in results/:
python3 assign_dh_hp.py SWM --from-table results --output-dir results
```

---

## Output Files & Columns

Written to `OUTPUT_DIR` (default `/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/Step_by_Step/2.DH_assigned`):
- `<DSO>_buildings_DH_HP_assignment.xlsx` (default; or `.csv` / `.csv.gz` / `.h5` if specified via `--format`)
- `<DSO>_DH_HP_summary.xlsx` (two-column vertical summary table `Metric | Value` with building counts, DH share %, and initial/target/final HP+HR MW capacities)
- `ALL_DSOs_DH_HP_summary.xlsx` (combined vertical summary table with `Metric` rows and one column per DSO when running multiple DSOs)

### Key Columns in `<DSO>_buildings_DH_HP_assignment`:
- **Grid & Building Info:** `dso_short`, `grid_index`, `grid_filename`, `plz`, `regio7`, `bus`, `vertice_id`, `type`, `use`, `constructi`, `retrofit`, `heating_type`, `houses_per_building`, `occupants`, `area`, `floors`, `total_area`, `residential_floor_area`, `nonresidential_floor_area`, `is_residential_70pct`, `in_service`
- **Coordinates & Zensus Rasters:** `lat`, `lon`, `x_3035`, `y_3035`, `gitter_id_100m`, `gitter_id_1km`
- **Heat Demand & Inferred HP+HR Capacity:** `total_heat_demand_kwh`, `Nutzwärmenergie/(Fläche*floors)`, `peak_space_heat_load_kw`, `total_space_heat_energy_kwh`, `peak_water_heat_load_kw`, `total_water_heat_energy_kwh`, `peak_total_heat_load_kw`, `peak_heat_elec_equiv_kw`, `total_heat_elec_equiv_kwh`, `inferred_hp_hr_cap_kw`, `inferred_hp_hr_cap_adj_kw`
- **Heat Source Assignment (`heat_source_assignment`):**
  - `HP`
  - `Processed and rejected in Loop 1`
  - `Processed and rejected in Loop 2`
  - `Processed and rejected in Loop 3`
  - `Connected to DH in Loop 1`
  - `Connected to DH in Loop 2`
  - `Connected to DH in Loop 3`
  - `MV building`
