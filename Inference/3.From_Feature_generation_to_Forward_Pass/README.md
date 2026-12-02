# Combined Step 3 + Step 4: NAP Feature Generation -> Transformer Forward Pass

Runs feature extraction, preprocessing (VMD + scaling), and the Transformer forward pass in **one run** per grid/DSO and writes a **compact standalone `.h5` file** (without duplicating the ~120 MB Step 1 files or saving the unused `/surrogate_in/features_vmd` table).

## Output Directories
- **Default (without legacy tables):**
  `/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/Step_by_Step/3.Featured_and_ForwardPast/`
- **With legacy verification tables (`--with-legacy`):**
  `/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/Step_by_Step/3.Featured_and_ForwardPast/Test_withLegacyFeatures_finalPVcap/`
  *(Routed automatically whenever `--with-legacy` is passed, unless `--output-dir` is explicitly overridden.)*

## Implemented NAP 2045 Adaptations
1. **PV (`PV_prod_expected`):**
   - Excludes disconnected MV buildings (`in_service == False` in `/raw_data/net`).
   - Caps installed peak capacity (`cap-up` in kWp) by DSO via `PV_CAP_FRACTION_BY_DSO` in `pipeline_config.py` (derived in `_Define_PV_installed_capacity_CAP`).
   - Applies a **90% imperfection probability** (`PV_IMPERFECTION_PROB = 0.90`, default per building, deterministic seed per grid) with a **Pass-2 fallback** over skipped roofs so every grid hits its exact target capacity.
2. **District Heating vs. Heat Pumps (`heat_space`, `heat_water`, `cop_avg`):**
   - Loads each DSO's Step 2 assignment table (`2.DH_assigned/<DSO>_buildings_DH_HP_assignment.*`) once per DSO.
   - Sums space heat, water heat, and heat-weighted COP **only across active HP buildings** (excluding DH-connected and MV buildings).
3. **Legacy Verification Tables (Opt-In):**
   - **Disabled by default** (`SAVE_LEGACY_FEATURES = False`) to save ~47% disk space and skip redundant VMD decompositions.
   - Pass `--with-legacy` to also generate original SurroGrid raw & scaled features under `/surrogate_in/legacy/features_raw` and `/surrogate_in/legacy/features_scaled` (never fed to the Transformer model).

## Output HDF5 Keys (`<stem>_Featured_Predicted.h5`)
- `/surrogate_in/features_raw` (8760 x 19, float32 — NAP-adapted)
- `/surrogate_in/features_scaled` (8760 x 45, float32 — NAP-adapted, fed to Forward Pass)
- `/surrogate_in/legacy/features_raw` *(only with `--with-legacy` — original SurroGrid baseline)*
- `/surrogate_in/legacy/features_scaled` *(only with `--with-legacy` — original SurroGrid baseline)*
- `/surrogate_out/demand_import` (8760 x 4 — hourly `p_mw`, `q_mvar`, `s_mva`, `loading_pct`)
- `/surrogate_out/summary` (1 row — transformer peak loading + PV/DH diagnostics)
- `/performance` (runtime/CPU/RAM/SLURM metrics)

## Usage

### On LRZ Linux Cluster
```bash
cd Inference/3.From_Feature_generation_to_Forward_Pass

# Preview resolved walltime, output dir, and sbatch command without submitting:
./run_feature_to_forward_pass.sh RegB --dry-run

# Production run (default: WITHOUT legacy tables -> 3.Featured_and_ForwardPast/):
./run_feature_to_forward_pass.sh RegB
./run_feature_to_forward_pass.sh SWM
./run_feature_to_forward_pass.sh ALL

# Verification run WITH legacy tables (-> Test_withLegacyFeatures_finalPVcap/):
./run_feature_to_forward_pass.sh RegB --with-legacy
```

### Selecting Specific Grids or Random Samples (Spot-Checks / Verification)
```bash
# Run 5 randomly selected grids of a DSO (default count = 5):
./run_feature_to_forward_pass.sh SWM --random-grids

# Run N randomly selected grids (e.g. 10) with legacy tables for verification:
./run_feature_to_forward_pass.sh RegB --random-grids 10 --with-legacy

# Reproducible random sample using an explicit seed:
./run_feature_to_forward_pass.sh SWM --random-grids 5 --random-seed 42 --with-legacy

# Run specific grid IDs (comma- or space-separated; DSO argument is optional):
./run_feature_to_forward_pass.sh --grid-ids 58270,58273,58306,58326,58336 --with-legacy
./run_feature_to_forward_pass.sh RegB --grid-ids 58270 58273 58306 --with-legacy
```
*(The exact selected grid IDs — and RNG seed when using `--random-grids` — are printed in the job log header.)*

### Auto-Scaled Walltime & Cluster Presets
Walltime is **automatically computed** by `run_feature_to_forward_pass.sh` from the measured Regensburg Netz benchmark (**RegB: 858 grids = 13 min on 8 CPUs with legacy tables**, ~7.3 CPU-s/grid; ~30–40% faster without legacy tables), scaled by DSO grid count, selection flags (`--random-grids`, `--grid-ids`, `--limit`), legacy mode, and allocated CPUs with a ~2x safety margin plus startup/DH-table overhead.

| Target | Grids | `cm4_tiny` (56 CPUs) Auto Walltime (no-legacy / with-legacy) | `serial_std` / `serial_long` (8 CPUs) Auto Walltime (no-legacy / with-legacy) |
| :--- | ---: | :---: | :---: |
| 5 random / `--grid-ids` | 5 | `0-00:15:00` / `0-00:15:00` | `0-00:15:00` / `0-00:15:00` |
| `SWU` | 356 | `0-00:15:00` / `0-00:15:00` | `0-00:20:00` / `0-00:25:00` |
| `MFrak` | 841 | `0-00:15:00` / `0-00:15:00` | `0-00:30:00` / `0-00:40:00` |
| `RegB` | 858 | `0-00:15:00` / `0-00:15:00` | `0-00:30:00` / `0-00:40:00` |
| `SWA` | 880 | `0-00:15:00` / `0-00:15:00` | `0-00:35:00` / `0-00:40:00` |
| `AllgN` | 1,651 | `0-00:20:00` / `0-00:20:00` | `0-00:50:00` / `0-01:15:00` |
| `SWM` | 4,230 | `0-00:25:00` / `0-00:30:00` | `0-02:00:00` / `0-02:30:00` |
| `Nrgie` | 6,446 | `0-00:35:00` / `0-00:40:00` | `0-02:45:00` / `0-03:45:00` |
| `LEW` | 7,011 | `0-00:35:00` / `0-00:45:00` | `0-03:00:00` / `0-04:00:00` |
| `nVNB` | 24,469 | `0-01:45:00` / `0-02:00:00` | `0-09:45:00` / `0-13:00:00` |
| `ByWrk` | 38,870 | `0-02:30:00` / `0-03:15:00` | `0-15:15:00` / `0-20:30:00` |
| `ALL` | 85,612 | `0-05:00:00` / `0-06:45:00` | `1-09:00:00` / `1-21:00:00` *(use `serial_long`)* |

#### Available Presets (`--preset`)

| `--preset` | Cluster | Partition | QoS | Default CPUs | Default RAM | Max Walltime | Notes |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| `cm4_tiny` *(default)* | `cm4` | `cm4_tiny` | `cm4_tiny` | 56 | full node | 48 h | Fast for medium/large DSOs & `ALL` (exclusive node) |
| `cm4_inter` | `inter` | `cm4_inter` | *(none)* | 56 | full node | 8 h | Interactive cluster |
| `serial_std` | `serial` | `serial_std` | *(none)* | 8 | `32G` | 24 h | Shared nodes — starts fast for small DSOs and 5-grid tests |
| `serial_long` | `serial` | `serial_long` | `cm4_serial_long` | 8 | `32G` | 7 d | Shared nodes, long jobs |

#### All CLI Overrides
- `--with-legacy` / `--no-legacy` (default: no legacy)
- `--random-grids [N]` (default `N=5` when omitted), `--random-seed INT`
- `--grid-ids ID1,ID2,...` (or `--grid-id`, accepts comma- or space-separated IDs)
- `--limit N`, `--overwrite`, `--dry-run`
- `--time D-HH:MM:SS` or `--walltime D-HH:MM:SS` (overrides auto-scaled walltime; both space and `=` forms supported)
- `--preset NAME` (`cm4_tiny`, `cm4_inter`, `serial_std`, `serial_long`)
- `--cluster NAME`, `--partition NAME`, `--qos NAME` (pass `--qos ""` for none)
- `--cpus N`, `--mem SIZE`, `--input-dir PATH`, `--dh-dir PATH`, `--output-dir PATH`

Examples:
```bash
# Check idle CPU cores on shared serial nodes right now:
sinfo -M serial -o "%P %C %m"

# Quick 5-grid verification test with legacy tables on shared serial_std (auto walltime = 15 min):
./run_feature_to_forward_pass.sh SWM --random-grids --with-legacy --preset serial_std

# Small DSOs on shared serial_std (auto walltime: RegB = 30 min, SWU = 20 min):
./run_feature_to_forward_pass.sh RegB --preset serial_std
./run_feature_to_forward_pass.sh SWU  --preset serial_std

# Large DSOs on cm4_tiny (auto walltime: ByWrk = 2h30m, ALL = 5h00m):
./run_feature_to_forward_pass.sh ByWrk --preset cm4_tiny
./run_feature_to_forward_pass.sh ALL   --preset cm4_tiny

# Manual walltime or cluster/partition override:
./run_feature_to_forward_pass.sh SWM --cluster cm4 --partition cm4_std --qos "" --cpus 56 --time 0-01:00:00
```

### Local Test Run (WSL — uses `training` env which has PyTorch + vmdpy + tables)
```bash
# Default (no legacy tables):
PYTHONDONTWRITEBYTECODE=1 /home/pedro/miniconda3/envs/training/bin/python main.py ALL \
  --input-dir ../2.Assing_building_to_DHxHP/Grids_for_testing \
  --dh-dir ../2.Assing_building_to_DHxHP/Grids_for_testing/test_output_p95 \
  --output-dir /tmp/test_step34 \
  --n-cpu 2

# 2 random grids from ByWrk with legacy tables:
PYTHONDONTWRITEBYTECODE=1 /home/pedro/miniconda3/envs/training/bin/python main.py ByWrk \
  --random-grids 2 --random-seed 42 --with-legacy \
  --input-dir ../2.Assing_building_to_DHxHP/Grids_for_testing \
  --dh-dir ../2.Assing_building_to_DHxHP/Grids_for_testing/test_output_p95 \
  --output-dir /tmp/test_step34_leg \
  --n-cpu 2

# Specific grid IDs:
PYTHONDONTWRITEBYTECODE=1 /home/pedro/miniconda3/envs/training/bin/python main.py \
  --grid-ids 01431,31356 \
  --input-dir ../2.Assing_building_to_DHxHP/Grids_for_testing \
  --dh-dir ../2.Assing_building_to_DHxHP/Grids_for_testing/test_output_p95 \
  --output-dir /tmp/test_step34_ids \
  --n-cpu 2
```
