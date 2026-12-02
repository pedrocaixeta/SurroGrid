# Combined Step 3 + Step 4: NAP Feature Generation -> Transformer Forward Pass

Runs feature extraction, preprocessing (VMD + scaling), and the Transformer forward pass in **one run** per grid/DSO and writes a **compact standalone `.h5` file** (without duplicating the ~120 MB Step 1 files or saving the unused `/surrogate_in/features_vmd` table) into:
`/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/Step_by_Step/3.Featured_and_ForwardPast/`

## Implemented NAP 2045 Adaptations
1. **PV (`PV_prod_expected`):**
   - Excludes disconnected MV buildings (`in_service == False` in `/raw_data/net`).
   - Caps installed peak capacity (`cap-up` in kWp) by DSO via `PV_CAP_FRACTION_BY_DSO` in `pipeline_config.py` (update after running `_Define_PV_installed_capacity_CAP`).
   - Applies a **90% imperfection probability** (`PV_IMPERFECTION_PROB = 0.90`, default per building, deterministic seed per grid) with a **Pass-2 fallback** over skipped roofs so every grid hits its exact target capacity.
2. **District Heating vs. Heat Pumps (`heat_space`, `heat_water`, `cop_avg`):**
   - Loads each DSO's Step 2 assignment table (`2.DH_assigned/<DSO>_buildings_DH_HP_assignment.*`) once per DSO.
   - Sums space heat, water heat, and heat-weighted COP **only across active HP buildings** (excluding DH-connected and MV buildings).
3. **Legacy Verification Tables:**
   - Original SurroGrid raw & scaled features are stored strictly under `/surrogate_in/legacy/features_raw` and `/surrogate_in/legacy/features_scaled` and are **never** fed to the Transformer model. Disable via `--no-legacy` (or `SAVE_LEGACY_FEATURES = False`) once verified.

## Output HDF5 Keys (`<stem>_Featured_Predicted.h5`)
- `/surrogate_in/features_raw` (8760 x 19, float32 — NAP-adapted)
- `/surrogate_in/features_scaled` (8760 x 45, float32 — NAP-adapted, fed to Forward Pass)
- `/surrogate_in/legacy/features_raw` (optional — original SurroGrid baseline)
- `/surrogate_in/legacy/features_scaled` (optional — original SurroGrid baseline)
- `/surrogate_out/demand_import` (8760 x 4 — hourly `p_mw`, `q_mvar`, `s_mva`, `loading_pct`)
- `/surrogate_out/summary` (1 row — transformer peak loading + PV/DH diagnostics)
- `/performance` (runtime/CPU/RAM/SLURM metrics)

## Usage

### On LRZ Linux Cluster
```bash
cd Inference/3.From_Feature_generation_to_Forward_Pass
./run_feature_to_forward_pass.sh SWM --dry-run
./run_feature_to_forward_pass.sh SWM
./run_feature_to_forward_pass.sh ALL --no-legacy
```

#### Adapting Cluster, Partition, and Walltime on the Fly
You can switch presets or override SLURM flags directly on the command line (no need to edit the script):

| `--preset` | Cluster | Partition | QoS | Default CPUs | Default RAM | Notes |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| `cm4_tiny` *(default)* | `cm4` | `cm4_tiny` | `cm4_tiny` | 56 | full node | Fast for large DSOs (exclusive node) |
| `cm4_inter` | `inter` | `cm4_inter` | *(none)* | 56 | full node | Interactive cluster, max 8 h |
| `serial_std` | `serial` | `serial_std` | *(none)* | 8 | `32G` | Shared nodes — often starts immediately for small DSOs (max 24 h) |
| `serial_long` | `serial` | `serial_long` | `cm4_serial_long` | 8 | `32G` | Shared nodes, up to 7 days |

Useful CLI overrides (default walltime is `0-12:00:00`):
- `--time D-HH:MM:SS` or `--walltime D-HH:MM:SS` (also supports `--time=...`)
- `--preset NAME` (`cm4_tiny`, `cm4_inter`, `serial_std`, `serial_long`)
- `--cluster NAME`, `--partition NAME`, `--qos NAME` (manual overrides; pass `--qos ""` for none)
- `--cpus N`, `--mem SIZE` (e.g. `--cpus 16 --mem 48G`)
- `--no-legacy`, `--overwrite`, `--limit N`, `--dry-run`

Examples:
```bash
# Check idle CPU cores on shared serial nodes right now:
sinfo -M serial -o "%P %C %m"

# Small DSOs on shared serial_std with short walltime (fast queue start):
./run_feature_to_forward_pass.sh RegB --preset serial_std --time 0-01:00:00
./run_feature_to_forward_pass.sh SWU  --preset serial_std --time 0-00:30:00

# Short walltime on cm4_tiny for faster SLURM backfill (~2-4 min runtime for RegB):
./run_feature_to_forward_pass.sh RegB --preset cm4_tiny --time 0-00:30:00

# Manual cluster/partition override:
./run_feature_to_forward_pass.sh SWM --cluster cm4 --partition cm4_std --qos "" --cpus 56 --time 0-02:00:00
```

### Local Test Run (WSL — uses `training` env which has PyTorch + vmdpy + tables)
```bash
PYTHONDONTWRITEBYTECODE=1 /home/pedro/miniconda3/envs/training/bin/python main.py ALL \
  --input-dir ../2.Assing_building_to_DHxHP/Grids_for_testing \
  --dh-dir ../2.Assing_building_to_DHxHP/Grids_for_testing/test_output_p95 \
  --output-dir /tmp/test_step34 \
  --n-cpu 2
```
