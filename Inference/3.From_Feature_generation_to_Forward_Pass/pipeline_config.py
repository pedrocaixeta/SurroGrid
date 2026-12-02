"""Top-level configuration for Inference/3.From_Feature_generation_to_Forward_Pass.

Combines Feature Generation + Preprocessing + Transformer Forward Pass into a
single compact run per grid (or per DSO batch) without duplicating the large
upstream Step 1 (*_DmdAllocated.h5) files.

Key scenario adaptations (NAP 2045 Basisszenario):
1. PV generation (`PV_prod_expected`):
   - Excludes disconnected MV buildings (`in_service == False` in `/raw_data/net`).
   - Caps by installed peak capacity (`cap-up` in kWp) using per-DSO cap fractions
     (`PV_CAP_FRACTION_BY_DSO`) instead of 67.66% annual energy.
   - Applies 90% imperfection probability (`PV_IMPERFECTION_PROB = 0.90`) during
     greedy roof selection with a deterministic per-grid RNG seed and a Pass-2
     fallback over skipped roofs so every grid hits its exact target capacity.
2. Heat pump vs. District Heating (`heat_space`, `heat_water`, `cop_avg`):
   - Reads per-DSO building assignment tables from `DH_ASSIGNMENT_DIR`
     (`2.DH_assigned/`) and sums space/water heat demand (and heat-weighted COP)
     ONLY across active HP buildings (excluding DH-connected and MV buildings).
3. Compact HDF5 storage (no `/surrogate_in/features_vmd`):
   - Saves new NAP features (`/surrogate_in/features_raw`, `/surrogate_in/features_scaled`),
     Forward Pass predictions computed ONLY from the new NAP features
     (`/surrogate_out/demand_import`, `/surrogate_out/summary`), `/performance`,
     and optionally legacy baseline features under `/surrogate_in/legacy/*` for
     verification/testing only.
"""

from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- #
# ----------------------------- Data Paths ---------------------------------- #
# --------------------------------------------------------------------------- #
# Input folder containing *_DmdAllocated.h5 files from Step 1 (1.Cheap_Ground_Truth)
DATA_GRID_DIR = (
    "/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/"
    "Step_by_Step/1.Cheap_Ground_Truthed/"
)

# Input folder containing per-DSO <DSO>_buildings_DH_HP_assignment.{xlsx,csv,...} from Step 2
DH_ASSIGNMENT_DIR = (
    "/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/"
    "Step_by_Step/2.DH_assigned/"
)

# Output folder where compact *_Featured_Predicted.h5 files are saved (default: without legacy tables)
STORAGE_DIR = (
    "/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/"
    "Step_by_Step/3.Featured_and_ForwardPast/"
)

# Output folder used automatically when running WITH legacy feature tables (`--with-legacy`),
# unless overridden explicitly via `--output-dir`.
STORAGE_DIR_WITH_LEGACY = (
    "/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/"
    "Step_by_Step/3.Featured_and_ForwardPast/Test_withLegacyFeatures_finalPVcap/"
)

# Default number of randomly selected grids per DSO when `--random-grids` is used without a count
DEFAULT_RANDOM_GRIDS = 5

# Input suffix to strip/match and output suffix for newly created compact .h5 files
INPUT_SUFFIX = "_DmdAllocated.h5"
OUTPUT_SUFFIX = "_Featured_Predicted"

# Trained Transformer surrogate checkpoint and matching frozen training scalers
MODEL_PATH = str(PIPELINE_DIR / "Forward_Pass" / "baseline_mae_maex_HPOfromOct15th.pt")
SCALER_PATH = str(
    PIPELINE_DIR / "Forward_Pass" / "scalers_baseline_mae_maex_HPOfromOct15th.json"
)

# --------------------------------------------------------------------------- #
# ----------------------- NAP PV Adaptation Settings ------------------------ #
# --------------------------------------------------------------------------- #
# Legacy (original SurroGrid) annual PV energy fraction — used ONLY for /surrogate_in/legacy/*
PV_LEGACY_ENERGY_FRACTION = 0.6766

# Default placeholder cap fraction of max installable LV rooftop kWp (65% Regionalszenario benchmark)
PV_CAP_FRACTION_DEFAULT = 0.65

# Hardcoded per-DSO installed capacity cap fractions (target_LV_MWp / max_installable_LV_MWp),
# derived in `_Define_PV_installed_capacity_CAP/DSO_max_installable_PV_capacity.xlsx`
# (sheet `Estimate PV installation cap`, including NS + UW MS/NS LV share).
PV_CAP_FRACTION_BY_DSO = {
    "AllgN": 0.4340,
    "ByWrk": 0.5352,
    "LEW": 0.6169,
    "MFrak": 0.4243,
    "Nrgie": 0.7517,
    "RegB": 0.3702,
    "SWU": 0.3792,
    "SWA": 0.3784,
    "SWM": 0.1997,
    "nVNB": 0.4452,
}

# Imperfection probability during greedy roof selection (0.90 = 90% acceptance in Pass 1)
PV_IMPERFECTION_PROB = 0.90

# Granularity of the 90% imperfection coin flip:
#   "building"     -> realistic default: each building (Site) opts in/out as a whole in Pass 1
#   "roof_section" -> each individual roof section flips independently in Pass 1
PV_IMPERFECTION_LEVEL = "building"

# Base random seed combined deterministically with each grid's ID for reproducible PV sampling
PV_RNG_BASE_SEED = 42

# --------------------------------------------------------------------------- #
# --------------------- DH vs. HP Assignment Settings ----------------------- #
# --------------------------------------------------------------------------- #
# Exact assignment strings produced by Inference/2.Assing_building_to_DHxHP/assign_dh_hp.py
HP_ACTIVE_STATUSES = {
    "HP",
    "Processed and rejected in Loop 1",
    "Processed and rejected in Loop 2",
    "Processed and rejected in Loop 3",
}

DH_CONNECTED_STATUSES = {
    "Connected to DH in Loop 1",
    "Connected to DH in Loop 2",
    "Connected to DH in Loop 3",
}

MV_STATUS = "MV building"

# --------------------------------------------------------------------------- #
# ------------- Surrogate Feature & Preprocessing Settings ------------------ #
# --------------------------------------------------------------------------- #
N_HOURS = 8760

# Exact 19 base features in the order expected by baseline_mae_maex_HPOfromOct15th.pt
X_BASE_COLS = [
    # Cheap Ground Truth (5 hourly series)
    "demand_net_active_pre",
    "heat_water",
    "heat_space",
    "cop_avg",
    "PV_prod_expected",
    # Mobility Proxies (2 scalars)
    "regiostar7",
    "n_cars",
    # Power Flow Proxies (2 scalars)
    "n_lines",
    "tot_R_grid",
    # Disaggregation — building counts (3 scalars)
    "n_pure_res_buildings",
    "n_pure_nonres_buildings",
    "n_mixed_buildings",
    # Disaggregation — base footprint areas (3 scalars)
    "res_bldng_area_base_sum",
    "nonres_bldng_area_base_sum",
    "mixed_bldng_area_base_sum",
    # Disaggregation — other building characteristics (3 scalars)
    "bldng_area_floors_sum",
    "n_flats",
    "n_occ",
    # Ambient temperature (1 hourly series — appended last)
    "T",
]

LOG1P_COLS = ["n_lines", "tot_R_grid"]
TS_PERIODS = [8760, 168, 24, 12]
VMD_COLS = [
    "demand_net_active_pre",
    "heat_water",
    "heat_space",
    "cop_avg",
    "PV_prod_expected",
    "T",
]
VMD_K_MODES = 3
VMD_SETTINGS = {
    "alpha": 2000,
    "tau": 0.0,
    "K": VMD_K_MODES,
    "DC": 1,
    "init": 1,
    "tol": 1e-5,
}

# --------------------------------------------------------------------------- #
# -------------------------- HDF5 Output Settings --------------------------- #
# --------------------------------------------------------------------------- #
# Save legacy (original SurroGrid) raw & scaled features for verification/comparison ONLY.
# Disabled by default to save ~47% storage and skip redundant VMD passes.
# Enable explicitly via `--with-legacy` (writes to STORAGE_DIR_WITH_LEGACY by default).
SAVE_LEGACY_FEATURES = False

# New (NAP-adapted) feature tables — used as the actual input to the Forward Pass
H5_KEY_FEATURES_RAW = "/surrogate_in/features_raw"
H5_KEY_FEATURES_SCALED = "/surrogate_in/features_scaled"

# Legacy (original SurroGrid) feature tables — test/verification baseline ONLY (never fed to model)
H5_KEY_LEGACY_FEATURES_RAW = "/surrogate_in/legacy/features_raw"
H5_KEY_LEGACY_FEATURES_SCALED = "/surrogate_in/legacy/features_scaled"

# Forward Pass output tables (computed strictly from the new NAP-adapted /surrogate_in/features_scaled)
H5_KEY_PREDICTION = "/surrogate_out/demand_import"
H5_KEY_SUMMARY = "/surrogate_out/summary"
H5_KEY_PERFORMANCE = "/performance"
