#!/usr/bin/env python3
"""Parse all Step 3+4 (*_DmdAllocated_Featured_Predicted.h5) inference outputs into
per-grid and DSO/RegioStaR/Trafo-size summary Excel workbooks.

Reads each compact HDF5 file produced by
`Inference/3.From_Feature_generation_to_Forward_Pass/main.py`, verifies file
completeness (filename suffix, all 5 expected HDF5 tables, expected shapes, and
finite numeric values), and extracts:
  - Grid metadata: Grid ID, DSO, PLZ, completeness flag & diagnostics
  - Building & grid characteristics: RegioStaR7 class, occupants, flats, cars,
    residential / commercial / mixed building counts, active HP buildings
  - Transformer capacity (MVA) and pre-expansion baseline peak active power (MW)
  - Directional apparent-power (`s_mva`) import (`p_mw >= 0`) and feed-in
    (`p_mw < 0`) peak loads, max loadings (%), and timestep counts exceeding
    80%, 100%, and 110% of nominal transformer capacity
  - Overall max loading (%), 99th-percentile loading (%), max consecutive
    overloaded hours (>100%), and overload driver (`none`/`import`/`feed_in`/`both`)

Outputs (saved in `Inference/4.Result_Analysis/` by default):
  - `inference_results_per_grid.xlsx`  : 1 row per parsed grid (~85k rows, streamed)
  - `inference_results_summary.xlsx`   : DSO, RegioStaR, Trafo-size, and
                                         Incomplete/Missing audit sheets

Example usage:
  # Local smoke test on the 6 verification grids:
  python3 parse_inference_results.py ALL \\
      --input-dir ../3.From_Feature_generation_to_Forward_Pass/verification \\
      --output-dir /tmp/test_result_analysis --no-ref-check --n-cpu 4

  # Full Bavaria run on LRZ compute node (via run_parse_results.sh):
  ./run_parse_results.sh ALL
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import re
import sys
import time

# Disable HDF5 file locking on network / HPC filesystems (LRZ DSS)
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import openpyxl
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd


# --------------------------------------------------------------------------- #
# -------------------------- Default Configuration -------------------------- #
# --------------------------------------------------------------------------- #
SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_INPUT_DIR = (
    "/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/"
    "Step_by_Step/3.Featured_and_ForwardPast"
)
DEFAULT_REF_STEP1_DIR = (
    "/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/"
    "Step_by_Step/1.Cheap_Ground_Truthed"
)
DEFAULT_OUTPUT_DIR = str(SCRIPT_DIR)

EXPECTED_SUFFIX = "_DmdAllocated_Featured_Predicted.h5"
STEP1_SUFFIX = "_DmdAllocated.h5"
EXPECTED_HOURS = 8760
EXPECTED_RAW_COLS = 19
EXPECTED_SCALED_COLS = 45

# All 5 tables written by default (non-legacy) in 3.From_Feature_generation_to_Forward_Pass
EXPECTED_H5_KEYS = (
    "/surrogate_in/features_raw",
    "/surrogate_in/features_scaled",
    "/surrogate_out/demand_import",
    "/surrogate_out/summary",
    "/performance",
)

REQUIRED_RAW_COLS = (
    "demand_net_active_pre",
    "regiostar7",
    "n_occ",
    "n_flats",
    "n_cars",
    "n_pure_res_buildings",
    "n_pure_nonres_buildings",
    "n_mixed_buildings",
)
REQUIRED_DEMAND_COLS = ("p_mw", "q_mvar", "s_mva", "loading_pct")

# Canonical DSO display order (matches Regionalszenario 2025 & parse_pv_capacity.py)
DSO_DISPLAY_ORDER = [
    "AllgN",
    "ByWrk",
    "LEW",
    "MFrak",
    "Nrgie",
    "RegB",
    "SWU",
    "SWA",
    "SWM",
    "nVNB",
]

DSO_FULL_NAMES = {
    "AllgN": "AllgäuNetz",
    "ByWrk": "Bayernwerk Netz",
    "LEW": "LEW Verteilnetz",
    "MFrak": "Mainfranken Netze",
    "Nrgie": "N-ERGIE Netz",
    "RegB": "Regensburg Netz",
    "SWU": "Stadtwerke Ulm/Neu-Ulm Netze",
    "SWA": "swa Netze",
    "SWM": "SWM Infrastruktur",
    "nVNB": "nVNB (Nachgelagerte VNB)",
}

# Exact column order for the per-grid Excel table
PER_GRID_COLUMNS = [
    "grid_id",
    "dso",
    "plz",
    "is_complete",
    "completeness_notes",
    "regiostar_class",
    "n_occupants",
    "n_flats",
    "n_cars",
    "n_res_buildings",
    "n_comm_buildings",
    "n_mixed_buildings",
    "n_hp_buildings",
    "trafo_capacity_mva",
    "pre_peak_p_mw",
    "import_peak_load_mva",
    "import_max_loading_pct",
    "import_ts_gt_80pct",
    "import_ts_gt_100pct",
    "import_ts_gt_110pct",
    "feedin_peak_load_mva",
    "feedin_max_loading_pct",
    "feedin_ts_gt_80pct",
    "feedin_ts_gt_100pct",
    "feedin_ts_gt_110pct",
    "max_loading_pct",
    "p99_loading_pct",
    "max_consecutive_hours_gt_100pct",
    "overload_driver",
]


# --------------------------------------------------------------------------- #
# ------------------------ Filename & Array Helpers ------------------------- #
# --------------------------------------------------------------------------- #
_COORD_RE = re.compile(r"^N\d+E\d+$")


def parse_filename_metadata(filename):
    """Extract `(grid_id, dso_short, plz)` from a grid filename.

    Supports both:
      - `{grid_id}_{dso_short}_N{y}E{x}_{plz}_{kcid}_{bcid}_...`
      - `{grid_id}_N{y}E{x}_{plz}_{kcid}_{bcid}_...`
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    parts = stem.split("_")

    grid_id = parts[0] if parts else ""
    dso_short = ""
    plz = ""

    # Locate the `N<y>E<x>` coordinate token; PLZ immediately follows it
    coord_idx = None
    for idx, tok in enumerate(parts):
        if _COORD_RE.match(tok):
            coord_idx = idx
            break

    if coord_idx is not None:
        if coord_idx >= 2:
            dso_short = parts[1]
        if coord_idx + 1 < len(parts):
            plz = parts[coord_idx + 1]
    elif len(parts) >= 4 and not _COORD_RE.match(parts[1]):
        dso_short = parts[1]

    return grid_id, dso_short, plz


def _canonical_grid_id(grid_id):
    """Normalize numeric grid IDs (e.g. '00123' -> '123') for reliable cross-checks."""
    s = str(grid_id).strip()
    try:
        return str(int(s))
    except ValueError:
        return s


def _grid_id_sort_key(grid_id):
    """Sort numeric grid IDs numerically and non-numeric IDs lexicographically."""
    s = str(grid_id).strip()
    try:
        return (0, int(s), s)
    except ValueError:
        return (1, 0, s)


def _max_consecutive_true(mask):
    """Return the longest contiguous run of True values in a 1D boolean array."""
    if mask.size == 0 or not mask.any():
        return 0
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return int((ends - starts).max())


def _safe_int(val):
    """Convert numeric scalar to rounded Python int, or None if missing/non-finite."""
    try:
        f = float(val)
        if np.isfinite(f):
            return int(round(f))
    except (TypeError, ValueError):
        pass
    return None


def _safe_float(val):
    """Convert numeric scalar to Python float, or None if missing/non-finite."""
    try:
        f = float(val)
        if np.isfinite(f):
            return f
    except (TypeError, ValueError):
        pass
    return None


# --------------------------------------------------------------------------- #
# ------------------------- Per-Grid Worker Function ------------------------ #
# --------------------------------------------------------------------------- #
def parse_single_grid(h5_path_str):
    """Parse and completeness-check one Step 3+4 `.h5` file.

    Always returns a dictionary covering all `PER_GRID_COLUMNS` (plus internal
    `_filename` for audit logging), setting `is_complete=False` and documenting
    exact causes in `completeness_notes` whenever a check fails.
    """
    fname = os.path.basename(h5_path_str)
    fn_grid_id, fn_dso, fn_plz = parse_filename_metadata(fname)

    # Pre-populate row with defaults so partially broken files still appear cleanly
    row = {col: None for col in PER_GRID_COLUMNS}
    row["grid_id"] = fn_grid_id
    row["dso"] = fn_dso if fn_dso else "UNKNOWN"
    row["plz"] = fn_plz
    row["is_complete"] = False
    row["_filename"] = fname

    issues = []

    # 1. Filename suffix check
    if not fname.endswith(EXPECTED_SUFFIX):
        issues.append(f"unexpected_suffix(expected:{EXPECTED_SUFFIX})")

    # 2. Open HDF5 file and inspect tables
    try:
        with pd.HDFStore(h5_path_str, mode="r") as store:
            present_keys = set(store.keys())
            missing_keys = [k for k in EXPECTED_H5_KEYS if k not in present_keys]
            if missing_keys:
                issues.append("missing_tables:" + ",".join(missing_keys))

            df_raw = store["/surrogate_in/features_raw"] if "/surrogate_in/features_raw" in present_keys else None
            df_scaled = (
                store["/surrogate_in/features_scaled"]
                if "/surrogate_in/features_scaled" in present_keys
                else None
            )
            df_demand = (
                store["/surrogate_out/demand_import"]
                if "/surrogate_out/demand_import" in present_keys
                else None
            )
            df_summary = (
                store["/surrogate_out/summary"] if "/surrogate_out/summary" in present_keys else None
            )
            df_perf = store["/performance"] if "/performance" in present_keys else None
    except Exception as exc:
        issues.append(f"h5_open_error:{type(exc).__name__}:{exc}")
        row["completeness_notes"] = "; ".join(issues)
        return row

    # 3. Validate `/performance`
    if df_perf is not None and len(df_perf) < 1:
        issues.append("empty_performance")

    # 4. Validate `/surrogate_in/features_scaled` (shape + finite values)
    if df_scaled is not None:
        if df_scaled.shape != (EXPECTED_HOURS, EXPECTED_SCALED_COLS):
            issues.append(f"features_scaled_shape:{df_scaled.shape}")
        else:
            scaled_vals = df_scaled.to_numpy(dtype=np.float64, copy=False)
            if not np.isfinite(scaled_vals).all():
                issues.append("nonfinite_features_scaled")

    # 5. Validate & extract from `/surrogate_out/summary`
    trafo_sn_mva = None
    if df_summary is not None:
        if len(df_summary) < 1:
            issues.append("empty_summary")
        else:
            s0 = df_summary.iloc[0]
            if "grid_index" in s0.index and pd.notna(s0["grid_index"]) and str(s0["grid_index"]).strip():
                row["grid_id"] = str(s0["grid_index"]).strip()
            if "dso_short" in s0.index and pd.notna(s0["dso_short"]) and str(s0["dso_short"]).strip():
                row["dso"] = str(s0["dso_short"]).strip()
            if "n_hp_buildings" in s0.index:
                row["n_hp_buildings"] = _safe_int(s0["n_hp_buildings"])
            else:
                issues.append("missing_summary_col:n_hp_buildings")

            if "trafo_sn_mva" in s0.index:
                trafo_sn_mva = _safe_float(s0["trafo_sn_mva"])
                if trafo_sn_mva is None or trafo_sn_mva <= 0.0:
                    issues.append(f"invalid_trafo_sn_mva:{s0['trafo_sn_mva']}")
                    trafo_sn_mva = None
                else:
                    row["trafo_capacity_mva"] = trafo_sn_mva
            else:
                issues.append("missing_summary_col:trafo_sn_mva")

    # 6. Validate & extract general grid info from `/surrogate_in/features_raw`
    if df_raw is not None:
        if df_raw.shape != (EXPECTED_HOURS, EXPECTED_RAW_COLS):
            issues.append(f"features_raw_shape:{df_raw.shape}")
        missing_raw = [c for c in REQUIRED_RAW_COLS if c not in df_raw.columns]
        if missing_raw:
            issues.append("missing_raw_cols:" + ",".join(missing_raw))
        else:
            raw_vals = df_raw.to_numpy(dtype=np.float64, copy=False)
            if not np.isfinite(raw_vals).all():
                issues.append("nonfinite_features_raw")

            # Scalar grid attributes are constant across all 8,760 rows
            row["regiostar_class"] = _safe_int(df_raw["regiostar7"].iloc[0])
            row["n_occupants"] = _safe_int(df_raw["n_occ"].iloc[0])
            row["n_flats"] = _safe_int(df_raw["n_flats"].iloc[0])
            row["n_cars"] = _safe_int(df_raw["n_cars"].iloc[0])
            row["n_res_buildings"] = _safe_int(df_raw["n_pure_res_buildings"].iloc[0])
            row["n_comm_buildings"] = _safe_int(df_raw["n_pure_nonres_buildings"].iloc[0])
            row["n_mixed_buildings"] = _safe_int(df_raw["n_mixed_buildings"].iloc[0])

            pre_vals = df_raw["demand_net_active_pre"].to_numpy(dtype=np.float64, copy=False)
            if pre_vals.size > 0 and np.isfinite(pre_vals).any():
                row["pre_peak_p_mw"] = float(np.nanmax(pre_vals))

    # 7. Validate & extract transformer load metrics from `/surrogate_out/demand_import`
    if df_demand is not None:
        if len(df_demand) != EXPECTED_HOURS:
            issues.append(f"demand_import_rows:{len(df_demand)}")
        missing_dem = [c for c in REQUIRED_DEMAND_COLS if c not in df_demand.columns]
        if missing_dem:
            issues.append("missing_demand_cols:" + ",".join(missing_dem))
        else:
            p_mw = df_demand["p_mw"].to_numpy(dtype=np.float64, copy=False)
            s_mva = df_demand["s_mva"].to_numpy(dtype=np.float64, copy=False)
            q_mvar = df_demand["q_mvar"].to_numpy(dtype=np.float64, copy=False)
            stored_loading = df_demand["loading_pct"].to_numpy(dtype=np.float64, copy=False)

            if not (
                np.isfinite(p_mw).all()
                and np.isfinite(q_mvar).all()
                and np.isfinite(s_mva).all()
                and np.isfinite(stored_loading).all()
            ):
                issues.append("nonfinite_demand_import")

            # Partition timesteps cleanly by active power flow direction:
            #   import  : p_mw >= 0 (power flowing from MV into LV grid)
            #   feed-in : p_mw <  0 (reverse power flow from LV into MV grid)
            import_mask = p_mw >= 0.0
            feedin_mask = p_mw < 0.0

            s_imp = s_mva[import_mask]
            s_feed = s_mva[feedin_mask]

            imp_peak = float(np.nanmax(s_imp)) if s_imp.size > 0 else 0.0
            feed_peak = float(np.nanmax(s_feed)) if s_feed.size > 0 else 0.0
            row["import_peak_load_mva"] = imp_peak
            row["feedin_peak_load_mva"] = feed_peak

            if trafo_sn_mva is not None and trafo_sn_mva > 0.0:
                # Use float64 apparent-power thresholds directly against trafo_sn_mva
                thr_80 = 0.80 * trafo_sn_mva
                thr_100 = 1.00 * trafo_sn_mva
                thr_110 = 1.10 * trafo_sn_mva

                loading_pct = (s_mva / trafo_sn_mva) * 100.0

                row["import_max_loading_pct"] = (imp_peak / trafo_sn_mva) * 100.0
                row["import_ts_gt_80pct"] = int(np.sum(s_imp > thr_80))
                row["import_ts_gt_100pct"] = int(np.sum(s_imp > thr_100))
                row["import_ts_gt_110pct"] = int(np.sum(s_imp > thr_110))

                row["feedin_max_loading_pct"] = (feed_peak / trafo_sn_mva) * 100.0
                row["feedin_ts_gt_80pct"] = int(np.sum(s_feed > thr_80))
                row["feedin_ts_gt_100pct"] = int(np.sum(s_feed > thr_100))
                row["feedin_ts_gt_110pct"] = int(np.sum(s_feed > thr_110))

                row["max_loading_pct"] = float(np.nanmax(loading_pct)) if loading_pct.size > 0 else None
                row["p99_loading_pct"] = (
                    float(np.nanpercentile(loading_pct, 99)) if loading_pct.size > 0 else None
                )
                row["max_consecutive_hours_gt_100pct"] = _max_consecutive_true(s_mva > thr_100)

                imp_over = row["import_ts_gt_100pct"] > 0
                feed_over = row["feedin_ts_gt_100pct"] > 0
                if imp_over and feed_over:
                    row["overload_driver"] = "both"
                elif imp_over:
                    row["overload_driver"] = "import"
                elif feed_over:
                    row["overload_driver"] = "feed_in"
                else:
                    row["overload_driver"] = "none"

    row["is_complete"] = len(issues) == 0
    row["completeness_notes"] = "OK" if not issues else "; ".join(issues)
    return row


# --------------------------------------------------------------------------- #
# ------------------------ Input Directory Scanners ------------------------- #
# --------------------------------------------------------------------------- #
def discover_h5_files(input_dir, dso_filter=None, limit=0):
    """Discover all non-hidden `.h5` files in `input_dir` (non-recursive).

    Intentionally scans ALL `.h5` files (not only `*{EXPECTED_SUFFIX}`) so files
    missing the expected appendix are captured and flagged as incomplete.
    """
    entries = []
    with os.scandir(input_dir) as it:
        for entry in it:
            if not entry.is_file():
                continue
            name = entry.name
            if name.startswith(".") or not name.endswith(".h5"):
                continue
            entries.append((name, entry.path))

    entries.sort(key=lambda x: x[0])

    selected_paths = []
    per_dso_counts = {}

    for name, full_path in entries:
        _, dso_short, _ = parse_filename_metadata(name)
        dso_key = dso_short if dso_short else "UNKNOWN"

        if dso_filter is not None and dso_key not in dso_filter:
            continue

        if limit and int(limit) > 0:
            if per_dso_counts.get(dso_key, 0) >= int(limit):
                continue

        per_dso_counts[dso_key] = per_dso_counts.get(dso_key, 0) + 1
        selected_paths.append(full_path)

    return selected_paths, per_dso_counts


def find_missing_vs_step1(ref_step1_dir, parsed_df, dso_filter=None):
    """Cross-check parsed grids against Step 1 (`*_DmdAllocated.h5`) to identify failed/missing grids."""
    if not ref_step1_dir or not os.path.isdir(ref_step1_dir):
        return pd.DataFrame(columns=["grid_id", "dso", "plz", "step1_filename", "issue"])

    parsed_keys = set(
        zip(
            parsed_df["dso"].astype(str),
            parsed_df["grid_id"].map(_canonical_grid_id),
        )
    )

    missing_rows = []
    seen_ref = set()
    with os.scandir(ref_step1_dir) as it:
        for entry in it:
            if not entry.is_file():
                continue
            name = entry.name
            if name.startswith(".") or not name.endswith(STEP1_SUFFIX):
                continue
            gid, dso_short, plz = parse_filename_metadata(name)
            dso_key = dso_short if dso_short else "UNKNOWN"
            if dso_filter is not None and dso_key not in dso_filter:
                continue

            canon_key = (dso_key, _canonical_grid_id(gid))
            if canon_key in seen_ref:
                continue
            seen_ref.add(canon_key)

            if canon_key not in parsed_keys:
                missing_rows.append(
                    {
                        "grid_id": gid,
                        "dso": dso_key,
                        "plz": plz,
                        "step1_filename": name,
                        "issue": "missing_in_step3_output_dir",
                    }
                )

    df_missing = pd.DataFrame(
        missing_rows, columns=["grid_id", "dso", "plz", "step1_filename", "issue"]
    )
    if not df_missing.empty:
        df_missing = df_missing.sort_values(["dso", "step1_filename"]).reset_index(drop=True)
    return df_missing


# --------------------------------------------------------------------------- #
# --------------------------- Summary Aggregations -------------------------- #
# --------------------------------------------------------------------------- #
def _aggregate_group(df_sub, group_col, label_fn=None, order_map=None, missing_counts_by_group=None):
    """Build a standardized summary DataFrame grouped by `group_col` + a TOTAL row."""
    rows = []
    unique_groups = list(df_sub[group_col].dropna().unique())

    if order_map is not None:
        unique_groups.sort(key=lambda g: (order_map.get(g, 999), str(g)))
    else:
        unique_groups.sort(key=lambda g: (0, float(g)) if isinstance(g, (int, float, np.number)) else (1, str(g)))

    # Append any DSOs that had missing Step-1 grids but zero parsed grids
    if missing_counts_by_group:
        for g in sorted(missing_counts_by_group.keys()):
            if g not in unique_groups:
                unique_groups.append(g)

    def _summarize_slice(g_val, df_all_g):
        df_c = df_all_g[df_all_g["is_complete"] == True]  # noqa: E712
        n_parsed = int(len(df_all_g))
        n_complete = int(len(df_c))
        n_incomplete = n_parsed - n_complete
        denom = float(n_complete) if n_complete > 0 else np.nan

        if n_complete > 0:
            imp_80 = df_c["import_ts_gt_80pct"] > 0
            imp_100 = df_c["import_ts_gt_100pct"] > 0
            imp_110 = df_c["import_ts_gt_110pct"] > 0

            feed_80 = df_c["feedin_ts_gt_80pct"] > 0
            feed_100 = df_c["feedin_ts_gt_100pct"] > 0
            feed_110 = df_c["feedin_ts_gt_110pct"] > 0

            any_80 = imp_80 | feed_80
            any_100 = imp_100 | feed_100
            any_110 = imp_110 | feed_110

            n_any_80 = int(any_80.sum())
            n_any_100 = int(any_100.sum())
            n_any_110 = int(any_110.sum())

            n_drv_imp = int((df_c["overload_driver"] == "import").sum())
            n_drv_feed = int((df_c["overload_driver"] == "feed_in").sum())
            n_drv_both = int((df_c["overload_driver"] == "both").sum())

            n_p99_over = int((df_c["p99_loading_pct"] > 100.0).sum())
            n_consec_2h = int((df_c["max_consecutive_hours_gt_100pct"] >= 2).sum())
            n_consec_4h = int((df_c["max_consecutive_hours_gt_100pct"] >= 4).sum())
            n_pre_over = int((df_c["pre_peak_p_mw"] > df_c["trafo_capacity_mva"]).sum())

            tot_over_hours = df_c["import_ts_gt_100pct"] + df_c["feedin_ts_gt_100pct"]
            over_hours_overloaded = tot_over_hours[any_100]
            mean_over_h = (
                float(over_hours_overloaded.mean()) if len(over_hours_overloaded) > 0 else 0.0
            )
            median_over_h = (
                float(over_hours_overloaded.median()) if len(over_hours_overloaded) > 0 else 0.0
            )

            rec = {
                group_col: g_val,
                "n_grids_parsed": n_parsed,
                "n_grids_complete": n_complete,
                "n_grids_incomplete": n_incomplete,
                "total_occupants": int(df_c["n_occupants"].sum()),
                "total_flats": int(df_c["n_flats"].sum()),
                "total_cars": int(df_c["n_cars"].sum()),
                "total_res_buildings": int(df_c["n_res_buildings"].sum()),
                "total_comm_buildings": int(df_c["n_comm_buildings"].sum()),
                "total_mixed_buildings": int(df_c["n_mixed_buildings"].sum()),
                "total_hp_buildings": int(df_c["n_hp_buildings"].sum()),
                "total_trafo_capacity_mva": float(df_c["trafo_capacity_mva"].sum()),
                "avg_trafo_capacity_mva": float(df_c["trafo_capacity_mva"].mean()),
                "n_trafos_gt_80pct": n_any_80,
                "pct_trafos_gt_80pct": (n_any_80 / denom) * 100.0,
                "n_trafos_gt_100pct": n_any_100,
                "pct_trafos_gt_100pct": (n_any_100 / denom) * 100.0,
                "n_trafos_gt_110pct": n_any_110,
                "pct_trafos_gt_110pct": (n_any_110 / denom) * 100.0,
                "n_overload_import_only": n_drv_imp,
                "n_overload_feedin_only": n_drv_feed,
                "n_overload_both": n_drv_both,
                "n_import_gt_80pct": int(imp_80.sum()),
                "n_import_gt_100pct": int(imp_100.sum()),
                "n_import_gt_110pct": int(imp_110.sum()),
                "n_feedin_gt_80pct": int(feed_80.sum()),
                "n_feedin_gt_100pct": int(feed_100.sum()),
                "n_feedin_gt_110pct": int(feed_110.sum()),
                "n_trafos_p99_gt_100pct": n_p99_over,
                "pct_trafos_p99_gt_100pct": (n_p99_over / denom) * 100.0,
                "n_trafos_consec_ge_2h": n_consec_2h,
                "n_trafos_consec_ge_4h": n_consec_4h,
                "n_pre_peak_gt_trafo_cap": n_pre_over,
                "mean_max_loading_pct": float(df_c["max_loading_pct"].mean()),
                "median_max_loading_pct": float(df_c["max_loading_pct"].median()),
                "p95_max_loading_pct": float(np.nanpercentile(df_c["max_loading_pct"], 95)),
                "mean_overloaded_hours_if_overloaded": mean_over_h,
                "median_overloaded_hours_if_overloaded": median_over_h,
            }
        else:
            rec = {
                group_col: g_val,
                "n_grids_parsed": n_parsed,
                "n_grids_complete": 0,
                "n_grids_incomplete": n_incomplete,
            }

        if label_fn is not None:
            rec["name"] = label_fn(g_val)
        if missing_counts_by_group is not None:
            rec["n_grids_missing_vs_step1"] = int(missing_counts_by_group.get(g_val, 0))
        return rec

    for g_val in unique_groups:
        df_g = df_sub[df_sub[group_col] == g_val]
        rows.append(_summarize_slice(g_val, df_g))

    # Append TOTAL row across all rows in `df_sub`
    total_rec = _summarize_slice("TOTAL", df_sub)
    if label_fn is not None:
        total_rec["name"] = "Total (all parsed grids)"
    if missing_counts_by_group is not None:
        total_rec["n_grids_missing_vs_step1"] = int(sum(missing_counts_by_group.values()))
    rows.append(total_rec)

    df_out = pd.DataFrame(rows)

    # Reorder columns nicely so optional label & missing-count columns sit near the front
    front_cols = [group_col]
    if "name" in df_out.columns:
        front_cols.append("name")
    front_cols.extend(["n_grids_parsed", "n_grids_complete", "n_grids_incomplete"])
    if "n_grids_missing_vs_step1" in df_out.columns:
        front_cols.append("n_grids_missing_vs_step1")
    rest_cols = [c for c in df_out.columns if c not in front_cols]
    return df_out[front_cols + rest_cols]


def build_summary_tables(df_grids, df_missing):
    """Build DSO, RegioStaR, Trafo-size, and Incomplete/Missing summary DataFrames."""
    dso_order = {code: idx for idx, code in enumerate(DSO_DISPLAY_ORDER)}
    missing_by_dso = (
        df_missing.groupby("dso").size().to_dict() if not df_missing.empty else {}
    )

    df_dso = _aggregate_group(
        df_grids,
        group_col="dso",
        label_fn=lambda d: DSO_FULL_NAMES.get(d, d),
        order_map=dso_order,
        missing_counts_by_group=missing_by_dso,
    ).rename(columns={"name": "dso_name"})

    df_complete = df_grids[df_grids["is_complete"] == True]  # noqa: E712
    df_regio = _aggregate_group(df_complete, group_col="regiostar_class")
    df_trafo = _aggregate_group(df_complete, group_col="trafo_capacity_mva")

    # Combine incomplete parsed files + Step-1 missing files into one audit sheet
    audit_frames = []
    df_inc = df_grids[df_grids["is_complete"] == False]  # noqa: E712
    if not df_inc.empty:
        audit_frames.append(
            pd.DataFrame(
                {
                    "status": "incomplete_file",
                    "grid_id": df_inc["grid_id"].values,
                    "dso": df_inc["dso"].values,
                    "plz": df_inc["plz"].values,
                    "filename": df_inc["_filename"].values,
                    "details": df_inc["completeness_notes"].values,
                }
            )
        )
    if not df_missing.empty:
        audit_frames.append(
            pd.DataFrame(
                {
                    "status": "missing_from_step3",
                    "grid_id": df_missing["grid_id"].values,
                    "dso": df_missing["dso"].values,
                    "plz": df_missing["plz"].values,
                    "filename": df_missing["step1_filename"].values,
                    "details": df_missing["issue"].values,
                }
            )
        )
    if audit_frames:
        df_audit = pd.concat(audit_frames, ignore_index=True)
    else:
        df_audit = pd.DataFrame(columns=["status", "grid_id", "dso", "plz", "filename", "details"])

    return {
        "DSO_Summary": df_dso,
        "RegioStaR_Summary": df_regio,
        "Trafo_Size_Summary": df_trafo,
        "Incomplete_or_Missing": df_audit,
    }


# --------------------------------------------------------------------------- #
# ----------------------------- Excel Exporters ----------------------------- #
# --------------------------------------------------------------------------- #
def _clean_excel_value(val):
    """Convert numpy/pandas scalars into clean native Python values for openpyxl."""
    if val is None:
        return None
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return None if (np.isnan(val) or np.isinf(val)) else float(val)
    if pd.isna(val):
        return None
    return val


def write_per_grid_xlsx_streaming(df_export, out_path):
    """Stream the ~85k-row per-grid table to `.xlsx` using openpyxl write-only mode.

    Using `Workbook(write_only=True)` keeps memory footprint low (<100 MB) and
    writes 85,000+ rows several times faster than standard `DataFrame.to_excel`.
    """
    wb = openpyxl.Workbook(write_only=True)
    ws = wb.create_sheet(title="Per_Grid_Results")
    ws.freeze_panes = "A2"

    cols = list(df_export.columns)

    # Set sensible column widths upfront (must be set before appending rows in write_only mode)
    for col_idx, col_name in enumerate(cols, start=1):
        width = max(len(col_name) + 3, 12)
        if col_name == "completeness_notes":
            width = 24
        elif col_name in ("overload_driver", "dso", "plz"):
            width = 14
        ws.column_dimensions[get_column_letter(col_idx)].width = min(width, 36)

    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_align = Alignment(horizontal="center", vertical="center")

    header_cells = []
    for col_name in cols:
        cell = WriteOnlyCell(ws, value=col_name)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_align
        header_cells.append(cell)
    ws.append(header_cells)

    # Stream rows cleanly as native Python types
    for tup in df_export.itertuples(index=False, name=None):
        ws.append([_clean_excel_value(v) for v in tup])

    # Atomic write via temporary sibling file
    tmp_path = f"{out_path}.{os.getpid()}.tmp.xlsx"
    try:
        wb.save(tmp_path)
        os.replace(tmp_path, out_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def write_summary_xlsx(summary_sheets, out_path):
    """Write the multi-sheet summary workbook with header styling and auto-fitted widths."""
    tmp_path = f"{out_path}.{os.getpid()}.tmp.xlsx"
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    total_font = Font(bold=True)
    total_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")

    try:
        with pd.ExcelWriter(tmp_path, engine="openpyxl") as writer:
            for sheet_name, df_sheet in summary_sheets.items():
                df_sheet.to_excel(writer, sheet_name=sheet_name, index=False)
                ws = writer.sheets[sheet_name]
                ws.freeze_panes = "A2"

                # Style header row
                for cell in ws[1]:
                    cell.font = header_font
                    cell.fill = header_fill
                    cell.alignment = Alignment(horizontal="center", vertical="center")

                # Highlight TOTAL row if present in first column
                if ws.max_row >= 2 and str(ws.cell(row=ws.max_row, column=1).value) == "TOTAL":
                    for cell in ws[ws.max_row]:
                        cell.font = total_font
                        cell.fill = total_fill

                # Auto-fit column widths
                for col_cells in ws.columns:
                    max_len = max(
                        len(str(c.value)) if c.value is not None else 0 for c in col_cells
                    )
                    ws.column_dimensions[col_cells[0].column_letter].width = min(max_len + 3, 42)

        os.replace(tmp_path, out_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# --------------------------------------------------------------------------- #
# ---------------------------------- CLI ------------------------------------ #
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Parse Step 3+4 (*_DmdAllocated_Featured_Predicted.h5) inference files "
            "into per-grid and summary Excel workbooks."
        )
    )
    parser.add_argument(
        "dso",
        nargs="?",
        default="ALL",
        help="DSO short code (e.g. SWM, ByWrk), comma-separated list, or ALL (default: ALL).",
    )
    parser.add_argument(
        "--input-dir",
        default=DEFAULT_INPUT_DIR,
        help=f"Directory with *_DmdAllocated_Featured_Predicted.h5 files (default: {DEFAULT_INPUT_DIR}).",
    )
    parser.add_argument(
        "--ref-dir",
        default=DEFAULT_REF_STEP1_DIR,
        help=(
            "Step-1 (*_DmdAllocated.h5) directory used to detect missing/failed grids "
            f"(default: {DEFAULT_REF_STEP1_DIR})."
        ),
    )
    parser.add_argument(
        "--no-ref-check",
        action="store_true",
        help="Skip cross-checking against Step-1 reference directory.",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory where Excel tables are saved (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--per-grid-filename",
        default="inference_results_per_grid.xlsx",
        help="Output filename for the per-grid Excel workbook.",
    )
    parser.add_argument(
        "--summary-filename",
        default="inference_results_summary.xlsx",
        help="Output filename for the summary Excel workbook.",
    )
    parser.add_argument(
        "--n-cpu",
        type=int,
        default=1,
        help="Number of parallel worker processes (default: 1).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max grids per DSO for quick smoke tests (0 = all).",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()

    if not os.path.isdir(args.input_dir):
        print(f"[ERROR] Input directory does not exist: {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    dso_arg = args.dso.strip()
    if dso_arg.upper() == "ALL":
        dso_filter = None
    else:
        dso_filter = {tok.strip() for tok in dso_arg.split(",") if tok.strip()}

    print(f"Scanning '{args.input_dir}' for .h5 files...", flush=True)
    file_paths, per_dso_counts = discover_h5_files(
        args.input_dir, dso_filter=dso_filter, limit=args.limit
    )
    n_files = len(file_paths)
    if n_files == 0:
        print(f"[ERROR] No .h5 files found in '{args.input_dir}'.", file=sys.stderr)
        sys.exit(1)

    n_workers = max(1, int(args.n_cpu))
    print(
        f"Discovered {n_files:,} .h5 file(s) across {len(per_dso_counts)} DSO(s): "
        f"{dict(sorted(per_dso_counts.items()))}",
        flush=True,
    )
    print(f"Parsing with {n_workers} worker(s)...", flush=True)

    rows = []
    n_incomplete = 0
    log_every = max(500, n_files // 20)

    if n_workers == 1:
        for idx, path in enumerate(file_paths, 1):
            rec = parse_single_grid(path)
            rows.append(rec)
            if not rec["is_complete"]:
                n_incomplete += 1
            if idx % log_every == 0 or idx == n_files:
                elapsed = time.perf_counter() - t_start
                rate = idx / max(elapsed, 1e-6)
                print(
                    f"  Progress: {idx:,}/{n_files:,} ({100.0 * idx / n_files:5.1f}%) | "
                    f"{rate:,.1f} grids/s | elapsed {elapsed:.1f}s | incomplete={n_incomplete}",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            # chunksize reduces IPC overhead across 85k+ files on multi-core nodes
            chunksize = max(1, min(64, n_files // (n_workers * 8) or 1))
            for idx, rec in enumerate(executor.map(parse_single_grid, file_paths, chunksize=chunksize), 1):
                rows.append(rec)
                if not rec["is_complete"]:
                    n_incomplete += 1
                if idx % log_every == 0 or idx == n_files:
                    elapsed = time.perf_counter() - t_start
                    rate = idx / max(elapsed, 1e-6)
                    print(
                        f"  Progress: {idx:,}/{n_files:,} ({100.0 * idx / n_files:5.1f}%) | "
                        f"{rate:,.1f} grids/s | elapsed {elapsed:.1f}s | incomplete={n_incomplete}",
                        flush=True,
                    )

    df_grids = pd.DataFrame(rows)

    # Sort deterministically by canonical DSO order, then numeric grid_id
    dso_order = {code: idx for idx, code in enumerate(DSO_DISPLAY_ORDER)}
    df_grids["_dso_sort"] = df_grids["dso"].map(lambda d: dso_order.get(d, 999))
    df_grids["_gid_sort"] = df_grids["grid_id"].map(_grid_id_sort_key)
    df_grids = (
        df_grids.sort_values(["_dso_sort", "dso", "_gid_sort", "_filename"])
        .drop(columns=["_dso_sort", "_gid_sort"])
        .reset_index(drop=True)
    )

    # Cross-check against Step 1 directory to catch failed grids with no output file
    if args.no_ref_check:
        df_missing = pd.DataFrame(columns=["grid_id", "dso", "plz", "step1_filename", "issue"])
    else:
        if os.path.isdir(args.ref_dir):
            print(f"Cross-checking against Step-1 directory '{args.ref_dir}'...", flush=True)
            df_missing = find_missing_vs_step1(args.ref_dir, df_grids, dso_filter=dso_filter)
            print(f"  Missing vs. Step 1: {len(df_missing):,} grid(s)", flush=True)
        else:
            print(
                f"[WARNING] Step-1 reference dir not found ('{args.ref_dir}'); skipping missing-grid check.",
                flush=True,
            )
            df_missing = pd.DataFrame(columns=["grid_id", "dso", "plz", "step1_filename", "issue"])

    summary_sheets = build_summary_tables(df_grids, df_missing)

    os.makedirs(args.output_dir, exist_ok=True)
    per_grid_path = os.path.join(args.output_dir, args.per_grid_filename)
    summary_path = os.path.join(args.output_dir, args.summary_filename)

    t_write = time.perf_counter()
    print(f"Writing per-grid Excel ({len(df_grids):,} rows) -> {per_grid_path}", flush=True)
    write_per_grid_xlsx_streaming(df_grids[PER_GRID_COLUMNS], per_grid_path)
    print(f"  Per-grid Excel written in {time.perf_counter() - t_write:.1f}s", flush=True)

    print(f"Writing summary Excel -> {summary_path}", flush=True)
    write_summary_xlsx(summary_sheets, summary_path)

    # Print concise DSO summary to stdout
    df_dso = summary_sheets["DSO_Summary"]
    display_cols = [
        c
        for c in [
            "dso",
            "n_grids_complete",
            "n_grids_incomplete",
            "n_grids_missing_vs_step1",
            "n_trafos_gt_80pct",
            "n_trafos_gt_100pct",
            "pct_trafos_gt_100pct",
            "n_trafos_gt_110pct",
            "n_overload_import_only",
            "n_overload_feedin_only",
            "n_overload_both",
        ]
        if c in df_dso.columns
    ]
    print("\n" + "=" * 115)
    print("DSO TRANSFORMER OVERLOAD SUMMARY (NAP 2045 INFERENCE)")
    print("=" * 115)
    print(df_dso[display_cols].to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print("=" * 115)
    print(
        f"Elapsed total : {time.perf_counter() - t_start:.1f}s | "
        f"Complete: {int(df_grids['is_complete'].sum()):,}/{len(df_grids):,} | "
        f"Missing vs Step 1: {len(df_missing):,}"
    )
    print(f"Saved per-grid: {per_grid_path}")
    print(f"Saved summary : {summary_path}")


if __name__ == "__main__":
    main()
