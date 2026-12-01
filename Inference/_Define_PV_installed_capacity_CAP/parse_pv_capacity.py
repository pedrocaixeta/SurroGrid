#!/usr/bin/env python3
"""Parse all Step-1 (*_DmdAllocated.h5) grids to compute max installable rooftop PV capacity per DSO.

Reads `/urbs_in/process` (Rooftop PV `cap-up` in kWp), `/raw_data/net` (per-bus
`in_service` flags to separate active LV vs. disconnected MV buildings), and
`/raw_data/buildings` (residential / non-residential / mixed split) across all
grids in `1.Cheap_Ground_Truthed`, aggregates totals per DSO, and compares them
against Regionalszenario 2025 (Planungsregion Bayern) Table 15 (2045 targets).

Outputs (saved in this folder by default so they can be committed to the repo):
- `DSO_max_installable_PV_capacity.xlsx`
- `DSO_max_installable_PV_capacity.csv`

Example usage:
  # Local test on sample grids:
  python3 parse_pv_capacity.py ALL \
      --input-dir ../2.Assing_building_to_DHxHP/Grids_for_testing \
      --output-dir /tmp/pv_cap_test --n-cpu 4

  # Full Bavaria run on LRZ compute node (via run_parse_pv_cap.sh):
  ./run_parse_pv_cap.sh ALL
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
import os
import re
import sys
import time
from pathlib import Path

# Disable HDF5 file locking on network / HPC filesystems (LRZ DSS)
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# -------------------------- Default Configuration -------------------------- #
# --------------------------------------------------------------------------- #
SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_INPUT_DIR = (
    "/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/"
    "Step_by_Step/1.Cheap_Ground_Truthed"
)
DEFAULT_OUTPUT_DIR = str(SCRIPT_DIR)
DEFAULT_SUFFIX = "_DmdAllocated.h5"

# Canonical DSO display order (matches Regionalszenario 2025 Table 15)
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

# Regionalszenario 2025 Planungsregion Bayern — Table 15 (p. 28):
# "Installierte Leistung aus PV-Aufdachanlagen in MWp" (all voltage levels)
NAP_TABLE15_BESTAND_MWP = {
    "AllgN": 279.0,
    "ByWrk": 8032.0,
    "LEW": 1706.0,
    "MFrak": 143.0,
    "Nrgie": 1634.0,
    "RegB": 161.0,
    "SWU": 85.0,
    "SWA": 104.0,
    "SWM": 216.0,
    "nVNB": 4233.0,
}

NAP_TABLE15_BASIS_2045_MWP = {
    "AllgN": 625.0,
    "ByWrk": 17578.0,
    "LEW": 4669.0,
    "MFrak": 521.0,
    "Nrgie": 3724.0,
    "RegB": 458.0,
    "SWU": 185.0,
    "SWA": 363.0,
    "SWM": 896.0,
    "nVNB": 12331.0,
}

NAP_TABLE15_EFF_2045_MWP = {
    "AllgN": 512.0,
    "ByWrk": 14467.0,
    "LEW": 3884.0,
    "MFrak": 425.0,
    "Nrgie": 3027.0,
    "RegB": 369.0,
    "SWU": 165.0,
    "SWA": 292.0,
    "SWM": 677.0,
    "nVNB": 10036.0,
}

# Regionalszenario 2025 benchmark roof utilization share (100% - 35% reduction vs. 2023)
REGIONALSZENARIO_BENCHMARK_SHARE = 0.65


# --------------------------------------------------------------------------- #
# --------------------- Filename & HDF5 Helper Functions -------------------- #
# --------------------------------------------------------------------------- #
def _parse_filename_metadata(filename):
    """Parse `{grid_index}_{dso_short}_N{y}E{x}_{plz}_...` from grid filename."""
    stem = os.path.splitext(filename)[0]
    parts = stem.split("_")
    grid_index = parts[0] if parts else ""
    dso_short = ""

    if len(parts) >= 4 and not re.match(r"^N\d+E\d+$", parts[1]):
        dso_short = parts[1]

    return grid_index, dso_short


def _read_bus_in_service_from_net(h5_path):
    """Read per-bus `in_service` status from `/raw_data/net` pandapower JSON.

    Mirrors `assign_dh_hp._read_bus_in_service_from_net` exactly so active LV
    vs. disconnected MV buildings are defined identically across pipeline steps.
    """
    bus_in_service = {}
    with h5py.File(str(h5_path), "r") as f:
        if "raw_data/net" not in f:
            return bus_in_service
        net_json = f["raw_data/net"][()]
        if isinstance(net_json, bytes):
            net_json = net_json.decode("utf-8")
        data = json.loads(net_json)
        obj = data.get("_object", {})

        # Fast path for pandapower's standard `split` JSON orient, fallback to pandas
        if "load" in obj:
            load_info = obj["load"]
            if load_info.get("orient") == "split":
                parsed = json.loads(load_info["_object"])
                cols = parsed.get("columns", [])
                if "bus" in cols and "in_service" in cols:
                    bi = cols.index("bus")
                    isi = cols.index("in_service")
                    for row in parsed.get("data", []):
                        b_int = int(row[bi])
                        in_srv = bool(row[isi])
                        bus_in_service[b_int] = in_srv and bus_in_service.get(b_int, True)
            else:
                df_load = pd.read_json(
                    io.StringIO(load_info["_object"]), orient=load_info["orient"]
                )
                if "bus" in df_load.columns and "in_service" in df_load.columns:
                    for b_id, in_srv in zip(df_load["bus"], df_load["in_service"]):
                        b_int = int(b_id)
                        bus_in_service[b_int] = bool(in_srv) and bus_in_service.get(b_int, True)

        if "bus" in obj:
            bus_info = obj["bus"]
            if bus_info.get("orient") == "split":
                parsed = json.loads(bus_info["_object"])
                cols = parsed.get("columns", [])
                if "in_service" in cols:
                    isi = cols.index("in_service")
                    for b_id, row in zip(parsed.get("index", []), parsed.get("data", [])):
                        b_int = int(b_id)
                        in_srv = bool(row[isi])
                        if not in_srv or b_int not in bus_in_service:
                            bus_in_service[b_int] = in_srv
            else:
                df_bus = pd.read_json(
                    io.StringIO(bus_info["_object"]), orient=bus_info["orient"]
                )
                if "in_service" in df_bus.columns:
                    for b_id, in_srv in df_bus["in_service"].items():
                        b_int = int(b_id)
                        if not bool(in_srv) or b_int not in bus_in_service:
                            bus_in_service[b_int] = bool(in_srv)

    return bus_in_service


def _classify_building_types(df_buildings):
    """Map building `bus` -> category ('res', 'nonres', 'mixed') from `/raw_data/buildings`."""
    bus_type = {}
    if df_buildings is None or df_buildings.empty or "bus" not in df_buildings.columns:
        return bus_type

    has_res = "residential_floor_area" in df_buildings.columns
    has_nonres = "nonresidential_floor_area" in df_buildings.columns
    if not (has_res and has_nonres):
        return bus_type

    res_a = pd.to_numeric(df_buildings["residential_floor_area"], errors="coerce").fillna(0.0)
    nonres_a = pd.to_numeric(df_buildings["nonresidential_floor_area"], errors="coerce").fillna(0.0)
    buses = pd.to_numeric(df_buildings["bus"], errors="coerce")

    for b_val, ra, nra in zip(buses, res_a, nonres_a):
        if pd.isna(b_val):
            continue
        b_int = int(b_val)
        if ra > 0.0 and nra == 0.0:
            bus_type[b_int] = "res"
        elif ra == 0.0 and nra > 0.0:
            bus_type[b_int] = "nonres"
        elif ra > 0.0 and nra > 0.0:
            bus_type[b_int] = "mixed"
        else:
            bus_type[b_int] = "other"

    return bus_type


# --------------------------------------------------------------------------- #
# ------------------------- Per-Grid Worker Function ------------------------ #
# --------------------------------------------------------------------------- #
def parse_single_grid(h5_path_str):
    """Extract max installable rooftop PV capacity metrics from one `*_DmdAllocated.h5` file."""
    fname = os.path.basename(h5_path_str)
    fn_grid_id, fn_dso = _parse_filename_metadata(fname)

    try:
        with pd.HDFStore(h5_path_str, mode="r") as store:
            if "/urbs_in/process" not in store:
                return ("error", fname, "Missing /urbs_in/process")
            df_proc = store["/urbs_in/process"]

            df_region = store["/raw_data/region"] if "/raw_data/region" in store else None
            df_buildings = store["/raw_data/buildings"] if "/raw_data/buildings" in store else None

        # Resolve canonical DSO short code (prefer /raw_data/region, fallback to filename)
        dso_short = fn_dso
        if df_region is not None:
            reg_dso = df_region.get("dso_short", None)
            if pd.notna(reg_dso) and str(reg_dso).strip():
                dso_short = str(reg_dso).strip()
        if not dso_short:
            dso_short = "UNKNOWN"

        bus_in_service = _read_bus_in_service_from_net(h5_path_str)
        bus_btype = _classify_building_types(df_buildings)

        # Filter to Rooftop PV processes and extract installable peak capacity (`cap-up` in kWp)
        pv_mask = df_proc["Process"].astype(str).str.startswith("Rooftop PV")
        df_pv = df_proc.loc[pv_mask, ["Site", "cap-up"]].copy()

        if df_pv.empty:
            return (
                "ok",
                {
                    "dso_short": dso_short,
                    "grid_index": fn_grid_id,
                    "grid_filename": fname,
                    "max_pv_lv_kwp": 0.0,
                    "max_pv_mv_kwp": 0.0,
                    "max_pv_total_kwp": 0.0,
                    "max_pv_lv_res_kwp": 0.0,
                    "max_pv_lv_nonres_kwp": 0.0,
                    "max_pv_lv_mixed_kwp": 0.0,
                    "n_lv_buildings_pv": 0,
                    "n_mv_buildings_pv": 0,
                    "n_lv_roof_sections": 0,
                    "n_mv_roof_sections": 0,
                },
            )

        sites = pd.to_numeric(df_pv["Site"], errors="coerce").fillna(-1).astype(int).to_numpy()
        caps = pd.to_numeric(df_pv["cap-up"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

        # Default to True if a bus is not explicitly marked False in raw_data/net
        is_lv = np.array([bus_in_service.get(int(s), True) for s in sites], dtype=bool)
        is_mv = ~is_lv

        max_pv_lv_kwp = float(caps[is_lv].sum())
        max_pv_mv_kwp = float(caps[is_mv].sum())
        max_pv_total_kwp = max_pv_lv_kwp + max_pv_mv_kwp

        # Active LV breakdown by building type (pure residential, pure non-residential, mixed)
        lv_res_kwp = 0.0
        lv_nonres_kwp = 0.0
        lv_mixed_kwp = 0.0
        for s, c, active in zip(sites, caps, is_lv):
            if not active:
                continue
            bt = bus_btype.get(int(s), "other")
            if bt == "res":
                lv_res_kwp += float(c)
            elif bt == "nonres":
                lv_nonres_kwp += float(c)
            elif bt == "mixed":
                lv_mixed_kwp += float(c)

        lv_sites_unique = int(len(set(sites[is_lv].tolist())))
        mv_sites_unique = int(len(set(sites[is_mv].tolist())))

        return (
            "ok",
            {
                "dso_short": dso_short,
                "grid_index": fn_grid_id,
                "grid_filename": fname,
                "max_pv_lv_kwp": max_pv_lv_kwp,
                "max_pv_mv_kwp": max_pv_mv_kwp,
                "max_pv_total_kwp": max_pv_total_kwp,
                "max_pv_lv_res_kwp": lv_res_kwp,
                "max_pv_lv_nonres_kwp": lv_nonres_kwp,
                "max_pv_lv_mixed_kwp": lv_mixed_kwp,
                "n_lv_buildings_pv": lv_sites_unique,
                "n_mv_buildings_pv": mv_sites_unique,
                "n_lv_roof_sections": int(is_lv.sum()),
                "n_mv_roof_sections": int(is_mv.sum()),
            },
        )
    except Exception as exc:
        return ("error", fname, f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# ------------------------ Input Directory Scanner -------------------------- #
# --------------------------------------------------------------------------- #
def discover_grid_files(input_dir, dso_filter=None, suffix=DEFAULT_SUFFIX, limit=0):
    """Scan `input_dir` for matching `*{suffix}` files, deduplicated by `(dso_short, grid_index)`."""
    entries = []
    with os.scandir(input_dir) as it:
        for entry in it:
            name = entry.name
            if not name.endswith(suffix):
                continue
            entries.append((name, entry.path))

    entries.sort(key=lambda x: x[0])

    selected_paths = []
    seen_keys = set()
    per_dso_counts = {}

    for name, full_path in entries:
        grid_idx, dso_short = _parse_filename_metadata(name)
        dso_key = dso_short if dso_short else "UNKNOWN"

        if dso_filter is not None and dso_key not in dso_filter:
            continue

        dedup_key = (dso_key, grid_idx)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        if limit and int(limit) > 0:
            if per_dso_counts.get(dso_key, 0) >= int(limit):
                continue

        per_dso_counts[dso_key] = per_dso_counts.get(dso_key, 0) + 1
        selected_paths.append(full_path)

    return selected_paths, per_dso_counts


# --------------------------------------------------------------------------- #
# ------------------------ DSO Aggregation & Export ------------------------- #
# --------------------------------------------------------------------------- #
def build_dso_summary_table(df_grids):
    """Aggregate per-grid metrics into the per-DSO summary table + Bavaria total row."""
    agg = (
        df_grids.groupby("dso_short", as_index=False)
        .agg(
            n_grids=("grid_filename", "count"),
            n_lv_buildings=("n_lv_buildings_pv", "sum"),
            n_mv_buildings=("n_mv_buildings_pv", "sum"),
            n_lv_roof_sections=("n_lv_roof_sections", "sum"),
            n_mv_roof_sections=("n_mv_roof_sections", "sum"),
            max_pv_lv_kwp=("max_pv_lv_kwp", "sum"),
            max_pv_mv_kwp=("max_pv_mv_kwp", "sum"),
            max_pv_total_kwp=("max_pv_total_kwp", "sum"),
            max_pv_lv_res_kwp=("max_pv_lv_res_kwp", "sum"),
            max_pv_lv_nonres_kwp=("max_pv_lv_nonres_kwp", "sum"),
            max_pv_lv_mixed_kwp=("max_pv_lv_mixed_kwp", "sum"),
        )
    )

    # Convert kWp -> MWp
    agg["max_pv_lv_mwp"] = agg["max_pv_lv_kwp"] / 1000.0
    agg["max_pv_mv_mwp"] = agg["max_pv_mv_kwp"] / 1000.0
    agg["max_pv_total_mwp"] = agg["max_pv_total_kwp"] / 1000.0
    agg["max_pv_lv_res_mwp"] = agg["max_pv_lv_res_kwp"] / 1000.0
    agg["max_pv_lv_nonres_mwp"] = agg["max_pv_lv_nonres_kwp"] / 1000.0
    agg["max_pv_lv_mixed_mwp"] = agg["max_pv_lv_mixed_kwp"] / 1000.0

    # Attach DSO names & Regionalszenario 2025 Table 15 targets (MWp)
    agg["dso_name"] = agg["dso_short"].map(lambda d: DSO_FULL_NAMES.get(d, d))
    agg["nap_t15_bestand_mwp"] = agg["dso_short"].map(NAP_TABLE15_BESTAND_MWP)
    agg["nap_t15_basis_2045_mwp"] = agg["dso_short"].map(NAP_TABLE15_BASIS_2045_MWP)
    agg["nap_t15_eff_2045_mwp"] = agg["dso_short"].map(NAP_TABLE15_EFF_2045_MWP)

    # Order rows canonically (DSO_DISPLAY_ORDER first, then any extra codes)
    order_map = {code: idx for idx, code in enumerate(DSO_DISPLAY_ORDER)}
    agg["_sort_key"] = agg["dso_short"].map(lambda d: order_map.get(d, 999))
    agg = agg.sort_values(["_sort_key", "dso_short"]).drop(columns=["_sort_key"]).reset_index(drop=True)

    # Add TOTAL_BAVARIA summary row
    total_row = {
        "dso_short": "TOTAL",
        "dso_name": "Summe (parsed DSOs)",
        "n_grids": int(agg["n_grids"].sum()),
        "n_lv_buildings": int(agg["n_lv_buildings"].sum()),
        "n_mv_buildings": int(agg["n_mv_buildings"].sum()),
        "n_lv_roof_sections": int(agg["n_lv_roof_sections"].sum()),
        "n_mv_roof_sections": int(agg["n_mv_roof_sections"].sum()),
        "max_pv_lv_kwp": float(agg["max_pv_lv_kwp"].sum()),
        "max_pv_mv_kwp": float(agg["max_pv_mv_kwp"].sum()),
        "max_pv_total_kwp": float(agg["max_pv_total_kwp"].sum()),
        "max_pv_lv_res_kwp": float(agg["max_pv_lv_res_kwp"].sum()),
        "max_pv_lv_nonres_kwp": float(agg["max_pv_lv_nonres_kwp"].sum()),
        "max_pv_lv_mixed_kwp": float(agg["max_pv_lv_mixed_kwp"].sum()),
        "max_pv_lv_mwp": float(agg["max_pv_lv_mwp"].sum()),
        "max_pv_mv_mwp": float(agg["max_pv_mv_mwp"].sum()),
        "max_pv_total_mwp": float(agg["max_pv_total_mwp"].sum()),
        "max_pv_lv_res_mwp": float(agg["max_pv_lv_res_mwp"].sum()),
        "max_pv_lv_nonres_mwp": float(agg["max_pv_lv_nonres_mwp"].sum()),
        "max_pv_lv_mixed_mwp": float(agg["max_pv_lv_mixed_mwp"].sum()),
        "nap_t15_bestand_mwp": float(agg["nap_t15_bestand_mwp"].sum(min_count=1)),
        "nap_t15_basis_2045_mwp": float(agg["nap_t15_basis_2045_mwp"].sum(min_count=1)),
        "nap_t15_eff_2045_mwp": float(agg["nap_t15_eff_2045_mwp"].sum(min_count=1)),
    }
    agg = pd.concat([agg, pd.DataFrame([total_row])], ignore_index=True)

    # Derived shares & diagnostic metrics
    lv_mwp = agg["max_pv_lv_mwp"].replace(0.0, np.nan)
    tot_mwp = agg["max_pv_total_mwp"].replace(0.0, np.nan)

    agg["lv_share_of_total_pv_cap"] = agg["max_pv_lv_mwp"] / tot_mwp
    agg["avg_lv_max_pv_kwp_per_grid"] = agg["max_pv_lv_kwp"] / agg["n_grids"].replace(0, np.nan)
    agg["avg_lv_max_pv_kwp_per_building"] = (
        agg["max_pv_lv_kwp"] / agg["n_lv_buildings"].replace(0, np.nan)
    )

    # Implied PV cap fraction if comparing Table 15 directly against LV-only vs. LV+MV potential
    agg["implied_share_basis2045_vs_lv"] = agg["nap_t15_basis_2045_mwp"] / lv_mwp
    agg["implied_share_basis2045_vs_total"] = agg["nap_t15_basis_2045_mwp"] / tot_mwp
    agg["implied_share_eff2045_vs_lv"] = agg["nap_t15_eff_2045_mwp"] / lv_mwp
    agg["implied_share_eff2045_vs_total"] = agg["nap_t15_eff_2045_mwp"] / tot_mwp

    # Deviation vs. 65% Regionalszenario benchmark (percentage points)
    agg["diff_vs_65pct_basis_lv_pp"] = (
        agg["implied_share_basis2045_vs_lv"] - REGIONALSZENARIO_BENCHMARK_SHARE
    ) * 100.0
    agg["diff_vs_65pct_basis_total_pp"] = (
        agg["implied_share_basis2045_vs_total"] - REGIONALSZENARIO_BENCHMARK_SHARE
    ) * 100.0

    # Clean, logical column ordering
    ordered_cols = [
        "dso_short",
        "dso_name",
        "n_grids",
        "n_lv_buildings",
        "n_mv_buildings",
        "n_lv_roof_sections",
        "n_mv_roof_sections",
        "max_pv_lv_mwp",
        "max_pv_mv_mwp",
        "max_pv_total_mwp",
        "lv_share_of_total_pv_cap",
        "max_pv_lv_res_mwp",
        "max_pv_lv_nonres_mwp",
        "max_pv_lv_mixed_mwp",
        "avg_lv_max_pv_kwp_per_grid",
        "avg_lv_max_pv_kwp_per_building",
        "nap_t15_bestand_mwp",
        "nap_t15_basis_2045_mwp",
        "nap_t15_eff_2045_mwp",
        "implied_share_basis2045_vs_lv",
        "implied_share_basis2045_vs_total",
        "diff_vs_65pct_basis_lv_pp",
        "diff_vs_65pct_basis_total_pp",
        "implied_share_eff2045_vs_lv",
        "implied_share_eff2045_vs_total",
    ]
    return agg[ordered_cols]


def save_outputs(df_summary, errors, output_dir, df_grids=None, save_per_grid=False):
    """Write summary CSV and Excel (plus optional per-grid CSV) to `output_dir`."""
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "DSO_max_installable_PV_capacity.csv")
    xlsx_path = os.path.join(output_dir, "DSO_max_installable_PV_capacity.xlsx")

    df_summary.to_csv(csv_path, index=False, float_format="%.6f")

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="DSO_PV_Summary", index=False)
        if errors:
            df_err = pd.DataFrame(errors, columns=["grid_filename", "error"])
            df_err.to_excel(writer, sheet_name="Errors", index=False)

        # Auto-fit column widths for readability
        for sheet_name, ws in writer.sheets.items():
            for col_cells in ws.columns:
                max_len = max(len(str(c.value)) if c.value is not None else 0 for c in col_cells)
                ws.column_dimensions[col_cells[0].column_letter].width = min(max_len + 3, 40)

    saved = [csv_path, xlsx_path]

    if save_per_grid and df_grids is not None:
        per_grid_path = os.path.join(output_dir, "per_grid_max_installable_PV_capacity.csv")
        df_grids.sort_values(["dso_short", "grid_filename"]).to_csv(
            per_grid_path, index=False, float_format="%.4f"
        )
        saved.append(per_grid_path)

    return saved


# --------------------------------------------------------------------------- #
# ---------------------------------- CLI ------------------------------------ #
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(
        description="Parse Step-1 (*_DmdAllocated.h5) grids and summarize max installable PV capacity per DSO."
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
        help=f"Directory containing *_DmdAllocated.h5 files (default: {DEFAULT_INPUT_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory where summary CSV/XLSX tables are saved (default: {DEFAULT_OUTPUT_DIR}).",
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
        help="Optional max grids per DSO for quick smoke tests (0 = no limit).",
    )
    parser.add_argument(
        "--save-per-grid",
        action="store_true",
        help="Also save a per-grid CSV alongside the DSO summary tables.",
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

    print(f"Scanning '{args.input_dir}' for *{DEFAULT_SUFFIX} files...", flush=True)
    file_paths, per_dso_counts = discover_grid_files(
        args.input_dir, dso_filter=dso_filter, suffix=DEFAULT_SUFFIX, limit=args.limit
    )
    n_files = len(file_paths)
    if n_files == 0:
        print(f"[ERROR] No matching *{DEFAULT_SUFFIX} files found in '{args.input_dir}'.", file=sys.stderr)
        sys.exit(1)

    print(
        f"Discovered {n_files:,} unique grids across {len(per_dso_counts)} DSO(s): "
        f"{dict(sorted(per_dso_counts.items()))}",
        flush=True,
    )
    print(f"Parsing with {max(1, int(args.n_cpu))} worker(s)...", flush=True)

    rows = []
    errors = []
    n_workers = max(1, int(args.n_cpu))
    log_every = max(500, n_files // 20)

    if n_workers == 1:
        for idx, path in enumerate(file_paths, 1):
            res = parse_single_grid(path)
            if res[0] == "ok":
                rows.append(res[1])
            else:
                errors.append((res[1], res[2]))
            if idx % log_every == 0 or idx == n_files:
                elapsed = time.perf_counter() - t_start
                rate = idx / max(elapsed, 1e-6)
                print(
                    f"  Progress: {idx:,}/{n_files:,} ({100.0 * idx / n_files:5.1f}%) | "
                    f"{rate:,.1f} grids/s | elapsed {elapsed:.1f}s | errors={len(errors)}",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = [executor.submit(parse_single_grid, p) for p in file_paths]
            for idx, fut in enumerate(as_completed(futures), 1):
                res = fut.result()
                if res[0] == "ok":
                    rows.append(res[1])
                else:
                    errors.append((res[1], res[2]))
                if idx % log_every == 0 or idx == n_files:
                    elapsed = time.perf_counter() - t_start
                    rate = idx / max(elapsed, 1e-6)
                    print(
                        f"  Progress: {idx:,}/{n_files:,} ({100.0 * idx / n_files:5.1f}%) | "
                        f"{rate:,.1f} grids/s | elapsed {elapsed:.1f}s | errors={len(errors)}",
                        flush=True,
                    )

    if not rows:
        print("[ERROR] All grids failed to parse.", file=sys.stderr)
        sys.exit(1)

    df_grids = pd.DataFrame(rows)
    df_summary = build_dso_summary_table(df_grids)
    saved_paths = save_outputs(
        df_summary,
        errors,
        args.output_dir,
        df_grids=df_grids,
        save_per_grid=args.save_per_grid,
    )

    # Print concise summary to stdout
    display_cols = [
        "dso_short",
        "n_grids",
        "n_lv_buildings",
        "n_mv_buildings",
        "max_pv_lv_mwp",
        "max_pv_mv_mwp",
        "max_pv_total_mwp",
        "nap_t15_basis_2045_mwp",
        "implied_share_basis2045_vs_lv",
        "implied_share_basis2045_vs_total",
    ]
    print("\n" + "=" * 100)
    print("DSO MAX INSTALLABLE ROOFTOP PV CAPACITY SUMMARY (MWp)")
    print("=" * 100)
    print(df_summary[display_cols].to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print("=" * 100)
    print(f"Elapsed total : {time.perf_counter() - t_start:.1f}s | Errors: {len(errors)}")
    for sp in saved_paths:
        print(f"Saved         : {sp}")


if __name__ == "__main__":
    main()
