#!/usr/bin/env python3
"""Assign buildings to District Heating (DH) vs. Heat Pump (HP) per DSO.

Implements the 3-Loop DH x HP assignment algorithm to align SurroGrid's building
heat sources with the German Netzausbauplan (NAP 2045) scenario:

- Initial state:
  - Active LV-connected buildings (`in_service == True` and `total_heat_demand_kwh > 0`)
    are initialized to `"HP"`.
  - Disconnected MV buildings (`in_service == False` or `total_heat_demand_kwh <= 0`)
    are labeled `"MV building"` and excluded from Loops 1, 2, and 3.

- Suitability score for candidate building `i` in an area:
    S_i = w1 * (d_min / d_i)
        + w2 * min(1.0, Q_i / Q_ref)
        + w3 * min(1.0, q_spec_i / q_spec_ref)
  where:
    - `w1 = 0.65`, `w2 = 0.25`, `w3 = 0.10`
    - `d_i = max(min_dist_m, distance_in_meters_to_nearest_DH_building_in_area)`
    - `d_min = min(d_j across all remaining candidate buildings j in area)`
    - When seeding an area that currently has 0 DH-connected buildings, the
      distance term (`w1 * ...`) is set to `0.0` for all candidates.
    - `Q_i` is the building's annual total heat demand (`space_heat + water_heat`, kWh),
      normalized by `Q_ref = percentile(Q_area, 95)` and capped at `1.0` so extreme
      outliers do not crush Term 2 toward 0.
    - `q_spec_i` is `Q_i / (area * floors)` (kWh / m2), normalized by
      `q_spec_ref = percentile(q_spec_area, 95)` and capped at `1.0`.

- Loop 1 (100m x 100m Zensus 2022 rasters with `Fernwaerme > 0`):
  - Only considers active LV residential buildings (`residential_floor_area >= 0.7 * floors * area`).
  - Iteratively computes `S_i`, sorts candidates descending, and samples connection
    with `90%` probability (`IMPERFECTION_PROB = 0.90`).
  - Sampled failure (`10%`) -> permanently marked `"Processed and rejected in Loop 1"`.
  - Sampled success (`90%`) -> marked `"Connected to DH in Loop 1"`, increments
    `synthetic_connections`, updates nearest-DH distances, and repeats until
    `synthetic_connections >= zensus_100m_connections` or no candidates remain.

- Loop 2 (1km x 1km Zensus 2022 rasters with `Fernwaerme > synthetic_connections`):
  - Starts from `synthetic_connections` already connected in Loop 1 inside each 1km cell.
  - Considers remaining `"HP"` active LV residential buildings (`residential_floor_area >= 0.7 * floors * area`).
  - Applies the same `S_i` + `90%` imperfection sampling until
    `synthetic_connections >= zensus_1km_connections` or no candidates remain.
  - Newly connected buildings are labeled `"Connected to DH in Loop 2"`; rejected
    buildings are labeled `"Processed and rejected in Loop 2"`.

- Loop 3 (DSO-wide installed HP+HR capacity matching):
  - All active LV buildings not connected to DH (`"HP"` plus buildings rejected in
    Loops 1, 2, and 3) install HP.
  - Each building's installed HP+HR electrical capacity (kW) is inferred via the
    piecewise regression formula from `ALL_buildings_FLH_infere_installed_Capacity.xlsx`
    and multiplied by the operation factor (`x 1.53`).
  - Considers all remaining `"HP"` active LV buildings across the DSO (both
    residential and non-residential).
  - While total DSO inferred HP+HR capacity > DSO 2045 NAP target (MW), selects
    batches of up to `x` (`--loop3-batch-size`, default `10`) buildings with
    highest DSO-wide `S_i` using `90%` sampling (marking `10%` failures as
    `"Processed and rejected in Loop 3"` and `90%` successes as
    `"Connected to DH in Loop 3"`), then incrementally updates nearest-DH distances.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import io
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

# Disable HDF5 file locking on network / HPC filesystems (LRZ DSS)
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


# --------------------------------------------------------------------------- #
# -------------------------- Default Configuration -------------------------- #
# --------------------------------------------------------------------------- #
SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_INPUT_DIR = (
    "/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/"
    "Step_by_Step/1.Cheap_Ground_Truthed"
)
DEFAULT_OUTPUT_DIR = (
    "/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/"
    "Step_by_Step/2.DH_assigned"
)
DEFAULT_ZENSUS_100M = str(
    SCRIPT_DIR / "Zensus2022_Gebaeude_nach_Energietraeger_der_Heizung_100m-Gitter.csv"
)
DEFAULT_ZENSUS_1KM = str(
    SCRIPT_DIR / "Zensus2022_Gebaeude_nach_Energietraeger_der_Heizung_1km-Gitter.csv"
)
DEFAULT_ZENSUS_ZIP = str(
    SCRIPT_DIR / "Gebaeude_mit_Wohnraum_nach_Energietraeger_der_Heizung.zip"
)

# Suitability weights (w1 + w2 + w3 = 1.0)
DEFAULT_W1 = 0.65
DEFAULT_W2 = 0.25
DEFAULT_W3 = 0.10

# Algorithm parameters
DEFAULT_IMPERFECTION_PROB = 0.90
DEFAULT_RES_AREA_SHARE = 0.70
DEFAULT_OPERATION_FACTOR = 1.53
DEFAULT_LOOP3_BATCH_SIZE = 10
DEFAULT_MIN_DIST_M = 20.0
DEFAULT_NORM_PERCENTILE = 95.0
DEFAULT_SEED = 42

# 2045 Predicted Installed HP + HR Capacity Targets (MW) per DSO
# (Matches Regionalszenario Bayern 2025 Table 9, with Bayernwerk updated to 5098 MW per DSO NAP)
DSO_TARGET_HP_HR_MW = {
    "AllgN": 162.0,
    "ByWrk": 5098.0,
    "LEW": 3014.0,
    "MFrak": 442.0,
    "Nrgie": 1150.0,
    "RegB": 244.0,
    "SWU": 122.0,
    "SWA": 132.0,
    "SWM": 1180.0,
    "nVNB": 3402.0,
}

# Assignment label constants
STATUS_HP = "HP"
STATUS_MV = "MV building"
STATUS_DH_L1 = "Connected to DH in Loop 1"
STATUS_DH_L2 = "Connected to DH in Loop 2"
STATUS_DH_L3 = "Connected to DH in Loop 3"
STATUS_REJ_L1 = "Processed and rejected in Loop 1"
STATUS_REJ_L2 = "Processed and rejected in Loop 2"
STATUS_REJ_L3 = "Processed and rejected in Loop 3"

DH_STATUSES = {STATUS_DH_L1, STATUS_DH_L2, STATUS_DH_L3}
HP_ACTIVE_STATUSES = {STATUS_HP, STATUS_REJ_L1, STATUS_REJ_L2, STATUS_REJ_L3}


# --------------------------------------------------------------------------- #
# ------------------ Coordinate Projection (WGS84 -> EPSG:3035) ------------- #
# --------------------------------------------------------------------------- #
def wgs84_to_epsg3035(lat_deg, lon_deg):
    """Project WGS84 (EPSG:4326) latitude/longitude in degrees to ETRS89-LAEA
    Europe (EPSG:3035) `(x, y)` in meters using the exact GRS80 ellipsoidal
    Lambert Azimuthal Equal-Area closed-form equations (matches `pyproj` to <0.5 mm).
    """
    a = 6378137.0
    f = 1.0 / 298.257222101
    e2 = 2.0 * f - f * f
    e = np.sqrt(e2)
    lat0 = np.deg2rad(52.0)
    lon0 = np.deg2rad(10.0)
    x0 = 4321000.0
    y0 = 3210000.0

    def _calc_q(phi):
        sin_p = np.sin(phi)
        e_sin = e * sin_p
        return (1.0 - e2) * (
            sin_p / (1.0 - e_sin * e_sin)
            - (1.0 / (2.0 * e)) * np.log((1.0 - e_sin) / (1.0 + e_sin))
        )

    phi = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lam = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))

    q = _calc_q(phi)
    q0 = _calc_q(lat0)
    qp = _calc_q(np.pi / 2.0)

    beta = np.arcsin(np.clip(q / qp, -1.0, 1.0))
    beta0 = np.arcsin(np.clip(q0 / qp, -1.0, 1.0))

    rq = a * np.sqrt(0.5 * qp)
    m0 = np.cos(lat0) / np.sqrt(1.0 - e2 * (np.sin(lat0) ** 2))
    d = a * m0 / (rq * np.cos(beta0))

    dlon = lam - lon0
    denom = np.maximum(
        1e-15,
        1.0 + np.sin(beta0) * np.sin(beta) + np.cos(beta0) * np.cos(beta) * np.cos(dlon),
    )
    b = rq * np.sqrt(2.0 / denom)

    x = x0 + (b * d) * (np.cos(beta) * np.sin(dlon))
    y = y0 + (b / d) * (
        np.cos(beta0) * np.sin(beta) - np.sin(beta0) * np.cos(beta) * np.cos(dlon)
    )
    return x, y


def build_inspire_grid_ids(x_3035, y_3035):
    """Build INSPIRE 100m and 1km Zensus cell IDs from EPSG:3035 coordinates."""
    n_100 = (np.floor(y_3035 / 100.0).astype(np.int64)) * 100
    e_100 = (np.floor(x_3035 / 100.0).astype(np.int64)) * 100
    n_1k = (np.floor(y_3035 / 1000.0).astype(np.int64)) * 1000
    e_1k = (np.floor(x_3035 / 1000.0).astype(np.int64)) * 1000

    gitter_100m = [f"CRS3035RES100mN{n}E{e}" for n, e in zip(n_100, e_100)]
    gitter_1km = [f"CRS3035RES1000mN{n}E{e}" for n, e in zip(n_1k, e_1k)]
    return gitter_100m, gitter_1km


# --------------------------------------------------------------------------- #
# ---------------- Inferred Installed HP+HR Capacity Formula ---------------- #
# --------------------------------------------------------------------------- #
def infer_installed_hp_hr_capacity_kw(
    total_heat_energy_kwh,
    total_heat_elec_equiv_kwh,
    peak_total_heat_kw,
    peak_space_heat_kw,
    peak_water_heat_kw,
    peak_heat_elec_equiv_kw,
    heating_type_series,
    operation_factor=DEFAULT_OPERATION_FACTOR,
):
    """Vectorized implementation of the piecewise regression formula from
    `ALL_buildings_FLH_infere_installed_Capacity.xlsx` (Notes sheet, Row 6).

    Returns `(inferred_raw_kw, inferred_adjusted_kw)` where
    `inferred_adjusted_kw = inferred_raw_kw * operation_factor`.
    """
    is_rad = (heating_type_series.astype(str) == "radiator").to_numpy(dtype=np.float64)

    branch1 = 0.4723 * peak_total_heat_kw + 0.000256 * total_heat_energy_kwh
    branch2 = (
        0.0182
        + 0.7732 * peak_heat_elec_equiv_kw
        + 0.000144 * total_heat_elec_equiv_kwh
        + 0.0934 * peak_space_heat_kw
        - 0.1612 * peak_total_heat_kw
        - 0.0762 * np.minimum(peak_water_heat_kw, 5.0)
        - 0.039 * is_rad * peak_heat_elec_equiv_kw
    )
    branch3 = (
        -0.3581
        + 0.9162 * peak_heat_elec_equiv_kw
        - 0.00005 * total_heat_elec_equiv_kwh
        - 0.19 * (peak_total_heat_kw - peak_space_heat_kw)
        - 0.0269 * is_rad * peak_heat_elec_equiv_kw
    )
    branch4 = (
        -9.521
        + 1.3041 * peak_heat_elec_equiv_kw
        - 0.000111 * total_heat_elec_equiv_kwh
        - 0.1757 * (peak_total_heat_kw - peak_space_heat_kw)
        - 0.0576 * is_rad * peak_heat_elec_equiv_kw
    )

    inferred_raw = np.maximum(
        0.0,
        np.where(
            (total_heat_energy_kwh - total_heat_elec_equiv_kwh) < 1050.0,
            branch1,
            np.where(
                peak_heat_elec_equiv_kw < 8.0,
                branch2,
                np.where(peak_heat_elec_equiv_kw < 30.0, branch3, branch4),
            ),
        ),
    )
    inferred_adj = inferred_raw * float(operation_factor)
    return inferred_raw, inferred_adj


# --------------------------------------------------------------------------- #
# ------------------- Zensus 2022 District Heating Loader ------------------- #
# --------------------------------------------------------------------------- #
def load_zensus_dh_lookup(csv_path, id_col, target_ids=None, zip_fallback_path=DEFAULT_ZENSUS_ZIP):
    """Load `Fernwaerme > 0` counts from a Zensus 2022 CSV file into a dict.

    If `csv_path` does not exist on disk (e.g. when only the 20.9 MB `.zip` archive
    is committed to Git to stay under GitHub's 100 MB file limit), automatically
    streams the matching CSV directly from `zip_fallback_path`.
    """
    if os.path.isfile(csv_path):
        df = pd.read_csv(
            csv_path,
            sep=";",
            usecols=[id_col, "Fernwaerme"],
            dtype=str,
        )
    elif zip_fallback_path and os.path.isfile(zip_fallback_path):
        target_basename = os.path.basename(csv_path)
        with zipfile.ZipFile(zip_fallback_path, "r") as zf:
            matches = [n for n in zf.namelist() if os.path.basename(n) == target_basename]
            if not matches:
                raise FileNotFoundError(
                    f"Could not find '{target_basename}' inside '{zip_fallback_path}'."
                )
            with zf.open(matches[0], "r") as f_in:
                df = pd.read_csv(
                    f_in,
                    sep=";",
                    usecols=[id_col, "Fernwaerme"],
                    dtype=str,
                )
    else:
        raise FileNotFoundError(
            f"Zensus CSV not found at '{csv_path}' and fallback ZIP not found at '{zip_fallback_path}'."
        )

    df = df[df["Fernwaerme"] != "–"]
    if target_ids is not None:
        df = df[df[id_col].isin(target_ids)]

    counts = pd.to_numeric(df["Fernwaerme"], errors="coerce").fillna(0).astype(int)
    valid = counts > 0
    return dict(zip(df.loc[valid, id_col], counts.loc[valid]))


# --------------------------------------------------------------------------- #
# ------------------- Per-Grid HDF5 Building Extractor ---------------------- #
# --------------------------------------------------------------------------- #
def _parse_filename_metadata(filename):
    """Fallback parser for `{grid_index}_{dso_short}_N{y}E{x}_{plz}_{kcid}_{bcid}...`."""
    stem = os.path.splitext(filename)[0]
    parts = stem.split("_")
    grid_index = parts[0] if parts else ""
    dso_short = ""
    plz = ""
    x_reg = np.nan
    y_reg = np.nan

    if len(parts) >= 4 and not re.match(r"^N\d+E\d+$", parts[1]):
        dso_short = parts[1]
        coord_tok = parts[2]
        plz = parts[3]
    elif len(parts) >= 3:
        coord_tok = parts[1]
        plz = parts[2]
    else:
        coord_tok = ""

    m = re.match(r"^N(\d+)E(\d+)$", coord_tok)
    if m:
        y_reg = float(m.group(1))
        x_reg = float(m.group(2))

    return grid_index, dso_short, plz, x_reg, y_reg


def _read_bus_in_service_from_net(h5_path):
    """Read per-bus `in_service` status from `/raw_data/net` pandapower JSON."""
    bus_in_service = {}
    try:
        with h5py.File(str(h5_path), "r") as f:
            if "raw_data/net" not in f:
                return bus_in_service
            net_json = f["raw_data/net"][()]
            if isinstance(net_json, bytes):
                net_json = net_json.decode("utf-8")
            data = json.loads(net_json)
            obj = data.get("_object", {})

            if "load" in obj:
                load_data = obj["load"]
                df_load = pd.read_json(
                    io.StringIO(load_data["_object"]), orient=load_data["orient"]
                )
                if "bus" in df_load.columns and "in_service" in df_load.columns:
                    # If any load on a bus is out of service, mark False
                    for b_id, in_srv in zip(df_load["bus"], df_load["in_service"]):
                        b_int = int(b_id)
                        bus_in_service[b_int] = bool(in_srv) and bus_in_service.get(b_int, True)

            if "bus" in obj:
                bus_data = obj["bus"]
                df_bus = pd.read_json(
                    io.StringIO(bus_data["_object"]), orient=bus_data["orient"]
                )
                if "in_service" in df_bus.columns:
                    for b_id, in_srv in df_bus["in_service"].items():
                        b_int = int(b_id)
                        if not bool(in_srv) or b_int not in bus_in_service:
                            bus_in_service[b_int] = bool(in_srv)
    except Exception:
        pass
    return bus_in_service


def extract_buildings_from_grid(task):
    """Worker function: extract all building rows and pre-URBS heat/HP metrics from one `.h5` file."""
    h5_path_str, operation_factor, res_area_share = task
    fname = os.path.basename(h5_path_str)

    try:
        with pd.HDFStore(h5_path_str, mode="r") as store:
            if "/raw_data/buildings" not in store:
                return ("error", fname, "Missing /raw_data/buildings")
            df_b = store["/raw_data/buildings"].copy()
            if df_b.empty:
                return ("empty", fname, None)

            df_region = store["/raw_data/region"] if "/raw_data/region" in store else None
            df_demand = store["/urbs_in/demand"] if "/urbs_in/demand" in store else None
            df_eff = store["/urbs_in/eff_factor"] if "/urbs_in/eff_factor" in store else None

        bus_in_service_map = _read_bus_in_service_from_net(h5_path_str)

        # Region metadata with filename fallback
        fn_gid, fn_dso, fn_plz, fn_x, fn_y = _parse_filename_metadata(fname)
        if df_region is not None:
            grid_index = str(df_region.get("grid_index", fn_gid))
            dso_short = str(df_region.get("dso_short", fn_dso)) if pd.notna(df_region.get("dso_short", np.nan)) else fn_dso
            plz = str(df_region.get("plz", fn_plz)).zfill(5)
            regio7 = int(df_region.get("regio7", -1)) if pd.notna(df_region.get("regio7", np.nan)) else -1
            reg_x = float(df_region.get("x", fn_x))
            reg_y = float(df_region.get("y", fn_y))
        else:
            grid_index, dso_short, plz, regio7, reg_x, reg_y = (
                fn_gid,
                fn_dso,
                str(fn_plz).zfill(5),
                -1,
                fn_x,
                fn_y,
            )

        # Floor areas
        area = pd.to_numeric(df_b["area"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        floors = pd.to_numeric(df_b["floors"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
        total_area = area * floors

        if "residential_floor_area" in df_b.columns:
            res_floor_area = (
                pd.to_numeric(df_b["residential_floor_area"], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
        else:
            res_floor_area = np.where(df_b.get("use", "") == "Residential", total_area, 0.0)

        if "nonresidential_floor_area" in df_b.columns:
            nonres_floor_area = (
                pd.to_numeric(df_b["nonresidential_floor_area"], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
        else:
            nonres_floor_area = np.where(df_b.get("use", "") != "Residential", total_area, 0.0)

        # Coordinates -> EPSG:3035 (x_3035, y_3035) and INSPIRE 100m / 1km cell IDs
        lat = pd.to_numeric(df_b["lat"], errors="coerce").to_numpy(dtype=np.float64)
        lon = pd.to_numeric(df_b["lon"], errors="coerce").to_numpy(dtype=np.float64)
        x_3035, y_3035 = wgs84_to_epsg3035(lat, lon)

        # Guard for legacy un-anchored synthetic grids (negative longitudes around -60 deg)
        if np.any(lon < 0.0) and np.isfinite(reg_x) and np.isfinite(reg_y):
            bad = lon < 0.0
            x_3035[bad] = reg_x + (x_3035[bad] - np.nanmean(x_3035[bad]))
            y_3035[bad] = reg_y + (y_3035[bad] - np.nanmean(y_3035[bad]))

        gitter_100m, gitter_1km = build_inspire_grid_ids(x_3035, y_3035)

        # Extract per-bus demand & COP metrics from /urbs_in/demand and /urbs_in/eff_factor
        buses = df_b["bus"].to_numpy()
        n_b = len(df_b)

        peak_elec_kw = np.zeros(n_b, dtype=np.float64)
        total_elec_kwh = np.zeros(n_b, dtype=np.float64)
        peak_sh_kw = np.zeros(n_b, dtype=np.float64)
        total_sh_kwh = np.zeros(n_b, dtype=np.float64)
        peak_wh_kw = np.zeros(n_b, dtype=np.float64)
        total_wh_kwh = np.zeros(n_b, dtype=np.float64)
        peak_tot_heat_kw = np.zeros(n_b, dtype=np.float64)
        total_heat_kwh = np.zeros(n_b, dtype=np.float64)
        peak_heat_elec_kw = np.zeros(n_b, dtype=np.float64)
        total_heat_elec_kwh = np.zeros(n_b, dtype=np.float64)

        if df_demand is not None and not df_demand.empty:
            lvl1 = df_demand.columns.get_level_values(1)

            def _extract_commodity(comm_name):
                mask = lvl1 == comm_name
                if not np.any(mask):
                    return None
                sub = df_demand.loc[:, mask].copy()
                sub.columns = sub.columns.get_level_values(0)
                return sub

            df_el = _extract_commodity("electricity")
            df_sh = _extract_commodity("space_heat")
            df_wh = _extract_commodity("water_heat")

            if df_el is not None:
                el_max = df_el.max(axis=0).to_dict()
                el_sum = df_el.sum(axis=0).to_dict()
                peak_elec_kw = np.array([el_max.get(b, 0.0) for b in buses], dtype=np.float64)
                total_elec_kwh = np.array([el_sum.get(b, 0.0) for b in buses], dtype=np.float64)

            if df_sh is not None:
                sh_max = df_sh.max(axis=0).to_dict()
                sh_sum = df_sh.sum(axis=0).to_dict()
                peak_sh_kw = np.array([sh_max.get(b, 0.0) for b in buses], dtype=np.float64)
                total_sh_kwh = np.array([sh_sum.get(b, 0.0) for b in buses], dtype=np.float64)

            if df_wh is not None:
                wh_max = df_wh.max(axis=0).to_dict()
                wh_sum = df_wh.sum(axis=0).to_dict()
                peak_wh_kw = np.array([wh_max.get(b, 0.0) for b in buses], dtype=np.float64)
                total_wh_kwh = np.array([wh_sum.get(b, 0.0) for b in buses], dtype=np.float64)

            if df_sh is not None and df_wh is not None:
                df_th = df_sh.add(df_wh, fill_value=0.0)
            elif df_sh is not None:
                df_th = df_sh
            elif df_wh is not None:
                df_th = df_wh
            else:
                df_th = None

            if df_th is not None:
                th_max = df_th.max(axis=0).to_dict()
                th_sum = df_th.sum(axis=0).to_dict()
                peak_tot_heat_kw = np.array([th_max.get(b, 0.0) for b in buses], dtype=np.float64)
                total_heat_kwh = np.array([th_sum.get(b, 0.0) for b in buses], dtype=np.float64)

                if df_eff is not None and not df_eff.empty:
                    cop_mask = df_eff.columns.get_level_values(1) == "heatpump_air"
                    if np.any(cop_mask):
                        df_cop = df_eff.loc[:, cop_mask].copy()
                        df_cop.columns = df_cop.columns.get_level_values(0)
                        common = df_th.columns.intersection(df_cop.columns)
                        if len(common) > 0:
                            valid_cop = df_cop[common].where(df_cop[common] > 0.0)
                            df_eq = df_th[common].div(valid_cop)
                            eq_max = df_eq.max(axis=0).fillna(0.0).to_dict()
                            eq_sum = df_eq.sum(axis=0).fillna(0.0).to_dict()
                            peak_heat_elec_kw = np.array(
                                [eq_max.get(b, 0.0) for b in buses], dtype=np.float64
                            )
                            total_heat_elec_kwh = np.array(
                                [eq_sum.get(b, 0.0) for b in buses], dtype=np.float64
                            )

        # Specific heat demand: Nutzwaermenergie / (Flaeche * floors)
        with np.errstate(divide="ignore", invalid="ignore"):
            spec_heat_kwh_m2 = np.where(
                total_area > 0.0, total_heat_kwh / total_area, 0.0
            )

        # LV connection status (`in_service`)
        if bus_in_service_map:
            in_service = np.array(
                [bool(bus_in_service_map.get(int(b), True)) for b in buses], dtype=bool
            )
        else:
            # Fallback to MV disconnection threshold rule if net JSON lacked load/bus status
            mv_limit = np.where(res_floor_area == 0.0, 100.0, 250.0)
            in_service = peak_elec_kw <= mv_limit

        is_active_lv = in_service & (total_heat_kwh > 0.0) & (total_area > 0.0)
        is_residential_70 = res_floor_area >= (float(res_area_share) * total_area - 1e-9)

        # Inferred installed HP+HR capacity (kW) & operation-factor adjusted capacity (kW)
        heating_type_col = (
            df_b["heating_type"]
            if "heating_type" in df_b.columns
            else pd.Series(["radiator"] * n_b)
        )
        inf_raw_kw, inf_adj_kw = infer_installed_hp_hr_capacity_kw(
            total_heat_energy_kwh=total_heat_kwh,
            total_heat_elec_equiv_kwh=total_heat_elec_kwh,
            peak_total_heat_kw=peak_tot_heat_kw,
            peak_space_heat_kw=peak_sh_kw,
            peak_water_heat_kw=peak_wh_kw,
            peak_heat_elec_equiv_kw=peak_heat_elec_kw,
            heating_type_series=heating_type_col,
            operation_factor=operation_factor,
        )
        # Disconnected MV / zero-heat buildings have 0 LV HP capacity
        inf_raw_kw = np.where(is_active_lv, inf_raw_kw, 0.0)
        inf_adj_kw = np.where(is_active_lv, inf_adj_kw, 0.0)

        out = pd.DataFrame(
            {
                "dso_short": dso_short,
                "grid_index": grid_index,
                "grid_filename": fname,
                "plz": plz,
                "regio7": regio7,
                "bus": pd.to_numeric(df_b["bus"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64),
                "vertice_id": (
                    pd.to_numeric(df_b["vertice_id"], errors="coerce").to_numpy(dtype=np.float64)
                    if "vertice_id" in df_b.columns
                    else np.full(n_b, np.nan, dtype=np.float64)
                ),
                "type": df_b["type"].fillna("").astype(str).to_numpy() if "type" in df_b.columns else np.full(n_b, "", dtype=object),
                "use": df_b["use"].fillna("").astype(str).to_numpy() if "use" in df_b.columns else np.full(n_b, "", dtype=object),
                "constructi": df_b["constructi"].fillna("").astype(str).to_numpy() if "constructi" in df_b.columns else np.full(n_b, "", dtype=object),
                "retrofit": (
                    pd.to_numeric(df_b["retrofit"], errors="coerce").to_numpy(dtype=np.float64)
                    if "retrofit" in df_b.columns
                    else np.full(n_b, np.nan, dtype=np.float64)
                ),
                "heating_type": heating_type_col.fillna("").astype(str).to_numpy(),
                "houses_per_building": (
                    pd.to_numeric(df_b["houses_per_building"], errors="coerce").to_numpy(dtype=np.float64)
                    if "houses_per_building" in df_b.columns
                    else np.full(n_b, np.nan, dtype=np.float64)
                ),
                "occupants": (
                    pd.to_numeric(df_b["occupants"], errors="coerce").to_numpy(dtype=np.float64)
                    if "occupants" in df_b.columns
                    else np.full(n_b, np.nan, dtype=np.float64)
                ),
                "area": area,
                "floors": floors,
                "total_area": total_area,
                "residential_floor_area": res_floor_area,
                "nonresidential_floor_area": nonres_floor_area,
                "is_residential_70pct": is_residential_70,
                "lat": lat,
                "lon": lon,
                "x_3035": x_3035,
                "y_3035": y_3035,
                "gitter_id_100m": gitter_100m,
                "gitter_id_1km": gitter_1km,
                "in_service": in_service,
                "peak_elec_load_kw": peak_elec_kw,
                "total_elec_energy_kwh": total_elec_kwh,
                "peak_space_heat_load_kw": peak_sh_kw,
                "total_space_heat_energy_kwh": total_sh_kwh,
                "peak_water_heat_load_kw": peak_wh_kw,
                "total_water_heat_energy_kwh": total_wh_kwh,
                "peak_total_heat_load_kw": peak_tot_heat_kw,
                "total_heat_demand_kwh": total_heat_kwh,
                "Nutzwärmenergie/(Fläche*floors)": spec_heat_kwh_m2,
                "peak_heat_elec_equiv_kw": peak_heat_elec_kw,
                "total_heat_elec_equiv_kwh": total_heat_elec_kwh,
                "inferred_hp_hr_cap_kw": inf_raw_kw,
                "inferred_hp_hr_cap_adj_kw": inf_adj_kw,
                "heat_source_assignment": np.where(is_active_lv, STATUS_HP, STATUS_MV),
            }
        )
        return ("ok", fname, out)
    except Exception as exc:
        return ("error", fname, f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# ----------------- Core 3-Loop DH x HP Assignment Algorithm ---------------- #
# --------------------------------------------------------------------------- #
def _run_raster_loop(
    df,
    raster_col,
    zensus_lookup,
    connect_label,
    reject_label,
    prior_dh_statuses,
    w1,
    w2,
    w3,
    imperfection_prob,
    min_dist_m,
    rng,
    norm_percentile=DEFAULT_NORM_PERCENTILE,
):
    """Execute Loop 1 (100m rasters) or Loop 2 (1km rasters) in-place on `df`.

    Returns summary statistics dict for the loop.
    """
    status_arr = df["heat_source_assignment"].to_numpy(copy=True)
    x_arr = df["x_3035"].to_numpy(dtype=np.float64)
    y_arr = df["y_3035"].to_numpy(dtype=np.float64)
    q_arr = df["total_heat_demand_kwh"].to_numpy(dtype=np.float64)
    q_spec_arr = df["Nutzwärmenergie/(Fläche*floors)"].to_numpy(dtype=np.float64)
    is_res_arr = df["is_residential_70pct"].to_numpy(dtype=bool)
    is_active_lv = status_arr != STATUS_MV

    # Group active LV building row positions by raster ID
    active_positions = np.flatnonzero(is_active_lv)
    raster_series = df[raster_col].iloc[active_positions]
    groups = raster_series.groupby(raster_series, sort=True).groups

    rasters_with_target = 0
    total_target_connections = 0
    newly_connected = 0
    newly_rejected = 0

    for raster_id, group_index in groups.items():
        target_conn = int(zensus_lookup.get(raster_id, 0))
        if target_conn <= 0:
            continue

        area_pos = group_index.to_numpy(dtype=np.int64)

        # Count buildings in this raster already connected to DH in an earlier loop
        if prior_dh_statuses:
            dh_mask = np.isin(status_arr[area_pos], list(prior_dh_statuses))
            dh_pos = list(area_pos[dh_mask])
            synthetic_connections = len(dh_pos)
        else:
            dh_pos = []
            synthetic_connections = 0

        if synthetic_connections >= target_conn:
            continue

        rasters_with_target += 1
        total_target_connections += target_conn

        # Eligible candidates: active LV buildings with residential_floor_area >= 0.7 * total_area
        # and still assigned to "HP" (neither connected nor rejected)
        cand_mask = (status_arr[area_pos] == STATUS_HP) & is_res_arr[area_pos]
        cand_pos = list(area_pos[cand_mask])
        if not cand_pos:
            continue

        # Reference scales across all active LV buildings in this raster area
        # (95th percentile by default, capped at 1.0 so extreme outliers do not crush Terms 2 & 3)
        q_area = q_arr[area_pos]
        q_spec_area = q_spec_arr[area_pos]
        q_ref = float(np.percentile(q_area, norm_percentile)) if norm_percentile < 100.0 else float(np.max(q_area))
        if q_ref <= 0.0:
            q_ref = float(np.max(q_area))
        q_spec_ref = float(np.percentile(q_spec_area, norm_percentile)) if norm_percentile < 100.0 else float(np.max(q_spec_area))
        if q_spec_ref <= 0.0:
            q_spec_ref = float(np.max(q_spec_area))
        if q_ref <= 0.0 or q_spec_ref <= 0.0:
            continue

        while synthetic_connections < target_conn and len(cand_pos) > 0:
            c_idx = np.asarray(cand_pos, dtype=np.int64)
            static_score = (
                w2 * np.minimum(1.0, q_arr[c_idx] / q_ref)
                + w3 * np.minimum(1.0, q_spec_arr[c_idx] / q_spec_ref)
            )

            if len(dh_pos) > 0:
                dh_idx = np.asarray(dh_pos, dtype=np.int64)
                # Pairwise distance matrix inside raster: (n_cand, n_dh)
                dx = x_arr[c_idx, None] - x_arr[None, dh_idx]
                dy = y_arr[c_idx, None] - y_arr[None, dh_idx]
                d_i = np.min(np.hypot(dx, dy), axis=1)
                d_i = np.maximum(min_dist_m, d_i)
                d_min = float(np.min(d_i))
                s_scores = w1 * (d_min / d_i) + static_score
            else:
                # Seeding: no building connected to DH in this raster yet -> distance term = 0
                s_scores = static_score

            # Sort candidates descending by suitability S_i (tie-break by heat demand Q_i descending)
            order = np.lexsort((c_idx, -q_arr[c_idx], -s_scores))

            connected_one = False
            consumed_count = 0
            for ord_pos in order:
                b_pos = int(c_idx[ord_pos])
                consumed_count += 1
                if rng.random() < imperfection_prob:
                    status_arr[b_pos] = connect_label
                    dh_pos.append(b_pos)
                    synthetic_connections += 1
                    newly_connected += 1
                    connected_one = True
                    break
                else:
                    status_arr[b_pos] = reject_label
                    newly_rejected += 1

            # Remove all processed candidates (both the rejected ones and the newly connected one)
            processed_set = set(int(c_idx[order[i]]) for i in range(consumed_count))
            cand_pos = [p for p in cand_pos if p not in processed_set]

            if not connected_one:
                # All remaining candidates in this raster were rejected
                break

    df["heat_source_assignment"] = status_arr
    return {
        "rasters_entered": rasters_with_target,
        "zensus_target_sum": total_target_connections,
        "connected": newly_connected,
        "rejected": newly_rejected,
    }


def _run_loop3_dso_capacity(
    df,
    target_cap_mw,
    w1,
    w2,
    w3,
    imperfection_prob,
    batch_size_x,
    min_dist_m,
    rng,
    norm_percentile=DEFAULT_NORM_PERCENTILE,
):
    """Execute Loop 3 across the entire DSO until inferred HP+HR capacity <= target_cap_mw.

    Uses a 2D KD-Tree (`scipy.spatial.cKDTree`) for the initial nearest-DH distances
    from Loops 1 & 2, followed by exact incremental distance updates against each
    newly connected batch of up to `batch_size_x` buildings.
    """
    status_arr = df["heat_source_assignment"].to_numpy(copy=True)
    x_arr = df["x_3035"].to_numpy(dtype=np.float64)
    y_arr = df["y_3035"].to_numpy(dtype=np.float64)
    q_arr = df["total_heat_demand_kwh"].to_numpy(dtype=np.float64)
    q_spec_arr = df["Nutzwärmenergie/(Fläche*floors)"].to_numpy(dtype=np.float64)
    cap_adj_arr = df["inferred_hp_hr_cap_adj_kw"].to_numpy(dtype=np.float64)

    # All active LV buildings NOT connected to DH (i.e. "HP" + rejected in Loops 1 & 2) have HP
    has_hp_mask = np.isin(status_arr, list(HP_ACTIVE_STATUSES))
    initial_hp_hr_cap_kw = float(np.sum(cap_adj_arr[has_hp_mask]))
    current_hp_hr_cap_kw = initial_hp_hr_cap_kw
    target_cap_kw = float(target_cap_mw) * 1000.0

    # Candidates for Loop 3: all remaining "HP" active LV buildings (residential AND non-residential)
    cand_indices = np.flatnonzero(status_arr == STATUS_HP)
    n_cand = len(cand_indices)

    if current_hp_hr_cap_kw <= target_cap_kw or n_cand == 0:
        return {
            "initial_hp_hr_mw": initial_hp_hr_cap_kw / 1000.0,
            "target_hp_hr_mw": float(target_cap_mw),
            "final_hp_hr_mw": current_hp_hr_cap_kw / 1000.0,
            "connected": 0,
            "rejected": 0,
            "iterations": 0,
        }

    # Reference scales across all active LV buildings in the DSO
    # (95th percentile by default, capped at 1.0 so extreme outliers do not crush Terms 2 & 3)
    active_lv_mask = status_arr != STATUS_MV
    q_active = q_arr[active_lv_mask]
    q_spec_active = q_spec_arr[active_lv_mask]
    q_ref = float(np.percentile(q_active, norm_percentile)) if norm_percentile < 100.0 else float(np.max(q_active))
    if q_ref <= 0.0:
        q_ref = float(np.max(q_active))
    q_spec_ref = float(np.percentile(q_spec_active, norm_percentile)) if norm_percentile < 100.0 else float(np.max(q_spec_active))
    if q_spec_ref <= 0.0:
        q_spec_ref = float(np.max(q_spec_active))

    cand_x = x_arr[cand_indices]
    cand_y = y_arr[cand_indices]
    cand_q = q_arr[cand_indices]
    cand_cap_kw = cap_adj_arr[cand_indices]

    # Pre-compute static Terms 2 & 3 once for all Loop 3 candidates (capped at 1.0)
    static_s = (
        w2 * np.minimum(1.0, cand_q / max(q_ref, 1e-12))
        + w3 * np.minimum(1.0, q_spec_arr[cand_indices] / max(q_spec_ref, 1e-12))
    )

    # Compute initial nearest-DH distance d_i from all DH buildings connected in Loops 1 & 2
    prior_dh_indices = np.flatnonzero(np.isin(status_arr, [STATUS_DH_L1, STATUS_DH_L2]))
    if len(prior_dh_indices) > 0:
        dh_coords = np.column_stack((x_arr[prior_dh_indices], y_arr[prior_dh_indices]))
        cand_coords = np.column_stack((cand_x, cand_y))
        tree = cKDTree(dh_coords)
        d_cand, _ = tree.query(cand_coords, k=1, workers=-1)
        d_cand = np.maximum(min_dist_m, np.asarray(d_cand, dtype=np.float64))
        has_dh_seed = True
    else:
        d_cand = np.full(n_cand, np.inf, dtype=np.float64)
        has_dh_seed = False

    alive = np.ones(n_cand, dtype=bool)
    newly_connected = 0
    newly_rejected = 0
    iterations = 0
    batch_size_x = max(1, int(batch_size_x))
    prev_d_min = None
    s_all = np.empty(n_cand, dtype=np.float64)
    t_loop3 = time.perf_counter()

    while current_hp_hr_cap_kw > target_cap_kw and np.any(alive):
        iterations += 1
        active_pos = np.flatnonzero(alive)
        n_active = len(active_pos)

        if has_dh_seed:
            d_min = float(np.min(d_cand[active_pos]))
            if prev_d_min != d_min:
                s_all[active_pos] = w1 * (d_min / d_cand[active_pos]) + static_s[active_pos]
                prev_d_min = d_min
            s_active = s_all[active_pos]
        else:
            s_active = static_s[active_pos]

        # Pull top candidate chunk in O(N) via argpartition
        chunk_k = min(n_active, max(batch_size_x * 4, 64))
        if chunk_k < n_active:
            top_rel = np.argpartition(s_active, -chunk_k)[-chunk_k:]
            top_order = top_rel[
                np.lexsort(
                    (
                        cand_indices[active_pos[top_rel]],
                        -cand_q[active_pos[top_rel]],
                        -s_active[top_rel],
                    )
                )
            ]
        else:
            top_order = np.lexsort(
                (cand_indices[active_pos], -cand_q[active_pos], -s_active)
            )

        batch_new_coords = []
        connected_in_batch = 0

        for rel_idx in top_order:
            c_pos = int(active_pos[rel_idx])
            df_row_idx = int(cand_indices[c_pos])
            alive[c_pos] = False

            if rng.random() < imperfection_prob:
                status_arr[df_row_idx] = STATUS_DH_L3
                current_hp_hr_cap_kw -= float(cand_cap_kw[c_pos])
                batch_new_coords.append((cand_x[c_pos], cand_y[c_pos]))
                connected_in_batch += 1
                newly_connected += 1
                if connected_in_batch >= batch_size_x or current_hp_hr_cap_kw <= target_cap_kw:
                    break
            else:
                # Rejected building remains on HP (does not reduce DSO HP+HR capacity)
                status_arr[df_row_idx] = STATUS_REJ_L3
                newly_rejected += 1

        # Exact bounding-box filtered distance update against the newly connected batch
        if batch_new_coords and current_hp_hr_cap_kw > target_cap_kw and np.any(alive):
            bx = [pt[0] for pt in batch_new_coords]
            by = [pt[1] for pt in batch_new_coords]
            bx0, bx1, by0, by1 = min(bx), max(bx), min(by), max(by)
            upd_mask = (
                alive
                & (d_cand > min_dist_m)
                & (cand_x >= bx0 - d_cand)
                & (cand_x <= bx1 + d_cand)
                & (cand_y >= by0 - d_cand)
                & (cand_y <= by1 + d_cand)
            )
            rem_pos = np.flatnonzero(upd_mask)
            if len(rem_pos) > 0:
                rx = cand_x[rem_pos]
                ry = cand_y[rem_pos]
                cur_d = d_cand[rem_pos]
                for nx, ny in batch_new_coords:
                    dist_new = np.maximum(min_dist_m, np.hypot(rx - nx, ry - ny))
                    cur_d = np.minimum(cur_d, dist_new)
                d_cand[rem_pos] = cur_d
                if prev_d_min is not None:
                    s_all[rem_pos] = w1 * (prev_d_min / cur_d) + static_s[rem_pos]
            has_dh_seed = True

        if iterations % 5000 == 0:
            print(
                f"    [Loop 3 progress] iter={iterations:,} | "
                f"HP+HR={current_hp_hr_cap_kw / 1000.0:.2f}/{target_cap_mw:.2f} MW | "
                f"connected={newly_connected:,} ({time.perf_counter() - t_loop3:.1f}s)...",
                flush=True,
            )

    df["heat_source_assignment"] = status_arr
    return {
        "initial_hp_hr_mw": initial_hp_hr_cap_kw / 1000.0,
        "target_hp_hr_mw": float(target_cap_mw),
        "final_hp_hr_mw": current_hp_hr_cap_kw / 1000.0,
        "connected": newly_connected,
        "rejected": newly_rejected,
        "iterations": iterations,
    }


# --------------------------------------------------------------------------- #
# --------------------- Output Writers & Summary Reporter ------------------- #
# --------------------------------------------------------------------------- #
def _write_xlsx_safely(df, xlsx_path, max_rows_per_sheet=1_000_000, chunk_rows=25_000):
    """Stream `df` to `.xlsx` via `openpyxl` `write_only=True` mode (O(1) memory),
    splitting across multiple sheets if `len(df) > max_rows_per_sheet`.
    """
    import openpyxl

    wb = openpyxl.Workbook(write_only=True)
    n_rows = len(df)
    header = [str(c) for c in df.columns]

    if n_rows <= max_rows_per_sheet:
        specs = [("Buildings", 0, n_rows)]
    else:
        n_parts = (n_rows + max_rows_per_sheet - 1) // max_rows_per_sheet
        specs = [
            (
                f"Buildings_Part{i + 1}",
                i * max_rows_per_sheet,
                min(n_rows, (i + 1) * max_rows_per_sheet),
            )
            for i in range(n_parts)
        ]

    float_cols = {
        c for c in df.columns if pd.api.types.is_float_dtype(df[c].dtype)
    }

    for sheet_name, s_start, s_end in specs:
        ws = wb.create_sheet(title=sheet_name)
        ws.append(header)
        for c_start in range(s_start, s_end, chunk_rows):
            c_end = min(s_end, c_start + chunk_rows)
            sub = df.iloc[c_start:c_end]
            col_lists = []
            for col_name in df.columns:
                vals = sub[col_name].tolist()
                if col_name in float_cols:
                    vals = [None if (v != v) else v for v in vals]
                col_lists.append(vals)
            for row_tuple in zip(*col_lists):
                ws.append(list(row_tuple))

    wb.save(str(xlsx_path))
    wb.close()


def process_single_dso(
    dso_short,
    h5_files,
    output_dir,
    zensus_100m_all,
    zensus_1km_all,
    n_cpu=1,
    target_mw_override=None,
    w1=DEFAULT_W1,
    w2=DEFAULT_W2,
    w3=DEFAULT_W3,
    imperfection_prob=DEFAULT_IMPERFECTION_PROB,
    res_area_share=DEFAULT_RES_AREA_SHARE,
    operation_factor=DEFAULT_OPERATION_FACTOR,
    loop3_batch_size=DEFAULT_LOOP3_BATCH_SIZE,
    min_dist_m=DEFAULT_MIN_DIST_M,
    norm_percentile=DEFAULT_NORM_PERCENTILE,
    seed=DEFAULT_SEED,
    output_formats=("xlsx",),
):
    """Run parallel HDF5 building extraction + Loops 1, 2, and 3 for one DSO."""
    t_dso_start = time.perf_counter()
    n_grids = len(h5_files)
    target_mw = (
        float(target_mw_override)
        if target_mw_override is not None
        else float(DSO_TARGET_HP_HR_MW.get(dso_short, 0.0))
    )

    print(
        f"\n{'=' * 76}\n"
        f"DSO: {dso_short} | Grids: {n_grids} | Target 2045 HP+HR Capacity: {target_mw:.2f} MW\n"
        f"Weights: w1={w1}, w2={w2}, w3={w3} | Norm percentile: p{norm_percentile:g} (capped at 1.0) | "
        f"min_dist_m={min_dist_m:g}m\n"
        f"Imperfection prob: {imperfection_prob:.2f} | "
        f"Operation factor: {operation_factor} | Loop 3 batch x={loop3_batch_size}\n"
        f"{'=' * 76}",
        flush=True,
    )

    # ---- Step A: Parallel HDF5 extraction ---- #
    t0 = time.perf_counter()
    tasks = [(str(p), operation_factor, res_area_share) for p in h5_files]
    dfs = []
    errors = []

    n_workers = max(1, min(int(n_cpu), n_grids))
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(extract_buildings_from_grid, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futures), start=1):
                status, fname, payload = fut.result()
                if status == "ok":
                    dfs.append(payload)
                elif status == "error":
                    errors.append((fname, payload))
                if idx % 2000 == 0 or idx == n_grids:
                    print(
                        f"  [Extract] {idx}/{n_grids} grids read ({time.perf_counter() - t0:.1f}s)...",
                        flush=True,
                    )
    else:
        for idx, t in enumerate(tasks, start=1):
            status, fname, payload = extract_buildings_from_grid(t)
            if status == "ok":
                dfs.append(payload)
            elif status == "error":
                errors.append((fname, payload))
            if idx % 500 == 0 or idx == n_grids:
                print(
                    f"  [Extract] {idx}/{n_grids} grids read ({time.perf_counter() - t0:.1f}s)...",
                    flush=True,
                )

    if errors:
        print(f"  WARNING: {len(errors)} grid file(s) failed extraction (first 5: {errors[:5]})", file=sys.stderr)

    if not dfs:
        print(f"  ERROR: No building rows extracted for DSO '{dso_short}'.", file=sys.stderr)
        return None

    df = pd.concat(dfs, ignore_index=True)
    del dfs
    gc.collect()

    # Sort deterministically by grid_index, bus, vertice_id so RNG sampling is 100% reproducible
    df.sort_values(
        by=["grid_index", "bus", "vertice_id"],
        ascending=[True, True, True],
        inplace=True,
        kind="mergesort",
    )
    df.reset_index(drop=True, inplace=True)
    print(
        f"  Extracted {len(df):,} buildings from {n_grids - len(errors):,} grids in {time.perf_counter() - t0:.2f}s.",
        flush=True,
    )

    return _run_loops_and_save_dso(
        df=df,
        dso_short=dso_short,
        n_grids_ok=n_grids - len(errors),
        output_dir=output_dir,
        zensus_100m_all=zensus_100m_all,
        zensus_1km_all=zensus_1km_all,
        target_mw=target_mw,
        w1=w1,
        w2=w2,
        w3=w3,
        imperfection_prob=imperfection_prob,
        operation_factor=operation_factor,
        loop3_batch_size=loop3_batch_size,
        min_dist_m=min_dist_m,
        norm_percentile=norm_percentile,
        seed=seed,
        output_formats=output_formats,
        t_dso_start=t_dso_start,
    )


def _run_loops_and_save_dso(
    df,
    dso_short,
    n_grids_ok,
    output_dir,
    zensus_100m_all,
    zensus_1km_all,
    target_mw,
    w1=DEFAULT_W1,
    w2=DEFAULT_W2,
    w3=DEFAULT_W3,
    imperfection_prob=DEFAULT_IMPERFECTION_PROB,
    operation_factor=DEFAULT_OPERATION_FACTOR,
    loop3_batch_size=DEFAULT_LOOP3_BATCH_SIZE,
    min_dist_m=DEFAULT_MIN_DIST_M,
    norm_percentile=DEFAULT_NORM_PERCENTILE,
    seed=DEFAULT_SEED,
    output_formats=("xlsx",),
    t_dso_start=None,
):
    """Execute Zensus cell matching, Loops 1-3, and output writing on an extracted DSO DataFrame."""
    if t_dso_start is None:
        t_dso_start = time.perf_counter()

    # ---- Step B: Filter pre-loaded Zensus 2022 100m and 1km counts for cells in this DSO ---- #
    unique_100m = set(df["gitter_id_100m"].unique())
    unique_1km = set(df["gitter_id_1km"].unique())
    zensus_100m = {k: zensus_100m_all[k] for k in unique_100m if k in zensus_100m_all}
    zensus_1km = {k: zensus_1km_all[k] for k in unique_1km if k in zensus_1km_all}
    print(
        f"  Matched Zensus cells for {dso_short} "
        f"(100m cells with DH>0: {len(zensus_100m):,}/{len(unique_100m):,}; "
        f"1km cells with DH>0: {len(zensus_1km):,}/{len(unique_1km):,}).",
        flush=True,
    )

    rng = np.random.default_rng(seed)

    # ---- Step C: Loop 1 (100m x 100m rasters) ---- #
    t_l1 = time.perf_counter()
    stats_l1 = _run_raster_loop(
        df=df,
        raster_col="gitter_id_100m",
        zensus_lookup=zensus_100m,
        connect_label=STATUS_DH_L1,
        reject_label=STATUS_REJ_L1,
        prior_dh_statuses=None,
        w1=w1,
        w2=w2,
        w3=w3,
        imperfection_prob=imperfection_prob,
        min_dist_m=min_dist_m,
        rng=rng,
        norm_percentile=norm_percentile,
    )
    print(
        f"  [Loop 1 - 100m] Finished in {time.perf_counter() - t_l1:.2f}s | "
        f"Rasters: {stats_l1['rasters_entered']:,} | Zensus target: {stats_l1['zensus_target_sum']:,} | "
        f"Connected: {stats_l1['connected']:,} | Rejected: {stats_l1['rejected']:,}",
        flush=True,
    )

    # ---- Step D: Loop 2 (1km x 1km rasters) ---- #
    t_l2 = time.perf_counter()
    stats_l2 = _run_raster_loop(
        df=df,
        raster_col="gitter_id_1km",
        zensus_lookup=zensus_1km,
        connect_label=STATUS_DH_L2,
        reject_label=STATUS_REJ_L2,
        prior_dh_statuses={STATUS_DH_L1},
        w1=w1,
        w2=w2,
        w3=w3,
        imperfection_prob=imperfection_prob,
        min_dist_m=min_dist_m,
        rng=rng,
        norm_percentile=norm_percentile,
    )
    print(
        f"  [Loop 2 - 1km ] Finished in {time.perf_counter() - t_l2:.2f}s | "
        f"Rasters: {stats_l2['rasters_entered']:,} | Zensus target: {stats_l2['zensus_target_sum']:,} | "
        f"Connected: {stats_l2['connected']:,} | Rejected: {stats_l2['rejected']:,}",
        flush=True,
    )

    # ---- Step E: Loop 3 (DSO-wide HP+HR installed capacity target) ---- #
    t_l3 = time.perf_counter()
    stats_l3 = _run_loop3_dso_capacity(
        df=df,
        target_cap_mw=target_mw,
        w1=w1,
        w2=w2,
        w3=w3,
        imperfection_prob=imperfection_prob,
        batch_size_x=loop3_batch_size,
        min_dist_m=min_dist_m,
        rng=rng,
        norm_percentile=norm_percentile,
    )
    print(
        f"  [Loop 3 - DSO ] Finished in {time.perf_counter() - t_l3:.2f}s | "
        f"Iterations: {stats_l3['iterations']:,} | "
        f"HP+HR Cap: {stats_l3['initial_hp_hr_mw']:.3f} MW -> {stats_l3['final_hp_hr_mw']:.3f} MW "
        f"(Target: {stats_l3['target_hp_hr_mw']:.3f} MW) | "
        f"Connected: {stats_l3['connected']:,} | Rejected: {stats_l3['rejected']:,}",
        flush=True,
    )

    # ---- Step F: Summary & Saving ---- #
    os.makedirs(output_dir, exist_ok=True)
    counts = df["heat_source_assignment"].value_counts().to_dict()
    total_b = len(df)
    active_lv_b = int((df["heat_source_assignment"] != STATUS_MV).sum())
    total_dh_b = sum(counts.get(s, 0) for s in DH_STATUSES)
    total_hp_b = sum(counts.get(s, 0) for s in HP_ACTIVE_STATUSES)
    dh_share_active_pct = (100.0 * total_dh_b / active_lv_b) if active_lv_b > 0 else 0.0

    print(f"\n  --- Final Assignment Breakdown for {dso_short} ---")
    for label in [
        STATUS_HP,
        STATUS_REJ_L1,
        STATUS_REJ_L2,
        STATUS_REJ_L3,
        STATUS_DH_L1,
        STATUS_DH_L2,
        STATUS_DH_L3,
        STATUS_MV,
    ]:
        c = int(counts.get(label, 0))
        pct_all = (100.0 * c / total_b) if total_b > 0 else 0.0
        print(f"    {label:<34}: {c:>9,} ({pct_all:6.2f}%)")
    print(
        f"    {'Total Active LV connected to DH':<34}: {total_dh_b:>9,} / {active_lv_b:,} ({dh_share_active_pct:6.2f}%)"
    )
    print(
        f"    {'Total Active LV remaining on HP':<34}: {total_hp_b:>9,} / {active_lv_b:,} ({100.0 - dh_share_active_pct:6.2f}%)",
        flush=True,
    )

    base_stem = os.path.join(output_dir, f"{dso_short}_buildings_DH_HP_assignment")
    saved_paths = []

    if "csv" in output_formats:
        csv_path = f"{base_stem}.csv"
        tmp_csv = f"{base_stem}.inprogress.csv"
        df.to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, csv_path)
        saved_paths.append(csv_path)

    if "csv.gz" in output_formats:
        gz_path = f"{base_stem}.csv.gz"
        tmp_gz = f"{base_stem}.inprogress.csv.gz"
        df.to_csv(tmp_gz, index=False, compression="gzip")
        os.replace(tmp_gz, gz_path)
        saved_paths.append(gz_path)

    if "xlsx" in output_formats:
        xlsx_path = f"{base_stem}.xlsx"
        tmp_xlsx = f"{base_stem}.inprogress.xlsx"
        _write_xlsx_safely(df, tmp_xlsx)
        os.replace(tmp_xlsx, xlsx_path)
        saved_paths.append(xlsx_path)

    if "h5" in output_formats:
        h5_out = f"{base_stem}.h5"
        tmp_h5 = f"{base_stem}.inprogress.h5"
        with pd.HDFStore(tmp_h5, mode="w", complevel=5, complib="blosc") as store:
            store.put("buildings", df, format="fixed")
        os.replace(tmp_h5, h5_out)
        saved_paths.append(h5_out)

    # Save vertical 2-column summary Excel file (<DSO>_DH_HP_summary.xlsx)
    summary_row = {
        "dso_short": dso_short,
        "n_grids": n_grids_ok,
        "total_buildings": total_b,
        "active_lv_buildings": active_lv_b,
        "mv_buildings": int(counts.get(STATUS_MV, 0)),
        "hp_unprocessed": int(counts.get(STATUS_HP, 0)),
        "rejected_loop1": int(counts.get(STATUS_REJ_L1, 0)),
        "rejected_loop2": int(counts.get(STATUS_REJ_L2, 0)),
        "rejected_loop3": int(counts.get(STATUS_REJ_L3, 0)),
        "dh_loop1": int(counts.get(STATUS_DH_L1, 0)),
        "dh_loop2": int(counts.get(STATUS_DH_L2, 0)),
        "dh_loop3": int(counts.get(STATUS_DH_L3, 0)),
        "total_dh_buildings": total_dh_b,
        "total_hp_buildings": total_hp_b,
        "dh_share_of_active_lv_pct": round(dh_share_active_pct, 4),
        "initial_hp_hr_cap_adj_mw": round(stats_l3["initial_hp_hr_mw"], 4),
        "target_hp_hr_cap_mw": round(stats_l3["target_hp_hr_mw"], 4),
        "final_hp_hr_cap_adj_mw": round(stats_l3["final_hp_hr_mw"], 4),
        "wall_seconds": round(time.perf_counter() - t_dso_start, 2),
    }
    summary_path = os.path.join(output_dir, f"{dso_short}_DH_HP_summary.xlsx")
    tmp_summary = os.path.join(output_dir, f"{dso_short}_DH_HP_summary.inprogress.xlsx")
    df_summary_vert = pd.DataFrame(
        list(summary_row.items()), columns=["Metric", "Value"]
    )
    df_summary_vert.to_excel(tmp_summary, sheet_name="Summary", index=False)
    os.replace(tmp_summary, summary_path)

    print(
        f"  Saved {dso_short} outputs ({time.perf_counter() - t_dso_start:.2f}s total): "
        f"{', '.join(saved_paths)} | Summary: {summary_path}",
        flush=True,
    )
    return summary_row


# --------------------------------------------------------------------------- #
# ---------------- Pre-Extracted Table Loader (--from-table) ---------------- #
# --------------------------------------------------------------------------- #
_TABLE_STR_COLS = (
    "dso_short",
    "grid_index",
    "grid_filename",
    "type",
    "use",
    "constructi",
    "heating_type",
    "gitter_id_100m",
    "gitter_id_1km",
)
_TABLE_INT_COLS = ("regio7", "bus")
_TABLE_FLOAT_COLS = (
    "vertice_id",
    "retrofit",
    "houses_per_building",
    "occupants",
    "area",
    "floors",
    "total_area",
    "residential_floor_area",
    "nonresidential_floor_area",
    "lat",
    "lon",
    "x_3035",
    "y_3035",
    "peak_elec_load_kw",
    "total_elec_energy_kwh",
    "peak_space_heat_load_kw",
    "total_space_heat_energy_kwh",
    "peak_water_heat_load_kw",
    "total_water_heat_energy_kwh",
    "peak_total_heat_load_kw",
    "total_heat_demand_kwh",
    "Nutzwärmenergie/(Fläche*floors)",
    "peak_heat_elec_equiv_kw",
    "total_heat_elec_equiv_kwh",
    "inferred_hp_hr_cap_kw",
    "inferred_hp_hr_cap_adj_kw",
)


def load_extracted_dso_table(
    table_path,
    operation_factor=DEFAULT_OPERATION_FACTOR,
    res_area_share=DEFAULT_RES_AREA_SHARE,
    limit=0,
):
    """Load an existing `<DSO>_buildings_DH_HP_assignment.(xlsx|csv|csv.gz|h5)` table,
    normalize types, recompute `is_residential_70pct` and `inferred_hp_hr_cap_adj_kw`,
    and reset `heat_source_assignment` to its pre-loop state (`HP` vs. `MV building`).
    """
    p = str(table_path)
    if p.endswith(".xlsx"):
        import openpyxl

        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
        header = None
        chunks = []
        batch = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            row_iter = ws.iter_rows(values_only=True)
            try:
                sheet_header = ["" if h is None else str(h) for h in next(row_iter)]
            except StopIteration:
                continue
            if header is None:
                header = sheet_header
            for row in row_iter:
                batch.append(row)
                if len(batch) >= 100_000:
                    chunks.append(pd.DataFrame(batch, columns=header))
                    batch.clear()
        if batch and header is not None:
            chunks.append(pd.DataFrame(batch, columns=header))
            batch.clear()
        wb.close()
        if header is None:
            raise ValueError(f"Workbook '{p}' contains no header row.")
        df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=header)
        del chunks
        gc.collect()
    elif p.endswith(".csv") or p.endswith(".csv.gz"):
        str_dtypes = {c: str for c in _TABLE_STR_COLS + ("plz", "heat_source_assignment")}
        df = pd.read_csv(p, dtype=str_dtypes, low_memory=False)
    elif p.endswith(".h5"):
        with pd.HDFStore(p, mode="r") as store:
            df = store["buildings"].copy()
    else:
        raise ValueError(f"Unsupported table format: '{p}'")

    for col in _TABLE_STR_COLS:
        if col in df.columns:
            df[col] = df[col].where(df[col].notna(), "").astype(str)
    if "grid_index" in df.columns:
        df["grid_index"] = df["grid_index"].map(
            lambda s: s.zfill(5) if s.isdigit() and len(s) < 5 else s
        )
    if "plz" in df.columns:
        df["plz"] = (
            df["plz"]
            .where(df["plz"].notna(), "")
            .astype(str)
            .map(lambda s: s.zfill(5) if s else "")
        )
    for col in _TABLE_INT_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1).astype(np.int64)
    for col in _TABLE_FLOAT_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)

    if "in_service" in df.columns:
        df["in_service"] = np.array(
            [
                (str(v).strip().lower() in ("true", "1"))
                if not isinstance(v, (bool, np.bool_))
                else bool(v)
                for v in df["in_service"]
            ],
            dtype=bool,
        )

    if limit and int(limit) > 0 and "grid_index" in df.columns:
        keep_grids = sorted(df["grid_index"].unique())[: int(limit)]
        df = df[df["grid_index"].isin(set(keep_grids))].copy()

    # Determine active LV status & reset heat_source_assignment before Loops 1-3
    if {"in_service", "total_heat_demand_kwh", "total_area"}.issubset(df.columns):
        is_active_lv = (
            df["in_service"].to_numpy(dtype=bool)
            & (df["total_heat_demand_kwh"].fillna(0.0).to_numpy(dtype=np.float64) > 0.0)
            & (df["total_area"].fillna(0.0).to_numpy(dtype=np.float64) > 0.0)
        )
    elif "heat_source_assignment" in df.columns:
        is_active_lv = (df["heat_source_assignment"].astype(str) != STATUS_MV).to_numpy(dtype=bool)
    else:
        is_active_lv = np.ones(len(df), dtype=bool)

    total_area = df["total_area"].fillna(0.0).to_numpy(dtype=np.float64)
    res_area = df["residential_floor_area"].fillna(0.0).to_numpy(dtype=np.float64)
    df["is_residential_70pct"] = res_area >= (float(res_area_share) * total_area - 1e-9)

    if "inferred_hp_hr_cap_kw" in df.columns:
        inf_raw = np.where(
            is_active_lv,
            df["inferred_hp_hr_cap_kw"].fillna(0.0).to_numpy(dtype=np.float64),
            0.0,
        )
        df["inferred_hp_hr_cap_kw"] = inf_raw
        df["inferred_hp_hr_cap_adj_kw"] = inf_raw * float(operation_factor)

    df["heat_source_assignment"] = np.where(is_active_lv, STATUS_HP, STATUS_MV)

    # Sort deterministically by grid_index, bus, vertice_id so RNG sampling is 100% reproducible
    df.sort_values(
        by=["grid_index", "bus", "vertice_id"],
        ascending=[True, True, True],
        inplace=True,
        kind="mergesort",
    )
    df.reset_index(drop=True, inplace=True)
    return df


def discover_dso_table_files(source_path, dso_filter=None):
    """Discover `<DSO>_buildings_DH_HP_assignment.(h5|csv.gz|csv|xlsx)` file(s) from a
    file path or directory. Returns a list of `(dso_hint, table_path)` tuples.
    """
    if os.path.isfile(source_path):
        base = os.path.basename(source_path)
        dso_hint = (
            base.split("_buildings_DH_HP_assignment")[0]
            if "_buildings_DH_HP_assignment" in base
            else ""
        )
        return [(dso_hint, source_path)]

    if not os.path.isdir(source_path):
        return []

    ext_priority = (".h5", ".csv.gz", ".csv", ".xlsx")
    found_by_prefix = {}
    with os.scandir(source_path) as it:
        for entry in it:
            if not entry.is_file() or ".inprogress." in entry.name:
                continue
            marker = "_buildings_DH_HP_assignment"
            if marker not in entry.name:
                continue
            prefix, ext = entry.name.split(marker, 1)
            if ext not in ext_priority:
                continue
            prev = found_by_prefix.get(prefix)
            if prev is None or ext_priority.index(ext) < ext_priority.index(prev[0]):
                found_by_prefix[prefix] = (ext, entry.path)

    results = []
    for prefix in sorted(found_by_prefix.keys()):
        _, full_path = found_by_prefix[prefix]
        if dso_filter is not None and prefix not in dso_filter:
            # Legacy UNKNOWN_buildings_DH_HP_assignment.xlsx actually contains Nrgie
            if not (prefix == "UNKNOWN" and "Nrgie" in dso_filter):
                continue
        results.append((prefix, full_path))
    return results


def process_single_dso_from_table(
    dso_hint,
    table_path,
    output_dir,
    zensus_100m_all,
    zensus_1km_all,
    target_mw_override=None,
    w1=DEFAULT_W1,
    w2=DEFAULT_W2,
    w3=DEFAULT_W3,
    imperfection_prob=DEFAULT_IMPERFECTION_PROB,
    res_area_share=DEFAULT_RES_AREA_SHARE,
    operation_factor=DEFAULT_OPERATION_FACTOR,
    loop3_batch_size=DEFAULT_LOOP3_BATCH_SIZE,
    min_dist_m=DEFAULT_MIN_DIST_M,
    norm_percentile=DEFAULT_NORM_PERCENTILE,
    seed=DEFAULT_SEED,
    limit=0,
    output_formats=("xlsx",),
):
    """Re-run Loops 1, 2, and 3 directly from a pre-extracted DSO building table."""
    t_dso_start = time.perf_counter()
    print(f"\nLoading pre-extracted building table: {table_path} ...", flush=True)
    df = load_extracted_dso_table(
        table_path=table_path,
        operation_factor=operation_factor,
        res_area_share=res_area_share,
        limit=limit,
    )
    if df.empty:
        print(f"  ERROR: Table '{table_path}' is empty.", file=sys.stderr)
        return None

    # Resolve canonical dso_short from table column (fixes legacy UNKNOWN -> Nrgie)
    col_dsos = [s for s in df["dso_short"].unique() if s and s != "UNKNOWN"] if "dso_short" in df.columns else []
    dso_short = col_dsos[0] if len(col_dsos) == 1 else (dso_hint or "UNKNOWN")
    df["dso_short"] = dso_short

    n_grids = int(df["grid_index"].nunique()) if "grid_index" in df.columns else 0
    target_mw = (
        float(target_mw_override)
        if target_mw_override is not None
        else float(DSO_TARGET_HP_HR_MW.get(dso_short, 0.0))
    )

    print(
        f"{'=' * 76}\n"
        f"DSO: {dso_short} (from table) | Grids: {n_grids:,} | Buildings: {len(df):,} | "
        f"Target 2045 HP+HR Capacity: {target_mw:.2f} MW\n"
        f"Weights: w1={w1}, w2={w2}, w3={w3} | Norm percentile: p{norm_percentile:g} (capped at 1.0) | "
        f"min_dist_m={min_dist_m:g}m\n"
        f"Imperfection prob: {imperfection_prob:.2f} | "
        f"Operation factor: {operation_factor} | Loop 3 batch x={loop3_batch_size}\n"
        f"{'=' * 76}\n"
        f"  Loaded & normalized {len(df):,} buildings in {time.perf_counter() - t_dso_start:.2f}s.",
        flush=True,
    )

    return _run_loops_and_save_dso(
        df=df,
        dso_short=dso_short,
        n_grids_ok=n_grids,
        output_dir=output_dir,
        zensus_100m_all=zensus_100m_all,
        zensus_1km_all=zensus_1km_all,
        target_mw=target_mw,
        w1=w1,
        w2=w2,
        w3=w3,
        imperfection_prob=imperfection_prob,
        operation_factor=operation_factor,
        loop3_batch_size=loop3_batch_size,
        min_dist_m=min_dist_m,
        norm_percentile=norm_percentile,
        seed=seed,
        output_formats=output_formats,
        t_dso_start=t_dso_start,
    )


# --------------------------------------------------------------------------- #
# ------------------------ Input Directory Scanner -------------------------- #
# --------------------------------------------------------------------------- #
def discover_dso_grid_files(input_dir, dso_filter=None, suffix="_DmdAllocated.h5", limit=0):
    """Scan `input_dir` for matching `*{suffix}` files, grouped by `dso_short` and
    deduplicated by `grid_index` (ignores duplicate copies like `*(1).h5`).
    """
    by_dso = {}
    seen_grid_ids = set()

    entries = []
    with os.scandir(input_dir) as it:
        for entry in it:
            name = entry.name
            if not name.endswith(suffix):
                continue
            entries.append((name, entry.path))

    entries.sort(key=lambda x: x[0])

    for name, full_path in entries:
        grid_idx, dso_short, _, _, _ = _parse_filename_metadata(name)
        if not dso_short:
            dso_short = "UNKNOWN"
        if dso_filter is not None and dso_short not in dso_filter:
            continue
        dedup_key = (dso_short, grid_idx)
        if dedup_key in seen_grid_ids:
            continue
        seen_grid_ids.add(dedup_key)
        by_dso.setdefault(dso_short, []).append(full_path)

    if limit and int(limit) > 0:
        for dso in list(by_dso.keys()):
            by_dso[dso] = by_dso[dso][: int(limit)]

    return by_dso


# --------------------------------------------------------------------------- #
# ---------------------------------- CLI ------------------------------------ #
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(
        description="Assign buildings to District Heating (DH) vs. Heat Pump (HP) across 3 loops per DSO."
    )
    parser.add_argument(
        "dso",
        nargs="?",
        default="ALL",
        help="DSO short code (e.g. SWU, SWM, ByWrk, LEW), comma-separated list, or ALL (default: ALL).",
    )
    parser.add_argument(
        "--input-dir",
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing *_DmdAllocated.h5 files (or pre-extracted tables with --from-table; default: {DEFAULT_INPUT_DIR}).",
    )
    parser.add_argument(
        "--from-table",
        nargs="?",
        const=True,
        default=None,
        metavar="PATH_OR_DIR",
        help=(
            "Re-run Loops 1-3 locally from pre-extracted <DSO>_buildings_DH_HP_assignment.(xlsx|csv|csv.gz|h5) "
            "tables instead of reading raw HDF5 grids. Optionally pass a table file or directory "
            "(defaults to --input-dir, or ./results if --input-dir is unset)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to write per-DSO output tables (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--suffix",
        default="_DmdAllocated.h5",
        help="Required filename suffix for input grid HDF5 files (default: '_DmdAllocated.h5').",
    )
    parser.add_argument(
        "--zensus-100m",
        default=DEFAULT_ZENSUS_100M,
        help="Path to Zensus 2022 100m heating energy carrier CSV.",
    )
    parser.add_argument(
        "--zensus-1km",
        default=DEFAULT_ZENSUS_1KM,
        help="Path to Zensus 2022 1km heating energy carrier CSV.",
    )
    parser.add_argument(
        "--n-cpu",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
        help="Number of parallel worker processes for HDF5 reading (default: SLURM_CPUS_PER_TASK or 1).",
    )
    parser.add_argument(
        "--w1", type=float, default=DEFAULT_W1, help=f"Weight w1 for distance (default: {DEFAULT_W1})."
    )
    parser.add_argument(
        "--w2", type=float, default=DEFAULT_W2, help=f"Weight w2 for total heat demand (default: {DEFAULT_W2})."
    )
    parser.add_argument(
        "--w3", type=float, default=DEFAULT_W3, help=f"Weight w3 for specific heat demand (default: {DEFAULT_W3})."
    )
    parser.add_argument(
        "--imperfection-prob",
        type=float,
        default=DEFAULT_IMPERFECTION_PROB,
        help=f"Probability of connecting top candidate in Loops 1-3 (default: {DEFAULT_IMPERFECTION_PROB}).",
    )
    parser.add_argument(
        "--res-area-share",
        type=float,
        default=DEFAULT_RES_AREA_SHARE,
        help=f"Minimum residential floor area share for Loops 1 & 2 (default: {DEFAULT_RES_AREA_SHARE}).",
    )
    parser.add_argument(
        "--operation-factor",
        type=float,
        default=DEFAULT_OPERATION_FACTOR,
        help=f"Operation factor multiplying inferred HP+HR capacity in Loop 3 (default: {DEFAULT_OPERATION_FACTOR}).",
    )
    parser.add_argument(
        "--loop3-batch-size",
        type=int,
        default=DEFAULT_LOOP3_BATCH_SIZE,
        help=f"Number of buildings (x) connected per distance update in Loop 3 (default: {DEFAULT_LOOP3_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--min-dist-m",
        type=float,
        default=DEFAULT_MIN_DIST_M,
        help=f"Minimum distance floor in meters for d_min/d_i (default: {DEFAULT_MIN_DIST_M}).",
    )
    parser.add_argument(
        "--norm-percentile",
        type=float,
        default=DEFAULT_NORM_PERCENTILE,
        help=f"Percentile used to normalize Q and q_spec with values capped at 1.0 (default: {DEFAULT_NORM_PERCENTILE}; use 100 for raw max).",
    )
    parser.add_argument(
        "--target-mw",
        type=float,
        default=None,
        help="Optional override for DSO 2045 target HP+HR capacity in MW (useful for small test subsets).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on number of grids processed per DSO (0 = all).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for reproducible 90%% imperfection sampling (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--format",
        default="xlsx",
        help="Comma-separated output table formats: xlsx, csv, csv.gz, h5 (default: 'xlsx').",
    )
    args = parser.parse_args()

    dso_filter = (
        None
        if args.dso.upper() == "ALL"
        else {s.strip() for s in args.dso.split(",") if s.strip()}
    )
    output_formats = tuple(f.strip().lower() for f in args.format.split(",") if f.strip())

    # ---- Mode 1: Re-run from pre-extracted table(s) (--from-table) ---- #
    if args.from_table is not None:
        if isinstance(args.from_table, str):
            table_source = args.from_table
        elif args.input_dir != DEFAULT_INPUT_DIR or os.path.isdir(args.input_dir):
            table_source = args.input_dir
        else:
            table_source = str(SCRIPT_DIR / "results")

        if not os.path.exists(table_source):
            print(f"ERROR: Table path or directory does not exist: {table_source}", file=sys.stderr)
            sys.exit(1)

        output_dir = args.output_dir
        if output_dir == DEFAULT_OUTPUT_DIR and not os.path.isdir("/dss"):
            output_dir = (
                os.path.dirname(os.path.abspath(table_source))
                if os.path.isfile(table_source)
                else table_source
            )

        table_targets = discover_dso_table_files(table_source, dso_filter=dso_filter)
        if not table_targets:
            print(
                f"ERROR: No matching '*_buildings_DH_HP_assignment.*' tables found in '{table_source}' for DSO='{args.dso}'.",
                file=sys.stderr,
            )
            sys.exit(1)

        t_z = time.perf_counter()
        print("Loading Zensus 2022 100m and 1km district heating tables...", flush=True)
        zensus_100m_all = load_zensus_dh_lookup(args.zensus_100m, "GITTER_ID_100m")
        zensus_1km_all = load_zensus_dh_lookup(args.zensus_1km, "GITTER_ID_1km")
        print(
            f"Loaded Zensus tables in {time.perf_counter() - t_z:.2f}s "
            f"(100m DH>0 cells: {len(zensus_100m_all):,}; 1km DH>0 cells: {len(zensus_1km_all):,}).",
            flush=True,
        )

        summaries = []
        for dso_hint, tbl_path in table_targets:
            row = process_single_dso_from_table(
                dso_hint=dso_hint,
                table_path=tbl_path,
                output_dir=output_dir,
                zensus_100m_all=zensus_100m_all,
                zensus_1km_all=zensus_1km_all,
                target_mw_override=args.target_mw,
                w1=args.w1,
                w2=args.w2,
                w3=args.w3,
                imperfection_prob=args.imperfection_prob,
                res_area_share=args.res_area_share,
                operation_factor=args.operation_factor,
                loop3_batch_size=args.loop3_batch_size,
                min_dist_m=args.min_dist_m,
                norm_percentile=args.norm_percentile,
                seed=args.seed,
                limit=args.limit,
                output_formats=output_formats,
            )
            if row is not None:
                summaries.append(row)

        if len(summaries) > 1:
            all_sum_path = os.path.join(output_dir, "ALL_DSOs_DH_HP_summary.xlsx")
            df_all_sum = (
                pd.DataFrame(summaries)
                .set_index("dso_short")
                .T.reset_index()
                .rename(columns={"index": "Metric"})
            )
            df_all_sum.to_excel(all_sum_path, sheet_name="Summary", index=False)
            print(f"\nSaved combined multi-DSO summary to: {all_sum_path}", flush=True)
        return

    # ---- Mode 2: Standard HDF5 grid extraction ---- #
    if not os.path.isdir(args.input_dir):
        print(f"ERROR: Input directory does not exist: {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    by_dso = discover_dso_grid_files(
        input_dir=args.input_dir,
        dso_filter=dso_filter,
        suffix=args.suffix,
        limit=args.limit,
    )
    if not by_dso:
        print(
            f"ERROR: No matching '*{args.suffix}' files found in '{args.input_dir}' for DSO='{args.dso}'.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Pre-load Zensus 2022 100m and 1km DH lookups once across all DSOs
    t_z = time.perf_counter()
    print("Loading Zensus 2022 100m and 1km district heating tables...", flush=True)
    zensus_100m_all = load_zensus_dh_lookup(args.zensus_100m, "GITTER_ID_100m")
    zensus_1km_all = load_zensus_dh_lookup(args.zensus_1km, "GITTER_ID_1km")
    print(
        f"Loaded Zensus tables in {time.perf_counter() - t_z:.2f}s "
        f"(100m DH>0 cells: {len(zensus_100m_all):,}; 1km DH>0 cells: {len(zensus_1km_all):,}).",
        flush=True,
    )

    summaries = []
    # Order DSOs smallest to largest
    for dso_short, h5_list in sorted(by_dso.items(), key=lambda kv: (len(kv[1]), kv[0])):
        row = process_single_dso(
            dso_short=dso_short,
            h5_files=h5_list,
            output_dir=args.output_dir,
            zensus_100m_all=zensus_100m_all,
            zensus_1km_all=zensus_1km_all,
            n_cpu=args.n_cpu,
            target_mw_override=args.target_mw,
            w1=args.w1,
            w2=args.w2,
            w3=args.w3,
            imperfection_prob=args.imperfection_prob,
            res_area_share=args.res_area_share,
            operation_factor=args.operation_factor,
            loop3_batch_size=args.loop3_batch_size,
            min_dist_m=args.min_dist_m,
            norm_percentile=args.norm_percentile,
            seed=args.seed,
            output_formats=output_formats,
        )
        if row is not None:
            summaries.append(row)

    if len(summaries) > 1:
        all_sum_path = os.path.join(args.output_dir, "ALL_DSOs_DH_HP_summary.xlsx")
        df_all_sum = (
            pd.DataFrame(summaries)
            .set_index("dso_short")
            .T.reset_index()
            .rename(columns={"index": "Metric"})
        )
        df_all_sum.to_excel(all_sum_path, sheet_name="Summary", index=False)
        print(f"\nSaved combined multi-DSO summary to: {all_sum_path}", flush=True)


if __name__ == "__main__":
    main()
