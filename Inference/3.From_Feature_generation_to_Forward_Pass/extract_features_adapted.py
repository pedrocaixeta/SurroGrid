"""Raw feature extraction (both NAP-adapted and legacy baseline) for Step 3+4 combined pipeline.

Reads each Step 1 `*_DmdAllocated.h5` file ONCE and extracts:
- `df_raw_nap` (8760 x 19, float32): NAP 2045 adapted features:
  * `PV_prod_expected`: Excludes disconnected MV buildings (`in_service == False`),
    caps by installed peak capacity (`cap-up` in kWp) per DSO, applies 90%
    imperfection probability with deterministic per-grid RNG seed, and uses a
    Pass-2 fallback over skipped roofs so every grid hits its exact target kWp.
  * `heat_space`, `heat_water`, `cop_avg`: Sums ONLY active HP buildings from the
    Step 2 DH/HP assignment table (`2.DH_assigned/`), excluding DH-connected and
    MV buildings.
- `df_raw_legacy` (8760 x 19, float32, optional): Exact original SurroGrid logic
  (67.66% annual PV energy cap across all roofs, all buildings summed for heat)
  saved strictly under `/surrogate_in/legacy/*` for verification/testing only.
- Network metadata (`trafo_sn_mva`, `dso_short`, `grid_index`) and PV/DH diagnostics.
"""

import io
import json
import os
import re
import zlib

import h5py
import numpy as np
import pandas as pd

import pipeline_config as cfg


# --------------------------------------------------------------------------- #
# ------------------------ Network JSON Inspection -------------------------- #
# --------------------------------------------------------------------------- #
def _parse_json_table(table_info):
    """Parse a serialized pandapower table dict (`_object`, `orient`) into a DataFrame."""
    return pd.read_json(io.StringIO(table_info["_object"]), orient=table_info["orient"])


def read_net_metadata(h5_path):
    """Read topology scalars, transformer `sn_mva`, and per-bus `in_service` directly
    from `/raw_data/net` JSON (exact match with `pandapower`, without importing it).
    """
    with h5py.File(str(h5_path), "r") as f:
        if "raw_data/net" not in f:
            raise KeyError(f"Missing '/raw_data/net' in '{h5_path}'.")
        net_json = f["raw_data/net"][()]
        if isinstance(net_json, bytes):
            net_json = net_json.decode("utf-8")

    obj = json.loads(net_json).get("_object", {})

    # 1. Per-bus in_service map (matches assign_dh_hp.py and parse_pv_capacity.py)
    bus_in_service = {}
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
            df_load = _parse_json_table(load_info)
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
            df_bus = _parse_json_table(bus_info)
            if "in_service" in df_bus.columns:
                for b_id, in_srv in df_bus["in_service"].items():
                    b_int = int(b_id)
                    if not bool(in_srv) or b_int not in bus_in_service:
                        bus_in_service[b_int] = bool(in_srv)

    # 2. Transformer nominal capacity (sn_mva) and LV bus ID
    df_trafo = _parse_json_table(obj["trafo"])
    df_ext = _parse_json_table(obj["ext_grid"])
    df_line = _parse_json_table(obj["line"])

    trafo_buses = df_trafo[["hv_bus", "lv_bus"]].values[0]
    ext_grid_bus = int(df_ext.iloc[0]["bus"])
    lv_bus = [bus for bus in trafo_buses if bus != ext_grid_bus][0]

    n_lines = float((df_line["from_bus"] == lv_bus).sum())
    tot_r_grid = float((df_line["length_km"] * df_line["r_ohm_per_km"]).sum())

    trafo_active = (
        df_trafo[df_trafo["in_service"] != False]
        if "in_service" in df_trafo.columns
        else df_trafo
    )
    trafo_sn_mva = (
        float(trafo_active["sn_mva"].sum())
        if (not trafo_active.empty and "sn_mva" in trafo_active.columns)
        else float("nan")
    )

    return {
        "bus_in_service": bus_in_service,
        "n_lines": n_lines,
        "tot_r_grid": tot_r_grid,
        "trafo_sn_mva": trafo_sn_mva,
    }


def parse_filename_grid_and_dso(filename):
    """Extract `(grid_index, dso_short)` from `{grid_index}_{dso_short}_N{y}E{x}_...`."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    parts = stem.split("_")
    grid_index = parts[0] if parts else ""
    dso_short = ""
    if len(parts) >= 4 and not re.match(r"^N\d+E\d+$", parts[1]):
        dso_short = parts[1]
    return grid_index, dso_short


def _make_grid_rng(base_seed, grid_id):
    """Create a deterministic per-grid NumPy Generator from `(base_seed, grid_id)`."""
    s = str(grid_id).strip()
    try:
        gid_int = int(s)
    except ValueError:
        gid_int = zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF
    seed_seq = np.random.SeedSequence([int(base_seed), abs(int(gid_int))])
    return np.random.default_rng(seed_seq)


# --------------------------------------------------------------------------- #
# ------------------------ PV Feature Generation ---------------------------- #
# --------------------------------------------------------------------------- #
def _build_pv_cap_series(supim, processes):
    """Align `cap-up` (kWp) from `urbs_in/process` to `supim.columns` (`(site, solar_...)`)."""
    pv_rows = processes[processes["Process"].astype(str).str.startswith("Rooftop PV")]
    cap_map = {}
    for site, cap_proc, cap_val in zip(pv_rows["Site"], pv_rows["Process"], pv_rows["cap-up"]):
        solar_proc = str(cap_proc).replace("Rooftop PV", "solar")
        cap_map[(site, solar_proc)] = float(cap_val) if pd.notna(cap_val) else 0.0

    cap_vals = [cap_map.get((site, proc), 0.0) for site, proc in supim.columns]
    return pd.Series(cap_vals, index=supim.columns, dtype=float)


def create_pv_prod_legacy(supim, processes, fraction_of_total=cfg.PV_LEGACY_ENERGY_FRACTION):
    """Original SurroGrid PV feature: greedy by specific yield, capped at 67.66% annual energy
    across all roof sections (no MV filter, no imperfection probability)."""
    cap_series = _build_pv_cap_series(supim, processes)
    df_scaled = supim * cap_series

    max_energy = float(df_scaled.sum().sum())
    if max_energy <= 0.0 or fraction_of_total <= 0.0:
        return pd.Series(0.0, index=supim.index, dtype=float)

    target_energy = max_energy * float(fraction_of_total)
    supim_sums = supim.sum(axis=0)
    energy_sums = df_scaled.sum(axis=0)
    order = supim_sums.sort_values(ascending=False).index

    selected_ts = []
    total_energy = 0.0
    for col in order:
        col_energy = float(energy_sums[col])
        if col_energy <= 0.0:
            continue
        if total_energy + col_energy <= target_energy:
            selected_ts.append(df_scaled[col])
            total_energy += col_energy
        else:
            remaining = target_energy - total_energy
            frac = remaining / col_energy
            selected_ts.append(df_scaled[col] * frac)
            total_energy = target_energy
            break

    if not selected_ts:
        return pd.Series(0.0, index=supim.index, dtype=float)

    return pd.concat(selected_ts, axis=1).sum(axis=1)


def create_pv_prod_nap_capacity(
    supim,
    processes,
    bus_in_service,
    cap_fraction,
    grid_id,
    imperfection_prob=cfg.PV_IMPERFECTION_PROB,
    imperfection_level=cfg.PV_IMPERFECTION_LEVEL,
    base_seed=cfg.PV_RNG_BASE_SEED,
):
    """NAP 2045 PV feature:
    1. Excludes disconnected MV buildings (`in_service == False` in `/raw_data/net`).
    2. Caps cumulative installed capacity (`cap-up` in kWp) at `cap_fraction * max_lv_kwp`.
    3. Sorts active LV roof sections by annual specific yield (`supim.sum(axis=0)` descending)
       with deterministic tie-breaking.
    4. Pass 1: Accepts each building (or roof section) with probability `imperfection_prob`
       (default 90%) using a deterministic per-grid RNG seed; skipped roofs are stored.
    5. Pass 2 fallback: If Pass 1 finishes below `target_cap`, fills the remaining capacity
       from skipped roofs (in descending yield order) so every grid hits its exact target kWp.
    """
    cap_series_all = _build_pv_cap_series(supim, processes)

    # Separate active LV vs. disconnected MV roof sections
    lv_mask = []
    for site, _ in supim.columns:
        try:
            site_int = int(float(site))
            active = bus_in_service.get(site_int, True)
        except (TypeError, ValueError):
            active = True
        lv_mask.append(active)
    lv_mask = np.asarray(lv_mask, dtype=bool)

    max_lv_kwp = float(cap_series_all.iloc[lv_mask].sum()) if lv_mask.any() else 0.0
    max_mv_kwp = float(cap_series_all.iloc[~lv_mask].sum()) if (~lv_mask).any() else 0.0

    cap_fraction_clamped = float(np.clip(cap_fraction, 0.0, 1.0))
    target_cap = max_lv_kwp * cap_fraction_clamped

    if max_lv_kwp <= 0.0 or target_cap <= 0.0:
        diag = {
            "pv_cap_fraction_target": float(cap_fraction),
            "pv_cap_fraction_applied": cap_fraction_clamped,
            "pv_max_lv_kwp": max_lv_kwp,
            "pv_max_mv_kwp": max_mv_kwp,
            "pv_installed_kwp": 0.0,
            "pv_pass1_kwp": 0.0,
            "pv_used_fallback_pass2": False,
            "pv_n_skipped_pass1": 0,
            "pv_imperfection_prob": float(imperfection_prob),
            "pv_imperfection_level": str(imperfection_level),
        }
        return pd.Series(0.0, index=supim.index, dtype=float), diag

    supim_lv = supim.loc[:, lv_mask]
    cap_lv = cap_series_all.iloc[lv_mask]
    df_scaled_lv = supim_lv * cap_lv

    # Deterministic descending sort by annual specific yield (kWh/kWp), breaking ties by (site, proc)
    supim_sums = supim_lv.sum(axis=0)
    order = sorted(
        supim_lv.columns,
        key=lambda col: (-float(supim_sums[col]), str(col[0]), str(col[1])),
    )

    rng = _make_grid_rng(base_seed, grid_id)
    imp_prob = float(np.clip(imperfection_prob, 0.0, 1.0))
    level = str(imperfection_level).strip().lower()
    if level not in ("building", "roof_section"):
        raise ValueError(
            f"Invalid PV_IMPERFECTION_LEVEL '{imperfection_level}'. Use 'building' or 'roof_section'."
        )

    selected_ts = []
    skipped_cols = []
    building_decision = {}
    total_cap = 0.0

    # --- Pass 1: Greedy with imperfection probability ---
    for col in order:
        col_cap = float(cap_lv[col])
        if col_cap <= 0.0:
            continue

        if imp_prob >= 1.0:
            accepted = True
        elif level == "building":
            site_key = col[0]
            if site_key not in building_decision:
                building_decision[site_key] = bool(rng.random() < imp_prob)
            accepted = building_decision[site_key]
        else:
            accepted = bool(rng.random() < imp_prob)

        if not accepted:
            skipped_cols.append(col)
            continue

        if total_cap + col_cap <= target_cap:
            selected_ts.append(df_scaled_lv[col])
            total_cap += col_cap
        else:
            remaining = target_cap - total_cap
            if remaining > 0.0:
                frac = remaining / col_cap
                selected_ts.append(df_scaled_lv[col] * frac)
                total_cap = target_cap
            break

    pass1_kwp = float(total_cap)
    used_fallback = False

    # --- Pass 2 fallback: Fill any shortfall from skipped roofs in descending yield order ---
    if total_cap < target_cap - 1e-9 and skipped_cols:
        used_fallback = True
        for col in skipped_cols:
            col_cap = float(cap_lv[col])
            if col_cap <= 0.0:
                continue
            if total_cap + col_cap <= target_cap:
                selected_ts.append(df_scaled_lv[col])
                total_cap += col_cap
            else:
                remaining = target_cap - total_cap
                if remaining > 0.0:
                    frac = remaining / col_cap
                    selected_ts.append(df_scaled_lv[col] * frac)
                    total_cap = target_cap
                break

    prod_ts = (
        pd.concat(selected_ts, axis=1).sum(axis=1)
        if selected_ts
        else pd.Series(0.0, index=supim.index, dtype=float)
    )

    diag = {
        "pv_cap_fraction_target": float(cap_fraction),
        "pv_cap_fraction_applied": cap_fraction_clamped,
        "pv_max_lv_kwp": max_lv_kwp,
        "pv_max_mv_kwp": max_mv_kwp,
        "pv_installed_kwp": float(total_cap),
        "pv_pass1_kwp": pass1_kwp,
        "pv_used_fallback_pass2": bool(used_fallback),
        "pv_n_skipped_pass1": int(len(skipped_cols)),
        "pv_imperfection_prob": imp_prob,
        "pv_imperfection_level": level,
    }
    return prod_ts, diag


# --------------------------------------------------------------------------- #
# ------------------------ Heat & COP Aggregation --------------------------- #
# --------------------------------------------------------------------------- #
def get_heat_and_cop_legacy(eff_factor, demand):
    """Original SurroGrid heat aggregation: sums space & water heat across all buildings."""
    mask_sh = demand.columns.get_level_values(1).str.startswith("space_heat")
    space_heat = demand.loc[:, mask_sh].droplevel(1, axis=1)
    space_heat_tot = space_heat.sum(axis=1)

    mask_wh = demand.columns.get_level_values(1).str.startswith("water_heat")
    water_heat = demand.loc[:, mask_wh].droplevel(1, axis=1)
    water_heat_tot = water_heat.sum(axis=1)

    mask_cop = eff_factor.columns.get_level_values(1).str.startswith("heatpump_air")
    hp_cop = eff_factor.loc[:, mask_cop].droplevel(1, axis=1)

    total_heat_cols = water_heat + space_heat
    denom = water_heat_tot + space_heat_tot
    weighted_sum = hp_cop.multiply(total_heat_cols).sum(axis=1)

    weighted_cop = pd.Series(np.nan, index=denom.index, dtype=float)
    nonzero = denom != 0
    weighted_cop.loc[nonzero] = weighted_sum.loc[nonzero] / denom.loc[nonzero]

    row_mean_cop = hp_cop.mean(axis=1)
    weighted_cop.loc[~nonzero] = row_mean_cop.loc[~nonzero]

    return space_heat_tot, water_heat_tot, weighted_cop


def _filter_df_by_buses(df_single_level, allowed_buses):
    """Keep only columns whose normalized integer bus ID is in `allowed_buses`."""
    keep_cols = []
    for col in df_single_level.columns:
        try:
            b_int = int(float(col))
        except (TypeError, ValueError):
            continue
        if b_int in allowed_buses:
            keep_cols.append(col)
    return df_single_level.loc[:, keep_cols]


def get_heat_and_cop_hp_only(eff_factor, demand, hp_buses):
    """NAP 2045 heat aggregation: sums space heat, water heat, and heat-weighted COP
    ONLY across buildings assigned to Heat Pumps (`hp_buses`), excluding DH & MV buildings."""
    mask_sh = demand.columns.get_level_values(1).str.startswith("space_heat")
    space_heat_all = demand.loc[:, mask_sh].droplevel(1, axis=1)

    mask_wh = demand.columns.get_level_values(1).str.startswith("water_heat")
    water_heat_all = demand.loc[:, mask_wh].droplevel(1, axis=1)

    mask_cop = eff_factor.columns.get_level_values(1).str.startswith("heatpump_air")
    hp_cop_all = eff_factor.loc[:, mask_cop].droplevel(1, axis=1)

    space_heat = _filter_df_by_buses(space_heat_all, hp_buses)
    water_heat = _filter_df_by_buses(water_heat_all, hp_buses)
    hp_cop = _filter_df_by_buses(hp_cop_all, hp_buses)

    if space_heat.shape[1] == 0 and water_heat.shape[1] == 0:
        # 100% DH (or 0 active HP buildings): zero heat demand, ambient-mean COP fallback
        zeros = pd.Series(0.0, index=demand.index, dtype=float)
        cop_fallback = hp_cop_all.mean(axis=1).astype(float)
        return zeros, zeros.copy(), cop_fallback

    space_heat_tot = (
        space_heat.sum(axis=1)
        if space_heat.shape[1] > 0
        else pd.Series(0.0, index=demand.index, dtype=float)
    )
    water_heat_tot = (
        water_heat.sum(axis=1)
        if water_heat.shape[1] > 0
        else pd.Series(0.0, index=demand.index, dtype=float)
    )

    total_heat_cols = space_heat.add(water_heat, fill_value=0.0)
    denom = space_heat_tot + water_heat_tot

    cop_for_weight = hp_cop if hp_cop.shape[1] > 0 else hp_cop_all
    common_cols = cop_for_weight.columns.intersection(total_heat_cols.columns)
    weighted_sum = cop_for_weight[common_cols].multiply(total_heat_cols[common_cols]).sum(axis=1)

    weighted_cop = pd.Series(np.nan, index=denom.index, dtype=float)
    nonzero = denom != 0
    weighted_cop.loc[nonzero] = weighted_sum.loc[nonzero] / denom.loc[nonzero]

    row_mean_cop = cop_for_weight.mean(axis=1)
    weighted_cop.loc[~nonzero] = row_mean_cop.loc[~nonzero]

    return space_heat_tot, water_heat_tot, weighted_cop


# --------------------------------------------------------------------------- #
# ------------------------ Main Raw Feature Extractor ----------------------- #
# --------------------------------------------------------------------------- #
def extract_nap_and_legacy_raw_features(
    h5_path,
    dh_grid_assignment,
    pv_cap_fraction=None,
    include_legacy=cfg.SAVE_LEGACY_FEATURES,
    pv_imperfection_prob=cfg.PV_IMPERFECTION_PROB,
    pv_imperfection_level=cfg.PV_IMPERFECTION_LEVEL,
    pv_rng_base_seed=cfg.PV_RNG_BASE_SEED,
):
    """Read `h5_path` once and build NAP-adapted (and optionally legacy) 8760 x 19 raw features.

    Returns:
      dict with keys:
        - `df_raw_nap` (DataFrame, 8760 x 19, float32)
        - `df_raw_legacy` (DataFrame or None)
        - `trafo_sn_mva` (float)
        - `dso_short` (str)
        - `grid_index` (str)
        - `diagnostics` (dict of PV + DH/HP verification metrics)
    """
    fname = os.path.basename(str(h5_path))
    fn_grid_id, fn_dso = parse_filename_grid_and_dso(fname)

    with pd.HDFStore(str(h5_path), mode="r") as store:
        demand_net_active_pre = store["pwrflw/output/pre/demand_import"]["p_mw"].to_numpy(
            dtype=np.float32
        )
        temp_air = store["raw_data/weather"]["temp_air"].to_numpy(dtype=np.float32)

        supim = store["urbs_in/supim"]
        processes = store["urbs_in/process"]
        demand = store["urbs_in/demand"]
        eff_factor = store["urbs_in/eff_factor"]
        buildings = store["raw_data/buildings"]
        region = store["raw_data/region"]

    # Resolve canonical DSO & grid_index
    reg_dso = region.get("dso_short", None) if hasattr(region, "get") else None
    dso_short = str(reg_dso).strip() if (pd.notna(reg_dso) and str(reg_dso).strip()) else fn_dso
    reg_gid = region.get("grid_index", None) if hasattr(region, "get") else None
    grid_index = str(reg_gid).strip() if (pd.notna(reg_gid) and str(reg_gid).strip()) else fn_grid_id

    n_hours = len(demand_net_active_pre)
    if n_hours != cfg.N_HOURS:
        raise ValueError(f"Expected {cfg.N_HOURS} hourly timesteps in '{h5_path}', got {n_hours}.")

    # Network metadata (in_service, topology proxies, trafo sn_mva)
    net_meta = read_net_metadata(h5_path)
    bus_in_service = net_meta["bus_in_service"]

    # Determine PV cap fraction for this DSO
    if pv_cap_fraction is None:
        pv_cap_fraction = float(
            cfg.PV_CAP_FRACTION_BY_DSO.get(dso_short, cfg.PV_CAP_FRACTION_DEFAULT)
        )

    # 1. NAP-adapted PV production (kWp cap, MV excluded, 90% imperfection + Pass-2 fallback)
    pv_nap, pv_diag = create_pv_prod_nap_capacity(
        supim=supim,
        processes=processes,
        bus_in_service=bus_in_service,
        cap_fraction=pv_cap_fraction,
        grid_id=grid_index,
        imperfection_prob=pv_imperfection_prob,
        imperfection_level=pv_imperfection_level,
        base_seed=pv_rng_base_seed,
    )

    # 2. NAP-adapted Heat & COP (only active HP buildings from Step 2 DH table)
    if dh_grid_assignment is None:
        # Fallback only reached when caller explicitly allowed missing DH rows:
        # treat all active LV buildings as HP.
        hp_buses = {
            int(b) for b in buildings["bus"].dropna().tolist() if bus_in_service.get(int(b), True)
        }
        dh_buses = set()
        mv_buses = {
            int(b) for b in buildings["bus"].dropna().tolist() if not bus_in_service.get(int(b), True)
        }
        dh_source_used = "fallback_all_lv_hp"
    else:
        # Intersect HP buses with in_service == True as a double safeguard against MV buildings
        hp_buses = {b for b in dh_grid_assignment["hp"] if bus_in_service.get(b, True)}
        dh_buses = set(dh_grid_assignment["dh"])
        mv_buses = set(dh_grid_assignment["mv"])
        dh_source_used = "step2_dh_table"

    heat_space_nap, heat_water_nap, cop_avg_nap = get_heat_and_cop_hp_only(
        eff_factor, demand, hp_buses
    )

    # 3. Shared building & grid topology scalars (unchanged between legacy and NAP)
    pure_res = buildings["nonresidential_floor_area"] == 0
    pure_nonres = buildings["residential_floor_area"] == 0
    mixed = (buildings["residential_floor_area"] != 0) & (
        buildings["nonresidential_floor_area"] != 0
    )

    n_occ = int(round(sum(x for occ in buildings["occ_list"] for x in occ), 0))
    n_flats = int(buildings["houses_per_building"].sum())
    n_cars = int(buildings["n_cars_tot"].sum())
    regiostar7 = float(region["regio7"])

    shared_cols = {
        "demand_net_active_pre": demand_net_active_pre,
        "regiostar7": np.full(n_hours, regiostar7, dtype=np.float32),
        "n_cars": np.full(n_hours, n_cars, dtype=np.float32),
        "n_lines": np.full(n_hours, net_meta["n_lines"], dtype=np.float32),
        "tot_R_grid": np.full(n_hours, net_meta["tot_r_grid"], dtype=np.float32),
        "n_pure_res_buildings": np.full(n_hours, len(buildings[pure_res]), dtype=np.float32),
        "n_pure_nonres_buildings": np.full(n_hours, len(buildings[pure_nonres]), dtype=np.float32),
        "n_mixed_buildings": np.full(n_hours, len(buildings[mixed]), dtype=np.float32),
        "res_bldng_area_base_sum": np.full(
            n_hours, buildings[pure_res]["area"].sum(), dtype=np.float32
        ),
        "nonres_bldng_area_base_sum": np.full(
            n_hours, buildings[pure_nonres]["area"].sum(), dtype=np.float32
        ),
        "mixed_bldng_area_base_sum": np.full(
            n_hours, buildings[mixed]["area"].sum(), dtype=np.float32
        ),
        "bldng_area_floors_sum": np.full(
            n_hours, (buildings["area"] * buildings["floors"]).sum(), dtype=np.float32
        ),
        "n_flats": np.full(n_hours, n_flats, dtype=np.float32),
        "n_occ": np.full(n_hours, n_occ, dtype=np.float32),
        "T": temp_air,
    }

    hour_idx = pd.Index(np.arange(n_hours, dtype=int), name="hour")

    nap_data = dict(shared_cols)
    nap_data.update(
        {
            "heat_water": heat_water_nap.to_numpy(dtype=np.float32),
            "heat_space": heat_space_nap.to_numpy(dtype=np.float32),
            "cop_avg": cop_avg_nap.to_numpy(dtype=np.float32),
            "PV_prod_expected": pv_nap.to_numpy(dtype=np.float32),
        }
    )
    df_raw_nap = pd.DataFrame(nap_data, index=hour_idx)[cfg.X_BASE_COLS].astype(np.float32)
    if df_raw_nap.isna().any().any():
        nan_cols = df_raw_nap.columns[df_raw_nap.isna().any()].tolist()
        raise ValueError(f"NaN values detected in NAP raw features for '{h5_path}': {nan_cols}")

    # 4. Optional legacy raw features (verification baseline ONLY)
    df_raw_legacy = None
    if include_legacy:
        pv_leg = create_pv_prod_legacy(supim, processes, fraction_of_total=cfg.PV_LEGACY_ENERGY_FRACTION)
        heat_space_leg, heat_water_leg, cop_avg_leg = get_heat_and_cop_legacy(eff_factor, demand)

        leg_data = dict(shared_cols)
        leg_data.update(
            {
                "heat_water": heat_water_leg.to_numpy(dtype=np.float32),
                "heat_space": heat_space_leg.to_numpy(dtype=np.float32),
                "cop_avg": cop_avg_leg.to_numpy(dtype=np.float32),
                "PV_prod_expected": pv_leg.to_numpy(dtype=np.float32),
            }
        )
        df_raw_legacy = pd.DataFrame(leg_data, index=hour_idx)[cfg.X_BASE_COLS].astype(np.float32)
        if df_raw_legacy.isna().any().any():
            nan_cols = df_raw_legacy.columns[df_raw_legacy.isna().any()].tolist()
            raise ValueError(
                f"NaN values detected in legacy raw features for '{h5_path}': {nan_cols}"
            )

    diagnostics = dict(pv_diag)
    diagnostics.update(
        {
            "dso_short": dso_short,
            "grid_index": grid_index,
            "dh_source": dh_source_used,
            "n_hp_buildings": int(len(hp_buses)),
            "n_dh_buildings": int(len(dh_buses)),
            "n_mv_buildings": int(len(mv_buses)),
            "nap_annual_pv_kwh": float(df_raw_nap["PV_prod_expected"].sum()),
            "nap_annual_space_heat_kwh": float(df_raw_nap["heat_space"].sum()),
            "nap_annual_water_heat_kwh": float(df_raw_nap["heat_water"].sum()),
        }
    )
    if df_raw_legacy is not None:
        diagnostics.update(
            {
                "legacy_annual_pv_kwh": float(df_raw_legacy["PV_prod_expected"].sum()),
                "legacy_annual_space_heat_kwh": float(df_raw_legacy["heat_space"].sum()),
                "legacy_annual_water_heat_kwh": float(df_raw_legacy["heat_water"].sum()),
            }
        )

    return {
        "df_raw_nap": df_raw_nap,
        "df_raw_legacy": df_raw_legacy,
        "trafo_sn_mva": net_meta["trafo_sn_mva"],
        "dso_short": dso_short,
        "grid_index": grid_index,
        "diagnostics": diagnostics,
    }
