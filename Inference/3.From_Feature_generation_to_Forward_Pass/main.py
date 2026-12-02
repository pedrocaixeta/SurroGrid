#!/usr/bin/env python3
"""Combined Step 3 + Step 4 Inference Orchestrator (Feature Generation -> Forward Pass).

For each Step-1 `*_DmdAllocated.h5` grid in `1.Cheap_Ground_Truthed`:
1. Extracts NAP 2045 adapted 8760 x 19 raw base features (PV capped by installed
   kWp with MV exclusion + 90% imperfection + Pass-2 fallback + deterministic per-grid
   seed; space/water heat & COP filtered to active HP buildings via Step 2 `2.DH_assigned/`).
2. Optionally extracts the legacy (original SurroGrid) 8760 x 19 raw base features
   for verification/comparison ONLY.
3. Runs feature engineering (`log1p`, sinusoidal seasonal encodings, VMD decomposition
   with caching across identical columns between NAP and legacy) and scales via the
   frozen training `StandardScaler` (`scalers_*.json`). Intermediate `features_vmd`
   is discarded (not saved) to spare DSS storage.
4. Runs the Transformer surrogate forward pass (`baseline_mae_maex_HPOfromOct15th.pt`)
   STRICTLY on the new NAP-adapted `/surrogate_in/features_scaled` (never legacy).
5. Writes a brand-new compact `.h5` file (without duplicating the ~120 MB Step 1 file!)
   atomically into `STORAGE_DIR`:
     - `/surrogate_in/features_raw`           (NAP-adapted)
     - `/surrogate_in/features_scaled`        (NAP-adapted — model input)
     - `/surrogate_in/legacy/features_raw`    (legacy baseline — testing only, optional)
     - `/surrogate_in/legacy/features_scaled` (legacy baseline — testing only, optional)
     - `/surrogate_out/demand_import`         (hourly P, Q, S, loading_pct from NAP input)
     - `/surrogate_out/summary`               (1-row peak load + PV/DH diagnostics)
     - `/performance`                         (runtime/CPU/RAM/SLURM metrics)

Supports both single-grid mode (for quick testing) and DSO batch mode (loads each
DSO's Step-2 DH assignment table ONCE and runs grids in parallel across CPUs).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
import os
from pathlib import Path
import platform
import random
import re
import socket
import sys
import time
import warnings

# Disable HDF5 file locking and prevent BLAS/OpenMP thread oversubscription
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("PYTORCH_NVML_DISABLE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from pandas.errors import PerformanceWarning
import torch
from vmdpy import VMD

import pipeline_config as cfg
from dh_lookup import DsoDhLookup
from extract_features_adapted import (
    extract_nap_and_legacy_raw_features,
    parse_filename_grid_and_dso,
)


# --------------------------------------------------------------------------- #
# ----------------- Load Forward_Pass/transformer_model.py ------------------ #
# --------------------------------------------------------------------------- #
def _load_transformer_module():
    tm_path = cfg.PIPELINE_DIR / "Forward_Pass" / "transformer_model.py"
    spec = importlib.util.spec_from_file_location("surrogrid_transformer_model", str(tm_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_TM = _load_transformer_module()
load_scalers = _TM.load_scalers
load_surrogate_model = _TM.load_surrogate_model
run_forward_pass = _TM.run_forward_pass


# --------------------------------------------------------------------------- #
# ---------------- Feature Engineering, VMD Caching & Scaling --------------- #
# --------------------------------------------------------------------------- #
def _vmd_decompose_1d(col_name, signal, vmd_settings):
    """Run VMD decomposition on one 1D hourly signal (exact match to preprocess_features.py)."""
    k_modes = int(vmd_settings["K"])
    arr = np.asarray(signal, dtype=float)
    if np.all(arr == 0):
        return pd.DataFrame(
            np.zeros((len(arr), k_modes + 1), dtype=np.float64),
            columns=[f"{col_name}_{i + 1}" for i in range(k_modes)] + [f"{col_name}_res"],
        )

    u, _, _ = VMD(
        arr,
        vmd_settings["alpha"],
        vmd_settings["tau"],
        k_modes,
        vmd_settings["DC"],
        vmd_settings["init"],
        vmd_settings["tol"],
    )
    modes_df = pd.DataFrame(u.T, columns=[f"{col_name}_{i + 1}" for i in range(k_modes)])
    modes_df[f"{col_name}_res"] = arr - modes_df.sum(axis=1)
    return modes_df


def _engineer_and_scale_one(df_raw, scaler_data, vmd_cache=None):
    """Apply log1p, seasonal encodings, VMD (using optional cache), and StandardScaler.

    Exact mathematical match to `Feature_and_Preprocessing/preprocess_features.py`,
    discarding the intermediate unscaled VMD table to save memory & disk space.
    """
    x_base_cols = list(scaler_data.get("X_BASE_COLS", cfg.X_BASE_COLS))
    log1p_cols = list(scaler_data.get("LOG1P_COLS", cfg.LOG1P_COLS))
    ts_periods = [int(p) for p in scaler_data.get("TS_PERIODS", cfg.TS_PERIODS)]
    vmd_cols = list(scaler_data.get("VMD_COLS", cfg.VMD_COLS))
    vmd_settings = dict(scaler_data.get("VMD_SETTINGS", cfg.VMD_SETTINGS))
    if "VMD_K_MODES" in scaler_data:
        vmd_settings["K"] = int(scaler_data["VMD_K_MODES"])
    vmd_k = int(vmd_settings.get("K", cfg.VMD_K_MODES))

    df_x = df_raw[x_base_cols].copy()

    # 1. Log1p transform on skewed grid topology proxies
    for col in log1p_cols:
        if col in df_x.columns:
            df_x[col] = np.log1p(df_x[col].astype(np.float32))

    # 2. Sinusoidal seasonal encodings (8760h, 168h, 24h, 12h)
    hours = df_x.index.to_numpy(dtype=np.float64)
    seasonal_cols = []
    for freq in ts_periods:
        seasonal_cols.append(
            pd.Series(np.sin(2 * np.pi / freq * hours), index=df_x.index, name=f"sin_{freq}")
        )
        seasonal_cols.append(
            pd.Series(np.cos(2 * np.pi / freq * hours), index=df_x.index, name=f"cos_{freq}")
        )
    if seasonal_cols:
        df_x = pd.concat([df_x, pd.concat(seasonal_cols, axis=1)], axis=1)

    # 3. VMD decomposition replacing raw hourly VMD columns
    if vmd_k >= 1 and vmd_cols:
        ordered_modes = []
        for col in vmd_cols:
            arr = df_x[col].to_numpy(dtype=np.float64)
            cache_key = None
            if vmd_cache is not None:
                cache_key = (col, hashlib.blake2b(arr.tobytes(), digest_size=16).digest())
                if cache_key in vmd_cache:
                    ordered_modes.append(vmd_cache[cache_key])
                    continue

            modes_df = _vmd_decompose_1d(col, arr, vmd_settings)
            modes_df.index = df_x.index
            if vmd_cache is not None and cache_key is not None:
                vmd_cache[cache_key] = modes_df
            ordered_modes.append(modes_df)

        df_vmd_only = pd.concat(ordered_modes, axis=1)
        df_engineered = pd.concat([df_x.drop(columns=vmd_cols), df_vmd_only], axis=1).astype(
            np.float32
        )
    else:
        df_engineered = df_x.astype(np.float32)

    # 4. Frozen training StandardScaler
    scale_cols = scaler_data["scale_feature_names"]
    feature_names = scaler_data["feature_names"]

    missing = [c for c in scale_cols if c not in df_engineered.columns]
    if missing:
        raise ValueError(f"Missing engineered feature(s) required by scaler_X: {missing}")

    mean = np.asarray(scaler_data["scaler_X_mean"], dtype=np.float64)
    scale = np.asarray(scaler_data["scaler_X_scale"], dtype=np.float64)
    safe_scale = np.where(scale == 0.0, 1.0, scale)

    df_scaled = df_engineered.copy()
    vals = df_scaled[scale_cols].to_numpy(dtype=np.float64)
    df_scaled[scale_cols] = ((vals - mean) / safe_scale).astype(np.float32)
    df_scaled = df_scaled.reindex(columns=feature_names).astype(np.float32)

    if df_scaled.isna().any().any():
        nan_cols = df_scaled.columns[df_scaled.isna().any()].tolist()
        raise ValueError(f"NaN values detected in scaled features: {nan_cols}")

    return df_scaled


# --------------------------------------------------------------------------- #
# ------------------------ Compact Atomic HDF5 Writer ----------------------- #
# --------------------------------------------------------------------------- #
def _build_output_filename(input_filename, suffix=cfg.OUTPUT_SUFFIX):
    stem, ext = os.path.splitext(os.path.basename(input_filename))
    if stem.endswith(suffix):
        return f"{stem}{ext}"
    return f"{stem}{suffix}{ext}"


def _build_performance_df(step_name, t_start, ot_start, t_start_str):
    t_end = time.perf_counter()
    ot_end = os.times()
    t_end_str = time.strftime("%Y-%m-%d %H:%M:%S")
    wall_sec = max(0.0, t_end - t_start)
    cpu_sec = (
        max(0.0, ot_end[0] - ot_start[0])
        + max(0.0, ot_end[2] - ot_start[2])
        + max(0.0, ot_end[1] - ot_start[1])
        + max(0.0, ot_end[3] - ot_start[3])
    )

    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss = int(ru) * 1024 if platform.system() == "Linux" else int(ru)
    except Exception:
        peak_rss = 0

    cpu_model = "Unknown"
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if "model name" in line:
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except Exception:
        cpu_model = platform.processor() or "Unknown"

    return pd.DataFrame(
        [
            {
                "step": str(step_name),
                "timestamp_start": str(t_start_str),
                "timestamp_end": str(t_end_str),
                "wall_seconds": float(wall_sec),
                "cpu_seconds": float(cpu_sec),
                "peak_rss_bytes": int(peak_rss),
                "cpu_model": str(cpu_model),
                "hostname": str(socket.gethostname()),
                "slurm_job_id": str(os.environ.get("SLURM_JOB_ID", "N/A")),
                "slurm_partition": str(os.environ.get("SLURM_JOB_PARTITION", "N/A")),
                "slurm_cpus_allocated": str(
                    os.environ.get("SLURM_CPUS_PER_TASK", os.environ.get("SLURM_CPUS_ON_NODE", "1"))
                ),
            }
        ]
    )


def save_compact_grid_h5(
    final_output_path,
    df_raw_nap,
    df_scaled_nap,
    df_pred,
    df_summary,
    df_perf,
    df_raw_legacy=None,
    df_scaled_legacy=None,
):
    """Write a brand-new compact HDF5 file atomically (no Step-1 file copy, no VMD table).

    Uses `format="table"` for the 1-row `summary` and `performance` DataFrames to avoid
    PyTables' ~1 MB per-table fixed-format string VLArray padding (~2.1 MB saved per grid).
    """
    final_path = Path(final_output_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = final_path.with_name(f".{final_path.name}.{os.getpid()}.tmp.h5")

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=PerformanceWarning)
            with pd.HDFStore(str(tmp_path), mode="w", complib="blosc", complevel=9) as store:
                # 1. New NAP-adapted feature tables (actual model input)
                store.put(cfg.H5_KEY_FEATURES_RAW, df_raw_nap)
                store.put(cfg.H5_KEY_FEATURES_SCALED, df_scaled_nap)

                # 2. Optional legacy feature tables (verification baseline ONLY)
                if df_raw_legacy is not None:
                    store.put(cfg.H5_KEY_LEGACY_FEATURES_RAW, df_raw_legacy)
                if df_scaled_legacy is not None:
                    store.put(cfg.H5_KEY_LEGACY_FEATURES_SCALED, df_scaled_legacy)

                # 3. Forward pass predictions (computed from NAP-adapted features_scaled)
                store.put(cfg.H5_KEY_PREDICTION, df_pred)

                # 4. Small metadata tables stored in table format (avoids ~2 MB VLArray bloat)
                store.put(cfg.H5_KEY_SUMMARY, df_summary, format="table")
                store.put(cfg.H5_KEY_PERFORMANCE, df_perf, format="table")

        os.replace(str(tmp_path), str(final_path))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return str(final_path)


# --------------------------------------------------------------------------- #
# ------------------------ Per-Grid Inference Worker ------------------------ #
# --------------------------------------------------------------------------- #
_WORKER_STATE = {}


def _init_worker(model_path, scaler_path, device, torch_threads):
    """Load model and scalers ONCE per worker process."""
    if device == "cpu":
        torch.set_num_threads(max(1, int(torch_threads)))
    scaler_data = load_scalers(scaler_path)
    model, model_cfg = load_surrogate_model(model_path, device=device)
    _WORKER_STATE["model"] = model
    _WORKER_STATE["model_cfg"] = model_cfg
    _WORKER_STATE["scaler_data"] = scaler_data
    _WORKER_STATE["device"] = device
    _WORKER_STATE["model_path"] = model_path


def process_single_grid(
    h5_path,
    output_dir,
    dh_grid_assignment,
    pv_cap_fraction=None,
    save_legacy=cfg.SAVE_LEGACY_FEATURES,
    pv_imperfection_prob=cfg.PV_IMPERFECTION_PROB,
    pv_imperfection_level=cfg.PV_IMPERFECTION_LEVEL,
    pv_rng_base_seed=cfg.PV_RNG_BASE_SEED,
    overwrite=False,
):
    """Run combined feature generation + preprocessing + forward pass for one grid."""
    t_start = time.perf_counter()
    ot_start = os.times()
    t_start_str = time.strftime("%Y-%m-%d %H:%M:%S")

    fname = os.path.basename(str(h5_path))
    out_fname = _build_output_filename(fname, suffix=cfg.OUTPUT_SUFFIX)
    final_output_path = os.path.join(output_dir, out_fname)

    if not overwrite and os.path.isfile(final_output_path):
        return ("skipped", fname, {"output_path": final_output_path})

    try:
        model = _WORKER_STATE["model"]
        model_cfg = _WORKER_STATE["model_cfg"]
        scaler_data = _WORKER_STATE["scaler_data"]
        device = _WORKER_STATE["device"]
        model_path = _WORKER_STATE["model_path"]

        # 1. Extract NAP-adapted (and optionally legacy) 8760 x 19 raw features
        extracted = extract_nap_and_legacy_raw_features(
            h5_path=h5_path,
            dh_grid_assignment=dh_grid_assignment,
            pv_cap_fraction=pv_cap_fraction,
            include_legacy=save_legacy,
            pv_imperfection_prob=pv_imperfection_prob,
            pv_imperfection_level=pv_imperfection_level,
            pv_rng_base_seed=pv_rng_base_seed,
        )
        df_raw_nap = extracted["df_raw_nap"]
        df_raw_legacy = extracted["df_raw_legacy"]
        sn_mva = extracted["trafo_sn_mva"]
        diag = extracted["diagnostics"]

        # 2. Engineer + VMD (with shared cache across unchanged columns) + Scale
        # Intermediate unscaled VMD DataFrames are intentionally NOT saved.
        vmd_cache = {}
        df_scaled_nap = _engineer_and_scale_one(df_raw_nap, scaler_data, vmd_cache=vmd_cache)
        df_scaled_legacy = (
            _engineer_and_scale_one(df_raw_legacy, scaler_data, vmd_cache=vmd_cache)
            if (save_legacy and df_raw_legacy is not None)
            else None
        )

        # 3. Forward pass STRICTLY on NAP-adapted `/surrogate_in/features_scaled`
        df_pred = run_forward_pass(model, model_cfg, df_scaled_nap, scaler_data, device=device)

        # 4. Compute transformer loading vs. nominal capacity sn_mva
        if np.isfinite(sn_mva) and sn_mva > 0:
            df_pred["loading_pct"] = (df_pred["s_mva"] / sn_mva * 100.0).astype(np.float32)
            max_loading_pct = float(df_pred["loading_pct"].max())
            hours_overloaded = int((df_pred["loading_pct"] > 100.0).sum())
            needs_replacement = bool(max_loading_pct > 100.0)
        else:
            df_pred["loading_pct"] = np.float32(np.nan)
            max_loading_pct = float("nan")
            hours_overloaded = -1
            needs_replacement = False

        summary_row = {
            "grid_index": str(extracted["grid_index"]),
            "dso_short": str(extracted["dso_short"]),
            "model_name": str(scaler_data.get("model_name", os.path.basename(model_path))),
            "trafo_sn_mva": float(sn_mva),
            "peak_p_import_mw": float(df_pred["p_mw"].max()),
            "peak_p_feedin_mw": float(df_pred["p_mw"].min()),
            "peak_s_mva": float(df_pred["s_mva"].max()),
            "max_loading_pct": float(max_loading_pct),
            "hours_overloaded_100pct": int(hours_overloaded),
            "needs_replacement": bool(needs_replacement),
            "pv_cap_fraction_applied": float(diag["pv_cap_fraction_applied"]),
            "pv_max_lv_kwp": float(diag["pv_max_lv_kwp"]),
            "pv_max_mv_kwp": float(diag["pv_max_mv_kwp"]),
            "pv_installed_kwp": float(diag["pv_installed_kwp"]),
            "pv_used_fallback_pass2": bool(diag["pv_used_fallback_pass2"]),
            "pv_imperfection_prob": float(diag["pv_imperfection_prob"]),
            "pv_imperfection_level": str(diag["pv_imperfection_level"]),
            "n_hp_buildings": int(diag["n_hp_buildings"]),
            "n_dh_buildings": int(diag["n_dh_buildings"]),
            "n_mv_buildings": int(diag["n_mv_buildings"]),
            "dh_source": str(diag["dh_source"]),
            "legacy_tables_saved": bool(save_legacy),
        }
        df_summary = pd.DataFrame([summary_row])
        df_perf = _build_performance_df(
            "feature_to_forward_pass", t_start, ot_start, t_start_str
        )

        # 5. Save compact HDF5 atomically
        saved_path = save_compact_grid_h5(
            final_output_path=final_output_path,
            df_raw_nap=df_raw_nap,
            df_scaled_nap=df_scaled_nap,
            df_pred=df_pred,
            df_summary=df_summary,
            df_perf=df_perf,
            df_raw_legacy=df_raw_legacy,
            df_scaled_legacy=df_scaled_legacy,
        )

        file_bytes = os.path.getsize(saved_path)
        return (
            "ok",
            fname,
            {
                "output_path": saved_path,
                "file_bytes": file_bytes,
                "wall_sec": time.perf_counter() - t_start,
                "peak_s_mva": summary_row["peak_s_mva"],
                "max_loading_pct": max_loading_pct,
                "n_hp": summary_row["n_hp_buildings"],
                "n_dh": summary_row["n_dh_buildings"],
                "pv_installed_kwp": summary_row["pv_installed_kwp"],
                "pv_max_lv_kwp": summary_row["pv_max_lv_kwp"],
            },
        )
    except Exception as exc:
        return ("error", fname, f"{type(exc).__name__}: {exc}")


def _worker_star(task):
    return process_single_grid(**task)


# --------------------------------------------------------------------------- #
# ------------------------ Input Grid Discovery ----------------------------- #
# --------------------------------------------------------------------------- #
def _parse_grid_id_filter(grid_ids):
    """Parse one or more grid IDs (comma/space separated) into normalized lookup sets.

    Returns:
        tuple[set[str] | None, list[str]]:
            - valid_id_variants: all zero-padded/unpadded string forms to match filenames
            - canonical_tokens: deduplicated canonical tokens as provided by the user
    """
    if grid_ids is None:
        return None, []

    if isinstance(grid_ids, (list, tuple, set)):
        raw_tokens = [str(item) for item in grid_ids]
    else:
        raw_tokens = [str(grid_ids)]

    tokens = []
    for raw in raw_tokens:
        for tok in re.split(r"[\s,;]+", raw.strip()):
            if tok:
                tokens.append(tok)

    if not tokens:
        return None, []

    valid_variants = set()
    canonical_tokens = []
    seen_canon = set()
    for tok in tokens:
        try:
            val = int(tok)
            variants = {str(val), f"{val:04d}", f"{val:05d}", tok}
            canon = str(val)
        except ValueError:
            variants = {tok, tok.zfill(4), tok.zfill(5)}
            canon = tok
        valid_variants.update(variants)
        if canon not in seen_canon:
            seen_canon.add(canon)
            canonical_tokens.append(canon)

    return valid_variants, canonical_tokens


def _canonical_grid_id(gid):
    """Normalize a grid ID string for matching against canonical requested tokens."""
    try:
        return str(int(str(gid).strip()))
    except ValueError:
        return str(gid).strip()


def discover_grids(
    input_dir,
    grid_id=None,
    grid_ids=None,
    dso_filter=None,
    suffix=cfg.INPUT_SUFFIX,
    limit=0,
    random_grids=0,
    random_seed=None,
):
    """Discover matching `*_DmdAllocated.h5` grids grouped by DSO (deduplicated).

    Supports:
    - Filtering by one or more explicit `grid_ids` (or legacy single `grid_id`).
    - Filtering by DSO short codes (`dso_filter`).
    - Sampling `random_grids` randomly per DSO without replacement (`random_seed` optional).
    - Taking the first `limit` sorted grids per DSO (when `random_grids == 0`).
    """
    entries = []
    with os.scandir(input_dir) as it:
        for entry in it:
            if entry.name.endswith(suffix):
                entries.append((entry.name, entry.path))
    entries.sort(key=lambda x: x[0])

    effective_grid_ids = grid_ids if grid_ids is not None else grid_id
    valid_id_prefixes, requested_canonical = _parse_grid_id_filter(effective_grid_ids)

    by_dso = {}
    seen = set()
    matched_canonical = set()

    for name, full_path in entries:
        gid, dso_short = parse_filename_grid_and_dso(name)
        dso_key = dso_short if dso_short else "UNKNOWN"

        if valid_id_prefixes is not None and gid not in valid_id_prefixes:
            continue
        if dso_filter is not None and dso_key not in dso_filter:
            continue

        dedup_key = (dso_key, gid)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        matched_canonical.add(_canonical_grid_id(gid))

        by_dso.setdefault(dso_key, []).append((gid, full_path))

    # Warn clearly if any explicitly requested grid ID was not found
    if requested_canonical:
        missing_ids = [cid for cid in requested_canonical if cid not in matched_canonical]
        if missing_ids:
            print(
                f"[WARNING] Requested grid ID(s) not found in '{input_dir}': {', '.join(missing_ids)}",
                file=sys.stderr,
                flush=True,
            )

    if random_grids and int(random_grids) > 0:
        k = int(random_grids)
        rng = random.Random(random_seed)
        for dso_key in sorted(by_dso.keys()):
            pool = by_dso[dso_key]
            if len(pool) > k:
                sampled = rng.sample(pool, k)
                sampled.sort(key=lambda x: x[0])
                by_dso[dso_key] = sampled
    elif limit and int(limit) > 0:
        for dso_key in list(by_dso.keys()):
            by_dso[dso_key] = by_dso[dso_key][: int(limit)]

    return by_dso


# --------------------------------------------------------------------------- #
# ---------------------------------- CLI ------------------------------------ #
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(
        description="Combined Step 3 + Step 4: NAP-adapted Feature Generation + Transformer Forward Pass."
    )
    parser.add_argument(
        "target",
        nargs="?",
        default="ALL",
        help="DSO short code(s) (e.g. SWM, RegB, SWU,SWA or ALL). Defaults to ALL.",
    )
    parser.add_argument(
        "--grid-ids",
        "--grid-id",
        dest="grid_ids",
        nargs="+",
        default=None,
        help=(
            "Process only specific grid ID(s), comma- and/or space-separated "
            "(e.g. --grid-ids 58270,58273,58306 or --grid-ids 58270 58273)."
        ),
    )
    parser.add_argument(
        "--random-grids",
        nargs="?",
        const=cfg.DEFAULT_RANDOM_GRIDS,
        default=0,
        type=int,
        help=(
            f"Randomly select N grids per DSO (default when flag is passed without a number: "
            f"{cfg.DEFAULT_RANDOM_GRIDS})."
        ),
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="Optional integer RNG seed for --random-grids (default: fresh random seed, logged to stdout).",
    )
    parser.add_argument(
        "--input-dir",
        default=cfg.DATA_GRID_DIR,
        help=f"Input directory with *_DmdAllocated.h5 files (default: {cfg.DATA_GRID_DIR}).",
    )
    parser.add_argument(
        "--dh-dir",
        default=cfg.DH_ASSIGNMENT_DIR,
        help=f"Directory with <DSO>_buildings_DH_HP_assignment tables (default: {cfg.DH_ASSIGNMENT_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Output directory for compact *_Featured_Predicted.h5 files "
            f"(default: {cfg.STORAGE_DIR}; automatically switches to "
            f"{cfg.STORAGE_DIR_WITH_LEGACY} when --with-legacy is enabled)."
        ),
    )
    parser.add_argument(
        "--model-path",
        default=cfg.MODEL_PATH,
        help="Path to trained Transformer .pt checkpoint.",
    )
    parser.add_argument(
        "--scaler-path",
        default=cfg.SCALER_PATH,
        help="Path to matching frozen training scalers_*.json.",
    )
    parser.add_argument(
        "--n-cpu",
        type=int,
        default=1,
        help="Number of parallel worker processes (default: 1).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda", "auto"],
        help="PyTorch device (default: cpu).",
    )
    parser.add_argument(
        "--pv-cap-override",
        type=float,
        default=None,
        help="Optional single PV kWp cap fraction overriding PV_CAP_FRACTION_BY_DSO.",
    )
    parser.add_argument(
        "--pv-imperfection-prob",
        type=float,
        default=cfg.PV_IMPERFECTION_PROB,
        help=f"PV greedy imperfection probability (default: {cfg.PV_IMPERFECTION_PROB}).",
    )
    parser.add_argument(
        "--pv-imperfection-level",
        default=cfg.PV_IMPERFECTION_LEVEL,
        choices=["building", "roof_section"],
        help=f"Granularity of PV imperfection flip (default: {cfg.PV_IMPERFECTION_LEVEL}).",
    )
    legacy_group = parser.add_mutually_exclusive_group()
    legacy_group.add_argument(
        "--with-legacy",
        action="store_true",
        help=(
            "Also compute and save /surrogate_in/legacy/* tables for verification/testing. "
            "Unless --output-dir is explicitly set, writes to STORAGE_DIR_WITH_LEGACY."
        ),
    )
    legacy_group.add_argument(
        "--no-legacy",
        action="store_true",
        help="Skip saving /surrogate_in/legacy/* tables (already the default).",
    )
    parser.add_argument(
        "--allow-missing-dh",
        action="store_true",
        help="If a grid is absent from the DH table, fall back to all LV buildings as HP instead of failing.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess grids even if their output *_Featured_Predicted.h5 already exists.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Take the first N sorted grids per DSO for deterministic smoke tests (0 = all).",
    )
    args = parser.parse_args()

    if args.random_grids < 0:
        parser.error("--random-grids must be a non-negative integer.")
    if args.random_grids > 0 and args.grid_ids is not None:
        parser.error("Cannot combine --random-grids with --grid-ids.")
    if args.random_grids > 0 and args.limit > 0:
        parser.error("Cannot combine --random-grids with --limit.")

    t_all = time.perf_counter()

    # Legacy tables are disabled by default (`SAVE_LEGACY_FEATURES = False`);
    # opt in explicitly with `--with-legacy`.
    if args.with_legacy:
        save_legacy = True
    elif args.no_legacy:
        save_legacy = False
    else:
        save_legacy = bool(cfg.SAVE_LEGACY_FEATURES)

    # Route outputs automatically to STORAGE_DIR_WITH_LEGACY when saving legacy tables,
    # unless the caller explicitly passed --output-dir.
    if args.output_dir is not None:
        output_dir = args.output_dir
    elif save_legacy:
        output_dir = cfg.STORAGE_DIR_WITH_LEGACY
    else:
        output_dir = cfg.STORAGE_DIR

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    if args.target.strip().upper() == "ALL":
        dso_filter = None
    else:
        dso_filter = {tok.strip() for tok in args.target.split(",") if tok.strip()}

    # Generate an explicit seed when --random-grids is active so the exact sample is logged
    effective_random_seed = None
    if args.random_grids > 0:
        effective_random_seed = (
            args.random_seed
            if args.random_seed is not None
            else int.from_bytes(os.urandom(4), "little")
        )

    by_dso = discover_grids(
        args.input_dir,
        grid_ids=args.grid_ids,
        dso_filter=dso_filter,
        suffix=cfg.INPUT_SUFFIX,
        limit=args.limit,
        random_grids=args.random_grids,
        random_seed=effective_random_seed,
    )
    total_grids = sum(len(v) for v in by_dso.values())
    if total_grids == 0:
        print(
            f"[ERROR] No matching *{cfg.INPUT_SUFFIX} files found in '{args.input_dir}'.",
            file=sys.stderr,
        )
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)
    n_workers = max(1, int(args.n_cpu))
    # Avoid CPU oversubscription: each worker uses 1 PyTorch thread when running in parallel
    torch_threads_per_worker = 1 if n_workers > 1 else max(1, int(args.n_cpu))

    print("=" * 80)
    print("Combined Step 3 + Step 4: NAP Feature Generation -> Transformer Forward Pass")
    print(f"  Input dir       : {args.input_dir}")
    print(f"  DH table dir    : {args.dh_dir}")
    print(f"  Output dir      : {output_dir}")
    print(f"  Model           : {os.path.basename(args.model_path)} (device={device})")
    print(f"  DSOs / Grids    : {len(by_dso)} DSO(s), {total_grids:,} grid(s)")
    if args.random_grids > 0:
        print(f"  Selection mode  : random ({args.random_grids}/DSO, seed={effective_random_seed})")
    elif args.grid_ids is not None:
        print(f"  Selection mode  : explicit grid IDs")
    elif args.limit > 0:
        print(f"  Selection mode  : first {args.limit} sorted grid(s)/DSO")
    else:
        print("  Selection mode  : all matching grids")
    print(f"  Workers         : {n_workers} | Save legacy tables: {save_legacy}")
    print(
        f"  PV imperfection : p={args.pv_imperfection_prob:.2f} "
        f"(level={args.pv_imperfection_level}, seed={cfg.PV_RNG_BASE_SEED})"
    )
    if args.random_grids > 0 or args.grid_ids is not None or total_grids <= 20:
        for dso_k in sorted(by_dso.keys()):
            ids_str = ", ".join(gid for gid, _ in by_dso[dso_k])
            print(f"  Selected [{dso_k}] : {ids_str}")
    print("=" * 80, flush=True)

    n_ok = 0
    n_skipped = 0
    n_errors = 0
    total_bytes = 0
    error_list = []

    for dso_short in sorted(by_dso.keys()):
        grid_items = by_dso[dso_short]
        t_dso = time.perf_counter()

        # Load this DSO's Step-2 DH assignment table ONCE for all its grids
        print(f"\n[{dso_short}] Loading DH/HP assignment table from '{args.dh_dir}'...", flush=True)
        dh_lookup = DsoDhLookup.from_dso_dir(args.dh_dir, dso_short)
        print(
            f"[{dso_short}] Loaded DH assignments for {len(dh_lookup):,} grids "
            f"from '{os.path.basename(dh_lookup.source_path)}' in {time.perf_counter() - t_dso:.2f}s.",
            flush=True,
        )

        # Build lightweight per-grid task payloads
        tasks = []
        for gid, h5_path in grid_items:
            fname = os.path.basename(h5_path)
            dh_assign = dh_lookup.get_grid_assignment(fname, grid_index=gid)
            if dh_assign is None and not args.allow_missing_dh:
                n_errors += 1
                msg = f"Grid '{fname}' (id={gid}) not found in DH table '{dh_lookup.source_path}'"
                error_list.append((fname, msg))
                print(f"  [ERROR] {msg}", file=sys.stderr, flush=True)
                continue

            tasks.append(
                {
                    "h5_path": h5_path,
                    "output_dir": output_dir,
                    "dh_grid_assignment": dh_assign,
                    "pv_cap_fraction": args.pv_cap_override,
                    "save_legacy": save_legacy,
                    "pv_imperfection_prob": args.pv_imperfection_prob,
                    "pv_imperfection_level": args.pv_imperfection_level,
                    "pv_rng_base_seed": cfg.PV_RNG_BASE_SEED,
                    "overwrite": args.overwrite,
                }
            )

        if not tasks:
            continue

        log_every = max(1, min(200, len(tasks) // 10 or 1))
        dso_ok = 0
        dso_skip = 0
        dso_err = 0

        if n_workers == 1 or len(tasks) == 1:
            if not _WORKER_STATE:
                _init_worker(args.model_path, args.scaler_path, device, torch_threads_per_worker)
            for idx, t in enumerate(tasks, 1):
                status, fname, payload = process_single_grid(**t)
                if status == "ok":
                    n_ok += 1
                    dso_ok += 1
                    total_bytes += payload["file_bytes"]
                elif status == "skipped":
                    n_skipped += 1
                    dso_skip += 1
                else:
                    n_errors += 1
                    dso_err += 1
                    error_list.append((fname, payload))
                    print(f"  [ERROR] {fname}: {payload}", file=sys.stderr, flush=True)

                if idx % log_every == 0 or idx == len(tasks):
                    print(
                        f"  [{dso_short}] {idx:,}/{len(tasks):,} | ok={dso_ok:,} skip={dso_skip:,} "
                        f"err={dso_err:,} | elapsed={time.perf_counter() - t_dso:.1f}s",
                        flush=True,
                    )
        else:
            with ProcessPoolExecutor(
                max_workers=min(n_workers, len(tasks)),
                initializer=_init_worker,
                initargs=(args.model_path, args.scaler_path, device, torch_threads_per_worker),
            ) as executor:
                futures = [executor.submit(_worker_star, t) for t in tasks]
                for idx, fut in enumerate(as_completed(futures), 1):
                    status, fname, payload = fut.result()
                    if status == "ok":
                        n_ok += 1
                        dso_ok += 1
                        total_bytes += payload["file_bytes"]
                    elif status == "skipped":
                        n_skipped += 1
                        dso_skip += 1
                    else:
                        n_errors += 1
                        dso_err += 1
                        error_list.append((fname, payload))
                        print(f"  [ERROR] {fname}: {payload}", file=sys.stderr, flush=True)

                    if idx % log_every == 0 or idx == len(tasks):
                        print(
                            f"  [{dso_short}] {idx:,}/{len(tasks):,} | ok={dso_ok:,} skip={dso_skip:,} "
                            f"err={dso_err:,} | elapsed={time.perf_counter() - t_dso:.1f}s",
                            flush=True,
                        )

    avg_mb = (total_bytes / n_ok / 1e6) if n_ok > 0 else 0.0
    print("\n" + "=" * 80)
    print(
        f"DONE in {time.perf_counter() - t_all:.1f}s | "
        f"ok={n_ok:,}, skipped={n_skipped:,}, errors={n_errors:,} | "
        f"written={total_bytes / 1e6:.2f} MB (avg {avg_mb:.3f} MB/grid)"
    )
    print("=" * 80)

    if n_errors > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
