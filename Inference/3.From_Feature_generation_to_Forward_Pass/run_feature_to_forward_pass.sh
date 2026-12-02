#!/bin/bash
# ==============================================================================
# Self-submitting SLURM runner for Combined Step 3 + Step 4
# (NAP Feature Generation -> Preprocessing -> Transformer Forward Pass)
# on the LRZ Linux Cluster.
#
# Defaults:
#   - Legacy tables DISABLED (writes to 3.Featured_and_ForwardPast/).
#   - Pass --with-legacy to include /surrogate_in/legacy/* tables; output
#     automatically switches to 3.Featured_and_ForwardPast/Test_withLegacyFeatures_finalPVcap/
#     unless --output-dir is explicitly specified.
#   - Walltime is auto-scaled from the RegB benchmark (858 grids = 13 min on 8 CPUs)
#     according to DSO grid count, selection flags, legacy mode, and CPUs.
#     Override any time via --time / --walltime D-HH:MM:SS.
#
# Usage (run directly on the LRZ login node):
#   ./run_feature_to_forward_pass.sh RegB --dry-run
#   ./run_feature_to_forward_pass.sh RegB
#   ./run_feature_to_forward_pass.sh SWM --random-grids              # 5 random grids
#   ./run_feature_to_forward_pass.sh SWM --random-grids 10           # 10 random grids
#   ./run_feature_to_forward_pass.sh RegB --random-grids --with-legacy
#   ./run_feature_to_forward_pass.sh --grid-ids 58270,58273,58306 --with-legacy
#   ./run_feature_to_forward_pass.sh SWU,MFrak,RegB,SWA,AllgN
#   ./run_feature_to_forward_pass.sh ALL
#
# Options:
#   --with-legacy                Save /surrogate_in/legacy/* (routes to Test_withLegacyFeatures_finalPVcap/)
#   --no-legacy                  Disable legacy tables (default)
#   --random-grids [N]           Run N randomly selected grids per DSO (default N=5 if omitted)
#   --random-seed INT            Optional RNG seed for --random-grids
#   --grid-ids ID1,ID2,...       Run specific grid ID(s) (also accepts --grid-id and space-separated IDs)
#   --limit N                    Run the first N sorted grids per DSO (deterministic smoke test)
#   --overwrite                  Reprocess grids even if output .h5 already exists
#   --preset NAME                cm4_tiny (default, 56 CPUs) | cm4_inter (56) | serial_std (8) | serial_long (8)
#   --time|--walltime D-HH:MM:SS Override auto-computed SLURM walltime
#   --cluster/--partition/--qos  Manual SLURM overrides (pass --qos "" for none)
#   --cpus N / --mem SIZE        Override CPU count or memory allocation
#   --input-dir/--dh-dir/--output-dir PATH   Override data directories
#   --dry-run                    Print sbatch command and resolved settings without submitting
# ==============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------- #
# ------------------------- User Configuration ------------------------------- #
# ---------------------------------------------------------------------------- #
DSO_SHORT="${DSO_SHORT:-}"
PRESET="${PRESET:-cm4_tiny}"   # cm4_tiny (56 CPUs) | cm4_inter (56 CPUs) | serial_std (8 CPUs) | serial_long (8 CPUs)

INPUT_DIR="${INPUT_DIR:-/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/Step_by_Step/1.Cheap_Ground_Truthed}"
DH_DIR="${DH_DIR:-/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/Step_by_Step/2.DH_assigned}"
DEFAULT_OUTPUT_DIR="/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/Step_by_Step/3.Featured_and_ForwardPast"
LEGACY_OUTPUT_DIR="/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/Step_by_Step/3.Featured_and_ForwardPast/Test_withLegacyFeatures_finalPVcap"
OUTPUT_DIR="${OUTPUT_DIR:-}"

# Default: WITHOUT legacy tables (opt in via --with-legacy or WITH_LEGACY=1)
WITH_LEGACY="${WITH_LEGACY:-0}"
if [ "${NO_LEGACY:-0}" = "1" ]; then
  WITH_LEGACY=0
fi
OVERWRITE="${OVERWRITE:-0}"
LIMIT="${LIMIT:-0}"
RANDOM_GRIDS="${RANDOM_GRIDS:-0}"
RANDOM_SEED="${RANDOM_SEED:-}"
GRID_IDS="${GRID_IDS:-}"
PV_IMPERFECTION_LEVEL="${PV_IMPERFECTION_LEVEL:-building}"

CLUSTER="${CLUSTER:-}"
PARTITION="${PARTITION:-}"
QOS="${QOS:-__PRESET__}"
CPUS_PER_TASK="${CPUS_PER_TASK:-}"
MEM="${MEM:-__PRESET__}"
WALLTIME="${WALLTIME:-}"

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  SCRIPT_DIR="$SLURM_SUBMIT_DIR"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
SCRIPT_PATH="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"

# Helper: resolve default output directory based on WITH_LEGACY
resolve_output_dir() {
  if [ -z "$OUTPUT_DIR" ]; then
    if [ "$WITH_LEGACY" = "1" ]; then
      OUTPUT_DIR="$LEGACY_OUTPUT_DIR"
    else
      OUTPUT_DIR="$DEFAULT_OUTPUT_DIR"
    fi
  fi
}

# ============================================================================ #
# MODE 2: SLURM COMPUTE NODE WORKER                                            #
# ============================================================================ #
if [ -n "${SLURM_JOB_ID:-}" ]; then
  cd "$SCRIPT_DIR"
  mkdir -p logs/normal logs/errors

  if [ "$#" -ge 1 ] && [[ ! "$1" =~ ^- ]]; then
    DSO_SHORT="$1"
  fi
  if [ -z "$DSO_SHORT" ]; then
    DSO_SHORT="$( [ -n "$GRID_IDS" ] && echo "ALL" || echo "SWU" )"
  fi
  resolve_output_dir

  module load miniforge3
  module list

  eval "$(conda shell.bash hook)"
  conda activate inference

  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  export VECLIB_MAXIMUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1
  export HDF5_USE_FILE_LOCKING=FALSE
  export PYTORCH_NVML_DISABLE=1
  export PYTHONDONTWRITEBYTECODE=1

  echo "========================================================================"
  echo "Combined Step 3+4 Worker Started: $(date +"%Y-%m-%d %H:%M:%S")"
  echo "SLURM Job ID   : ${SLURM_JOB_ID}"
  echo "Cluster / Part : ${SLURM_CLUSTER_NAME:-N/A} / ${SLURM_JOB_PARTITION:-N/A}"
  echo "CPUs allocated : ${SLURM_CPUS_PER_TASK:-1}"
  echo "DSO_SHORT      : ${DSO_SHORT}"
  echo "INPUT_DIR      : ${INPUT_DIR}"
  echo "DH_DIR         : ${DH_DIR}"
  echo "OUTPUT_DIR     : ${OUTPUT_DIR}"
  echo "WITH_LEGACY    : ${WITH_LEGACY}"
  [ "${RANDOM_GRIDS:-0}" -gt 0 ] && echo "RANDOM_GRIDS   : ${RANDOM_GRIDS} (seed=${RANDOM_SEED:-random})"
  [ -n "${GRID_IDS:-}" ] && echo "GRID_IDS       : ${GRID_IDS}"
  [ "${LIMIT:-0}" -gt 0 ] && echo "LIMIT          : ${LIMIT}"
  echo "========================================================================"

  CMD=(
    srun python3 main.py "$DSO_SHORT"
    --input-dir "$INPUT_DIR"
    --dh-dir "$DH_DIR"
    --output-dir "$OUTPUT_DIR"
    --n-cpu "${SLURM_CPUS_PER_TASK:-1}"
    --device cpu
    --pv-imperfection-level "$PV_IMPERFECTION_LEVEL"
  )
  [ "$WITH_LEGACY" = "1" ] && CMD+=(--with-legacy)
  [ "$OVERWRITE" = "1" ] && CMD+=(--overwrite)
  [ "${LIMIT:-0}" -gt 0 ] && CMD+=(--limit "$LIMIT")
  if [ "${RANDOM_GRIDS:-0}" -gt 0 ]; then
    CMD+=(--random-grids "$RANDOM_GRIDS")
    [ -n "${RANDOM_SEED:-}" ] && CMD+=(--random-seed "$RANDOM_SEED")
  fi
  [ -n "${GRID_IDS:-}" ] && CMD+=(--grid-ids "$GRID_IDS")

  "${CMD[@]}"

  echo "========================================================================"
  echo "Combined Step 3+4 Worker Finished: $(date +"%Y-%m-%d %H:%M:%S")"
  echo "========================================================================"
  exit 0
fi

# ============================================================================ #
# MODE 1: LOGIN NODE LAUNCHER                                                  #
# ============================================================================ #
DRY_RUN=0
WALLTIME_EXPLICIT=0
[ -n "$WALLTIME" ] && WALLTIME_EXPLICIT=1

append_grid_ids() {
  local raw="$1"
  if [ -z "$GRID_IDS" ]; then
    GRID_IDS="$raw"
  else
    GRID_IDS="${GRID_IDS},${raw}"
  fi
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --preset)                  PRESET="$2"; shift 2 ;;
    --preset=*)                PRESET="${1#*=}"; shift ;;
    --cluster)                 CLUSTER="$2"; shift 2 ;;
    --cluster=*)               CLUSTER="${1#*=}"; shift ;;
    --partition)               PARTITION="$2"; shift 2 ;;
    --partition=*)             PARTITION="${1#*=}"; shift ;;
    --qos)                     QOS="$2"; shift 2 ;;
    --qos=*)                   QOS="${1#*=}"; shift ;;
    --input-dir)               INPUT_DIR="$2"; shift 2 ;;
    --input-dir=*)             INPUT_DIR="${1#*=}"; shift ;;
    --dh-dir)                  DH_DIR="$2"; shift 2 ;;
    --dh-dir=*)                DH_DIR="${1#*=}"; shift ;;
    --output-dir)              OUTPUT_DIR="$2"; shift 2 ;;
    --output-dir=*)            OUTPUT_DIR="${1#*=}"; shift ;;
    --cpus)                    CPUS_PER_TASK="$2"; shift 2 ;;
    --cpus=*)                  CPUS_PER_TASK="${1#*=}"; shift ;;
    --mem)                     MEM="$2"; shift 2 ;;
    --mem=*)                   MEM="${1#*=}"; shift ;;
    --walltime|--time)         WALLTIME="$2"; WALLTIME_EXPLICIT=1; shift 2 ;;
    --walltime=*|--time=*)     WALLTIME="${1#*=}"; WALLTIME_EXPLICIT=1; shift ;;
    --limit)                   LIMIT="$2"; shift 2 ;;
    --limit=*)                 LIMIT="${1#*=}"; shift ;;
    --random-grids)
      if [ "$#" -ge 2 ] && [[ "$2" =~ ^[0-9]+$ ]]; then
        RANDOM_GRIDS="$2"
        shift 2
      else
        RANDOM_GRIDS=5
        shift
      fi
      ;;
    --random-grids=*)          RANDOM_GRIDS="${1#*=}"; shift ;;
    --random-seed)             RANDOM_SEED="$2"; shift 2 ;;
    --random-seed=*)           RANDOM_SEED="${1#*=}"; shift ;;
    --grid-ids|--grid-id)
      if [ "$#" -lt 2 ]; then
        echo "ERROR: $1 requires at least one grid ID." >&2
        exit 1
      fi
      append_grid_ids "$2"
      shift 2
      # Also consume additional space-separated numeric grid ID tokens (e.g. --grid-ids 58270 58273)
      while [ "$#" -ge 1 ] && [[ "$1" =~ ^[0-9,]+$ ]]; do
        append_grid_ids "$1"
        shift
      done
      ;;
    --grid-ids=*|--grid-id=*)  append_grid_ids "${1#*=}"; shift ;;
    --pv-imperfection-level)   PV_IMPERFECTION_LEVEL="$2"; shift 2 ;;
    --pv-imperfection-level=*) PV_IMPERFECTION_LEVEL="${1#*=}"; shift ;;
    --with-legacy)             WITH_LEGACY=1; shift ;;
    --no-legacy)               WITH_LEGACY=0; shift ;;
    --overwrite)               OVERWRITE=1; shift ;;
    --dry-run)                 DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,40p' "$SCRIPT_PATH"
      exit 0
      ;;
    *)
      if [[ "$1" != -* ]]; then
        DSO_SHORT="$1"
        shift
      else
        echo "Unknown option: $1" >&2
        exit 1
      fi
      ;;
  esac
done

# Validate mutually incompatible selection flags
if [ "$RANDOM_GRIDS" -gt 0 ] && [ -n "$GRID_IDS" ]; then
  echo "ERROR: Cannot combine --random-grids with --grid-ids." >&2
  exit 1
fi
if [ "$RANDOM_GRIDS" -gt 0 ] && [ "$LIMIT" -gt 0 ]; then
  echo "ERROR: Cannot combine --random-grids with --limit." >&2
  exit 1
fi

# Default DSO target: ALL when explicit --grid-ids are given without a DSO; otherwise SWU
if [ -z "$DSO_SHORT" ]; then
  if [ -n "$GRID_IDS" ]; then
    DSO_SHORT="ALL"
  else
    DSO_SHORT="SWU"
  fi
fi

# Route output directory automatically based on WITH_LEGACY (unless explicitly overridden)
resolve_output_dir

case "$PRESET" in
  cm4_tiny)
    CLUSTER="${CLUSTER:-cm4}"
    PARTITION="${PARTITION:-cm4_tiny}"
    [ "$QOS" = "__PRESET__" ] && QOS="cm4_tiny"
    CPUS_PER_TASK="${CPUS_PER_TASK:-56}"
    [ "$MEM" = "__PRESET__" ] && MEM=""
    PRESET_MAX_MIN=2880   # 48 h
    ;;
  cm4_inter)
    CLUSTER="${CLUSTER:-inter}"
    PARTITION="${PARTITION:-cm4_inter}"
    [ "$QOS" = "__PRESET__" ] && QOS=""
    CPUS_PER_TASK="${CPUS_PER_TASK:-56}"
    [ "$MEM" = "__PRESET__" ] && MEM=""
    PRESET_MAX_MIN=480    # 8 h
    ;;
  serial_std)
    CLUSTER="${CLUSTER:-serial}"
    PARTITION="${PARTITION:-serial_std}"
    [ "$QOS" = "__PRESET__" ] && QOS=""
    CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
    [ "$MEM" = "__PRESET__" ] && MEM="32G"
    PRESET_MAX_MIN=1440   # 24 h
    ;;
  serial_long)
    CLUSTER="${CLUSTER:-serial}"
    PARTITION="${PARTITION:-serial_long}"
    [ "$QOS" = "__PRESET__" ] && QOS="cm4_serial_long"
    CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
    [ "$MEM" = "__PRESET__" ] && MEM="32G"
    PRESET_MAX_MIN=10080  # 7 days
    ;;
  *)
    echo "ERROR: Unknown preset '$PRESET' (use cm4_tiny, cm4_inter, serial_std, or serial_long)." >&2
    exit 1
    ;;
esac

# ---------------------------------------------------------------------------- #
# ------- Auto-compute SLURM Walltime from RegB Benchmark (13m / 858g) ------- #
# ---------------------------------------------------------------------------- #
# Measured on LRZ serial_long (8 CPUs, with legacy): RegB (858 grids) = 13 min
# -> ~7.27 CPU-s/grid. Without legacy (~40% fewer VMD calls) -> ~4.5-5.5 CPU-s/grid.
# We budget with ~2x safety margin (11 CPU-s/grid no-legacy, 15 CPU-s/grid with-legacy)
# plus 5-10 min startup/DH-table overhead, rounded cleanly up.
dso_grid_count() {
  case "$1" in
    SWU)   echo 356 ;;
    MFrak) echo 841 ;;
    RegB)  echo 858 ;;
    SWA)   echo 880 ;;
    AllgN) echo 1651 ;;
    SWM)   echo 4230 ;;
    Nrgie) echo 6446 ;;
    LEW)   echo 7011 ;;
    nVNB)  echo 24469 ;;
    ByWrk) echo 38870 ;;
    ALL|all) echo 85612 ;;
    *)     echo -1 ;;
  esac
}

ESTIMATED_GRIDS=0
UNKNOWN_DSO=0

if [ -n "$GRID_IDS" ]; then
  IFS=',' read -ra _gid_arr <<< "$GRID_IDS"
  for _g in "${_gid_arr[@]}"; do
    [ -n "$_g" ] && ESTIMATED_GRIDS=$((ESTIMATED_GRIDS + 1))
  done
else
  IFS=',' read -ra _dso_arr <<< "$DSO_SHORT"
  for _d in "${_dso_arr[@]}"; do
    _cnt="$(dso_grid_count "$_d")"
    if [ "$_cnt" -lt 0 ]; then
      UNKNOWN_DSO=1
      break
    fi
    if [ "${_d^^}" = "ALL" ]; then
      if [ "$RANDOM_GRIDS" -gt 0 ]; then
        ESTIMATED_GRIDS=$((ESTIMATED_GRIDS + 10 * RANDOM_GRIDS))
      elif [ "$LIMIT" -gt 0 ]; then
        ESTIMATED_GRIDS=$((ESTIMATED_GRIDS + 10 * LIMIT))
      else
        ESTIMATED_GRIDS=$((ESTIMATED_GRIDS + _cnt))
      fi
    else
      if [ "$RANDOM_GRIDS" -gt 0 ]; then
        _eff=$(( _cnt < RANDOM_GRIDS ? _cnt : RANDOM_GRIDS ))
        ESTIMATED_GRIDS=$((ESTIMATED_GRIDS + _eff))
      elif [ "$LIMIT" -gt 0 ]; then
        _eff=$(( _cnt < LIMIT ? _cnt : LIMIT ))
        ESTIMATED_GRIDS=$((ESTIMATED_GRIDS + _eff))
      else
        ESTIMATED_GRIDS=$((ESTIMATED_GRIDS + _cnt))
      fi
    fi
  done
fi

if [ "$WALLTIME_EXPLICIT" = "0" ]; then
  if [ "$UNKNOWN_DSO" = "1" ] || [ "$ESTIMATED_GRIDS" -le 0 ]; then
    AUTO_MIN=$(( CPUS_PER_TASK >= 32 ? 120 : 240 ))
  else
    CPU_SEC_BUDGET=$(( WITH_LEGACY == 1 ? 15 : 11 ))
    OVERHEAD_MIN=$(( ESTIMATED_GRIDS <= 100 ? 5 : 10 ))
    DENOM=$(( CPUS_PER_TASK * 60 ))
    WORK_MIN=$(( (ESTIMATED_GRIDS * CPU_SEC_BUDGET + DENOM - 1) / DENOM ))
    RAW_MIN=$(( WORK_MIN + OVERHEAD_MIN ))
    [ "$RAW_MIN" -lt 15 ] && RAW_MIN=15
    STEP=$(( RAW_MIN < 60 ? 5 : 15 ))
    AUTO_MIN=$(( ((RAW_MIN + STEP - 1) / STEP) * STEP ))
  fi

  _days=$(( AUTO_MIN / 1440 ))
  _hrs=$(( (AUTO_MIN % 1440) / 60 ))
  _mins=$(( AUTO_MIN % 60 ))
  WALLTIME=$(printf "%d-%02d:%02d:00" "$_days" "$_hrs" "$_mins")

  if [ "$AUTO_MIN" -gt "$PRESET_MAX_MIN" ]; then
    echo "[WARNING] Auto-computed walltime (${WALLTIME}) exceeds preset '${PRESET}' limit." >&2
    echo "          Consider --preset cm4_tiny (56 CPUs) or --preset serial_long (7d), or pass --time manually." >&2
  fi
fi

mkdir -p "${SCRIPT_DIR}/logs/normal" "${SCRIPT_DIR}/logs/errors"
JOB_TAG="${DSO_SHORT//,/_}"
if [ -n "$GRID_IDS" ]; then
  JOB_TAG="gridIDs_${ESTIMATED_GRIDS}"
elif [ "$RANDOM_GRIDS" -gt 0 ]; then
  JOB_TAG="${JOB_TAG}_rand${RANDOM_GRIDS}"
elif [ "$LIMIT" -gt 0 ]; then
  JOB_TAG="${JOB_TAG}_lim${LIMIT}"
fi
[ "$WITH_LEGACY" = "1" ] && JOB_TAG="${JOB_TAG}_leg"

# Export worker configuration in the shell environment and pass `--export=ALL`
# so comma-separated values (e.g. DSO_SHORT=SWU,RegB or GRID_IDS=58270,58273)
# are NEVER split by SLURM's `--export` comma delimiter.
export DSO_SHORT INPUT_DIR DH_DIR OUTPUT_DIR WITH_LEGACY OVERWRITE LIMIT RANDOM_GRIDS RANDOM_SEED GRID_IDS PV_IMPERFECTION_LEVEL

SBATCH_CMD=(
  sbatch
  --job-name="s34_${JOB_TAG}"
  --output="${SCRIPT_DIR}/logs/normal/s34_${JOB_TAG}-%j.out"
  --error="${SCRIPT_DIR}/logs/errors/s34_${JOB_TAG}-%j.err"
  --clusters="$CLUSTER"
  --partition="$PARTITION"
  --nodes=1
  --ntasks=1
  --cpus-per-task="$CPUS_PER_TASK"
  --time="$WALLTIME"
  --export=ALL
)
[ -n "$QOS" ] && SBATCH_CMD+=(--qos="$QOS")
[ -n "$MEM" ] && SBATCH_CMD+=(--mem="$MEM")
SBATCH_CMD+=("$SCRIPT_PATH")

SELECTION_DESC="all grids (~${ESTIMATED_GRIDS})"
if [ -n "$GRID_IDS" ]; then
  SELECTION_DESC="explicit grid IDs (${GRID_IDS})"
elif [ "$RANDOM_GRIDS" -gt 0 ]; then
  SELECTION_DESC="random ${RANDOM_GRIDS} grid(s)/DSO (seed=${RANDOM_SEED:-auto})"
elif [ "$LIMIT" -gt 0 ]; then
  SELECTION_DESC="first ${LIMIT} sorted grid(s)/DSO"
fi

echo "========================================================================"
echo "Combined Step 3 + Step 4 — SLURM Submission"
echo "  DSO_SHORT   : ${DSO_SHORT}"
echo "  Selection   : ${SELECTION_DESC}"
echo "  Preset      : ${PRESET} (cluster=${CLUSTER}, partition=${PARTITION}, qos=${QOS:-none}, cpus=${CPUS_PER_TASK})"
echo "  Walltime    : ${WALLTIME} ($([ "$WALLTIME_EXPLICIT" = "1" ] && echo "explicit" || echo "auto-scaled"))"
echo "  Input dir   : ${INPUT_DIR}"
echo "  DH dir      : ${DH_DIR}"
echo "  Output dir  : ${OUTPUT_DIR}"
echo "  Save legacy : $([ "$WITH_LEGACY" = "1" ] && echo "YES (Test_withLegacyFeatures_finalPVcap)" || echo "NO (default)")"
echo "========================================================================"

if [ "$DRY_RUN" = "1" ]; then
  echo "[DRY RUN] Exported worker env:"
  echo "  DSO_SHORT=${DSO_SHORT} WITH_LEGACY=${WITH_LEGACY} OVERWRITE=${OVERWRITE} LIMIT=${LIMIT} RANDOM_GRIDS=${RANDOM_GRIDS} RANDOM_SEED=${RANDOM_SEED} GRID_IDS=${GRID_IDS}"
  echo "  OUTPUT_DIR=${OUTPUT_DIR}"
  echo "[DRY RUN] Would execute:"
  printf '  %q' "${SBATCH_CMD[@]}"
  echo ""
  exit 0
fi

"${SBATCH_CMD[@]}"
