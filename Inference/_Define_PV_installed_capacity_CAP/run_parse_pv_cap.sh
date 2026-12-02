#!/bin/bash
# ==============================================================================
# Self-submitting SLURM runner for parsing max installable rooftop PV capacity
# per DSO from Step 1 (*_DmdAllocated.h5) on the LRZ Linux Cluster.
#
# Usage (run directly on the LRZ login node):
#   ./run_parse_pv_cap.sh ALL --dry-run          # preview sbatch command
#   ./run_parse_pv_cap.sh ALL                    # parse all ~85.6k grids (~2-5 min)
#   ./run_parse_pv_cap.sh SWM                    # parse SWM only
#   ./run_parse_pv_cap.sh ALL --preset cm4_inter # use cm4_inter (56 CPUs)
#   ./run_parse_pv_cap.sh ALL --save-per-grid    # also save per-grid CSV
#
# Can also be submitted directly via sbatch:
#   sbatch run_parse_pv_cap.sh ALL
# ==============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------- #
# ------------------------- User Configuration ------------------------------- #
# ---------------------------------------------------------------------------- #
DSO_SHORT="${DSO_SHORT:-ALL}"
PRESET="${PRESET:-cm4_tiny}"   # cm4_tiny (56 CPUs, default) | cm4_inter (56 CPUs) | serial_long (8 CPUs)

INPUT_DIR="${INPUT_DIR:-/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/Step_by_Step/1.Cheap_Ground_Truthed}"
OUTPUT_DIR="${OUTPUT_DIR:-}"   # empty => defaults to this script directory (repo)
LIMIT="${LIMIT:-0}"
SAVE_PER_GRID="${SAVE_PER_GRID:-0}"

# SLURM resource overrides (empty => populated from PRESET)
CLUSTER="${CLUSTER:-}"
PARTITION="${PARTITION:-}"
QOS="${QOS:-__PRESET__}"
CPUS_PER_TASK="${CPUS_PER_TASK:-}"
MEM="${MEM:-__PRESET__}"
WALLTIME="${WALLTIME:-0-01:00:00}"

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  SCRIPT_DIR="$SLURM_SUBMIT_DIR"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
SCRIPT_PATH="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR}"

# ============================================================================ #
# MODE 2: SLURM COMPUTE NODE WORKER (runs when inside a SLURM allocation)      #
# ============================================================================ #
if [ -n "${SLURM_JOB_ID:-}" ]; then
  cd "$SCRIPT_DIR"
  mkdir -p logs/normal logs/errors

  if [ "$#" -ge 1 ] && [[ ! "$1" =~ ^- ]]; then
    DSO_SHORT="$1"
  fi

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
  export PYTHONDONTWRITEBYTECODE=1

  start_time=$(date +"%Y-%m-%d %H:%M:%S")
  echo "========================================================================"
  echo "PV Capacity Parser Worker Started: $start_time"
  echo "SLURM Job ID   : ${SLURM_JOB_ID}"
  echo "Cluster / Part : ${SLURM_CLUSTER_NAME:-N/A} / ${SLURM_JOB_PARTITION:-N/A}"
  echo "CPUs allocated : ${SLURM_CPUS_PER_TASK:-1}"
  echo "DSO_SHORT      : ${DSO_SHORT}"
  echo "INPUT_DIR      : ${INPUT_DIR}"
  echo "OUTPUT_DIR     : ${OUTPUT_DIR}"
  echo "========================================================================"

  CMD=(
    srun python3 parse_pv_capacity.py "$DSO_SHORT"
    --input-dir "$INPUT_DIR"
    --output-dir "$OUTPUT_DIR"
    --n-cpu "${SLURM_CPUS_PER_TASK:-1}"
    --limit "$LIMIT"
  )
  if [ "$SAVE_PER_GRID" = "1" ]; then
    CMD+=(--save-per-grid)
  fi

  "${CMD[@]}"

  echo "========================================================================"
  echo "PV Capacity Parser Finished: $(date +"%Y-%m-%d %H:%M:%S")"
  echo "========================================================================"
  exit 0
fi

# ============================================================================ #
# MODE 1: LOGIN NODE LAUNCHER (submits SLURM job via sbatch)                   #
# ============================================================================ #
DRY_RUN=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --preset)        PRESET="$2"; shift 2 ;;
    --cluster)       CLUSTER="$2"; shift 2 ;;
    --partition)     PARTITION="$2"; shift 2 ;;
    --qos)           QOS="$2"; shift 2 ;;
    --input-dir)     INPUT_DIR="$2"; shift 2 ;;
    --output-dir)    OUTPUT_DIR="$2"; shift 2 ;;
    --cpus)          CPUS_PER_TASK="$2"; shift 2 ;;
    --mem)           MEM="$2"; shift 2 ;;
    --walltime|--time) WALLTIME="$2"; shift 2 ;;
    --walltime=*|--time=*) WALLTIME="${1#*=}"; shift ;;
    --limit)         LIMIT="$2"; shift 2 ;;
    --save-per-grid) SAVE_PER_GRID=1; shift ;;
    --dry-run)       DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,18p' "$SCRIPT_PATH"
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

case "$PRESET" in
  cm4_tiny)
    CLUSTER="${CLUSTER:-cm4}"
    PARTITION="${PARTITION:-cm4_tiny}"
    [ "$QOS" = "__PRESET__" ] && QOS="cm4_tiny"
    CPUS_PER_TASK="${CPUS_PER_TASK:-56}"
    [ "$MEM" = "__PRESET__" ] && MEM=""
    ;;
  cm4_inter)
    CLUSTER="${CLUSTER:-inter}"
    PARTITION="${PARTITION:-cm4_inter}"
    [ "$QOS" = "__PRESET__" ] && QOS=""
    CPUS_PER_TASK="${CPUS_PER_TASK:-56}"
    [ "$MEM" = "__PRESET__" ] && MEM=""
    ;;
  serial_std)
    CLUSTER="${CLUSTER:-serial}"
    PARTITION="${PARTITION:-serial_std}"
    [ "$QOS" = "__PRESET__" ] && QOS=""
    CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
    [ "$MEM" = "__PRESET__" ] && MEM="16G"
    ;;
  serial_long)
    CLUSTER="${CLUSTER:-serial}"
    PARTITION="${PARTITION:-serial_long}"
    [ "$QOS" = "__PRESET__" ] && QOS="cm4_serial_long"
    CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
    [ "$MEM" = "__PRESET__" ] && MEM="16G"
    ;;
  *)
    echo "ERROR: Unknown preset '$PRESET' (use cm4_tiny, cm4_inter, serial_std, or serial_long)." >&2
    exit 1
    ;;
esac

mkdir -p "${SCRIPT_DIR}/logs/normal" "${SCRIPT_DIR}/logs/errors"
JOB_TAG="${DSO_SHORT//,/_}"

SBATCH_CMD=(
  sbatch
  --job-name="pv_cap_${JOB_TAG}"
  --output="${SCRIPT_DIR}/logs/normal/pv_cap_${JOB_TAG}-%j.out"
  --error="${SCRIPT_DIR}/logs/errors/pv_cap_${JOB_TAG}-%j.err"
  --clusters="$CLUSTER"
  --partition="$PARTITION"
  --nodes=1
  --ntasks=1
  --cpus-per-task="$CPUS_PER_TASK"
  --time="$WALLTIME"
  --export="ALL,DSO_SHORT=${DSO_SHORT},INPUT_DIR=${INPUT_DIR},OUTPUT_DIR=${OUTPUT_DIR},LIMIT=${LIMIT},SAVE_PER_GRID=${SAVE_PER_GRID}"
)
[ -n "$QOS" ] && SBATCH_CMD+=(--qos="$QOS")
[ -n "$MEM" ] && SBATCH_CMD+=(--mem="$MEM")
SBATCH_CMD+=("$SCRIPT_PATH")

echo "========================================================================"
echo "PV Capacity Parser — SLURM Submission"
echo "  DSO_SHORT   : ${DSO_SHORT}"
echo "  Preset      : ${PRESET} (cluster=${CLUSTER}, partition=${PARTITION}, qos=${QOS:-none}, cpus=${CPUS_PER_TASK}, walltime=${WALLTIME})"
echo "  Input dir   : ${INPUT_DIR}"
echo "  Output dir  : ${OUTPUT_DIR}"
echo "========================================================================"

if [ "$DRY_RUN" = "1" ]; then
  echo "[DRY RUN] Would execute:"
  printf '  %q' "${SBATCH_CMD[@]}"
  echo ""
  exit 0
fi

"${SBATCH_CMD[@]}"
