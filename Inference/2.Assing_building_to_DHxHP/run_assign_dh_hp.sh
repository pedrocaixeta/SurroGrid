#!/bin/bash
# ==============================================================================
# Self-submitting SLURM runner for Step 1.5 (DH vs. HP Building Assignment)
# on the LRZ Linux Cluster (CoolMUC-4 / Serial).
#
# Usage (run directly on the LRZ login node):
#   ./run_assign_dh_hp.sh ALL --dry-run               # preview sbatch command
#   ./run_assign_dh_hp.sh ALL                         # submit job for all DSOs
#   ./run_assign_dh_hp.sh SWM                         # submit job for SWM only
#   ./run_assign_dh_hp.sh SWU,SWA,RegB --format csv,xlsx
#   ./run_assign_dh_hp.sh ByWrk --preset cm4_tiny     # 56 CPUs on cm4_tiny
#
# Can also be submitted directly via sbatch:
#   sbatch run_assign_dh_hp.sh SWM
#
# Valid DSO_SHORT codes:
#   SWU (356) | MFrak (841) | RegB (858) | SWA (880) | AllgN (1,651)
#   SWM (4,230) | Nrgie (6,446) | LEW (7,011) | nVNB (24,469) | ByWrk (38,871)
# ==============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------- #
# ------------------------- User Configuration ------------------------------- #
# ---------------------------------------------------------------------------- #
DSO_SHORT="${DSO_SHORT:-ALL}"
PRESET="${PRESET:-cm4_tiny}"   # cm4_tiny (56 CPUs, default) | cm4_inter (56 CPUs) | serial_long (8 CPUs)

INPUT_DIR="${INPUT_DIR:-/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/Step_by_Step/1.Cheap_Ground_Truthed}"
OUTPUT_DIR="${OUTPUT_DIR:-/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/Step_by_Step/2.DH_assigned}"
OUTPUT_FORMAT="${OUTPUT_FORMAT:-xlsx}"

# Algorithm parameters
W1="${W1:-0.65}"
W2="${W2:-0.25}"
W3="${W3:-0.10}"
IMPERFECTION_PROB="${IMPERFECTION_PROB:-0.90}"
RES_AREA_SHARE="${RES_AREA_SHARE:-0.70}"
OPERATION_FACTOR="${OPERATION_FACTOR:-1.53}"
LOOP3_BATCH_SIZE="${LOOP3_BATCH_SIZE:-10}"
MIN_DIST_M="${MIN_DIST_M:-20.0}"
NORM_PERCENTILE="${NORM_PERCENTILE:-95.0}"
SEED="${SEED:-42}"
LIMIT="${LIMIT:-0}"
TARGET_MW="${TARGET_MW:-}"

# SLURM resource overrides (empty => populated from PRESET)
CLUSTER="${CLUSTER:-}"
PARTITION="${PARTITION:-}"
QOS="${QOS:-__PRESET__}"
CPUS_PER_TASK="${CPUS_PER_TASK:-}"
MEM="${MEM:-__PRESET__}"
WALLTIME="${WALLTIME:-0-06:00:00}"

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  SCRIPT_DIR="$SLURM_SUBMIT_DIR"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
SCRIPT_PATH="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"

# ============================================================================ #
# MODE 2: SLURM COMPUTE NODE WORKER (runs when inside a SLURM allocation)      #
# ============================================================================ #
if [ -n "${SLURM_JOB_ID:-}" ]; then
  cd "$SCRIPT_DIR"
  mkdir -p logs/normal logs/errors

  # Accept positional DSO argument if user ran `sbatch run_assign_dh_hp.sh SWM`
  if [ "$#" -ge 1 ] && [[ ! "$1" =~ ^- ]]; then
    DSO_SHORT="$1"
  fi

  module load miniforge3
  module list

  eval "$(conda shell.bash hook)"
  conda activate inference
  conda env list

  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  export VECLIB_MAXIMUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1
  export HDF5_USE_FILE_LOCKING=FALSE
  export PYTHONDONTWRITEBYTECODE=1

  start_time=$(date +"%Y-%m-%d %H:%M:%S")
  echo "========================================================================"
  echo "Step 1.5 (DH vs. HP Assignment) Worker Started: $start_time"
  echo "SLURM Job ID   : ${SLURM_JOB_ID}"
  echo "Cluster / Part : ${SLURM_CLUSTER_NAME:-N/A} / ${SLURM_JOB_PARTITION:-N/A}"
  echo "CPUs allocated : ${SLURM_CPUS_PER_TASK:-1}"
  echo "DSO_SHORT      : ${DSO_SHORT}"
  echo "INPUT_DIR      : ${INPUT_DIR}"
  echo "OUTPUT_DIR     : ${OUTPUT_DIR}"
  echo "OUTPUT_FORMAT  : ${OUTPUT_FORMAT}"
  echo "========================================================================"

  CMD=(
    srun python3 assign_dh_hp.py "$DSO_SHORT"
    --input-dir "$INPUT_DIR"
    --output-dir "$OUTPUT_DIR"
    --n-cpu "${SLURM_CPUS_PER_TASK:-1}"
    --w1 "$W1"
    --w2 "$W2"
    --w3 "$W3"
    --imperfection-prob "$IMPERFECTION_PROB"
    --res-area-share "$RES_AREA_SHARE"
    --operation-factor "$OPERATION_FACTOR"
    --loop3-batch-size "$LOOP3_BATCH_SIZE"
    --min-dist-m "$MIN_DIST_M"
    --norm-percentile "$NORM_PERCENTILE"
    --seed "$SEED"
    --limit "$LIMIT"
    --format "$OUTPUT_FORMAT"
  )
  if [ -n "$TARGET_MW" ]; then
    CMD+=(--target-mw "$TARGET_MW")
  fi

  EXIT_CODE=0
  "${CMD[@]}" || EXIT_CODE=$?

  end_time=$(date +"%Y-%m-%d %H:%M:%S")
  echo ""
  echo "========================================================================"
  echo "Step 1.5 Worker Finished: $end_time (exit_code=${EXIT_CODE})"
  echo "========================================================================"

  ERR_FILE="logs/errors/${SLURM_JOB_ID}_error.log"
  if [ -f "$ERR_FILE" ] && [ ! -s "$ERR_FILE" ]; then
    rm -f "$ERR_FILE"
  fi

  exit "$EXIT_CODE"
fi

# ============================================================================ #
# MODE 1: LAUNCHER (parses CLI flags on login node and submits via sbatch)     #
# ============================================================================ #
DRY_RUN=0

usage() {
  cat <<EOF
Usage: ./$(basename "$0") [DSO_SHORT|ALL|DSO1,DSO2,...] [options]

Presets (--preset NAME):
  cm4_tiny     (default) --clusters=cm4 --partition=cm4_tiny --qos=cm4_tiny (56 CPUs)
  cm4_inter    --clusters=inter --partition=cm4_inter (56 CPUs)
  serial_long  --clusters=serial --partition=serial_long --qos=cm4_serial_long (8 CPUs, 32G)

Options:
  --preset NAME              Cluster preset: cm4_tiny (default), cm4_inter, or serial_long
  --dry-run                  Print sbatch command without submitting
  --input-dir PATH           Directory containing *_DmdAllocated.h5 files
  --output-dir PATH          Directory to write per-DSO tables
  --format FMT               Output format(s): csv, csv.gz, xlsx, h5 (default: ${OUTPUT_FORMAT})
  --loop3-batch-size X       Buildings connected per distance update in Loop 3 (default: ${LOOP3_BATCH_SIZE})
  --min-dist-m M             Minimum distance floor in meters for d_min/d_i (default: ${MIN_DIST_M})
  --norm-percentile P        Percentile for Q and q_spec normalization, capped at 1.0 (default: ${NORM_PERCENTILE})
  --imperfection-prob P      Sampling probability in Loops 1-3 (default: ${IMPERFECTION_PROB})
  --operation-factor F       Multiplier for inferred HP+HR capacity (default: ${OPERATION_FACTOR})
  --target-mw MW             Optional override for DSO 2045 target HP+HR capacity (MW)
  --limit N                  Process at most N grids per DSO (0 = all)
  --seed S                   RNG seed for reproducible sampling (default: ${SEED})
  --cpus N                   Override SLURM --cpus-per-task
  --mem SIZE                 Override SLURM --mem (empty omits --mem)
  --time D-HH:MM:SS          Override SLURM walltime (default: ${WALLTIME})
  --cluster NAME             Override SLURM cluster
  --partition NAME           Override SLURM partition
  --qos NAME                 Override SLURM QoS
  -h, --help                 Show this help message
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --preset)
      PRESET="$2"; shift 2 ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    --input-dir)
      INPUT_DIR="$2"; shift 2 ;;
    --output-dir)
      OUTPUT_DIR="$2"; shift 2 ;;
    --format)
      OUTPUT_FORMAT="$2"; shift 2 ;;
    --loop3-batch-size)
      LOOP3_BATCH_SIZE="$2"; shift 2 ;;
    --min-dist-m)
      MIN_DIST_M="$2"; shift 2 ;;
    --norm-percentile)
      NORM_PERCENTILE="$2"; shift 2 ;;
    --imperfection-prob)
      IMPERFECTION_PROB="$2"; shift 2 ;;
    --operation-factor)
      OPERATION_FACTOR="$2"; shift 2 ;;
    --target-mw)
      TARGET_MW="$2"; shift 2 ;;
    --limit)
      LIMIT="$2"; shift 2 ;;
    --seed)
      SEED="$2"; shift 2 ;;
    --cpus)
      CPUS_PER_TASK="$2"; shift 2 ;;
    --mem)
      MEM="$2"; shift 2 ;;
    --time)
      WALLTIME="$2"; shift 2 ;;
    --cluster)
      CLUSTER="$2"; shift 2 ;;
    --partition)
      PARTITION="$2"; shift 2 ;;
    --qos)
      QOS="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    -*)
      echo "ERROR: Unknown option '$1'" >&2; usage; exit 1 ;;
    *)
      DSO_SHORT="$1"; shift ;;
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
  serial_long)
    CLUSTER="${CLUSTER:-serial}"
    PARTITION="${PARTITION:-serial_long}"
    [ "$QOS" = "__PRESET__" ] && QOS="cm4_serial_long"
    CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
    [ "$MEM" = "__PRESET__" ] && MEM="32G"
    ;;
  *)
    echo "ERROR: Unknown --preset '$PRESET' (choose cm4_tiny, cm4_inter, or serial_long)." >&2
    exit 1
    ;;
esac

INPUT_DIR="$(realpath -m "$INPUT_DIR")"
OUTPUT_DIR="$(realpath -m "$OUTPUT_DIR")"

cd "$SCRIPT_DIR"
mkdir -p logs/normal logs/errors

SAFE_DSO_TAG="${DSO_SHORT//,/_}"
JOB_NAME="dhhp_${SAFE_DSO_TAG:0:18}"

SBATCH_CMD=(
  sbatch
  -J "$JOB_NAME"
  --clusters="$CLUSTER"
  --partition="$PARTITION"
)
if [ -n "$QOS" ]; then
  SBATCH_CMD+=(--qos="$QOS")
fi
SBATCH_CMD+=(
  --ntasks=1
  --cpus-per-task="$CPUS_PER_TASK"
)
if [ -n "$MEM" ]; then
  SBATCH_CMD+=(--mem="$MEM")
fi
SBATCH_CMD+=(
  --time="$WALLTIME"
  --output="logs/normal/%j_output.log"
  --error="logs/errors/%j_error.log"
  --export="ALL,DSO_SHORT=${DSO_SHORT},INPUT_DIR=${INPUT_DIR},OUTPUT_DIR=${OUTPUT_DIR},OUTPUT_FORMAT=${OUTPUT_FORMAT},W1=${W1},W2=${W2},W3=${W3},IMPERFECTION_PROB=${IMPERFECTION_PROB},RES_AREA_SHARE=${RES_AREA_SHARE},OPERATION_FACTOR=${OPERATION_FACTOR},LOOP3_BATCH_SIZE=${LOOP3_BATCH_SIZE},MIN_DIST_M=${MIN_DIST_M},NORM_PERCENTILE=${NORM_PERCENTILE},SEED=${SEED},LIMIT=${LIMIT},TARGET_MW=${TARGET_MW}"
  "$SCRIPT_PATH"
)

echo "========================================================================"
echo "Step 1.5 (DH vs. HP Building Assignment) SLURM Launcher"
echo "  DSO_SHORT       : $DSO_SHORT"
echo "  INPUT_DIR       : $INPUT_DIR"
echo "  OUTPUT_DIR      : $OUTPUT_DIR"
echo "  OUTPUT_FORMAT   : $OUTPUT_FORMAT"
echo "  Loop 3 batch x  : $LOOP3_BATCH_SIZE"
echo "  Resources       : ${CPUS_PER_TASK} CPUs, MEM=${MEM:-default (~2.1G/core)}, walltime ${WALLTIME} (${CLUSTER}/${PARTITION}${QOS:+, qos=${QOS}})"
echo "========================================================================"

if [ "$DRY_RUN" -eq 1 ]; then
  echo ""
  echo "[DRY RUN] Would execute:"
  printf '  %q ' "${SBATCH_CMD[@]}"
  echo ""
  exit 0
fi

"${SBATCH_CMD[@]}"
