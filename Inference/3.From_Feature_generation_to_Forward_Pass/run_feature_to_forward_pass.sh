#!/bin/bash
# ==============================================================================
# Self-submitting SLURM runner for Combined Step 3 + Step 4
# (NAP Feature Generation -> Preprocessing -> Transformer Forward Pass)
# on the LRZ Linux Cluster.
#
# Usage (run directly on the LRZ login node):
#   ./run_feature_to_forward_pass.sh SWM --dry-run
#   ./run_feature_to_forward_pass.sh SWM --limit 5
#   ./run_feature_to_forward_pass.sh SWU,MFrak,RegB,SWA,AllgN
#   ./run_feature_to_forward_pass.sh ALL --no-legacy
#
# Can also be submitted via sbatch:
#   sbatch run_feature_to_forward_pass.sh SWM
# ==============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------- #
# ------------------------- User Configuration ------------------------------- #
# ---------------------------------------------------------------------------- #
DSO_SHORT="${DSO_SHORT:-SWU}"
PRESET="${PRESET:-cm4_tiny}"   # cm4_tiny (56 CPUs) | cm4_inter (56 CPUs) | serial_long (8 CPUs)

INPUT_DIR="${INPUT_DIR:-/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/Step_by_Step/1.Cheap_Ground_Truthed}"
DH_DIR="${DH_DIR:-/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/Step_by_Step/2.DH_assigned}"
OUTPUT_DIR="${OUTPUT_DIR:-/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/Step_by_Step/3.Featured_and_ForwardPast}"

NO_LEGACY="${NO_LEGACY:-0}"
OVERWRITE="${OVERWRITE:-0}"
LIMIT="${LIMIT:-0}"
PV_IMPERFECTION_LEVEL="${PV_IMPERFECTION_LEVEL:-building}"

CLUSTER="${CLUSTER:-}"
PARTITION="${PARTITION:-}"
QOS="${QOS:-__PRESET__}"
CPUS_PER_TASK="${CPUS_PER_TASK:-}"
MEM="${MEM:-__PRESET__}"
WALLTIME="${WALLTIME:-0-12:00:00}"

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  SCRIPT_DIR="$SLURM_SUBMIT_DIR"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
SCRIPT_PATH="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"

# ============================================================================ #
# MODE 2: SLURM COMPUTE NODE WORKER                                            #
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
  echo "NO_LEGACY      : ${NO_LEGACY}"
  echo "========================================================================"

  CMD=(
    srun python3 main.py "$DSO_SHORT"
    --input-dir "$INPUT_DIR"
    --dh-dir "$DH_DIR"
    --output-dir "$OUTPUT_DIR"
    --n-cpu "${SLURM_CPUS_PER_TASK:-1}"
    --device cpu
    --pv-imperfection-level "$PV_IMPERFECTION_LEVEL"
    --limit "$LIMIT"
  )
  [ "$NO_LEGACY" = "1" ] && CMD+=(--no-legacy)
  [ "$OVERWRITE" = "1" ] && CMD+=(--overwrite)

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

while [ "$#" -gt 0 ]; do
  case "$1" in
    --preset)                PRESET="$2"; shift 2 ;;
    --preset=*)              PRESET="${1#*=}"; shift ;;
    --cluster)               CLUSTER="$2"; shift 2 ;;
    --cluster=*)             CLUSTER="${1#*=}"; shift ;;
    --partition)             PARTITION="$2"; shift 2 ;;
    --partition=*)           PARTITION="${1#*=}"; shift ;;
    --qos)                   QOS="$2"; shift 2 ;;
    --qos=*)                 QOS="${1#*=}"; shift ;;
    --input-dir)             INPUT_DIR="$2"; shift 2 ;;
    --dh-dir)                DH_DIR="$2"; shift 2 ;;
    --output-dir)            OUTPUT_DIR="$2"; shift 2 ;;
    --cpus)                  CPUS_PER_TASK="$2"; shift 2 ;;
    --cpus=*)                CPUS_PER_TASK="${1#*=}"; shift ;;
    --mem)                   MEM="$2"; shift 2 ;;
    --mem=*)                 MEM="${1#*=}"; shift ;;
    --walltime|--time)       WALLTIME="$2"; shift 2 ;;
    --walltime=*|--time=*)   WALLTIME="${1#*=}"; shift ;;
    --limit)                 LIMIT="$2"; shift 2 ;;
    --pv-imperfection-level) PV_IMPERFECTION_LEVEL="$2"; shift 2 ;;
    --no-legacy)             NO_LEGACY=1; shift ;;
    --overwrite)             OVERWRITE=1; shift ;;
    --dry-run)               DRY_RUN=1; shift ;;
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
    [ "$MEM" = "__PRESET__" ] && MEM="32G"
    ;;
  serial_long)
    CLUSTER="${CLUSTER:-serial}"
    PARTITION="${PARTITION:-serial_long}"
    [ "$QOS" = "__PRESET__" ] && QOS="cm4_serial_long"
    CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
    [ "$MEM" = "__PRESET__" ] && MEM="32G"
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
  --job-name="s34_${JOB_TAG}"
  --output="${SCRIPT_DIR}/logs/normal/s34_${JOB_TAG}-%j.out"
  --error="${SCRIPT_DIR}/logs/errors/s34_${JOB_TAG}-%j.err"
  --clusters="$CLUSTER"
  --partition="$PARTITION"
  --nodes=1
  --ntasks=1
  --cpus-per-task="$CPUS_PER_TASK"
  --time="$WALLTIME"
  --export="ALL,DSO_SHORT=${DSO_SHORT},INPUT_DIR=${INPUT_DIR},DH_DIR=${DH_DIR},OUTPUT_DIR=${OUTPUT_DIR},NO_LEGACY=${NO_LEGACY},OVERWRITE=${OVERWRITE},LIMIT=${LIMIT},PV_IMPERFECTION_LEVEL=${PV_IMPERFECTION_LEVEL}"
)
[ -n "$QOS" ] && SBATCH_CMD+=(--qos="$QOS")
[ -n "$MEM" ] && SBATCH_CMD+=(--mem="$MEM")
SBATCH_CMD+=("$SCRIPT_PATH")

echo "========================================================================"
echo "Combined Step 3 + Step 4 — SLURM Submission"
echo "  DSO_SHORT   : ${DSO_SHORT}"
echo "  Preset      : ${PRESET} (cluster=${CLUSTER}, partition=${PARTITION}, qos=${QOS:-none}, cpus=${CPUS_PER_TASK}, walltime=${WALLTIME})"
echo "  Input dir   : ${INPUT_DIR}"
echo "  DH dir      : ${DH_DIR}"
echo "  Output dir  : ${OUTPUT_DIR}"
echo "  Save legacy : $([ "$NO_LEGACY" = "1" ] && echo "NO" || echo "YES")"
echo "========================================================================"

if [ "$DRY_RUN" = "1" ]; then
  echo "[DRY RUN] Would execute:"
  printf '  %q' "${SBATCH_CMD[@]}"
  echo ""
  exit 0
fi

"${SBATCH_CMD[@]}"
