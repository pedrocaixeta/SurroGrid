#!/bin/bash
# ==============================================================================
# Self-submitting SLURM runner for DH vs. HP Verification Map Plotting
# on the LRZ Linux Cluster (Serial / CoolMUC-4).
#
# Usage (run directly on the LRZ login node):
#   ./run_plot_dh_map.sh SWM --dry-run                # preview sbatch command
#   ./run_plot_dh_map.sh SWM                          # full + Munich + Garching maps
#   ./run_plot_dh_map.sh SWM --view garching          # Garching map only
#   ./run_plot_dh_map.sh ALL                          # map every available DSO
#   ./run_plot_dh_map.sh ByWrk --plz 85748            # custom PLZ zoom
#
# Note on offline compute nodes:
#   LRZ compute nodes do not have internet access. Before calling `sbatch`,
#   this launcher automatically pre-fetches & caches the required OSM/Carto
#   basemap tiles on the login node (into `verification/tile_cache/`), so the
#   compute node renders full-detail street basemaps completely offline.
# ==============================================================================

set -euo pipefail

DSO_SHORT="${DSO_SHORT:-SWM}"
PRESET="${PRESET:-serial_long}"   # serial_long (8 CPUs, 32G, default) | cm4_tiny | cm4_inter

INPUT_DIR="${INPUT_DIR:-/dss/dssfs05/lwp-dss-0003/pn98cu/pn98cu-dss-0001/PedroC/INFERENCE/Step_by_Step/2.DH_assigned}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
VIEW="${VIEW:-all}"               # all | full | munich | garching | garching_real_compare
BASEMAP="${BASEMAP:-auto}"        # auto | osm | osm_gray | none
BASEMAP_ALPHA="${BASEMAP_ALPHA:-0.70}"
DPI="${DPI:-300}"
PLZ="${PLZ:-}"
BBOX="${BBOX:-}"
SHOW_MV="${SHOW_MV:-0}"
LOOP3_AS_HP="${LOOP3_AS_HP:-0}"
KML_OVERLAY="${KML_OVERLAY:-}"
PREFETCH_ON_LOGIN="${PREFETCH_ON_LOGIN:-1}"

CLUSTER="${CLUSTER:-}"
PARTITION="${PARTITION:-}"
QOS="${QOS:-__PRESET__}"
CPUS_PER_TASK="${CPUS_PER_TASK:-}"
MEM="${MEM:-__PRESET__}"
WALLTIME="${WALLTIME:-0-00:30:00}"

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  SCRIPT_DIR="$SLURM_SUBMIT_DIR"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
SCRIPT_PATH="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/maps}"
TILE_CACHE="${TILE_CACHE:-${SCRIPT_DIR}/tile_cache}"

# ============================================================================ #
# MODE 2: SLURM COMPUTE NODE WORKER                                            #
# ============================================================================ #
if [ -n "${SLURM_JOB_ID:-}" ]; then
  cd "$SCRIPT_DIR"
  mkdir -p logs/normal logs/errors "$OUTPUT_DIR"

  if [ "$#" -ge 1 ] && [[ ! "$1" =~ ^- ]]; then
    DSO_SHORT="$1"
  fi

  module load miniforge3
  eval "$(conda shell.bash hook)"
  conda activate inference

  export MPLBACKEND=Agg
  export PYTHONDONTWRITEBYTECODE=1

  echo "========================================================================"
  echo "DH vs. HP Map Verification Worker Started: $(date +'%Y-%m-%d %H:%M:%S')"
  echo "SLURM Job ID : ${SLURM_JOB_ID}"
  echo "DSO_SHORT    : ${DSO_SHORT}"
  echo "VIEW         : ${VIEW}"
  echo "INPUT_DIR    : ${INPUT_DIR}"
  echo "OUTPUT_DIR   : ${OUTPUT_DIR}"
  echo "TILE_CACHE   : ${TILE_CACHE}"
  echo "========================================================================"

  CMD=(
    srun python3 plot_dh_hp_map.py "$DSO_SHORT"
    --input-dir "$INPUT_DIR"
    --output-dir "$OUTPUT_DIR"
    --view "$VIEW"
    --basemap "$BASEMAP"
    --basemap-alpha "$BASEMAP_ALPHA"
    --dpi "$DPI"
    --tile-cache "$TILE_CACHE"
    --offline
  )
  if [ -n "$PLZ" ]; then
    CMD+=(--plz "$PLZ")
  fi
  if [ -n "$BBOX" ]; then
    CMD+=(--bbox "$BBOX")
  fi
  if [ "$SHOW_MV" = "1" ]; then
    CMD+=(--show-mv)
  fi
  if [ "$LOOP3_AS_HP" = "1" ]; then
    CMD+=(--loop3-as-hp)
  fi
  if [ -n "$KML_OVERLAY" ]; then
    CMD+=(--kml-overlay "$KML_OVERLAY")
  fi

  EXIT_CODE=0
  "${CMD[@]}" || EXIT_CODE=$?

  echo "========================================================================"
  echo "DH vs. HP Map Verification Finished: $(date +'%Y-%m-%d %H:%M:%S') (exit_code=${EXIT_CODE})"
  echo "========================================================================"

  ERR_FILE="logs/errors/${SLURM_JOB_ID}_error.log"
  if [ -f "$ERR_FILE" ] && [ ! -s "$ERR_FILE" ]; then
    rm -f "$ERR_FILE"
  fi

  exit "$EXIT_CODE"
fi

# ============================================================================ #
# MODE 1: LAUNCHER (login node)                                                #
# ============================================================================ #
DRY_RUN=0

usage() {
  cat <<EOF
Usage: ./$(basename "$0") [DSO_SHORT|ALL] [options]

Presets (--preset NAME):
  serial_long  (default) --clusters=serial --partition=serial_long --qos=cm4_serial_long (4 CPUs, 16G)
  cm4_tiny     --clusters=cm4 --partition=cm4_tiny --qos=cm4_tiny (56 CPUs)
  cm4_inter    --clusters=inter --partition=cm4_inter (56 CPUs)

Options:
  --preset NAME          Cluster preset (default: serial_long)
  --dry-run              Print sbatch command without submitting
  --input-dir PATH       Directory containing <DSO>_buildings_DH_HP_assignment.*
  --output-dir PATH      Directory to save map PNGs (default: verification/maps)
  --view VIEW            all (default), full, munich, garching, or garching_real_compare
  --basemap STYLE        auto (default), osm, osm_gray, or none
  --basemap-alpha FLOAT  Basemap intensity 0.15-1.0 (default: 0.70)
  --dpi INT              Image resolution in DPI (default: 300)
  --plz PLZ              Optional 5-digit PLZ zoom map (e.g. 85748)
  --bbox BBOX            Optional custom bbox 'lat_min,lat_max,lon_min,lon_max'
  --show-mv              Also mark excluded MV buildings
  --loop3-as-hp          Color Loop 3 buildings in the same light blue as HP
  --kml-overlay PATH     Optional KML file of real DH pipes to overlay in red
  --no-prefetch          Skip login-node basemap tile pre-fetching
  --time D-HH:MM:SS      SLURM walltime (default: 0-00:30:00)
  -h, --help             Show this help message
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --input-dir) INPUT_DIR="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --view) VIEW="$2"; shift 2 ;;
    --basemap) BASEMAP="$2"; shift 2 ;;
    --basemap-alpha) BASEMAP_ALPHA="$2"; shift 2 ;;
    --dpi) DPI="$2"; shift 2 ;;
    --plz) PLZ="$2"; shift 2 ;;
    --bbox) BBOX="$2"; shift 2 ;;
    --show-mv) SHOW_MV=1; shift ;;
    --loop3-as-hp) LOOP3_AS_HP=1; shift ;;
    --kml-overlay) KML_OVERLAY="$2"; shift 2 ;;
    --no-prefetch) PREFETCH_ON_LOGIN=0; shift ;;
    --time) WALLTIME="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "ERROR: Unknown option '$1'" >&2; usage; exit 1 ;;
    *) DSO_SHORT="$1"; shift ;;
  esac
done

case "$PRESET" in
  serial_long)
    CLUSTER="${CLUSTER:-serial}"
    PARTITION="${PARTITION:-serial_long}"
    [ "$QOS" = "__PRESET__" ] && QOS="cm4_serial_long"
    CPUS_PER_TASK="${CPUS_PER_TASK:-4}"
    [ "$MEM" = "__PRESET__" ] && MEM="16G"
    ;;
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
  *)
    echo "ERROR: Unknown --preset '$PRESET'." >&2
    exit 1
    ;;
esac

INPUT_DIR="$(realpath -m "$INPUT_DIR")"
OUTPUT_DIR="$(realpath -m "$OUTPUT_DIR")"
TILE_CACHE="$(realpath -m "$TILE_CACHE")"

cd "$SCRIPT_DIR"
mkdir -p logs/normal logs/errors "$OUTPUT_DIR"

# Pre-fetch basemap tiles on the login node so the offline compute node can use them
if [ "$DRY_RUN" -eq 0 ] && [ "$PREFETCH_ON_LOGIN" -eq 1 ] && [ "$BASEMAP" != "none" ]; then
  echo "Pre-fetching basemap tiles on login node into ${TILE_CACHE}..."
  PREFETCH_CMD=(
    python3 plot_dh_hp_map.py "$DSO_SHORT"
    --view "$VIEW"
    --basemap "$BASEMAP"
    --tile-cache "$TILE_CACHE"
    --prefetch-tiles
  )
  if [ -n "$BBOX" ]; then
    PREFETCH_CMD+=(--bbox "$BBOX")
  fi
  if command -v module >/dev/null 2>&1; then
    (module load miniforge3 >/dev/null 2>&1 && eval "$(conda shell.bash hook)" && conda activate inference && "${PREFETCH_CMD[@]}") || \
      echo "WARNING: Tile prefetch failed on login node; compute node will use existing cache or grid fallback."
  else
    "${PREFETCH_CMD[@]}" || echo "WARNING: Tile prefetch failed; compute node will use existing cache or grid fallback."
  fi
fi

JOB_NAME="map_${DSO_SHORT:0:12}"
SBATCH_CMD=(
  sbatch
  -J "$JOB_NAME"
  --clusters="$CLUSTER"
  --partition="$PARTITION"
)
if [ -n "$QOS" ]; then
  SBATCH_CMD+=(--qos="$QOS")
fi
SBATCH_CMD+=(--ntasks=1 --cpus-per-task="$CPUS_PER_TASK")
if [ -n "$MEM" ]; then
  SBATCH_CMD+=(--mem="$MEM")
fi
SBATCH_CMD+=(
  --time="$WALLTIME"
  --output="logs/normal/%j_output.log"
  --error="logs/errors/%j_error.log"
  --export="ALL,DSO_SHORT=${DSO_SHORT},INPUT_DIR=${INPUT_DIR},OUTPUT_DIR=${OUTPUT_DIR},VIEW=${VIEW},BASEMAP=${BASEMAP},BASEMAP_ALPHA=${BASEMAP_ALPHA},DPI=${DPI},PLZ=${PLZ},BBOX=${BBOX},SHOW_MV=${SHOW_MV},LOOP3_AS_HP=${LOOP3_AS_HP},KML_OVERLAY=${KML_OVERLAY},TILE_CACHE=${TILE_CACHE}"
  "$SCRIPT_PATH"
)

echo "========================================================================"
echo "DH vs. HP Verification Map SLURM Launcher"
echo "  DSO_SHORT  : $DSO_SHORT"
echo "  VIEW       : $VIEW"
echo "  INPUT_DIR  : $INPUT_DIR"
echo "  OUTPUT_DIR : $OUTPUT_DIR"
echo "  BASEMAP    : $BASEMAP (alpha=$BASEMAP_ALPHA)"
echo "  Resources  : ${CPUS_PER_TASK} CPUs, MEM=${MEM:-default}, walltime ${WALLTIME} (${CLUSTER}/${PARTITION})"
echo "========================================================================"

if [ "$DRY_RUN" -eq 1 ]; then
  echo ""
  echo "[DRY RUN] Would execute:"
  printf '  %q ' "${SBATCH_CMD[@]}"
  echo ""
  exit 0
fi

"${SBATCH_CMD[@]}"
