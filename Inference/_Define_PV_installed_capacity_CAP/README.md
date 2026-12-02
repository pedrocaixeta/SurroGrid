# Define PV Installed Capacity Cap (DSO Pre-Pass Parser)

Scans all Step 1 `*_DmdAllocated.h5` grids in `1.Cheap_Ground_Truthed`, computes the maximum installable rooftop PV capacity (`cap-up` from `/urbs_in/process`) per DSO — split into **active LV buildings (`in_service == True`)** vs. **disconnected MV buildings (`in_service == False`)** from `/raw_data/net` — and compares each DSO against **Regionalszenario 2025 (Planungsregion Bayern) Table 15** (p. 28).

## Files
- `parse_pv_capacity.py`: Multi-CPU HDF5 parser & aggregator.
- `run_parse_pv_cap.sh`: Self-submitting SLURM launcher for the LRZ Linux Cluster.

## Outputs (saved in this folder by default)
- `DSO_max_installable_PV_capacity.xlsx`
- `DSO_max_installable_PV_capacity.csv`

Key columns:
- `max_pv_lv_mwp`, `max_pv_mv_mwp`, `max_pv_total_mwp` (MWp)
- `max_pv_lv_res_mwp`, `max_pv_lv_nonres_mwp`, `max_pv_lv_mixed_mwp` (active LV breakdown)
- `nap_t15_basis_2045_mwp`, `nap_t15_eff_2045_mwp`, `nap_t15_bestand_mwp` (Table 15 reference)
- `implied_share_basis2045_vs_lv` = `nap_t15_basis_2045_mwp / max_pv_lv_mwp`
- `implied_share_basis2045_vs_total` = `nap_t15_basis_2045_mwp / max_pv_total_mwp`
- `diff_vs_65pct_basis_lv_pp`, `diff_vs_65pct_basis_total_pp` (deviation vs. 65% benchmark in percentage points)

## Usage

### On LRZ Linux Cluster (recommended — do NOT run all ~85.6k grids on the login node)
```bash
cd Inference/_Define_PV_installed_capacity_CAP
./run_parse_pv_cap.sh ALL --dry-run
./run_parse_pv_cap.sh ALL
```

#### Adapting Cluster, Partition, and Walltime on the Fly
Presets: `cm4_tiny` *(default, 56 CPUs)*, `cm4_inter` *(`inter` cluster, 56 CPUs)*, `serial_std` *(`serial` cluster, 8 CPUs, `16G`)*, `serial_long` *(`serial` cluster, 8 CPUs, `16G`)*.

CLI overrides: `--preset NAME`, `--time D-HH:MM:SS` (or `--walltime`), `--cluster NAME`, `--partition NAME`, `--qos NAME`, `--cpus N`, `--mem SIZE`, `--limit N`, `--save-per-grid`, `--dry-run`.

```bash
# Example: run on shared serial_std with 16 CPUs and 30 min walltime
./run_parse_pv_cap.sh ALL --preset serial_std --cpus 16 --time 0-00:30:00
```

### Local smoke test
```bash
python3 parse_pv_capacity.py ALL \
  --input-dir ../2.Assing_building_to_DHxHP/Grids_for_testing \
  --output-dir /tmp/pv_cap_test \
  --n-cpu 4
```
