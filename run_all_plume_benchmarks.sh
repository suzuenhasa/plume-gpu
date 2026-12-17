#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "=================================================================="
echo "[PLUME-GPU] 1-Command Reproducible EMIT 60m + Sentinel-2 20m Suite"
echo "  FP64_OPS = 0 | Zero-Disk HTTP-Range Streaming | WorldCover 10m + DEM 30m"
echo "=================================================================="

make
echo -n "EMIT FP64_OPS = "; (/usr/local/cuda-11.8/bin/cuobjdump --dump-sass bin/emit-imap-doas-gpu | grep -E "DADD|DMUL|DFMA|DMNMX|DSETP|F2F\.F64|F2F\.F32\.F64|I2F\.F64" || true) | wc -l
echo -n "S2   FP64_OPS = "; (/usr/local/cuda-11.8/bin/cuobjdump --dump-sass bin/s2-mbmp-gpu      | grep -E "DADD|DMUL|DFMA|DMNMX|DSETP|F2F\.F64|F2F\.F32\.F64|I2F\.F64" || true) | wc -l

# 1. Surface context + real hourly ECMWF ERA5 wind & weather (zero-login!)
[ -f data/turk_hazar_sfcx.bin ] || python3 fetch_surface_context.py --lat-min 39.25 --lat-max 39.65 --lon-min 53.20 --lon-max 53.95 --step 2 --out-prefix data/turk_hazar
[ -f data/permian_tx_sfcx.bin ] || python3 fetch_surface_context.py --lat-min 31.30 --lat-max 31.52 --lon-min -103.45 --lon-max -103.20 --step 1 --out-prefix data/permian_tx

[ -f data/era5_hazar_20220815.json ]      || python3 fetch_era5_wind.py --lat 39.4628 --lon 53.7740 --utc 2022-08-15T04:28:38Z --out data/era5_hazar_20220815.json
[ -f data/era5_permian_20230608.json ]    || python3 fetch_era5_wind.py --lat 31.4058 --lon -103.3189 --utc 2023-06-08T16:23:22Z --out data/era5_permian_20230608.json
[ -f data/era5_permian_s2_20230629.json ] || python3 fetch_era5_wind.py --lat 31.4058 --lon -103.3189 --utc 2023-06-29T17:30:00Z --out data/era5_permian_s2_20230629.json

read_era5_flags() {
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(f'--wind {d[\"u10_ms\"]:.2f} --wind-to-deg {d[\"plume_to_deg\"]:.1f} --ps-hpa {d[\"ps_hpa\"]:.1f} --temp-k {d[\"t2_k\"]:.1f}')" "$1"
}

# 2. NASA EMIT 60m Zero-Disk Live-Streamed 5-Col Pooled MAG1C + Non-Linear IMAP-DOAS + ERA5 Wind Alignment + 60m SWIR Flare Detector
./bin/emit-imap-doas-gpu \
  --rad https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/EMITL1BRAD.002/EMIT_L1B_RAD_002_20220815T042838/EMIT_L1B_RAD_002_20220815T042838.nc \
  --lut cache/emit_spec_lut.bin --surface-ctx data/turk_hazar_sfcx.bin \
  --bbox 39.30,39.58,53.30,53.90 $(read_era5_flags data/era5_hazar_20220815.json) \
  --out out/emit_turk_042838.plumeout --plumes-json out/emit_turk_042838_plumes.json

./bin/emit-imap-doas-gpu \
  --rad https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/EMITL1BRAD.002/EMIT_L1B_RAD_002_20230608T162322/EMIT_L1B_RAD_002_20230608T162322.nc \
  --lut cache/emit_spec_lut.bin --surface-ctx data/permian_tx_sfcx.bin \
  --bbox 31.34,31.48,-103.39,-103.25 $(read_era5_flags data/era5_permian_20230608.json) \
  --out out/emit_permian_20230608.plumeout --plumes-json out/emit_permian_20230608_plumes.json

# 2b. Automatic Facility Attribution & Flare/Vent Classification (OSM Overpass + Climate TRACE v6 + NASA VIIRS 375m)
python3 attribute_plumes.py --plumes out/emit_turk_042838_plumes.json     --country TKM --year 2022 --out out/emit_turk_042838_attributed.json
python3 attribute_plumes.py --plumes out/emit_permian_20230608_plumes.json --country USA --year 2023 --out out/emit_permian_20230608_attributed.json

# 3. Sentinel-2 20m Zero-Login Multi-Date Sub-Pixel MBMP + WorldCover/DEM/B11-Cloud Rejection
[ -f data/s2_hazar_2022.s2stack ]   || python3 fetch_s2_stack.py --lat 39.4628 --lon 53.7740 --start 2022-07-01 --end 2022-09-15 --size 384 --dates 6 --out data/s2_hazar_2022.s2stack
[ -f data/s2_permian_2023.s2stack ] || python3 fetch_s2_stack.py --lat 31.4058 --lon -103.3189 --start 2023-05-01 --end 2023-07-01 --size 384 --dates 6 --out data/s2_permian_2023.s2stack
./bin/s2-mbmp-gpu --stack data/s2_hazar_2022.s2stack   $(read_era5_flags data/era5_hazar_20220815.json) --out out/s2_hazar_2022.s2out
./bin/s2-mbmp-gpu --stack data/s2_permian_2023.s2stack $(read_era5_flags data/era5_permian_s2_20230629.json) --out out/s2_permian_2023.s2out

# 4. Validate against official NASA EMIT L2B CH4PLM & generate figures
python3 validate_and_plot_plumes.py
