# `plume-gpu` — Full Commands, Output Schemas & Visual Gallery

## Visual Validation Gallery

### 1. Full-Scene NASA EMIT v3 Parity — Permian Basin (`2023-06-08`, `3.77 s`, `D1 r = 0.9746`, `7/7` Plumes)
![Full Uncropped NASA EMIT 1,280x1,242 Scene vs Official NASA EMIT_L2B_CH4ENH v3](../assets/emit_full_scene_vs_nasa.png)

### 2. Blind Out-of-Sample Coastal Test — Turkmenistan Caspian Coast (`17/17` Plumes, `6.3×` Lower Coastal Noise)
![Blind Turkmenistan Caspian Coast vs Official NASA EMIT_L2B_CH4ENH v3](../assets/emit_turkmenistan_vs_nasa.png)

### 3. Cloudy Permian A/B Stress Test with `spectf-gpu` (`2023-06-16`, `59.3%` Clouds + `6/6` Verified Plumes)
![Cloudy Permian Basin A/B Stress Test with spectf-gpu](../assets/cloudy_permian_spectf_ab.png)

### 4. Non-Linear IMAP-DOAS + ERA5 Attribution & Sentinel-2 20 m Sub-Pixel Multi-Date MBMP
![NASA EMIT 60m CUDA MAG1C + Non-Linear IMAP-DOAS Validation](../assets/emit_60m_imap_doas_validation.png)
![Sentinel-2 20m Surface-Aware Sub-Pixel Multi-Date GPU MBMP](../assets/s2_20m_surface_aware_mbmp.png)

---

## Commands & Sample Outputs

### Build & Audit
```bash
make                                  # RTX 2070 (sm_75); pass ARCH=-arch=sm_89 / sm_90 / sm_120 for newer GPUs
bash verify_repro.sh                  # Rebuilds all 3 CUDA binaries & verifies FP64_OPS = 0
```

### Full-Spectrum NASA EMIT v3 Retrieval (`bin/emit-v3-gpu`)
Prebuilt HITRAN2020 LUTs (`152 KB`) are bundled in `cache/` — zero Python required! Accepts any EMIT granule ID (`EMIT_L1B_RAD_002_...`, `EMIT_L2B_CH4ENH_003_...`), bare timestamp (`20230616T211419`), full HTTPS URL, or local `.nc` file:
```bash
# Optional (recommended on cloudy/coastal scenes): generate exact SpecTf mask (6.95 s GPU)
../spectf-gpu/bin/spectf-gpu --mode spectf --granule 20230616T211419 --out ../spectf-gpu/out/mask.maskbin

# Run full 212-band EMIT v3 CH4 + CO2 + IMAP-DOAS (3.9 s GPU, NASA SWIR-CH4 default)
./bin/emit-v3-gpu \
  --granule 20230616T211419 \
  --spectf-mask ../spectf-gpu/out/mask.maskbin \
  --out out/permian_swir_qc.plumeout \
  --plumes-json out/permian_swir_qc_plumes.json \
  --plumes-geojson out/permian_swir_qc_plumes.geojson \
  --geotiff-prefix out/permian_swir_qc

# Add --spectf-strict for clear-sky-only masking (hard-masks all SpecTf > 0.51; -17% MAD, 0 cloud spikes)
```
**Sample stdout:**
```text
[SPECTF-MASK] Loaded ../spectf-gpu/out/mask.maskbin (1280x1242 | mode=SWIR-CH4: opaque+cirrus+water+SpecTf-QC-tag)
[GPU-DONE] 1589760 px (212x212 Cov+Eigh+DiffMF+Uncert+IMAP, alpha=1.0e-10) | Total GPU = 3.887 s (408958 px/s!)
  #1: orig=(31.4695N, -101.8370E) |  384 px (1.38 km^2) | peak NL=11583 vs MF=13578 | Q=7663 +/- 2300 kg/hr [THIN-CLOUD p=0.98]
  #2: orig=(31.3328N, -101.7961E) |  444 px (1.60 km^2) | peak NL=5579  vs MF=7895  | Q=6703 +/- 2011 kg/hr [CLEAR p=0.03]
[GEOJSON] Wrote RFC-7946 QGIS-ready GeoJSON (50 plumes): out/permian_swir_qc_plumes.geojson
[GEOTIFF] Exported 6 exact North-Up EPSG:4326 GeoTIFFs (2019x2116): out/permian_swir_qc_{ch4enh,ch4imap,ch4d1,ch4d2,ch4uncert,ch4sens}.tif
```

### Sentinel-2 20 m & Facility Attribution
```bash
bash run_all_plume_benchmarks.sh
python3 attribute_plumes.py --plumes out/permian_swir_qc_plumes.json
```

### Docker
```bash
docker build --build-arg GPU_ARCH=-arch=sm_89 -t plume-gpu .
docker run --gpus all -e EARTHDATA_TOKEN="$EARTHDATA_TOKEN" plume-gpu --granule 20230608T162322
```

---

## Output Files Produced Per Scene

| File | Format | Contents |
|---|---|---|
| `<prefix>_ch4enh.tif` | EPSG:4326 Float32 GeoTIFF | Exact NASA v3 `D0` 212-band CH₄ `[ppm·m]` |
| `<prefix>_ch4d1.tif` | EPSG:4326 Float32 GeoTIFF | `DiffMF D1` (1st-order clutter-suppressed CH₄) `[ppm·m]` |
| `<prefix>_ch4d2.tif` | EPSG:4326 Float32 GeoTIFF | `DiffMF D2` (2nd-order clutter-suppressed CH₄) `[ppm·m]` |
| `<prefix>_ch4imap.tif` | EPSG:4326 Float32 GeoTIFF | Non-linear HITRAN2020 IMAP-DOAS CH₄ `[ppm·m]` |
| `<prefix>_ch4uncert.tif` | EPSG:4326 Float32 GeoTIFF | Per-pixel retrieval uncertainty `σ` `[ppm·m]` |
| `<prefix>_ch4sens.tif` | EPSG:4326 Float32 GeoTIFF | Per-pixel methane sensitivity |
| `<out>_plumes.geojson` | RFC-7946 GeoJSON | Drag-and-drop QGIS / `geopandas` plume `Point` layer with `qc_status` |
| `<out>_plumes.json` | JSON | Ranked plume table (`lat_orig, lon_orig, IME Q ± σ_Q, spectf_cloud_prob`) |
| `<out>.plumeout` | Binary (`~69 MB`) | Full native-swath retrieval cube |

---

## Architecture Notes & Known Limitations
- **Why Two `--spectf-mask` Modes Exist:** Optically thin clouds (`SpecTf = 1.0`, `TradCloud = 0%`) ruin surface reflectance/mineralogy, but `2.3 µm` SWIR still penetrates them (3/6 verified NASA plumes on `2023-06-16` shine right through thin clouds). Default `--spectf-mask` hard-masks opaque/cirrus/water while stamping each plume with its `SpecTf` probability; `--spectf-strict` hard-masks all `SpecTf > 0.51` pixels (`-17%` MAD, `0` cloud spikes).
- **Active Gas Flares:** Burning flares (`1,000–1,800 K`) emit thermal blackbody tails into `2.1–2.5 µm`; `plume-gpu` flags `60 m` SWIR blackbody pixels natively and cross-checks NASA VIIRS `375 m` hotspots (`±3 days`).
- **Surface Clutter & Wind Uncertainty:** Carbonates/clays/playas are mitigated via full `212×212` `df64` whitening, `DiffMF D1/D2`, WorldCover + DEM slope masking, and ERA5 wind alignment; IME flux uncertainty is `±30%` (`±45%` under calm winds `U₁₀ < 2 m/s`).
