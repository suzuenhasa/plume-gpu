> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for regulatory, operational, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# plume-gpu

Surface-aware native C++/CUDA high-resolution greenhouse-gas (`CH₄` + `CO₂`) plume retrieval and emission-quantification engines for **NASA EMIT (60 m, 285 bands)** and **ESA Sentinel-2 L2A (20 m, SWIR Bands 11 & 12)**. Designed for consumer GPUs (`FP64_OPS = 0` on Turing `sm_75` via Dekker–Knuth `df64`, `compute-sanitizer --tool memcheck` = `0` errors) with **zero-disk HTTP-Range streaming** directly from NASA Earthdata Cloud (`EMIT_L1B_RAD`) and zero-login AWS Element84 Earth Search STAC (`Sentinel-2 L2A`), **Copernicus DEM GLO-30 (30 m)**, **ESA WorldCover 10 m v200**, and direct integration with [`spectf-gpu`](https://github.com/suzuenhasa/spectf-gpu) (`EMIT_L2A_MASK` 7-band GPU cloud/cirrus/water masking).

Machine-readable benchmark tables & reproducibility pack: [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md) | [`benchmarks/plume_benchmarks.json`](benchmarks/plume_benchmarks.json) | [`benchmarks/plume_benchmarks.csv`](benchmarks/plume_benchmarks.csv) | [`verify_repro.sh`](verify_repro.sh) | [`Dockerfile`](Dockerfile)

---

## Visual Validation Gallery

### 1. Full-Scene NASA EMIT v3 Parity — Permian Basin, TX (`2023-06-08`, `3.77 s` GPU, `D1 r = 0.9746`, `7/7` Plumes)
![Full Uncropped NASA EMIT 1,280x1,242 Scene vs Official NASA EMIT_L2B_CH4ENH v3](assets/emit_full_scene_vs_nasa.png)

### 2. Blind Out-of-Sample Coastal Stress Test — Turkmenistan Caspian Coast (`17/17` Plumes, `6.3×` Lower Coastal Noise!)
![Blind Turkmenistan Caspian Coast vs Official NASA EMIT_L2B_CH4ENH v3](assets/emit_turkmenistan_vs_nasa.png)

### 3. Cloudy Permian A/B Stress Test with `spectf-gpu` (`2023-06-16`, `59.3%` Clouds + `6/6` Verified Plumes)
![Cloudy Permian Basin A/B Stress Test with spectf-gpu](assets/cloudy_permian_spectf_ab.png)

### 4. Non-Linear IMAP-DOAS + ERA5 Wind Attribution & Sentinel-2 20 m Sub-Pixel Multi-Date MBMP
![NASA EMIT 60m CUDA MAG1C + Non-Linear IMAP-DOAS Validation](assets/emit_60m_imap_doas_validation.png)
![Sentinel-2 20m Surface-Aware Sub-Pixel Multi-Date GPU MBMP](assets/s2_20m_surface_aware_mbmp.png)

---

## Verified Benchmarks & Validation (NVIDIA RTX 2070, `FP64_OPS = 0`, `memcheck = 0`)

**Test Environment:** NVIDIA GeForce RTX 2070 (`8192 MiB`, Turing `sm_75`, Driver `616.92`), CUDA `11.8.89` (`nvcc -O3 -arch=sm_75 -std=c++17`), `0.00 GB` raw satellite disk, `0.00`-pixel GLT GeoTIFF alignment vs official NASA `EMIT_L2B_CH4ENH_003`.

| Engine & Scene (Zero-Disk Streaming) | Valid Px | GPU Time | Parity vs Official NASA `EMIT_L2B_CH4ENH v3` | Verified Plumes & Key Result |
|---|---:|---:|---|---|
| **`emit-v3-gpu` (Full `212×212` `df64` Householder+QL + IMAP-DOAS)** — Permian Basin, TX (`2023-06-08`) | `2.13M` | **`3.77 s`** | **`D0 r = 0.9627` \| `D1 r = 0.9746` \| `D2 r = 0.9649` \| `IMAP r = 0.9548`** | **`7 / 7` (`100%`)** NASA plumes (`r = 0.866`), live 940 nm `PWV = 2.20 cm`, exact North-Up EPSG:4326 GeoTIFFs |
| **`emit-v3-gpu` (Coastal Narrow-Column Pooling)** — Turkmenistan Caspian Coast (`2022-08-15`, blind) | `1.15M` | **`8.26 s`** | Plume **`r = 0.955`** (up to `0.982`), live `PWV = 3.49 cm` | **`17 / 17` (`100%`)** NASA plumes; **`6.3×` lower southern shoreline noise** than NASA (`MAD 139` vs `874 ppm·m`)! |
| **`emit-v3-gpu` + `--spectf-mask` (default `SWIR-CH4`)** — Cloudy Permian (`2023-06-16`, `59.3%` clouds) | `1.50M` | **`3.89 s`** | **`D0 r = 0.9578` \| `D1 r = 0.9664`** *(up from `0.9467`/`0.9626` w/o mask)* | **`6 / 6` (`100%`)** NASA plumes, `88,435` opaque/cirrus px masked + stamps every plume **`[CLEAR]`** vs **`[THIN-CLOUD p=...]`** |
| **`emit-v3-gpu` + `--spectf-mask --spectf-strict`** — Cloudy Permian (`2023-06-16`, clear-sky only) | `0.65M` | **`3.76 s`** | `D1 r = 0.7883`, **`D1 MAD = 290.0 ppm·m`** (`-17%` quieter than NASA `373.9`) | **`0` cloud spikes** (`13,533` eliminated!), candidates `77 → 5` *(3 NASA plumes shine through thin clouds)* |
| **`emit-imap-doas-gpu` (`K=24` + `DiffMF`)** — Permian Basin, TX (`2023-06-08`) | `1.59M` | **`0.951 s`** | `IMAP bg_MAD = 272.1` vs NASA `272.6 ppm·m` | **`7 / 7` (`100%`)** NASA plumes at `1.67M px/s` |
| **`s2-mbmp-gpu` (Sentinel-2 20 m, 5–6 dates, zero-login)** — Permian & Hazar | `147K` | **`6.5–7.9 ms`** | `18.8–22.7 Mpx/s` | Sub-pixel NCC + B11 thin-cloud rejection cut clutter **`2.2–3.25×`**, false blobs `80 → 29` |

---

## Commands & What Each Mode Produces

### 1. Build & Verify
```bash
# Build all GPU binaries (FP64_OPS = 0, auto-detects libcurl/libcrypto for zero-disk HTTPS)
make

# Verify zero FP64 hardware instructions in compiled SASS (expected: 0)
cuobjdump -sass bin/emit-v3-gpu | grep -E "DFMA|DADD|DMUL|DSETP|F2F\.F64|F2F\.F32\.F64|I2F\.F64" | wc -l

# Build exact multi-PWV HITRAN2020 212-band LUT (one-time, 118 KB)
python3 build_emit_full212_lut.py
```

### 2. Full-Spectrum NASA EMIT v3 Retrieval (`bin/emit-v3-gpu`)
Accepts **any EMIT granule ID** (`EMIT_L1B_RAD_002_...`, `EMIT_L2B_CH4ENH_003_...`), **bare timestamp** (`20230616T211419`), **full HTTPS URL**, or **local `.nc` file** (prebuilt HITRAN2020 LUTs are already bundled in `cache/` — zero Python required! Set `export EARTHDATA_TOKEN=<token>` or `~/.earthdata_token` for remote NASA Cloud streaming):
```bash
# Step A (optional, recommended on cloudy/coastal scenes): generate exact SpecTf mask (7.0 s GPU)
../spectf-gpu/bin/spectf-gpu \
  --mode spectf \
  --granule 20230616T211419 \
  --out ../spectf-gpu/out/permian_20230616_spectf.maskbin

# Step B: Run full 212-band EMIT v3 methane + CO2 + IMAP-DOAS (3.9 s GPU, NASA SWIR-CH4 default!)
./bin/emit-v3-gpu \
  --granule 20230616T211419 \
  --spectf-mask ../spectf-gpu/out/permian_20230616_spectf.maskbin \
  --out out/permian_20230616_swir_qc.plumeout \
  --plumes-json out/permian_20230616_swir_qc_plumes.json \
  --plumes-geojson out/permian_20230616_swir_qc_plumes.geojson \
  --geotiff-prefix out/permian_20230616_swir_qc

# Add --spectf-strict if you want strict clear-sky-only masking (SpecTf > 0.51 hard-masked, 0 cloud spikes)
```
**Sample Terminal Output (`--spectf-mask` SWIR-CH4 Mode):**
```text
[SPECTF-MASK] Loaded ../spectf-gpu/out/permian_20230616_spectf.maskbin (1280x1242 | mode=SWIR-CH4: opaque+cirrus+water+SpecTf-QC-tag)
[LIVE-MASKS] Good=1500993 | LiveWater=74 | LiveCloud=88435 | 5x5-Flares=258 (raw=27) | Sat=0 | Live940nm CIBR=0.307 -> PWV=1.82 cm
[GPU-DONE] 1589760 px (212x212 Cov+Eigh+DiffMF+Uncert+IMAP, alpha=1.0e-10) | Stage-1 = 3853.2 ms | Stage-2 = 34.1 ms | Total GPU = 3.887 s (408958 px/s!)
[PLUMES] Detected 78 surface-screened CH4 plumes (212-band exact full-spectrum!):
  #1: orig=(31.4695N, -101.8370E) |  384 px (1.38 km^2) | peak NL=11583 vs MF=13578 | align=1.00 | Q=7663 +/- 2300 kg/hr (7.66 t/hr) [THIN-CLOUD p=0.98]
  #2: orig=(31.3328N, -101.7961E) |  444 px (1.60 km^2) | peak NL=5579 vs MF=7895 | align=1.00 | Q=6703 +/- 2011 kg/hr (6.70 t/hr) [CLEAR p=0.03]
[GEOTIFF] Exported 6 exact North-Up EPSG:4326 GeoTIFFs (2019x2116): out/permian_20230616_swir_qc_{ch4enh,ch4imap,ch4d1,ch4d2,ch4uncert,ch4sens}.tif
```

**Sample `_plumes.json` Produced:**
```json
{
  "sensor": "EMIT_60m_V3_212band",
  "utc": "2023-06-16T21:14:19Z",
  "pwv_cm": 1.82,
  "plumes": [
    {"rank": 1, "lat_orig": 31.46947, "lon_orig": -101.83695, "n_px": 384, "peak_imap_ppmm": 11582.6, "peak_mf_ppmm": 13577.9, "q_kghr": 7663.2, "q_sigma_kghr": 2299.6, "swir_flare_60m": false, "spectf_cloud_prob": 0.983},
    {"rank": 2, "lat_orig": 31.33284, "lon_orig": -101.79608, "n_px": 444, "peak_imap_ppmm": 5579.2, "peak_mf_ppmm": 7894.9, "q_kghr": 6702.5, "q_sigma_kghr": 2011.4, "swir_flare_60m": false, "spectf_cloud_prob": 0.033}
  ]
}
```

### 3. Output Files Produced Per Scene

| File | Format / Size | Contents |
|---|---|---|
| `<prefix>_ch4enh.tif` | EPSG:4326 Float32 GeoTIFF (`~17 MB`) | Exact NASA v3 `D0` 212-band matched-filter CH₄ `[ppm·m]` |
| `<prefix>_ch4d1.tif` | EPSG:4326 Float32 GeoTIFF (`~17 MB`) | `DiffMF D1` (1st-order clutter-suppressed CH₄) `[ppm·m]` |
| `<prefix>_ch4d2.tif` | EPSG:4326 Float32 GeoTIFF (`~17 MB`) | `DiffMF D2` (2nd-order clutter-suppressed CH₄) `[ppm·m]` |
| `<prefix>_ch4imap.tif` | EPSG:4326 Float32 GeoTIFF (`~17 MB`) | Non-linear HITRAN2020 IMAP-DOAS CH₄ `[ppm·m]` |
| `<prefix>_ch4uncert.tif` | EPSG:4326 Float32 GeoTIFF (`~17 MB`) | Per-pixel retrieval uncertainty `σ` `[ppm·m]` |
| `<prefix>_ch4sens.tif` | EPSG:4326 Float32 GeoTIFF (`~17 MB`) | Per-pixel methane sensitivity |
| `<out>.plumeout` | Compact binary (`~69 MB`) | Full native-swath cube (`lat, lon, D0, IMAP, CO2, D1, D2, UNCERT, SENS, flare`) |
| `<out>_plumes.json` | JSON (`~4 KB`) | Ranked detected plumes (`lat_orig, lon_orig, IME Q ± σ_Q, wind_align, swir_flare_60m, spectf_cloud_prob`) |
| `<out>_plumes.geojson` (`--plumes-geojson`) | RFC-7946 GeoJSON `FeatureCollection` | Drag-and-drop QGIS / `geopandas` plume `Point` layer with `qc_status` (`CLEAR` / `THIN_CLOUD_SWIR`) |

### 4. Sentinel-2 20 m & Full Attribution Pipeline
```bash
# Reproduce all EMIT 60m + Sentinel-2 20m benchmarks and validation plots
bash run_all_plume_benchmarks.sh

# Automatic facility attribution (OSM + Climate TRACE + VIIRS thermal + native 60m SWIR flares)
python3 attribute_plumes.py --plumes out/permian_20230616_swir_qc_plumes.json
```

---

## Architecture & Physics Highlights
- **Exact `212 × 212` `df64` Householder + Implicit QL Eigensolver (`emit_v3_full212_gpu.cu`):** Replicates NASA JPL's `emit-sds/emit-ghg/diffmf.py` active band set (`[500–1340, 1500–1790, 1950–2450 nm]` excl. `1275–1321 nm`) with Dekker–Knuth `df64` precision (`FP64_OPS = 0`), narrow-column coastal/cloudy pooling (`< 350 → 450 px`), live `940 nm` CIBR PWV estimation, `5 × 5` SWIR flare masking, and native North-Up EPSG:4326 GLT GeoTIFF export.
- **Why Two `--spectf-mask` Modes Exist:** Optically thin clouds (`SpecTf = 1.0`, `TradCloud = 0%`) ruin surface reflectance/mineralogy, but `2.3 µm` SWIR still penetrates them — 3 of NASA's 6 verified Permian super-emitters on `2023-06-16` shine right through thin clouds! Default `--spectf-mask` matches NASA `L2B_CH4ENH` by hard-masking opaque clouds/cirrus/water while tagging each plume with its `SpecTf` cloud probability; `--spectf-strict` gives strict clear-sky-only masking (`-17%` MAD, `0` cloud spikes).
- **Zero-Login Sentinel-2 20 m (`s2_mbmp_gpu.cu`):** Sub-pixel (`0.25 px`) Band-11 NCC alignment + ESA WorldCover 10 m + Copernicus 30 m DEM + B11 temporal thin-cloud rejection + HITRAN2020 non-linear curve-of-growth inversion in `6.5–7.9 ms`.

## Known Limitations, Gotchas & Edge Cases
- **Active Gas Flare SWIR Blackbody Contamination:** Burning flares (`1,000–1,800 K`) emit a strong Planck thermal tail into `2.1–2.5 µm`, violating solar-reflection Beer–Lambert assumptions; `plume-gpu` flags `60 m` SWIR blackbody pixels natively and cross-checks NASA VIIRS `375 m` hotspots (`±3 days`).
- **Mineral & Surface Clutter:** Evaporite salt flats, open-pit mines, limestone carbonates (`2.34 µm`), clays/asphalt (`2.21 µm`), and bright rooftops can mimic methane bands; mitigated via full 212-band covariance whitening, `DiffMF D1/D2`, WorldCover + DEM slope masking, and ERA5 wind alignment.
- **Wind Speed Uncertainty & Calm-Wind Pooling (`30–50%` Error Budget):** IME emission rates scale linearly with `U_eff = 0.33 · U_10 + 0.45`; calm winds (`U₁₀ < 2 m/s`) trigger `LOW_WIND_IME_UNCERTAIN`.
- **Single-Layer Spectroscopy & Sentinel-2 Detection Floor:** LUTs evaluate HITRAN2020 Voigt cross-sections scaled by local ERA5 `(P_s, T)`; Sentinel-2 Band 12 (`~185 nm` wide) targets `> 1–2 t/hr` super-emitters over bright dry terrain (`> 5 t/hr` over heterogeneous/wet land).
