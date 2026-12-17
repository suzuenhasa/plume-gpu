> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for regulatory, operational, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# plume-gpu

Surface-aware native C++/CUDA high-resolution greenhouse-gas (`CH₄` + `CO₂`) plume retrieval and emission-quantification engines for **NASA EMIT (60 m, 285 bands)** and **ESA Sentinel-2 L2A (20 m, SWIR Bands 11 & 12)**. Designed for consumer GPUs (`FP64_OPS = 0` on Turing `sm_75` via Dekker–Knuth `df64`, `compute-sanitizer --tool memcheck` = `0` errors) with **zero-disk HTTP-Range streaming** directly from NASA Earthdata Cloud (`EMIT_L1B_RAD`) and zero-login AWS Element84 Earth Search STAC (`Sentinel-2 L2A`), **Copernicus DEM GLO-30 (30 m)**, and **ESA WorldCover 10 m v200**.

## Architecture & Physics

### 1. NASA EMIT 60 m — `bin/emit-v3-gpu` (`cuda/emit_v3_full212_gpu.cu`) & `bin/emit-imap-doas-gpu` (`cuda/emit_imap_doas_gpu.cu`)
- **Zero-Disk NASA Earthdata Cloud Streaming (`cuda/s5p_s3_vfd.hpp`):** Opens remote 1.77 GB `EMIT_L1B_RAD_*.nc` HDF5 files directly via HTTP `206 Partial Content` Range requests (Bearer-token redirect to presigned AWS S3, 6 parallel prefetch threads, 0.00 GB disk footprint).
- **Exact NASA EMIT v3 Full-Spectrum `212 × 212` Per-Column Engine (`bin/emit-v3-gpu`):** Replicates NASA JPL's `emit-sds/emit-ghg/diffmf.py` active band set (`[500–1340, 1500–1790, 1950–2450 nm]` excluding `1275–1321 nm` → `212` bands) with exact HITRAN2020 `1.65 µm + 2.3 µm` `CH₄` & `2.0 µm` `CO₂` ambient-atmosphere pre-saturated LUTs (`build_emit_full212_lut.py`), batched shared-memory tiled `212 × 212` `df64` covariance + parallel `df64` Cholesky (`alpha = 1e-10`, `FP64_OPS = 0`), plus **exact non-linear HITRAN2020 curve-of-growth inversion** through the `212`-band mineral-cancelling filter — eliminating desert gypsum/evaporite veins completely (`0.95%` vs NASA `1.81%` > 600 ppm·m in the Pecos River gypsum bed!) in **`1.95 s`** for all `1,589,760` pixels!
- **Fast SWIR2 + `DiffMF D1/D2` Engine (`bin/emit-imap-doas-gpu`):** Runs full-spectrum (`559–2486 nm`) `K = 4..24` GPU `K-Means` + exact ZCA-whitened Savitzky–Golay `DiffMF` (`D1` & `D2`) + full per-pixel `CH₄ + CO₂ + H₂O` `IMAP-DOAS` in **`0.95 s`** (`1.67M px/s`).
- **Zero-Login Hourly ECMWF ERA5 Wind & Weather (`fetch_era5_wind.py`):** Pulls exact overpass-minute interpolated 10 m / 100 m wind speed, wind blowing direction, local surface pressure `P_s`, and temperature `T` from Open-Meteo ERA5 Archive API for calibrated local `(P_s, T)` `IME` emission rates (`kg/hr ± σ_Q`), upwind-origin tracing, and plume wind-alignment scoring.

### 2. Sentinel-2 L2A 20 m — `bin/s2-mbmp-gpu` (`cuda/s2_mbmp_gpu.cu`)
- **Zero-Login Multi-Date COG Streamer (`fetch_s2_stack.py`):** Streams tight 20 m ROIs (`384×384` px = `7.68 km`) from AWS Element84 Earth Search STAC (`swir16`, `swir22`, `scl`) plus co-registered **ESA WorldCover 10 m** and **Copernicus 30 m DEM** slope grids over HTTP-Range with zero login and zero GDAL/rasterio dependencies.
- **GPU Sub-Pixel Registration + Surface- & Cloud-Aware Multi-Date `MBMP`:** Aligns every reference date against target date `t₀` on a `9×9` sub-pixel (`0.25 px`) Band-11 NCC grid (`k_s2_subpix_ncc` + bilinear warp `k_s2_warp_and_gain`) to eliminate road/pipeline/building edge dipoles, applies Varon et al. (2021) Multi-Band Multi-Pass median background subtraction with explicit WorldCover built-up/rooftop/water/snow + DEM slope + SWIR edge masking AND a **Band-11 temporal brightness-change screen (`|B11(t₀) − med(B11_ref)| / med > 16%`)** to catch thin clouds, cloud shadows, and wet-soil changes missed by SCL (cutting Permian false-alarm blobs nearly `3×` from `80 → 29`), then inverts through the exact HITRAN2020 Sentinel-2 Band-12 non-linear curve-of-growth LUT with ERA5 wind and local `(P_s, T)` to compute `IME` fluxes (`kg/hr`).

## Benchmarks & Validation (NVIDIA RTX 2070, `FP64_OPS = 0`, `memcheck = 0`)

Reproducible end-to-end via `bash run_all_plume_benchmarks.sh`:

| Engine & Scene | Pixels | GPU Time | Throughput | Validation vs. Official NASA `EMIT_L2B_CH4ENH v3` / `CH4PLM`, ERA5 Wind & Clutter Reduction |
|---|---:|---:|---:|---|
| **EMIT 60 m v3 (`emit-v3-gpu`, Full `212×212` Per-Col)** — Permian Basin, TX (`1,280×1,242`, `75×75 km`, zero-disk) | 1,589,760 | **1.947 s** | **816,545 px/s** | **True NASA v3 parity** (`1,575,056` px, `99.1%` coverage): `bg_MAD = 185` vs NASA `273 ppm·m`, diff MAD **`274 ppm·m`** (`med = +7.6`); **Pecos gypsum vein erased** (`>600`: `0.95%` vs NASA `1.81%`); **7/7 (`100%`)** NASA plumes found (`r = 0.506`, **6 of top 9 detections are NASA's official plumes**!), only `34` plumes across `75×75 km` (`10×` fewer false alarms!) |
| **EMIT 60 m (`emit-imap-doas-gpu`, Full `K=24` + `DiffMF`)** — Permian Basin, TX (`1,280×1,242`, `75×75 km`, zero-disk) | 1,589,760 | **0.951 s** | **1,671,090 px/s** | Matched `1,467,256` px vs. NASA `CH4ENH_003` + `CH4ENHD1/D2`: `IMAP bg_MAD = 272.1` vs NASA `272.6 ppm·m`, diff MAD `335 ppm·m`; **7/7 (`100%`)** NASA plumes detected |
| **EMIT 60 m** — Hazar Peninsula, Turkmenistan (`2022-08-15`, `K=12`, zero-disk) | 616,115 | **0.566 s** | **1,087,986 px/s** | `plm492` (`N=29,644`): IMAP-DOAS `r = 0.453` (beats `MAG1C 0.442`), `max = 4,694` vs. NASA `4,844 ppm·m`, `bg_MAD = 273 ppm·m`; **ERA5 `5.96 m/s → 269° W`:** `wind_align = 0.97–1.00`, OSM `industrial @ 845m` / `storage_tank @ 806m` |
| **EMIT 60 m** — Permian Basin, TX ROI (`2023-06-08`, `K=8`, zero-disk) | 140,044 | **0.321 s** | **436,573 px/s** | `plm334` (`N=173`): IMAP-DOAS `r_plm = 0.577`, `med = 473` vs NASA `424 ppm·m`, `bg_MAD = 273 ppm·m`; `K=8` cut false-alarm blobs **`3.6×` (`47 → 13`)**, Wellpad `000334` ranked **`#1`**, snapped to **OSM `industrial:oil @ 47 m`**, **`Q = 1.40 ± 0.63 t/hr`** |
| **Sentinel-2 20 m** — Permian Basin, TX (`5 dates`, zero-login) | 147,456 | **6.49 ms** | **22.7 Mpx/s** | Sub-pixel `MBMP` + B11 thin-cloud rejection cut clutter **`3.25×`** (`3.98% → 1.22%` MAD), caught `12,534` thin-cloud/wet-soil pixels, and cut false-alarm blobs **`80 → 29`** (`2.8×` fewer) |
| **Sentinel-2 20 m** — Hazar Peninsula, Turkmenistan (`6 dates`, zero-login) | 147,456 | **7.86 ms** | **18.8 Mpx/s** | Sub-pixel `MBMP` + B11 rejection cut clutter **`2.20×`**, caught `3,256` thin-cloud pixels, detected Hazar wellhead `(39.4619°N, 53.7839°E)` |

![Full Uncropped NASA EMIT 1,280x1,242 Scene vs Official NASA EMIT_L2B_CH4ENH v3](assets/emit_full_scene_vs_nasa.png)

![NASA EMIT 60m CUDA MAG1C + Non-Linear IMAP-DOAS Validation](assets/emit_60m_imap_doas_validation.png)

![Sentinel-2 20m Surface-Aware Sub-Pixel Multi-Date GPU MBMP](assets/s2_20m_surface_aware_mbmp.png)

## Quick Start

```bash
# 1. Build both GPU binaries (FP64_OPS = 0, auto-detects libcurl/libcrypto for zero-disk HTTPS)
make

# 2. Build exact HITRAN2020 EMIT & Sentinel-2 non-linear curve-of-growth LUT (one-time)
python3 build_emit_spec_lut.py

# 3. Reproduce all EMIT 60m + Sentinel-2 20m benchmarks and validation plots
bash run_all_plume_benchmarks.sh
```

### 3. Automatic Facility Attribution & Flare/Vent Classification (`attribute_plumes.py`)
Fuses **4 independent public sources** around each plume's ERA5-traced **upwind origin** (`lat_orig, lon_orig`):
- **OpenStreetMap Core Map API (zero login):** Snaps detected plume origins directly to mapped `industrial:oil` pads, `petroleum_well` nodes, `pipeline` segments, `storage_tank` farms, flares, landfills, and power plants (e.g., snapping Permian Wellpad `000334` to **`industrial:oil @ 47 m`**, and Hazar plumes to **`industrial @ 845 m`** & **`storage_tank @ 806 m`**).
- **Climate TRACE Public API v6 (zero login):** Links detections to named regional production/transport/power assets (e.g., `Permian Delaware Light Oil TX`, `Permian Delaware Wet Gas TX`).
- **NASA VIIRS 375 m Thermal Archive (`VNP14IMG.002` + `VJ114IMG.002`, ±3 day window) + Native 60 m EMIT SWIR Blackbody Flare Detector (`2455/2137 nm` Planck tail):** Separates **active burning gas flares** (`ACTIVE_FLARE_OR_COMBUSTION`), **extinguished flares** (`EXTINGUISHED_FLARE_COLD_VENT` — hot on adjacent days, cold on overpass day), **cold unlit vents/fugitive leaks** (`COLD_UNLIT_VENT_OR_FUGITIVE_LEAK`), and **poorly wind-aligned terrain artifacts** (`TERRAIN_OR_CLUTTER_SUSPECT`).
- **Honest IME Uncertainty & Low-Wind Flagging:** Reports `Q ± σ_Q [kg/hr]` combining Varon et al. wind/LES uncertainty (`±30%`, widening to `±45%` with `LOW_WIND_IME_UNCERTAIN` when `U₁₀ < 2 m/s`) and retrieval noise.

### 4. End-to-End `spectf-gpu` Cloud/Cirrus/Water Integration (Cloudy Permian A/B Stress Test)
`bin/emit-v3-gpu` plugs directly into [`spectf-gpu`](https://github.com/suzuenhasa/spectf-gpu) (`--spectf-mask <scene.maskbin>`) for GPU-accelerated NASA PNAS 2025 `SpecTf` + `1.38 µm` cirrus + `1.00 µm` water masking. Testing on a heavily clouded Permian Basin scene (**`2023-06-16`, `59.3%` SpecTf clouds + `6` NASA-verified CH₄ plumes**) revealed an important SWIR spectroscopy insight:

![Cloudy Permian Basin A/B Stress Test with spectf-gpu](assets/cloudy_permian_spectf_ab.png)

| `emit-v3-gpu` Mode (`20230616T211419`, `3.8 s` GPU) | Masked Cloud Px | `D0` / `D1` `r` vs NASA v3 | Full-Map `D1` MAD | Verified NASA Plumes | Auto-Flagged Candidates / Notes |
|---|---:|---:|---:|---:|---|
| Without `--spectf-mask` (basic visible heuristic) | `31,816` (`2.0%`) | `0.9467` / `0.9626` | `351.7 ppm·m` | `6 / 6` | `77` raw (`13,533` thin-cloud spikes, no QC tags) |
| **With `--spectf-mask` (default `SWIR-CH4` mode)** | **`88,435` (`5.6%` opaque+cirrus)** | **`0.9578` / `0.9664`** | `354.0 ppm·m` | **`6 / 6` (`100%`)** | Highest NASA parity (`2.02M` px) + tags every plume `[CLEAR]` vs `[THIN-CLOUD p=...]` |
| **With `--spectf-mask --spectf-strict` (`SpecTf > 0.51`)** | **`943,109` (`59.3%`)** | `0.7583` / `0.7883` | **`290.0 ppm·m`** (`-17%`!) | `3 / 6` *(3 shine through thin clouds!)* | **`5` candidates (`0` cloud spikes — `13,533` spikes eliminated!)** |

- **Why two modes exist:** Optically thin clouds (`SpecTf = 1.0`, `TradCloud = 0%`) ruin surface reflectance/mineralogy, but `2.3 µm` SWIR still penetrates them — 3 of NASA's 6 verified Permian super-emitters (`1022`, `1023`, `1024`) shine right through thin clouds! Default `--spectf-mask` matches NASA `L2B_CH4ENH` by hard-masking opaque clouds/cirrus/water while attaching `SpecTf` cloud probabilities as plume QC tags; `--spectf-strict` gives strict clear-sky-only masking with `0` cloud-edge spikes.

## Known Limitations, Gotchas & Edge Cases

- **Active Gas Flare SWIR Blackbody Contamination (False Negatives at the Stack):** Burning flares (`1,000–1,800 K`) emit a strong Planck thermal tail into `2.1–2.5 µm`, violating solar-reflection Beer–Lambert assumptions and causing saturated or negative methane retrievals right on the stack pixel. `plume-gpu` flags `60 m` SWIR blackbody pixels natively on GPU and cross-checks NASA VIIRS `375 m` hotspots (`±3 days`).
- **Mineral & Surface Clutter (Playas, Carbonates, Clays, Rooftops, Solar Farms):** Evaporite salt flats, open-pit mines, limestone carbonates (`2.34 µm`), clays/asphalt (`2.21 µm`), and bright solar/metal roofs can mimic methane bands; `plume-gpu` combines 5-column pooled covariance whitening, carbonate/clay scoring, ESA WorldCover 10 m + Copernicus 30 m DEM slope masking, and ERA5 wind-alignment scoring (`wind_align < 0.55` → `TERRAIN_OR_CLUTTER_SUSPECT`).
- **Wind Speed Uncertainty & Calm-Wind Pooling (`30–50%` Error Budget):** IME emission rates scale linearly with `U_eff = 0.33 · U_10 + 0.45`; coarse 25 km ERA5 hourly winds smooth local gusts/valleys, and calm winds (`U₁₀ < 2 m/s`, e.g., our Permian scene at `1.79 m/s`) push plumes into buoyancy-dominated pooling (`LOW_WIND_IME_UNCERTAIN`).
- **3D Parallax, Buoyant Plume Rise & Intermittency:** Off-nadir viewing over tall flare stacks or buoyant plumes shifts apparent ground position by tens of meters; single satellite snapshots capture instantaneous rates (not guaranteed 24/7 annual averages because industrial blowdowns and valves are intermittent) and are biased toward clear-sky, sunlit, moderate-wind conditions.
- **Single-Layer Spectroscopy & Sentinel-2 Detection Floor:** LUTs evaluate HITRAN2020 Voigt cross-sections at representative near-surface `(P, T)` scaled by local ERA5 `(P_s, T)`; Sentinel-2 Band 12 (`~185 nm` wide) has ~`10×` coarser methane sensitivity than EMIT (`8.7 nm`) and targets `> 1–2 t/hr` super-emitters over bright, dry terrain (rising to `> 5 t/hr` over heterogeneous/wet land).
