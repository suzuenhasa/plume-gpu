> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for regulatory, operational, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# plume-gpu

Surface-aware native C++/CUDA high-resolution greenhouse-gas (`CH₄` + `CO₂`) plume retrieval and emission-quantification engines for **NASA EMIT (60 m, 285 bands)** and **ESA Sentinel-2 L2A (20 m, SWIR Bands 11 & 12)**. Designed for consumer GPUs (`FP64_OPS = 0` on Turing `sm_75` via Dekker–Knuth `df64`, `compute-sanitizer --tool memcheck` = `0` errors) with **zero-disk HTTP-Range streaming** directly from NASA Earthdata Cloud (`EMIT_L1B_RAD`) and zero-login AWS Element84 Earth Search STAC (`Sentinel-2 L2A`), **Copernicus DEM GLO-30 (30 m)**, and **ESA WorldCover 10 m v200**.

## Architecture & Physics

### 1. NASA EMIT 60 m — `bin/emit-imap-doas-gpu` (`cuda/emit_imap_doas_gpu.cu`)
- **Zero-Disk NASA Earthdata Cloud Streaming (`cuda/s5p_s3_vfd.hpp`):** Opens remote 1.77 GB `EMIT_L1B_RAD_*.nc` HDF5 files directly via HTTP `206 Partial Content` Range requests (Bearer-token redirect to presigned AWS S3, 6 parallel prefetch threads, 0.00 GB disk footprint) and streams only the requested ROI and 77 SWIR bands (`1922–2486 nm`).
- **Zero-Login Hourly ECMWF ERA5 Wind & Weather (`fetch_era5_wind.py`):** Pulls exact overpass-minute interpolated 10 m / 100 m wind speed, wind blowing direction, local surface pressure `P_s`, and temperature `T` from the Open-Meteo ERA5 Archive API (zero API key, zero login) for physically calibrated local column mass scaling and plume wind-alignment scoring.
- **Exact HITRAN2020 Non-Linear Curve-of-Growth LUT (`build_emit_spec_lut.py`):** Evaluates exact Voigt cross-sections (`scipy.special.wofz`) across 53,790 `¹²CH₄` lines (`2.10–2.50 μm`), 19,916 `¹²CO₂` lines (`1.90–2.11 μm`), and 11,543 `H₂O` lines convolved with exact NASA EMIT `sensor_band_parameters` wavelengths & FWHM, capturing sub-band Beer–Lambert line saturation (*J-effect*) across `[-2,000 .. +50,000 ppm·m]` `CH₄` and `[-100k .. +600k ppm·m]` `CO₂`.
- **Stage 1 — 2-Pass 5-Column Pooled Whitened `MAG1C` (`k_emit_col_mean` + `k_emit_col_magic`):** Subtracts each pushbroom column's clean mean (eliminating detector striping), pools 5 adjacent columns `[x-2..x+2]` for `5×` tighter covariance conditioning in `df64` (`α = 2×10⁻⁴`, Foote et al. 2020), and excludes ESA WorldCover 10 m water/snow/built-up rooftops (`class ∈ {50, 70, 80}`), Copernicus 30 m DEM steep shadows (`slope > 28°`), and Pass-1 plume cores (`> 450 ppm·m`) so giant 30 km super-emitter plumes never self-subtract.
- **Stage 2 — Covariance-Whitened Non-Linear Joint `CH₄ + CO₂ + H₂O` `IMAP-DOAS` (`k_emit_imap_doas`):** Uses the exact column whitening factor `L⁻¹` (`Σ⁻¹ = L⁻¹ᵀ L⁻¹`) inside a per-pixel non-linear Gauss–Newton solver in `df64` (1 thread/pixel), combining `MAG1C`-grade mineral clutter suppression with exact non-linear Beer–Lambert saturation recovery, carbonate (`2338 nm`) + clay/asphalt (`2206 nm`) clutter scoring, **2D weighted PCA ERA5 wind-alignment scoring (`wind_align = |cos(Δθ_wind)|`)**, and local `(P_s, T)` calibrated `IME` emission rates (`kg/hr`).

### 2. Sentinel-2 L2A 20 m — `bin/s2-mbmp-gpu` (`cuda/s2_mbmp_gpu.cu`)
- **Zero-Login Multi-Date COG Streamer (`fetch_s2_stack.py`):** Streams tight 20 m ROIs (`384×384` px = `7.68 km`) from AWS Element84 Earth Search STAC (`swir16`, `swir22`, `scl`) plus co-registered **ESA WorldCover 10 m** and **Copernicus 30 m DEM** slope grids over HTTP-Range with zero login and zero GDAL/rasterio dependencies.
- **GPU Sub-Pixel Registration + Surface- & Cloud-Aware Multi-Date `MBMP`:** Aligns every reference date against target date `t₀` on a `9×9` sub-pixel (`0.25 px`) Band-11 NCC grid (`k_s2_subpix_ncc` + bilinear warp `k_s2_warp_and_gain`) to eliminate road/pipeline/building edge dipoles, applies Varon et al. (2021) Multi-Band Multi-Pass median background subtraction with explicit WorldCover built-up/rooftop/water/snow + DEM slope + SWIR edge masking AND a **Band-11 temporal brightness-change screen (`|B11(t₀) − med(B11_ref)| / med > 16%`)** to catch thin clouds, cloud shadows, and wet-soil changes missed by SCL (cutting Permian false-alarm blobs nearly `3×` from `80 → 29`), then inverts through the exact HITRAN2020 Sentinel-2 Band-12 non-linear curve-of-growth LUT with ERA5 wind and local `(P_s, T)` to compute `IME` fluxes (`kg/hr`).

## Benchmarks & Validation (NVIDIA RTX 2070, `FP64_OPS = 0`, `memcheck = 0`)

Reproducible end-to-end via `bash run_all_plume_benchmarks.sh`:

| Engine & Scene | Pixels | GPU Time | Throughput | Validation vs. Official NASA `EMIT_L2B_CH4PLM`, ERA5 Wind & Clutter Reduction |
|---|---:|---:|---:|---|
| **EMIT 60 m** — Hazar Peninsula, Turkmenistan (`2022-08-15`, zero-disk) | 616,115 | **1.337 s** | **460,730 px/s** | `plm492` (`N=29,471`): IMAP-DOAS `med = 519.5` vs. NASA **`497.1 ppm·m`**, `max = 5,097` vs. **`4,844 ppm·m`**, `r = 0.447` (beats `MAG1C` `0.422`); **ERA5 `5.96 m/s → 269° W`:** plumes align **`wind_align = 0.97–1.00`** (`22.3 t/hr` main plume; static clutter `0.38`) |
| **EMIT 60 m** — Permian Basin, TX (`2023-06-08`, zero-disk) | 140,044 | **0.460 s** | **304,126 px/s** | `plm334` (`N=173`): IMAP-DOAS `r_plm = 0.557` (beats `MAG1C` `0.523`), localized wellpad to **40 m** (`31.4054°N, -103.3186°E`), **ERA5 `1.79 m/s → 250° WSW` (`927 hPa`):** **`wind_align = 0.94`**, **`Q = 1.41 t/hr`** |
| **Sentinel-2 20 m** — Permian Basin, TX (`5 dates`, zero-login) | 147,456 | **6.49 ms** | **22.7 Mpx/s** | Sub-pixel `MBMP` + B11 thin-cloud rejection cut clutter **`3.25×`** (`3.98% → 1.22%` MAD), caught `12,534` thin-cloud/wet-soil pixels, and cut false-alarm blobs **`80 → 29`** (`2.8×` fewer) |
| **Sentinel-2 20 m** — Hazar Peninsula, Turkmenistan (`6 dates`, zero-login) | 147,456 | **7.86 ms** | **18.8 Mpx/s** | Sub-pixel `MBMP` + B11 rejection cut clutter **`2.20×`**, caught `3,256` thin-cloud pixels, detected Hazar wellhead `(39.4619°N, 53.7839°E)` |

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

## Known Limitations, Gotchas & Edge Cases

- **Active Gas Flare SWIR Blackbody Contamination (False Negatives at the Stack):** Burning flares (`1,000–1,800 K`) emit a strong Planck thermal tail into `2.1–2.5 µm`, violating solar-reflection Beer–Lambert assumptions and causing saturated or negative methane retrievals right on the stack pixel. `plume-gpu` flags `60 m` SWIR blackbody pixels natively on GPU and cross-checks NASA VIIRS `375 m` hotspots (`±3 days`).
- **Mineral & Surface Clutter (Playas, Carbonates, Clays, Rooftops, Solar Farms):** Evaporite salt flats, open-pit mines, limestone carbonates (`2.34 µm`), clays/asphalt (`2.21 µm`), and bright solar/metal roofs can mimic methane bands; `plume-gpu` combines 5-column pooled covariance whitening, carbonate/clay scoring, ESA WorldCover 10 m + Copernicus 30 m DEM slope masking, and ERA5 wind-alignment scoring (`wind_align < 0.55` → `TERRAIN_OR_CLUTTER_SUSPECT`).
- **Wind Speed Uncertainty & Calm-Wind Pooling (`30–50%` Error Budget):** IME emission rates scale linearly with `U_eff = 0.33 · U_10 + 0.45`; coarse 25 km ERA5 hourly winds smooth local gusts/valleys, and calm winds (`U₁₀ < 2 m/s`, e.g., our Permian scene at `1.79 m/s`) push plumes into buoyancy-dominated pooling (`LOW_WIND_IME_UNCERTAIN`).
- **3D Parallax, Buoyant Plume Rise & Intermittency:** Off-nadir viewing over tall flare stacks or buoyant plumes shifts apparent ground position by tens of meters; single satellite snapshots capture instantaneous rates (not guaranteed 24/7 annual averages because industrial blowdowns and valves are intermittent) and are biased toward clear-sky, sunlit, moderate-wind conditions.
- **Single-Layer Spectroscopy & Sentinel-2 Detection Floor:** LUTs evaluate HITRAN2020 Voigt cross-sections at representative near-surface `(P, T)` scaled by local ERA5 `(P_s, T)`; Sentinel-2 Band 12 (`~185 nm` wide) has ~`10×` coarser methane sensitivity than EMIT (`8.7 nm`) and targets `> 1–2 t/hr` super-emitters over bright, dry terrain (rising to `> 5 t/hr` over heterogeneous/wet land).
