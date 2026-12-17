> [!WARNING]
> **Experimental GPU Prototype — Not Operationally Certified.** Proof-of-concept pure-CUDA greenhouse-gas retrieval engine for NASA EMIT (60 m) and ESA Sentinel-2 (20 m). Independent validation and edge-case testing welcome!

# plume-gpu

Native C++/CUDA **NASA EMIT v3 full-spectrum (`212×212` `df64`) methane & CO₂ plume retrieval** (`DiffMF D0/D1/D2` + non-linear HITRAN2020 `IMAP-DOAS`) and **Sentinel-2 20 m sub-pixel multi-date `MBMP`**. Designed for consumer GPUs (`FP64_OPS = 0`, `memcheck = 0 errors`, `0.00 GB` raw disk via direct NASA Earthdata Cloud & AWS STAC HTTP-Range streaming) with optional [`spectf-gpu`](https://github.com/suzuenhasa/spectf-gpu) cloud/cirrus/water masking.

![Full Uncropped NASA EMIT 1,280x1,242 Scene vs Official NASA EMIT_L2B_CH4ENH v3](assets/emit_full_scene_vs_nasa.png)

## Benchmarks (NVIDIA RTX 2070, Zero-Disk Streaming)

| Scene & Engine | GPU Time | Parity vs. Official NASA `EMIT_L2B_CH4ENH v3` | Plumes & Key Result |
|---|---:|---|---|
| **Permian Basin, TX** (`emit-v3-gpu`, `2.13M` px) | **`3.77 s`** | **`D0 r = 0.9627` \| `D1 r = 0.9746` \| `IMAP r = 0.9548`** | **`7 / 7` (`100%`)** verified NASA plumes (`0.00`-px GLT match) |
| **Turkmenistan Coast** (`emit-v3-gpu`, blind, `1.15M` px) | **`8.26 s`** | Plume **`r = 0.955`** (up to `0.982`) | **`17 / 17` (`100%`)** plumes; **`6.3×` lower coastal noise** than NASA |
| **Cloudy Permian** (`59%` clouds + `--spectf-mask`) | **`3.89 s`** | **`D0 r = 0.9578` \| `D1 r = 0.9664`** | **`6 / 6` (`100%`)** plumes + `[CLEAR]`/`[THIN-CLOUD]` QC badges |
| **Cloudy Permian** (`--spectf-mask --spectf-strict`) | **`3.76 s`** | **`D1 MAD = 290 ppm·m`** (`-17%` quieter than NASA) | **`0` cloud spikes** (`13,533` removed; clear-sky only) |
| **Sentinel-2 20 m** (`s2-mbmp-gpu`, 5–6 dates, zero-login) | **`6.5–7.9 ms`** | `18.8–22.7 Mpx/s` | Sub-pixel NCC + B11 cloud screen cut clutter `2.2–3.25×` |

## Quick Start

```bash
# 1. Build (auto-detects CUDA & HDF5; prebuilt HITRAN2020 LUTs are bundled in cache/)
make                                  # pass ARCH=-arch=sm_89 / sm_90 / sm_120 for RTX 40/50/H100

# 2. Verify build & FP64_OPS = 0 across all 3 binaries
bash verify_repro.sh

# 3. Run on any NASA EMIT granule ID, timestamp, URL, or local .nc file
export EARTHDATA_TOKEN=<your_token>   # skip if passing a local .nc file
./bin/emit-v3-gpu --granule 20230608T162322 --geotiff-prefix out/ch4 --plumes-geojson out/plumes.geojson
```

Exports **6 North-Up EPSG:4326 GeoTIFFs** (`D0/D1/D2/IMAP/UNCERT/SENS`), **RFC-7946 QGIS-ready GeoJSON (`--plumes-geojson`)**, and `.plumeout` cubes.

## Documentation & Reproducibility
- **Technical Validation & Exact DAAC Granules:** [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md)
- **Full Commands, Visual Gallery & Architecture Notes:** [`docs/USAGE_AND_GALLERY.md`](docs/USAGE_AND_GALLERY.md)
- **Machine-Readable Benchmarks:** [`benchmarks/plume_benchmarks.json`](benchmarks/plume_benchmarks.json) | [`benchmarks/plume_benchmarks.csv`](benchmarks/plume_benchmarks.csv)
- **Container:** [`Dockerfile`](Dockerfile)
