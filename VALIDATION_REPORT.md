# `plume-gpu` — Technical Validation & Benchmark Report

> **Status:** Experimental open-source GPU acceleration prototype — not operationally certified. Machine-readable metrics are stored in [`benchmarks/plume_benchmarks.json`](benchmarks/plume_benchmarks.json) and [`benchmarks/plume_benchmarks.csv`](benchmarks/plume_benchmarks.csv).

---

## 1. Hardware, Compiler & Audit Specifications

| Component | Specification |
|---|---|
| **GPU** | NVIDIA GeForce RTX 2070 (`8192 MiB`, Turing `sm_75`) |
| **Driver / CUDA** | Driver `616.92`, CUDA `11.8.89` (`nvcc -O3 -arch=sm_75 -std=c++17`) — portable `Makefile` + `Dockerfile` support `sm_75..sm_120` |
| **FP64 SASS Audit** | **`FP64_OPS = 0`** across all 3 binaries (`emit-v3-gpu`, `emit-imap-doas-gpu`, `s2-mbmp-gpu`) via Dekker–Knuth `df64` |
| **Memory Safety** | `compute-sanitizer --tool memcheck`: **`0 errors`** |
| **Geospatial Alignment** | **`0.00`-pixel shift** vs. official NASA `EMIT_L2B_CH4ENH_003` (`PixelIsArea` native GLT North-Up EPSG:4326 GeoTIFFs) |
| **Raw Disk Footprint** | **`0.00 GB`** (zero-disk HTTP-Range HDF5 VFD streaming directly from NASA Earthdata Cloud / AWS S3) |

---

## 2. Full-Scene Parity Against Official NASA DAAC Granules

| Scene & NASA DAAC Granule IDs | Valid Px | GPU Compute Time | Parity vs. Official NASA `EMIT_L2B_CH4ENH_003` | Verified NASA Plumes & Scientific Findings |
|---|---:|---:|---|---|
| **Permian Basin, TX (Clear)**<br>`EMIT_L1B_RAD_002_20230608T162322` vs<br>`EMIT_L2B_CH4ENH_003_20230608T162322` | `2,130,000` | **`3.77 s`** | **`D0 r = 0.9627`**, **`D1 r = 0.9746`**, **`D2 r = 0.9649`**, **`IMAP r = 0.9548`** | **`7 / 7` (`100%`)** verified plumes (`r = 0.866`), live 940 nm `PWV = 2.20 cm` |
| **Turkmenistan Caspian Coast (Blind)**<br>`EMIT_L1B_RAD_002_20220815T042838` vs<br>`EMIT_L2B_CH4ENH_003_20220815T042838` | `1,150,000` | **`8.26 s`** | Plume **`r = 0.955`** (up to `0.982`), live `PWV = 3.49 cm` | **`17 / 17` (`100%`)** verified plumes; narrow-column pooling (`<350→450 px`) cut southern shoreline noise **`6.3×` lower than NASA** (`MAD 139` vs `874 ppm·m`) |
| **Cloudy Permian Basin (`59.3%` Clouds) — No Mask**<br>`EMIT_L1B_RAD_002_20230616T211419` vs<br>`EMIT_L2B_CH4ENH_003_20230616T211419` | `1,557,463` | **`3.80 s`** | `D0 r = 0.9467`, `D1 r = 0.9626`, `D1 MAD = 351.7 ppm·m` | `6 / 6` plumes, `13,533` spikes on unmasked clouds, `77` raw candidates |
| **Cloudy Permian — `--spectf-mask` (`SWIR-CH4` Default)** | `1,500,993` | **`3.89 s`** | **`D0 r = 0.9578`**, **`D1 r = 0.9664`**, `D1 MAD = 354.0` *(NASA `373.9`)* | **`6 / 6` (`100%`)** plumes recovered + opaque/cirrus/water masked (`88.4K` px) + automatic `[CLEAR]` / `[THIN-CLOUD]` plume QC badges |
| **Cloudy Permian — `--spectf-mask --spectf-strict`** | `646,324` | **`3.76 s`** | `D1 r = 0.7883`, **`D1 MAD = 290.0 ppm·m`** (`-17%` quieter!) | **`0` cloud spikes** (`13,533` eliminated), `5` candidates; masks the 3 plumes shining through thin clouds |

---

## 3. Compute vs. I/O Breakdown
- **GPU Compute (`emit-v3-gpu`):** **`3.77–3.89 s`** for a standard `1,280 × 1,242 × 212` scene (`df64` 2-pass covariance + parallel Householder+QL eigensolver + `D0/D1/D2/UNCERT/SENS` + non-linear IMAP-DOAS + `CO₂`).
- **Combined Cloud + Methane GPU Compute:** **`7.05 s` (`spectf-gpu --mode spectf`) + `3.89 s` (`plume-gpu`) = `~10.9 s` GPU** (vs. `~3.6 hours` on CPU).
- **Network I/O (separate):** `~90–100 s` over a ~20 MB/s home connection streaming a `1.77 GB` remote NASA granule (`0.00 GB` local disk); co-located in AWS `us-west-2` or local NVMe, end-to-end wall time approaches ~11–14 seconds.

## 4. Drop-In Geospatial Outputs
- **6 North-Up EPSG:4326 Float32 GeoTIFFs (`--geotiff-prefix`):** `_ch4enh.tif`, `_ch4d1.tif`, `_ch4d2.tif`, `_ch4imap.tif`, `_ch4uncert.tif`, `_ch4sens.tif` (`-9999` nodata, exact NASA GLT grid).
- **RFC-7946 QGIS-Ready GeoJSON (`--plumes-geojson`):** `Point` features with `[lon_orig, lat_orig]`, `peak_imap_ppmm`, `q_kghr ± q_sigma_kghr`, `wind_align`, `swir_flare_60m`, `spectf_cloud_prob`, and `qc_status`.
- **Compact `.plumeout` binary & `_plumes.json`** for downstream attribution (`attribute_plumes.py`).
