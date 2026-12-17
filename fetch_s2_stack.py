#!/usr/bin/env python3
"""
fetch_s2_stack.py — Zero-Login AWS STAC HTTP-Range COG Streamer for
Sentinel-2 L2A (20m SWIR B11/B12 + SCL) + ESA WorldCover 10m + Copernicus 30m DEM.

Streams ONLY the tight ROI around a target site (e.g., 10 km x 10 km = 512x512 px)
from AWS Element84 Earth Search STAC (zero login, zero GDAL/rasterio, zero full-tile
downloads!) and packs a co-registered binary `.s2stack` for `bin/s2-mbmp-gpu`.
"""
import argparse
import math
import os
import struct
import zlib
import numpy as np
import requests
from fetch_surface_context import RemoteCOG, cop30_tile_url, wc10_tile_url

S2STACK_MAGIC = 0x53325354  # "S2ST"


def wgs84_to_utm(lat_deg, lon_deg, zone=None):
    """Exact WGS84 (lat, lon) -> UTM (easting, northing, zone) to < 1 mm."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    if zone is None:
        zone = int(math.floor((lon_deg + 180.0) / 6.0)) + 1
    lon0 = math.radians((zone - 1) * 6.0 - 180.0 + 3.0)
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    N = a / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
    T = math.tan(lat) ** 2
    C = ep2 * math.cos(lat) ** 2
    A = math.cos(lat) * (lon - lon0)
    M = a * (
        (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0) * lat
        - (3.0 * e2 / 8.0 + 3.0 * e2**2 / 32.0 + 45.0 * e2**3 / 1024.0) * math.sin(2.0 * lat)
        + (15.0 * e2**2 / 256.0 + 45.0 * e2**3 / 1024.0) * math.sin(4.0 * lat)
        - (35.0 * e2**3 / 3072.0) * math.sin(6.0 * lat)
    )
    k0 = 0.9996
    easting = 500000.0 + k0 * N * (
        A + (1.0 - T + C) * A**3 / 6.0
        + (5.0 - 18.0 * T + T**2 + 72.0 * C - 58.0 * ep2) * A**5 / 120.0
    )
    northing = k0 * (
        M + N * math.tan(lat) * (
            A**2 / 2.0 + (5.0 - T + 9.0 * C + 4.0 * C**2) * A**4 / 24.0
            + (61.0 - 58.0 * T + T**2 + 600.0 * C - 330.0 * ep2) * A**6 / 720.0
        )
    )
    if lat_deg < 0.0:
        northing += 10000000.0
    return easting, northing, zone


def utm_to_wgs84(easting, northing, zone, south=False):
    """Vectorized UTM (easting, northing) -> WGS84 (lat, lon) in degrees."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996
    x = easting - 500000.0
    y = northing - (10000000.0 if south else 0.0)
    M = y / k0
    mu = M / (a * (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0))
    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0) * np.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * np.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * np.sin(6.0 * mu)
    )
    sp = np.sin(phi1); cp = np.cos(phi1); tp = np.tan(phi1)
    N1 = a / np.sqrt(1.0 - e2 * sp**2)
    R1 = a * (1.0 - e2) / ((1.0 - e2 * sp**2) ** 1.5)
    D = x / (N1 * k0)
    T1 = tp**2; C1 = ep2 * cp**2
    lat = phi1 - (N1 * tp / R1) * (
        D**2 / 2.0 - (5.0 + 3.0 * T1 + 10.0 * C1 - 4.0 * C1**2 - 9.0 * ep2) * D**4 / 24.0
    )
    lon0 = math.radians((zone - 1) * 6.0 - 180.0 + 3.0)
    lon = lon0 + (D - (1.0 + 2.0 * T1 + C1) * D**3 / 6.0) / cp
    return np.rad2deg(lat), np.rad2deg(lon)


def read_utm_cog_window(url, e0, n0, W, H, pix_m=20.0):
    """Stream exact UTM window [e0..e0+W*pix_m, n0-H*pix_m..n0] from a Sentinel-2 COG via HTTP Range."""
    cog = RemoteCOG(url)
    # In Sentinel-2 UTM COGs: x0 = upper-left easting, y0 = upper-left northing, dx = +20, dy = +20
    c0 = int(round((e0 - cog.x0) / cog.dx))
    r0 = int(round((cog.y0 - n0) / cog.dy))
    c1 = c0 + W
    r1 = r0 + H
    if c0 < 0 or r0 < 0 or c1 > cog.width or r1 > cog.height:
        return None
    out = np.zeros((H, W), dtype=cog._dtype())
    tx0, tx1 = c0 // cog.tile_w, (c1 - 1) // cog.tile_w
    ty0, ty1 = r0 // cog.tile_h, (r1 - 1) // cog.tile_h
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            tile = cog.read_tile(tx, ty)
            tr0, tc0 = ty * cog.tile_h, tx * cog.tile_w
            ir0, ir1 = max(r0, tr0), min(r1, tr0 + cog.tile_h)
            ic0, ic1 = max(c0, tc0), min(c1, tc0 + cog.tile_w)
            out[ir0 - r0:ir1 - r0, ic0 - c0:ic1 - c0] = tile[ir0 - tr0:ir1 - tr0, ic0 - tc0:ic1 - tc0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True, help="Target center latitude [deg]")
    ap.add_argument("--lon", type=float, required=True, help="Target center longitude [deg]")
    ap.add_argument("--start", default="2024-06-01", help="Start date YYYY-MM-DD")
    ap.add_argument("--end",   default="2024-10-01", help="End date YYYY-MM-DD")
    ap.add_argument("--size",  type=int, default=384, help="ROI width/height in 20m pixels (384 = 7.68 km)")
    ap.add_argument("--dates", type=int, default=6, help="Number of clear dates to stack")
    ap.add_argument("--out",   required=True, help="Output .s2stack binary path")
    args = ap.parse_args()

    # 1. Query AWS Element84 Earth Search STAC (ZERO LOGIN!)
    stac_url = "https://earth-search.aws.element84.com/v1/search"
    eps = 0.04
    body = {
        "collections": ["sentinel-2-l2a"],
        "bbox": [args.lon - eps, args.lat - eps, args.lon + eps, args.lat + eps],
        "datetime": f"{args.start}T00:00:00Z/{args.end}T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": 12}},
        "limit": 30,
    }
    r = requests.post(stac_url, json=body, timeout=20)
    r.raise_for_status()
    feats = r.json().get("features", [])
    if not feats:
        raise RuntimeError("No cloud-free Sentinel-2 L2A scenes found!")

    # Pick the MGRS tile with the most scenes so all dates share exact UTM projection!
    by_tile = {}
    for f in feats:
        p = f["properties"]
        tid = p.get("mgrs:utm_zone", 0)
        tile_key = f"{tid}{p.get('mgrs:latitude_band','')}{p.get('mgrs:grid_square','')}"
        by_tile.setdefault(tile_key, []).append(f)
    best_tile, tile_feats = max(by_tile.items(), key=lambda kv: len(kv[1]))
    tile_feats.sort(key=lambda f: f["properties"]["datetime"], reverse=True)
    # Deduplicate by date
    seen_d = set(); sel = []
    for f in tile_feats:
        dstr = f["properties"]["datetime"][:10]
        if dstr in seen_d: continue
        seen_d.add(dstr); sel.append(f)
        if len(sel) >= args.dates: break

    zone = int(sel[0]["properties"]["mgrs:utm_zone"])
    e_c, n_c, _ = wgs84_to_utm(args.lat, args.lon, zone=zone)
    S = args.size
    e0 = math.floor((e_c - 0.5 * S * 20.0) / 20.0) * 20.0
    n0 = math.ceil((n_c + 0.5 * S * 20.0) / 20.0) * 20.0
    print(f"[S2-STAC] Tile {best_tile} (UTM {zone}N): streaming {len(sel)} dates x {S}x{S} px (20m, {S*0.02:.2f} km box)")

    b11_list, b12_list, scl_list, sza_list, dates_out = [], [], [], [], []
    for f in sel:
        p = f["properties"]; a = f["assets"]
        dstr = p["datetime"][:10]
        b11 = read_utm_cog_window(a["swir16"]["href"], e0, n0, S, S)
        b12 = read_utm_cog_window(a["swir22"]["href"], e0, n0, S, S)
        scl = read_utm_cog_window(a["scl"]["href"],    e0, n0, S, S)
        if b11 is None or b12 is None or scl is None:
            print(f"  Skipping {dstr} (ROI outside tile edge)")
            continue
        # Sentinel-2 L2A PB>=04.00 adds +1000 BOA offset; check processing baseline or use standard offset
        pb = float(p.get("s2:processing_baseline", "05.00"))
        off = 1000.0 if pb >= 4.0 else 0.0
        r11 = np.clip((b11.astype(np.float32) - off) * 1e-4, 0.0, 2.0)
        r12 = np.clip((b12.astype(np.float32) - off) * 1e-4, 0.0, 2.0)
        sza = float(p.get("s2:mean_solar_zenith", 35.0))
        cloud_frac = float(np.mean(np.isin(scl, [3, 8, 9, 10]))) * 100.0
        print(f"  {dstr} | SZA={sza:4.1f} deg | ROI cloud={cloud_frac:4.1f}% | B11 med={np.median(r11):.3f} B12 med={np.median(r12):.3f}")
        if cloud_frac > 15.0:
            continue
        b11_list.append(r11); b12_list.append(r12); scl_list.append(scl.astype(np.uint8))
        sza_list.append(sza); dates_out.append(dstr)

    K = len(b11_list)
    if K < 2:
        raise RuntimeError(f"Only {K} clear dates after ROI cloud check!")

    # 2. Compute WGS84 lat/lon for every 20m pixel & stream ESA WorldCover 10m + Copernicus 30m DEM!
    ee = e0 + (np.arange(S, dtype=np.float64) + 0.5) * 20.0
    nn = n0 - (np.arange(S, dtype=np.float64) + 0.5) * 20.0
    EE, NN = np.meshgrid(ee, nn)
    LAT, LON = utm_to_wgs84(EE, NN, zone, south=(args.lat < 0.0))
    lat_min, lat_max = float(LAT.min()), float(LAT.max())
    lon_min, lon_max = float(LON.min()), float(LON.max())

    lat0_i, lon0_i = int(math.floor(lat_min)), int(math.floor(lon_min))
    print(f"[S2-SURF] Streaming Copernicus 30m DEM + ESA WorldCover 10m for [{lat_min:.3f}..{lat_max:.3f}, {lon_min:.3f}..{lon_max:.3f}]")
    cog_dem = RemoteCOG(cop30_tile_url(lat0_i, lon0_i))
    dem, lats_d, lons_d = cog_dem.read_bbox(lat_min - 0.01, lat_max + 0.01, lon_min - 0.01, lon_max + 0.01, step=1)
    dy_m = max(1.0, abs(lats_d[1] - lats_d[0]) * 111320.0)
    dx_m = max(1.0, abs(lons_d[1] - lons_d[0]) * 111320.0 * math.cos(math.radians(args.lat)))
    gy, gx = np.gradient(dem.astype(np.float32), dy_m, dx_m)
    slope_d = np.rad2deg(np.arctan(np.hypot(gx, gy))).astype(np.float32)

    # Sample DEM slope onto 20m Sentinel-2 grid
    iy_d = np.clip(np.round((lats_d[0] - LAT) / abs(lats_d[1] - lats_d[0])).astype(np.int32), 0, dem.shape[0] - 1)
    ix_d = np.clip(np.round((LON - lons_d[0]) / abs(lons_d[1] - lons_d[0])).astype(np.int32), 0, dem.shape[1] - 1)
    slope_20m = slope_d[iy_d, ix_d].astype(np.float32)

    cog_wc = RemoteCOG(wc10_tile_url(lat0_i, lon0_i))
    wc, lats_w, lons_w = cog_wc.read_bbox(lat_min - 0.01, lat_max + 0.01, lon_min - 0.01, lon_max + 0.01, step=1)
    iy_w = np.clip(np.round((lats_w[0] - LAT) / abs(lats_w[1] - lats_w[0])).astype(np.int32), 0, wc.shape[0] - 1)
    ix_w = np.clip(np.round((LON - lons_w[0]) / abs(lons_w[1] - lons_w[0])).astype(np.int32), 0, wc.shape[1] - 1)
    wc_20m = wc[iy_w, ix_w].astype(np.uint8)
    uniq, cnt = np.unique(wc_20m, return_counts=True)
    cnames = {10:"Tree", 20:"Shrub", 30:"Grass", 40:"Crop", 50:"Built-up/Roofs", 60:"Bare", 70:"Snow", 80:"Water", 90:"Wetland"}
    print("[S2-SURF] WorldCover 10m classes:", ", ".join(f"{cnames.get(int(u),u)}={100*c/wc_20m.size:.1f}%" for u, c in zip(uniq, cnt) if c/wc_20m.size > 0.005))

    # 3. Save compact binary .s2stack for bin/s2-mbmp-gpu!
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(struct.pack("<8I", S2STACK_MAGIC, 1, K, S, S, zone, 0, 0))
        np.array(sza_list, dtype=np.float32).tofile(f)
        LAT.astype(np.float32).tofile(f)
        LON.astype(np.float32).tofile(f)
        wc_20m.tofile(f)
        slope_20m.tofile(f)
        np.stack(b11_list, axis=0).astype(np.float32).tofile(f)
        np.stack(b12_list, axis=0).astype(np.float32).tofile(f)
        np.stack(scl_list, axis=0).astype(np.uint8).tofile(f)
    print(f"[S2-OUT] Wrote {args.out}: {K} dates ({', '.join(dates_out)}) x {S}x{S} px ({os.path.getsize(args.out)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
