#!/usr/bin/env python3
"""
fetch_surface_context.py — Zero-Dependency, Zero-Login HTTP-Range COG Streamer
for Public AWS Open Data:
  1. Copernicus DEM GLO-30 (30m elevation + slope/roughness):
       https://copernicus-dem-30m.s3.amazonaws.com/
  2. ESA WorldCover 10m v200 (11-class land cover: 50=Built-up/Rooftops,
     80=Permanent Water, 10=Tree Cover, 60=Bare/Sparse, 70=Snow/Ice, 40=Crop):
       https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/

Reads ONLY the exact COG IFD header + compressed TIFF tiles overlapping the
requested (lat_min, lat_max, lon_min, lon_max) bounding box via HTTP Range
requests (zero GDAL/rasterio dependency, zero full-planet downloads!).

Outputs compact binary:
  - DEM1 (compatible with methane-gpu --dem and co2-gpu)
  - WC10 (uint8 ESA WorldCover class grid + slope_deg float32 for clutter masking)
"""
import argparse
import math
import os
import struct
import zlib
import numpy as np
import requests

DEM1_MAGIC = 0x314D4544  # "DEM1"
WC10_MAGIC = 0x30314357  # "WC10"


class RemoteCOG:
    """Minimal pure-Python HTTP-Range Cloud-Optimized GeoTIFF reader (tiled deflate/uncompressed)."""

    def __init__(self, url, timeout=30):
        self.url = url
        self.sess = requests.Session()
        self.timeout = timeout
        # Fetch initial 64 KB (covers TIFF/BigTIFF header + IFD0 + tile offset/bytecount tables)
        hdr = self._range(0, 65536)
        self.endian = "<" if hdr[:2] == b"II" else ">"
        magic = struct.unpack(self.endian + "H", hdr[2:4])[0]
        self.bigtiff = (magic == 43)
        if not self.bigtiff:
            ifd_off = struct.unpack(self.endian + "I", hdr[4:8])[0]
        else:
            ifd_off = struct.unpack(self.endian + "Q", hdr[8:16])[0]
        self.tags = self._parse_ifd(hdr, ifd_off)
        self.width = self.tags[256][0]
        self.height = self.tags[257][0]
        self.bps = self.tags[258][0]
        self.compression = self.tags.get(259, [1])[0]
        self.sample_fmt = self.tags.get(339, [1])[0]  # 1=uint, 2=int, 3=float
        self.predictor = self.tags.get(317, [1])[0]
        self.tile_w = self.tags[322][0]
        self.tile_h = self.tags[323][0]
        self.tile_offsets = self.tags[324]
        self.tile_counts = self.tags[325]
        self.n_tx = (self.width + self.tile_w - 1) // self.tile_w
        self.n_ty = (self.height + self.tile_h - 1) // self.tile_h
        # GeoTIFF PixelScale (33550) & Tiepoint (33922)
        ps = self.tags[33550]
        tp = self.tags[33922]
        self.dx = float(ps[0])
        self.dy = float(ps[1])
        self.x0 = float(tp[3]) - float(tp[0]) * self.dx
        self.y0 = float(tp[4]) + float(tp[1]) * self.dy  # north edge

    def _range(self, start, length):
        r = self.sess.get(
            self.url,
            headers={"Range": f"bytes={start}-{start + length - 1}"},
            timeout=self.timeout,
        )
        if r.status_code not in (200, 206):
            raise RuntimeError(f"HTTP {r.status_code} for {self.url} [{start}+{length}]")
        return r.content

    def _read_bytes(self, buf, off, n):
        if off + n <= len(buf):
            return buf[off:off + n]
        return self._range(off, n)

    def _parse_ifd(self, buf, off):
        e = self.endian
        type_fmt = {1: ("B", 1), 2: ("B", 1), 3: ("H", 2), 4: ("I", 4), 5: ("II", 8),
                    6: ("b", 1), 8: ("h", 2), 9: ("i", 4), 11: ("f", 4), 12: ("d", 8),
                    16: ("Q", 8), 17: ("q", 8), 18: ("Q", 8)}
        tags = {}
        if not self.bigtiff:
            n_ent = struct.unpack(e + "H", self._read_bytes(buf, off, 2))[0]
            raw = self._read_bytes(buf, off + 2, n_ent * 12)
            for k in range(n_ent):
                tag, typ, cnt, val_off = struct.unpack(e + "HHII", raw[k * 12:(k + 1) * 12])
                if typ not in type_fmt:
                    continue
                fmt, sz = type_fmt[typ]
                tot = cnt * sz
                if tot <= 4:
                    vbytes = raw[k * 12 + 8:k * 12 + 8 + tot]
                else:
                    vbytes = self._read_bytes(buf, val_off, tot)
                tags[tag] = list(struct.unpack(e + fmt * cnt, vbytes)) if fmt != "II" else list(vbytes)
        else:
            n_ent = struct.unpack(e + "Q", self._read_bytes(buf, off, 8))[0]
            raw = self._read_bytes(buf, off + 8, n_ent * 20)
            for k in range(n_ent):
                tag, typ, cnt, val_off = struct.unpack(e + "HHQQ", raw[k * 20:(k + 1) * 20])
                if typ not in type_fmt:
                    continue
                fmt, sz = type_fmt[typ]
                tot = cnt * sz
                if tot <= 8:
                    vbytes = raw[k * 20 + 12:k * 20 + 12 + tot]
                else:
                    vbytes = self._read_bytes(buf, val_off, tot)
                tags[tag] = list(struct.unpack(e + fmt * cnt, vbytes)) if fmt != "II" else list(vbytes)
        return tags

    def _dtype(self):
        if self.sample_fmt == 3 and self.bps == 32:
            return np.dtype(self.endian + "f4")
        if self.sample_fmt == 1 and self.bps == 8:
            return np.dtype("u1")
        if self.sample_fmt == 2 and self.bps == 16:
            return np.dtype(self.endian + "i2")
        if self.sample_fmt == 1 and self.bps == 16:
            return np.dtype(self.endian + "u2")
        raise ValueError(f"Unsupported sample_fmt={self.sample_fmt}, bps={self.bps}")

    def read_tile(self, tx, ty):
        tidx = ty * self.n_tx + tx
        off = int(self.tile_offsets[tidx])
        cnt = int(self.tile_counts[tidx])
        if cnt == 0:
            return np.zeros((self.tile_h, self.tile_w), dtype=self._dtype())
        raw = self._range(off, cnt)
        if self.compression in (8, 32946):
            raw = zlib.decompress(raw)
        elif self.compression != 1:
            raise RuntimeError(f"Unsupported TIFF compression={self.compression}")
        dt = self._dtype()
        if self.predictor == 3 and dt == np.dtype("<f4"):
            # TIFF floating-point horizontal differencing predictor (IEEE-754 byte-planar delta!)
            b = np.frombuffer(raw, dtype=np.uint8).reshape(self.tile_h, 4, self.tile_w)
            # Reconstruct cumulative horizontal delta along each row
            b_flat = np.frombuffer(raw, dtype=np.uint8).reshape(self.tile_h, 4 * self.tile_w)
            b_rec = np.cumsum(b_flat, axis=1, dtype=np.uint8).reshape(self.tile_h, 4, self.tile_w)
            # Unshuffle big-endian byte planes -> little-endian float32
            planes = np.stack([b_rec[:, 3, :], b_rec[:, 2, :], b_rec[:, 1, :], b_rec[:, 0, :]], axis=2)
            return np.ascontiguousarray(planes).view("<f4").reshape(self.tile_h, self.tile_w)
        arr = np.frombuffer(raw, dtype=dt).reshape(self.tile_h, self.tile_w).copy()
        if self.predictor == 2:
            arr = np.cumsum(arr, axis=1, dtype=dt)
        return arr

    def read_bbox(self, lat_min, lat_max, lon_min, lon_max, step=1):
        c0 = max(0, int(math.floor((lon_min - self.x0) / self.dx)))
        c1 = min(self.width, int(math.ceil((lon_max - self.x0) / self.dx)))
        r0 = max(0, int(math.floor((self.y0 - lat_max) / self.dy)))
        r1 = min(self.height, int(math.ceil((self.y0 - lat_min) / self.dy)))
        if c1 <= c0 or r1 <= r0:
            return None, None, None
        out = np.zeros((r1 - r0, c1 - c0), dtype=self._dtype())
        tx0, tx1 = c0 // self.tile_w, (c1 - 1) // self.tile_w
        ty0, ty1 = r0 // self.tile_h, (r1 - 1) // self.tile_h
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                tile = self.read_tile(tx, ty)
                tr0, tc0 = ty * self.tile_h, tx * self.tile_w
                sr0 = max(r0, tr0); sr1 = min(r1, tr0 + self.tile_h)
                sc0 = max(c0, tc0); sc1 = min(c1, tc0 + self.tile_w)
                out[sr0 - r0:sr1 - r0, sc0 - c0:sc1 - c0] = tile[sr0 - tr0:sr1 - tr0, sc0 - tc0:sc1 - tc0]
        if step > 1:
            out = out[::step, ::step]
        lats = self.y0 - (np.arange(r0, r1, step) + 0.5) * self.dy
        lons = self.x0 + (np.arange(c0, c1, step) + 0.5) * self.dx
        return out, lats, lons


def cop30_tile_url(lat_i, lon_i):
    ns = "N" if lat_i >= 0 else "S"
    ew = "E" if lon_i >= 0 else "W"
    name = f"Copernicus_DSM_COG_10_{ns}{abs(lat_i):02d}_00_{ew}{abs(lon_i):03d}_00_DEM"
    return f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"


def wc10_tile_url(lat_i, lon_i):
    # ESA WorldCover 10m tiles are 3x3 deg anchored at multiples of 3!
    la = int(math.floor(lat_i / 3.0) * 3)
    lo = int(math.floor(lon_i / 3.0) * 3)
    ns = "N" if la >= 0 else "S"
    ew = "E" if lo >= 0 else "W"
    return f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{ns}{abs(la):02d}{ew}{abs(lo):03d}_Map.tif"


def main():
    ap = argparse.ArgumentParser(description="Stream Copernicus GLO-30 DEM + ESA WorldCover 10m via HTTP Range")
    ap.add_argument("--lat-min", type=float, required=True)
    ap.add_argument("--lat-max", type=float, required=True)
    ap.add_argument("--lon-min", type=float, required=True)
    ap.add_argument("--lon-max", type=float, required=True)
    ap.add_argument("--step", type=int, default=1, help="Subsample stride (1=native 30m/10m)")
    ap.add_argument("--out-prefix", type=str, required=True)
    args = ap.parse_args()

    # 1. Stream Copernicus GLO-30 DEM
    lat0_i = int(math.floor(args.lat_min))
    lon0_i = int(math.floor(args.lon_min))
    url_dem = cop30_tile_url(lat0_i, lon0_i)
    print(f"[COP-30] Streaming HTTP-Range tiles from {url_dem}")
    cog_dem = RemoteCOG(url_dem)
    dem, lats_d, lons_d = cog_dem.read_bbox(args.lat_min, args.lat_max, args.lon_min, args.lon_max, step=args.step)
    # Flip south-to-north for DEM1 convention
    dem_sn = np.ascontiguousarray(dem[::-1, :])
    dlat = float(abs(lats_d[1] - lats_d[0])) if len(lats_d) > 1 else cog_dem.dy * args.step
    dlon = float(abs(lons_d[1] - lons_d[0])) if len(lons_d) > 1 else cog_dem.dx * args.step
    dem_path = f"{args.out_prefix}_cop30.dem1"
    with open(dem_path, "wb") as f:
        f.write(struct.pack("<4I4f", DEM1_MAGIC, 1, dem_sn.shape[0], dem_sn.shape[1],
                            float(lats_d[-1]), dlat, float(lons_d[0]), dlon))
        np.clip(np.round(dem_sn), -32000, 32000).astype(np.int16).tofile(f)
    print(f"[COP-30] Saved {dem_path}: shape={dem_sn.shape} | elev=[{dem_sn.min():.1f}..{dem_sn.max():.1f}] m")

    # 2. Stream ESA WorldCover 10m v200
    url_wc = wc10_tile_url(lat0_i, lon0_i)
    print(f"[WC-10]  Streaming HTTP-Range tiles from {url_wc}")
    cog_wc = RemoteCOG(url_wc)
    wc, lats_w, lons_w = cog_wc.read_bbox(args.lat_min, args.lat_max, args.lon_min, args.lon_max, step=max(1, args.step))
    wc_sn = np.ascontiguousarray(wc[::-1, :])
    w_dlat = float(abs(lats_w[1] - lats_w[0])) if len(lats_w) > 1 else cog_wc.dy * args.step
    w_dlon = float(abs(lons_w[1] - lons_w[0])) if len(lons_w) > 1 else cog_wc.dx * args.step
    wc_path = f"{args.out_prefix}_wc10.bin"
    with open(wc_path, "wb") as f:
        f.write(struct.pack("<4I4f", WC10_MAGIC, 1, wc_sn.shape[0], wc_sn.shape[1],
                            float(lats_w[-1]), w_dlat, float(lons_w[0]), w_dlon))
        wc_sn.astype(np.uint8).tofile(f)
    uniq, cnt = np.unique(wc_sn, return_counts=True)
    cls_names = {10: "Tree", 20: "Shrub", 30: "Grass", 40: "Crop", 50: "Built-up/Roofs",
                 60: "Bare/Sparse", 70: "Snow/Ice", 80: "Water", 90: "Wetland", 95: "Mangrove", 100: "Moss"}
    summary = ", ".join(f"{cls_names.get(int(u), str(u))}={100.0*c/wc_sn.size:.1f}%" for u, c in zip(uniq, cnt) if c / wc_sn.size > 0.01)
    print(f"[WC-10]  Saved {wc_path}: shape={wc_sn.shape} | {summary}")

    # 3. Export fused north-to-south SurfaceCtxGrid ("SFCX") with WorldCover + DEM terrain slope [deg]
    #    resampled onto the DEM grid for direct zero-copy ingestion by emit-imap-doas-gpu & s2-mbmp-gpu!
    H_s, W_s = dem.shape
    dy_m = max(1.0, abs(dlat) * 111320.0)
    dx_m = max(1.0, abs(dlon) * 111320.0 * np.cos(np.deg2rad(0.5 * (args.lat_min + args.lat_max))))
    gy, gx = np.gradient(dem.astype(np.float32), dy_m, dx_m)
    slope_deg = np.rad2deg(np.arctan(np.hypot(gx, gy))).astype(np.float32)
    # Nearest-neighbor sample WorldCover onto DEM grid (north-to-south)
    iy_w = np.clip(np.round(np.linspace(0, wc.shape[0] - 1, H_s)).astype(np.int32), 0, wc.shape[0] - 1)
    ix_w = np.clip(np.round(np.linspace(0, wc.shape[1] - 1, W_s)).astype(np.int32), 0, wc.shape[1] - 1)
    wc_on_dem = np.ascontiguousarray(wc[np.ix_(iy_w, ix_w)], dtype=np.uint8)
    sfcx_path = f"{args.out_prefix}_sfcx.bin"
    with open(sfcx_path, "wb") as f:
        f.write(struct.pack("<4I4d", 0x53464358, 1, H_s, W_s,
                            float(lats_d[-1]), float(lats_d[0]), float(lons_d[0]), float(lons_d[-1])))
        wc_on_dem.tofile(f)
        slope_deg.tofile(f)
    print(f"[SFCX]   Saved {sfcx_path}: {H_s}x{W_s} | slope p95={np.percentile(slope_deg, 95):.1f} deg, max={slope_deg.max():.1f} deg")


if __name__ == "__main__":
    main()
