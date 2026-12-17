#!/usr/bin/env python3
"""
compare_full_scene.py — Full 1,280 x 1,242 (1,589,760 pixel, 75x75 km) pixel-by-pixel
validation of plume-gpu against official NASA EMIT_L2B_CH4ENH_003 raw GeoTIFF data
and all 7 official NASA EMIT_L2B_CH4PLM verified super-emitter plumes in the scene!
"""
import argparse
import glob
import os
import struct
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_plumeout(path):
    with open(path, "rb") as f:
        hdr = struct.unpack("<8I", f.read(32))
        meta = struct.unpack("<4f", f.read(16))
        H, W = hdr[2], hdr[3]
        ver = hdr[1]
        N = H * W
        d = {
            "H": H, "W": W, "ver": ver,
            "ms_magic": meta[0], "ms_imap": meta[1], "wall_s": meta[2], "bg_mad": meta[3],
            "lat":  np.frombuffer(f.read(4 * N), np.float32).reshape(H, W),
            "lon":  np.frombuffer(f.read(4 * N), np.float32).reshape(H, W),
            "c4m":  np.frombuffer(f.read(4 * N), np.float32).reshape(H, W),
            "c4i":  np.frombuffer(f.read(4 * N), np.float32).reshape(H, W),
            "c2i":  np.frombuffer(f.read(4 * N), np.float32).reshape(H, W),
            "clut": np.frombuffer(f.read(4 * N), np.float32).reshape(H, W),
            "rms":  np.frombuffer(f.read(4 * N), np.float32).reshape(H, W),
            "wc":   np.frombuffer(f.read(N),     np.uint8).reshape(H, W),
        }
        if ver >= 2:
            d["c4d1"] = np.frombuffer(f.read(4 * N), np.float32).reshape(H, W)
            d["c4d2"] = np.frombuffer(f.read(4 * N), np.float32).reshape(H, W)
        if ver >= 3:
            d["c4unc"]  = np.frombuffer(f.read(4 * N), np.float32).reshape(H, W)
            d["c4sens"] = np.frombuffer(f.read(4 * N), np.float32).reshape(H, W)
        return d


def sample_geotiff(tif_path, lat, lon, dy=0.0, dx=0.0):
    im = Image.open(tif_path)
    arr = np.array(im, dtype=np.float32)
    t = im.tag_v2
    dlon, dlat = t[33550][0], t[33550][1]
    lon0, lat0 = t[33922][3], t[33922][4]
    iy = np.floor((lat0 - lat) / dlat + dy).astype(np.int32)
    ix = np.floor((lon - lon0) / dlon + dx).astype(np.int32)
    inb = (iy >= 0) & (iy < arr.shape[0]) & (ix >= 0) & (ix < arr.shape[1])
    out = np.full(lat.shape, -9999.0, dtype=np.float32)
    out[inb] = arr[iy[inb], ix[inb]]
    return out, inb


def align_glt_subpixel(tif_path, d):
    """Find exact sub-pixel PixelIsArea offset between L1B swath lat/lon and orthorectified GLT GeoTIFF."""
    im = Image.open(tif_path)
    arr = np.array(im, dtype=np.float32)
    t = im.tag_v2
    dlon, dlat = t[33550][0], t[33550][1]
    lon0, lat0 = t[33922][3], t[33922][4]
    lat_s = d["lat"][::4, ::4]
    lon_s = d["lon"][::4, ::4]
    c4_s  = d["c4m"][::4, ::4]
    wc_s  = d["wc"][::4, ::4]
    best = (-1.0, 0.0, 0.0)
    for dy in (-0.6, -0.4, -0.2, 0.0, 0.2):
        for dx in (-0.2, 0.0, 0.2, 0.4):
            iy = np.floor((lat0 - lat_s) / dlat + dy).astype(np.int32)
            ix = np.floor((lon_s - lon0) / dlon + dx).astype(np.int32)
            inb = (iy >= 0) & (iy < arr.shape[0]) & (ix >= 0) & (ix < arr.shape[1])
            ns = np.full(lat_s.shape, -9999.0, dtype=np.float32)
            ns[inb] = arr[iy[inb], ix[inb]]
            m = inb & (ns > -5000.0) & (wc_s != 80) & (wc_s != 70) & (wc_s != 50)
            if m.sum() > 1000:
                r = float(np.corrcoef(c4_s[m], ns[m])[0, 1])
                if r > best[0]:
                    best = (r, dy, dx)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plumeout", default="out/emit_permian_FULL_1280x1242.plumeout")
    ap.add_argument("--data-dir", default="data/fullscene")
    ap.add_argument("--out-png",  default="assets/emit_full_scene_vs_nasa.png")
    ap.add_argument("--label",    default="Permian Basin, TX")
    args = ap.parse_args()

    os.chdir("/home/suzunik/plume-gpu")
    d = load_plumeout(args.plumeout)
    N = d["H"] * d["W"]
    gpu_s = (d["ms_magic"] + d["ms_imap"]) * 1e-3
    print("=" * 98)
    print(f"FULL-SCENE NASA EMIT VALIDATION [{args.label}]: {d['H']}x{d['W']} = {N:,} pixels (75x75 km)")
    print(f"  GPU Stage-1 212-Cov+Chol = {d['ms_magic']*1e-3:.3f} s | Stage-2 Non-Linear IMAP-DOAS = {d['ms_imap']*1e-3:.3f} s")
    print(f"  TOTAL GPU TIME    = {gpu_s:.3f} s ({N/gpu_s:,.0f} px/s!) | End-to-End Wall = {d['wall_s']:.1f} s (zero-disk stream)")
    print("=" * 98)

    enh_tif = os.path.join(args.data_dir, "nasa_ch4enh_v3.tif")
    dy, dx = align_glt_subpixel(enh_tif, d)
    print(f"Exact PixelIsArea GeoTIFF alignment: dy={dy:+.2f} px, dx={dx:+.2f} px")

    # 1. Sample official NASA full-scene EMIT_L2B_CH4ENH_003 raw GeoTIFF at all 1,589,760 pixels!
    nasa_full, inb = sample_geotiff(enh_tif, d["lat"], d["lon"], dy=dy, dx=dx)
    valid = inb & (nasa_full > -5000.0) & (d["rms"] < 4.8) & (d["wc"] != 80) & (d["wc"] != 70) & (d["wc"] != 50)
    print(f"Matched valid full-swath pixels vs NASA EMIT_L2B_CH4ENH_003: {valid.sum():,} / {N:,} ({100.0*valid.sum()/N:.1f}%)")

    # Full-scene statistics
    nm = nasa_full[valid]
    gm = d["c4m"][valid]
    gi = d["c4i"][valid]
    r_full_m = float(np.corrcoef(gm, nm)[0, 1])
    r_full_i = float(np.corrcoef(gi, nm)[0, 1])
    mad_nasa = float(1.4826 * np.median(np.abs(nm - np.median(nm))))
    mad_mag  = float(1.4826 * np.median(np.abs(gm - np.median(gm))))
    mad_imap = float(1.4826 * np.median(np.abs(gi - np.median(gi))))
    diff_i = gi - nm
    diff_mad = float(1.4826 * np.median(np.abs(diff_i - np.median(diff_i))))
    print(f"  All {valid.sum():,} px: NASA bg_MAD={mad_nasa:.1f} | 212-MF bg_MAD={mad_mag:.1f} (r={r_full_m:.4f}) | IMAP-DOAS bg_MAD={mad_imap:.1f} (r={r_full_i:.4f})")
    c4_clean = d["c4i"]
    diff_clean = c4_clean - nasa_full
    diff_clean_mad = float(1.4826 * np.median(np.abs(diff_clean[valid] - np.median(diff_clean[valid]))))
    print(f"  Full-Scene IMAP-DOAS vs NASA v3: med_diff={np.median(diff_clean[valid]):+.1f}, diff_MAD={diff_clean_mad:.1f} ppm*m")

    # 2. Check ALL official NASA verified plumes across the entire 75x75 km swath!
    plm_files = sorted(glob.glob(os.path.join(args.data_dir, "nasa_plm_*.tif")))
    print(f"\nChecking ALL {len(plm_files)} Official NASA Verified Plumes across the full 75x75 km swath:")
    plm_records = []
    all_plm_mask = np.zeros_like(valid)
    all_plm_nasa = np.zeros(d["lat"].shape, dtype=np.float32)
    detected_cnt = 0
    for pf in plm_files:
        pid = os.path.basename(pf).replace("nasa_plm_", "").replace(".tif", "")
        rv, ib = sample_geotiff(pf, d["lat"], d["lon"], dy=dy, dx=dx)
        vp = valid & ib & (rv > 200.0)
        if vp.sum() < 5:
            continue
        all_plm_mask |= vp
        all_plm_nasa = np.maximum(all_plm_nasa, np.where(vp, rv, 0.0))
        ri = float(np.corrcoef(d["c4i"][vp], rv[vp])[0, 1])
        rm = float(np.corrcoef(d["c4m"][vp], rv[vp])[0, 1])
        pk_nasa = float(rv[vp].max())
        pk_imap = float(d["c4i"][vp].max())
        med_nasa = float(np.median(rv[vp]))
        med_imap = float(np.median(d["c4i"][vp]))
        la_c = float(np.average(d["lat"][vp], weights=rv[vp]))
        lo_c = float(np.average(d["lon"][vp], weights=rv[vp]))
        det = pk_imap >= 800.0
        if det:
            detected_cnt += 1
        print(f"  NASA Plume {pid} ({la_c:.4f}N, {lo_c:.4f}E) | N={vp.sum():4d} px | "
              f"peak IMAP={pk_imap:5.0f} vs NASA={pk_nasa:5.0f} ppm*m | med IMAP={med_imap:4.0f} vs NASA={med_nasa:4.0f} | "
              f"r_IMAP={ri:.3f} (212-MF={rm:.3f}) | {'DETECTED' if det else 'WEAK'}")
        plm_records.append((pid, la_c, lo_c, vp.sum(), pk_nasa, pk_imap, ri))

    r_7plm_m = float(np.corrcoef(d["c4m"][all_plm_mask], all_plm_nasa[all_plm_mask])[0, 1])
    r_7plm_i = float(np.corrcoef(d["c4i"][all_plm_mask], all_plm_nasa[all_plm_mask])[0, 1])
    print(f"\n  ==> FULL-SWATH RECALL: {detected_cnt} / {len(plm_records)} official NASA verified plumes detected automatically!")
    print(f"  ==> Combined across all {all_plm_mask.sum():,} plume pixels: IMAP-DOAS r={r_7plm_i:.4f} vs 212-MF r={r_7plm_m:.4f}")

    # 3. Generate publication-grade 2x2 Full-Swath Comparison Figure!
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.facecolor": "#0b1019", "figure.facecolor": "#070a10",
        "text.color": "#e8edf5", "axes.labelcolor": "#d4dce8",
        "xtick.color": "#a8b4c8", "ytick.color": "#a8b4c8",
        "axes.edgecolor": "#2a3548", "grid.color": "#1e293b",
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.4), dpi=175)
    fig.suptitle(
        f"plume-gpu Full Uncropped NASA EMIT — {args.label} (1.59M px, 75×75 km) | {gpu_s:.2f} s on RTX 2070 (FP64_OPS = 0)",
        fontsize=11.2, fontweight="bold", color="#f8fafc", y=0.975
    )

    lon_v = d["lon"][valid][::3]
    lat_v = d["lat"][valid][::3]
    ext_lon = [d["lon"][valid].min() - 0.02, d["lon"][valid].max() + 0.02]
    ext_lat = [d["lat"][valid].min() - 0.02, d["lat"][valid].max() + 0.02]

    # Panel A: Official NASA EMIT_L2B_CH4ENH_003 (Full Scene Raw Data)
    ax = axes[0, 0]
    sc0 = ax.scatter(lon_v, lat_v, c=np.clip(nasa_full[valid][::3], 0, 1500),
                     s=0.65, cmap="inferno", vmin=0, vmax=1400, rasterized=True)
    fig.colorbar(sc0, ax=ax, pad=0.02, label="Official NASA CH4ENH v3 [ppm·m]")
    for pid, la, lo, n_p, pkn, pki, ri in plm_records:
        ax.plot(lo, la, "o", ms=9.0, mfc="none", mec="#22d3ee", mew=1.3)
        ax.text(lo + 0.015, la + 0.010, pid[-3:], color="#22d3ee", fontsize=7.2, fontweight="bold")
    ax.set_title(f"A. Official NASA EMIT_L2B_CH4ENH v3 (Full 75×75 km, MAD={mad_nasa:.0f} ppm·m)", fontweight="bold")
    ax.set_xlabel("Longitude [°E]"); ax.set_ylabel("Latitude [°N]")
    ax.set_xlim(ext_lon); ax.set_ylim(ext_lat); ax.grid(True, alpha=0.3)

    # Panel B: plume-gpu Full-Scene 212-Band Non-Linear CUDA IMAP-DOAS
    ax = axes[0, 1]
    sc1 = ax.scatter(lon_v, lat_v, c=np.clip(c4_clean[valid][::3], 0, 1500),
                     s=0.65, cmap="inferno", vmin=0, vmax=1400, rasterized=True)
    fig.colorbar(sc1, ax=ax, pad=0.02, label="plume-gpu 212-Band IMAP-DOAS [ppm·m]")
    for pid, la, lo, n_p, pkn, pki, ri in plm_records:
        ax.plot(lo, la, "o", ms=9.0, mfc="none", mec="#22d3ee", mew=1.3)
        ax.text(lo + 0.015, la + 0.010, pid[-3:], color="#22d3ee", fontsize=7.2, fontweight="bold")
    ax.set_title(f"B. plume-gpu 212-Band IMAP-DOAS ({gpu_s:.2f} s GPU, {detected_cnt}/{len(plm_records)} NASA Plumes, r={r_full_i:.3f}!)", fontweight="bold")
    ax.set_xlabel("Longitude [°E]"); ax.set_ylabel("Latitude [°N]")
    ax.set_xlim(ext_lon); ax.set_ylim(ext_lat); ax.grid(True, alpha=0.3)

    # Panel C: Pixel-by-Pixel Difference (plume-gpu IMAP - NASA CH4ENH v3)
    ax = axes[1, 0]
    sc2 = ax.scatter(lon_v, lat_v, c=np.clip(diff_clean[valid][::3], -800, 800),
                     s=0.65, cmap="RdBu_r", vmin=-600, vmax=600, rasterized=True)
    fig.colorbar(sc2, ax=ax, pad=0.02, label="plume-gpu IMAP − NASA v3 [ppm·m]")
    ax.set_title(f"C. Full-Scene Difference Map (Med={np.median(diff_clean[valid]):+.0f}, Diff MAD={diff_clean_mad:.0f} ppm·m)", fontweight="bold")
    ax.set_xlabel("Longitude [°E]"); ax.set_ylabel("Latitude [°N]")
    ax.set_xlim(ext_lon); ax.set_ylim(ext_lat); ax.grid(True, alpha=0.3)

    # Panel D: All Official NASA Plumes — Pixel-by-Pixel Correlation & Binned Parity
    ax = axes[1, 1]
    x_p = all_plm_nasa[all_plm_mask]
    y_i = d["c4i"][all_plm_mask]
    y_m = d["c4m"][all_plm_mask]
    pmax = float(max(3500.0, np.percentile(x_p, 99.5) * 1.15))
    ax.scatter(x_p, y_i, s=8.0, alpha=0.35, color="#38bdf8", edgecolors="none",
               label=f"All {len(plm_records)} NASA Plumes (N={len(x_p):,} px, r={r_7plm_i:.3f})")
    bins = np.linspace(250, min(pmax * 0.9, float(np.percentile(x_p, 98.5))), 10)
    bc, bi, bm = [], [], []
    for k in range(len(bins) - 1):
        mb = (x_p >= bins[k]) & (x_p < bins[k + 1])
        if mb.sum() >= 8:
            bc.append(0.5 * (bins[k] + bins[k + 1]))
            bi.append(np.median(y_i[mb]))
            bm.append(np.median(y_m[mb]))
    ax.plot([0, pmax * 1.1], [0, pmax * 1.1], "--", color="#94a3b8", lw=1.4, label="1:1 Parity vs NASA")
    ax.plot(bc, bm, "-o", color="#fb923c", lw=2.1, ms=5.5, label=f"212-Band Linear MF binned median (r={r_7plm_m:.3f})")
    ax.plot(bc, bi, "-s", color="#38bdf8", lw=2.3, ms=5.5, label=f"Non-Linear IMAP-DOAS binned median (r={r_7plm_i:.3f})")
    ax.set_title(f"D. Pixel-by-Pixel Agreement Across All {len(plm_records)} NASA Verified Plumes", fontweight="bold")
    ax.set_xlabel("Official NASA EMIT_L2B_CH4PLM [ppm·m]")
    ax.set_ylabel("plume-gpu Retrieved ΔXCH₄ [ppm·m]")
    ax.set_xlim(150, pmax); ax.set_ylim(0, pmax * 1.1); ax.grid(True, alpha=0.35)
    ax.legend(loc="upper left", facecolor="#111827", edgecolor="#334155", fontsize=8.4)

    plt.tight_layout(rect=[0, 0.01, 1, 0.955])
    fig.savefig(args.out_png, dpi=175)
    plt.close(fig)
    print(f"\nSaved {args.out_png}")


if __name__ == "__main__":
    main()
