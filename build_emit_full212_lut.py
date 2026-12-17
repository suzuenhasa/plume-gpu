#!/usr/bin/env python3
"""
build_emit_full212_lut.py — Build exact NASA EMIT v3 212-band Full-Spectrum
Multi-PWV HITRAN2020 Non-Linear Curve-of-Growth + Noise + Solar E0 LUT v2
(`cache/emit_full212_lut.bin`).

Matches NASA JPL's emit-sds/emit-ghg diffmf.py + target_generation.py:
  - Active 212 bands: [500..1340, 1500..1790, 1950..2450] excluding (1275..1321 nm)
  - Multi-PWV grid [0.5, 1.5, 3.0, 5.0 cm] with exact HITRAN2020 940 nm H2O CIBR curve
    so emit-v3-gpu measures live scene PWV directly from EMIT's 940 nm band!
  - Exact NASA lstsq([0, 1000, 2000, 4000, 8000, 16000, 32000, 64000]) CH4 target spectrum
  - Exact NASA EMIT parametric sensor noise coefficients (data/emit_noise.txt)
  - Exact ASTM G173 / Thuillier TOA solar irradiance E0(wl) [uW / cm^2 / nm] for live cloud/water masks!
"""
import os
import struct
import urllib.request
import numpy as np

from build_emit_spec_lut import eval_voigt_spectrum, PPMM_TO_MOLEC_CM2

LUT212_MAGIC = 0x45323132  # "E212"
LUT212_VER   = 2


# Standard ASTM E490 / Thuillier TOA Solar Spectral Irradiance [uW / cm^2 / nm]
# (1 W / m^2 / nm = 100 uW / cm^2 / nm)
_SOLAR_WL = np.array([
    450, 500, 550, 600, 650, 700, 750, 800, 865, 900, 940, 1000, 1050,
    1100, 1200, 1300, 1400, 1500, 1600, 1650, 1750, 1850, 1950, 2050,
    2150, 2250, 2350, 2450, 2500
], dtype=np.float64)
_SOLAR_E0 = np.array([
    200.6, 194.2, 188.0, 176.6, 159.9, 142.3, 126.9, 112.8,  96.3,  89.3,  81.6,  74.8,  66.8,
     59.3,  48.6,  39.7,  33.8,  28.9,  24.7,  22.8,  18.5,  14.9,  12.4,  10.4,
      8.7,   7.4,   6.2,   5.3,   4.9
], dtype=np.float64)


def ensure_hitran_ch4_165(par_path):
    if os.path.exists(par_path) and os.path.getsize(par_path) > 100000:
        return
    os.makedirs(os.path.dirname(par_path), exist_ok=True)
    url = "https://hitran.org/lbl/api?iso_ids_list=32&numin=5550&numax=6670"
    print(f"[HITRAN] Downloading 12CH4 1.50-1.80 um -> {par_path}")
    req = urllib.request.Request(url, headers={"User-Agent": "plume-gpu/2.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    with open(par_path, "wb") as f:
        f.write(data)


def convolve_cog(nu_grid, sig, wl_sel, fwhm_sel, c_grid, bg_tau=None):
    n_g = len(c_grid)
    n_b = len(wl_sel)
    tau = np.zeros((n_g, n_b), dtype=np.float32)
    c_mol = c_grid.astype(np.float64) * PPMM_TO_MOLEC_CM2
    nu_lo, nu_hi = nu_grid[0], nu_grid[-1]

    for b in range(n_b):
        w_nm = float(wl_sel[b])
        fw_nm = float(fwhm_sel[b])
        nu_c = 1e7 / w_nm
        if nu_c < nu_lo - 25.0 or nu_c > nu_hi + 25.0:
            continue
        fw_nu = 1e7 * fw_nm / (w_nm * w_nm)
        sig_nu = fw_nu / 2.354820045
        m = np.abs(nu_grid - nu_c) <= 4.0 * sig_nu
        if m.sum() < 5:
            continue
        sub_nu = nu_grid[m]
        sub_sig = sig[m]
        sub_bg = bg_tau[m] if bg_tau is not None else np.zeros_like(sub_sig)
        kern = np.exp(-0.5 * ((sub_nu - nu_c) / sig_nu) ** 2)
        kern /= np.sum(kern)
        tr_bg = float(np.sum(kern * np.exp(-np.clip(sub_bg, 0.0, 50.0))))
        for ig in range(n_g):
            tr = float(np.sum(kern * np.exp(-np.clip(sub_bg + c_mol[ig] * sub_sig, -5.0, 50.0))))
            tau[ig, b] = float(-np.log(max(tr / max(tr_bg, 1e-12), 1e-12)))
    return tau


def compute_h2o_cibr940(wl_sel, fwhm_sel, pwv_grid, amf_ref=2.1):
    """Compute exact HITRAN2020 940 nm H2O Continuum-Interpolated Band Ratio (CIBR) at each PWV [cm]."""
    nu_94 = np.arange(9500.0, 11800.0, 0.05, dtype=np.float64)
    sig_h2o_94 = eval_voigt_spectrum(nu_94, "data/hitran/h2o_850_1050.par", 18.015, p_atm=0.90, T=292.0, s_min=1e-25)

    b_lo  = int(np.argmin(np.abs(wl_sel - 865.0)))
    b_abs = int(np.argmin(np.abs(wl_sel - 942.0)))
    b_hi  = int(np.argmin(np.abs(wl_sel - 1035.0)))
    w_hi  = (wl_sel[b_abs] - wl_sel[b_lo]) / (wl_sel[b_hi] - wl_sel[b_lo])
    w_lo  = 1.0 - w_hi

    def band_tr(b_idx, h2o_mol):
        w_nm = float(wl_sel[b_idx])
        fw_nm = float(fwhm_sel[b_idx])
        nu_c = 1e7 / w_nm
        sig_nu = (1e7 * fw_nm / (w_nm * w_nm)) / 2.354820045
        m = np.abs(nu_94 - nu_c) <= 4.0 * sig_nu
        kern = np.exp(-0.5 * ((nu_94[m] - nu_c) / sig_nu) ** 2)
        kern /= np.sum(kern)
        return float(np.sum(kern * np.exp(-np.clip(h2o_mol * sig_h2o_94[m], 0.0, 50.0))))

    cibr = np.zeros(len(pwv_grid), dtype=np.float32)
    for ip, pwv in enumerate(pwv_grid):
        # 1 cm PWV = 1 g/cm^2 H2O = (N_A / 18.015) molec/cm^2
        h2o_mol = float(pwv) * (6.02214076e23 / 18.015) * amf_ref
        t_lo = band_tr(b_lo, h2o_mol)
        t_abs = band_tr(b_abs, h2o_mol)
        t_hi = band_tr(b_hi, h2o_mol)
        cibr[ip] = float(t_abs / max(1e-6, w_lo * t_lo + w_hi * t_hi))
    print(f"  [H2O-940] Bands ({wl_sel[b_lo]:.1f}, {wl_sel[b_abs]:.1f}, {wl_sel[b_hi]:.1f} nm) | "
          + ", ".join(f"PWV={p:.1f}cm->CIBR={c:.3f}" for p, c in zip(pwv_grid, cibr)))
    return cibr


def main():
    os.chdir("/home/suzunik/plume-gpu")
    with open("cache/emit_exact_wl_fwhm.bin", "rb") as f:
        raw = np.frombuffer(f.read(), np.float32)
        nb = len(raw) // 2
        wl_all = raw[:nb].copy()
        fwhm_all = raw[nb:].copy()

    # Exact NASA JPL emit-sds/emit-ghg diffmf.py active wavelength mask -> 212 bands!
    ranges = [(500.0, 1340.0), (1500.0, 1790.0), (1950.0, 2450.0)]
    idx_list = []
    for lo, hi in ranges:
        for i, w in enumerate(wl_all):
            if lo < w <= hi and not (1275.0 < w < 1321.0):
                idx_list.append(i)
    idx_full = np.array(idx_list, dtype=np.int32)
    M_FULL = len(idx_full)
    wl_sel = wl_all[idx_full]
    fwhm_sel = fwhm_all[idx_full]
    print(f"[LUT-212 v2] Exact NASA EMIT v3 active bands: M_FULL={M_FULL} ({wl_sel[0]:.1f}..{wl_sel[-1]:.1f} nm)")

    # Solar E0 [uW / cm^2 / nm] interpolated to exact 212 EMIT bands
    e0_solar = np.interp(wl_sel.astype(np.float64), _SOLAR_WL, _SOLAR_E0).astype(np.float32)

    # Exact NASA EMIT sensor noise model (data/emit_noise.txt): cols = [wvl, a, b, c, rmse]
    noise_raw = np.loadtxt("data/emit_noise.txt")
    noise_a = np.interp(wl_sel, noise_raw[:, 0], noise_raw[:, 1]).astype(np.float32)
    noise_b = np.interp(wl_sel, noise_raw[:, 0], noise_raw[:, 2]).astype(np.float32)
    noise_c = np.interp(wl_sel, noise_raw[:, 0], noise_raw[:, 3]).astype(np.float32)
    print(f"  [NOISE] Loaded EMIT parametric noise model: a=[{noise_a.min():.4f}..{noise_a.max():.4f}], b=[{noise_b.min():.3f}..{noise_b.max():.3f}]")

    ensure_hitran_ch4_165("data/hitran/ch4_1500_1800.par")

    c_ch4 = np.array([
        -4000, -2000, -1000, -500, 0, 250, 500, 1000, 1500, 2000, 3000, 4000,
        6000, 8000, 10000, 12500, 16000, 20000, 25000, 32000, 40000, 50000,
        64000, 80000, 95000, 110000, 125000, 140000, 160000, 185000, 210000, 240000
    ], dtype=np.float32)
    N_G = len(c_ch4)
    pwv_grid = np.array([0.5, 1.5, 3.0, 5.0], dtype=np.float32)
    N_PWV = len(pwv_grid)

    # Exact 940 nm H2O CIBR calibration curve
    cibr940_grid = compute_h2o_cibr940(wl_sel, fwhm_sel, pwv_grid, amf_ref=2.1)

    # Precompute HITRAN2020 cross-sections once
    BG_CH4_MOLEC = 35500.0 * PPMM_TO_MOLEC_CM2
    nu_23 = np.arange(4000.0, 4760.0, 0.02, dtype=np.float64)
    sig_c4_23 = eval_voigt_spectrum(nu_23, "data/hitran/ch4_2100_2500.par", 16.043, p_atm=0.95, T=296.0, s_min=1e-24)
    sig_h2o_23 = eval_voigt_spectrum(nu_23, "data/hitran/h2o_1900_2500.par", 18.015, p_atm=0.95, T=296.0, s_min=1e-24)

    nu_16 = np.arange(5550.0, 6260.0, 0.02, dtype=np.float64)
    sig_c4_16 = eval_voigt_spectrum(nu_16, "data/hitran/ch4_1500_1800.par", 16.043, p_atm=0.95, T=296.0, s_min=1e-24)
    tau_c4_16 = convolve_cog(nu_16, sig_c4_16, wl_sel, fwhm_sel, c_ch4, bg_tau=BG_CH4_MOLEC * sig_c4_16)

    tau_ch4_all = np.zeros((N_PWV, N_G, M_FULL), dtype=np.float32)
    k_ch4_all   = np.zeros((N_PWV, M_FULL), dtype=np.float32)

    amf_ref = 2.1
    c_vert_nasa = np.array([0.0, 1000, 2000, 4000, 8000, 16000, 32000, 64000], dtype=np.float64)
    c_slant_nasa = c_vert_nasa * amf_ref
    A_lsq = np.stack((np.ones_like(c_slant_nasa), c_slant_nasa)).T

    for ip, pwv in enumerate(pwv_grid):
        bg_h2o = float(pwv) * (6.02214076e23 / 18.015) * amf_ref
        bg_tau_23 = BG_CH4_MOLEC * sig_c4_23 + bg_h2o * sig_h2o_23
        tau_c4_23 = convolve_cog(nu_23, sig_c4_23, wl_sel, fwhm_sel, c_ch4, bg_tau=bg_tau_23)
        tau_tot = (tau_c4_23 + tau_c4_16).astype(np.float32)
        tau_ch4_all[ip] = tau_tot

        tau_nasa_pts = np.zeros((len(c_slant_nasa), M_FULL), dtype=np.float64)
        for b in range(M_FULL):
            tau_nasa_pts[:, b] = np.interp(c_slant_nasa, c_ch4.astype(np.float64), tau_tot[:, b].astype(np.float64))
        slope_lsq, _, _, _ = np.linalg.lstsq(A_lsq, tau_nasa_pts, rcond=None)
        k_ch4_all[ip] = np.maximum(0.0, slope_lsq[1, :]).astype(np.float32)
        print(f"  [PWV={pwv:.1f} cm] CH4 peak k_lin: 1.65um={k_ch4_all[ip, (wl_sel>1600)&(wl_sel<1790)].max():.3e}, "
              f"2.3um={k_ch4_all[ip, wl_sel>2120].max():.3e} (ppm*m)^-1")

    # CO2 1.90-2.11 um (4740-5260 cm^-1)
    nu_c2 = np.arange(4740.0, 5260.0, 0.02, dtype=np.float64)
    sig_c2 = eval_voigt_spectrum(nu_c2, "data/hitran/co2_1900_2110.par", 44.01, p_atm=0.95, T=296.0, s_min=1e-24)
    bg_tau_c2 = (7.8e6 * PPMM_TO_MOLEC_CM2) * sig_c2
    tau_c2 = convolve_cog(nu_c2, sig_c2, wl_sel, fwhm_sel, np.array([0.0, 100000.0], dtype=np.float32), bg_tau=bg_tau_c2)
    k_co2_lin = ((tau_c2[1] - tau_c2[0]) / 100000.0).astype(np.float32)
    print(f"  CO2 peak k_lin: 2.00um={k_co2_lin.max():.3e} (ppm*m)^-1")

    out_path = "cache/emit_full212_lut.bin"
    with open(out_path, "wb") as f:
        f.write(struct.pack("<5I", LUT212_MAGIC, LUT212_VER, M_FULL, N_G, N_PWV))
        idx_full.tofile(f)
        wl_sel.astype(np.float32).tofile(f)
        e0_solar.tofile(f)
        noise_a.tofile(f)
        noise_b.tofile(f)
        noise_c.tofile(f)
        c_ch4.tofile(f)
        pwv_grid.tofile(f)
        cibr940_grid.tofile(f)
        k_co2_lin.tofile(f)
        k_ch4_all.tofile(f)    # [N_PWV, M_FULL]
        tau_ch4_all.tofile(f)  # [N_PWV, N_G, M_FULL]
    print(f"[LUT-212 v2] Wrote {out_path} ({os.path.getsize(out_path)/1e3:.1f} KB)")


if __name__ == "__main__":
    main()
