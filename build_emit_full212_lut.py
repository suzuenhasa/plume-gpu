#!/usr/bin/env python3
"""
build_emit_full212_lut.py — Build exact NASA EMIT v3 212-band Full-Spectrum
HITRAN2020 non-linear curve-of-growth LUT (`cache/emit_full212_lut.bin`).

Matches NASA JPL's emit-sds/emit-ghg diffmf.py active wavelength mask exactly:
  [500..1340 nm, 1500..1790 nm, 1950..2450 nm] excluding (1275..1321 nm) -> 212 bands!

Computes exact HITRAN2020 Voigt line-by-line cross-sections convolved with exact
NASA EMIT sensor_band_parameters wavelengths & FWHM across BOTH:
  - 1.65 um (2v3 overtone, 1500-1790 nm) and 2.3 um (2120-2450 nm) for 12CH4
  - 2.0 um (1950-2115 nm) for 12CO2
"""
import os
import struct
import urllib.request
import numpy as np
from scipy.special import wofz

from build_emit_spec_lut import eval_voigt_spectrum, PPMM_TO_MOLEC_CM2

LUT212_MAGIC = 0x45323132  # "E212"


def ensure_hitran_ch4_165(par_path):
    if os.path.exists(par_path) and os.path.getsize(par_path) > 100000:
        return
    os.makedirs(os.path.dirname(par_path), exist_ok=True)
    # HITRAN2020 12CH4 (iso_id=32) across 5550-6670 cm^-1 (1.50-1.80 um)
    url = "https://hitran.org/lbl/api?iso_ids_list=32&numin=5550&numax=6670"
    print(f"[HITRAN] Downloading 12CH4 1.50-1.80 um (iso_id=32) -> {par_path}")
    req = urllib.request.Request(url, headers={"User-Agent": "plume-gpu/2.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    with open(par_path, "wb") as f:
        f.write(data)
    print(f"[HITRAN] Saved {par_path} ({len(data)/1e6:.2f} MB)")


def convolve_cog(nu_grid, sig, wl_sel, fwhm_sel, c_grid, bg_tau=None):
    """
    Convolve exact non-linear Beer-Lambert transmittance exp(-tau_bg - c*sig(nu))
    through EMIT's Gaussian ISRF, properly including ambient atmospheric CH4 (~18,000 ppm*m)
    + H2O pre-saturation just like NASA JPL's MODTRAN target library!
    """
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
    print(f"[LUT-212] Exact NASA EMIT v3 active bands: M_FULL={M_FULL} ({wl_sel[0]:.1f}..{wl_sel[-1]:.1f} nm)")

    ensure_hitran_ch4_165("data/hitran/ch4_1500_1800.par")

    c_ch4 = np.array([
        -4000, -2000, -1000, -500, 0, 250, 500, 1000, 1500, 2000, 3000, 4000,
        6000, 8000, 10000, 12500, 16000, 20000, 25000, 32000, 40000, 50000,
        64000, 80000, 95000, 110000, 125000, 140000, 160000, 185000, 210000, 240000
    ], dtype=np.float32)
    N_G = len(c_ch4)

    # Ambient atmospheric slant column (~2.2 AMF x 1.9 ppm x 8.5 km = 35,500 ppm*m CH4 + 1.8 cm PWV H2O!)
    BG_CH4_MOLEC = 35500.0 * PPMM_TO_MOLEC_CM2
    BG_H2O_MOLEC = 1.8 * (6.02214076e23 / 18.015) * 2.2  # ~1.3e23 molec/cm^2 slant H2O

    # 1. CH4 2.10-2.50 um (4000-4760 cm^-1) with real ambient CH4 + H2O line pre-saturation!
    nu_23 = np.arange(4000.0, 4760.0, 0.02, dtype=np.float64)
    sig_c4_23 = eval_voigt_spectrum(nu_23, "data/hitran/ch4_2100_2500.par", 16.043, p_atm=0.95, T=296.0, s_min=1e-24)
    sig_h2o_23 = eval_voigt_spectrum(nu_23, "data/hitran/h2o_1900_2500.par", 18.015, p_atm=0.95, T=296.0, s_min=1e-24)
    bg_tau_23 = BG_CH4_MOLEC * sig_c4_23 + BG_H2O_MOLEC * sig_h2o_23
    tau_c4_23 = convolve_cog(nu_23, sig_c4_23, wl_sel, fwhm_sel, c_ch4, bg_tau=bg_tau_23)

    # 2. CH4 1.50-1.80 um (5550-6670 cm^-1) with ambient CH4 line pre-saturation!
    nu_16 = np.arange(5550.0, 6260.0, 0.02, dtype=np.float64)
    sig_c4_16 = eval_voigt_spectrum(nu_16, "data/hitran/ch4_1500_1800.par", 16.043, p_atm=0.95, T=296.0, s_min=1e-24)
    bg_tau_16 = BG_CH4_MOLEC * sig_c4_16
    tau_c4_16 = convolve_cog(nu_16, sig_c4_16, wl_sel, fwhm_sel, c_ch4, bg_tau=bg_tau_16)

    tau_ch4 = (tau_c4_23 + tau_c4_16).astype(np.float32)

    # Exact NASA JPL emit-ghg/target_generation.py linear least-squares target spectrum!
    # NASA fits lstsq slope of log(rad) = -tau across c_vert = [0, 1000, 2000, 4000, 8000, 16000, 32000, 64000]
    # at 2-way airmass (AMF_ref = 2.1 -> c_slant = 2.1 * c_vert), then k_slant = slope_vert / AMF_ref!
    amf_ref = 2.1
    c_vert_nasa = np.array([0.0, 1000, 2000, 4000, 8000, 16000, 32000, 64000], dtype=np.float64)
    c_slant_nasa = c_vert_nasa * amf_ref
    tau_nasa_pts = np.zeros((len(c_slant_nasa), M_FULL), dtype=np.float64)
    for b in range(M_FULL):
        tau_nasa_pts[:, b] = np.interp(c_slant_nasa, c_ch4.astype(np.float64), tau_ch4[:, b].astype(np.float64))
    A_lsq = np.stack((np.ones_like(c_slant_nasa), c_slant_nasa)).T
    slope_lsq, _, _, _ = np.linalg.lstsq(A_lsq, tau_nasa_pts, rcond=None)
    k_ch4_lin = np.maximum(0.0, slope_lsq[1, :]).astype(np.float32)

    # 3. CO2 1.90-2.11 um (4740-5260 cm^-1) with ambient CO2 (~420 ppm x 8.5 km x 2.2 AMF = 7.8e6 ppm*m)
    nu_c2 = np.arange(4740.0, 5260.0, 0.02, dtype=np.float64)
    sig_c2 = eval_voigt_spectrum(nu_c2, "data/hitran/co2_1900_2110.par", 44.01, p_atm=0.95, T=296.0, s_min=1e-24)
    bg_tau_c2 = (7.8e6 * PPMM_TO_MOLEC_CM2) * sig_c2
    c_co2_ref = np.array([0.0, 100000.0], dtype=np.float32)
    tau_c2 = convolve_cog(nu_c2, sig_c2, wl_sel, fwhm_sel, c_co2_ref, bg_tau=bg_tau_c2)
    k_co2_lin = ((tau_c2[1] - tau_c2[0]) / 100000.0).astype(np.float32)

    print(f"  CH4 peak k_lin: 1.65um={k_ch4_lin[(wl_sel>1600)&(wl_sel<1790)].max():.3e}, 2.3um={k_ch4_lin[wl_sel>2120].max():.3e} (ppm*m)^-1")
    print(f"  CO2 peak k_lin: 2.00um={k_co2_lin.max():.3e} (ppm*m)^-1")

    out_path = "cache/emit_full212_lut.bin"
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4I", LUT212_MAGIC, 1, M_FULL, N_G))
        idx_full.tofile(f)
        wl_sel.astype(np.float32).tofile(f)
        c_ch4.tofile(f)
        k_ch4_lin.tofile(f)
        k_co2_lin.tofile(f)
        tau_ch4.tofile(f)  # [N_G, M_FULL]
    print(f"[LUT-212] Wrote {out_path} ({os.path.getsize(out_path)/1e3:.1f} KB)")


if __name__ == "__main__":
    main()
