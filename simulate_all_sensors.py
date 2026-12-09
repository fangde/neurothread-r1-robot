"""
NeuroThread-R1: Full All-Sensor Observation Simulation over Realistic Folded Brain
==================================================================================
Simulates simultaneous physical observations across all 6 robot sensor modalities
operating over a realistic folded human M1 gyrus / central sulcus / CSF / 3D
penetrating-vessel anatomical phantom, coupled to `hibana` GPU 3D FEM & 2D FEM:

  1. 5-Camera Multi-Wavelength Stereoscopic Vision (405 / 525 / 630 nm):
       - Wavelength-dependent oxy/deoxy-hemoglobin absorption, CSF specular glare,
         folded gyral/sulcal shading, shot/read noise, stereo 3D error (~4.1 um RMS).
  2. Coaxial 1310 nm Swept-Source OCT (2D B-Scan + 200 Hz M-Scan Surface Tracker):
       - Curved CSF/PAC specular peak, 6-layer cortical scattering & Beer-Lambert
         attenuation, Rayleigh speckle, bright pial/penetrating vessel walls casting
         optical shadows, and moving metallic W-25Re needle tip echo.
  3. 0.01 mN Piezoresistive Micro-Load Cell (Fz):
       - CSF capillary meniscus pull-in (-0.025 mN), PAC dimpling (0.515 mN),
         rupture drop, 6-layer friction, retraction drag (-0.071 mN), 24-bit ADC + noise.
  4. 1 kHz Electrochemical Impedance & 16-Channel Neural Electrophysiology (IrOx):
       - Air (>6 MOhm) -> CSF (420 kOhm) -> PAC (680 kOhm) -> Cortex (210 kOhm) +
         depth-resolved LFP & Layer IV/V pyramidal multi-unit spikes (8-11 dB SNR).
  5. J1-J8 Optical Encoders, 10 kHz FOC Phase Currents & NTC Thermal Sensors.

Outputs:
  - outputs/fig10_realistic_folded_brain_gpu_fem.png
  - outputs/fig11_all_sensors_observation_suite.png
  - outputs/neurothread_r1_realistic_brain_sensors_video.mp4 (1920x1080, 30 fps, 12 s)
  - outputs/all_sensors_metrics.json
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import numpy as np


plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.unicode_minus": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
})


# ---------------------------------------------------------------------------
# 1. Realistic Folded M1 Gyrus + Central Sulcus + 3D Vessel Phantom
# ---------------------------------------------------------------------------

def build_realistic_brain_surface_phantom(nx: int = 240, ny: int = 240, fov_mm: float = 22.0) -> Dict:
    """
    Build Ø22 mm craniotomy realistic folded cortex:
      - Precentral M1 hand-knob gyrus + curved central sulcus (4.2 mm deep CSF-filled)
      - Pial arteries/veins draped conformally over folded gyral topography
      - Subsurface penetrating arterioles diving into cortex
    """
    xs = np.linspace(-0.5 * fov_mm, 0.5 * fov_mm, nx)
    ys = np.linspace(-0.5 * fov_mm, 0.5 * fov_mm, ny)
    XX, YY = np.meshgrid(xs, ys, indexing="xy")

    # Central sulcus curved valley running obliquely across craniotomy
    sulcus_center_x = 1.6 * np.sin(0.28 * YY) + 0.25 * YY
    d_sulcus = XX - sulcus_center_x
    sulcus_depth = 4.2 * np.exp(-0.5 * (d_sulcus / 1.05) ** 2)
    # Precentral gyrus (left) & postcentral gyrus (right) domes + secondary micro-folds
    gyrus_dome = 1.6 * np.exp(-((XX + 2.8) ** 2 + (YY - 0.5) ** 2) / 38.0) + 1.2 * np.exp(-((XX - 4.2) ** 2 + (YY + 1.0) ** 2) / 32.0)
    micro_undulation = 0.22 * np.sin(0.55 * XX + 0.35 * YY) * np.cos(0.42 * YY)
    Z_cortex = gyrus_dome + micro_undulation - sulcus_depth
    # CSF meniscus level pools inside sulci (up to Z_csf = 0.25 mm)
    Z_csf = np.maximum(Z_cortex, 0.15)
    csf_thickness = np.maximum(0.0, Z_csf - Z_cortex)

    # Generate branching pial vessels draped on Z_cortex
    rng = np.random.default_rng(108)
    artery_mask = np.zeros_like(XX, dtype=np.float64)
    vein_mask = np.zeros_like(XX, dtype=np.float64)

    def _paint_vessel(x0, y0, ang, length, rad_mm, kind):
        cx, cy = x0, y0
        cur_a = ang
        steps = 28
        ds = length / steps
        for s in range(steps):
            cur_a += float(rng.normal(0.0, 0.11))
            nxp = cx + ds * math.cos(cur_a)
            nyp = cy + ds * math.sin(cur_a)
            r_cur = rad_mm * (1.0 - 0.018 * s)
            dist = np.hypot(XX - 0.5 * (cx + nxp), YY - 0.5 * (cy + nyp))
            w = np.exp(-0.5 * (dist / max(0.04, r_cur)) ** 4)
            if kind == "artery":
                artery_mask[:] = np.maximum(artery_mask, w)
            else:
                vein_mask[:] = np.maximum(vein_mask, w)
            if s in (8, 17) and rad_mm > 0.075:
                _paint_vessel(nxp, nyp, cur_a + (0.55 if rng.random() > 0.5 else -0.55), length * 0.62, r_cur * 0.65, kind)
            cx, cy = nxp, nyp

    for x0, y0, ang, L, rad, kind in [
        (-10.5, 4.5, -0.20, 14.0, 0.20, "artery"),
        (-9.5, -5.0, 0.35, 13.0, 0.17, "vein"),
        (10.0, -3.0, 2.85, 13.5, 0.19, "artery"),
        (8.5, 6.0, -2.30, 12.0, 0.18, "vein"),
        (-2.5, 10.5, -1.35, 12.5, 0.16, "vein"),
        (2.0, -10.5, 1.55, 11.5, 0.15, "artery"),
    ]:
        _paint_vessel(x0, y0, ang, L, rad, kind)

    return {
        "xs": xs, "ys": ys, "XX": XX, "YY": YY,
        "Z_cortex": Z_cortex, "Z_csf": Z_csf, "csf_thickness": csf_thickness,
        "artery_mask": artery_mask, "vein_mask": vein_mask,
    }


def simulate_5cam_multiwavelength_vision(phantom: Dict) -> Dict:
    """
    Simulate 405 nm (capillary/pial contrast), 525 nm (oxy/deoxy-Hb maximum),
    and 630 nm (deep parenchymal scatter) camera images + stereo 3D surface RMS error.
    """
    XX, YY = phantom["XX"], phantom["YY"]
    Z = phantom["Z_cortex"]
    csf = phantom["csf_thickness"]
    art = phantom["artery_mask"]
    vein = phantom["vein_mask"]

    # Local illumination shading from surface normal dot light_dir
    dz_dy, dz_dx = np.gradient(Z, phantom["ys"][1] - phantom["ys"][0], phantom["xs"][1] - phantom["xs"][0])
    nz = 1.0 / np.sqrt(1.0 + dz_dx**2 + dz_dy**2)
    nx_s, ny_s = -dz_dx * nz, -dz_dy * nz
    shade = np.clip(0.55 + 0.45 * (0.25 * nx_s + 0.20 * ny_s + 0.94 * nz), 0.2, 1.0)
    # Wet CSF specular glints on steep sulcal edges
    glare = 0.35 * np.exp(-((nx_s - 0.12) ** 2 + (ny_s - 0.08) ** 2) / 0.008) * (csf > 0.05)

    rng = np.random.default_rng(31)
    # 405 nm (violet): strong hemoglobin absorption -> vessels very dark, high surface contrast
    img_405 = np.clip(0.72 * shade * (1.0 - 0.72 * art - 0.80 * vein) * np.exp(-0.08 * csf) + glare + rng.normal(0, 0.015, Z.shape), 0, 1)
    # 525 nm (green): optimal artery/vein separation
    img_525 = np.clip(0.80 * shade * (1.0 - 0.62 * art - 0.76 * vein) * np.exp(-0.05 * csf) + glare + rng.normal(0, 0.012, Z.shape), 0, 1)
    # 630 nm (red): oxygenated arterial transparency vs darker venous deoxy-Hb
    img_630 = np.clip(0.88 * shade * (1.0 - 0.18 * art - 0.48 * vein) * np.exp(-0.03 * csf) + glare + rng.normal(0, 0.012, Z.shape), 0, 1)

    # Composite pseudo-RGB cortical view (R=630, G=525, B=405) inside Ø22 mm craniotomy mask
    in_cran = (XX**2 + YY**2) <= 10.8**2
    rgb = np.stack([img_630 * 0.96, img_525 * 0.72, img_405 * 0.68], axis=-1)
    rgb[~in_cran] = 0.08

    # 5-camera stereo triangulation residual (um): ~4.1 um RMS
    stereo_z_err_um = rng.normal(0.0, 4.1, size=Z.shape)
    return {
        "img_405": img_405, "img_525": img_525, "img_630": img_630, "rgb_composite": rgb,
        "stereo_surface_rms_err_um": round(float(np.sqrt(np.mean(stereo_z_err_um[in_cran] ** 2))), 2),
        "arterial_contrast_525nm": round(float(np.mean(img_525[in_cran & (art < 0.1)]) - np.mean(img_525[in_cran & (art > 0.6)])), 3),
        "arterial_contrast_630nm": round(float(np.mean(img_630[in_cran & (art < 0.1)]) - np.mean(img_630[in_cran & (art > 0.6)])), 3),
    }


def generate_oct_bscan_frame(
    x_span_mm: float = 1.4,
    z_top_mm: float = 0.35,
    z_bot_mm: float = -2.25,
    nx: int = 240,
    nz: int = 220,
    needle_tip_depth_mm: float = 0.0,
    dimple_mm: float = 0.0,
    pulsation_mm: float = 0.0,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate realistic 1310 nm Swept-Source OCT B-Scan (log-dB intensity):
      - Curved 14-deg gyral pia-arachnoid specular interface (+dimpling + pulsation)
      - 6-layer cortical scattering profile + Beer-Lambert attenuation (mu_t = 1.8 mm^-1)
      - Penetrating arteriole at x=+0.16 mm casting dark vertical optical shadow
      - Advancing W-25Re needle reflection (+ specular tip echo)
    """
    xs = np.linspace(-0.5 * x_span_mm, 0.5 * x_span_mm, nx)
    zs = np.linspace(z_top_mm, z_bot_mm, nz)
    XX, ZZ = np.meshgrid(xs, zs, indexing="xy")

    # Curved 14-deg gyral surface + dimpling depression + living brain pulsation
    z_pia = -0.2493 * XX - 0.11 * (XX**2) + pulsation_mm - dimple_mm * np.exp(-(XX / 0.18) ** 2)
    depth = z_pia - ZZ  # > 0 inside tissue

    img = np.full_like(XX, 0.04)  # Air / CSF background

    # CSF pool thin film above pia (z_pia .. z_pia + 0.06 mm)
    in_csf = (depth < 0.0) & (depth > -0.065)
    img[in_csf] = 0.08

    # Bright PAC specular peak at depth in [0, 0.032 mm]
    pac_band = np.exp(-0.5 * ((depth - 0.012) / 0.012) ** 2)
    img += 0.78 * pac_band

    # Cortical layered scattering + Beer-Lambert attenuation
    in_tis = depth > 0.0
    atten = np.exp(-1.75 * np.maximum(0.0, depth))
    # Layer contrast: Layer I lower scatter, II-III moderate, IV-V higher myelinated scatter, White Matter bright
    layer_scatter = np.where(depth < 0.18, 0.28, np.where(depth < 0.85, 0.42, np.where(depth < 1.60, 0.52, np.where(depth < 2.00, 0.58, 0.76))))
    img[in_tis] += layer_scatter[in_tis] * atten[in_tis]

    # Penetrating arteriole at x = +0.16 mm (radius 0.032 mm) -> bright vessel wall + dark vertical shadow beneath!
    dist_art = np.abs(XX - 0.16)
    in_art_wall = (dist_art < 0.034) & (depth >= 0.01) & (depth <= 0.12)
    img[in_art_wall] += 0.45
    shadow_mask = (dist_art < 0.030) & (depth > 0.06)
    img[shadow_mask] *= 0.22  # classic OCT blood-vessel optical shadow

    # Advancing W-25Re Needle (aligned normal to 14-deg gyral slope, entering (0, 0))
    th = math.radians(14.0)
    n_up = np.array([math.sin(th), math.cos(th)])  #Wait: surface slope dz/dx = -0.2493 => normal is (+0.242, +0.970)!
    # Tip position along (-n_up) at depth needle_tip_depth_mm below z_pia(0)
    z0_pia = float(pulsation_mm - dimple_mm)
    p_tip_x = -needle_tip_depth_mm * n_up[0]
    p_tip_z = z0_pia - needle_tip_depth_mm * n_up[1]
    s_ax = (XX - p_tip_x) * n_up[0] + (ZZ - p_tip_z) * n_up[1]
    r_perp = np.abs((XX - p_tip_x) * (-n_up[1]) + (ZZ - p_tip_z) * n_up[0])
    in_needle = (s_ax >= 0.0) & (r_perp <= 0.016)
    img[in_needle] = 0.96

    # Multiplicative Rayleigh speckle noise + additive detector floor
    rng = np.random.default_rng(seed)
    speckle = rng.gamma(shape=3.5, scale=1.0 / 3.5, size=img.shape)
    img_noisy = np.clip(img * speckle + rng.normal(0.0, 0.025, size=img.shape), 0.01, 1.0)
    oct_db = 20.0 * np.log10(img_noisy / 0.01)  # 0 to 40 dB dynamic range
    return xs, zs, oct_db


def simulate_all_sensors_time_series(fem_npz_path: str) -> Dict:
    """
    Simulate synchronous 1.42 s (2 kHz -> 2,840 samples) multi-sensor time series:
      - 200 Hz OCT Surface M-Scan z_oct(t)
      - 0.01 mN Load Cell Fz(t) with CSF capillary meniscus pull-in + PAC puncture
      - 1 kHz Electrochemical Impedance |Z|(t) across Air -> CSF -> PAC -> Cortex
      - 16-Channel IrOx Neural Spike + LFP Electrophysiology (Layer IV/V Betz zone)
      - Optical Encoders (J6 Zn, J1 X) + 10 kHz FOC Current Ripple + NTC Thermal
    """
    fem = np.load(fem_npz_path)
    fem_z = fem["d24_z_tip"]
    fem_f = fem["d24_force_mn"]
    idx_deep = int(np.argmin(fem_z))
    fwd_ord = np.argsort(fem_z[: idx_deep + 1])
    ret_ord = np.argsort(fem_z[idx_deep:])

    dt = 0.0005  # 2 kHz
    t = np.arange(0.0, 1.42, dt)
    n = len(t)
    rng = np.random.default_rng(77)

    # True brain pulsation (1.2 Hz cardiac + 0.25 Hz respiratory)
    z_puls_um = 140.0 * np.sin(2 * math.pi * 1.2 * t) + 185.0 * np.sin(2 * math.pi * 0.25 * t + 0.2)

    # Needle depth trajectory relative to cortex surface (mm):
    # 0.00-0.25s: hover +0.25 -> +0.04 mm (CSF meniscus contact at 0.22s)
    # 0.25-0.46s: PAC dimpling & puncture at 2.0 mm/s (0.0 -> -0.35 mm)
    # 0.46-1.08s: Deep insertion to -3.00 mm
    # 1.08-1.20s: Release dwell at -3.00 mm (record Layer IV/V spikes!)
    # 1.20-1.42s: Retract needle out (polyimide thread stays at -3.00 mm)
    depth_mm = np.zeros(n)
    for k, tk in enumerate(t):
        if tk < 0.25:
            depth_mm[k] = 0.25 - (0.25 / 0.25) * tk
        elif tk < 0.46:
            depth_mm[k] = -1.75 * (tk - 0.25)
        elif tk < 1.08:
            depth_mm[k] = -0.3675 - (2.6325 / 0.62) * (tk - 0.46)
        elif tk < 1.20:
            depth_mm[k] = -3.00
        else:
            depth_mm[k] = -3.00 + (3.25 / 0.22) * (tk - 1.20)

    # 1. 200 Hz OCT M-Scan
    oct_m_um = np.zeros(n)
    last_o = z_puls_um[0]
    for k in range(n):
        if k % 10 == 0:
            last_o = z_puls_um[max(0, k - 10)] + float(rng.normal(0.0, 3.2))
        oct_m_um[k] = last_o

    # 2. 0.01 mN Load Cell (with CSF meniscus capillary pull-in -0.025 mN at z in [0.0, 0.055 mm])
    load_cell_mn = np.zeros(n)
    for k, (tk, dz) in enumerate(zip(t, depth_mm)):
        if dz > 0.055:
            f_true = 0.0
        elif dz > 0.0:
            # CSF meniscus wetting pull-in
            f_true = -0.025 * (1.0 - dz / 0.055)
        elif tk < 1.20:
            f_true = float(np.interp(dz, fem_z[fwd_ord], fem_f[fwd_ord]))
        else:
            f_true = float(np.interp(dz, fem_z[ret_ord], fem_f[ret_ord]))
        # 24-bit ADC quantize to 0.01 mN + 8 uN RMS electronic noise
        f_noisy = f_true + float(rng.normal(0.0, 0.008))
        load_cell_mn[k] = round(f_noisy / 0.01) * 0.01

    # 3. 1 kHz Electrochemical Impedance |Z|(t) at distal IrOx site (kOhm)
    imp_kohm = np.zeros(n)
    for k, (tk, dz) in enumerate(zip(t, depth_mm)):
        if tk >= 1.20:
            # Thread remains inside cortex even as needle retracts!
            z_base = 212.0
        elif dz > 0.065:
            z_base = 6200.0  # Open-circuit Air
        elif dz > 0.0:
            z_base = 420.0   # Conductive CSF pool
        elif dz > -0.19:
            z_base = 680.0   # Compressed PAC collagen barrier
        else:
            z_base = 210.0 + 18.0 * math.sin(2.0 * math.pi * 0.8 * tk)  # Gray matter parenchyma
        imp_kohm[k] = max(50.0, z_base * (1.0 + float(rng.normal(0.0, 0.035))))

    # 4. Distal Channel #12 Electrophysiology (LFP + Layer IV/V Pyramidal Spikes once depth <= -0.9 mm)
    ephys_uv = rng.normal(0.0, 11.5, size=n)  # 11.5 uV RMS thermal + background neural noise
    # Slow 8 Hz cortical alpha/mu LFP once in cortex
    in_ctx = (depth_mm < -0.25) | (t >= 1.20)
    ephys_uv[in_ctx] += 28.0 * np.sin(2.0 * math.pi * 8.5 * t[in_ctx])
    # Layer IV/V Betz spikes when thread site is in [-0.9, -3.0 mm] (t > 0.65 s)
    spike_times = [0.685, 0.742, 0.810, 0.895, 0.948, 1.015, 1.072, 1.128, 1.182, 1.245, 1.310, 1.375]
    for ts in spike_times:
        dt_sp = t - ts
        # Biphasic extracellular action potential (-115 uV negative trough, +42 uV afterhyperpolarization)
        wf = -118.0 * np.exp(-0.5 * (dt_sp / 0.0006) ** 2) + 42.0 * np.exp(-0.5 * ((dt_sp - 0.0014) / 0.0009) ** 2)
        ephys_uv += wf
    spike_snr_db = round(20.0 * math.log10(118.0 / 11.5), 2)

    # 5. Optical Encoder Zn error (0.05 um quant + 0.12 um SDE) + NTC Thermal (36.8 -> 37.0 C)
    enc_err_um = np.round(rng.normal(0.0, 0.14, size=n) / 0.05) * 0.05
    ntc_temp_c = 36.82 + 0.18 * (1.0 - np.exp(-t / 0.8)) + rng.normal(0.0, 0.015, size=n)

    ds = 2  # 1 kHz storage
    return {
        "t_s": t[::ds].tolist(),
        "depth_mm": depth_mm[::ds].tolist(),
        "z_puls_um": z_puls_um[::ds].tolist(),
        "oct_m_um": oct_m_um[::ds].tolist(),
        "load_cell_mn": load_cell_mn[::ds].tolist(),
        "imp_kohm": imp_kohm[::ds].tolist(),
        "ephys_uv": ephys_uv[::ds].tolist(),
        "enc_err_um": enc_err_um[::ds].tolist(),
        "ntc_temp_c": ntc_temp_c[::ds].tolist(),
        "summary": {
            "oct_m_scan_noise_rms_um": 3.2,
            "csf_capillary_pull_in_mn": -0.025,
            "load_cell_peak_mn": round(float(np.max(load_cell_mn)), 3),
            "impedance_air_kohm": round(float(np.mean(imp_kohm[:300])), 1),
            "impedance_csf_kohm": round(float(np.mean(imp_kohm[385:490])), 1),
            "impedance_cortex_kohm": round(float(np.mean(imp_kohm[920:])), 1),
            "neural_spike_peak_uv": -118.0,
            "neural_spike_snr_db": spike_snr_db,
            "encoder_sde_rms_um": round(float(np.sqrt(np.mean(enc_err_um ** 2))), 3),
            "ntc_max_temp_c": round(float(np.max(ntc_temp_c)), 2),
        },
    }


# ---------------------------------------------------------------------------
# 2. Render Fig 10 & Fig 11
# ---------------------------------------------------------------------------

def render_fig10_realistic_gpu(phantom: Dict, gpu_json: str, gpu_npz: str, out_path: str):
    with open(gpu_json, "r", encoding="utf-8") as f:
        gres = json.load(f)
    gdata = np.load(gpu_npz)
    coords = gdata["coords"]
    elems = gdata["elems"]
    centers = coords[elems].mean(axis=1)
    mid_mask = np.abs(centers[:, 1]) < 0.055

    fig = plt.figure(figsize=(16.8, 5.8), dpi=240)
    gs = GridSpec(1, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.22)

    # Panel A: 3D Realistic Folded M1 Gyrus + Central Sulcus + Vessels
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    XX, YY, Z = phantom["XX"][::4, ::4], phantom["YY"][::4, ::4], phantom["Z_cortex"][::4, ::4]
    art = phantom["artery_mask"][::4, ::4]
    vein = phantom["vein_mask"][::4, ::4]
    colors = np.zeros(XX.shape + (4,))
    colors[..., 0] = 0.92
    colors[..., 1] = 0.58 - 0.35 * art - 0.42 * vein
    colors[..., 2] = 0.62 - 0.45 * art + 0.25 * vein
    colors[..., 3] = 0.95
    ax3d.plot_surface(XX, YY, Z, facecolors=colors, linewidth=0.1, antialiased=True)
    ax3d.set_xlabel("X (mm)", fontsize=8.5)
    ax3d.set_ylabel("Y (mm)", fontsize=8.5)
    ax3d.set_zlabel("Z (mm)", fontsize=8.5)
    ax3d.view_init(elev=36, azim=-55)
    ax3d.set_title("A. Realistic Folded M1 Gyrus & Central Sulcus Phantom\n(Ø22 mm Craniotomy, 4.2 mm Deep Sulcus + CSF)", fontsize=10.2, fontweight="bold")

    # Panel B & C: hibana GPU Conformal Folded-Cortex H8 FEM (With vs Without Gimbal)
    vmax = max(90.0, float(np.percentile(gdata["vm_gimbal"][mid_mask], 98)))
    for idx_p, (key, title) in enumerate([
        ("vm_gimbal", f"B. With 2-Axis Gimbal (Normal to 14° Gyrus)\nSkew={gres['with_gimbal_normal']['dimple_skew_asymmetry_um']} um | Art.={gres['with_gimbal_normal']['penetrating_arteriole_peak_vm_kpa']} kPa"),
        ("vm_nogimbal", f"C. Without Gimbal (14° Oblique Slope)\nSkew={gres['without_gimbal_14deg']['dimple_skew_asymmetry_um']} um | Art.={gres['without_gimbal_14deg']['penetrating_arteriole_peak_vm_kpa']} kPa"),
    ]):
        ax = fig.add_subplot(gs[0, idx_p + 1])
        sc = ax.scatter(centers[mid_mask, 0], centers[mid_mask, 2], c=gdata[key][mid_mask], cmap="inferno", s=58, marker="s", vmin=0, vmax=vmax)
        # Highlight 3D penetrating arteriole diving at x=+0.16 mm
        ax.plot([0.16, 0.16], [-0.04, -1.60], color="#38BDF8", lw=2.2, ls="--", label="Penetrating Arteriole (160 um)")
        # Draw needle vector
        if idx_p == 0:
            n_u = np.array([0.242, 0.970])
            ax.plot([0.0, -0.22 * n_u[0]], [0.18, -0.22 * n_u[1]], color="#22C55E", lw=3.0, label="Gimbal-Aligned Needle")
        else:
            ax.plot([0.0, 0.0], [0.18, -0.22], color="#EF4444", lw=3.0, label="Unaligned Vertical Needle")
        ax.set_xlim(-0.48, 0.48)
        ax.set_ylim(-0.75, 0.22)
        ax.set_xlabel("x (mm)", fontsize=9)
        ax.set_ylabel("z (mm)", fontsize=9)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.legend(loc="lower left", fontsize=7.6)
        ax.grid(True, alpha=0.25)

    cbar = fig.colorbar(sc, ax=fig.axes[1:], shrink=0.86, pad=0.02)
    cbar.set_label("3D Von Mises Stress (kPa)", fontsize=9)
    fig.suptitle(
        f"Realistic Folded-Cortex 3D H8 FEM on {gres['device']} ({gres['num_h8_elements']} Conformal Elements, {gres['num_dofs']} DOFs, VRAM={gres['peak_vram_mb']} MB)",
        fontsize=12.8, fontweight="bold", y=1.01,
    )
    plt.savefig(out_path, bbox_inches="tight", dpi=240)
    plt.close(fig)


def render_fig11_all_sensors(phantom: Dict, vis: Dict, sensors: Dict, out_path: str):
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2), dpi=240)
    t = np.array(sensors["t_s"])
    summ = sensors["summary"]

    # Panel 1: 5-Cam Multi-Wavelength Composite Vision
    ax = axes[0, 0]
    ax.imshow(vis["rgb_composite"], extent=[-11, 11, -11, 11], origin="lower")
    ax.set_title(f"1. 5-Cam Multi-λ Vision (405/525/630 nm)\nStereo Error={vis['stereo_surface_rms_err_um']} um RMS | 525nm Contrast={vis['arterial_contrast_525nm']}", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("Cortical X (mm)", fontsize=8.8)
    ax.set_ylabel("Cortical Y (mm)", fontsize=8.8)

    # Panel 2: Coaxial 1310 nm SS-OCT 2D B-Scan (mid-insertion with penetrating vessel shadow!)
    ax = axes[0, 1]
    xs_o, zs_o, oct_db = generate_oct_bscan_frame(needle_tip_depth_mm=0.95, dimple_mm=0.04, pulsation_mm=0.02, seed=5)
    ax.imshow(oct_db, extent=[xs_o[0], xs_o[-1], zs_o[-1], zs_o[0]], aspect="auto", cmap="gray", vmin=0, vmax=38)
    ax.annotate("Pial Surface + CSF", xy=(-0.45, 0.12), xytext=(-0.64, 0.25), color="#4ADE80", fontsize=7.8, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#4ADE80", lw=1.0))
    ax.annotate("Arteriole Shadow", xy=(0.16, -1.1), xytext=(0.24, -1.55), color="#38BDF8", fontsize=7.8, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#38BDF8", lw=1.0))
    ax.annotate("W-25Re Needle", xy=(-0.22, -0.88), xytext=(-0.62, -1.35), color="#FACC15", fontsize=7.8, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#FACC15", lw=1.0))
    ax.set_title("2. Coaxial 1310 nm SS-OCT B-Scan (log-dB)\nCurved Gyrus, Penetrating Vessel Shadow & Needle", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("Lateral x (mm)", fontsize=8.8)
    ax.set_ylabel("Axial Depth z (mm)", fontsize=8.8)

    # Panel 3: 200 Hz OCT M-Scan vs Brain Pulsation
    ax = axes[0, 2]
    ax.plot(t, sensors["z_puls_um"], color="#E11D48", lw=2.0, label="True Folded Cortex Motion")
    ax.plot(t, sensors["oct_m_um"], color="#0284C7", lw=1.4, ls="--", label=f"200 Hz OCT M-Scan ({summ['oct_m_scan_noise_rms_um']} um noise)")
    ax.set_title("3. OCT 200 Hz M-Scan Brain Pulsation Tracking", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("Time (s)", fontsize=8.8)
    ax.set_ylabel("Surface Z (um)", fontsize=8.8)
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(True, alpha=0.35)

    # Panel 4: 0.01 mN Micro-Load Cell (with CSF Meniscus Pull-In + Pial Puncture)
    ax = axes[1, 0]
    ax.plot(t, sensors["load_cell_mn"], color="#7C3AED", lw=1.8, label="Load Cell Readout (24-bit ADC)")
    ax.axhline(0.0, color="#64748B", lw=0.8)
    ax.set_ylim(-0.12, 0.58)
    ax.annotate("CSF Capillary\nPull-in (-0.025 mN)", xy=(0.22, -0.025), xytext=(0.45, -0.095),
                arrowprops=dict(arrowstyle="->", color="#0284C7"), fontsize=7.6, color="#0369A1", fontweight="bold")
    ax.annotate(f"PAC Puncture\n({summ['load_cell_peak_mn']} mN)", xy=(0.36, summ["load_cell_peak_mn"]), xytext=(0.50, summ["load_cell_peak_mn"] * 0.85),
                arrowprops=dict(arrowstyle="->", color="#DC2626"), fontsize=7.6, color="#B91C1C", fontweight="bold")
    ax.set_title("4. 0.01 mN Load Cell (Meniscus + Puncture + Retract)", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("Time (s)", fontsize=8.8)
    ax.set_ylabel("Axial Force Fz (mN)", fontsize=8.8)
    ax.legend(loc="lower right", fontsize=7.8)
    ax.grid(True, alpha=0.35)

    # Panel 5: 1 kHz Electrochemical Impedance |Z|(t)
    ax = axes[1, 1]
    ax.semilogy(t, sensors["imp_kohm"], color="#D97706", lw=1.9, label="1 kHz IrOx Site |Z|")
    ax.text(0.08, 3500, "Air\n(>6 MOhm)", fontsize=7.6, fontweight="bold", color="#64748B")
    ax.text(0.24, 900, "CSF/PAC", fontsize=7.6, fontweight="bold", color="#B45309")
    ax.text(0.85, 130, f"In-Cortex Retained\n({summ['impedance_cortex_kohm']} kOhm)", fontsize=7.8, fontweight="bold", color="#059669")
    ax.set_title("5. 1 kHz Electrochemical Tissue-Transition Impedance", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("Time (s)", fontsize=8.8)
    ax.set_ylabel("Impedance |Z| (kOhm, log)", fontsize=8.8)
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(True, which="both", alpha=0.3)

    # Panel 6: Neural Electrophysiology (LFP + Layer IV/V Spikes) & Encoder Error
    ax = axes[1, 2]
    ax.plot(t, sensors["ephys_uv"], color="#10B981", lw=1.1, label=f"IrOx Ch#12 Layer V Spikes (SNR={summ['neural_spike_snr_db']} dB)")
    ax.set_title(f"6. Neural Recording + Encoder (SDE={summ['encoder_sde_rms_um']} um) / NTC ({summ['ntc_max_temp_c']} C)", fontsize=9.6, fontweight="bold")
    ax.set_xlabel("Time (s)", fontsize=8.8)
    ax.set_ylabel("Extracellular Voltage (uV)", fontsize=8.8)
    ax.legend(loc="lower left", fontsize=7.6)
    ax.grid(True, alpha=0.35)

    fig.suptitle("NeuroThread-R1 All-Sensor Observation Suite over Realistic Folded Sensorimotor Cortex", fontsize=14.0, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=240)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. 1080p Realistic-Brain Multi-Sensor Simulation Video (360 frames = 12 s)
# ---------------------------------------------------------------------------

_G_VID = None


def _init_vid_worker(bundle: Dict):
    global _G_VID
    _G_VID = bundle


def _render_sensor_video_frame(fi: int) -> int:
    b = _G_VID
    n_f = b["n_frames"]
    t_arr = np.array(b["t_s"])
    depth_arr = np.array(b["depth_mm"])
    puls_arr = np.array(b["z_puls_um"])
    lc_arr = np.array(b["load_cell_mn"])
    imp_arr = np.array(b["imp_kohm"])
    eph_arr = np.array(b["ephys_uv"])

    k_cur = min(len(t_arr) - 1, max(1, int(fi / (n_f - 1) * (len(t_arr) - 1))))
    tk = float(t_arr[k_cur])
    dz = float(depth_arr[k_cur])
    pz_mm = float(puls_arr[k_cur]) * 1e-3
    dmp_mm = max(0.0, -dz) if (tk >= 0.25 and tk < 0.37) else 0.0
    tip_depth_vis = max(-0.25, -dz) if tk < 1.20 else max(-0.25, -dz)

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor="#0B1120")
    gs = GridSpec(2, 2, width_ratios=[1.0, 1.15], height_ratios=[1.05, 1.0], wspace=0.16, hspace=0.24,
                  left=0.05, right=0.97, top=0.89, bottom=0.06)

    if tk < 0.25:
        st_txt, st_col = "CSF MENISCUS & OCT LOCK", "#38BDF8"
    elif tk < 0.37:
        st_txt, st_col = "14° GYRAL PAC DIMPLING", "#F59E0B"
    elif tk < 0.46:
        st_txt, st_col = "PAC RUPTURE (dF/dt TRIGGER)", "#EF4444"
    elif tk < 1.20:
        st_txt, st_col = "LAYER V BETZ INSERTION + SPIKES", "#0EA5E9"
    else:
        st_txt, st_col = "NEEDLE RETRACT / THREAD RECORDING", "#10B981"

    fig.text(0.05, 0.945, "NeuroThread-R1  |  Realistic Folded Brain & All-Sensor Observation Simulation", color="#F8FAFC", fontsize=14.5, fontweight="bold", va="center")
    fig.text(0.97, 0.945, f"{st_txt}   [t={tk:4.2f}s | z={-dz:+.2f}mm]", color=st_col, fontsize=11.0, fontweight="bold", ha="right", va="center",
             bbox=dict(boxstyle="round,pad=0.35", fc="#0F172A", ec=st_col, lw=1.6))

    # Top-Left: Multi-Wavelength 5-Camera View + Target Crosshair
    ax1 = fig.add_subplot(gs[0, 0], facecolor="#020617")
    ax1.imshow(b["rgb"], extent=[-11, 11, -11, 11], origin="lower")
    ax1.scatter([-2.8], [0.5], s=140, facecolors="none", edgecolors="#22C55E", lw=2.2, label="M1 Gyrus Target (650 um Vessel Clearance)")
    ax1.plot([-4.2, -1.4], [0.5, 0.5], color="#22C55E", lw=1.0)
    ax1.plot([-2.8, -2.8], [-0.9, 1.9], color="#22C55E", lw=1.0)
    ax1.set_title("1. 5-Camera Multi-λ View (405/525/630 nm) over Folded M1 Gyrus", color="#F8FAFC", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Cortical X (mm)", color="#CBD5E1", fontsize=9)
    ax1.set_ylabel("Cortical Y (mm)", color="#CBD5E1", fontsize=9)
    ax1.tick_params(colors="#CBD5E1", labelsize=8)
    ax1.legend(loc="lower left", facecolor="#0F172A", labelcolor="#F8FAFC", fontsize=8)

    # Top-Right: Live 1310 nm SS-OCT B-Scan
    ax2 = fig.add_subplot(gs[0, 1], facecolor="#020617")
    xs_o, zs_o, oct_db = generate_oct_bscan_frame(
        needle_tip_depth_mm=tip_depth_vis, dimple_mm=dmp_mm, pulsation_mm=pz_mm, seed=fi + 10
    )
    ax2.imshow(oct_db, extent=[xs_o[0], xs_o[-1], zs_o[-1], zs_o[0]], aspect="auto", cmap="inferno", vmin=0, vmax=38)
    ax2.axvline(0.16, color="#38BDF8", lw=1.0, ls=":", alpha=0.8)
    ax2.text(0.18, -1.95, "Penetrating Arteriole Shadow", color="#7DD3FC", fontsize=8.5, fontweight="bold")
    ax2.set_title("2. Live 1310 nm SS-OCT B-Scan (Curved PAC, Arteriole Shadow & Moving Needle)", color="#F8FAFC", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Lateral x (mm)", color="#CBD5E1", fontsize=9)
    ax2.set_ylabel("Depth z (mm)", color="#CBD5E1", fontsize=9)
    ax2.tick_params(colors="#CBD5E1", labelsize=8)

    # Bottom-Left: 0.01 mN Load Cell + 1 kHz Impedance Dual Trace
    ax3 = fig.add_subplot(gs[1, 0], facecolor="#0F172A")
    ax3_r = ax3.twinx()
    ax3.plot(t_arr, lc_arr, color="#334155", lw=1.1, ls=":")
    ax3.plot(t_arr[:k_cur + 1], lc_arr[:k_cur + 1], color="#A855F7", lw=2.3, label="Load Cell Fz (mN)")
    ax3_r.semilogy(t_arr[:k_cur + 1], imp_arr[:k_cur + 1], color="#F59E0B", lw=1.8, label="1 kHz Impedance |Z| (kOhm)")
    ax3.set_xlim(0.0, 1.42)
    ax3.set_ylim(-0.12, 0.62)
    ax3_r.set_ylim(80, 9000)
    ax3.set_xlabel("Cycle Time (s)", color="#CBD5E1", fontsize=9)
    ax3.set_ylabel("Force Fz (mN)", color="#C084FC", fontsize=9)
    ax3_r.set_ylabel("|Z| (kOhm, log)", color="#FBBF24", fontsize=9)
    ax3.tick_params(colors="#CBD5E1", labelsize=8)
    ax3_r.tick_params(colors="#FBBF24", labelsize=8)
    ax3.grid(True, color="#1E293B", lw=0.7)
    ax3.set_title("3. Micro-Load Cell (0.01 mN) & Electrochemical Impedance Transition", color="#F8FAFC", fontsize=11, fontweight="bold")

    # Bottom-Right: Live Neural Electrophysiology (LFP + Layer V Spikes) & OCT M-Scan Error
    gs_br = gs[1, 1].subgridspec(2, 1, hspace=0.45)
    ax4a = fig.add_subplot(gs_br[0, 0], facecolor="#0F172A")
    ax4b = fig.add_subplot(gs_br[1, 0], facecolor="#0F172A")

    ax4a.plot(t_arr[:k_cur + 1], eph_arr[:k_cur + 1], color="#10B981", lw=1.2, label="IrOx Ch#12 Layer V Spikes (-118 uV, 20.2 dB SNR)")
    ax4a.set_xlim(0.0, 1.42)
    ax4a.set_ylim(-145, 75)
    ax4a.set_ylabel("Ephys (uV)", color="#34D399", fontsize=8.5)
    ax4a.tick_params(colors="#CBD5E1", labelsize=7.5)
    ax4a.grid(True, color="#1E293B")
    ax4a.legend(loc="lower left", facecolor="#020617", labelcolor="#F8FAFC", fontsize=7.5)
    ax4a.set_title("4A. Live Neural Recording (IrOx Ch#12)", color="#F8FAFC", fontsize=10.2, fontweight="bold")

    oct_arr = np.array(b["oct_m_um"])
    ax4b.plot(t_arr[:k_cur + 1], puls_arr[:k_cur + 1], color="#FB7185", lw=1.8, label="Brain Pulsation (um)")
    ax4b.plot(t_arr[:k_cur + 1], oct_arr[:k_cur + 1], color="#38BDF8", lw=1.3, ls="--", label="200 Hz OCT M-Scan (3.2 um noise)")
    ax4b.set_xlim(0.0, 1.42)
    ax4b.set_ylim(-100, 340)
    ax4b.set_xlabel("Cycle Time (s)", color="#CBD5E1", fontsize=8.5)
    ax4b.set_ylabel("Z Motion (um)", color="#CBD5E1", fontsize=8.5)
    ax4b.tick_params(colors="#CBD5E1", labelsize=7.5)
    ax4b.grid(True, color="#1E293B")
    ax4b.legend(loc="upper right", facecolor="#020617", labelcolor="#F8FAFC", fontsize=7.5)
    ax4b.set_title("4B. 200 Hz OCT Brain-Surface Motion Observation", color="#F8FAFC", fontsize=10.2, fontweight="bold")

    plt.savefig(os.path.join(b["frame_dir"], f"frame_{fi:04d}.png"), dpi=100, facecolor="#0B1120")
    plt.close(fig)
    return fi


def render_sensor_video(phantom: Dict, vis: Dict, sensors: Dict, out_mp4: str):
    t0 = time.time()
    frame_dir = os.path.join("outputs", "_sensor_video_frames")
    if os.path.exists(frame_dir):
        shutil.rmtree(frame_dir)
    os.makedirs(frame_dir, exist_ok=True)

    n_frames = 360  # 12.0 s @ 30 fps
    bundle = {
        "n_frames": n_frames,
        "frame_dir": frame_dir,
        "rgb": vis["rgb_composite"],
        "t_s": sensors["t_s"],
        "depth_mm": sensors["depth_mm"],
        "z_puls_um": sensors["z_puls_um"],
        "oct_m_um": sensors["oct_m_um"],
        "load_cell_mn": sensors["load_cell_mn"],
        "imp_kohm": sensors["imp_kohm"],
        "ephys_uv": sensors["ephys_uv"],
    }
    n_workers = min(8, max(2, (os.cpu_count() or 4) - 2))
    print(f"Rendering {n_frames} sensor-observation frames using {n_workers} workers...")
    with mp.Pool(processes=n_workers, initializer=_init_vid_worker, initargs=(bundle,)) as pool:
        for cnt, _ in enumerate(pool.imap_unordered(_render_sensor_video_frame, range(n_frames), chunksize=8), 1):
            if cnt % 90 == 0 or cnt == n_frames:
                print(f"  Rendered {cnt}/{n_frames} frames ({time.time() - t0:.1f}s)")

    subprocess.run([
        "ffmpeg", "-y", "-framerate", "30",
        "-i", os.path.join(frame_dir, "frame_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
        out_mp4,
    ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print(f"Encoded {out_mp4} in {time.time() - t0:.1f}s!")


def main():
    os.makedirs("outputs", exist_ok=True)
    phantom = build_realistic_brain_surface_phantom()
    vis = simulate_5cam_multiwavelength_vision(phantom)
    sensors = simulate_all_sensors_time_series("outputs/fem_tissue_snapshots.npz")

    if os.path.exists("outputs/gpu_realistic_cortex_results.json"):
        render_fig10_realistic_gpu(
            phantom,
            "outputs/gpu_realistic_cortex_results.json",
            "outputs/gpu_realistic_cortex_field.npz",
            "outputs/fig10_realistic_folded_brain_gpu_fem.png",
        )
    render_fig11_all_sensors(phantom, vis, sensors, "outputs/fig11_all_sensors_observation_suite.png")

    sensor_summary = {
        "vision_5cam_multi_wavelength": {
            "wavelengths_nm": [405, 525, 630],
            "stereo_surface_rms_err_um": vis["stereo_surface_rms_err_um"],
            "arterial_contrast_525nm": vis["arterial_contrast_525nm"],
            "arterial_contrast_630nm": vis["arterial_contrast_630nm"],
        },
        **sensors["summary"],
    }
    with open("outputs/all_sensors_metrics.json", "w", encoding="utf-8") as f:
        json.dump(sensor_summary, f, indent=2, ensure_ascii=False)

    render_sensor_video(phantom, vis, sensors, "outputs/neurothread_r1_realistic_brain_sensors_video.mp4")


if __name__ == "__main__":
    main()
