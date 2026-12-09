"""
NeuroThread-R1: 1080p 4-Quadrant Full-System, Drivetrain, End-Effector & FEM Video
====================================================================================
Renders a 1920x1080, 30 fps, 16.0 s (480 frames) H.264 MP4 animation driven directly
by verified FEM & control data:
  - Top-Left (Q1): Animated 3D NeuroThread-R1 C-Gantry, X/Y/Z Direct-Drive Stages,
                   2-Axis Cortical Gimbal, 5-Cam/OCT Scan Cones & Pulsating Brain
  - Bottom-Left (Q2): Animated End-Effector & Drivetrain Cutaway (8.2g VCA + Ti Flexure,
                      0.01 mN Load Cell, Coaxial Zp/θp Pincher, DLC Collar, W-25Re Needle)
  - Top-Right (Q3): Real Deformed 2D Axisymmetric Nonlinear FEM Mesh & Von Mises Stress
  - Bottom-Right (Q4): Live FEM Fz(z) Force-Depth Signature + 2 kHz OCT Brain-Pulsation
                       Compensation Trace + Dynamic 6-Stage HUD Telemetry
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import time
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import PolyCollection
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


_G_DATA = None


def _init_worker(shared_bundle: Dict):
    global _G_DATA
    _G_DATA = shared_bundle


def _box_verts(center, size, rot_y_rad=0.0):
    cx, cy, cz = center
    dx, dy, dz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    v = np.array([
        [-dx, -dy, -dz], [dx, -dy, -dz], [dx, dy, -dz], [-dx, dy, -dz],
        [-dx, -dy, dz],  [dx, -dy, dz],  [dx, dy, dz],  [-dx, dy, dz],
    ], dtype=np.float64)
    if abs(rot_y_rad) > 1e-6:
        c, s = math.cos(rot_y_rad), math.sin(rot_y_rad)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        v = v @ R.T
    v += np.array([cx, cy, cz])
    return [
        [v[0], v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]],
        [v[0], v[1], v[5], v[4]], [v[2], v[3], v[7], v[6]],
        [v[1], v[2], v[6], v[5]], [v[3], v[0], v[4], v[7]],
    ]


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(1e-9, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _compute_timeline_state(fi: int, n_frames: int, d: Dict) -> Dict:
    """Map frame index (0..479 -> 0.0..16.0 s) across the 6 synchronized surgical stages."""
    t_vid = fi / 30.0
    z_tip_arr = d["z_tip"]
    force_arr = d["forces"]
    dimple_arr = d["dimples"]
    n_fem = len(z_tip_arr)
    idx_deep = d["idx_deep"]
    idx_punc = d["idx_punc"]

    # Brain cardiac + respiratory pulsation (1.2 Hz + 0.25 Hz)
    puls_um = 140.0 * math.sin(2.0 * math.pi * 1.20 * t_vid) + 180.0 * math.sin(2.0 * math.pi * 0.25 * t_vid)

    # Defaults
    stage_num = 1
    stage_title = "STAGE 1: MACRO X-Y TSP TRANSIT & GIMBAL ALIGN"
    stage_col = "#38BDF8"
    x_stage, y_stage, z_macro = 0.0, 0.0, 0.0
    gimbal_deg = 0.0
    fem_s = 0.0
    zn_ee_mm = 1.2
    zp_ee_mm = 1.2
    theta_p_deg = 0.0
    leff_mm = 2.6
    thread_attached = True
    collar_engaged = False

    if t_vid < 2.5:
        # Stage 1: Macro X-Y transit along TSP path & Gimbal normal alignment
        s = _smoothstep(0.0, 2.3, t_vid)
        stage_num = 1
        stage_title = "STAGE 1: MACRO X-Y TSP TRANSIT & 2-AXIS GIMBAL ALIGN"
        stage_col = "#38BDF8"
        x_stage = -45.0 * (1.0 - s)
        y_stage = -35.0 * (1.0 - s)
        z_macro = 18.0 * (1.0 - s)
        gimbal_deg = 12.0 * (1.0 - s)
        fem_s = 0.0
        zn_ee_mm = 1.2
        zp_ee_mm = 1.2
        theta_p_deg = 0.0
        leff_mm = 2.6
    elif t_vid < 4.5:
        # Stage 2: Pincher peels thread, hooks loop, DLC collar locks L_eff=1.45 mm
        s = _smoothstep(2.5, 4.4, t_vid)
        stage_num = 2
        stage_title = "STAGE 2: PINCHER LOOP CAPTURE & ANTI-BUCKLING LOCK"
        stage_col = "#F59E0B"
        fem_s = 0.0
        zn_ee_mm = 1.2 - 1.2 * _smoothstep(3.4, 4.4, t_vid)
        zp_ee_mm = 1.2 - 2.65 * s
        theta_p_deg = 25.0 * math.sin(math.pi * min(1.0, s * 1.1))
        leff_mm = 2.6 - 1.15 * s
        collar_engaged = s > 0.55
    elif t_vid < 7.5:
        # Stage 3: Pre-puncture pial dimpling (fem_s: 0 -> idx_punc - 1)
        s = (t_vid - 4.5) / 3.0
        stage_num = 3
        stage_title = "STAGE 3: PRE-PUNCTURE PIAL DIMPLING & OCT TRACKING"
        stage_col = "#FB923C"
        fem_s = s * max(1, idx_punc - 0.3)
        zn_ee_mm = float(np.interp(fem_s, np.arange(n_fem), z_tip_arr))
        zp_ee_mm = -1.45
        leff_mm = 1.45
        collar_engaged = True
    elif t_vid < 9.0:
        # Stage 4: Pial rupture & sharp puncture force drop (idx_punc - 0.3 -> idx_punc + 2.5)
        s = (t_vid - 7.5) / 1.5
        stage_num = 4
        stage_title = "STAGE 4: COHESIVE PIAL RUPTURE & dF/dt DETECTION"
        stage_col = "#EF4444"
        fem_s = (idx_punc - 0.3) + s * 2.8
        zn_ee_mm = float(np.interp(fem_s, np.arange(n_fem), z_tip_arr))
        zp_ee_mm = -1.45 + 1.45 * _smoothstep(0.3, 1.0, s)
        leff_mm = 1.45
        collar_engaged = True
    elif t_vid < 13.0:
        # Stage 5: Deep 3.0 mm cortical insertion (idx_punc + 2.5 -> idx_deep)
        s = (t_vid - 9.0) / 4.0
        stage_num = 5
        stage_title = "STAGE 5: DEEP 3.0 mm CORTICAL INSERTION (min J=0.554)"
        stage_col = "#0EA5E9"
        fem_s = (idx_punc + 2.5) + s * (idx_deep - (idx_punc + 2.5))
        zn_ee_mm = float(np.interp(fem_s, np.arange(n_fem), z_tip_arr))
        zp_ee_mm = 0.0
        leff_mm = 1.45 + 1.55 * s
        collar_engaged = True
    else:
        # Stage 6: Rotary release (theta_p=-65 deg), needle retraction, thread retained
        s = (t_vid - 13.0) / 3.0
        stage_num = 6
        stage_title = "STAGE 6: ROTARY LOOP RELEASE & ZERO-BACKLASH RETRACT"
        stage_col = "#10B981"
        s_ret = _smoothstep(0.18, 0.92, s)
        fem_s = idx_deep + s_ret * (n_fem - 1 - idx_deep)
        zn_ee_mm = float(np.interp(fem_s, np.arange(n_fem), z_tip_arr)) + 1.0 * _smoothstep(0.85, 1.0, s)
        zp_ee_mm = 1.8 * _smoothstep(0.0, 0.35, s)
        theta_p_deg = -65.0 * math.sin(math.pi * min(1.0, s / 0.45)) if s < 0.45 else 0.0
        leff_mm = 2.8
        thread_attached = s < 0.18
        collar_engaged = False

    i0 = min(n_fem - 1, max(0, int(math.floor(fem_s))))
    i1 = min(n_fem - 1, i0 + 1)
    w = fem_s - i0
    zt_fem = float((1.0 - w) * z_tip_arr[i0] + w * z_tip_arr[i1])
    fz_fem = float((1.0 - w) * force_arr[i0] + w * force_arr[i1])
    dmp_fem = float((1.0 - w) * dimple_arr[i0] + w * dimple_arr[i1])
    u_fem = (1.0 - w) * d["u_all"][i0] + w * d["u_all"][i1]
    vm_fem = (1.0 - w) * d["vm_all"][i0] + w * d["vm_all"][i1]

    return {
        "t_vid": t_vid,
        "stage_num": stage_num,
        "stage_title": stage_title,
        "stage_col": stage_col,
        "x_stage": x_stage,
        "y_stage": y_stage,
        "z_macro": z_macro,
        "gimbal_deg": gimbal_deg,
        "puls_um": puls_um,
        "fem_s": fem_s,
        "i0": i0,
        "zt_fem": zt_fem,
        "fz_fem": fz_fem,
        "dmp_fem": dmp_fem,
        "u_fem": u_fem,
        "vm_fem": vm_fem,
        "zn_ee_mm": zn_ee_mm,
        "zp_ee_mm": zp_ee_mm,
        "theta_p_deg": theta_p_deg,
        "leff_mm": leff_mm,
        "thread_attached": thread_attached,
        "collar_engaged": collar_engaged,
    }


def _render_single_frame(fi: int) -> int:
    d = _G_DATA
    st = _compute_timeline_state(fi, d["n_frames"], d)

    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.unicode_minus": False,
    })

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor="#0B1120")
    gs = GridSpec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[1.06, 1.0], wspace=0.14, hspace=0.22,
                  left=0.04, right=0.97, top=0.88, bottom=0.06)

    # Top Title Banner + Dynamic Stage Badge (generous horizontal separation)
    fig.text(
        0.04, 0.945,
        "NeuroThread-R1  |  8-Axis Robot, End-Effector & Nonlinear FEM",
        color="#F8FAFC", fontsize=14.5, fontweight="bold", va="center",
    )
    fig.text(
        0.965, 0.945,
        f"{st['stage_title']}   [t = {st['t_vid']:5.2f} / 16.00 s]",
        color=st["stage_col"], fontsize=10.8, fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.35", fc="#0F172A", ec=st["stage_col"], lw=1.6),
    )

    # =========================================================================
    # Q1 (Top-Left): Animated 3D Robot Gantry + Stages + Gimbal + Pulsating Brain
    # =========================================================================
    ax3d = fig.add_subplot(gs[0, 0], projection="3d", facecolor="#0F172A")
    xs, ys, zm = st["x_stage"], st["y_stage"], st["z_macro"]
    g_rad = math.radians(st["gimbal_deg"])
    puls_vis = st["puls_um"] * 0.015  # amplified slightly for 3D visual clarity (~2-3 mm)

    # Base & Columns (stationary granite + dual C-gantry)
    for ctr, sz, col, al in [
        ((0, 0, -135), (440, 420, 22), "#334155", 0.92),
        ((-180, 165, 45), (46, 52, 340), "#475569", 0.88),
        ((180, 165, 45), (46, 52, 340), "#475569", 0.88),
        ((0, 165, 195), (410, 68, 44), "#64748B", 0.90),
    ]:
        ax3d.add_collection3d(Poly3DCollection(_box_verts(ctr, sz), facecolors=col, edgecolors="#0F172A", linewidths=0.4, alpha=al))

    # Moving X-Bridge, Y-Carriage, Z-Column + 95% Air Counterbalance
    ax3d.add_collection3d(Poly3DCollection(_box_verts((xs, 72, 185), (84, 240, 34), 0.0), facecolors="#94A3B8", edgecolors="#0F172A", linewidths=0.4, alpha=0.88))
    ax3d.add_collection3d(Poly3DCollection(_box_verts((xs, ys, 160), (86, 86, 40), 0.0), facecolors="#0284C7", edgecolors="#E0F2FE", linewidths=0.5, alpha=0.92))
    ax3d.add_collection3d(Poly3DCollection(_box_verts((xs, ys + 14, 108 + zm), (50, 52, 118), 0.0), facecolors="#CBD5E1", edgecolors="#0F172A", linewidths=0.4, alpha=0.90))
    # Tilting 2-axis gimbal + optical turret + VCA head
    z_gimb = 44 + zm + st["puls_um"] * 0.008  # tracks pulsation!
    ax3d.add_collection3d(Poly3DCollection(_box_verts((xs, ys, z_gimb), (70, 70, 18), g_rad), facecolors="#F59E0B", edgecolors="#FEF3C7", linewidths=0.5, alpha=0.92))
    ax3d.add_collection3d(Poly3DCollection(_box_verts((xs, ys, z_gimb - 22), (48, 48, 22), g_rad), facecolors="#1E293B", edgecolors="#38BDF8", linewidths=0.5, alpha=0.92))

    # Needle extending from optical turret
    tip_dx = 46.0 * math.sin(g_rad)
    tip_dz = 46.0 * math.cos(g_rad) - st["zn_ee_mm"] * 3.5
    ax3d.plot([xs, xs + tip_dx], [ys, ys], [z_gimb - 32, z_gimb - 32 - tip_dz], color="#38BDF8", lw=2.4)
    # OCT green scan cone
    for ang in (0.0, 1.57, 3.14, 4.71):
        ax3d.plot([xs + 22 * math.cos(ang), xs], [ys + 22 * math.sin(ang), ys], [z_gimb - 30, -64 + puls_vis], color="#22C55E", lw=0.8, ls=":", alpha=0.75)

    # Pulsating Brain Hemisphere + Craniotomy Ring
    ax3d.plot_surface(d["Xb"], d["Yb"], d["Zb"] + puls_vis, color="#FB7185", alpha=0.70, linewidth=0.15, edgecolor="#FECDD3")

    ax3d.set_xlim(-225, 225)
    ax3d.set_ylim(-215, 215)
    ax3d.set_zlim(-145, 245)
    ax3d.set_xlabel("X (mm)", color="#94A3B8", fontsize=8)
    ax3d.set_ylabel("Y (mm)", color="#94A3B8", fontsize=8)
    ax3d.set_zlabel("Z (mm)", color="#94A3B8", fontsize=8)
    ax3d.tick_params(colors="#94A3B8", labelsize=7)
    ax3d.view_init(elev=22, azim=-46 + 10.0 * math.sin(0.25 * st["t_vid"]))
    ax3d.set_title("1. Full 8-Axis Direct-Drive Structure & OCT Workspace", color="#F8FAFC", fontsize=11.5, fontweight="bold", pad=4)

    # =========================================================================
    # Q2 (Bottom-Left): Animated End-Effector & Drivetrain Cutaway
    # =========================================================================
    ax_ee = fig.add_subplot(gs[1, 0], facecolor="#020617")
    ax_ee.set_xlim(-110, 110)
    ax_ee.set_ylim(-55, 115)
    ax_ee.axis("off")
    ax_ee.set_title("2. Sterile Quick-Swap End-Effector & Pincher Actuation", color="#F8FAFC", fontsize=11.5, fontweight="bold", pad=6)

    # 3-Ball Kinematic Mount (top stationary datum)
    ax_ee.add_patch(patches.Rectangle((-52, 98), 104, 11, facecolor="#1E293B", edgecolor="#38BDF8", lw=1.2))
    for bx in (-36, 0, 36):
        ax_ee.add_patch(patches.Circle((bx, 97), 3.0, facecolor="#94A3B8", edgecolor="#F8FAFC", lw=0.7))
    ax_ee.text(0, 103.5, "3-Ball Kinematic Quick-Swap (4.2 s, ±2.5 um)", color="#E0F2FE", ha="center", va="center", fontsize=8.0, fontweight="bold")

    # Moving VCA carriage offset in visual mm*8 scale
    vca_dy = st["zn_ee_mm"] * 7.5
    zp_dy = st["zp_ee_mm"] * 7.5

    # Ti-6Al-4V Parallel Flexure Arms (deflect dynamically with vca_dy!)
    for fy in (76, 58):
        ax_ee.plot([-54, -28], [fy, fy + vca_dy * 0.45], color="#38BDF8", lw=2.2)
        ax_ee.plot([54, 28], [fy, fy + vca_dy * 0.45], color="#38BDF8", lw=2.2)
    ax_ee.add_patch(patches.Rectangle((-58, 50), 6, 36, facecolor="#334155", edgecolor="#64748B"))
    ax_ee.add_patch(patches.Rectangle((52, 50), 6, 36, facecolor="#334155", edgecolor="#64748B"))
    ax_ee.text(-62, 68, "Ti-6Al-4V\nFlexure\nGuide", color="#7DD3FC", ha="right", va="center", fontsize=7.6)

    # Moving-Coil VCA Body + Load Cell
    ax_ee.add_patch(patches.Rectangle((-28, 48 + vca_dy * 0.45), 56, 34, facecolor="#0369A1", edgecolor="#BAE6FD", lw=1.3))
    ax_ee.text(0, 65 + vca_dy * 0.45, f"8.2g VCA (Zn)\n{st['zn_ee_mm']:+.2f} mm", color="#FFFFFF", ha="center", va="center", fontsize=8.2, fontweight="bold")
    ax_ee.add_patch(patches.Rectangle((-18, 37 + vca_dy * 0.45), 36, 9, facecolor="#6D28D9", edgecolor="#DDD6FE", lw=1.0))
    ax_ee.text(0, 41.5 + vca_dy * 0.45, f"Load Cell: {st['fz_fem']:+.3f} mN", color="#F5F3FF", ha="center", va="center", fontsize=7.3, fontweight="bold")

    # Cortical surface & pia layer at y = -22 (pulsating slightly)
    y_pia = -22.0 - st["dmp_fem"] * 0.045 + st["puls_um"] * 0.012
    ax_ee.add_patch(patches.Rectangle((-108, -54), 216, 32, facecolor="#881337", alpha=0.45, edgecolor="none"))
    xs_surf = np.linspace(-108, 108, 120)
    ys_surf = -22.0 - st["dmp_fem"] * 0.045 * np.exp(-(xs_surf / 18.0) ** 2) + st["puls_um"] * 0.012
    ax_ee.plot(xs_surf, ys_surf, color="#FDA4AF", lw=2.4)
    ax_ee.text(-104, -46, "Brain Cortex & 25 um Pia Mater", color="#FECDD3", fontsize=8.0)

    # Stepped W-25Re Needle (moving with vca_dy)
    y_tip_ee = -22.0 + vca_dy
    ax_ee.plot([0, 0], [37 + vca_dy * 0.45, y_tip_ee], color="#E2E8F0", lw=3.0, zorder=5)
    ax_ee.scatter([0], [y_tip_ee], color="#38BDF8", s=24, zorder=6)

    # Pincher Zp/θp Drive + Sliding DLC Anti-Buckling Collar
    y_collar = -4.0 if st["collar_engaged"] else (4.0 + zp_dy * 0.35)
    ax_ee.add_patch(patches.Rectangle((-11, y_collar), 22, 7, facecolor="#F59E0B" if st["collar_engaged"] else "#475569", edgecolor="#FEF3C7", lw=1.0, zorder=6))
    ax_ee.text(-16, y_collar + 3.5, f"DLC Collar\nL_eff={st['leff_mm']:.2f} mm", color="#FDE68A" if st["collar_engaged"] else "#94A3B8", ha="right", va="center", fontsize=7.6, fontweight="bold")

    # Pincher wire (shifts laterally with rotary angle theta_p)
    x_pinch_tip = 5.0 + 11.0 * math.sin(math.radians(st["theta_p_deg"]))
    ax_ee.plot([14, 10, x_pinch_tip], [36 + zp_dy * 0.35, 10 + zp_dy * 0.4, y_tip_ee + 6.0], color="#FACC15", lw=2.2, zorder=6)
    ax_ee.text(46, 12, f"Pincher Zp/θp\nθp={st['theta_p_deg']:+.0f}°", color="#FEF08A", fontsize=7.8, fontweight="bold")

    # Flexible 4x16 um Polyimide Thread (golden curve)
    y_th_bot = min(y_tip_ee + 1.5, -22.0 + min(0.0, st["zt_fem"]) * 7.5) if st["stage_num"] >= 3 else (y_tip_ee + 1.5)
    if st["stage_num"] == 6:
        y_th_bot = -44.5  # anchored deep in cortex!
    ax_ee.plot([42, 24, 9, 2.5 if st["thread_attached"] else 4.0], [52, 26, 2, y_th_bot], color="#FBBF24", lw=2.4, zorder=7)
    ax_ee.add_patch(patches.Ellipse((2.5 if st["thread_attached"] else 4.0, y_th_bot + 1.5), 4.5, 7.0, fill=False, edgecolor="#FDE047", lw=1.8, zorder=7))
    ax_ee.text(64, 52, "4x16 um\nPolyimide\nThread", color="#FDE68A", fontsize=7.6, fontweight="bold")

    # =========================================================================
    # Q3 (Top-Right): Live Axisymmetric Nonlinear FEM Deformed Stress Field
    # =========================================================================
    ax_fem = fig.add_subplot(gs[0, 1], facecolor="#020617")
    def_coords = d["coords"] + st["u_fem"].reshape(-1, 2)
    polys_pos = def_coords[d["elems"]]
    polys_neg = polys_pos.copy()
    polys_neg[:, :, 0] *= -1.0
    all_polys = np.concatenate([polys_neg, polys_pos], axis=0)
    all_vals = np.concatenate([st["vm_fem"], st["vm_fem"]], axis=0)

    pc = PolyCollection(all_polys, array=all_vals, cmap="inferno", clim=(0.0, 220.0), edgecolors="#1E293B", linewidths=0.16)
    ax_fem.add_collection(pc)

    # Overlay W-25Re Needle & Polyimide Thread inside FEM view
    zt = st["zt_fem"] if st["stage_num"] >= 3 else 0.14 - st["zn_ee_mm"] * 0.10
    if st["stage_num"] < 3:
        zt = max(0.02, 0.14 - (1.2 - st["zn_ee_mm"]) * 0.10)
    z_n_pts = np.linspace(zt, 0.36, 24)
    r_n_pts = np.minimum(0.012, 0.0015 + (z_n_pts - zt) * math.tan(math.radians(12.0)))
    ax_fem.fill(np.concatenate([-r_n_pts[::-1], r_n_pts]), np.concatenate([z_n_pts[::-1], z_n_pts]),
                facecolor="#38BDF8", edgecolor="#F8FAFC", lw=0.9, alpha=0.92, zorder=6)

    if st["stage_num"] >= 3:
        th_bot = -3.00 if st["stage_num"] == 6 else min(0.0, zt + 0.02)
        if th_bot < -0.02:
            ax_fem.plot([0.009, 0.009], [th_bot, 0.36], color="#FACC15", lw=2.4, zorder=7)

    ax_fem.axhline(0.0, color="#64748B", lw=0.8, ls="--")
    ax_fem.set_xlim(-0.36, 0.36)
    ax_fem.set_ylim(-3.30, 0.25)
    ax_fem.set_xlabel("Radial r (mm)", color="#CBD5E1", fontsize=9)
    ax_fem.set_ylabel("Cortical Depth z (mm)", color="#CBD5E1", fontsize=9)
    ax_fem.tick_params(colors="#CBD5E1", labelsize=8)
    ax_fem.set_title(
        f"3. Nonlinear FEM Stress Field (Dimple={st['dmp_fem']:.1f} um | Peak={float(np.max(st['vm_fem'])):.1f} kPa)",
        color="#F8FAFC", fontsize=11.5, fontweight="bold", pad=6,
    )
    cbar = fig.colorbar(pc, ax=ax_fem, shrink=0.88, pad=0.02)
    cbar.set_label("Von Mises Stress (kPa)", color="#CBD5E1", fontsize=8.5)
    cbar.ax.tick_params(colors="#CBD5E1", labelsize=7.5)

    # =========================================================================
    # Q4 (Bottom-Right): Split Live Force-Depth Curve + 2 kHz OCT Control Trace
    # =========================================================================
    gs_q4 = gs[1, 1].subgridspec(2, 1, hspace=0.42)
    ax_f = fig.add_subplot(gs_q4[0, 0], facecolor="#0F172A")
    ax_o = fig.add_subplot(gs_q4[1, 0], facecolor="#0F172A")

    z_d = -d["z_tip"]
    f_d = d["forces"]
    idx_deep = d["idx_deep"]
    ax_f.plot(z_d[: idx_deep + 1], f_d[: idx_deep + 1], color="#334155", lw=1.5, ls=":")
    ax_f.plot(z_d[idx_deep:], f_d[idx_deep:], color="#334155", lw=1.3, ls=":")
    i0 = st["i0"]
    if st["stage_num"] >= 3:
        if i0 <= idx_deep:
            ax_f.plot(z_d[: i0 + 1], f_d[: i0 + 1], color="#38BDF8", lw=2.5, label="FEM Insertion Fz(z)")
        else:
            ax_f.plot(z_d[: idx_deep + 1], f_d[: idx_deep + 1], color="#38BDF8", lw=1.8, alpha=0.55)
            ax_f.plot(z_d[idx_deep : i0 + 1], f_d[idx_deep : i0 + 1], color="#10B981", lw=2.5, label="FEM Retraction Drag")
        ax_f.scatter([-st["zt_fem"]], [st["fz_fem"]], color="#FACC15", s=65, edgecolor="#FFFFFF", zorder=6)
    ax_f.axhline(0, color="#475569", lw=0.7)
    ax_f.set_xlim(-0.05, 3.10)
    ax_f.set_ylim(-0.15, 0.65)
    ax_f.set_xlabel("Needle Depth (mm)", color="#CBD5E1", fontsize=8.5)
    ax_f.set_ylabel("Force Fz (mN)", color="#CBD5E1", fontsize=8.5)
    ax_f.tick_params(colors="#CBD5E1", labelsize=7.5)
    ax_f.grid(True, color="#1E293B", lw=0.7)
    ax_f.legend(loc="upper right", facecolor="#020617", labelcolor="#F8FAFC", fontsize=7.5)
    ax_f.set_title("4A. Real-Time FEM Axial Force-Depth Signature (Fp = 0.515 mN)", color="#F8FAFC", fontsize=10.5, fontweight="bold")

    # 4B: 2 kHz OCT Brain-Pulsation Tracking Error
    t_ctrl = d["t_ctrl"]
    k_ctrl = min(len(t_ctrl), max(2, int((st["t_vid"] / 16.0) * len(t_ctrl))))
    ax_o.plot(t_ctrl, d["z_cortex"], color="#334155", lw=1.2, ls=":")
    ax_o.plot(t_ctrl[:k_ctrl], d["z_cortex"][:k_ctrl], color="#FB7185", lw=1.9, label="Brain Pulsation (177.9 um RMS)")
    ax_o.plot(t_ctrl[:k_ctrl], d["err_ctrl"][:k_ctrl], color="#10B981", lw=2.0, label="Tracking Error (3.32 um RMS, -34.6 dB)")
    ax_o.set_xlim(0.0, float(t_ctrl[-1]))
    ax_o.set_ylim(-140, 360)
    ax_o.set_xlabel("Servo Cycle Time (s)", color="#CBD5E1", fontsize=8.5)
    ax_o.set_ylabel("Motion (um)", color="#CBD5E1", fontsize=8.5)
    ax_o.tick_params(colors="#CBD5E1", labelsize=7.5)
    ax_o.grid(True, color="#1E293B", lw=0.7)
    ax_o.legend(loc="upper right", facecolor="#020617", labelcolor="#F8FAFC", fontsize=7.5)
    ax_o.set_title("4B. 2 kHz Voice-Coil OCT Motion Compensation", color="#F8FAFC", fontsize=10.5, fontweight="bold")

    plt.savefig(os.path.join(d["frame_dir"], f"frame_{fi:04d}.png"), dpi=100, facecolor="#0B1120")
    plt.close(fig)
    return fi


def main():
    t0 = time.time()
    fem_data = np.load("outputs/fem_tissue_snapshots.npz")
    ctrl_data = np.load("outputs/planning_and_control.npz")

    z_tip = fem_data["d24_z_tip"]
    forces = fem_data["d24_force_mn"]
    idx_deep = int(np.argmin(z_tip))
    idx_punc = int(np.argmax(forces[: max(2, min(idx_deep, 41))]))

    # Brain hemisphere mesh (precomputed)
    u_th = np.linspace(0, 2 * math.pi, 26)
    u_ph = np.linspace(0, 0.45 * math.pi, 12)
    TH, PH = np.meshgrid(u_th, u_ph)
    R_b = 64.0
    Xb = R_b * np.sin(PH) * np.cos(TH)
    Yb = R_b * np.sin(PH) * np.sin(TH)
    Zb = -126.0 + R_b * np.cos(PH)

    frame_dir = os.path.join("outputs", "_full_video_frames")
    if os.path.exists(frame_dir):
        shutil.rmtree(frame_dir)
    os.makedirs(frame_dir, exist_ok=True)

    n_frames = 480  # 16.0 s @ 30 fps
    bundle = {
        "n_frames": n_frames,
        "frame_dir": frame_dir,
        "coords": fem_data["coords"],
        "elems": fem_data["elems"],
        "z_tip": z_tip,
        "forces": forces,
        "dimples": fem_data["d24_dimple_um"],
        "u_all": fem_data["d24_u"],
        "vm_all": fem_data["d24_vm"],
        "idx_deep": idx_deep,
        "idx_punc": idx_punc,
        "Xb": Xb,
        "Yb": Yb,
        "Zb": Zb,
        "t_ctrl": ctrl_data["t_s"],
        "z_cortex": ctrl_data["z_cortex_um"],
        "err_ctrl": ctrl_data["tracking_err_um"],
    }

    n_workers = min(8, max(2, (os.cpu_count() or 4) - 2))
    print(f"Rendering {n_frames} frames (1920x1080) using {n_workers} parallel workers...")
    with mp.Pool(processes=n_workers, initializer=_init_worker, initargs=(bundle,)) as pool:
        for done_cnt, _ in enumerate(pool.imap_unordered(_render_single_frame, range(n_frames), chunksize=8), 1):
            if done_cnt % 80 == 0 or done_cnt == n_frames:
                print(f"  Rendered {done_cnt}/{n_frames} frames ({time.time() - t0:.1f}s)")

    out_mp4 = "outputs/neurothread_r1_full_system_fem_video.mp4"
    cmd = [
        "ffmpeg", "-y", "-framerate", "30",
        "-i", os.path.join(frame_dir, "frame_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
        out_mp4,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print(f"Encoded {out_mp4} in {time.time() - t0:.1f}s total!")


if __name__ == "__main__":
    main()
