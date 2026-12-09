"""
NeuroThread-R1: 1080p 7-Phase Full Surgical Workflow 3D Cinematic Video
=======================================================================
Renders a 1920x1080, 30 fps, 20.0 s (600 frames) H.264 MP4 video across all
7 surgical phases with smooth 3D camera choreography, articulated 8-DOF robot
kinematics, realistic folded M1 gyrus/sulcus + 3D vessels, live Thread #1
cortical dimpling, 64-thread TSP sewing, N1 Titanium ASIC seating & activation.

Output:
  outputs/neurothread_r1_3d_full_surgery_workflow.mp4
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import time
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from robot_control_and_planning import generate_cortical_vasculature


_G = None


def _init_w(bundle: Dict):
    global _G
    _G = bundle


def _cortex_z(x, y):
    sulcus_x = 1.6 * np.sin(0.28 * y) + 0.25 * y
    d_sulcus = x - sulcus_x
    sulcus_depth = 4.0 * np.exp(-0.5 * (d_sulcus / 1.05) ** 2)
    gyrus = (
        1.45 * np.exp(-((x + 2.8) ** 2 + (y - 0.5) ** 2) / 36.0)
        + 1.10 * np.exp(-((x - 4.2) ** 2 + (y + 1.0) ** 2) / 30.0)
    )
    micro = 0.18 * np.sin(0.55 * x + 0.35 * y) * np.cos(0.42 * y)
    return gyrus + micro - sulcus_depth - 0.8


def _box_3d(center, size, rot_y_rad=0.0):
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


def _smoothstep(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / max(1e-9, e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def _render_frame(fi: int) -> int:
    b = _G
    n_f = b["n_frames"]
    p = fi / (n_f - 1)
    t_sec = p * 20.0
    pts = b["targets_xy"]

    puls_mm = 0.14 * math.sin(2 * math.pi * 1.2 * t_sec) + 0.18 * math.sin(2 * math.pi * 0.25 * t_sec)

    # Defaults across 7 surgical phases
    phase_idx = 0
    phase_name = "PHASE 1: STEREOTACTIC FIXATION & CRANIOTOMY"
    phase_col = "#38BDF8"
    tx, ty, z_park = 0.0, 0.0, 0.0
    gimbal_rad = 0.0
    needle_dy = 0.0
    dimple_mm = 0.0
    dmp_x, dmp_y = float(pts[0, 0]), float(pts[0, 1])
    implanted_n = 0
    fz_mn = 0.0
    imp_kohm = 6191.0
    show_scan = False
    show_tsp = False
    n1_z = None

    # Dynamic 3D Camera Choreography (elev, azim, half_box)
    elev, azim, hbox = 28.0, -48.0, 56.0

    if p < 0.14:
        phase_idx = 0
        phase_name = "PHASE 1: STEREOTACTIC FIXATION & O22 mm CRANIOTOMY"
        phase_col = "#38BDF8"
        s = _smoothstep(0.0, 0.14, p)
        tx, ty, z_park = -16.0 * (1 - s), -12.0 * (1 - s), 16.0 * (1 - s)
        elev, azim, hbox = 28.0, -52.0 + 12.0 * s, 60.0 - 8.0 * s
    elif p < 0.28:
        phase_idx = 1
        phase_name = "PHASE 2: 5-CAM MULTI-λ + 1310nm SS-OCT SCAN"
        phase_col = "#22C55E"
        s = (p - 0.14) / 0.14
        show_scan = True
        tx = 5.0 * math.sin(2 * math.pi * s)
        ty = 4.0 * math.cos(2 * math.pi * s)
        z_park = 4.0
        elev, azim, hbox = 38.0, -40.0 + 20.0 * s, 38.0
    elif p < 0.38:
        phase_idx = 2
        phase_name = "PHASE 3: 64-THREAD VASCULAR-AVOIDANCE TSP PLAN"
        phase_col = "#A855F7"
        show_tsp = True
        tx, ty, z_park = float(pts[0, 0]), float(pts[0, 1]), 3.0
        elev, azim, hbox = 56.0, -20.0, 22.0
    elif p < 0.58:
        phase_idx = 3
        phase_name = "PHASE 4: THREAD #1 MICRO-INSERTION (14° GYRUS)"
        phase_col = "#F59E0B"
        show_tsp = True
        s = (p - 0.38) / 0.20
        tx, ty = float(pts[0, 0]), float(pts[0, 1])
        dmp_x, dmp_y = tx, ty
        gimbal_rad = 0.24 * min(1.0, s * 4.0)
        if s < 0.40:
            ds = s / 0.40
            needle_dy = -4.5 * ds
            dimple_mm = 0.45 * ds
            fz_mn = 0.515 * ds
            imp_kohm = 421.0 if ds < 0.35 else 680.0
        elif s < 0.72:
            ds = (s - 0.40) / 0.32
            needle_dy = -4.5 - 3.0 * ds
            dimple_mm = 0.08
            fz_mn = 0.055 + 0.09 * ds
            imp_kohm = 204.3
            implanted_n = 1
        else:
            ds = (s - 0.72) / 0.28
            needle_dy = -7.5 + 7.5 * ds
            fz_mn = -0.071 * (1.0 - ds)
            imp_kohm = 204.3
            implanted_n = 1
        elev, azim, hbox = 24.0, -32.0 + 18.0 * s, 14.5
    elif p < 0.82:
        phase_idx = 4
        phase_name = "PHASE 5: 64-THREAD HIGH-THROUGHPUT SEWING (1024 CH)"
        phase_col = "#0EA5E9"
        show_tsp = True
        s = (p - 0.58) / 0.24
        f_idx = s * 63.99
        idx = int(f_idx)
        sub = f_idx - idx
        pA, pB = pts[idx], pts[min(63, idx + 1)]
        m = min(1.0, sub / 0.35)
        tx = float(pA[0] + (pB[0] - pA[0]) * m)
        ty = float(pA[1] + (pB[1] - pA[1]) * m)
        stitch = math.sin(((sub - 0.35) / 0.65) * math.pi) if sub > 0.35 else 0.0
        needle_dy = -6.0 * stitch
        dimple_mm = 0.25 * stitch
        dmp_x, dmp_y = float(pB[0]), float(pB[1])
        gimbal_rad = 0.16 * math.sin(idx * 0.4)
        implanted_n = idx + (1 if sub > 0.7 else 0)
        fz_mn = 0.48 * stitch if stitch > 0.1 else 0.0
        imp_kohm = 204.3 if stitch > 0.2 else 6191.0
        elev, azim, hbox = 36.0, -14.0 + 26.0 * s, 21.0
    elif p < 0.92:
        phase_idx = 5
        phase_name = "PHASE 6: N1 TITANIUM HERMETIC IMPLANT SEATING"
        phase_col = "#14B8A6"
        implanted_n = 64
        s = _smoothstep(0.82, 0.92, p)
        z_park = 26.0 * s
        n1_z = 22.0 * (1.0 - s) + 1.2 * s
        imp_kohm = 204.3
        elev, azim, hbox = 28.0, 12.0 + 16.0 * s, 24.0
    else:
        phase_idx = 6
        phase_name = "PHASE 7: 1,024-CH LAYER V NEURAL ACTIVATION"
        phase_col = "#10B981"
        implanted_n = 64
        z_park = 26.0
        n1_z = 1.2
        imp_kohm = 204.3
        elev, azim, hbox = 32.0, 28.0 + 15.0 * (p - 0.92) / 0.08, 22.0

    # Build Figure (Left 72%: 3D Viewport, Right 28%: Surgical HUD & Sewing Map)
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"], "axes.unicode_minus": False})
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor="#070B14")
    gs = GridSpec(2, 2, width_ratios=[2.45, 1.0], height_ratios=[1.1, 1.0], wspace=0.06, hspace=0.16,
                  left=0.02, right=0.98, top=0.90, bottom=0.05)

    # Top Header
    fig.text(0.025, 0.948, "NeuroThread-R1  |  End-to-End 7-Phase 3D Surgical Workflow Simulation",
             color="#F8FAFC", fontsize=15.0, fontweight="bold", va="center")
    fig.text(0.98, 0.948, f"{phase_name}   [{p*100:5.1f}%]",
             color=phase_col, fontsize=11.0, fontweight="bold", ha="right", va="center",
             bbox=dict(boxstyle="round,pad=0.35", fc="#0F172A", ec=phase_col, lw=1.6))

    # Main 3D Viewport (spanning both rows on left)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d", facecolor="#0B1120")

    # 1) Folded Brain Cortex Surface (pulsing + live 3D dimpling!)
    XX, YY, ZZ0 = b["XX"], b["YY"], b["ZZ0"]
    dmp_field = dimple_mm * np.exp(-((XX - dmp_x) ** 2 + (YY - dmp_y) ** 2) / 0.9)
    ZZ = ZZ0 + puls_mm - dmp_field
    ax3d.plot_surface(XX, YY, ZZ, facecolors=b["brain_colors"], linewidth=0.08, antialiased=True, alpha=0.92)

    # Skull craniotomy rim ring
    th_r = np.linspace(0, 2 * math.pi, 48)
    ax3d.plot(11.1 * np.cos(th_r), 11.1 * np.sin(th_r), np.full_like(th_r, 0.6), color="#E2D9C8", lw=3.2)

    # 2) Draped 3D Pial Vessels
    for x0, y0, z0, x1, y1, z1, is_art, lw in b["vessel_lines"]:
        ax3d.plot([x0, x1], [y0, y1], [z0 + puls_mm, z1 + puls_mm],
                  color="#DC2626" if is_art else "#2563EB", lw=lw, alpha=0.88)

    # 3) TSP Path & Implanted Golden Threads
    if show_tsp:
        ax3d.plot(pts[:, 0], pts[:, 1], b["targets_z"] + puls_mm + 0.12, color="#38BDF8", lw=1.1, ls="--", alpha=0.65)
        if implanted_n < 64:
            ax3d.scatter(pts[implanted_n:, 0], pts[implanted_n:, 1], b["targets_z"][implanted_n:] + puls_mm + 0.15,
                         color="#22C55E", s=16, alpha=0.85)
    if implanted_n > 0:
        for i in range(implanted_n):
            px, py, pz = float(pts[i, 0]), float(pts[i, 1]), float(b["targets_z"][i]) + puls_mm
            ax3d.plot([px, px], [py, py], [pz - 3.0, pz + 0.5], color="#FACC15", lw=1.6, zorder=8)
            if phase_idx == 6:
                wave_z = pz - 2.8 + ((t_sec * 1.8 + i * 0.11) % 1.0) * 3.2
                ax3d.scatter([px], [py], [wave_z], color="#4ADE80", s=26, zorder=9)

    # 4) Articulated 8-DOF Robot Gantry & Head
    if hbox > 26.0:
        # Draw stationary granite base & dual C-gantry when zoomed out enough
        for ctr, sz, col in [
            ((0, -55, 16), (130, 14, 80), "#334155"),
            ((-60, -55, 16), (12, 14, 80), "#475569"),
            ((60, -55, 16), (12, 14, 80), "#475569"),
            ((0, -55, 56), (138, 16, 12), "#94A3B8"),
        ]:
            ax3d.add_collection3d(Poly3DCollection(_box_3d(ctr, sz), facecolors=col, edgecolors="#0F172A", linewidths=0.3, alpha=0.85))
    # Moving X/Y/Z/Gimbal/VCA Head
    z_head = 16.0 + z_park + puls_mm * 0.35
    ax3d.add_collection3d(Poly3DCollection(_box_3d((tx, ty - 18, 46), (14, 60, 8)), facecolors="#94A3B8", edgecolors="#0F172A", linewidths=0.3, alpha=0.85))
    ax3d.add_collection3d(Poly3DCollection(_box_3d((tx, ty, 38), (16, 16, 8)), facecolors="#0284C7", edgecolors="#E0F2FE", linewidths=0.4, alpha=0.90))
    ax3d.add_collection3d(Poly3DCollection(_box_3d((tx, ty, z_head + 10), (10, 10, 18)), facecolors="#CBD5E1", edgecolors="#0F172A", linewidths=0.3, alpha=0.90))
    ax3d.add_collection3d(Poly3DCollection(_box_3d((tx, ty, z_head), (14, 14, 4.5), gimbal_rad), facecolors="#F59E0B", edgecolors="#FEF3C7", linewidths=0.4, alpha=0.92))
    ax3d.add_collection3d(Poly3DCollection(_box_3d((tx, ty, z_head - 4.5), (10, 10, 4.0), gimbal_rad), facecolors="#1E293B", edgecolors="#38BDF8", linewidths=0.4, alpha=0.92))

    # Needle extending from VCA
    z_tip = z_head - 15.0 + needle_dy
    tip_dx = 8.0 * math.sin(gimbal_rad)
    ax3d.plot([tx, tx + tip_dx], [ty, ty], [z_head - 6.0, z_tip], color="#E2E8F0", lw=2.2, zorder=10)
    if dimple_mm > 0.05:
        ax3d.scatter([dmp_x], [dmp_y], [_cortex_z(dmp_x, dmp_y) + puls_mm - dimple_mm + 0.1], color="#FACC15", s=90, alpha=0.85, zorder=11)

    if show_scan:
        for ang in (0.0, 1.57, 3.14, 4.71):
            ax3d.plot([tx + 5.0 * math.cos(ang), tx], [ty + 5.0 * math.sin(ang), ty], [z_head - 6.0, _cortex_z(tx, ty) + puls_mm],
                      color="#22C55E", lw=1.1, ls=":", alpha=0.85)

    # 5) N1 Titanium Hermetic Implant Can (Phase 6 & 7)
    if n1_z is not None:
        th_c = np.linspace(0, 2 * math.pi, 36)
        cx_c, cy_c = 11.2 * np.cos(th_c), 11.2 * np.sin(th_c)
        ax3d.plot(cx_c, cy_c, np.full_like(th_c, n1_z), color="#CBD5E1", lw=3.0)
        ax3d.plot(cx_c, cy_c, np.full_like(th_c, n1_z + 2.0), color="#94A3B8", lw=3.5)
        for ang in np.linspace(0, 2 * math.pi, 8, endpoint=False):
            ax3d.plot([11.2 * math.cos(ang), 11.2 * math.cos(ang)], [11.2 * math.sin(ang), 11.2 * math.sin(ang)], [n1_z, n1_z + 2.0], color="#64748B", lw=1.4)

    cx_cam, cy_cam = (tx, ty) if phase_idx in (3,) else (0.0, 0.0)
    ax3d.set_xlim(cx_cam - hbox, cx_cam + hbox)
    ax3d.set_ylim(cy_cam - hbox, cy_cam + hbox)
    ax3d.set_zlim(-8.0, min(62.0, 2.0 * hbox - 8.0))
    ax3d.set_xlabel("X (mm)", color="#94A3B8", fontsize=8)
    ax3d.set_ylabel("Y (mm)", color="#94A3B8", fontsize=8)
    ax3d.set_zlabel("Z (mm)", color="#94A3B8", fontsize=8)
    ax3d.tick_params(colors="#94A3B8", labelsize=7)
    ax3d.view_init(elev=elev, azim=azim)

    # Right Top: 7-Phase Progress Checklist + Live Numeric KPIs
    ax_hud = fig.add_subplot(gs[0, 1], facecolor="#0F172A")
    ax_hud.set_xlim(0, 100)
    ax_hud.set_ylim(0, 100)
    ax_hud.axis("off")
    ax_hud.add_patch(patches.FancyBboxPatch((2, 2), 96, 96, boxstyle="round,pad=1.5", facecolor="#0F172A", edgecolor="#334155", lw=1.2))
    ax_hud.text(6, 92, "SURGICAL WORKFLOW & SENSOR TELEMETRY", color="#38BDF8", fontsize=10.5, fontweight="bold")

    phases_lbl = [
        "1. Stereotactic Fixation & Ø22 mm Craniotomy",
        "2. 5-Cam (405/525/630nm) + 1310nm OCT Scan",
        "3. 64-Thread Vascular-Avoidance TSP Plan",
        "4. Thread #1 Micro-Insertion (14° Normal)",
        "5. 64-Thread Automatic Sewing (1,024 Ch)",
        "6. N1 Titanium Hermetic Implant Seating",
        "7. 1,024-Ch Layer V Neural Activation",
    ]
    yp = 82
    for idx_p, lbl in enumerate(phases_lbl):
        if idx_p < phase_idx:
            col_t, pref = "#10B981", "[DONE]"
        elif idx_p == phase_idx:
            col_t, pref = phase_col, "[ACTV]"
        else:
            col_t, pref = "#64748B", "[WAIT]"
        ax_hud.text(6, yp, f"{pref} {lbl}", color=col_t, fontsize=8.8, fontweight="bold" if idx_p == phase_idx else "normal", family="monospace")
        yp -= 6.8

    kpis = (
        f"Threads Implanted : {implanted_n:2d} / 64  ({implanted_n*16:4d} / 1024 Ch)\n"
        f"Load Cell Fz      : {fz_mn:+6.3f} mN (Fp=0.515 mN)\n"
        f"1 kHz Impedance   : {imp_kohm:6.1f} kOhm\n"
        f"Gimbal Tilt Angle : {math.degrees(gimbal_rad):5.1f} deg | OCT RMS: 3.32 um\n"
        f"Min Vessel Margin : 650.1 um (>=150 um keepout)"
    )
    ax_hud.text(6, 30, kpis, va="top", color="#E2E8F0", fontsize=8.8, family="monospace", linespacing=1.55)

    # Right Bottom: Live Top-Down Ø22 mm Craniotomy Sewing Progress Map
    ax_map = fig.add_subplot(gs[1, 1], facecolor="#020617")
    ax_map.add_patch(patches.Circle((0, 0), 11.0, facecolor="#4C0519", edgecolor="#E2D9C8", lw=2.0))
    for x0, y0, _z0, x1, y1, _z1, is_art, lw in b["vessel_lines"]:
        ax_map.plot([x0, x1], [y0, y1], color="#DC2626" if is_art else "#2563EB", lw=lw * 0.75, alpha=0.8)
    ax_map.plot(pts[:, 0], pts[:, 1], color="#38BDF8", lw=0.9, ls="--", alpha=0.55)
    if implanted_n > 0:
        ax_map.scatter(pts[:implanted_n, 0], pts[:implanted_n, 1], color="#FACC15", s=34, edgecolor="#713F12", lw=0.6, zorder=5, label="Implanted")
    if implanted_n < 64:
        ax_map.scatter(pts[implanted_n:, 0], pts[implanted_n:, 1], color="#22C55E", s=22, alpha=0.75, zorder=4, label="Planned")
    ax_map.scatter([tx], [ty], s=110, facecolors="none", edgecolors="#FFFFFF", lw=1.6, zorder=6)
    ax_map.set_xlim(-12.0, 12.0)
    ax_map.set_ylim(-12.0, 12.0)
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("Cortical X (mm)", color="#94A3B8", fontsize=8.5)
    ax_map.set_ylabel("Cortical Y (mm)", color="#94A3B8", fontsize=8.5)
    ax_map.tick_params(colors="#94A3B8", labelsize=7.5)
    ax_map.set_title("Top-Down Ø22 mm Vascular-Avoidance Progress", color="#F8FAFC", fontsize=10.5, fontweight="bold")

    plt.savefig(os.path.join(b["frame_dir"], f"frame_{fi:04d}.png"), dpi=100, facecolor="#070B14")
    plt.close(fig)
    return fi


def main():
    t0 = time.time()
    plan_npz = np.load("outputs/planning_and_control.npz")
    pts = plan_npz["targets_xy_mm"]
    targets_z = _cortex_z(pts[:, 0], pts[:, 1])

    # Precompute brain surface mesh (36x36 for fast crisp 3D plotting)
    xs = np.linspace(-11.0, 11.0, 36)
    ys = np.linspace(-11.0, 11.0, 36)
    XX, YY = np.meshgrid(xs, ys, indexing="xy")
    R = np.hypot(XX, YY)
    mask = R > 11.0
    if np.any(mask):
        XX = np.where(mask, XX * (11.0 / np.maximum(1e-6, R)), XX)
        YY = np.where(mask, YY * (11.0 / np.maximum(1e-6, R)), YY)
    ZZ0 = _cortex_z(XX, YY)

    # Precompute vessel 3D lines + brain facecolors
    vessels = generate_cortical_vasculature(craniotomy_radius_mm=11.0)
    vessel_lines = []
    for s in vessels:
        if math.hypot(s["x0"], s["y0"]) > 10.8 and math.hypot(s["x1"], s["y1"]) > 10.8:
            continue
        z0 = float(_cortex_z(np.array([s["x0"]]), np.array([s["y0"]]))[0]) + 0.12
        z1 = float(_cortex_z(np.array([s["x1"]]), np.array([s["y1"]]))[0]) + 0.12
        lw = max(0.8, s["radius_um"] / 55.0)
        vessel_lines.append((s["x0"], s["y0"], z0, s["x1"], s["y1"], z1, s["kind"] == "artery", lw))

    brain_colors = np.zeros(XX.shape + (4,))
    brain_colors[..., 0] = 0.88
    brain_colors[..., 1] = 0.50 + 0.06 * np.clip((ZZ0 + 2.0) / 3.0, 0, 1)
    brain_colors[..., 2] = 0.56 + 0.06 * np.clip((ZZ0 + 2.0) / 3.0, 0, 1)
    brain_colors[..., 3] = 0.94

    frame_dir = os.path.join("outputs", "_3d_surgery_frames")
    if os.path.exists(frame_dir):
        shutil.rmtree(frame_dir)
    os.makedirs(frame_dir, exist_ok=True)

    n_frames = 600  # 20.0 s @ 30 fps
    bundle = {
        "n_frames": n_frames,
        "frame_dir": frame_dir,
        "targets_xy": pts,
        "targets_z": targets_z,
        "XX": XX, "YY": YY, "ZZ0": ZZ0,
        "brain_colors": brain_colors,
        "vessel_lines": vessel_lines,
    }

    n_workers = min(8, max(2, (os.cpu_count() or 4) - 2))
    print(f"Rendering {n_frames} 3D surgery frames (1920x1080) across {n_workers} workers...")
    with mp.Pool(processes=n_workers, initializer=_init_w, initargs=(bundle,)) as pool:
        for cnt, _ in enumerate(pool.imap_unordered(_render_frame, range(n_frames), chunksize=10), 1):
            if cnt % 120 == 0 or cnt == n_frames:
                print(f"  Rendered {cnt}/{n_frames} frames ({time.time() - t0:.1f}s)")

    out_mp4 = "outputs/neurothread_r1_3d_full_surgery_workflow.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-framerate", "30",
        "-i", os.path.join(frame_dir, "frame_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
        out_mp4,
    ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print(f"Encoded {out_mp4} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
