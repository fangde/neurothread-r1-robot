"""
Generate 2019 Neuralink-Aligned Wire-Bonder Mechanical + 7-Camera Optical Stack Visuals
=======================================================================================
Reconstructs the NeuroThread-R1 mechanical architecture as a wire-bonder-style
horizontal X-Y base stage + rear vertical Z column + cantilevered forward inserter head
(no overhead gantry arch), and defines + plots the complete 7-camera optical stack
aligned with Musk & Neuralink (JMIR 2019, Fig. 2 A-G):

  - Updates outputs/neurothread_r1_metrics.json with optical_system_2019 & wire_bonder_layout
  - Re-renders outputs/fig1_robot_architecture_cad.png
  - Re-renders blueprints/DWG-01_neurothread_r1_assembly.png
  - Generates outputs/fig12_optical_system_and_camera_layout.png
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from robot_config import NeuroThreadR1Config, compute_error_budget, compute_bom_summary

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.unicode_minus": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#F8FAFC",
})


def build_optical_system_spec() -> Dict:
    """Exact 3D spatial positioning & spectral specs aligned with JMIR 2019 Fig. 2 (A-G)."""
    cameras = []
    # (E) 4x Needle-Focused Micro Cameras (45, 135, 225, 315 deg; WD=42 mm; elev=38 deg)
    wd_n, el_n = 42.0, math.radians(38.0)
    r_n = wd_n * math.cos(el_n)
    z_n = wd_n * math.sin(el_n)
    for idx, az_deg in enumerate([45.0, 135.0, 225.0, 315.0], 1):
        az = math.radians(az_deg)
        cameras.append({
            "id": f"CAM-N{idx}",
            "paper_label": "E",
            "role": "Needle-Tip & Loop Visual Servo",
            "count_group": "4x Micro Needle Cameras",
            "x_mm": round(r_n * math.cos(az), 2),
            "y_mm": round(r_n * math.sin(az), 2),
            "z_mm": round(z_n, 2),
            "azimuth_deg": az_deg,
            "elevation_deg": 38.0,
            "working_distance_mm": 42.0,
            "fov_mm": "1.6 x 1.3",
            "resolution_um_px": 0.65,
            "wavelength_nm": "405 / 650",
            "fps": 120,
        })

    # (G) 2x Stereoscopic 3D Cortical Surface Cameras (Baseline B=64 mm, front -Y side)
    # Coordinates (+/-32.0, -37.2, +69.6) mm -> WD = 85.16 mm, elev = 54.8 deg
    for idx, sx in enumerate([-32.0, 32.0], 1):
        wd_s = math.sqrt(sx**2 + (-37.2)**2 + 69.6**2)
        el_s = math.degrees(math.asin(69.6 / wd_s))
        az_s = round(math.degrees(math.atan2(-37.2, sx)), 1)
        cameras.append({
            "id": f"CAM-S{idx}",
            "paper_label": "G",
            "role": "Stereoscopic 3D Cortex + EDOF",
            "count_group": "2x Stereo Cameras (B=64 mm)",
            "x_mm": sx,
            "y_mm": -37.2,
            "z_mm": 69.6,
            "azimuth_deg": az_s,
            "elevation_deg": round(el_s, 1),
            "working_distance_mm": round(wd_s, 1),
            "fov_mm": "12.0 x 10.0",
            "resolution_um_px": 4.20,
            "wavelength_nm": "525 / White",
            "fps": 60,
        })

    # (F) 1x Wide-Angle Surgical Field Camera (Front 0 deg / -Y side, elev=68 deg, WD=115 mm)
    wd_w, el_w = 115.0, math.radians(68.0)
    cameras.append({
        "id": "CAM-W1",
        "paper_label": "F",
        "role": "Wide-Angle Craniotomy Overview",
        "count_group": "1x Wide-Angle Field Camera",
        "x_mm": 0.0,
        "y_mm": round(-wd_w * math.cos(el_w), 2),
        "z_mm": round(wd_w * math.sin(el_w), 2),
        "azimuth_deg": -90.0,
        "elevation_deg": 68.0,
        "working_distance_mm": 115.0,
        "fov_mm": "36.0 x 30.0",
        "resolution_um_px": 14.7,
        "wavelength_nm": "White / 525",
        "fps": 30,
    })

    light_modules = [
        {
            "id": f"LED-{i}",
            "paper_label": "C",
            "azimuth_deg": az,
            "x_mm": round(34.0 * math.cos(math.radians(az)), 2),
            "y_mm": round(34.0 * math.sin(math.radians(az)), 2),
            "z_mm": 36.0,
            "channels_nm": ["405 (PI Fluorescence)", "525 (Vasculature Contrast)", "650 (Needle Threading)", "White"],
        }
        for i, az in enumerate([0.0, 90.0, 180.0, 270.0], 1)
    ]

    return {
        "reference": "Musk & Neuralink (JMIR 2019, Fig. 2 A-G)",
        "total_cameras": len(cameras),
        "camera_breakdown": "4x needle-focused (E) + 2x stereoscopic (G) + 1x wide-angle (F)",
        "light_modules_count": len(light_modules),
        "coaxial_oct": {
            "paper_label": "B (Sensor Stack)",
            "wavelength_nm": 1310,
            "scan_rate_hz": 200,
            "axial_res_um": 10.0,
            "penetration_mm": 2.0,
            "tracking_noise_rms_um": 3.2,
            "pulsation_residual_rms_um": 3.32,
        },
        "wavelength_functions": {
            "405nm": "Excites PI-2611 polyimide autofluorescence to localize 16x50 um thread loop",
            "525nm": "Peak hemoglobin contrast (0.363) + Stereo & monocular EDOF 3D cortical mapping (4.11 um RMS)",
            "650nm": "High-SNR tungsten-rhenium needle silhouette tracking during loop engagement",
            "1310nm_OCT": "Coaxial dichroic SS-OCT M-scan (200 Hz) + B-scan sub-surface arteriole shadow",
        },
        "cameras": cameras,
        "light_modules": light_modules,
        "paper_fig2_mapping": {
            "A": "Loaded sterile needle-pincher cartridge (W-25Re Ø24 um + DLC collar)",
            "B": "Low-force contact brain sensor (0.01 mN) + Coaxial 1310 nm SS-OCT",
            "C": "4x Multi-wavelength independent light modules (405 / 525 / 650 nm + White)",
            "D": "Needle motor (8.2 g VCA + 2-stage folded Ti-6Al-4V flexure)",
            "E": "4x Micro cameras focused on needle tip & loop (45/135/225/315 deg, WD=42 mm)",
            "F": "1x Wide-angle surgical field camera (FOV 36x30 mm, WD=115 mm)",
            "G": "2x Stereoscopic cameras (B=64 mm, FOV 12x10 mm, WD=85.2 mm)",
        },
    }


def build_wirebonder_layout_spec() -> Dict:
    return {
        "topology": "Wire-Bonder Horizontal X-Y Base Stage + Rear Vertical Z Column + Forward Cantilevered Inserter Head",
        "no_overhead_gantry": True,
        "footprint_mm": [540.0, 520.0, 480.0],
        "base_pedestal_mm": [460.0, 440.0, 30.0],
        "xy_stage_stack": "Horizontal X (J1, 400 mm) stacked directly under Horizontal Y (J2, 400 mm) on granite base",
        "z_column": "Rear vertical column (J3, 150 mm) + Airpel E16 pneumatic counterbalance (95.06% lift)",
        "cantilever_boom": "Forward horizontal Al-7075/CF boom (225 mm overhang) carrying J4 Yaw (±180°) + J5 Pitch (±25°) rotary-tilt head above front stereotactic frame",
        "clinical_advantage": "Open overhead & anterior surgical workspace for microscope/surgeon access and low center-of-gravity stability (f1=124.21 Hz)",
    }


def _draw_box_3d(ax, center, size, color, alpha=0.88, edgecolor="#1E293B", lw=0.7):
    cx, cy, cz = center
    dx, dy, dz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    v = np.array([
        [cx - dx, cy - dy, cz - dz], [cx + dx, cy - dy, cz - dz],
        [cx + dx, cy + dy, cz - dz], [cx - dx, cy + dy, cz - dz],
        [cx - dx, cy - dy, cz + dz], [cx + dx, cy - dy, cz + dz],
        [cx + dx, cy + dy, cz + dz], [cx - dx, cy + dy, cz + dz],
    ])
    faces = [
        [v[0], v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]],
        [v[0], v[1], v[5], v[4]], [v[2], v[3], v[7], v[6]],
        [v[1], v[2], v[6], v[5]], [v[3], v[0], v[4], v[7]],
    ]
    pc = Poly3DCollection(faces, facecolors=color, edgecolors=edgecolor, linewidths=lw, alpha=alpha)
    ax.add_collection3d(pc)


def _draw_cyl_3d(ax, base_center, radius, height, color="#64748B", alpha=0.88):
    t = np.linspace(0, 2 * math.pi, 26)
    x = base_center[0] + radius * np.cos(t)
    y = base_center[1] + radius * np.sin(t)
    z0 = np.full_like(t, base_center[2])
    z1 = np.full_like(t, base_center[2] + height)
    for i in range(len(t) - 1):
        quad = [[
            [x[i], y[i], z0[i]], [x[i + 1], y[i + 1], z0[i + 1]],
            [x[i + 1], y[i + 1], z1[i + 1]], [x[i], y[i], z1[i]],
        ]]
        ax.add_collection3d(Poly3DCollection(quad, facecolors=color, edgecolors="none", alpha=alpha))
    ax.add_collection3d(Poly3DCollection([list(zip(x, y, z0))], facecolors=color, edgecolors="#1E293B", linewidths=0.5, alpha=alpha))
    ax.add_collection3d(Poly3DCollection([list(zip(x, y, z1))], facecolors=color, edgecolors="#1E293B", linewidths=0.5, alpha=alpha))


# ---------------------------------------------------------------------------
# Figure 1: Wire-Bonder 3D Robot CAD + 2019 Paper Inserter Head (A-G)
# ---------------------------------------------------------------------------

def render_fig1_wirebonder_and_head(opt: Dict, out_path: str):
    fig = plt.figure(figsize=(16.8, 8.6), dpi=240)
    gs = GridSpec(1, 2, width_ratios=[1.22, 1.05], wspace=0.10)

    # Left: 3D Wire-Bonder Topology (Horizontal X-Y Base + Vertical Z Column + Forward Arm)
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    ax.set_facecolor("#F1F5F9")

    # 1. Rear Granite Base + Front Stereotactic Pedestal (Wire-Bonder Open Front Stage)
    _draw_box_3d(ax, (0, 155, -145), (380, 260, 26), "#334155", alpha=0.94)
    _draw_box_3d(ax, (0, -35, -145), (220, 160, 18), "#475569", alpha=0.88)
    # 2. Horizontal X Stage (J1) & Orthogonal Y Stage (J2) stacked at Rear Base
    _draw_box_3d(ax, (0, 165, -118), (340, 150, 26), "#0284C7", alpha=0.90)
    _draw_box_3d(ax, (0, 165, -90), (170, 200, 26), "#38BDF8", alpha=0.90)
    # 3. Rear Vertical Z Column (J3) + Airpel E16 Counterbalance
    _draw_box_3d(ax, (0, 195, 20), (88, 88, 194), "#64748B", alpha=0.92)
    _draw_box_3d(ax, (0, 175, 118), (100, 108, 32), "#94A3B8", alpha=0.92)
    _draw_cyl_3d(ax, (-58, 195, -55), 13, 155, color="#0EA5E9", alpha=0.92)
    # 4. Forward Horizontal Cantilever Boom (Bonding Arm reaching front cortex)
    _draw_box_3d(ax, (0, 92, 118), (68, 210, 30), "#CBD5E1", alpha=0.94)
    # 5. J4 Yaw Rotary Turret (±180°) + J5 Pitch Tilt Clevis (±25°) at boom tip
    _draw_cyl_3d(ax, (0, 0, 100), 34, 16, color="#D97706", alpha=0.94)
    _draw_box_3d(ax, (0, 0, 90), (62, 62, 16), "#F59E0B", alpha=0.92)
    # 6. 7-Camera + 4-LED Optical Turret Ring & Needle VCA Cartridge
    _draw_cyl_3d(ax, (0, 0, 56), 42, 26, color="#1E293B", alpha=0.90)
    _draw_cyl_3d(ax, (0, 0, 14), 12, 42, color="#38BDF8", alpha=0.95)
    # Needle to Cortex
    z_tip = -55.0
    ax.plot([0, 0], [0, 0], [14, z_tip], color="#E11D48", lw=2.4)

    # Stereotactic Skull Clamp & Cortex Dome positioned openly at FRONT (-Y..0)
    _draw_cyl_3d(ax, (0, 0, -112), 82, 14, color="#94A3B8", alpha=0.62)
    u_th = np.linspace(0, 2 * math.pi, 32)
    u_ph = np.linspace(0, 0.45 * math.pi, 16)
    TH, PH = np.meshgrid(u_th, u_ph)
    R_brain = 64.0
    ax.plot_surface(
        R_brain * np.sin(PH) * np.cos(TH),
        R_brain * np.sin(PH) * np.sin(TH),
        -119.0 + R_brain * np.cos(PH),
        color="#FDA4AF", alpha=0.76, linewidth=0.2, edgecolor="#F43F5E",
    )

    # Draw actual 7 cameras on turret with sight-lines to cortex target
    for cam in opt["cameras"]:
        cx, cy, cz = cam["x_mm"], cam["y_mm"], z_tip + cam["z_mm"]
        c_col = "#16A34A" if cam["paper_label"] == "E" else ("#2563EB" if cam["paper_label"] == "G" else "#9333EA")
        ax.scatter([cx], [cy], [cz], color=c_col, s=55, edgecolor="#FFFFFF", linewidth=0.8, zorder=15)
        ax.plot([cx, 0], [cy, 0], [cz, z_tip], color=c_col, lw=1.0, ls="--", alpha=0.75)

    # Place clean 2D callout badges in figure coordinates so 3D slabs never occlude them
    _lbl_kw = dict(fontsize=7.6, fontweight="bold", bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.95), zorder=50)
    fig.text(0.27, 0.87, "Wire-Bonder Cantilever Z-Arm\n(Open Overhead Surgical Field)", ha="center", color="#0F172A", **_lbl_kw)
    fig.text(0.03, 0.72, "J3 Z-Column (150 mm)\n+ Airpel E16 (95.06%)", ha="left", color="#0369A1", **_lbl_kw)
    fig.text(0.03, 0.50, "J4 Yaw (±180°) + J5 Pitch (±25°)\n+ 7-Cam & 4-LED Stack\n+ Coaxial 1310nm OCT", ha="left", color="#15803D", **_lbl_kw)
    fig.text(0.03, 0.14, "Front Stereotactic Head\n+ Ø22 mm Craniotomy\n+ W-25Re Cartridge (A/D)", ha="left", color="#BE123C", **_lbl_kw)
    fig.text(0.49, 0.12, "Horiz. J1 X + J2 Y Stage\n(400×400 mm on Granite)", ha="right", color="#0284C7", **_lbl_kw)

    ax.set_xlim(-235, 245)
    ax.set_ylim(-145, 295)
    ax.set_zlim(-160, 190)
    ax.set_xlabel("X (mm)", fontsize=8.5)
    ax.set_ylabel("Y (mm)", fontsize=8.5)
    ax.set_zlabel("Z (mm)", fontsize=8.5)
    ax.view_init(elev=19, azim=-48)
    ax.set_title("NeuroThread-R1 Wire-Bonder 3D Architecture (X/Y/Z Linear + Yaw & Pitch)", fontsize=11.1, fontweight="bold", pad=8)

    # Right: Inserter Head Cross-Section & Optical Stack Diagram (2019 Paper Fig. 2 A-G Style)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#FFFFFF")
    ax2.set_xlim(-85, 105)
    ax2.set_ylim(-28, 128)
    ax2.axis("off")
    ax2.set_title("Inserter Head & 7-Camera Optical Stack (Aligned w/ Neuralink JMIR 2019 Fig. 2)", fontsize=11.0, fontweight="bold", pad=8)

    # Cantilever arm incoming from right (+X/rear)
    ax2.add_patch(patches.Rectangle((22, 92), 68, 22, facecolor="#CBD5E1", edgecolor="#334155", lw=1.4))
    ax2.text(56, 103, "Horizontal Boom\nfrom Z-Column (J3)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F172A")
    # J4 Yaw Turret + J5 Pitch Clevis
    ax2.add_patch(patches.Rectangle((-26, 98), 52, 11, facecolor="#F59E0B", edgecolor="#92400E", lw=1.2))
    ax2.text(0, 103.5, "J4 Yaw Turret (±180°)", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#FFFFFF")
    ax2.add_patch(patches.Rectangle((-24, 86), 48, 12, facecolor="#FDE68A", edgecolor="#B45309", lw=1.3))
    ax2.text(0, 92, "J5 Pitch Clevis (±25°)", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#92400E")

    # (D) Needle Motor + Folded Ti Flexure
    ax2.add_patch(patches.Rectangle((-18, 56), 36, 32, facecolor="#E0F2FE", edgecolor="#0284C7", lw=1.4))
    ax2.text(0, 72, "(D) Needle Motor\n8.2g VCA + Ti Flexure\n(10 kHz FOC)", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#0369A1")

    # Optical chassis housing ring
    ax2.add_patch(patches.Rectangle((-46, 32), 26, 22, facecolor="#1E293B", edgecolor="#0F172A", lw=1.2))
    ax2.add_patch(patches.Rectangle((20, 32), 26, 22, facecolor="#1E293B", edgecolor="#0F172A", lw=1.2))

    # (B) Low-force Contact Sensor + Coaxial Dichroic OCT
    ax2.add_patch(patches.Rectangle((-15, 42), 30, 12, facecolor="#F3E8FF", edgecolor="#7E22CE", lw=1.2))
    ax2.text(0, 48, "(B) 0.01 mN Force + OCT", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#6B21A8")
    ax2.plot([15, 58], [48, 48], color="#A855F7", lw=1.8, ls=":")
    ax2.text(60, 48, "1310 nm SS-OCT\n(200 Hz, 3.32 μm RMS)", va="center", fontsize=7.3, color="#6B21A8", fontweight="bold")

    # (A) Quick-Swap Needle-Pincher Cartridge + W-25Re Needle & DLC Collar
    ax2.add_patch(patches.Rectangle((-11, 20), 22, 20, facecolor="#BAE6FD", edgecolor="#0284C7", lw=1.3))
    ax2.text(0, 30, "(A) Cartridge\n4.2 s Swap", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#0F172A")
    ax2.plot([0, 0], [20, -4], color="#0F172A", lw=2.3)
    ax2.add_patch(patches.Rectangle((-7, 3), 14, 7, facecolor="#FDE68A", edgecolor="#B45309", lw=1.0))
    ax2.plot([9, 3], [20, 0], color="#D97706", lw=1.5)

    # Brain surface & Thread
    ax2.add_patch(patches.FancyBboxPatch((-76, -18), 152, 14, boxstyle="round,pad=0.3,rounding_size=4", facecolor="#FDA4AF", edgecolor="#BE123C", lw=1.3))
    ax2.text(0, -11, "Folded M1 Brain Cortex (Ø22 mm Craniotomy) + 16×50 μm PI Thread Loop", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#881337")

    # (F) 1x Wide-Angle Camera
    ax2.add_patch(patches.FancyBboxPatch((-68, 100), 26, 15, boxstyle="round,pad=0.3,rounding_size=2", facecolor="#9333EA", edgecolor="#581C87", lw=1.1))
    ax2.text(-55, 107.5, "(F) Wide Cam\n1× (68°, 115mm)", ha="center", va="center", fontsize=6.8, color="#FFFFFF", fontweight="bold")
    ax2.plot([-46, 0], [100, -4], color="#9333EA", lw=1.1, ls="--", alpha=0.8)

    # (G) 2x Stereoscopic Cameras
    ax2.add_patch(patches.FancyBboxPatch((-74, 66), 30, 16, boxstyle="round,pad=0.3,rounding_size=2", facecolor="#2563EB", edgecolor="#1E40AF", lw=1.1))
    ax2.text(-59, 74, "(G) Stereo 2×\nB=64mm (55°)", ha="center", va="center", fontsize=6.8, color="#FFFFFF", fontweight="bold")
    ax2.plot([-44, 0], [66, -4], color="#2563EB", lw=1.2, ls="--", alpha=0.85)

    # (C) 4x Light Modules (405/525/650 nm)
    ax2.add_patch(patches.FancyBboxPatch((32, 62), 34, 16, boxstyle="round,pad=0.3,rounding_size=2", facecolor="#F59E0B", edgecolor="#B45309", lw=1.1))
    ax2.text(49, 70, "(C) 4× LED Ring\n405/525/650 nm", ha="center", va="center", fontsize=6.9, color="#0F172A", fontweight="bold")
    ax2.plot([34, 0], [62, -4], color="#F59E0B", lw=1.4, ls="-.", alpha=0.85)

    # (E) 4x Needle Micro Cameras (shown left & right symmetry)
    ax2.add_patch(patches.FancyBboxPatch((-72, 22), 30, 16, boxstyle="round,pad=0.3,rounding_size=2", facecolor="#16A34A", edgecolor="#14532D", lw=1.1))
    ax2.text(-57, 30, "(E) Micro 4×\n45°/135°/225°/315°", ha="center", va="center", fontsize=6.6, color="#FFFFFF", fontweight="bold")
    ax2.plot([-42, 0], [24, -4], color="#16A34A", lw=1.2, ls="--", alpha=0.85)

    ax2.add_patch(patches.FancyBboxPatch((42, 20), 34, 16, boxstyle="round,pad=0.3,rounding_size=2", facecolor="#16A34A", edgecolor="#14532D", lw=1.1))
    ax2.text(59, 28, "(E) 0.65 μm/px\nWD=42 mm (38°)", ha="center", va="center", fontsize=6.7, color="#FFFFFF", fontweight="bold")
    ax2.plot([42, 0], [22, -4], color="#16A34A", lw=1.2, ls="--", alpha=0.85)

    # Legend strip at bottom (wrapped cleanly so zero horizontal clipping)
    summary = (
        "JMIR 2019 Fig. 2 Alignment: 7 Independent Cameras [4× Micro (E) + 2× Stereo (G) + 1× Wide (F)]\n"
        "+ 4× Multi-λ Light Modules (C: 405 / 525 / 650 nm + White) + Coaxial 1310 nm SS-OCT (B)"
    )
    ax2.text(2, -24, summary, ha="center", va="center", fontsize=7.0, fontweight="bold",
             color="#0F172A", bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#3B82F6", lw=0.9))

    plt.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.05)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# DWG-01 Blueprint: ISO-A3 Wire-Bonder Assembly + 7-Camera Position Drawing
# ---------------------------------------------------------------------------

def render_dwg01_wirebonder(cfg: NeuroThreadR1Config, err_budget: Dict, bom: List[Dict], opt: Dict, out_path: str):
    fig = plt.figure(figsize=(16.5, 11.7), dpi=220)
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.94])
    ax.set_xlim(0, 420)
    ax.set_ylim(0, 297)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor("#FFFFFF")

    # Outer ISO-A3 Border & Title Block
    ax.add_patch(patches.Rectangle((5, 5), 410, 287, fill=False, edgecolor="#0F172A", lw=1.8))
    ax.add_patch(patches.Rectangle((10, 10), 400, 277, fill=False, edgecolor="#334155", lw=0.9))
    ax.add_patch(patches.Rectangle((248, 10), 162, 46, fill=False, edgecolor="#0F172A", lw=1.2))
    ax.plot([248, 410], [34, 34], color="#0F172A", lw=0.9)
    ax.plot([248, 410], [22, 22], color="#0F172A", lw=0.9)
    ax.plot([335, 335], [10, 34], color="#0F172A", lw=0.9)
    ax.text(329, 44, "NEUROTHREAD-R1 — WIRE-BONDER ASSEMBLY & OPTICS", ha="center", va="center", fontsize=8.4, fontweight="bold")
    ax.text(291, 28, "DWG NO: NT-R1-DWG-01 (REV 2)", ha="center", va="center", fontsize=7.0, fontweight="bold")
    ax.text(372, 28, "SCALE: 1:4 | ISO-A3", ha="center", va="center", fontsize=7.0)
    ax.text(291, 16, "TOPOLOGY: X/Y/Z + YAW & PITCH", ha="center", va="center", fontsize=6.3)
    ax.text(372, 16, "CAMERAS: 7 (4E+2G+1F)+OCT", ha="center", va="center", fontsize=6.7)

    # View 1 (Top-Left): Right Side Elevation (Y-Z) showing Wire-Bonder Topology clearly
    ax.text(112, 276, "VIEW A: RIGHT ELEVATION (Y-Z) — WIRE-BONDER HORIZ X-Y + Z-COLUMN", ha="center", fontsize=9.0, fontweight="bold")
    ax.add_patch(patches.Rectangle((16, 138), 192, 134, fill=False, edgecolor="#CBD5E1", lw=0.8))

    # Granite Base (460 mm long across X/Y footprint)
    ax.add_patch(patches.Rectangle((32, 152), 162, 11, facecolor="#64748B", edgecolor="#0F172A", lw=1.2))
    ax.text(113, 157.5, "Granite Vibration-Isolated Base (460x440x30 mm)", ha="center", va="center", fontsize=6.6, color="#FFFFFF", fontweight="bold")

    # Rear Horizontal J1 X + J2 Y Stage
    ax.add_patch(patches.Rectangle((118, 163), 68, 12, facecolor="#BAE6FD", edgecolor="#0284C7", lw=1.1))
    ax.text(152, 169, "J1 X-Stage (400mm)", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#0369A1")
    ax.add_patch(patches.Rectangle((126, 175), 54, 11, facecolor="#E0F2FE", edgecolor="#0284C7", lw=1.1))
    ax.text(153, 180.5, "J2 Y-Stage (400mm)", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#0369A1")

    # Rear Vertical Z Column (J3) + Airpel E16 Counterbalance
    ax.add_patch(patches.Rectangle((142, 186), 28, 66, facecolor="#CBD5E1", edgecolor="#334155", lw=1.2))
    ax.text(156, 219, "J3\nZ-Col\n150mm", ha="center", va="center", fontsize=6.6, fontweight="bold")
    ax.add_patch(patches.Rectangle((172, 192), 11, 52, facecolor="#7DD3FC", edgecolor="#0284C7", lw=1.0))
    ax.text(194, 218, "Airpel E16\n(95.06% Lift)", ha="center", va="center", fontsize=6.3, color="#0369A1", fontweight="bold")

    # Forward Horizontal Cantilever Boom (reaching out to front skull clamp)
    ax.add_patch(patches.Rectangle((56, 238), 114, 14, facecolor="#94A3B8", edgecolor="#0F172A", lw=1.2))
    ax.text(116, 245, "Forward Cantilever Boom (225 mm Overhang)", ha="center", va="center", fontsize=6.6, color="#FFFFFF", fontweight="bold")

    # J4 Yaw Turret + J5 Pitch Clevis + Optical Turret + Needle Cartridge at Boom Tip (x=66)
    ax.add_patch(patches.Rectangle((52, 232), 28, 7, facecolor="#F59E0B", edgecolor="#92400E", lw=1.0))
    ax.text(66, 235.5, "J4 Yaw", ha="center", va="center", fontsize=5.3, fontweight="bold", color="#FFFFFF")
    ax.add_patch(patches.Rectangle((54, 224), 24, 8, facecolor="#FDE68A", edgecolor="#B45309", lw=1.0))
    ax.text(66, 228, "J5 Pitch", ha="center", va="center", fontsize=5.3, fontweight="bold")
    ax.add_patch(patches.Rectangle((46, 210), 40, 14, facecolor="#1E293B", edgecolor="#0F172A", lw=1.1))
    ax.text(66, 217, "7-Cam + OCT Stack", ha="center", va="center", fontsize=5.8, color="#FFFFFF", fontweight="bold")
    ax.add_patch(patches.Rectangle((61, 196), 10, 18, facecolor="#38BDF8", edgecolor="#0F172A", lw=1.0))
    ax.plot([66, 66], [196, 179], color="#E11D48", lw=1.8)

    # Front Open Surgical Field: Stereotactic Clamp & Cortex
    ax.add_patch(patches.Wedge((66, 163), 22, 0, 180, facecolor="#FDA4AF", edgecolor="#E11D48", lw=1.5, alpha=0.85))
    ax.add_patch(patches.Rectangle((36, 163), 60, 7, facecolor="#CBD5E1", edgecolor="#475569", lw=0.9))
    ax.text(66, 171, "Front Craniotomy (O22)", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#9F1239")

    # Optical sight cones from CAM-W1 / CAM-S / CAM-N
    ax.plot([46, 66], [220, 179], color="#9333EA", lw=0.9, ls="--")
    ax.plot([86, 66], [216, 179], color="#16A34A", lw=0.9, ls="--")

    # Overall Envelope Dimensions
    ax.annotate("", xy=(32, 260), xytext=(194, 260), arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=0.9))
    ax.text(113, 263, "540 mm Envelope (Open Anterior Operating Zone)", ha="center", fontsize=6.9, fontweight="bold")
    ax.annotate("", xy=(25, 152), xytext=(25, 252), arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=0.9))
    ax.text(22, 202, "480\nmm", ha="center", va="center", fontsize=6.7, fontweight="bold")

    # View 2 (Top-Right): Top Plan View (X-Y) Showing 7-Camera + 4-LED Polar Ring Localization
    ax.text(308, 276, "VIEW B: TOP PLAN VIEW (X-Y) — 7-CAMERA & 4-LED RING LOCALIZATION", ha="center", fontsize=9.0, fontweight="bold")
    ax.add_patch(patches.Rectangle((214, 138), 192, 134, fill=False, edgecolor="#CBD5E1", lw=0.8))

    cx0, cy0 = 310, 191
    sc = 0.70  # mm -> canvas units
    # Craniotomy O22
    ax.add_patch(patches.Circle((cx0, cy0), 11.0 * sc, facecolor="#FFE4E6", edgecolor="#BE123C", lw=1.2))
    ax.add_patch(patches.Circle((cx0, cy0), 44.0 * sc, fill=False, edgecolor="#64748B", lw=1.0, ls=":"))
    ax.plot([cx0 - 55, cx0 + 55], [cy0, cy0], color="#CBD5E1", lw=0.7, ls="--")
    ax.plot([cx0, cx0], [cy0 - 46, cy0 + 52], color="#CBD5E1", lw=0.7, ls="--")
    # Cantilever boom coming from rear (+Y top of canvas in plan view)
    ax.add_patch(patches.Rectangle((cx0 - 15, cy0 + 25), 30, 28, facecolor="#E2E8F0", edgecolor="#475569", lw=1.0, alpha=0.8))
    ax.text(cx0, cy0 + 55, "To Rear J3 Column (+Y)", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#334155")

    for cam in opt["cameras"]:
        px, py = cx0 + cam["x_mm"] * sc, cy0 + cam["y_mm"] * sc
        col = "#16A34A" if cam["paper_label"] == "E" else ("#2563EB" if cam["paper_label"] == "G" else "#9333EA")
        ax.plot([px, cx0], [py, cy0], color=col, lw=0.9, ls="--", alpha=0.7)
        ax.scatter([px], [py], color=col, s=36, edgecolor="#0F172A", linewidth=0.7, zorder=10)
        dy_off = -7.0 if cam["y_mm"] < -38 else (6.5 if cam["y_mm"] > 0 else -6.5)
        dx_off = -12 if cam["x_mm"] < -20 else (12 if cam["x_mm"] > 20 else 0)
        ax.text(px + dx_off, py + dy_off, f"{cam['id']} ({cam['paper_label']})\n[{cam['x_mm']:+.0f},{cam['y_mm']:+.0f}]",
                ha="center", va="center", fontsize=5.5, fontweight="bold", color=col)

    for led in opt["light_modules"]:
        lx, ly = cx0 + led["x_mm"] * sc, cy0 + led["y_mm"] * sc
        ax.scatter([lx], [ly], marker="^", color="#F59E0B", s=34, edgecolor="#78350F", linewidth=0.7, zorder=11)
        ox = 11 if led["x_mm"] > 10 else (-11 if led["x_mm"] < -10 else 10)
        oy = 5 if led["y_mm"] > 10 else (-4.5 if led["y_mm"] < -10 else 0)
        ax.text(lx + ox, ly + oy, led["id"], ha="center", va="center", fontsize=5.3, fontweight="bold", color="#B45309")

    # Legend inside View B corner cleanly separated from diagram
    ax.text(218, 269, "Legend:  ● (E) 4x Micro (0.65um/px)   ● (G) 2x Stereo (B=64mm)\n             ● (F) 1x Wide (36x30mm)   ▲ (C) 4x LED (405/525/650nm)",
            va="top", fontsize=5.9, color="#1E293B", bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # Bottom-Left: BOM & Error Budget Table (Updated with Wire-Bonder + 7-Cam Specs)
    ax.text(124, 128, "BILL OF MATERIALS & WIRE-BONDER / OPTICAL SPECIFICATIONS", ha="center", fontsize=8.8, fontweight="bold")
    y_row = 117
    ax.add_patch(patches.Rectangle((16, y_row), 220, 8, facecolor="#1E293B", edgecolor="#0F172A", lw=0.8))
    ax.text(19, y_row + 4, "Subsystem", color="#FFFFFF", va="center", fontsize=7.0, fontweight="bold")
    ax.text(60, y_row + 4, "Key Hardware Specification", color="#FFFFFF", va="center", fontsize=7.0, fontweight="bold")
    ax.text(170, y_row + 4, "Accuracy / Positioning", color="#FFFFFF", va="center", fontsize=7.0, fontweight="bold")

    bom_rows = [
        ("Base X/Y (J1/J2)", "Horiz. Stacked Ironless Linear + THK VR4/VR3", "400x400 mm, +/-2.2 um, 0% cog"),
        ("Z-Column (J3)", "Rear Vertical Stage + Airpel E16 Counterbalance", "150 mm, 95.06% lift, 0.1 um scale"),
        ("Yaw & Pitch (J4/J5)", "14-Pole Halbach Slotless + THK RB3510 (23-bit)", "±180° Yaw / ±25° Pitch, 0.15\""),
        ("Optical Stack", "7 Cams (4x Micro E + 2x Stereo G + 1x Wide F)", "405/525/650nm + 1310nm SS-OCT"),
        ("Needle VCA (J6)", "8.2g Moving-Coil VCA + 2-Stage Ti-6Al-4V Flexure", "SF 5.09x, 0.961 um FOC, 0.01 mN"),
        ("Pincher (J7/J8)", "THK LT4 Spline + Coreless BLDC / Ni Bellows", "L_eff=1.45mm, 4.2s swap (+/-2.5um)"),
        ("N1 Thread Array", "64x Polyimide (4x16 um) + W-25Re O24 um Needle", "1,024 IrOx ch, RSS 6.80 um (<10)"),
    ]
    for i, (s, c, sp) in enumerate(bom_rows):
        y_row -= 11
        bg = "#F8FAFC" if i % 2 == 0 else "#FFFFFF"
        ax.add_patch(patches.Rectangle((16, y_row), 220, 11, facecolor=bg, edgecolor="#94A3B8", lw=0.6))
        ax.text(19, y_row + 5.5, s, va="center", fontsize=6.7, fontweight="bold")
        ax.text(60, y_row + 5.5, c, va="center", fontsize=6.2)
        ax.text(170, y_row + 5.5, sp, va="center", fontsize=6.2, color="#0369A1")

    # Bottom-Right (above title block): Critical Optical & Structural Notes
    ax.add_patch(patches.Rectangle((248, 62), 162, 70, facecolor="#F8FAFC", edgecolor="#0F172A", lw=1.0))
    ax.text(254, 125, "CRITICAL STRUCTURAL & OPTICAL NOTES (JMIR 2019 ALIGNED):", fontsize=7.4, fontweight="bold")
    notes = (
        f"1. Wire-Bonder Architecture: Horiz. X-Y stage on granite base + rear Z col.\n"
        f"   leaves overhead surgical corridor 100% open; f1=124.21 Hz, sag=10.49 um.\n"
        f"2. 7-Camera Localization (w.r.t. needle tip target 0,0,0 mm):\n"
        f"   - E (4x CAM-N1..4): 45/135/225/315 deg, WD=42mm, z=+25.9mm, 0.65um/px\n"
        f"   - G (2x CAM-S1..2): B=64mm (+/-32, -37.2, +69.6mm), WD=85.2mm, 4.2um/px\n"
        f"   - F (1x CAM-W1): Front 0 deg (0, -43.1, +106.6mm), FOV 36x30mm, 68 deg\n"
        f"3. Multi-λ + OCT: 405nm PI loop, 525nm vessels, 650nm needle, 1310nm OCT.\n"
        f"4. Global Lateral RSS: {err_budget['rss_lateral_targeting_um']} um | Vessel 3-sigma Margin: {err_budget['safety_margin_vs_vessel_keepout_um']} um."
    )
    ax.text(254, 118, notes, va="top", fontsize=6.3, linespacing=1.42, color="#1E293B")

    plt.savefig(out_path, dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 12: Optical Imaging Stack & 7-Camera Precision Localization Suite
# ---------------------------------------------------------------------------

def render_fig12_optical_system(opt: Dict, out_path: str):
    fig = plt.figure(figsize=(16.5, 10.6), dpi=220)
    gs = GridSpec(2, 2, hspace=0.28, wspace=0.22)
    fig.suptitle(
        "NeuroThread-R1 Optical Imaging Stack: 7-Camera Spatial Localization, Multi-λ Light & Coaxial 1310 nm OCT",
        fontsize=13.5, fontweight="bold", y=0.975,
    )

    # Panel A: Side Optical Cross-Section (Y-Z plane) with Exact Working Distances & Angles
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_title("A. Side Optical Geometry & Coaxial SS-OCT Path (Y-Z Plane)", fontsize=10.5, fontweight="bold")
    ax1.axhline(0, color="#BE123C", lw=1.6, label="Cortical Surface (z = 0 mm)")
    ax1.fill_between([-70, 70], -18, 0, color="#FFE4E6", alpha=0.65)
    ax1.plot([0, 0], [0, 38], color="#0F172A", lw=2.2, label="W-25Re Needle Axis (A/D)")
    ax1.plot([0, 0], [-2.0, 55], color="#A855F7", lw=1.5, ls=":", label="Coaxial 1310 nm SS-OCT (2.0 mm depth)")
    ax1.plot([0, 32], [55, 55], color="#A855F7", lw=1.5, ls=":")
    ax1.scatter([0], [55], marker="s", color="#9333EA", s=55, zorder=10)
    ax1.text(34, 55, "Dichroic\nSS-OCT", va="center", fontsize=7.5, color="#6B21A8", fontweight="bold")

    # Plot projected camera positions in Y-Z
    # CAM-W1 (F)
    ax1.scatter([-43.1], [106.6], color="#9333EA", s=85, zorder=12, edgecolor="#0F172A")
    ax1.plot([-43.1, 0], [106.6, 0], color="#9333EA", lw=1.5, ls="--")
    ax1.text(-46, 106.6, "(F) CAM-W1\n68°, WD=115mm\nFOV 36×30 mm", ha="right", va="center", fontsize=7.4, color="#6B21A8", fontweight="bold")

    # CAM-S1/S2 (G) projected
    ax1.scatter([-37.2], [69.6], color="#2563EB", s=85, zorder=12, edgecolor="#0F172A")
    ax1.plot([-37.2, 0], [69.6, 0], color="#2563EB", lw=1.5, ls="--")
    ax1.text(-40, 69.6, "(G) CAM-S1/S2 (2×)\n54.8°, WD=85.2mm\nFOV 12×10 mm", ha="right", va="center", fontsize=7.4, color="#1D4ED8", fontweight="bold")

    # CAM-N (E) projected (+/-23.4, +25.9)
    ax1.scatter([-23.4, 23.4], [25.9, 25.9], color="#16A34A", s=75, zorder=12, edgecolor="#0F172A")
    ax1.plot([-23.4, 0], [25.9, 0], color="#16A34A", lw=1.3, ls="--")
    ax1.plot([23.4, 0], [25.9, 0], color="#16A34A", lw=1.3, ls="--")
    ax1.text(-26, 25.9, "(E) CAM-N1..4 (4×)\n38°, WD=42mm\nFOV 1.6×1.3 mm", ha="right", va="center", fontsize=7.3, color="#15803D", fontweight="bold")

    # LED Ring (C)
    ax1.scatter([-34.0, 34.0], [36.0, 36.0], marker="^", color="#F59E0B", s=75, zorder=12, edgecolor="#78350F")
    ax1.text(36, 36.0, "(C) 4× LED Ring\n405 / 525 / 650 nm", ha="left", va="center", fontsize=7.4, color="#B45309", fontweight="bold")

    ax1.set_xlim(-78, 66)
    ax1.set_ylim(-14, 120)
    ax1.set_xlabel("Anterior-Posterior Y (mm)")
    ax1.set_ylabel("Axial Height Z above Cortex (mm)")
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=7.2)

    # Panel B: Top-Down 360° Polar Sensor & FOV Footprint Map
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_title("B. Top-Down Spatial Localization & Nested FOV Coverage (X-Y)", fontsize=10.5, fontweight="bold")
    # FOV Rectangles
    ax2.add_patch(patches.Rectangle((-18, -15), 36, 30, facecolor="#F3E8FF", edgecolor="#9333EA", lw=1.2, ls="--", alpha=0.45, label="Wide FOV (36×30 mm)"))
    ax2.add_patch(patches.Circle((0, 0), 11.0, facecolor="#FFE4E6", edgecolor="#BE123C", lw=1.4, label="Ø22 mm Craniotomy"))
    ax2.add_patch(patches.Rectangle((-6, -5), 12, 10, facecolor="#DBEAFE", edgecolor="#2563EB", lw=1.3, alpha=0.55, label="Stereo FOV (12×10 mm)"))
    ax2.add_patch(patches.Rectangle((-0.8, -0.65), 1.6, 1.3, facecolor="#DCFCE7", edgecolor="#16A34A", lw=1.5, zorder=8, label="Micro FOV (1.6×1.3 mm)"))

    # Camera radial rings
    ax2.add_patch(patches.Circle((0, 0), 33.1, fill=False, edgecolor="#16A34A", lw=0.8, ls=":"))
    ax2.add_patch(patches.Circle((0, 0), 34.0, fill=False, edgecolor="#F59E0B", lw=0.8, ls=":"))

    for cam in opt["cameras"]:
        col = "#16A34A" if cam["paper_label"] == "E" else ("#2563EB" if cam["paper_label"] == "G" else "#9333EA")
        ax2.plot([cam["x_mm"], 0], [cam["y_mm"], 0], color=col, lw=1.0, ls="--", alpha=0.65)
        ax2.scatter([cam["x_mm"]], [cam["y_mm"]], color=col, s=70, edgecolor="#0F172A", zorder=12)
        dy = -5.5 if cam["y_mm"] < -35 else (4.8 if cam["y_mm"] >= 0 else -4.8)
        dx = -5.5 if cam["x_mm"] < -20 else (5.5 if cam["x_mm"] > 20 else 0)
        ax2.text(cam["x_mm"] + dx, cam["y_mm"] + dy, f"{cam['id']} ({cam['x_mm']:+.1f},{cam['y_mm']:+.1f})",
                 ha="center", va="center", fontsize=6.6, fontweight="bold", color=col)

    for led in opt["light_modules"]:
        ax2.scatter([led["x_mm"]], [led["y_mm"]], marker="^", color="#F59E0B", s=65, edgecolor="#78350F", zorder=13)
        ox = 7.5 if led["x_mm"] > 10 else (-7.5 if led["x_mm"] < -10 else 0)
        oy = 5.0 if led["y_mm"] > 10 else (-4.5 if led["y_mm"] < -10 else 0)
        ax2.text(led["x_mm"] + ox, led["y_mm"] + oy, led["id"], ha="center", va="center", fontsize=6.6, fontweight="bold", color="#B45309")

    ax2.set_xlim(-58, 58)
    ax2.set_ylim(-58, 46)
    ax2.set_aspect("equal")
    ax2.set_xlabel("Lateral X (mm)")
    ax2.set_ylabel("Anterior-Posterior Y (mm)")
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=6.9)

    # Panel C: Multi-Wavelength Optical Contrast & Task Allocation (405 / 525 / 650 / 1310 nm)
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_title("C. Multi-Wavelength Illumination & SS-OCT Contrast Profiles", fontsize=10.5, fontweight="bold")
    wl = np.linspace(380, 720, 400)
    pi_fluo = np.exp(-0.5 * ((wl - 405) / 14.0) ** 2) * 0.94
    hb_abs = 0.85 * np.exp(-0.5 * ((wl - 540) / 22.0) ** 2) + 0.55 * np.exp(-0.5 * ((wl - 418) / 16.0) ** 2)
    w_needle = 0.25 + 0.65 / (1 + np.exp(-(wl - 610) / 15.0))

    ax3.plot(wl, pi_fluo, color="#7C3AED", lw=2.2, label="405 nm: Polyimide Thread Loop Fluorescence")
    ax3.plot(wl, hb_abs, color="#16A34A", lw=2.2, label="525 nm: Hemoglobin Vessel Contrast (0.363)")
    ax3.plot(wl, w_needle, color="#DC2626", lw=2.2, label="650 nm: W-25Re Needle Silhouette SNR")
    ax3.axvline(405, color="#7C3AED", ls="--", lw=1.0, alpha=0.7)
    ax3.axvline(525, color="#16A34A", ls="--", lw=1.0, alpha=0.7)
    ax3.axvline(650, color="#DC2626", ls="--", lw=1.0, alpha=0.7)

    ax3.text(412, 0.90, "405 nm\nThread Loop\n16×50 μm", fontsize=7.2, color="#6D28D9", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFFFF", edgecolor="none", alpha=0.85))
    ax3.text(566, 0.72, "525 nm\nStereo + EDOF\n4.11 μm RMS", fontsize=7.2, color="#15803D", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFFFF", edgecolor="none", alpha=0.85))
    ax3.text(656, 0.64, "650 nm\nNeedle Servo\n0.65 μm/px", fontsize=7.2, color="#B91C1C", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFFFF", edgecolor="none", alpha=0.85))
    ax3.text(552, 0.14, "+ Coaxial 1310 nm SS-OCT (NIR): 2.0 mm Sub-Pial Penetration\n   200 Hz Brain Surface Lock -> 3.32 μm RMS Residual (-34.58 dB)",
             fontsize=7.3, color="#6B21A8", fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.32", facecolor="#F3E8FF", edgecolor="#A855F7"))

    ax3.set_xlim(380, 725)
    ax3.set_ylim(0, 1.08)
    ax3.set_xlabel("Optical Wavelength λ (nm)")
    ax3.set_ylabel("Normalized Response / Optical Contrast")
    ax3.grid(True, ls=":", alpha=0.5)
    ax3.legend(loc="upper right", fontsize=6.9, framealpha=0.92)

    # Panel D: Complete 7-Camera + OCT Spatial Coordinate & Calibration Table
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")
    ax4.set_title("D. Complete 7-Camera & Light/OCT Spatial Localization Matrix", fontsize=10.5, fontweight="bold")

    cols = ["ID", "Fig.2", "Position (X, Y, Z) mm", "Az / Elev", "WD (mm)", "FOV (mm)", "Res / Band"]
    rows = []
    for c in opt["cameras"]:
        rows.append([
            c["id"], c["paper_label"],
            f"({c['x_mm']:+.1f}, {c['y_mm']:+.1f}, {c['z_mm']:+.1f})",
            f"{c['azimuth_deg']:.0f}° / {c['elevation_deg']:.1f}°",
            f"{c['working_distance_mm']:.1f}",
            c["fov_mm"],
            f"{c['resolution_um_px']:.2f} μm · {c['wavelength_nm']}",
        ])
    rows.append(["LED-1..4", "C", "r=34.0, z=+36.0", "0/90/180/270°", "49.5", "Ø30 Spot", "405/525/650/W"])
    rows.append(["SS-OCT", "B", "(0.0, 0.0, +55.0) Coax", "Coaxial 90°", "55.0", "1.4×2.2 B-Scan", "10 μm · 1310 nm"])

    tbl = ax4.table(
        cellText=rows, colLabels=cols, loc="center", cellLoc="center",
        colWidths=[0.11, 0.06, 0.25, 0.14, 0.09, 0.14, 0.21],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(6.8)
    tbl.scale(1.0, 1.55)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#0F172A")
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
        elif r % 2 == 1:
            cell.set_facecolor("#F8FAFC")
        else:
            cell.set_facecolor("#FFFFFF")
        cell.set_edgecolor("#CBD5E1")

    plt.subplots_adjust(left=0.05, right=0.97, top=0.91, bottom=0.06)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("blueprints", exist_ok=True)

    cfg = NeuroThreadR1Config()
    err_budget = compute_error_budget(cfg)
    bom = compute_bom_summary(cfg)

    opt = build_optical_system_spec()
    wb = build_wirebonder_layout_spec()

    render_fig1_wirebonder_and_head(opt, "outputs/fig1_robot_architecture_cad.png")
    render_dwg01_wirebonder(cfg, err_budget, bom, opt, "blueprints/DWG-01_neurothread_r1_assembly.png")
    render_fig12_optical_system(opt, "outputs/fig12_optical_system_and_camera_layout.png")

    metrics_path = os.path.join("outputs", "neurothread_r1_metrics.json")
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    metrics["wire_bonder_layout"] = wb
    metrics["optical_system_2019"] = opt
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("Successfully updated fig1, DWG-01, fig12, and neurothread_r1_metrics.json!")


if __name__ == "__main__":
    main()
