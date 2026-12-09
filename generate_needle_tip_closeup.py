"""
NeuroThread-R1: 2,500x Needle-Tip Micro-Structure Close-Up & 360° 3D Animation
==============================================================================
Aligned with Musk & Neuralink (JMIR 2019 Fig. 2A/B), produces:
  1. Updates outputs/neurothread_r1_metrics.json with `needle_tip_micro_spec`
  2. Generates 4-panel high-res sheet outputs/fig14_needle_tip_micro_closeup.png (240 dpi)
  3. Renders 1080p 360-deg rotating 3D close-up animation:
       outputs/neurothread_r1_needle_tip_closeup_3d.mp4 (300 frames, 10.0 s @ 30 fps)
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
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

BG_DARK = "#070D19"
BG_PANEL = "#0B1324"
TEXT_LIGHT = "#F1F5F9"
SLATE = "#94A3B8"
CYAN = "#38BDF8"
GREEN = "#34D399"
AMBER = "#FBBF24"
ROSE = "#F43F5E"


def build_needle_tip_spec() -> Dict:
    """Exact micron-scale geometric & stress-verification spec of the W-25Re needle tip."""
    # Tensile stress check on 4x16 um PI-2611 loop under 0.5151 mN puncture peak (2 cross-sections bear load -> 2 * 4 * 16 = 128 um^2, or single leg worst-case 64 um^2)
    area_single_leg_um2 = 4.0 * 16.0  # 64 um^2 -> 64e-12 m^2
    fp_n = 0.5151e-3
    sigma_pi_mpa = (fp_n / (area_single_leg_um2 * 1e-12)) / 1e6  # 8.048 MPa
    pi_uts_mpa = 230.0
    pi_sf = pi_uts_mpa / sigma_pi_mpa  # 28.58x

    # Bending stiffness ratio (Ø40 um stock vs Ø24 um distal shank): (40/24)^4 = 7.716x
    stiffness_ratio_40_vs_24 = (40.0 / 24.0) ** 4

    return {
        "reference": "Musk & Neuralink (JMIR 2019 Fig. 2A/B)",
        "needle_material": "W-25Re (Tungsten-25% Rhenium, E=430 GPa, sigma_y=2.2 GPa)",
        "proximal_stock_diam_um": 40.0,
        "proximal_tol_um": 0.5,
        "distal_etched_diam_um": 24.0,
        "distal_tol_um": 0.4,
        "distal_etched_length_mm": 3.5,
        "stock_to_distal_bending_stiffness_ratio": round(stiffness_ratio_40_vs_24, 2),
        "concentricity_tir_um": 1.2,
        "surface_roughness_ra_um": 0.08,
        "bevel_angle_deg": 12.0,
        "tip_micro_radius_um": 1.5,
        "micro_hook_height_um": 16.0,
        "micro_hook_depth_um": 12.0,
        "micro_hook_z_above_tip_um": [42.0, 58.0],
        "micro_hook_fillet_radius_um": 2.0,
        "hook_spine_thickness_um": 12.0,
        "pi_thread_cross_section_um": [4.0, 16.0],
        "pi_loop_aperture_um": [16.0, 50.0],
        "pi_peak_stress_at_puncture_mpa": round(sigma_pi_mpa, 2),
        "pi_uts_mpa": pi_uts_mpa,
        "pi_tensile_safety_factor": round(pi_sf, 1),
        "pincher_material": "Polished Tungsten Wire (E=411 GPa)",
        "pincher_diam_um": 50.0,
        "pincher_bend_angle_deg": 35.0,
        "pincher_tip_radius_um": 25.0,
        "dlc_collar_bore_um": 32.0,
        "dlc_radial_clearance_um": 4.0,
        "dlc_effective_overhang_mm": 1.45,
    }


def _needle_surface_radius(z: float, th: float) -> float:
    """Parametric sculpted W-25Re needle profile (in microns, tip at z=0, +X hook side)."""
    # Radius envelope along axis z in [0, 145] um
    if z < 26.0:
        # 12-deg bevel zone tapers from tip blunt radius ~1.5..12 um
        r = 1.5 + 10.5 * (z / 26.0)
    elif z < 88.0:
        r = 12.0  # Ø24 um distal shank
    elif z < 112.0:
        # Smooth electrochemical taper Ø24 -> Ø40 um
        u = (z - 88.0) / 24.0
        s = u * u * (3.0 - 2.0 * u)
        r = 12.0 + 8.0 * s
    else:
        r = 20.0  # Ø40 um proximal stock

    # Carve 16x12 um micro-hook notch on +X side (cos(th) > 0.35) for z in [42, 58] um
    if 40.0 <= z <= 60.0 and math.cos(th) > 0.30:
        # Smooth longitudinal & angular pocket depth up to 11.5 um
        fz = math.sin(math.pi * max(0.0, min(1.0, (z - 40.0) / 20.0))) ** 0.45
        fth = min(1.0, (math.cos(th) - 0.30) / 0.45)
        pocket = 11.2 * fz * fth
        r = max(1.2, r - pocket)

    return r


def _draw_3d_needle_assembly(ax, azim: float = -42.0, elev: float = 20.0, zoom: float = 1.0, show_labels: bool = True):
    """Draw solid 3D faceted W-25Re stepped needle + bevel + micro-hook + PI loop + bent pincher + DLC."""
    # 1. Sculpted W-25Re needle mesh
    zs = np.array([0, 4, 10, 18, 26, 36, 40, 43, 47, 50, 53, 57, 60, 68, 78, 88, 96, 104, 112, 128, 145], dtype=float)
    ths = np.linspace(0, 2 * math.pi, 28)

    X = np.zeros((len(zs), len(ths)))
    Y = np.zeros((len(zs), len(ths)))
    Z = np.zeros((len(zs), len(ths)))

    for iz, zv in enumerate(zs):
        for it, tv in enumerate(ths):
            rv = _needle_surface_radius(float(zv), float(tv))
            # Apply asymmetric 12-deg bevel slant near tip (z < 26)
            if zv < 26.0 and math.cos(tv) < 0:
                z_eff = zv + 8.5 * (-math.cos(tv)) * (1.0 - zv / 26.0)
            else:
                z_eff = zv
            X[iz, it] = rv * math.cos(tv)
            Y[iz, it] = rv * math.sin(tv)
            Z[iz, it] = z_eff

    # Color faces with metallic shading & amber highlight inside micro-hook
    quads = []
    fcols = []
    for iz in range(len(zs) - 1):
        for it in range(len(ths) - 1):
            p0 = [X[iz, it], Y[iz, it], Z[iz, it]]
            p1 = [X[iz, it + 1], Y[iz, it + 1], Z[iz, it + 1]]
            p2 = [X[iz + 1, it + 1], Y[iz + 1, it + 1], Z[iz + 1, it + 1]]
            p3 = [X[iz + 1, it], Y[iz + 1, it], Z[iz + 1, it]]
            quads.append([p0, p1, p2, p3])
            in_hook = (40.5 <= zs[iz] <= 58.0) and (math.cos(ths[it]) > 0.35)
            if in_hook:
                fcols.append("#F59E0B")
            elif zs[iz] >= 112.0:
                fcols.append("#94A3B8")
            elif zs[iz] >= 88.0:
                fcols.append("#CBD5E1")
            else:
                fcols.append("#E2E8F0")

    pc = Poly3DCollection(quads, facecolors=fcols, edgecolors="#475569", linewidths=0.22, alpha=0.96)
    ax.add_collection3d(pc)

    # 2. Translucent DLC Anti-Buckling Collar sleeve around upper shank (z = 72..98 um, outer Ø38 um)
    t_c = np.linspace(0, 2 * math.pi, 24)
    rc_out = 21.0
    dlc_quads = []
    for i in range(len(t_c) - 1):
        c0, s0 = math.cos(t_c[i]), math.sin(t_c[i])
        c1, s1 = math.cos(t_c[i + 1]), math.sin(t_c[i + 1])
        dlc_quads.append([
            [rc_out * c0, rc_out * s0, 72.0],
            [rc_out * c1, rc_out * s1, 72.0],
            [rc_out * c1, rc_out * s1, 98.0],
            [rc_out * c0, rc_out * s0, 98.0],
        ])
    ax.add_collection3d(Poly3DCollection(dlc_quads, facecolors="#D97706", edgecolors="#FDE68A", linewidths=0.35, alpha=0.36))

    # 3. 16x50 um Polyimide Capture Loop + 4x16 um Ribbon hooked cleanly inside 16x12 um pocket (x=+6, z=49)
    phi = np.linspace(0, 2 * math.pi, 48)
    # Loop ellipse in X-Y plane slightly tilted by 10 deg, centered at (-14, 0, 49) so +X edge (+10) sits inside notch!
    lx = -14.0 + 23.0 * np.cos(phi)
    ly = 8.0 * np.sin(phi)
    lz = 49.0 - 3.5 * np.cos(phi)
    ax.plot(lx, ly, lz, color="#34D399", lw=3.2, zorder=15)
    # Trailing 4x16 um ribbon curving downward-left
    s_rib = np.linspace(0, 1, 20)
    rx = -37.0 - 32.0 * s_rib
    ry = -6.0 * s_rib
    rz = 52.0 - 48.0 * (s_rib ** 1.15)
    ax.plot(rx, ry, rz, color="#FBBF24", lw=3.4, zorder=14)

    # 4. Ø50 um Polished Tungsten Pincher Wire with 35-deg distal bend (JMIR 2019 Fig. 2B)
    # Approaches from (+58, +18, +105) -> bend elbow at (+38, +6, +62) -> tip touching loop edge (+21, +2, +49)
    p_pts = np.array([
        [66.0, 20.0, 128.0],
        [44.0, 8.0, 68.0],
        [24.0, 2.0, 50.0],
    ])
    ax.plot(p_pts[:, 0], p_pts[:, 1], p_pts[:, 2], color="#38BDF8", lw=5.5, solid_capstyle="round", zorder=16)
    ax.scatter([24.0], [2.0], [50.0], color="#BAE6FD", edgecolor="#0284C7", s=45, zorder=17)

    if show_labels:
        _lkw = dict(fontsize=6.8, fontweight="bold", bbox=dict(boxstyle="round,pad=0.20", facecolor="#070D19", edgecolor="#475569", alpha=0.92), zorder=25)
        ax.text(0, 0, 152, "W-25Re Ø40.0 μm Stock (7.72×)", ha="center", color=TEXT_LIGHT, **_lkw)
        ax.text(-36, 12, 92, "DLC Collar (4 μm Gap)", ha="right", color=AMBER, **_lkw)
        ax.text(32, -8, 38, "16×12 μm Hook", ha="left", color=AMBER, **_lkw)
        ax.text(56, 16, 112, "Ø50 μm Pincher (35° Bend)", ha="left", color=CYAN, **_lkw)
        ax.text(-42, -8, 12, "PI Thread (4×16 μm)", ha="right", color=GREEN, **_lkw)
        ax.text(18, 0, -4, "12° Bevel (R=1.5 μm)", ha="left", color=ROSE, **_lkw)

    span = 62.0 / max(0.5, zoom)
    ax.set_xlim(-span, span)
    ax.set_ylim(-span * 0.85, span * 0.85)
    ax.set_zlim(max(-10, 52 - span * 1.15), min(160, 52 + span * 1.55))
    ax.set_xlabel("X (μm)", color=SLATE, fontsize=7.5)
    ax.set_ylabel("Y (μm)", color=SLATE, fontsize=7.5)
    ax.set_zlabel("Z (μm)", color=SLATE, fontsize=7.5)
    ax.tick_params(colors=SLATE, labelsize=7.0)
    ax.view_init(elev=elev, azim=azim)


def _draw_panel_b_orthographic_tolerances(ax, spec: Dict):
    """Panel B: ISO Engineering Orthographic + Cross-Sections A-A / B-B with Micron Tolerances."""
    ax.set_facecolor("#FFFFFF")
    ax.set_title("B. Needle-Tip Micro-Machining Drawing & Cross-Sections (ISO 2768-fH, Units: μm)", fontsize=10.2, fontweight="bold", pad=6)
    ax.set_xlim(-10, 195)
    ax.set_ylim(-15, 165)
    ax.axis("off")

    # Left: Main Stepped Needle Profile (drawn horizontally or vertically -> vertical fits 0..145 um nicely)
    cx = 46.0
    # Upper Ø40 stock (z=112..148) -> half-width 20
    # Taper z=88..112 -> 20 to 12
    # Lower Ø24 shank (z=26..88) -> half-width 12
    # Hook notch at z=42..58 on +X side: cut inward by 12 um (to cx) with 25° lower ramp & 8° top barb
    # 12-deg bevel tip (z=0..26)
    profile = np.array([
        [cx - 20, 145], [cx - 20, 112], [cx - 12, 88], [cx - 12, 30],
        [cx - 1.5, 0],  [cx + 1.5, 0],  [cx + 12, 22],
        [cx + 12, 40],  [cx + 0.5, 44], [cx + 0.5, 56], [cx + 12, 58],
        [cx + 12, 88],  [cx + 20, 112], [cx + 20, 145],
    ])
    ax.add_patch(patches.Polygon(profile, closed=True, facecolor="#CBD5E1", edgecolor="#0F172A", lw=1.4))

    # DLC Collar cross-section around Ø24 shank (z=72..92, ID=32 -> inner edge cx±16)
    ax.add_patch(patches.Rectangle((cx - 23, 70), 7, 24, facecolor="#FDE68A", edgecolor="#B45309", lw=1.1))
    ax.add_patch(patches.Rectangle((cx + 16, 70), 7, 24, facecolor="#FDE68A", edgecolor="#B45309", lw=1.1))
    ax.text(cx - 25, 82, "DLC Sleeve\n(Clearance\n4.0±1.0 μm)", ha="right", va="center", fontsize=6.7, fontweight="bold", color="#92400E")

    # Dimension callouts on needle
    ax.annotate("", xy=(cx - 20, 152), xytext=(cx + 20, 152), arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=0.9))
    ax.text(cx, 156, "Ø40.0 ± 0.5 μm (Stock)", ha="center", fontsize=7.0, fontweight="bold")

    ax.annotate("", xy=(cx - 12, 65), xytext=(cx + 12, 65), arrowprops=dict(arrowstyle="<->", color="#0369A1", lw=0.9))
    ax.text(cx + 15, 65, "Ø24.0 ± 0.4 μm\n(3.5 mm Etched)", va="center", fontsize=6.8, fontweight="bold", color="#0369A1")

    ax.annotate("", xy=(cx + 12, 42), xytext=(cx + 12, 58), arrowprops=dict(arrowstyle="<->", color="#BE123C", lw=0.9))
    ax.text(cx + 15, 49, "16×12 μm Notch\n(R=2.0 μm Fillet)", va="center", fontsize=6.8, fontweight="bold", color="#BE123C")

    ax.annotate("12° Bevel Tip\nR = 1.5 μm", xy=(cx + 1, 2), xytext=(cx + 20, 9),
                fontsize=6.9, fontweight="bold", color="#BE123C",
                arrowprops=dict(arrowstyle="->", color="#BE123C", lw=1.0))
    ax.text(cx - 14, 15, "TIR ≤ 1.2 μm\nRa ≤ 0.08 μm", ha="right", va="center", fontsize=6.7, color="#334155", fontweight="bold")

    # Section A-A (Hook Pocket Cross-Section at z = 50 um) on Right-Top
    sx, sy = 148.0, 118.0
    ax.text(sx, 154, "SECTION A–A (Micro-Hook, z=50 μm)", ha="center", fontsize=7.5, fontweight="bold", color="#0F172A")
    th_a = np.linspace(0.65, 2 * math.pi - 0.65, 40)
    xa = np.concatenate([[sx], sx + 18 * np.cos(th_a), [sx + 3, sx + 3]])
    ya = np.concatenate([[sy], sy + 18 * np.sin(th_a), [sy - 11, sy + 11]])
    # Simpler clean notched circle polygon:
    th_full = np.linspace(0.55, 2 * math.pi - 0.55, 50)
    pts_aa = np.column_stack([sx + 18 * np.cos(th_full), sy + 18 * np.sin(th_full)])
    pts_aa = np.vstack([pts_aa, [sx + 1.5, sy - 9.5], [sx + 1.5, sy + 9.5]])
    ax.add_patch(patches.Polygon(pts_aa, closed=True, facecolor="#CBD5E1", edgecolor="#0F172A", lw=1.3))
    # Show PI thread cross-section inside notch
    ax.add_patch(patches.Rectangle((sx + 5, sy - 6), 4, 12, facecolor="#34D399", edgecolor="#065F46", lw=1.0))
    ax.text(sx + 14, sy, "4×16 μm\nPI Loop", ha="left", va="center", fontsize=6.6, fontweight="bold", color="#047857")
    ax.annotate("12 μm Spine", xy=(sx - 9, sy), xytext=(sx - 44, sy),
                va="center", fontsize=6.6, fontweight="bold", color="#0F172A",
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=0.9))

    # Section B-B (Pincher 35° Bent Wire + DLC Sleeve Clearance) on Right-Bottom
    px0, py0 = 148.0, 40.0
    ax.text(px0, 76, "DETAIL B: PINCHER 35° BEND & DLC CLEARANCE", ha="center", fontsize=7.4, fontweight="bold", color="#0F172A")
    # DLC outer/inner rings around needle at left of Detail B
    ax.add_patch(patches.Circle((px0 - 25, py0), 21, facecolor="#FDE68A", edgecolor="#B45309", lw=1.1, alpha=0.6))
    ax.add_patch(patches.Circle((px0 - 25, py0), 16, facecolor="#FFFFFF", edgecolor="#B45309", lw=0.9))
    ax.add_patch(patches.Circle((px0 - 25, py0), 12, facecolor="#CBD5E1", edgecolor="#0F172A", lw=1.2))
    ax.text(px0 - 25, py0 - 29, "Ø24 Needle inside Ø32 DLC\n(4.0 μm Radial Gap)", ha="center", fontsize=6.4, fontweight="bold", color="#92400E")

    # 35-deg bent Ø50 um Pincher schematic at right of Detail B
    ax.plot([px0 + 4, px0 + 18, px0 + 36], [py0 - 10, py0 + 6, py0 + 30], color="#0284C7", lw=6.0, solid_capstyle="round")
    ax.add_patch(patches.Circle((px0 + 4, py0 - 10), 4.0, facecolor="#BAE6FD", edgecolor="#0284C7", lw=1.0))
    ax.text(px0 + 20, py0 - 24, "Ø50 μm W-Pincher\n35° Tip Bend (R=25 μm)", ha="center", fontsize=6.5, fontweight="bold", color="#0369A1")


def _draw_panel_c_mechanics(ax, spec: Dict, title_color: str = TEXT_LIGHT):
    """Panel C: Hook-Pocket Contact Mechanics, PI Safety Factor & Reverse Release."""
    ax.set_facecolor(BG_PANEL)
    ax.set_title("C. Micro-Hook Load Transfer (Fp=0.515 mN → 8.05 MPa, SF=28.6×) & Release", color=title_color, fontsize=10.2, fontweight="bold", pad=6)

    # Magnified notch cross-section (x: -18..+28 um, z: +30..+68 um)
    poly = np.array([
        [-12, 68], [-12, 30], [12, 30], [12, 42],
        [4.0, 44.0], [0.5, 45.5], [0.5, 54.5], [4.0, 56.5], [12, 58], [12, 68],
    ])
    ax.add_patch(patches.Polygon(poly, closed=True, facecolor="#94A3B8", edgecolor="#F8FAFC", lw=1.5))

    # PI Filament cross-section seated inside notch
    ax.add_patch(patches.FancyBboxPatch((2.0, 45.5), 4.0, 9.5, boxstyle="round,pad=0.3,rounding_size=1.5",
                                        facecolor="#34D399", edgecolor="#065F46", lw=1.4, zorder=8))
    ax.plot([4.0, -24.0], [50.0, 36.0], color="#FBBF24", lw=3.0, alpha=0.85, zorder=6)

    # Force arrows (placed clearly away from yellow PI ribbon)
    ax.annotate("Needle Thrust\nFp = 0.5151 mN", xy=(-5, 34), xytext=(-5, 55),
                ha="center", color=ROSE, fontsize=7.3, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#070D19", edgecolor="#334155", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color=ROSE, lw=2.0), zorder=12)
    ax.annotate("PI Tensile Stress: σ = 8.05 MPa\n(SF = 28.6× vs 230 MPa UTS)", xy=(5, 51), xytext=(15, 62.5),
                ha="left", va="center", color=GREEN, fontsize=7.1, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.6), zorder=12)

    # 8-deg upper retention angle & 25-deg lower lead-in slope callouts clearly separated from trajectory
    ax.text(14.5, 53.0, "8° Upper Retention Shelf\n(Prevents Slip During Insertion)", color=AMBER, fontsize=7.0, fontweight="bold")
    ax.text(22.5, 37.8, "25° Lower Lead-In Slope\n(θp = -65° Smooth Exit Path)", ha="center", va="top", color=CYAN, fontsize=7.0, fontweight="bold")

    # Dashed unthreading trajectory
    th_arc = np.linspace(0, 1, 20)
    ax.plot(4.0 + 18.0 * th_arc, 49.0 - 6.0 * np.sin(th_arc * 1.4), color=CYAN, lw=1.8, ls="--", zorder=10)
    ax.scatter([22.0], [43.1], color=CYAN, s=45, zorder=11)

    ax.text(-23, 62, "Spine = 12 μm\n(P_cr=7.60 mN @ L_eff=1.45 mm)", color=TEXT_LIGHT, fontsize=7.1, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#070D19", edgecolor="#334155"))

    ax.set_xlim(-25, 36)
    ax.set_ylim(31, 67)
    ax.set_xlabel("Radial X (μm)", color=SLATE, fontsize=8)
    ax.set_ylabel("Axial Height Z above Tip (μm)", color=SLATE, fontsize=8)
    ax.tick_params(colors=SLATE, labelsize=7.5)
    ax.grid(True, color="#1E293B", ls=":", alpha=0.6)


def _draw_panel_d_process_table(ax, spec: Dict):
    """Panel D: Micro-Fabrication Process & Key Specs Matrix."""
    ax.set_facecolor("#FFFFFF")
    ax.axis("off")
    ax.set_title("D. W-25Re Needle Micro-Fabrication Process & Metrology Specification", fontsize=10.2, fontweight="bold", pad=6)

    cols = ["Parameter / Process Step", "Nominal Spec", "Tolerance / Limit", "Clinical Role"]
    rows = [
        ["1. W-25Re Wire Stock", "Ø40.0 μm", "±0.5 μm", "7.72× upper shank bending stiffness"],
        ["2. Electrochem. Etch (3.5 mm)", "Ø24.0 μm", "±0.4 μm, TIR≤1.2 μm", "Cuts damage vol 17.3× (Fp=0.515 mN)"],
        ["3. 12° Lancet Tip Grind", "12° Bevel", "Tip R = 1.5 μm", "Smooth pial rupture (dimple 188.8 μm)"],
        ["4. fs-Laser / FIB Micro-Hook", "16 × 12 μm", "R=2.0 μm, 12 μm spine", "Captures 16×50 μm loop (SF 28.6×)"],
        ["5. Electropolish Finish", "Ra ≤ 0.08 μm", "Burr-free edges", "Low retraction drag (-0.0706 mN)"],
        ["6. Pincher Wire (Fig. 2B)", "Ø50 μm W", "35° bend, R=25 μm", "Peels, latches (+25°) & releases (-65°)"],
        ["7. DLC Anti-Buckling Sleeve", "Ø32 μm ID", "4.0±1.0 μm gap", "L_eff=1.45 mm -> SF 14.75× / 47.17×"],
    ]

    tbl = ax.table(
        cellText=rows, colLabels=cols, loc="center", cellLoc="center",
        colWidths=[0.28, 0.17, 0.25, 0.30],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.3)
    tbl.scale(1.0, 1.85)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#0F172A")
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
        elif r % 2 == 1:
            cell.set_facecolor("#F8FAFC")
        else:
            cell.set_facecolor("#FFFFFF")
        cell.set_edgecolor("#CBD5E1")


def render_fig14_closeup(spec: Dict, out_path: str):
    fig = plt.figure(figsize=(16.8, 10.8), dpi=220, facecolor="#FFFFFF")
    gs = GridSpec(2, 2, figure=fig, left=0.04, right=0.97, top=0.91, bottom=0.06, hspace=0.26, wspace=0.18)
    fig.suptitle(
        "NeuroThread-R1 2,500× Needle-Tip Micro-Structure Close-Up (W-25Re Ø40→Ø24 μm, 16×12 μm Hook & 35° Pincher)",
        fontsize=13.4, fontweight="bold", y=0.968,
    )

    ax1 = fig.add_subplot(gs[0, 0], projection="3d", facecolor=BG_PANEL)
    _draw_3d_needle_assembly(ax1, azim=-40.0, elev=20.0, zoom=1.05, show_labels=True)
    ax1.set_title("A. 2,500× 3D Sculpted Needle Tip, Micro-Hook, PI Loop & Pincher", color="#0F172A", fontsize=10.2, fontweight="bold", pad=6)

    _draw_panel_b_orthographic_tolerances(fig.add_subplot(gs[0, 1]), spec)
    _draw_panel_c_mechanics(fig.add_subplot(gs[1, 0]), spec, title_color="#0F172A")
    _draw_panel_d_process_table(fig.add_subplot(gs[1, 1]), spec)

    plt.savefig(out_path, dpi=220)
    plt.close(fig)


_G_SPEC = None


def _init_w(spec):
    global _G_SPEC
    _G_SPEC = spec


def _render_video_frame(args: Tuple[int, str]):
    fi, out_dir = args
    n_frames = 300
    t = fi / 30.0
    u = fi / float(n_frames)
    azim = -45.0 + 360.0 * u
    elev = 18.0 + 10.0 * math.sin(2.0 * math.pi * u)
    # Smooth push-in zoom from 0.90x (overview of Ø40->Ø24 & DLC) to 1.45x (tight close-up on tip/hook)
    zoom = 0.92 + 0.52 * (0.5 - 0.5 * math.cos(2.0 * math.pi * u))

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.28, 1.0], left=0.03, right=0.97, top=0.89, bottom=0.07, wspace=0.14)

    fig.text(0.03, 0.955, "NeuroThread-R1  |  2,500× Needle-Tip Micro-Structure 360° 3D Inspection",
             color=TEXT_LIGHT, fontsize=15.0, fontweight="bold", va="center")
    fig.text(0.97, 0.955, f"Azim={azim:5.1f}°  |  Zoom={zoom:.2f}×  |  t = {t:04.2f} / 10.00 s",
             color=AMBER, fontsize=11.5, fontweight="bold", ha="right", va="center",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#0F172A", edgecolor=AMBER))

    ax3 = fig.add_subplot(gs[0, 0], projection="3d", facecolor=BG_PANEL)
    _draw_3d_needle_assembly(ax3, azim=azim, elev=elev, zoom=zoom, show_labels=False)
    ax3.set_title("3D Sculpted W-25Re Tip (Ø40→Ø24 μm), 12° Bevel, 16×12 μm Pocket & Pincher",
                  color=TEXT_LIGHT, fontsize=11.0, fontweight="bold", pad=8)

    # Right side: split vertically between Panel C mechanics (top) & Key Metrics HUD (bottom)
    gs_r = gs[0, 1].subgridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.22)
    _draw_panel_c_mechanics(fig.add_subplot(gs_r[0, 0]), _G_SPEC)

    ax_hud = fig.add_subplot(gs_r[1, 0])
    ax_hud.set_facecolor(BG_PANEL)
    ax_hud.axis("off")
    hud_txt = (
        "W-25Re NEEDLE TIP MICRO-SPECIFICATION (JMIR 2019 ALIGNED):\n\n"
        f"• Stepped Shank    : Ø{_G_SPEC['proximal_etched_diam_um'] if 'proximal_etched_diam_um' in _G_SPEC else _G_SPEC['proximal_stock_diam_um']:.1f} μm -> Ø{_G_SPEC['distal_etched_diam_um']:.1f} μm (3.5 mm length, 7.72× stiffness)\n"
        f"• Bevel Tip        : {_G_SPEC['bevel_angle_deg']:.1f}° single lancet, R = {_G_SPEC['tip_micro_radius_um']:.1f} μm blunt edge, Ra ≤ {_G_SPEC['surface_roughness_ra_um']:.2f} μm\n"
        f"• Micro-Hook Notch : {_G_SPEC['micro_hook_height_um']:.0f} × {_G_SPEC['micro_hook_depth_um']:.0f} μm pocket (12 μm spine, 8° barb, R = {_G_SPEC['micro_hook_fillet_radius_um']:.1f} μm)\n"
        f"• PI-2611 Thread   : 4×16 μm, 16×50 μm loop -> σ = {_G_SPEC['pi_peak_stress_at_puncture_mpa']:.2f} MPa (SF = {_G_SPEC['pi_tensile_safety_factor']:.1f}×)\n"
        f"• Bent Pincher     : Ø{_G_SPEC['pincher_diam_um']:.0f} μm tungsten wire, {_G_SPEC['pincher_bend_angle_deg']:.0f}° tip bend (R = {_G_SPEC['pincher_tip_radius_um']:.0f} μm)\n"
        f"• DLC Sleeve       : Ø{_G_SPEC['dlc_collar_bore_um']:.0f} μm ID ({_G_SPEC['dlc_radial_clearance_um']:.1f} μm gap), L_eff = {_G_SPEC['dlc_effective_overhang_mm']:.2f} mm (SF 14.75×)"
    )
    ax_hud.text(0.04, 0.92, hud_txt, va="top", ha="left", color=TEXT_LIGHT, fontsize=9.2, linespacing=1.45,
                family="monospace", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.55", facecolor="#070D19", edgecolor=CYAN, lw=1.2))

    plt.savefig(os.path.join(out_dir, f"frame_{fi:04d}.png"), dpi=100, facecolor=BG_DARK)
    plt.close(fig)


def main():
    os.makedirs("outputs", exist_ok=True)
    spec = build_needle_tip_spec()

    # Update consolidated metrics JSON
    metrics_path = os.path.join("outputs", "neurothread_r1_metrics.json")
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    metrics["needle_tip_micro_spec"] = spec
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    t0 = time.time()
    print("=== Rendering Fig 14 2,500x Needle-Tip Micro-Structure Sheet ===")
    render_fig14_closeup(spec, "outputs/fig14_needle_tip_micro_closeup.png")

    frame_dir = os.path.join("outputs", "_tmp_needle_tip_frames")
    if os.path.exists(frame_dir):
        shutil.rmtree(frame_dir)
    os.makedirs(frame_dir, exist_ok=True)

    n_frames = 300
    n_workers = min(8, os.cpu_count() or 4)
    print(f"=== Rendering {n_frames} 3D rotating close-up frames across {n_workers} workers ===")
    with mp.Pool(processes=n_workers, initializer=_init_w, initargs=(spec,)) as pool:
        pool.map(_render_video_frame, [(i, frame_dir) for i in range(n_frames)], chunksize=10)

    out_mp4 = os.path.join("outputs", "neurothread_r1_needle_tip_closeup_3d.mp4")
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "30",
            "-i", os.path.join(frame_dir, "frame_%04d.png"),
            "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            out_mp4,
        ],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    shutil.rmtree(frame_dir)
    print(f"Done! fig14 + {out_mp4} rendered in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
