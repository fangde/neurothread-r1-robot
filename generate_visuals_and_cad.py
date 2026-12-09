"""
NeuroThread-R1: Engineering CAD Visuals, FEM Plots, ISO-A3 Blueprint & Metrics
=============================================================================
Orchestrates all simulations (Tissue FEM, Beam Buckling FEM, 64-Thread Planning,
2 kHz OCT Control) and renders:
  - outputs/fig1_robot_architecture_cad.png
  - outputs/fig2_fem_mesh_and_stages.png
  - outputs/fig3_fem_force_parametric.png
  - outputs/fig4_fem_needle_buckling.png
  - outputs/fig5_vasculature_and_control.png
  - blueprints/DWG-01_neurothread_r1_assembly.png
  - outputs/neurothread_r1_metrics.json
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
from matplotlib.collections import PolyCollection
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from robot_config import (
    NeuroThreadR1Config,
    compute_error_budget,
    compute_cycle_time_breakdown,
    compute_bom_summary,
    export_config_dict,
)
from fem_tissue_insertion import run_all_tissue_fem
from fem_needle_buckling import run_all_buckling_analyses
from robot_control_and_planning import (
    plan_64_threads_vascular_avoidance,
    simulate_oct_pulsation_control,
)

# Clean typography
plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.unicode_minus": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#F8FAFC",
})


def _draw_box_3d(ax, center, size, color, alpha=0.85, edgecolor="#1E293B", lw=0.7):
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


def _draw_cyl_3d(ax, base_center, radius, height, axis="z", color="#64748B", alpha=0.88):
    t = np.linspace(0, 2 * math.pi, 24)
    if axis == "z":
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
        cap0 = [list(zip(x, y, z0))]
        cap1 = [list(zip(x, y, z1))]
        ax.add_collection3d(Poly3DCollection(cap0, facecolors=color, edgecolors="#1E293B", linewidths=0.5, alpha=alpha))
        ax.add_collection3d(Poly3DCollection(cap1, facecolors=color, edgecolors="#1E293B", linewidths=0.5, alpha=alpha))


# ---------------------------------------------------------------------------
# Figure 1: Robot Architecture 3D CAD + Microscopic Needle-Pincher Zoom
# ---------------------------------------------------------------------------

def render_fig1_robot_architecture(cfg: NeuroThreadR1Config, out_path: str):
    fig = plt.figure(figsize=(16, 8.2), dpi=240)
    gs = GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.14)

    # Left: 3D CAD Assembly Overview
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    ax.set_facecolor("#F1F5F9")

    # Granite / Surgical Pedestal & Stereotactic Head Frame
    _draw_box_3d(ax, (0, 0, -140), (460, 440, 24), "#334155", alpha=0.92)
    # Gantry Columns (Rear Left & Right)
    _draw_box_3d(ax, (-180, 170, 40), (50, 55, 340), "#475569", alpha=0.90)
    _draw_box_3d(ax, (180, 170, 40), (50, 55, 340), "#475569", alpha=0.90)
    # Cross-Bridge Y/X Macro Linear Stage
    _draw_box_3d(ax, (0, 170, 195), (420, 75, 48), "#64748B", alpha=0.92)
    _draw_box_3d(ax, (0, 70, 185), (95, 250, 38), "#94A3B8", alpha=0.90)
    # X/Y Ironless Linear Motor Carriage
    _draw_box_3d(ax, (0, 0, 160), (90, 90, 44), "#0284C7", alpha=0.92)
    # Z Macro Linear Stage + Pneumatic Counterbalance
    _draw_box_3d(ax, (0, 18, 105), (56, 60, 125), "#CBD5E1", alpha=0.92)
    _draw_cyl_3d(ax, (-34, 24, 55), 14, 110, color="#0EA5E9", alpha=0.88)
    # 2-Axis Cortical-Normal Gimbal (Pitch/Roll Direct-Drive)
    _draw_box_3d(ax, (0, 0, 42), (76, 76, 20), "#F59E0B", alpha=0.90)
    # Optical / 5-Camera + Coaxial SS-OCT Turret Ring
    _draw_cyl_3d(ax, (0, 0, 12), 44, 24, color="#1E293B", alpha=0.88)
    # Quick-Swap Sterile Needle-Pincher Cartridge + VCA Housing
    _draw_cyl_3d(ax, (0, 0, -24), 14, 42, color="#38BDF8", alpha=0.95)
    # Needle extending to Cortical Surface
    ax.plot([0, 0], [0, 0], [-24, -68], color="#E11D48", lw=2.2)

    # Stereotactic Skull Clamp + Cortex Hemisphere Dome
    _draw_cyl_3d(ax, (0, 0, -108), 82, 18, color="#94A3B8", alpha=0.55)
    u_th = np.linspace(0, 2 * math.pi, 32)
    u_ph = np.linspace(0, 0.45 * math.pi, 16)
    TH, PH = np.meshgrid(u_th, u_ph)
    R_brain = 68.0
    Xb = R_brain * np.sin(PH) * np.cos(TH)
    Yb = R_brain * np.sin(PH) * np.sin(TH)
    Zb = -132.0 + R_brain * np.cos(PH)
    ax.plot_surface(Xb, Yb, Zb, color="#FDA4AF", alpha=0.72, linewidth=0.2, edgecolor="#F43F5E")

    # Optical OCT / Stereo Camera Cones
    for ang in np.linspace(0, 2 * math.pi, 5, endpoint=False):
        cx0, cy0 = 36 * math.cos(ang), 36 * math.sin(ang)
        ax.plot([cx0, 0], [cy0, 12 - 12], [12, -68], color="#22C55E", lw=1.0, ls="--", alpha=0.7)

    # Annotations in 3D placed clearly outside geometry
    ax.text(0, 175, 248, "Macro X-Y Ironless Stage\n(400x400 mm, +/-2.2 um)", fontsize=8.3, ha="center", fontweight="bold", color="#0F172A", zorder=12)
    ax.text(135, 10, 130, "Z-Stage + Air Balance\n(150 mm, 0.1 um scale)", fontsize=8.0, color="#0369A1", fontweight="bold", zorder=12)
    ax.text(135, -35, 50, "2-Axis Gimbal (+/-25 deg)", fontsize=8.0, color="#B45309", fontweight="bold", zorder=12)
    ax.text(135, -55, 5, "5-Cam + 1310nm SS-OCT", fontsize=8.0, color="#15803D", fontweight="bold", zorder=12)
    ax.text(135, -75, -45, "VCA + Sterile Cartridge\n(Zn 50 mm/s, swap <5s)", fontsize=8.0, color="#BE123C", fontweight="bold", zorder=12)
    ax.text(140, -10, -110, "Stereotactic Skull\n+ O22 mm Craniotomy", fontsize=8.0, color="#334155", zorder=12)

    ax.set_xlim(-240, 240)
    ax.set_ylim(-230, 230)
    ax.set_zlim(-155, 255)
    ax.set_xlabel("X (mm)", fontsize=8.5)
    ax.set_ylabel("Y (mm)", fontsize=8.5)
    ax.set_zlabel("Z (mm)", fontsize=8.5)
    ax.view_init(elev=22, azim=-48)
    ax.set_title("NeuroThread-R1 3D Architecture & Stereotactic Workspace", fontsize=11.5, fontweight="bold", pad=8)

    # Right: Microscopic Schematic of W-25Re Needle, Ø50 um Pincher & 4x16 um Polyimide Loop
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#0F172A")
    ax2.set_xlim(-180, 180)
    ax2.set_ylim(-240, 260)

    # Brain cortex & pia mater cross-section
    ax2.add_patch(patches.Rectangle((-180, -240), 360, 140, facecolor="#FDA4AF", alpha=0.28, edgecolor="none"))
    ax2.add_patch(patches.Rectangle((-180, -100), 360, 18, facecolor="#FB7185", alpha=0.65, edgecolor="#FECDD3", lw=1.0))
    ax2.text(-168, -94, "Pia Mater (25 um, E = 1.15 MPa)", color="#FFE4E6", fontsize=8.5, fontweight="bold")
    ax2.text(-168, -195, "Brain Gray Matter (mu_0 = 1.2 kPa, nu = 0.465)", color="#FECDD3", fontsize=8.5)

    # Pincher Support Guide Collar (upper)
    ax2.add_patch(patches.Rectangle((-46, 130), 92, 34, facecolor="#38BDF8", alpha=0.35, edgecolor="#7DD3FC", lw=1.4))
    ax2.text(54, 144, "Pincher Guide Collar\n(L_eff = 1.45 mm overhang)", color="#7DD3FC", fontsize=8.2, fontweight="bold")

    # W-25Re Stepped / Tapered Needle (centered at x=0)
    # Upper Ø40 um (x in [-20, 20], y in [140, 245]), Taper (y in [95, 140]), Distal Ø24 um (x in [-12, 12], y in [-35, 95]), Bevel tip (y in [-75, -35])
    needle_poly = np.array([
        [-20, 248], [-20, 140], [-12, 95], [-12, -35], [-1.5, -75],
        [1.5, -75], [12, -35], [12, 95], [20, 140], [20, 248]
    ])
    ax2.add_patch(patches.Polygon(needle_poly, closed=True, facecolor="#E2E8F0", edgecolor="#F8FAFC", lw=1.2))
    # Micro-hook notch at y = -32..-15
    hook_poly = np.array([[4, -32], [12, -32], [12, -16], [4, -22]])
    ax2.add_patch(patches.Polygon(hook_poly, closed=True, facecolor="#0F172A", edgecolor="#38BDF8", lw=1.0))

    # Ø50 um Tungsten Pincher Wire on right side
    pincher_x = [42, 42, 26, 26]
    pincher_y = [245, 50, 15, -18]
    ax2.plot(pincher_x, pincher_y, color="#FACC15", lw=5.5, solid_capstyle="round", label="Pincher (O50 um W-wire)")
    ax2.plot([26, 12], [-18, -24], color="#FACC15", lw=3.0, solid_capstyle="round")

    # Flexible 4x16 um Polyimide Thread & 16x50 um Distal Capture Loop
    thread_x = [90, 62, 34, 15, 8, 8]
    thread_y = [235, 155, 78, 10, -24, -24]
    ax2.plot(thread_x, thread_y, color="#F59E0B", lw=2.8, label="Polyimide Thread (4x16 um)")
    loop = patches.Ellipse((8, -24), width=16, height=34, fill=False, edgecolor="#FBBF24", lw=2.4)
    ax2.add_patch(loop)
    # Recording sites (IrOx gold pads)
    for sy in [180, 130, 80, 30]:
        tx = np.interp(sy, thread_y[::-1], thread_x[::-1])
        ax2.scatter([tx], [sy], color="#FEF08A", s=24, zorder=6)

    # Dimension callouts
    ax2.annotate("", xy=(-12, 30), xytext=(12, 30), arrowprops=dict(arrowstyle="<->", color="#38BDF8", lw=1.2))
    ax2.text(-108, 26, "O24 um Etched Tip\n(W-25Re, E=430 GPa)", color="#E0F2FE", fontsize=8.3, fontweight="bold")

    ax2.annotate("", xy=(-20, 210), xytext=(20, 210), arrowprops=dict(arrowstyle="<->", color="#38BDF8", lw=1.2))
    ax2.text(-132, 204, "O40 um Upper Shank", color="#E0F2FE", fontsize=8.3)

    ax2.text(38, -28, "16x50 um Loop\nin 16 um Hook", color="#FDE68A", fontsize=8.3, fontweight="bold")
    ax2.text(52, 42, "O50 um Tungsten Pincher\n(axial + rotary release)", color="#FEF08A", fontsize=8.3)
    ax2.text(-62, -62, "12 deg Bevel Tip\n(r_flat = 1.5 um)", color="#FDA4AF", fontsize=8.3)

    # OCT beam cone
    ax2.plot([-55, 0, 55], [250, -82, 250], color="#22C55E", lw=1.0, ls=":")
    ax2.text(-166, 238, "Coaxial 1310 nm SS-OCT Beam\n(200 Hz Surface Tracking)", color="#4ADE80", fontsize=8.2)

    ax2.set_xlabel("Radial Position r (um)", fontsize=9)
    ax2.set_ylabel("Axial Position z (um)", fontsize=9)
    ax2.set_title("Microscopic Cartridge Detail: W-25Re Needle + Pincher + Thread", fontsize=11.5, fontweight="bold", pad=8)
    ax2.grid(True, color="#1E293B", lw=0.6)

    fig.suptitle("NeuroThread-R1: Cortical Electrode Implantation Robot Architecture", fontsize=14, fontweight="bold", y=0.98)
    plt.savefig(out_path, bbox_inches="tight", dpi=240)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: 4-Phase Axisymmetric FEM Mesh & Stress/Strain Fields
# ---------------------------------------------------------------------------

def render_fig2_fem_stages(npz_path: str, out_path: str):
    data = np.load(npz_path)
    coords = data["coords"]
    elems = data["elems"]
    z_tip = data["d24_z_tip"]
    forces = data["d24_force_mn"]
    u_all = data["d24_u"]
    vm_all = data["d24_vm"]
    eps_all = data["d24_eps"]

    # Pick 4 representative stages:
    # 1) Peak Dimpling just before puncture (argmax force in forward phase)
    idx_deep = int(np.argmin(z_tip))
    idx_punc = int(np.argmax(forces[: max(2, min(idx_deep, 41))]))
    # 2) Post-puncture relaxation (idx_punc + 2)
    idx_post = min(len(z_tip) - 1, idx_punc + 2)
    # 3) Deep insertion at z_tip = -3.0 mm (argmin z_tip)
    # 4) Retracted recovery (last frame)
    idx_ret = len(z_tip) - 1

    stage_indices = [idx_punc, idx_post, idx_deep, idx_ret]
    stage_titles = [
        f"Phase I: Pial Dimpling Peak\n(z_tip={z_tip[idx_punc]:.2f} mm, F={forces[idx_punc]:.3f} mN)",
        f"Phase II: Post-Puncture Drop\n(z_tip={z_tip[idx_post]:.2f} mm, F={forces[idx_post]:.3f} mN)",
        f"Phase III: Deep Insertion (3 mm)\n(z_tip={z_tip[idx_deep]:.2f} mm, F={forces[idx_deep]:.3f} mN)",
        f"Phase IV: Retraction & Retention\n(z_tip={z_tip[idx_ret]:.2f} mm, F={forces[idx_ret]:.3f} mN)",
    ]

    fig, axes = plt.subplots(1, 4, figsize=(17.5, 5.8), dpi=240, sharey=True)
    vmax_vm = float(np.percentile(vm_all[idx_punc], 98.5))
    vmax_vm = max(40.0, vmax_vm)

    for ax, idx, title in zip(axes, stage_indices, stage_titles):
        u = u_all[idx].reshape(-1, 2)
        def_coords = coords + u
        vm = vm_all[idx]

        # Mirror axisymmetric field (-R, +R) for vivid cross-sectional view
        polys_pos = def_coords[elems]
        polys_neg = polys_pos.copy()
        polys_neg[:, :, 0] *= -1.0
        all_polys = np.concatenate([polys_neg, polys_pos], axis=0)
        all_vals = np.concatenate([vm, vm], axis=0)

        pc = PolyCollection(
            all_polys, array=all_vals, cmap="inferno",
            clim=(0.0, 220.0), edgecolors="#1E293B", linewidths=0.14
        )
        ax.add_collection(pc)

        # Overlay needle shaft up to current z_tip
        zt = float(z_tip[idx])
        if idx <= idx_deep:
            # Draw Ø24 um needle (r = 0.012 mm)
            z_needle_pts = np.linspace(zt, 0.35, 30)
            r_needle_pts = np.minimum(0.012, 0.0015 + (z_needle_pts - zt) * math.tan(math.radians(12.0)))
            nx = np.concatenate([-r_needle_pts[::-1], r_needle_pts])
            nz = np.concatenate([z_needle_pts[::-1], z_needle_pts])
            ax.fill(nx, nz, facecolor="#38BDF8", edgecolor="#F8FAFC", lw=0.8, alpha=0.92, zorder=5)
        else:
            # Retracted: show left-behind flexible polyimide thread (4 um half-width ~ 0.008 mm visual)
            ax.plot([0.0, 0.0], [-2.95, 0.25], color="#FACC15", lw=2.2, label="Implanted Thread", zorder=5)
            ax.legend(loc="lower right", fontsize=7.5, framealpha=0.85)

        ax.set_xlim(-0.35, 0.35)
        ax.set_ylim(-3.35, 0.22)
        ax.set_xlabel("Radial r (mm)", fontsize=9)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.axhline(0.0, color="#64748B", lw=0.7, ls="--")

    axes[0].set_ylabel("Cortical Depth z (mm)", fontsize=9.5)
    cbar = fig.colorbar(pc, ax=axes.ravel().tolist(), shrink=0.88, pad=0.02)
    cbar.set_label("Von Mises Cauchy Stress (kPa)", fontsize=9.5)
    fig.suptitle("Axisymmetric Nonlinear FEM: 4-Phase Ø24 um Needle Implantation & Retraction", fontsize=13.5, fontweight="bold", y=1.01)
    plt.savefig(out_path, bbox_inches="tight", dpi=240)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Force-Depth Cycles & Parametric FEM Comparisons
# ---------------------------------------------------------------------------

def render_fig3_parametric(tissue_summary: Dict, npz_path: str, out_path: str):
    d24 = tissue_summary["diameter_study"]["d24_um"]
    d40 = tissue_summary["diameter_study"]["d40_um"]
    d80 = tissue_summary["diameter_study"]["d80_um"]
    v05 = tissue_summary["speed_study"]["v_0_5_mm_s"]
    v20 = tissue_summary["speed_study"]["v_2_0_mm_s"]
    v10 = tissue_summary["speed_study"]["v_10_0_mm_s"]
    chr_res = tissue_summary["chronic_micromotion"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=240)

    # Panel A: Full Insertion + Retraction Cycle (Ø24 um, v=2 mm/s)
    ax = axes[0, 0]
    z = -np.array(d24["z_tip_mm"])
    f = np.array(d24["force_mn"])
    idx_max_z = int(np.argmax(z))
    ax.plot(z[: idx_max_z + 1], f[: idx_max_z + 1], color="#0284C7", lw=2.3, label="Insertion (0 -> 3.0 mm)")
    ax.plot(z[idx_max_z:], f[idx_max_z:], color="#E11D48", lw=2.1, ls="--", label="Retraction (3.0 -> 0 mm)")
    idx_p = int(np.argmax(f[: min(idx_max_z, 41)]))
    ax.scatter([z[idx_p]], [f[idx_p]], color="#F59E0B", s=65, zorder=6)
    ax.annotate(
        f"Pial Puncture Peak\nF_p = {d24['puncture_force_mn']:.3f} mN\nDimple = {d24['dimpling_depth_um']:.1f} um",
        xy=(z[idx_p], f[idx_p]), xytext=(z[idx_p] + 0.45, f[idx_p] + 0.12),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.2),
        fontsize=8.5, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF3C7", ec="#F59E0B"),
    )
    ax.axhline(0, color="#64748B", lw=0.8)
    ax.set_xlabel("Needle Tip Command Depth (mm)", fontsize=9.5)
    ax.set_ylabel("Axial Force Fz (mN)", fontsize=9.5)
    ax.set_title("A. Full Implantation & Retraction Cycle (Ø24 um, 2.0 mm/s)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, alpha=0.35)

    # Panel B: Needle Diameter Parametric Study (24 vs 40 vs 80 um)
    ax = axes[0, 1]
    for label, res, col in [
        (f"Ø24 um (R1 Etched): Fp={d24['puncture_force_mn']:.3f} mN, Dimple={d24['dimpling_depth_um']:.0f} um", d24, "#0284C7"),
        (f"Ø40 um (Unetched): Fp={d40['puncture_force_mn']:.3f} mN, Dimple={d40['dimpling_depth_um']:.0f} um", d40, "#F59E0B"),
        (f"Ø80 um (Rigid Probe): Fp={d80['puncture_force_mn']:.3f} mN, Dimple={d80['dimpling_depth_um']:.0f} um", d80, "#DC2626"),
    ]:
        zf = -np.array(res["z_tip_mm"])
        ff = np.array(res["force_mn"])
        im = int(np.argmax(zf))
        ax.plot(zf[: im + 1], ff[: im + 1], lw=2.2, color=col, label=label)
    ax.set_xlabel("Needle Tip Command Depth (mm)", fontsize=9.5)
    ax.set_ylabel("Insertion Force Fz (mN)", fontsize=9.5)
    ax.set_title("B. Needle Diameter Parametric Study (Ø24 vs Ø40 vs Ø80 um)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(True, alpha=0.35)

    # Panel C: Insertion Speed Viscoelastic Study (0.5 vs 2.0 vs 10.0 mm/s)
    ax = axes[1, 0]
    for label, res, col in [
        (f"0.5 mm/s (visco x{v05['visco_factor']:.2f}): Fp={v05['puncture_force_mn']:.3f} mN", v05, "#10B981"),
        (f"2.0 mm/s (visco x{v20['visco_factor']:.2f}): Fp={v20['puncture_force_mn']:.3f} mN", v20, "#0284C7"),
        (f"10.0 mm/s (visco x{v10['visco_factor']:.2f}): Fp={v10['puncture_force_mn']:.3f} mN", v10, "#7C3AED"),
    ]:
        zf = -np.array(res["z_tip_mm"])
        ff = np.array(res["force_mn"])
        im = int(np.argmax(zf))
        ax.plot(zf[: im + 1], ff[: im + 1], lw=2.2, color=col, label=label)
    ax.set_xlabel("Needle Tip Command Depth (mm)", fontsize=9.5)
    ax.set_ylabel("Insertion Force Fz (mN)", fontsize=9.5)
    ax.set_title("C. Viscoelastic Speed Effect (0.5 vs 2.0 vs 10.0 mm/s, Ø24 um)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2)
    ax.grid(True, alpha=0.35)

    # Panel D: Chronic Micromotion FEM (Polyimide Thread vs Rigid Silicon Probe)
    ax = axes[1, 1]
    data = np.load(npz_path)
    chr_coords = data["chr_coords"]
    chr_elems = data["chr_elems"]
    pi_vm = data["chr_pi_vm"]
    si_vm = data["chr_si_vm"]

    # Show bar + log-scale near-field stress comparison
    categories = ["Peak Cortical\nStress (kPa)", "Peak Cortical\nStrain (%)"]
    pi_vals = [chr_res["polyimide_peak_vm_kpa"], chr_res["polyimide_peak_strain_pct"]]
    si_vals = [chr_res["silicon_peak_vm_kpa"], chr_res["silicon_peak_strain_pct"]]

    x_pos = np.arange(len(categories))
    w = 0.32
    b1 = ax.bar(x_pos - w / 2, pi_vals, width=w, color="#10B981", edgecolor="#065F46", label="Polyimide Thread (4x16 um, E=3.5 GPa)")
    b2 = ax.bar(x_pos + w / 2, si_vals, width=w, color="#DC2626", edgecolor="#7F1D1D", label="Rigid Silicon Probe (50x50 um, E=160 GPa)")
    for rect in b1:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.15, f"{rect.get_height():.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#065F46")
    for rect in b2:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.15, f"{rect.get_height():.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#7F1D1D")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(categories, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Chronic Tissue Stress (kPa) / Strain (%)", fontsize=9.5)
    ax.set_ylim(0, max(si_vals) * 1.28)
    ax.set_title(
        f"D. Chronic +/-50 um Brain Micromotion FEM ({chr_res['stress_reduction_factor']}x Stress Reduction)",
        fontsize=10.5, fontweight="bold",
    )
    ax.legend(loc="upper left", fontsize=8.2)
    ax.grid(True, axis="y", alpha=0.35)

    fig.suptitle("NeuroThread-R1 Finite Element Parametric & Chronic Micromotion Analysis", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=240)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: 1D Beam FEM Needle Buckling & Polyimide Comparison
# ---------------------------------------------------------------------------

def render_fig4_buckling(buck: Dict, out_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=240)

    # Panel A: Normalized Buckling Mode Shapes
    ax = axes[0]
    x = np.array(buck["x_mm"])
    ax.plot(x, buck["mode1_unsup"], color="#DC2626", lw=2.3, label=f"Unsupported 6.0mm (Pcr={buck['unsupported_needle_6mm_pcr_mn']:.2f} mN)")
    ax.plot(x, buck["mode1_pincher"], color="#0284C7", lw=2.3, label=f"Pincher Collar @4.55mm (Pcr={buck['pincher_supported_pcr_mn']:.2f} mN)")
    ax.plot(x, buck["mode1_pincher_engaged"], color="#10B981", lw=2.3, ls="--", label=f"Pincher+Pia Tip (Pcr={buck['pincher_engaged_pcr_mn']:.2f} mN)")
    ax.axvline(4.55, color="#F59E0B", lw=1.6, ls=":", label="Pincher Guide Collar")
    ax.set_xlabel("Axial Position from Hub (mm)", fontsize=9.5)
    ax.set_ylabel("Normalized Transverse Mode Shape w(x)", fontsize=9.5)
    ax.set_title("A. First Buckling Eigenmodes (Tapered W-25Re)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="best", fontsize=7.6)
    ax.grid(True, alpha=0.35)

    # Panel B: P_cr vs Unsupported Length L_eff
    ax = axes[1]
    L_sw = np.array(buck["sweep_length_mm"])
    ax.semilogy(L_sw, buck["sweep_pcr_free_mn"], color="#0284C7", lw=2.3, marker="o", ms=4, label="Free Tip Cantilever (Ø24 um)")
    ax.semilogy(L_sw, buck["sweep_pcr_engaged_mn"], color="#10B981", lw=2.3, marker="s", ms=4, label="Tip-Engaged Guide (Ø24 um)")
    fp = buck["puncture_force_ref_mn"]
    ax.axhline(fp, color="#E11D48", lw=2.0, ls="--", label=f"FEM Pial Puncture Force ({fp:.3f} mN)")
    ax.axhspan(0, fp, color="#FDA4AF", alpha=0.18)
    ax.axvline(1.45, color="#F59E0B", lw=1.5, ls=":", label="Pincher Overhang (1.45 mm)")
    ax.set_xlabel("Unsupported Distal Overhang L_eff (mm)", fontsize=9.5)
    ax.set_ylabel("Critical Buckling Load P_cr (mN, log)", fontsize=9.5)
    ax.set_title("B. Critical Buckling Load vs Pincher Overhang", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(True, which="both", alpha=0.3)

    # Panel C: Log-scale Structural Capacity Bar Comparison
    ax = axes[2]
    labels = [
        "Bare PI\n(4x16 um)",
        "FEM Pial\nFp",
        "W-25Re\n(L=6 mm)",
        "W-25Re +\nPincher",
        "Pincher +\nDimple",
    ]
    vals = [
        buck["polyimide_thread_pcr_mn"],
        fp,
        buck["unsupported_needle_6mm_pcr_mn"],
        buck["pincher_supported_pcr_mn"],
        buck["pincher_engaged_pcr_mn"],
    ]
    cols = ["#94A3B8", "#E11D48", "#F59E0B", "#0284C7", "#10B981"]
    bars = ax.bar(range(len(labels)), vals, color=cols, edgecolor="#1E293B", width=0.58)
    ax.set_yscale("log")
    ax.set_ylim(3e-5, max(vals) * 3.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.25, f"{v:.4g}\nmN", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.0, fontweight="bold")
    ax.set_ylabel("Force / Buckling Load (mN, log)", fontsize=9.5)
    ax.set_title("C. Why Shuttle Needle + Pincher Are Essential", fontsize=10.5, fontweight="bold")
    ax.grid(True, which="both", axis="y", alpha=0.3)

    fig.suptitle(
        f"Beam FEM Buckling Analysis (Analytical Benchmark Error = {buck['benchmark']['fixed_pinned_err_pct']:.1e}%)",
        fontsize=13.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=240)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: 64-Thread Vascular-Avoidance Plan & 2 kHz OCT Control
# ---------------------------------------------------------------------------

def render_fig5_vasculature_and_control(plan: Dict, ctrl: Dict, out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4), dpi=240, gridspec_kw={"width_ratios": [1.0, 1.2]})

    # Left: Ø22 mm Craniotomy Vasculature + 64-Thread TSP Path
    ax = axes[0]
    ax.set_facecolor("#FEF2F2")
    cran_circle = patches.Circle((0, 0), 11.0, facecolor="#FFE4E6", edgecolor="#334155", lw=2.2)
    ax.add_patch(cran_circle)
    for seg in plan["vessel_segments"]:
        col = "#DC2626" if seg["kind"] == "artery" else "#2563EB"
        lw = max(0.8, seg["radius_um"] / 36.0)
        ax.plot([seg["x0"], seg["x1"]], [seg["y0"], seg["y1"]], color=col, lw=lw, alpha=0.82, solid_capstyle="round")

    pts = np.array(plan["targets_xy_mm"])
    ax.plot(pts[:, 0], pts[:, 1], color="#0F172A", lw=1.1, ls="--", alpha=0.75, label=f"2-Opt TSP Tour ({plan['tsp_path_length_mm']} mm)")
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=plan["clearances_um"], cmap="viridis", s=46, edgecolor="#FFFFFF", lw=0.7, zorder=5, label="64 Thread Targets (>=150 um keepout)")
    cbar = fig.colorbar(sc, ax=ax, shrink=0.82)
    cbar.set_label("Vessel Wall Clearance (um)", fontsize=8.5)
    ax.scatter([pts[0, 0]], [pts[0, 1]], color="#22C55E", s=110, marker="*", edgecolor="#064E3B", zorder=6, label="Thread #1 Start")
    ax.set_xlim(-12.2, 12.2)
    ax.set_ylim(-12.2, 12.2)
    ax.set_aspect("equal")
    ax.set_xlabel("Cortical X (mm)", fontsize=9.5)
    ax.set_ylabel("Cortical Y (mm)", fontsize=9.5)
    ax.set_title(
        f"A. O22 mm Craniotomy: 64-Thread Vascular Avoidance\n(Min Clearance={plan['min_vessel_clearance_um']} um, Path -{plan['path_reduction_pct']}%)",
        fontsize=10.5, fontweight="bold",
    )
    ax.legend(loc="lower left", fontsize=7.6, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Right: 2 kHz OCT Brain-Pulsation Compensation + FEM Load-Cell Trace
    gs_r = axes[1].get_subplotspec().subgridspec(2, 1, hspace=0.32)
    axes[1].axis("off")
    ax_top = fig.add_subplot(gs_r[0, 0])
    ax_bot = fig.add_subplot(gs_r[1, 0])

    t = np.array(ctrl["t_s"])
    zc = np.array(ctrl["z_cortex_um"])
    ze = np.array(ctrl["z_est_um"])
    err = np.array(ctrl["tracking_err_um"])
    lc = np.array(ctrl["load_cell_mn"])

    ax_top.plot(t, zc, color="#E11D48", lw=2.0, label=f"Brain Pulsation (RMS={ctrl['uncompensated_pulsation_rms_um']} um)")
    ax_top.plot(t, ze, color="#0284C7", lw=1.5, ls="--", label="200 Hz OCT + Kalman Pred.")
    ax_top.plot(t, err, color="#10B981", lw=1.7, label=f"Tracking Error (RMS={ctrl['compensated_tracking_rms_um']} um, -{ctrl['pulsation_attenuation_db']} dB)")
    ax_top.set_ylabel("Displacement (um)", fontsize=9)
    ax_top.set_title("B. 2 kHz Voice-Coil Brain Pulsation Compensation (Cardiac 1.2 Hz + Resp. 0.25 Hz)", fontsize=10.2, fontweight="bold")
    ax_top.legend(loc="upper right", fontsize=7.6)
    ax_top.grid(True, alpha=0.35)

    ax_bot.plot(t, lc, color="#7C3AED", lw=2.0, label="Load-Cell Force Fz(t) (coupled to FEM)")
    if ctrl["puncture_detected_time_s"]:
        tp = ctrl["puncture_detected_time_s"]
        ax_bot.axvline(tp, color="#F59E0B", lw=1.8, ls="--", label=f"Auto Puncture Detect (t={tp:.3f} s)")
    ax_bot.axhline(0, color="#64748B", lw=0.7)
    ax_bot.set_xlabel("Single-Thread Cycle Time t (s)", fontsize=9.5)
    ax_bot.set_ylabel("Axial Force (mN)", fontsize=9)
    ax_bot.set_title("C. Real-Time Insertion / Retraction Load-Cell Feedback", fontsize=10.2, fontweight="bold")
    ax_bot.legend(loc="upper right", fontsize=8.0)
    ax_bot.grid(True, alpha=0.35)

    fig.suptitle("NeuroThread-R1 Surgical Planning & Closed-Loop OCT Motion Compensation", fontsize=13.5, fontweight="bold", y=1.01)
    plt.savefig(out_path, bbox_inches="tight", dpi=240)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Blueprint DWG-01: ISO-A3 Engineering Assembly Drawing
# ---------------------------------------------------------------------------

def render_blueprint_dwg01(cfg: NeuroThreadR1Config, err_budget: Dict, bom: List[Dict], out_path: str):
    fig = plt.figure(figsize=(16.5, 11.7), dpi=220)  # ISO A3 landscape ratio
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 420)
    ax.set_ylim(0, 297)
    ax.axis("off")

    # Outer ISO border & inner drawing frame
    ax.add_patch(patches.Rectangle((8, 8), 404, 281, fill=False, edgecolor="#0F172A", lw=2.0))
    ax.add_patch(patches.Rectangle((12, 12), 396, 273, fill=False, edgecolor="#0F172A", lw=1.0))

    # Title block (bottom right)
    ax.add_patch(patches.Rectangle((248, 12), 160, 44, facecolor="#F8FAFC", edgecolor="#0F172A", lw=1.4))
    ax.plot([248, 408], [42, 42], color="#0F172A", lw=1.0)
    ax.plot([248, 408], [26, 26], color="#0F172A", lw=1.0)
    ax.plot([328, 328], [12, 42], color="#0F172A", lw=1.0)
    ax.text(328, 48, "NEUROTHREAD-R1 CORTICAL IMPLANTATION ROBOT — GENERAL ASSEMBLY", ha="center", va="center", fontsize=9.2, fontweight="bold")
    ax.text(288, 34, "DWG NO: NT-R1-DWG-01\nUNITS: mm / um", ha="center", va="center", fontsize=7.5)
    ax.text(368, 34, "TOL: ISO 2768-fH\nSCALE: NTS (1:4 / 200:1)", ha="center", va="center", fontsize=7.5)
    ax.text(288, 19, f"RSS TARGETING: {err_budget['rss_lateral_targeting_um']} um\nCYCLE: 1.42 s / thread", ha="center", va="center", fontsize=7.5)
    ax.text(368, 19, "NEEDLE: W-25Re O24 um\nARRAY: 64 Threads / 1024 Ch", ha="center", va="center", fontsize=7.5)

    # View 1 (Top-Left): Front Orthographic Elevation
    ax.text(105, 274, "VIEW A: FRONT ELEVATION (MACRO 3-AXIS STAGE + GIMBAL + OCT)", ha="center", fontsize=9.5, fontweight="bold")
    ax.add_patch(patches.Rectangle((22, 140), 175, 130, fill=False, edgecolor="#CBD5E1", lw=0.8))
    # Base granite table
    ax.add_patch(patches.Rectangle((34, 148), 150, 12, facecolor="#E2E8F0", edgecolor="#0F172A", lw=1.2))
    # Gantry columns + top bridge
    ax.add_patch(patches.Rectangle((40, 160), 16, 92, facecolor="#CBD5E1", edgecolor="#0F172A", lw=1.1))
    ax.add_patch(patches.Rectangle((162, 160), 16, 92, facecolor="#CBD5E1", edgecolor="#0F172A", lw=1.1))
    ax.add_patch(patches.Rectangle((36, 240), 146, 16, facecolor="#94A3B8", edgecolor="#0F172A", lw=1.2))
    # X/Y Carriage + Z Slide + Gimbal
    ax.add_patch(patches.Rectangle((88, 224), 42, 16, facecolor="#BAE6FD", edgecolor="#0284C7", lw=1.1))
    ax.add_patch(patches.Rectangle((98, 192), 22, 32, facecolor="#E0F2FE", edgecolor="#0284C7", lw=1.1))
    ax.add_patch(patches.Rectangle((92, 182), 34, 10, facecolor="#FDE68A", edgecolor="#B45309", lw=1.1))
    ax.add_patch(patches.Rectangle((104, 169), 10, 13, facecolor="#38BDF8", edgecolor="#0F172A", lw=1.0))
    ax.plot([109, 109], [169, 158], color="#E11D48", lw=1.5)
    # Dimension lines
    ax.annotate("", xy=(36, 263), xytext=(182, 263), arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=0.9))
    ax.text(109, 266, "540 mm Envelope (400 mm X/Y Travel)", ha="center", fontsize=7.5)
    ax.annotate("", xy=(188, 148), xytext=(188, 256), arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=0.9))
    ax.text(191, 202, "480 mm\n(150 mm Z)", va="center", fontsize=7.2)

    # View 2 (Top-Right): Section Detail of Needle-Pincher Quick-Swap Cartridge (200:1)
    ax.text(305, 274, "DETAIL B: QUICK-SWAP NEEDLE-PINCHER CARTRIDGE (SECTION)", ha="center", fontsize=9.5, fontweight="bold")
    ax.add_patch(patches.Rectangle((208, 140), 192, 130, fill=False, edgecolor="#CBD5E1", lw=0.8))
    # Cartridge housing & kinematic datum
    ax.add_patch(patches.Rectangle((268, 228), 72, 24, facecolor="#E0F2FE", edgecolor="#0284C7", lw=1.2))
    ax.text(304, 240, "3-Ball Kinematic Mount (<5 s Swap)", ha="center", va="center", fontsize=7.5, fontweight="bold")
    # VCA & Load Cell
    ax.add_patch(patches.Rectangle((278, 202), 52, 22, facecolor="#BAE6FD", edgecolor="#0369A1", lw=1.0))
    ax.text(304, 213, "8.2g VCA + 0.01 mN Load Cell", ha="center", va="center", fontsize=7.2)
    # Tapered needle + pincher guide
    ax.plot([304, 304], [202, 152], color="#0F172A", lw=2.2)
    ax.add_patch(patches.Rectangle((292, 168), 24, 9, facecolor="#FDE68A", edgecolor="#B45309", lw=1.0))
    ax.plot([318, 312], [200, 158], color="#D97706", lw=1.8)
    ax.text(335, 173, "Pincher Collar\n(L_eff = 1.45 mm)", fontsize=7.3, color="#92400E")
    ax.text(222, 156, "W-25Re Needle\nO40 -> O24 um\n12 deg Bevel", fontsize=7.3, color="#0F172A")
    ax.text(326, 153, "16x50 um PI Loop\n4x16 um Thread", fontsize=7.3, color="#BE123C")

    # View 3 (Bottom-Left): Error Budget & Tolerance Table + BOM Table
    ax.text(130, 128, "BILL OF MATERIALS & POSITIONING ERROR BUDGET (ISO 2768-fH)", ha="center", fontsize=9.5, fontweight="bold")
    y_row = 117
    headers = ["Subsystem", "Key Hardware Specification", "Accuracy / Margin"]
    ax.add_patch(patches.Rectangle((22, y_row), 216, 8, facecolor="#1E293B", edgecolor="#0F172A", lw=0.8))
    ax.text(25, y_row + 4, headers[0], color="#FFFFFF", va="center", fontsize=7.5, fontweight="bold")
    ax.text(66, y_row + 4, headers[1], color="#FFFFFF", va="center", fontsize=7.5, fontweight="bold")
    ax.text(174, y_row + 4, headers[2], color="#FFFFFF", va="center", fontsize=7.5, fontweight="bold")

    for i, item in enumerate(bom):
        y_row -= 10
        bg = "#F8FAFC" if i % 2 == 0 else "#FFFFFF"
        ax.add_patch(patches.Rectangle((22, y_row), 216, 10, facecolor=bg, edgecolor="#94A3B8", lw=0.6))
        ax.text(25, y_row + 5, item["subsys"], va="center", fontsize=7.0, fontweight="bold")
        ax.text(66, y_row + 5, item["component"], va="center", fontsize=6.4)
        ax.text(174, y_row + 5, item["spec"], va="center", fontsize=6.4, color="#0369A1")

    # Right Middle Note Box: Critical Tolerances & Safety
    ax.add_patch(patches.Rectangle((248, 64), 160, 68, facecolor="#F8FAFC", edgecolor="#0F172A", lw=1.0))
    ax.text(254, 124, "CRITICAL MANUFACTURING & SAFETY NOTES:", fontsize=8.0, fontweight="bold")
    notes = (
        f"1. Global RSS Lateral Targeting Error: {err_budget['rss_lateral_targeting_um']} um (< 10 um target)\n"
        f"2. Global RSS Axial Depth Error: {err_budget['rss_axial_depth_um']} um (OCT + VCA closed-loop)\n"
        f"3. Vessel Keep-Out Margin: 150.0 um (3-sigma safety margin: {err_budget['safety_margin_vs_vessel_keepout_um']} um)\n"
        "4. Needle Concentricity (O40->O24 um Etch): <= 1.2 um TIR; Surface Ra <= 0.08 um\n"
        "5. Pincher Guide Clearance: 4.0 +/- 1.0 um; Magnetic Cartridge Repeatability <= 2.5 um\n"
        "6. Sterilization: Ethylene Oxide / Autoclave detachable W-25Re cartridge (< 5 s swap)"
    )
    ax.text(254, 115, notes, va="top", fontsize=7.1, linespacing=1.45, color="#1E293B")

    plt.savefig(out_path, dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Master Pipeline Runner
# ---------------------------------------------------------------------------

def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("blueprints", exist_ok=True)

    cfg = NeuroThreadR1Config()
    cfg_dict = export_config_dict(cfg)

    print("=== Step 1: Running Tissue Insertion & Chronic Micromotion FEM ===")
    tissue_fem = run_all_tissue_fem(output_dir="outputs")

    print("=== Step 2: Running 1D Beam FEM Needle Buckling ===")
    p_ref = tissue_fem["diameter_study"]["d24_um"]["puncture_force_mn"]
    buckling_fem = run_all_buckling_analyses(puncture_force_mn=p_ref)

    print("=== Step 3: Running 64-Thread Vascular Planning & 2 kHz OCT Control ===")
    plan = plan_64_threads_vascular_avoidance(num_threads=64, keepout_um=150.0)
    d24 = tissue_fem["diameter_study"]["d24_um"]
    ctrl = simulate_oct_pulsation_control(
        fem_z_tip_mm=np.array(d24["z_tip_mm"]),
        fem_force_mn=np.array(d24["force_mn"]),
    )

    print("=== Step 4: Rendering Engineering Figures & ISO-A3 Blueprint ===")
    npz_path = os.path.join("outputs", "fem_tissue_snapshots.npz")
    render_fig1_robot_architecture(cfg, "outputs/fig1_robot_architecture_cad.png")
    render_fig2_fem_stages(npz_path, "outputs/fig2_fem_mesh_and_stages.png")
    render_fig3_parametric(tissue_fem, npz_path, "outputs/fig3_fem_force_parametric.png")
    render_fig4_buckling(buckling_fem, "outputs/fig4_fem_needle_buckling.png")
    render_fig5_vasculature_and_control(plan, ctrl, "outputs/fig5_vasculature_and_control.png")
    render_blueprint_dwg01(
        cfg, cfg_dict["error_budget"], cfg_dict["bom"],
        "blueprints/DWG-01_neurothread_r1_assembly.png"
    )

    # Save compact consolidated JSON metrics (strip large time-series arrays where appropriate, keep summary + key arrays)
    def _compact_fem_entry(e: Dict) -> Dict:
        return {k: v for k, v in e.items() if not isinstance(v, list)}

    metrics = {
        "robot_config": {
            "robot_name": cfg.robot_name,
            "reference_system": cfg.reference_system,
            "craniotomy_diam_mm": cfg.craniotomy_diam_mm,
            "gantry_envelope_mm": list(cfg.gantry_envelope_mm),
            "error_budget": cfg_dict["error_budget"],
            "cycle_time": cfg_dict["cycle_time"],
            "bom": cfg_dict["bom"],
        },
        "fem_verification": {
            "patch_test": tissue_fem["patch_test"],
            "mesh_convergence": {
                "coarse_24x30": _compact_fem_entry(tissue_fem["mesh_convergence"]["coarse_24x30"]),
                "baseline_34x44": _compact_fem_entry(tissue_fem["mesh_convergence"]["baseline_34x44"]),
                "fine_46x58": _compact_fem_entry(tissue_fem["mesh_convergence"]["fine_46x58"]),
                "puncture_diff_pct": tissue_fem["mesh_convergence"]["puncture_diff_pct"],
                "dimple_diff_pct": tissue_fem["mesh_convergence"]["dimple_diff_pct"],
            },
        },
        "fem_diameter_study": {
            k: _compact_fem_entry(v) for k, v in tissue_fem["diameter_study"].items()
        },
        "fem_speed_study": {
            k: _compact_fem_entry(v) for k, v in tissue_fem["speed_study"].items()
        },
        "fem_chronic_micromotion": tissue_fem["chronic_micromotion"],
        "fem_needle_buckling": {
            k: v for k, v in buckling_fem.items() if not isinstance(v, list)
        },
        "vascular_planning": {
            "num_planned_threads": plan["num_planned_threads"],
            "keepout_margin_um": plan["keepout_margin_um"],
            "min_vessel_clearance_um": plan["min_vessel_clearance_um"],
            "mean_vessel_clearance_um": plan["mean_vessel_clearance_um"],
            "naive_path_length_mm": plan["naive_path_length_mm"],
            "tsp_path_length_mm": plan["tsp_path_length_mm"],
            "path_reduction_pct": plan["path_reduction_pct"],
            "mean_xy_transit_s": plan["mean_xy_transit_s"],
        },
        "oct_pulsation_control": {
            k: v for k, v in ctrl.items() if not isinstance(v, list)
        },
    }

    # Also save planning+control compact archive for HTML5 interactive viewer
    np.savez_compressed(
        "outputs/planning_and_control.npz",
        targets_xy_mm=np.array(plan["targets_xy_mm"], dtype=np.float32),
        clearances_um=np.array(plan["clearances_um"], dtype=np.float32),
        t_s=np.array(ctrl["t_s"], dtype=np.float32),
        z_cortex_um=np.array(ctrl["z_cortex_um"], dtype=np.float32),
        z_est_um=np.array(ctrl["z_est_um"], dtype=np.float32),
        tracking_err_um=np.array(ctrl["tracking_err_um"], dtype=np.float32),
        load_cell_mn=np.array(ctrl["load_cell_mn"], dtype=np.float32),
    )

    with open("outputs/neurothread_r1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("Saved all figures, blueprint, and outputs/neurothread_r1_metrics.json!")


if __name__ == "__main__":
    main()
