"""Generate fig16_mujoco_or_layout_sim.png combining 4 verified MuJoCo 4.0 OR renders
and live closed-loop cart wheel-in, floor brake, Mayfield dock, and joint telemetry.
"""

from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


SIM_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/mujoco_or_sim"
OUT_PATH = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/outputs/fig16_mujoco_or_layout_sim.png"

VIEWS = [
    ("or_view_01_topdown_layout.png", "A. Clinical OR Functional Zoning (Top-Down Layout)"),
    ("or_view_02_persp_wheelin.png", "B. Phase 1: Mobile Cart Wheel-In from Head-Left Bay (t=1.50 s)"),
    ("or_view_03_persp_docked.png", "C. Phase 2: Hydraulic Floor Lock & Mayfield Docking (t=5.70 s)"),
    ("or_view_04_head_macro_insertion.png", "D. Phase 4: Yaw/Pitch Cortical Alignment & Needle Insertion (t=9.33 s)"),
]


def main() -> None:
    with open(os.path.join(SIM_DIR, "mujoco_or_metrics.json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    traj = data["trajectory"]
    t = traj["t"]

    fig = plt.figure(figsize=(18.0, 12.2), dpi=200, facecolor="#F8FAFC")
    fig.suptitle(
        "NeuroThread-R1 Neurosurgical OR Layout & Mobile Wheel-In Simulation (MuJoCo 4.0.0)",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
        y=0.978,
    )
    fig.text(
        0.5,
        0.950,
        (
            f"Supine Patient + Mayfield 3-Pin Clamp + Head-of-Bed Wheel-In Cart | Pure Vision-Guided (Markerless) | "
            f"Docking Pos Err: {data['docking_pos_error_mm']} mm | "
            f"Min OR Structural Clearance: {data['min_or_clearance_mm']} mm | "
            f"Floor Jack Stroke: {data['floor_brake_stroke_mm']} mm"
        ),
        ha="center",
        fontsize=10.2,
        color="#334155",
    )

    view_boxes = [
        [0.03, 0.61, 0.455, 0.305],
        [0.515, 0.61, 0.455, 0.305],
        [0.03, 0.27, 0.455, 0.305],
        [0.515, 0.27, 0.455, 0.305],
    ]
    for (fname, title), pos in zip(VIEWS, view_boxes):
        ax = fig.add_axes(pos)
        ax.imshow(Image.open(os.path.join(SIM_DIR, fname)))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#94A3B8")
            sp.set_linewidth(1.2)
        ax.set_title(title, fontsize=10.2, fontweight="bold", color="#0F172A", loc="left", pad=5)

    # Bottom Panel E: Cart Wheel-In XY, Floor Brake Jacks & Mayfield Latch
    ax1 = fig.add_axes([0.055, 0.055, 0.41, 0.165])
    ax1.plot(t, traj["cart_x"], color="#0284C7", lw=2.0, label="Cart X (m) [-2.35 -> -1.58]")
    ax1.plot(t, traj["cart_y"], color="#0D9488", lw=2.0, label="Cart Y (m) [+0.55 -> 0.00]")
    ax1_r = ax1.twinx()
    ax1_r.plot(t, [-j for j in traj["jack_z_mm"]], color="#D97706", lw=1.8, ls="--", label="Floor Brake Ext (mm)")
    ax1_r.plot(t, traj["dock_latch_mm"], color="#7C3AED", lw=1.8, ls=":", label="Mayfield Latch (mm)")
    for xv in (4.0, 5.8, 8.5):
        ax1.axvline(xv, color="#94A3B8", ls="--", lw=0.9)
    ax1.set_title("E. Wheel-In Trajectory, Floor Brake Extension & Mayfield Coupling", fontsize=9.8, fontweight="bold", loc="left")
    ax1.set_xlabel("Time (s)", fontsize=8.8)
    ax1.set_ylabel("Cart Pose (m)", fontsize=8.8)
    ax1_r.set_ylabel("Jack / Latch (mm)", fontsize=8.8)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="center left", fontsize=7.6)
    ax1_r.legend(loc="center right", fontsize=7.6)

    # Bottom Panel F: Lift Column, J4 Yaw, J5 Pitch, J6 Needle & Min OR Clearance
    ax2 = fig.add_axes([0.555, 0.055, 0.41, 0.165])
    ax2.plot(t, traj["j4_yaw_deg"], color="#2563EB", lw=1.9, label="J4 Yaw (deg)")
    ax2.plot(t, traj["j5_pitch_deg"], color="#E11D48", lw=1.9, label="J5 Pitch (deg)")
    ax2.plot(t, traj["j6_needle_mm"], color="#10B981", lw=2.0, label="J6 Needle Stroke (mm)")
    ax2_r = ax2.twinx()
    ax2_r.plot(t, traj["min_or_clearance_mm"], color="#334155", lw=1.8, ls="--", label="Min OR Clearance (mm)")
    for xv in (4.0, 5.8, 8.5):
        ax2.axvline(xv, color="#94A3B8", ls="--", lw=0.9)
    ax2.set_title("F. Yaw/Pitch Alignment, Needle Strokes & Verified OR Non-Collision Clearance", fontsize=9.8, fontweight="bold", loc="left")
    ax2.set_xlabel("Time (s)", fontsize=8.8)
    ax2.set_ylabel("Joint Angle / Stroke", fontsize=8.8)
    ax2_r.set_ylabel("Clearance (mm)", fontsize=8.8)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=7.6)
    ax2_r.legend(loc="upper right", fontsize=7.6)

    fig.savefig(OUT_PATH, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
