"""Build 2x2 Industrial Design CMF Showcase Board (fig15_industrial_design_renders.png)
from the 4 verified Cycles Metal renders.
"""

from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image


BLENDER_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/blender_id"
OUT_PATH = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/outputs/fig15_industrial_design_renders.png"

PANELS = [
    (
        "render_01_or_hero_34.png",
        "A. 3/4 Hero Clinical OR View (Supine Patient + Wheeled Robot Docked)",
        "Mobile wheeled NeuroThread-R1 cart rolled to head-of-bed, open surgeon corridor, anesthesia & nav tower",
    ),
    (
        "render_02_or_head_mayfield_closeup.png",
        "B. Mayfield 3-Pin Clamp, Docking Jaw & 7-Camera Optical Head Macro",
        "Surgical-teal coupler on amber bar, direct onboard optical/OCT registration, J4/J5 over Ø22 mm craniotomy",
    ),
    (
        "render_03_or_side_profile.png",
        "C. OR Side Elevation (Floor Brake Outriggers, Coupler & Cantilever Boom)",
        "4 dual casters + deployed champagne-amber hydraulic floor brakes, Wire-Bonder X/Y/Z over head of bed",
    ),
    (
        "render_04_or_rear_34_cart_and_drivetrain.png",
        "D. Rear 3/4 Cart Ergonomics, Airpel E16 & Linear Drivetrain Integration",
        "Stainless push handle, operator touchscreen, exposed borosilicate Airpel E16 & copper ironless linear tracks",
    ),
]

CMF_SWATCHES = [
    ("#ECEFF3", "Medical Pearl White", "Sculpted Monocoque Cowl"),
    ("#737982", "Bead-Blasted Titanium", "Precision Structural Core"),
    ("#D69032", "Champagne Amber", "J4/J5 Joint & Dial Accents"),
    ("#0E827D", "Surgical Teal", "Sterile Quick-Swap Boundary"),
    ("#22262C", "Honed Granite & Slate", "Isolation Base & Optics Ring"),
    ("#D4622A", "Copper Halbach Track", "Ironless Linear Stators"),
]


def main() -> None:
    fig = plt.figure(figsize=(18.0, 11.8), dpi=200, facecolor="#F8FAFC")
    fig.suptitle(
        "NeuroThread-R1 Clinical OR Industrial Design — Blender 5.3 Cycles Metal (AgX Renders)",
        fontsize=16,
        fontweight="bold",
        color="#0F172A",
        y=0.975,
    )
    fig.text(
        0.5,
        0.946,
        "Supine Patient + Mayfield 3-Pin Clamp + Head-of-Bed Wheeled Cart + Wire-Bonder X/Y/Z + Yaw (±180°) & Pitch (±25°) + 7-Cam Optical Stack",
        ha="center",
        fontsize=10.2,
        color="#475569",
    )

    positions = [
        [0.03, 0.548, 0.455, 0.355],
        [0.515, 0.548, 0.455, 0.355],
        [0.03, 0.115, 0.455, 0.355],
        [0.515, 0.115, 0.455, 0.355],
    ]

    for (fname, title, subtitle), pos in zip(PANELS, positions):
        ax = fig.add_axes(pos)
        img_path = os.path.join(BLENDER_DIR, fname)
        img = Image.open(img_path)
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(1.4)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F172A", loc="left", pad=6)
        ax.text(
            0.0,
            -0.048,
            subtitle,
            transform=ax.transAxes,
            fontsize=8.6,
            color="#334155",
            ha="left",
            va="top",
        )

    # CMF palette bar at bottom
    ax_cmf = fig.add_axes([0.03, 0.012, 0.94, 0.056])
    ax_cmf.axis("off")
    ax_cmf.set_xlim(0, len(CMF_SWATCHES))
    ax_cmf.set_ylim(0, 1)
    ax_cmf.add_patch(
        patches.FancyBboxPatch(
            (0.01, 0.05),
            len(CMF_SWATCHES) - 0.02,
            0.90,
            boxstyle="round,pad=0.02",
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
            lw=1.1,
        )
    )
    for idx, (hex_col, label, role) in enumerate(CMF_SWATCHES):
        x0 = idx + 0.08
        ax_cmf.add_patch(
            patches.FancyBboxPatch(
                (x0, 0.22),
                0.15,
                0.56,
                boxstyle="round,pad=0.01",
                facecolor=hex_col,
                edgecolor="#334155",
                lw=0.9,
            )
        )
        ax_cmf.text(x0 + 0.19, 0.62, label, fontsize=8.8, fontweight="bold", color="#0F172A", va="center")
        ax_cmf.text(x0 + 0.19, 0.30, role, fontsize=7.6, color="#64748B", va="center")

    fig.savefig(OUT_PATH, dpi=200)
    plt.close(fig)
    print(f"Saved showcase board: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
