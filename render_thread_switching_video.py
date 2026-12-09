"""
NeuroThread-R1: 1080p High-Magnification Thread-Switching Detail Animation
========================================================================
Renders an 18.0 s (540 frames @ 30 fps) 1920x1080 H.264 MP4 animation and a
6-panel static engineering sheet (outputs/fig13_thread_switching_micro_sequence.png)
detailing the complete Thread #12 -> Thread #13 physical switching cycle:

  Stage 1 (0.0-2.0 s)  : #12 Retraction (7.5 mm/s, -0.071 mN) & Return to Cassette
  Stage 2 (2.0-4.2 s)  : 405 nm UV Fluorescence Loop Acquisition (CAM-N1..4, 0.65 um/px)
  Stage 3 (4.2-6.5 s)  : J7/J8 Ø50 um Pincher Peel of Thread #13 (0.32 mN controlled peel)
  Stage 4 (6.5-9.2 s)  : 650 nm Sub-Micron Visual Servo Threading (Δr -> 0.32 um)
  Stage 5 (9.2-11.2 s) : 16x12 um Micro-Hook Latch (θp -> +25°, 0.04 mN confirmation)
  Stage 6 (11.2-13.2 s): DLC Anti-Buckling Collar Lock (L_eff = 1.45 mm, SF = 14.75x)
  Stage 7 (13.2-15.6 s): 525 nm Vessel Clear (650.1 um) & Pial Puncture (Fp = 0.515 mN)
  Stage 8 (15.6-18.0 s): θp = -65° Reverse Unthreading, Retract & #14 Ready (208 ch)
"""

from __future__ import annotations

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

# Dark surgical HUD theme
BG_FIG = "#070D19"
BG_AX = "#0B1324"
BORDER = "#1E293B"
CYAN = "#38BDF8"
GREEN = "#34D399"
AMBER = "#FBBF24"
ROSE = "#F43F5E"
PURPLE = "#A855F7"
SLATE = "#94A3B8"
TEXT = "#F1F5F9"


def _smooth(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / max(1e-9, e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


STAGES = [
    (0.0, 2.0, "S1", "S1: #12 Retract & Ferry", "STAGE 1: RETRACT THREAD #12 (-0.071 mN) & FERRY TO CASSETTE"),
    (2.0, 4.2, "S2", "S2: 405nm Loop Lock", "STAGE 2: 405 nm FLUORESCENCE LOOP LOCK ON THREAD #13 (0.65 um/px)"),
    (4.2, 6.5, "S3", "S3: Pincher Peel", "STAGE 3: J7/J8 Ø50 um PINCHER CONTROLLED PEEL (Fz = +0.32 mN)"),
    (6.5, 9.2, "S4", "S4: 650nm Threading", "STAGE 4: 650 nm VISUAL SERVO NEEDLE THREADING (Δr = 0.32 um)"),
    (9.2, 11.2, "S5", "S5: 16x12 Hook Latch", "STAGE 5: 16x12 um MICRO-HOOK LATCH (θp = +25°, Fz = +0.04 mN)"),
    (11.2, 13.2, "S6", "S6: DLC Collar Lock", "STAGE 6: DLC COLLAR SLIDE-LOCK (L_eff = 1.45 mm, SF = 14.75x)"),
    (13.2, 15.6, "S7", "S7: 525nm Puncture", "STAGE 7: 525 nm + OCT LOCK & PIA PUNCTURE (Fp = +0.515 mN)"),
    (15.6, 18.0, "S8", "S8: -65° Unthread", "STAGE 8: θp = -65° UNTHREADING, RETRACT & THREAD #14 READY"),
]


def compute_state(t: float) -> Dict:
    """Deterministic physical & kinematic state at video time t in [0, 18.0] s."""
    st_idx = 0
    for idx, (t0, t1, _, _, _) in enumerate(STAGES):
        if t >= t0:
            st_idx = idx

    # Lateral carriage x_head_mm: 0 = Cortex Target Zone, -12 = Cassette Thread #13 Zone
    if t < 2.0:
        u = _smooth(0.3, 1.9, t)
        x_head = _lerp(0.0, -12.0, u)
    elif t < 13.2:
        x_head = -12.0
    elif t < 14.3:
        u = _smooth(13.2, 14.2, t)
        x_head = _lerp(-12.0, 0.0, u)
    else:
        x_head = 0.0

    # Vertical needle VCA zn_mm (0 = retracted rest height above stage/cortex; +4.0 = deep insertion)
    if t < 0.8:
        zn = _lerp(3.2, 0.0, _smooth(0.0, 0.7, t))
    elif t < 6.5:
        zn = 0.0
    elif t < 9.2:
        # Step into 16x50 um loop
        zn = _lerp(0.0, 1.35, _smooth(6.8, 8.9, t))
    elif t < 11.2:
        # Slight upward tension to seat loop in 16x12 um side notch
        zn = _lerp(1.35, 1.05, _smooth(9.4, 10.6, t))
    elif t < 14.2:
        zn = 1.05
    elif t < 15.6:
        # Puncture cortex down to 3.0 mm depth
        zn = _lerp(1.05, 4.05, _smooth(14.2, 15.4, t))
    else:
        # Retract cleanly out of cortex leaving Thread #13
        zn = _lerp(4.05, 0.0, _smooth(16.4, 17.7, t))

    # Pincher Zp stroke (mm) & Rotary theta_p (deg)
    if t < 4.2:
        zp = 0.0
        theta_p = -65.0
    elif t < 6.5:
        # Peel down then lift thread front off cassette
        if t < 5.1:
            zp = _lerp(0.0, 1.4, _smooth(4.2, 5.0, t))
        else:
            zp = _lerp(1.4, 0.55, _smooth(5.1, 6.2, t))
        theta_p = _lerp(-65.0, -12.0, _smooth(4.4, 6.0, t))
    elif t < 9.2:
        zp = 0.55
        theta_p = -12.0
    elif t < 11.2:
        # Rotate +25 deg to latch polyimide loop into 16x12 um notch
        zp = 0.55
        theta_p = _lerp(-12.0, 25.0, _smooth(9.3, 10.8, t))
    elif t < 13.2:
        # DLC collar slides down to lock L_eff = 1.45 mm
        zp = _lerp(0.55, 2.35, _smooth(11.3, 12.9, t))
        theta_p = 25.0
    elif t < 15.6:
        zp = 2.35
        theta_p = 25.0
    else:
        # Reverse release theta_p -> -65 deg, lift DLC collar
        theta_p = _lerp(25.0, -65.0, _smooth(15.6, 16.5, t))
        zp = _lerp(2.35, 0.0, _smooth(16.1, 17.5, t))

    # Effective unsupported needle overhang L_eff (mm) & buckling P_cr (mN)
    if t < 11.2:
        l_eff = 6.00
    elif t < 13.2:
        l_eff = _lerp(6.00, 1.45, _smooth(11.3, 12.9, t))
    elif t < 16.1:
        l_eff = 1.45
    else:
        l_eff = _lerp(1.45, 6.00, _smooth(16.1, 17.5, t))

    p_cr = 1.071 * (6.00 / max(1.45, l_eff)) ** 1.42
    sf_buck = p_cr / 0.5151

    # LED Illumination mode & Vision Servo error (um)
    if t < 2.0:
        led_mode = "White / 525 nm Transit"
        led_nm = 525
        cam_err = 0.0
    elif t < 4.2:
        led_mode = "405 nm PI Fluorescence"
        led_nm = 405
        cam_err = _lerp(18.4, 0.80, _smooth(2.1, 4.0, t))
    elif t < 6.5:
        led_mode = "405 nm Peel Tracking"
        led_nm = 405
        cam_err = _lerp(0.80, 0.65, _smooth(4.2, 6.3, t))
    elif t < 11.2:
        led_mode = "650 nm Threading Servo"
        led_nm = 650
        cam_err = _lerp(4.20, 0.32, _smooth(6.6, 8.9, t))
    elif t < 13.2:
        led_mode = "650 nm Collar Lock"
        led_nm = 650
        cam_err = 0.32
    elif t < 15.6:
        led_mode = "525 nm + 1310nm OCT"
        led_nm = 525
        cam_err = _lerp(1.80, 0.45, _smooth(13.3, 14.3, t))
    else:
        led_mode = "525 nm / Next #14"
        led_nm = 525
        cam_err = 0.45

    # Load Cell Fz (mN) waveform
    if t < 0.7:
        fz = -0.0706 * math.exp(-((t - 0.30) / 0.16) ** 2)
    elif 4.4 <= t <= 6.2:
        fz = 0.32 * math.exp(-((t - 5.25) / 0.45) ** 2)
    elif 9.5 <= t <= 11.0:
        fz = 0.042 * math.exp(-((t - 10.2) / 0.35) ** 2)
    elif 14.2 <= t <= 15.6:
        # CSF pull-in (-0.025) -> Puncture peak (0.5151) -> Steady cortex insertion (0.1455)
        if t < 14.42:
            fz = -0.025 * math.exp(-((t - 14.32) / 0.06) ** 2)
        elif t < 14.95:
            p = _smooth(14.42, 14.80, t)
            fz = 0.5151 * p if t < 14.80 else _lerp(0.5151, 0.1455, _smooth(14.80, 14.95, t))
        else:
            fz = 0.1455
    elif 16.4 <= t <= 17.5:
        fz = -0.0706 * math.exp(-((t - 16.90) / 0.24) ** 2)
    else:
        fz = 0.0

    # Thread state booleans for visualization
    thread_peeled = t >= 5.1
    thread_latched = 9.8 <= t < 16.1
    thread_implanted = t >= 15.5
    count_done = 12 if t < 16.5 else 13
    channels_live = count_done * 16

    return {
        "t": t,
        "st_idx": st_idx,
        "st_code": STAGES[st_idx][2],
        "st_pill": STAGES[st_idx][3],
        "st_title": STAGES[st_idx][4],
        "x_head": x_head,
        "zn": zn,
        "zp": zp,
        "theta_p": theta_p,
        "l_eff": l_eff,
        "p_cr": p_cr,
        "sf_buck": sf_buck,
        "led_mode": led_mode,
        "led_nm": led_nm,
        "cam_err": cam_err,
        "fz": fz,
        "thread_peeled": thread_peeled,
        "thread_latched": thread_latched,
        "thread_implanted": thread_implanted,
        "count_done": count_done,
        "channels_live": channels_live,
    }


def _draw_q1_macro_cassette_and_cortex(ax, s: Dict):
    """Q1 (Top-Left): 400x View of 64-Thread Cassette Deck, Thread #13 Pickup & Cortical Target."""
    ax.set_facecolor(BG_AX)
    ax.set_title("1. 400× Cassette Pickup & Inter-Site Transfer (Thread #13 Peel → Cortex Insert)", color=TEXT, fontsize=10.4, fontweight="bold", pad=6)

    # Left: Sterile Parylene/Glass Thread Cassette Deck (x = -16 to -7 mm, z = 0)
    ax.add_patch(patches.Rectangle((-16.5, -1.6), 10.2, 1.6, facecolor="#1E293B", edgecolor="#475569", lw=1.2))
    ax.text(-11.4, -1.0, "64-Thread Sterile Cassette (#1–#12 Empty, #13 Target, #14–#16 Queued)",
            ha="center", va="center", color=SLATE, fontsize=7.0, fontweight="bold")

    # Individual threads on cassette
    for tid in range(10, 17):
        tx = -15.0 + (tid - 10) * 1.35
        if tid <= 12:
            # Already implanted -> empty slot marker
            ax.plot([tx, tx], [0.02, 0.28], color="#334155", lw=1.0, ls=":")
            ax.text(tx, -0.32, f"#{tid}", ha="center", color="#475569", fontsize=6.4)
        elif tid == 13:
            # Active Thread #13!
            if not s["thread_peeled"]:
                ax.plot([tx, tx], [0.04, 1.35], color="#FBBF24", lw=2.2)
                ax.add_patch(patches.Ellipse((tx, 1.45), 0.36, 0.24, facecolor="none", edgecolor="#34D399", lw=2.0))
            elif not s["thread_implanted"]:
                # Carried / Peeled dynamically
                hx = s["x_head"]
                loop_z = 3.2 - s["zn"] * 0.45
                if s["thread_latched"]:
                    ax.plot([-10.95, hx], [0.05, loop_z], color="#FBBF24", lw=2.0, alpha=0.85)
                    ax.add_patch(patches.Ellipse((hx, loop_z), 0.34, 0.22, facecolor="none", edgecolor="#34D399", lw=2.0))
                else:
                    # Lifted slightly by pincher ready for needle threading
                    lift = max(0.0, (1.4 - s["zp"])) * 0.4 + 1.65
                    ax.plot([tx, tx + 0.15], [0.04, lift], color="#FBBF24", lw=2.2)
                    ax.add_patch(patches.Ellipse((tx + 0.15, lift + 0.12), 0.38, 0.24, facecolor="none", edgecolor="#34D399", lw=2.2))
            else:
                # Thread #13 cleanly implanted into right cortex at x=0!
                ax.plot([-10.95, 0.0], [0.05, 0.15], color="#FBBF24", lw=1.6, alpha=0.75)
                ax.plot([0.0, 0.0], [0.15, -2.9], color="#34D399", lw=2.4)
                ax.add_patch(patches.Ellipse((0.0, 0.18), 0.32, 0.18, facecolor="none", edgecolor="#34D399", lw=1.8))
            ax.text(tx, -0.35, "#13", ha="center", color=AMBER, fontsize=7.0, fontweight="bold")
        else:
            # Queued threads #14..16
            ax.plot([tx, tx], [0.04, 1.35], color="#64748B", lw=1.6)
            ax.add_patch(patches.Ellipse((tx, 1.45), 0.30, 0.20, facecolor="none", edgecolor="#38BDF8", lw=1.3))
            ax.text(tx, -0.32, f"#{tid}", ha="center", color=SLATE, fontsize=6.4)

    # Right: Brain Cortex & Pia Target (x = -4.5 to +5.0 mm, z <= 0)
    ax.add_patch(patches.Rectangle((-4.5, -3.5), 9.5, 3.5, facecolor="#501726", edgecolor="#BE123C", lw=1.2))
    ax.axhline(0.0, xmin=0.55, xmax=0.98, color="#FDA4AF", lw=1.8)
    ax.text(2.4, -3.1, "M1 Cortex (3.0 mm Target Depth, 650.1 um Vessel Clear)", ha="center", color="#FDA4AF", fontsize=7.0, fontweight="bold")
    # Previously implanted #12 thread shown faintly in cortex
    ax.plot([-1.4, -1.4], [0.10, -2.9], color="#34D399", lw=1.5, alpha=0.45)
    ax.text(-1.4, -3.15 + 0.35, "#12", ha="center", color="#34D399", fontsize=6.4, alpha=0.75)

    # Moving Inserter Head (X = s["x_head"] centered near -12.0 -> 0.0)
    hx = s["x_head"]
    # VCA Housing
    ax.add_patch(patches.Rectangle((hx - 1.35, 5.1), 2.7, 1.0, facecolor="#0284C7", edgecolor="#E0F2FE", lw=1.1))
    ax.text(hx, 5.6, "8.2g VCA (J6)", ha="center", va="center", color="#FFFFFF", fontsize=7.2, fontweight="bold")

    # Needle tip z position
    tip_z = 3.2 - s["zn"] * 1.52  # maps zn=0 -> +3.2, zn=1.35 -> +1.15, zn=4.05 -> -2.95
    ax.plot([hx, hx], [5.1, tip_z], color="#E2E8F0", lw=2.3, zorder=10)

    # DLC Anti-buckling collar position (slides down, always stays safely above pia surface z >= +0.25 mm)
    collar_z = max(0.25, tip_z + s["l_eff"] * 0.36)
    ax.add_patch(patches.Rectangle((hx - 0.45, collar_z), 0.90, 0.42, facecolor="#F59E0B", edgecolor="#FEF3C7", lw=1.0, zorder=11))
    ax.text(hx + 0.65, collar_z + 0.21, f"DLC L_eff={s['l_eff']:.2f}mm", va="center", color=AMBER, fontsize=6.8, fontweight="bold")

    # Pincher Tungsten Wire (J7/J8)
    px_tip = hx + 0.52 * math.sin(math.radians(s["theta_p"])) + 0.38
    pz_tip = 3.1 - s["zp"] * 0.60
    ax.plot([hx + 0.95, px_tip], [5.1, pz_tip], color="#38BDF8", lw=1.8, zorder=11)
    ax.scatter([px_tip], [pz_tip], color="#38BDF8", s=26, zorder=12)

    # Status Pill inside Q1 safely above VCA & DLC
    ax.text(-16.2, 6.82, f"Cartridge Pos X = {hx:+.1f} mm  |  Thread #13 Status: "
                         f"{'IMPLANTED' if s['thread_implanted'] else ('LATCHED' if s['thread_latched'] else ('PEELED' if s['thread_peeled'] else 'QUEUED'))}",
            color=CYAN, fontsize=7.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0F172A", edgecolor="#334155"))

    ax.set_xlim(-17.0, 5.2)
    ax.set_ylim(-3.7, 7.45)
    ax.set_xlabel("Stage X Position (mm)", color=SLATE, fontsize=8)
    ax.set_ylabel("Vertical Z (mm)", color=SLATE, fontsize=8)
    ax.tick_params(colors=SLATE, labelsize=7.5)
    ax.grid(True, color="#1E293B", ls=":", alpha=0.6)


def _draw_q2_ultra_micro_hook(ax, s: Dict):
    """Q2 (Top-Right): 1,200x Ultra-Microscopic View of Ø24 um W-25Re Needle, 16x12 um Hook & 16x50 um PI Loop."""
    ax.set_facecolor(BG_AX)
    ax.set_title("2. 1,200× Ultra-Microscopic Hook Close-Up (16×12 μm Notch × 16×50 μm PI Loop)", color=TEXT, fontsize=10.4, fontweight="bold", pad=6)

    # Coordinate space in microns (um) centered around loop engagement point (0, 0)
    t = s["t"]

    # Determine needle vertical insertion relative to loop (y_tip in um)
    if t < 6.5:
        # Needle waiting above loop (+110 um -> +65 um)
        y_tip = 95.0 - _smooth(4.2, 6.4, t) * 35.0
        x_needle = _lerp(24.0, 4.0, _smooth(2.5, 6.4, t)) if t > 2.0 else 28.0
    elif t < 9.2:
        # Step 4: needle advances through the 16x50 um loop (y_tip goes +60 -> -75 um, x_needle converges to 0)
        u = _smooth(6.6, 8.9, t)
        y_tip = _lerp(60.0, -78.0, u)
        x_needle = _lerp(4.0, 0.0, _smooth(6.5, 7.6, t))
    elif t < 11.2:
        # Step 5: slight pull-up seats loop filament firmly inside right-side 16x12 um notch (y_notch = y_tip + 52)
        u = _smooth(9.3, 10.6, t)
        y_tip = _lerp(-78.0, -52.0, u)
        x_needle = 0.0
    elif t < 15.6:
        y_tip = -52.0
        x_needle = 0.0
    else:
        # Step 8: theta_p = -65° sweeps loop out of notch, then needle retracts upward!
        u_ret = _smooth(16.4, 17.6, t)
        y_tip = _lerp(-52.0, 90.0, u_ret)
        x_needle = 0.0

    # Draw W-25Re Ø24 um Needle with 12-deg bevel & 16x12 um side micro-hook notch
    # Notch is cut on the RIGHT wall (+x side) at distance +42..+58 um above tip
    y_n0 = y_tip + 42.0
    y_n1 = y_tip + 58.0
    needle_poly = np.array([
        [x_needle - 12.0, y_tip + 220.0],
        [x_needle - 12.0, y_tip + 38.0],
        [x_needle,        y_tip],          # 12-deg sharp tip point
        [x_needle + 12.0, y_tip + 26.0],
        [x_needle + 12.0, y_n0],           # lower lip of 16x12 um hook
        [x_needle + 1.0,  y_n0 + 4.0],     # recessed 11 um deep hook cavity
        [x_needle + 1.0,  y_n1 - 2.0],
        [x_needle + 12.0, y_n1],           # upper barb catching PI filament
        [x_needle + 12.0, y_tip + 220.0],
    ])
    ax.add_patch(patches.Polygon(needle_poly, closed=True, facecolor="#94A3B8", edgecolor="#F8FAFC", lw=1.4, zorder=6))
    ax.text(x_needle - 16.0, max(-10.0, min(95.0, y_tip + 85.0)), "W-25Re\nØ24 μm\n(12° Bevel)", ha="right", va="center", color="#E2E8F0", fontsize=7.0, fontweight="bold")
    # Highlight 16x12 um micro-hook notch cleanly above needle notch
    ax.annotate("16×12 μm\nMicro-Hook", xy=(x_needle + 9.0, (y_n0 + y_n1) * 0.5),
                xytext=(x_needle + 26.0, (y_n0 + y_n1) * 0.5 + 32.0),
                color=AMBER, fontsize=7.0, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.1), zorder=12)

    # Draw 4x16 um Polyimide Thread & 16x50 um Capture Loop
    # Loop sits horizontally/slightly tilted at y=0; if latched, its right wall hugs inside hook (x=+7, y=0)
    if s["thread_implanted"]:
        loop_cx, loop_cy = -26.0, -4.0
        ribbon_color = GREEN
    elif s["thread_latched"]:
        loop_cx, loop_cy = -14.0, 0.0
        ribbon_color = AMBER
    else:
        loop_cx, loop_cy = -10.0, 0.0
        ribbon_color = AMBER

    # Thread ribbon entering from bottom-left
    ax.plot([-95.0, loop_cx - 24.0], [-75.0, loop_cy], color=ribbon_color, lw=3.6, alpha=0.90, zorder=4)
    # 50x16 um capture loop oval (cross-section / tilted perspective)
    ax.add_patch(patches.Ellipse((loop_cx, loop_cy), 48.0, 18.0, facecolor="none", edgecolor="#34D399", lw=3.0, zorder=8))
    ax.add_patch(patches.Ellipse((loop_cx, loop_cy), 42.0, 12.0, facecolor="none", edgecolor="#065F46", lw=1.0, zorder=7))
    ax.text(-88.0, -42.0, "PI-2611 Thread (4×16 μm)\n& 16×50 μm Loop", color=GREEN, fontsize=6.9, fontweight="bold")

    # Draw Ø50 um Pincher Tungsten Wire Tip pushing / releasing the loop
    pinch_ang = s["theta_p"]
    px_m = 48.0 + 28.0 * math.sin(math.radians(pinch_ang))
    py_m = 28.0 - 24.0 * math.cos(math.radians(pinch_ang))
    ax.plot([105.0, px_m], [95.0, py_m], color=CYAN, lw=3.4, zorder=9)
    ax.add_patch(patches.Circle((px_m, py_m), 7.5, facecolor=CYAN, edgecolor="#FFFFFF", lw=1.1, zorder=10))
    ax.text(max(22.0, px_m), py_m - 17.0, f"Pincher Ø50 μm\nθp={pinch_ang:+.0f}°",
            ha="center", va="top", color=CYAN, fontsize=6.9, fontweight="bold")

    # DLC Collar edge descending from top during Stage 6-7
    if s["l_eff"] < 5.5:
        dlc_y = 112.0 - (6.00 - s["l_eff"]) / 4.55 * 72.0
        ax.add_patch(patches.Rectangle((x_needle - 26.0, dlc_y), 52.0, 34.0, facecolor="#F59E0B", edgecolor="#FEF3C7", lw=1.2, alpha=0.88, zorder=11))
        ax.text(x_needle, dlc_y + 17.0, f"DLC Collar\nL_eff={s['l_eff']:.2f} mm", ha="center", va="center", color="#0F172A", fontsize=6.8, fontweight="bold", zorder=12)

    # 20 um Scale Bar at bottom-right
    ax.plot([58.0, 78.0], [-78.0, -78.0], color="#FFFFFF", lw=2.5)
    ax.text(68.0, -72.0, "20 μm", ha="center", color="#FFFFFF", fontsize=7.5, fontweight="bold")

    ax.set_xlim(-98, 98)
    ax.set_ylim(-88, 115)
    ax.set_xlabel("Micro X (μm)", color=SLATE, fontsize=8)
    ax.set_ylabel("Micro Z (μm)", color=SLATE, fontsize=8)
    ax.tick_params(colors=SLATE, labelsize=7.5)
    ax.grid(True, color="#1E293B", ls=":", alpha=0.6)


def _draw_q3_optical_servo_view(ax, s: Dict):
    """Q3 (Bottom-Left): Simulated CAM-N1 (0.65 um/px) Multi-Wavelength Optical Servo Feed."""
    nm = s["led_nm"]
    if nm == 405:
        bg_col = "#160F29"
        ring_col = "#22D3EE"
        needle_col = "#94A3B8"
        band_txt = "405 nm UV: PI Autofluorescence Loop Lock"
    elif nm == 650:
        bg_col = "#220D14"
        ring_col = "#34D399"
        needle_col = "#F8FAFC"
        band_txt = "650 nm RED: Needle Silhouette Visual Servo"
    else:
        bg_col = "#0A1E1A"
        ring_col = "#34D399"
        needle_col = "#E2E8F0"
        band_txt = "525 nm GREEN: Vascular Map + 650.1 um Clear"

    ax.set_facecolor(bg_col)
    ax.set_title(f"3. CAM-N1 Multi-Wavelength Visual Servo Feed ({s['led_mode']})", color=TEXT, fontsize=10.4, fontweight="bold", pad=6)

    # Circular optical FOV reticle
    fov_c = patches.Circle((0, 0), 92, facecolor="none", edgecolor="#334155", lw=1.4)
    ax.add_patch(fov_c)
    ax.axhline(0, color="#334155", lw=0.7, ls="--")
    ax.axvline(0, color="#334155", lw=0.7, ls="--")

    if nm == 525 and s["t"] > 13.0:
        # Show cortical arterioles & keepout circle at puncture target
        ax.plot([-80, -35, 25, 80], [45, 32, 38, 52], color="#EF4444", lw=3.8, alpha=0.80)
        ax.plot([-70, -25, 30, 75], [-55, -42, -48, -60], color="#3B82F6", lw=3.2, alpha=0.70)
        ax.add_patch(patches.Circle((0, 0), 22, fill=False, edgecolor="#34D399", lw=1.6, ls="--"))
        ax.text(0, 26, "150 um Keepout (650.1 um Margin)", ha="center", color=GREEN, fontsize=7.0, fontweight="bold")

    # Target Thread #13 loop in camera frame
    ax.add_patch(patches.Ellipse((0, 0), 50, 16, facecolor="none", edgecolor=ring_col, lw=2.8, alpha=0.95))
    ax.scatter([0], [0], color=ring_col, marker="+", s=95, lw=1.6)

    # Needle tip crosshair converging based on s["cam_err"]
    off_um = s["cam_err"] * 2.2
    nx, ny = off_um * 0.8, off_um * 0.6
    ax.add_patch(patches.Circle((nx, ny), 12, facecolor="#E2E8F0", edgecolor=needle_col, lw=1.5, alpha=0.85))
    ax.scatter([nx], [ny], color=ROSE, marker="x", s=70, lw=1.8)

    # HUD readout inside Q3
    ax.text(-94, 88, band_txt, color=CYAN, fontsize=7.4, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#070D19", edgecolor="#334155", alpha=0.9))
    ax.text(-94, -86, f"CAM-N1..4 Res: 0.65 um/px  |  Loop-Needle Error Δr = {s['cam_err']:.2f} um",
            color=GREEN if s["cam_err"] < 1.0 else AMBER, fontsize=7.3, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#070D19", edgecolor="#334155", alpha=0.9))

    ax.set_xlim(-105, 105)
    ax.set_ylim(-100, 102)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def _draw_q4_telemetry_scope(ax, t_arr, zn_arr, th_arr, fz_arr, s: Dict):
    """Q4 (Bottom-Right): Synchronized Electro-Mechanical & 0.01 mN Micro-Force Oscilloscope."""
    ax.set_facecolor(BG_AX)
    ax.set_title("4. Synchronized Switching Oscilloscope: Zn, Pincher θp & 0.01 mN Micro-Force", color=TEXT, fontsize=10.4, fontweight="bold", pad=6)

    t_cur = s["t"]
    mask = t_arr <= t_cur + 1e-6

    # Plot full subtle background trace & bright live trace
    ax.plot(t_arr, fz_arr * 80.0, color=ROSE, lw=0.7, ls=":", alpha=0.30)
    ax.plot(t_arr[mask], fz_arr[mask] * 80.0, color=ROSE, lw=2.2, label="Micro-Force Fz × 80 (mN)")

    ax.plot(t_arr, th_arr, color=CYAN, lw=0.7, ls=":", alpha=0.30)
    ax.plot(t_arr[mask], th_arr[mask], color=CYAN, lw=2.0, label="Pincher θp (deg)")

    ax.plot(t_arr, zn_arr * 12.0, color=AMBER, lw=0.7, ls=":", alpha=0.30)
    ax.plot(t_arr[mask], zn_arr[mask] * 12.0, color=AMBER, lw=1.8, label="Needle Zn × 12 (mm)")

    ax.axvline(t_cur, color="#FFFFFF", lw=1.2, ls="--", alpha=0.8)
    ax.axhline(0, color="#334155", lw=0.8)

    # Annotate key physical force peaks cleanly
    peaks = [
        (5.25, 0.32 * 80.0, "Peel +0.32 mN", GREEN),
        (10.2, 0.042 * 80.0, "Hook +0.04 mN", AMBER),
        (14.8, 0.5151 * 80.0, "Puncture +0.515 mN", ROSE),
        (16.9, -0.0706 * 80.0, "Retract -0.071 mN", PURPLE),
    ]
    for pt, py, plbl, pcol in peaks:
        if t_cur >= pt - 0.15:
            dy_txt = 11.0 if py >= 0 else -15.0
            ax.scatter([pt], [py], color=pcol, s=36, zorder=10)
            ax.text(pt, py + dy_txt, plbl, ha="center", color=pcol, fontsize=6.9, fontweight="bold")

    # Stage separator lines
    for t0, _, code, _, _ in STAGES[1:]:
        ax.axvline(t0, color="#1E293B", lw=0.8)
        ax.text(t0 + 0.12, -74.0, code, color="#64748B", fontsize=6.6, fontweight="bold")

    # Live numeric telemetry badge inside upper-left of Q4
    nxt_id = 14 if s["count_done"] >= 13 else 13
    tele = (
        f"Implanted: {s['count_done']}/64 Threads ({s['channels_live']}/1024 Ch) | Next: #{nxt_id} | "
        f"Zn={s['zn']:.2f} mm Zp={s['zp']:.2f} mm θp={s['theta_p']:+.1f}°\n"
        f"Load Cell Fz = {s['fz']:+.3f} mN  |  Collar L_eff = {s['l_eff']:.2f} mm  |  "
        f"Buckling P_cr = {s['p_cr']:.2f} mN (SF = {s['sf_buck']:.1f}×)"
    )
    ax.text(0.25, 62.0, tele, color=TEXT, fontsize=7.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#070D19", edgecolor="#334155", alpha=0.92))

    ax.set_xlim(0.0, 18.0)
    ax.set_ylim(-80.0, 82.0)
    ax.set_xlabel("Thread-Switching Cycle Time t (s)", color=SLATE, fontsize=8)
    ax.set_ylabel("Scaled Signal (deg / mN×80 / mm×12)", color=SLATE, fontsize=8)
    ax.tick_params(colors=SLATE, labelsize=7.5)
    ax.grid(True, color="#1E293B", ls=":", alpha=0.55)
    ax.legend(loc="lower left", fontsize=6.9, facecolor="#070D19", edgecolor="#334155", labelcolor=TEXT)


_SHARED = None


def _init_worker(shared):
    global _SHARED
    _SHARED = shared


def _render_frame_to_png(fi: int, out_dir: str) -> None:
    t = fi / 30.0
    s = compute_state(t)
    t_arr, zn_arr, th_arr, fz_arr = _SHARED

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_FIG)
    gs = GridSpec(2, 2, figure=fig, left=0.045, right=0.985, top=0.885, bottom=0.055, hspace=0.24, wspace=0.14)

    # Top Title Banner + 8-Stage Progress Pill Bar
    fig.text(0.045, 0.962, "NeuroThread-R1  |  Micro-Scale Thread-Switching Detail Animation (#12 → #13)",
             color=TEXT, fontsize=14.5, fontweight="bold", va="center")
    fig.text(0.985, 0.962, f"{s['st_title']}   [t = {t:05.2f} / 18.00 s]",
             color=AMBER, fontsize=11.0, fontweight="bold", ha="right", va="center",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#0F172A", edgecolor=AMBER, lw=1.1))

    # 8 discrete stage pills at y = 0.922
    for idx, (_, _, _, pill_lbl, _) in enumerate(STAGES):
        px = 0.045 + idx * 0.118
        if idx == s["st_idx"]:
            fc, ec, tc = "#0E7490", CYAN, "#FFFFFF"
        elif idx < s["st_idx"]:
            fc, ec, tc = "#064E3B", GREEN, "#A7F3D0"
        else:
            fc, ec, tc = "#0F172A", "#334155", SLATE
        fig.text(px + 0.055, 0.924, pill_lbl, ha="center", va="center", color=tc, fontsize=8.0, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.24", facecolor=fc, edgecolor=ec, lw=1.0))

    _draw_q1_macro_cassette_and_cortex(fig.add_subplot(gs[0, 0]), s)
    _draw_q2_ultra_micro_hook(fig.add_subplot(gs[0, 1]), s)
    _draw_q3_optical_servo_view(fig.add_subplot(gs[1, 0]), s)
    _draw_q4_telemetry_scope(fig.add_subplot(gs[1, 1]), t_arr, zn_arr, th_arr, fz_arr, s)

    frame_path = os.path.join(out_dir, f"frame_{fi:04d}.png")
    plt.savefig(frame_path, dpi=100, facecolor=BG_FIG)
    plt.close(fig)


def render_worker(args: Tuple[int, str]):
    fi, out_dir = args
    _render_frame_to_png(fi, out_dir)


def render_fig13_keyframe_sheet(out_path: str):
    """Render 6-panel 240-dpi engineering figure of the 6 canonical thread-switching keyframes."""
    keyframes = [
        (3.2, "A. Stage 2 (t=3.2 s): 405 nm Fluorescence Lock on #13"),
        (5.4, "B. Stage 3 (t=5.4 s): Ø50 μm Pincher Peel (+0.32 mN)"),
        (8.2, "C. Stage 4 (t=8.2 s): 650 nm Servo Needle Threading"),
        (10.4, "D. Stage 5 (t=10.4 s): 16×12 μm Hook Latch (θp=+25°)"),
        (13.1, "E. Stage 6 (t=13.1 s): DLC Collar Lock (L_eff=1.45 mm)"),
        (16.6, "F. Stage 8 (t=16.6 s): θp=-65° Release & Retract"),
    ]
    fig = plt.figure(figsize=(16.5, 10.4), dpi=220, facecolor=BG_FIG)
    gs = GridSpec(2, 3, figure=fig, left=0.04, right=0.98, top=0.90, bottom=0.05, hspace=0.25, wspace=0.18)
    fig.suptitle(
        "NeuroThread-R1 Micro-Scale Thread-Switching Sequence: 1,200× Needle Hook × PI Loop Kinematics",
        color=TEXT, fontsize=13.5, fontweight="bold", y=0.96,
    )
    for idx, (tk, title) in enumerate(keyframes):
        s = compute_state(tk)
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        _draw_q2_ultra_micro_hook(ax, s)
        ax.set_title(title, color=CYAN, fontsize=9.2, fontweight="bold", pad=6)

    plt.savefig(out_path, dpi=220, facecolor=BG_FIG)
    plt.close(fig)


def main():
    os.makedirs("outputs", exist_ok=True)
    frame_dir = os.path.join("outputs", "_tmp_thread_switch_frames")
    if os.path.exists(frame_dir):
        shutil.rmtree(frame_dir)
    os.makedirs(frame_dir, exist_ok=True)

    # Precompute continuous curves (0..18.0s at 100 Hz)
    t_arr = np.linspace(0.0, 18.0, 1801)
    states = [compute_state(float(tt)) for tt in t_arr]
    zn_arr = np.array([st["zn"] for st in states], dtype=np.float64)
    th_arr = np.array([st["theta_p"] for st in states], dtype=np.float64)
    fz_arr = np.array([st["fz"] for st in states], dtype=np.float64)
    shared = (t_arr, zn_arr, th_arr, fz_arr)

    t0 = time.time()
    print("=== Rendering Fig 13 6-Keyframe Micro Thread-Switching Sheet ===")
    render_fig13_keyframe_sheet("outputs/fig13_thread_switching_micro_sequence.png")

    n_frames = 540  # 18.0 s @ 30 fps
    n_workers = min(8, os.cpu_count() or 4)
    print(f"=== Rendering {n_frames} 1080p frames across {n_workers} workers ===")
    tasks = [(i, frame_dir) for i in range(n_frames)]
    with mp.Pool(processes=n_workers, initializer=_init_worker, initargs=(shared,)) as pool:
        pool.map(render_worker, tasks, chunksize=12)

    out_mp4 = os.path.join("outputs", "neurothread_r1_thread_switching_detail.mp4")
    cmd = [
        "ffmpeg", "-y", "-framerate", "30",
        "-i", os.path.join(frame_dir, "frame_%04d.png"),
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        out_mp4,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    shutil.rmtree(frame_dir)

    print(f"Rendered {out_mp4} + fig13 in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
