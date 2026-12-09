"""Generate Publication-Grade 1:1 Engineering Schematic of Neuralink Thread-Passing
("过丝示意图") and 6-Component Synchronized Thread-Switching Kinematics ("换丝各部件运动").

Outputs:
  - /Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/outputs/fig23_thread_routing_and_passing_schematic.png
  - /Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/mujoco_thread_pick_switch_1to1/thread_passing_schematic.png
"""

from __future__ import annotations

import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
import numpy as np

FONT_CN = "/System/Library/Fonts/STHeiti Medium.ttc"
OUT_FIG23 = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/outputs/fig23_thread_routing_and_passing_schematic.png"
OUT_LOCAL = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/mujoco_thread_pick_switch_1to1/thread_passing_schematic.png"

FP_TITLE = FontProperties(fname=FONT_CN, size=18.0)
FP_SUB = FontProperties(fname=FONT_CN, size=10.5)
FP_HDR = FontProperties(fname=FONT_CN, size=11.0)
FP_STEP = FontProperties(fname=FONT_CN, size=9.8)
FP_BODY = FontProperties(fname=FONT_CN, size=8.4)
FP_TINY = FontProperties(fname=FONT_CN, size=7.6)

# Unified color palette from spec
C_BG = "#F8FAFC"
C_PANEL = "#FFFFFF"
C_BORDER = "#CBD5E1"
C_NEEDLE = "#334155"
C_PINCHER = "#D97706"
C_THREAD = "#CA8A04"
C_LOOP = "#F59E0B"
C_PARYLENE = "#60A5FA"
C_SKULL = "#D6C7AE"
C_SCALP = "#E6B8A2"
C_CORTEX = "#E8A59E"
C_ARTERY = "#DC2626"
C_VIOLET = "#7C3AED"
C_GREEN = "#059669"
C_ORANGE = "#EA580C"
C_BLUE = "#0284C7"
C_DARK = "#0F172A"
C_MUTED = "#475569"


def _draw_bezier(ax, pts, color=C_THREAD, lw=2.2, ls="-", zorder=6, alpha=1.0):
    verts = np.array(pts, dtype=np.float64)
    if len(verts) == 4:
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
        patch = patches.PathPatch(Path(verts, codes), facecolor="none", edgecolor=color, lw=lw, ls=ls, zorder=zorder, alpha=alpha, capstyle="round")
        ax.add_patch(patch)
    else:
        ax.plot(verts[:, 0], verts[:, 1], color=color, lw=lw, ls=ls, zorder=zorder, alpha=alpha, solid_capstyle="round")


def _draw_needle(ax, x_tip, y_tip, h=0.45, w=0.045, angle_rad=0.0):
    """Draw W-25Re beveled needle with engagement notch near tip."""
    # Shaft + sharp bevel + right notch cutout
    dx = 0.5 * w
    pts = [
        (x_tip - dx, y_tip + h),
        (x_tip - dx, y_tip + 0.05),
        (x_tip, y_tip),
        (x_tip + dx * 0.85, y_tip + 0.065),
        (x_tip + dx * 0.25, y_tip + 0.085),   # notch inner step
        (x_tip + dx, y_tip + 0.115),          # notch upper shoulder
        (x_tip + dx, y_tip + h),
    ]
    poly = patches.Polygon(pts, closed=True, facecolor="#94A3B8", edgecolor=C_NEEDLE, lw=1.2, zorder=8)
    ax.add_patch(poly)


def _draw_pincher(ax, x_base, y_tip, h=0.42):
    """Draw 90-deg L-bent tungsten pincher beside needle."""
    # Vertical shank on right + horizontal L-foot reaching left toward needle
    pts = [
        (x_base + 0.095, y_tip + h),
        (x_base + 0.095, y_tip + 0.035),
        (x_base + 0.015, y_tip + 0.035),
        (x_base + 0.015, y_tip + 0.005),
        (x_base + 0.135, y_tip + 0.005),
        (x_base + 0.135, y_tip + h),
    ]
    poly = patches.Polygon(pts, closed=True, facecolor="#FBBF24", edgecolor=C_PINCHER, lw=1.1, zorder=9)
    ax.add_patch(poly)


def draw_top_6_steps(fig):
    """Draw 6-step micro thread-passing & switching breakdown across top row."""
    step_titles = [
        ("1. 换丝索引 & 405 nm 对环", C_VIOLET),
        ("2. J6 微针穿环过丝", C_VIOLET),
        ("3. J7 L型夹丝器闭合锁丝", C_PINCHER),
        ("4. 剥离 & 跨骨窗移丝 (525 nm)", C_GREEN),
        ("5. J7 退让 + J6 入脑 (650 nm)", C_ORANGE),
        ("6. 高速脱钩回抽 & 切 #k+1", C_BLUE),
    ]
    step_notes = [
        "宏动 X/Y 移至槽位 #k\n405 nm 紫光点亮 16×50μm 环\nJ7 上退 +1.8 mm 避让",
        "J6 沿 -Z 穿过丝环孔\nØ24μm 针尖切口\n精准勾住丝环前沿",
        "侧旁 Ø50μm J7 夹丝器\n下行与针尖闭合夹紧\n锁死丝环防脱出",
        "宏动 Z 抬升剥离载丝膜\n525 nm 绿光避开血管\n携张紧丝跨 Ø23mm 窗",
        "J7 先上退 +1.8mm 留于脑外\n仅 Ø24μm 微针携丝\n垂直刺入皮层 3.5 mm",
        "J6 高加速 30m/s² 脱钩抽离\n皮层粘滞阻留柔性丝\n抬针返回索引槽位 #k+1",
    ]

    w = 0.150
    gap = 0.011
    x0 = 0.022
    for idx in range(6):
        rect = [x0 + idx * (w + gap), 0.565, w, 0.345]
        ax = fig.add_axes(rect, facecolor=C_PANEL)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        col = step_titles[idx][1]
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.6)
        ax.set_title(step_titles[idx][0], fontproperties=FP_STEP, fontweight="bold", color=col, loc="left", pad=5)

        # Common bottom caption band
        ax.add_patch(patches.Rectangle((0.02, 0.02), 0.96, 0.24, facecolor="#F1F5F9", edgecolor="#E2E8F0", lw=0.8, zorder=1))
        ax.text(0.50, 0.14, step_notes[idx], fontproperties=FP_TINY, color=C_DARK, ha="center", va="center", linespacing=1.35, zorder=2)

        if idx in (0, 1, 2):
            # Parylene-C carrier tray substrate + staged golden thread + loop
            ax.add_patch(patches.Rectangle((0.06, 0.34), 0.88, 0.065, facecolor="#DBEAFE", edgecolor=C_PARYLENE, lw=1.2, zorder=2))
            ax.text(0.10, 0.372, "Parylene-C 载丝膜", fontproperties=FP_TINY, color="#1E40AF", va="center", zorder=3)
            # 405 nm glow cone
            cone = patches.Polygon([(0.48, 0.92), (0.36, 0.41), (0.64, 0.41)], closed=True, facecolor="#DDD6FE", edgecolor="none", alpha=0.38, zorder=1)
            ax.add_patch(cone)
            if idx == 0:
                ax.plot([0.08, 0.46], [0.42, 0.42], color=C_THREAD, lw=2.6, zorder=5)
                ax.add_patch(patches.Ellipse((0.50, 0.42), 0.10, 0.036, facecolor="none", edgecolor=C_LOOP, lw=2.2, zorder=6))
                _draw_needle(ax, 0.50, 0.62, h=0.32)
                _draw_pincher(ax, 0.51, 0.69, h=0.25)
                ax.annotate("", xy=(0.50, 0.46), xytext=(0.50, 0.60), arrowprops=dict(arrowstyle="->", color=C_VIOLET, lw=1.8))
            elif idx == 1:
                ax.plot([0.08, 0.46], [0.42, 0.42], color=C_THREAD, lw=2.6, zorder=5)
                ax.add_patch(patches.Ellipse((0.50, 0.42), 0.10, 0.036, facecolor="none", edgecolor=C_LOOP, lw=2.2, zorder=10))
                _draw_needle(ax, 0.50, 0.37, h=0.55)
                _draw_pincher(ax, 0.51, 0.60, h=0.32)
                ax.annotate("", xy=(0.50, 0.35), xytext=(0.50, 0.49), arrowprops=dict(arrowstyle="->", color=C_NEEDLE, lw=1.8))
            elif idx == 2:
                ax.plot([0.08, 0.46], [0.42, 0.42], color=C_THREAD, lw=2.6, zorder=5)
                ax.add_patch(patches.Ellipse((0.50, 0.42), 0.10, 0.036, facecolor="none", edgecolor=C_LOOP, lw=2.4, zorder=10))
                _draw_needle(ax, 0.50, 0.39, h=0.53)
                _draw_pincher(ax, 0.50, 0.405, h=0.51)
                ax.annotate("", xy=(0.66, 0.43), xytext=(0.66, 0.58), arrowprops=dict(arrowstyle="->", color=C_PINCHER, lw=2.0))
                ax.text(0.68, 0.52, "闭合夹丝", fontproperties=FP_TINY, color=C_PINCHER)
        elif idx == 3:
            # Left carrier rim + skull edge + right cortex + taut catenary thread
            ax.add_patch(patches.Rectangle((0.05, 0.34), 0.34, 0.055, facecolor="#DBEAFE", edgecolor=C_PARYLENE, lw=1.0, zorder=2))
            ax.add_patch(patches.Rectangle((0.39, 0.28), 0.14, 0.11, facecolor=C_SKULL, edgecolor="#78716C", lw=1.0, zorder=2))
            ax.add_patch(patches.Rectangle((0.53, 0.27), 0.42, 0.075, facecolor=C_CORTEX, edgecolor="#BE123C", lw=0.8, zorder=2))
            # Green LED cone
            cone = patches.Polygon([(0.64, 0.92), (0.48, 0.34), (0.86, 0.34)], closed=True, facecolor="#BBF7D0", alpha=0.35, zorder=1)
            ax.add_patch(cone)
            # Artery bump on cortex
            ax.add_patch(patches.Circle((0.63, 0.352), 0.022, facecolor=C_ARTERY, edgecolor="#7F1D1D", lw=0.8, zorder=4))
            ax.text(0.58, 0.295, "避开血管", fontproperties=FP_TINY, color="#881337")
            # Needle + closed pincher carrying thread across skull edge
            _draw_needle(ax, 0.74, 0.52, h=0.40)
            _draw_pincher(ax, 0.74, 0.535, h=0.385)
            _draw_bezier(ax, [(0.08, 0.40), (0.28, 0.52), (0.56, 0.57), (0.74, 0.55)], color=C_THREAD, lw=2.5, zorder=10)
            ax.add_patch(patches.Ellipse((0.74, 0.55), 0.07, 0.028, facecolor="none", edgecolor=C_LOOP, lw=2.0, zorder=11))
            ax.annotate("", xy=(0.78, 0.72), xytext=(0.45, 0.72), arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=2.0))
            ax.text(0.55, 0.76, "跨窗移丝", fontproperties=FP_TINY, color=C_GREEN)
        elif idx == 4:
            # Cortex cross-section + artery + J6 plunged 3.5 mm + J7 retracted above surface!
            ax.add_patch(patches.Rectangle((0.06, 0.27), 0.88, 0.24, facecolor="#FADBD8", edgecolor="#E11D48", lw=0.9, zorder=2))
            ax.plot([0.06, 0.94], [0.51, 0.51], color="#BE123C", lw=1.4, zorder=3)
            ax.add_patch(patches.Circle((0.35, 0.515), 0.024, facecolor=C_ARTERY, edgecolor="#7F1D1D", zorder=4))
            cone = patches.Polygon([(0.56, 0.94), (0.42, 0.51), (0.70, 0.51)], closed=True, facecolor="#FED7AA", alpha=0.38, zorder=1)
            ax.add_patch(cone)
            _draw_needle(ax, 0.58, 0.32, h=0.60)
            _draw_pincher(ax, 0.59, 0.565, h=0.355)  # Retracted +1.8 mm above brain!
            ax.annotate("", xy=(0.73, 0.67), xytext=(0.73, 0.55), arrowprops=dict(arrowstyle="->", color=C_PINCHER, lw=1.8))
            ax.text(0.75, 0.60, "J7先上退", fontproperties=FP_TINY, color=C_PINCHER)
            _draw_bezier(ax, [(0.08, 0.57), (0.28, 0.55), (0.49, 0.44), (0.58, 0.33)], color=C_THREAD, lw=2.5, zorder=10)
            ax.annotate("", xy=(0.51, 0.33), xytext=(0.51, 0.50), arrowprops=dict(arrowstyle="<->", color=C_ORANGE, lw=1.4))
            ax.text(0.32, 0.37, "3.5 mm", fontproperties=FP_TINY, color=C_ORANGE, fontweight="bold")
        else:
            # Fast retraction upward leaving thread permanently anchored in brain!
            ax.add_patch(patches.Rectangle((0.06, 0.27), 0.88, 0.24, facecolor="#FADBD8", edgecolor="#E11D48", lw=0.9, zorder=2))
            ax.plot([0.06, 0.94], [0.51, 0.51], color="#BE123C", lw=1.4, zorder=3)
            _draw_needle(ax, 0.58, 0.64, h=0.28)
            _draw_pincher(ax, 0.59, 0.72, h=0.20)
            _draw_bezier(ax, [(0.08, 0.57), (0.30, 0.55), (0.52, 0.44), (0.58, 0.33)], color=C_THREAD, lw=2.6, zorder=10)
            ax.add_patch(patches.Ellipse((0.58, 0.33), 0.06, 0.024, facecolor="none", edgecolor=C_LOOP, lw=1.8, zorder=11))
            ax.annotate("", xy=(0.58, 0.85), xytext=(0.58, 0.67), arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=2.2))
            ax.text(0.12, 0.77, "高速脱钩\n切至 #k+1", fontproperties=FP_TINY, color=C_BLUE, fontweight="bold")

        # Inter-step forward arrow
        if idx < 5:
            fig.text(x0 + idx * (w + gap) + w + 0.001, 0.735, "➜", fontsize=14, color="#64748B", fontweight="bold")


def draw_macro_routing_panel(fig):
    """Bottom-Left Panel: Macro Full Thread-Routing Cross-Section (Surgical vs Final Seated N1)."""
    ax = fig.add_axes([0.022, 0.048, 0.465, 0.470], facecolor=C_PANEL)
    ax.set_xlim(-52.0, 26.0)
    ax.set_ylim(-24.0, 28.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(C_BORDER)
        sp.set_linewidth(1.5)
    ax.set_title("宏观全路径过丝走线剖面： (A) 术中跨骨窗过丝态  vs.  (B) N1 嵌入封顶最终走线态",
                 fontproperties=FP_HDR, fontweight="bold", color=C_DARK, loc="left", pad=6)

    # Divider between (A) top half (y in [2, 26]) and (B) bottom half (y in [-23, 1])
    ax.axhline(2.2, color="#CBD5E1", lw=1.2, ls="--")

    # ---- (A) Intra-operative Cross-Craniotomy Thread Passing ----
    ax.text(-50.5, 24.8, "(A) 术中跨骨窗过丝与避血管入脑剖面（侧置载丝盘停泊态）", fontproperties=FP_STEP, fontweight="bold", color=C_BLUE)
    # Skull bone walls with Ø23.0 mm opening (x in [-11.5, +11.5])
    ax.add_patch(patches.Rectangle((-50.0, 9.0), 38.5, 5.2, facecolor=C_SKULL, edgecolor="#78716C", lw=1.0, zorder=2))
    ax.add_patch(patches.Rectangle((11.5, 9.0), 13.0, 5.2, facecolor=C_SKULL, edgecolor="#78716C", lw=1.0, zorder=2))
    # Scalp layer
    ax.add_patch(patches.Rectangle((-50.0, 14.2), 34.0, 2.2, facecolor=C_SCALP, edgecolor="#B45309", lw=0.8, zorder=2))
    ax.add_patch(patches.Rectangle((16.0, 14.2), 8.5, 2.2, facecolor=C_SCALP, edgecolor="#B45309", lw=0.8, zorder=2))
    # Folded cortex beneath
    cx_grid = np.linspace(-50.0, 24.5, 220)
    cy_fold = 6.2 + 0.85 * np.cos((cx_grid + 2.0) * 0.55)
    ax.fill_between(cx_grid, 2.8, cy_fold, facecolor=C_CORTEX, edgecolor="#BE123C", lw=1.0, zorder=1)
    # Arteries on cortex
    for ax_pos in (-5.0, 3.8):
        ax.add_patch(patches.Circle((ax_pos, 6.9), 0.65, facecolor=C_ARTERY, edgecolor="#7F1D1D", zorder=4))

    # Side-parked N1 at x = -42 mm, w_top = 18.5 mm
    ax.add_patch(patches.FancyBboxPatch((-48.5, 16.6), 13.0, 4.2, boxstyle="round,pad=0.3", facecolor="#E2E8F0", edgecolor="#475569", lw=1.2, zorder=5))
    ax.text(-42.0, 18.7, "侧置 N1 钛壳", fontproperties=FP_TINY, color=C_DARK, ha="center", va="center", zorder=6)
    # S-ribbon connecting to Parylene-C Carrier tray at x = -25..-13.5
    _draw_bezier(ax, [(-35.5, 17.5), (-31.0, 17.2), (-29.0, 18.2), (-24.5, 18.0)], color="#D4AF37", lw=4.5, zorder=4)
    ax.add_patch(patches.Rectangle((-24.5, 17.4), 11.0, 1.1, facecolor="#DBEAFE", edgecolor=C_PARYLENE, lw=1.2, zorder=5))
    ax.text(-19.0, 20.0, "Parylene-C 载丝盘\n(u = -17.5 mm)", fontproperties=FP_TINY, color="#1D4ED8", ha="center", zorder=6)

    # Planted Thread #1 (anchored in cortex at x=-1.8) + Active Thread #2 being carried across bone edge by Needle J6!
    _draw_bezier(ax, [(-21.0, 18.0), (-10.0, 17.5), (-4.0, 11.5), (-1.8, 3.5)], color=C_THREAD, lw=2.0, zorder=7)
    _draw_bezier(ax, [(-17.5, 18.0), (-6.0, 20.5), (1.0, 19.5), (6.5, 14.0)], color="#F59E0B", lw=2.4, zorder=8)
    ax.plot([6.5, 6.5], [14.0, 24.5], color=C_NEEDLE, lw=2.2, zorder=9)
    ax.text(8.2, 21.5, "J6 携丝入窗\n避开血管", fontproperties=FP_TINY, color=C_GREEN, fontweight="bold")
    # Craniotomy diameter dimension
    ax.annotate("", xy=(11.5, 12.2), xytext=(-11.5, 12.2), arrowprops=dict(arrowstyle="<->", color=C_DARK, lw=1.2))
    ax.text(0.0, 12.6, "Ø23.0 mm 骨窗", fontproperties=FP_TINY, color=C_DARK, ha="center", fontweight="bold")

    # ---- (B) Final Flush-Seated N1 Implant State ----
    ax.text(-50.5, 0.3, "(B) N1 三耳压帽平齐封顶后最终走线态（柔性 S 弯应力释放）", fontproperties=FP_STEP, fontweight="bold", color=C_ORANGE)
    # Skull bone walls with N1 puck seated flush inside [-11.5, +11.5]!
    ax.add_patch(patches.Rectangle((-50.0, -14.5), 38.5, 5.2, facecolor=C_SKULL, edgecolor="#78716C", lw=1.0, zorder=2))
    ax.add_patch(patches.Rectangle((11.5, -14.5), 13.0, 5.2, facecolor=C_SKULL, edgecolor="#78716C", lw=1.0, zorder=2))
    # Closed skin/scalp over seated N1!
    ax.add_patch(patches.Rectangle((-50.0, -9.3), 74.5, 2.0, facecolor=C_SCALP, edgecolor="#B45309", lw=0.8, alpha=0.55, zorder=6))
    ax.text(-35.0, -8.3, "术后缝合闭合头皮（无外露接口）", fontproperties=FP_TINY, color="#7C2D12", va="center", zorder=7)

    # Folded cortex beneath
    cy_fold2 = -17.8 + 0.85 * np.cos((cx_grid + 2.0) * 0.55)
    ax.fill_between(cx_grid, -22.8, cy_fold2, facecolor=C_CORTEX, edgecolor="#BE123C", lw=1.0, zorder=1)
    # N1 Titanium Puck + White 3-Tab Flange seated flush (0.00 mm gap!)
    ax.add_patch(patches.Rectangle((-11.2, -14.5), 22.4, 5.2, facecolor="#334155", edgecolor="#0F172A", lw=1.3, zorder=4))
    ax.add_patch(patches.FancyBboxPatch((-15.0, -9.8), 30.0, 1.5, boxstyle="round,pad=0.2", facecolor="#F1F5F9", edgecolor="#475569", lw=1.1, zorder=5))
    ax.text(0.0, -12.0, "N1 钛密封腔体 (0.00 mm 平齐)", fontproperties=FP_TINY, color="#F8FAFC", ha="center", va="center", zorder=5)
    # Cranial fixation screws
    for sx in (-13.5, 13.5):
        ax.add_patch(patches.Rectangle((sx - 0.6, -12.5), 1.2, 3.2, facecolor="#94A3B8", edgecolor="#1E293B", lw=0.8, zorder=6))
    # S-Curved Strain-Relief Polyimide Ribbon + 4 free-floating cortical threads!
    _draw_bezier(ax, [(8.0, -13.5), (14.5, -13.8), (11.5, -16.8), (17.5, -16.5)], color="#D4AF37", lw=4.2, zorder=4)
    ax.text(17.8, -16.4, "S 型应力\n释放弯", fontproperties=FP_TINY, color="#92400E", fontweight="bold")
    for tx, ty in ((-6.5, -21.2), (-1.5, -21.5), (3.5, -21.0), (8.2, -21.3)):
        _draw_bezier(ax, [(15.5, -16.5), (10.0, -16.2), (tx + 2.0, -17.2), (tx, ty)], color=C_THREAD, lw=2.0, zorder=7)
    ax.text(-28.0, -20.5, "电极丝随脑搏动自由漂浮\n深 3.5 mm · 避开皮层血管", fontproperties=FP_TINY, color="#881337")


def draw_6part_kinematics_panel(fig):
    """Bottom-Right Panel: 6-Component Synchronized Kinematics Matrix during Thread Switching (换丝)."""
    ax = fig.add_axes([0.512, 0.048, 0.466, 0.470], facecolor=C_PANEL)
    ax.set_xlim(0.0, 7.6)
    ax.set_ylim(0.0, 6.7)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(C_BORDER)
        sp.set_linewidth(1.5)
    ax.set_title("换丝全周期 6 大核心部件协同运动分解图（从索引槽位 #k → 穿环剥离 → 入脑 → 切换 #k+1）",
                 fontproperties=FP_HDR, fontweight="bold", color=C_DARK, loc="left", pad=6)

    # Column headers: 1.4 left column + 6 stage columns (x in 1.6..7.6)
    col_titles = ["① 槽位索引\n(405 nm)", "② 微针穿环\n(过丝)", "③ 夹丝闭合\n(锁丝)", "④ 剥离移丝\n(525 nm)", "⑤ 退让穿刺\n(650 nm)", "⑥ 脱钩换丝\n(->#k+1)"]
    for ci, ct in enumerate(col_titles):
        cx = 1.6 + ci + 0.5
        ax.add_patch(patches.Rectangle((1.6 + ci, 6.02), 1.0, 0.62, facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.8))
        ax.text(cx, 6.33, ct, fontproperties=FP_TINY, color=C_DARK, ha="center", va="center", fontweight="bold")
    ax.add_patch(patches.Rectangle((0.0, 6.02), 1.6, 0.62, facecolor="#E2E8F0", edgecolor="#CBD5E1", lw=0.8))
    ax.text(0.8, 6.33, "运动部件\n(共 6 大部件)", fontproperties=FP_TINY, color=C_DARK, ha="center", va="center", fontweight="bold")

    rows = [
        ("1. 宏动平台\nJ1-J3 XYZ\n+ J4/J5 摆头", C_BLUE,
         ["横移对准\n槽位 #k", "悬停静止\n锁定坐标", "悬停锁定", "抬升 +8mm\n横跨骨窗", "悬停微调\n阿贝补偿", "抬针返回\n切换 #k+1"],
         [0.35, 0.35, 0.35, 0.85, 0.85, 0.25]),
        ("2. J6 直线电机\n与 Ø24μm 微针", C_NEEDLE,
         ["高位待命\nz = 0 mm", "沿 -Z 下插\n穿过丝环", "微压保持\n勾环稳固", "跟随头动\n悬空携丝", "高速刺入\n-3.5 mm", "30m/s² 抽离\n脱环复位"],
         [0.85, 0.35, 0.35, 0.55, 0.12, 0.88]),
        ("3. J7 独立驱动\n90° L型夹丝器", C_PINCHER,
         ["上退 +1.8mm\n防遮挡", "上退避让\n让微针过环", "向下闭合\n压紧丝环!", "闭合锁定\n跟随移丝", "先上退 +1.8\n停脑表上方", "高位复位\n等待下周期"],
         [0.85, 0.85, 0.22, 0.22, 0.85, 0.85]),
        ("4. 针-夹墨盒(A)\n& 0.01mN力感(B)", "#475569",
         ["随头平动", "双不锈钢套\n管同轴导向", "微张力监测", "微张力防断\n裂闭环", "触脑 0.01mN\n触发深度锁", "随头平动\n零磨损切换"],
         [0.50, 0.50, 0.50, 0.50, 0.78, 0.50]),
        ("5. 载丝盘(静止)\n& 柔性电极丝", C_THREAD,
         ["静止待取\n贴附薄膜", "环孔套入\n针尖斜面", "被针/夹\n双重夹持", "随头剥离\n拉成悬链线", "入脑 3.5 mm\n血管零损伤", "留置皮层!\n下槽位供丝"],
         [0.20, 0.35, 0.45, 0.78, 0.15, 0.15]),
        ("6. 纯视觉光学\n7相机+LED+OCT", C_VIOLET,
         ["405 nm 紫光\n闭环找环", "4x 微针相\n机 0.65μm", "确认环-针\n可靠啮合", "切 525 nm\n双目避血管", "切 650 nm+\nOCT 追搏动", "刷新下靶点\n(无Marker)"],
         [0.75, 0.75, 0.75, 0.50, 0.30, 0.75]),
    ]

    for ri, (rname, rcol, acts, levels) in enumerate(rows):
        y_bot = 6.0 - (ri + 1) * 1.0
        bg_row = "#FFFFFF" if ri % 2 == 0 else "#F8FAFC"
        ax.add_patch(patches.Rectangle((0.0, y_bot), 1.6, 1.0, facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8))
        ax.add_patch(patches.Rectangle((0.0, y_bot), 0.09, 1.0, facecolor=rcol, edgecolor="none"))
        ax.text(0.84, y_bot + 0.50, rname, fontproperties=FP_TINY, color=C_DARK, ha="center", va="center", fontweight="bold")

        # Draw cell grid & descriptions
        xs_w, ys_w = [], []
        for ci in range(6):
            cx = 1.6 + ci
            ax.add_patch(patches.Rectangle((cx, y_bot), 1.0, 1.0, facecolor=bg_row, edgecolor="#E2E8F0", lw=0.7))
            ax.text(cx + 0.5, y_bot + 0.62, acts[ci], fontproperties=FP_TINY, color=C_DARK, ha="center", va="center", linespacing=1.22)
            # Mini synchronized motion level trace in bottom 30% of each cell
            xs_w.extend([cx + 0.12, cx + 0.88])
            ys_w.extend([y_bot + 0.08 + 0.22 * levels[ci], y_bot + 0.08 + 0.22 * levels[ci]])
        ax.plot(xs_w, ys_w, color=rcol, lw=2.0, alpha=0.85, zorder=5)
        ax.scatter([1.6 + ci + 0.5 for ci in range(6)], [y_bot + 0.08 + 0.22 * lv for lv in levels],
                   s=18, color=rcol, zorder=6)


def main() -> None:
    os.makedirs(os.path.dirname(OUT_FIG23), exist_ok=True)
    os.makedirs(os.path.dirname(OUT_LOCAL), exist_ok=True)

    fig = plt.figure(figsize=(19.0, 12.2), dpi=180, facecolor=C_BG)
    fig.suptitle(
        "Neuralink 1:1 植丝机器人“过丝工艺”与“换丝 6 大部件协同运动”工程原理图（纯视觉无 Marker）",
        fontproperties=FP_TITLE, fontweight="bold", color=C_DARK, y=0.968,
    )
    fig.text(
        0.5, 0.935,
        "微观过丝全周期：405 nm 紫光对环 → J6 微针 (Ø24 μm) 穿环 → J7 90° L型夹丝器 (Ø50 μm) 闭合剥离 → 525 nm 跨骨窗移丝 → J7 退让 + J6 入脑 3.5 mm → 脱钩切换下一槽位",
        fontproperties=FP_SUB, ha="center", color=C_BLUE, fontweight="bold",
    )

    draw_top_6_steps(fig)
    draw_macro_routing_panel(fig)
    draw_6part_kinematics_panel(fig)

    fig.text(
        0.5, 0.012,
        "基准参数：Ø23.0 mm 左 M1 骨窗 | 侧置 Parylene-C 载丝盘 (u=-17.5 mm) | 4-DOF/2-Axis 宏微解耦 | MuJoCo 4.0 实测 RCM 误差 0.013 μm | 零外部光学 Marker",
        fontproperties=FP_TINY, ha="center", color=C_MUTED,
    )

    fig.savefig(OUT_FIG23, dpi=180)
    plt.close(fig)
    shutil.copy2(OUT_FIG23, OUT_LOCAL)
    print(f"Saved Thread-Passing Schematic: {OUT_FIG23} & {OUT_LOCAL}", flush=True)


if __name__ == "__main__":
    main()
