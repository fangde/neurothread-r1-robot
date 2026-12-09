"""Generates:
  1. ISO-A3 Landscape Engineering Blueprint:
     drawings/DWG-PLAT-01_Macro_Micro_Platform_Drivetrain.png (3508x2480 px @ 300 dpi)
  2. Self-Contained Offline 3D Interactive HTML Viewer (zero CDN):
     macro_micro_platform_viewer.html (with Explode slider 0-100%, Layer toggles, Presets)

Reads live verified metrics from `platform_drivetrain_bom.json` and `platform_mujoco_metrics.json`.
"""

from __future__ import annotations

import glob
import json
import math
import os
import struct
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.font_manager import FontProperties
import numpy as np

WORK_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/macro_micro_platform_design"
DWG_DIR = os.path.join(WORK_DIR, "drawings")
DWG_OUT = os.path.join(DWG_DIR, "DWG-PLAT-01_Macro_Micro_Platform_Drivetrain.png")
HTML_OUT = os.path.join(WORK_DIR, "macro_micro_platform_viewer.html")
STL_DIR = os.path.join(WORK_DIR, "stl")
PAPER_STL_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/paper_head_1to1/stl"
BOM_JSON = os.path.join(WORK_DIR, "platform_drivetrain_bom.json")
METRICS_JSON = os.path.join(WORK_DIR, "platform_mujoco_metrics.json")
FONT_CN = "/System/Library/Fonts/STHeiti Medium.ttc"


def build_iso_a3_blueprint(bom: Dict, sim: Dict) -> None:
    os.makedirs(DWG_DIR, exist_ok=True)
    fp_title = FontProperties(fname=FONT_CN, size=14)
    fp_hdr = FontProperties(fname=FONT_CN, size=9.2)
    fp_lbl = FontProperties(fname=FONT_CN, size=7.8)
    fp_sm = FontProperties(fname=FONT_CN, size=6.6)

    fig = plt.figure(figsize=(11.693, 8.268), dpi=300, facecolor="#0D131D")
    # Outer ISO-A3 border frame
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#0D131D")
    ax_bg.set_xlim(0, 100)
    ax_bg.set_ylim(0, 100)
    ax_bg.axis("off")
    ax_bg.add_patch(patches.Rectangle((1.2, 1.5), 97.6, 97.0, fill=False, ec="#38BDF8", lw=1.4))
    ax_bg.add_patch(patches.Rectangle((1.6, 2.0), 96.8, 96.0, fill=False, ec="#64748B", lw=0.6))

    # Header bar
    ax_bg.text(2.5, 95.3, "NeuroThread-R1 宏微运动平台 (水平XYZ + X/Y正交双转动) 与末端电机/传动 — ISO-A3 蓝图",
               color="#F8FAFC", fontproperties=fp_title)
    ax_bg.text(2.5, 92.6,
               f"图纸编号: DWG-PLAT-01 | 比例 1:1 (mm) | 总质量: {bom['total_system_mass_kg']} kg (平台 {bom['total_platform_mass_kg']} kg + 1:1头 {bom['paper_head_payload_kg']} kg) | "
               f"阿贝RCM均值: {sim['abbe_rcm_error_mean_um']:.3f} μm | 1.2Hz搏动跟踪RMS: {sim['pulsation_tracking_rms_um']:.3f} μm | 无Z轴旋转",
               color="#7DD3FC", fontproperties=fp_lbl)

    # =========================================================================
    # Panel A (Top Left): Side Elevation Y-Z View
    # =========================================================================
    ax_a = fig.add_axes([0.032, 0.42, 0.30, 0.47], facecolor="#121A28")
    ax_a.set_xlim(-185, 615)
    ax_a.set_ylim(-55, 565)
    ax_a.set_aspect("equal")
    ax_a.set_title("A. 整机侧视图 (Y-Z平面 · 矮立柱+水平Roll_Y+Pitch_X · 无Z转动)", color="#E2E8F0", fontproperties=fp_hdr, pad=6)
    ax_a.grid(alpha=0.15, color="#475569", lw=0.5)
    ax_a.tick_params(colors="#94A3B8", labelsize=7)
    ax_a.set_xlabel("Y 轴 (mm · 手术视野在左侧 Y < 40)", color="#94A3B8", fontproperties=fp_sm)
    ax_a.set_ylabel("Z 轴 (mm)", color="#94A3B8", fontproperties=fp_sm)

    ax_a.add_patch(patches.Rectangle((40, 0), 540, 65, fc="#1E293B", ec="#94A3B8", lw=1.0))
    ax_a.text(310, 32, "济南青花岗岩隔振基座\n580×540×65 mm (63.3 kg)", color="#CBD5E1", ha="center", va="center", fontproperties=fp_sm)
    for iy in (85, 535):
        ax_a.add_patch(patches.Rectangle((iy - 24, -26), 48, 26, fc="#334155", ec="#64748B", lw=0.8))
    ax_a.add_patch(patches.Rectangle((148, 65), 304, 52, fc="#3B82F6", alpha=0.35, ec="#60A5FA", lw=1.0))
    ax_a.text(300, 91, "J1 X 宏级 (±130mm Tecnotion UL6)", color="#93C5FD", ha="center", va="center", fontproperties=fp_sm)
    ax_a.add_patch(patches.Rectangle((204, 117), 210, 54, fc="#06B6D4", alpha=0.32, ec="#22D3EE", lw=1.0))
    ax_a.text(309, 144, "J2 Y 宏级 (±110mm 交叉滚子)", color="#67E8F9", ha="center", va="center", fontproperties=fp_sm)
    # Compact Z tower Y:[262,398], Z:[171,475]
    ax_a.add_patch(patches.Rectangle((262, 171), 136, 304, fc="#475569", alpha=0.42, ec="#CBD5E1", lw=1.1))
    ax_a.add_patch(patches.Rectangle((218, 200), 44, 262, fc="#F59E0B", alpha=0.35, ec="#FBBF24", lw=0.9))
    ax_a.text(330, 345, "J3 Z 矮刚性立柱\n(Z_max=475mm)\n±75mm行程", color="#FDE68A", ha="center", va="center", fontproperties=fp_sm)
    ax_a.add_patch(patches.Rectangle((283, 195), 30, 210, fc="#38BDF8", alpha=0.22, ec="#7DD3FC", lw=1.0, ls="--"))
    ax_a.text(490, 310, "Airpel E16\n玻璃-石墨气缸\n(~95%重力抵消)", color="#7DD3FC", ha="center", va="center", fontproperties=fp_sm)
    ax_a.annotate("", xy=(313, 305), xytext=(415, 305), arrowprops=dict(arrowstyle="->", color="#7DD3FC", lw=0.9))
    # Horizontal J4_Roll_Y Spindle Y:[146,208], Z:[227,363]
    ax_a.add_patch(patches.Rectangle((146, 227), 62, 136, fc="#A855F7", alpha=0.35, ec="#C084FC", lw=1.0))
    ax_a.text(177, 295, "J4\nRoll_Y", color="#E9D5FF", ha="center", va="center", fontproperties=fp_sm)
    # Horizontal U-Fork Y:[-22,146], Z:[273,317] & 1:1 Head
    ax_a.add_patch(patches.Rectangle((-22, 273), 168, 44, fc="#94A3B8", alpha=0.35, ec="#CBD5E1", lw=0.9))
    ax_a.add_patch(patches.Rectangle((-32, 160), 93, 225, fc="#334155", alpha=0.55, ec="#38BDF8", lw=1.0))
    ax_a.plot([0], [295], marker="o", color="#F43F5E", ms=5)
    ax_a.annotate("J4 Roll_Y (26°) × J5 Pitch_X (8°)\n正交交点 (0, 0, 295 mm)", xy=(0, 295), xytext=(-176, 405),
                  color="#FDA4AF", fontproperties=fp_sm, arrowprops=dict(arrowstyle="->", color="#F43F5E", lw=0.9))
    ax_a.plot([0, 0], [135, 295], color="#F43F5E", ls=":", lw=1.2)
    ax_a.plot([0], [135], marker="v", color="#10B981", ms=6)
    ax_a.annotate("1:1 植丝头 & 针尖\n阿贝臂 L=160 mm\nZ_home=135 mm", xy=(0, 135), xytext=(-178, 175),
                  color="#6EE7B7", fontproperties=fp_sm, arrowprops=dict(arrowstyle="->", color="#10B981", lw=0.9))
    ax_a.add_patch(patches.Ellipse((0, 95), 110, 65, fc="#FB7185", alpha=0.22, ec="#FB7185", lw=0.9, ls="--"))
    ax_a.text(0, 95, "左侧M1开颅视野\n(26°侧倾/8°前倾)", color="#FECDD3", ha="center", va="center", fontproperties=fp_sm)

    # =========================================================================
    # Panel B (Top Center): Cross-Section (A) J4_Roll_Y + J5_Pitch_X Gimbal (Top X-Y Section @ Z=295!)
    # =========================================================================
    ax_b = fig.add_axes([0.36, 0.42, 0.28, 0.47], facecolor="#121A28")
    ax_b.set_xlim(-185, 185)
    ax_b.set_ylim(-65, 245)
    ax_b.set_aspect("equal")
    ax_b.set_title("B. 俯剖图(A) @ Z=295: X/Y正交双转动云台 (无Z轴旋转)", color="#E2E8F0", fontproperties=fp_hdr, pad=6)
    ax_b.grid(alpha=0.15, color="#475569", lw=0.5)
    ax_b.tick_params(colors="#94A3B8", labelsize=7)
    ax_b.set_xlabel("X 轴 (mm)", color="#94A3B8", fontproperties=fp_sm)
    ax_b.set_ylabel("Y 轴 (mm · 手术视野下方)", color="#94A3B8", fontproperties=fp_sm)

    # Z-carriage flange Y:[210,238]
    ax_b.add_patch(patches.Rectangle((-78, 212), 156, 26, fc="#475569", ec="#94A3B8", lw=0.9))
    # J4 Roll_Y Horizontal Spindle Y:[146,208]
    ax_b.add_patch(patches.Rectangle((-68, 146), 136, 62, fc="#1E293B", ec="#64748B", lw=1.0))
    ax_b.add_patch(patches.Rectangle((-14, 142), 28, 72, fc="#0F172A", ec="#E2E8F0", lw=1.0, hatch="///"))
    for sx in (-52, 38):
        ax_b.add_patch(patches.Rectangle((sx, 168), 14, 30, fc="#EA580C", ec="#FDBA74", lw=0.8))
    for sx, c in ((-34, "#EF4444"), (22, "#3B82F6")):
        ax_b.add_patch(patches.Rectangle((sx, 169), 11, 28, fc=c, ec="#F8FAFC", lw=0.6))
    for sx in (-56, 36):
        ax_b.add_patch(patches.Rectangle((sx, 150), 20, 14, fc="#94A3B8", ec="#F1F5F9", lw=0.8))
        ax_b.plot([sx, sx + 20], [150, 164], color="#0F172A", lw=1.0)
        ax_b.plot([sx, sx + 20], [164, 150], color="#0F172A", lw=1.0)
    ax_b.add_patch(patches.Rectangle((-50, 200), 100, 4, fc="#22D3EE", ec="#A5F3FC", lw=0.8))
    ax_b.annotate("J4 Roll_Y 水平主轴\nKollmorgen TBM2G-11526 (绕Y±35°)\n+ IKO CRBH9016 + 24位码盘", xy=(-48, 178), xytext=(-178, 205),
                  color="#FDBA74", fontproperties=fp_sm, arrowprops=dict(arrowstyle="->", color="#FB923C", lw=0.8))

    # Horizontal U-Fork Yoke Y:[-22,146]
    ax_b.add_patch(patches.Rectangle((-158, 134), 316, 20, fc="#64748B", ec="#CBD5E1", lw=0.9))
    ax_b.add_patch(patches.Rectangle((-158, -22), 24, 156, fc="#475569", ec="#CBD5E1", lw=0.9))
    ax_b.add_patch(patches.Rectangle((134, -22), 24, 156, fc="#475569", ec="#CBD5E1", lw=0.9))
    # Twin J5 Pitch_X Motors at X=±145, Y=0
    for side_x in (-162, 130):
        ax_b.add_patch(patches.Rectangle((side_x, -42), 32, 84, fc="#EA580C", alpha=0.82, ec="#FDBA74", lw=0.9))
        ax_b.add_patch(patches.Rectangle((side_x + 8, -28), 16, 56, fc="#3B82F6", alpha=0.82, ec="#93C5FD", lw=0.7))
    # 1:1 Paper Head footprint Y:[-25, 61]
    ax_b.add_patch(patches.Rectangle((-94, 61), 188, 21, fc="#334155", ec="#38BDF8", lw=0.9))
    ax_b.add_patch(patches.Rectangle((-90, -25), 180, 86, fc="#1E293B", alpha=0.65, ec="#38BDF8", lw=0.9))
    ax_b.plot([0], [0], marker="+", color="#10B981", ms=8, mew=1.5)
    ax_b.text(0, 18, "1:1 植丝头 (中心=X0,Y0)\n双轴旋转中心精准交汇于(0,0,295)", color="#BAE6FD", ha="center", va="center", fontproperties=fp_sm)
    ax_b.annotate("双侧对称 J5 Pitch_X\n2× TBM2G-11526 (绕X±35°)", xy=(-146, 0), xytext=(-178, -56),
                  color="#FDBA74", fontproperties=fp_sm, arrowprops=dict(arrowstyle="->", color="#FB923C", lw=0.8))

    # =========================================================================
    # Panel C (Top Right): Cross-Section (B) Micro End-Effector J6/J7/Flexure/Cartridge
    # =========================================================================
    ax_c = fig.add_axes([0.67, 0.42, 0.30, 0.47], facecolor="#121A28")
    ax_c.set_xlim(-28, 38)
    ax_c.set_ylim(-6, 168)
    ax_c.set_title("C. 剖面(B): 末端微动与传动 (J6/J7/传感/快换A)", color="#E2E8F0", fontproperties=fp_hdr, pad=6)
    ax_c.grid(alpha=0.15, color="#475569", lw=0.5)
    ax_c.tick_params(colors="#94A3B8", labelsize=7)
    ax_c.set_xlabel("局部 X 轴 (mm)", color="#94A3B8", fontproperties=fp_sm)

    # Outer cutaway chassis
    ax_c.add_patch(patches.Rectangle((-19, 34), 38, 126, fc="#1E293B", alpha=0.5, ec="#64748B", lw=1.0))
    # Halbach yoke & magnets
    for sx in (-14.5, 11.5):
        ax_c.add_patch(patches.Rectangle((sx, 76), 3.0, 68, fc="#94A3B8", ec="#E2E8F0", lw=0.7))
    for sx in (-11.4, 8.2):
        ax_c.add_patch(patches.Rectangle((sx, 111), 3.2, 30, fc="#EF4444", ec="#FCA5A5", lw=0.7))
        ax_c.add_patch(patches.Rectangle((sx, 79), 3.2, 30, fc="#3B82F6", ec="#93C5FD", lw=0.7))
    # 8.2 g copper coil bobbin + direct shaft
    for sx in (-7.6, 5.2):
        ax_c.add_patch(patches.Rectangle((sx, 88), 2.4, 44, fc="#EA580C", ec="#FDBA74", lw=0.8))
    ax_c.add_patch(patches.Rectangle((-2.1, 32), 4.2, 122, fc="#CBD5E1", ec="#F8FAFC", lw=0.8))
    # Center pole & 0.05um linear scale
    ax_c.add_patch(patches.Rectangle((-16.2, 72), 1.8, 76, fc="#22D3EE", ec="#A5F3FC", lw=0.8))
    # THK VR1 micro-guides
    for sx in (-13.5, 11.5):
        ax_c.add_patch(patches.Rectangle((sx, 68), 2.0, 84, fc="#64748B", ec="#CBD5E1", lw=0.6))
    # J7 Piezo stack & rotary ring
    ax_c.add_patch(patches.Rectangle((6.5, 44), 7.0, 28, fc="#FBBF24", ec="#FEF08A", lw=0.8))
    ax_c.add_patch(patches.Rectangle((5.2, 36), 7.6, 6, fc="#D97706", ec="#FDE68A", lw=0.7))
    # EDM Flexure load cell
    ax_c.add_patch(patches.Rectangle((-11, 44), 17, 25, fc="none", ec="#38BDF8", lw=1.2, ls="--"))
    # 3-ball Maxwell kinematic mount & Cartridge A & Twin cannulas
    ax_c.add_patch(patches.Rectangle((-12, 27), 24, 7, fc="#334155", ec="#94A3B8", lw=0.8))
    for bx in (-7.5, 0.0, 7.5):
        ax_c.add_patch(patches.Circle((bx, 30.5), 1.5, fc="#E2E8F0", ec="#F8FAFC", lw=0.6))
    ax_c.add_patch(patches.Rectangle((-8.5, 10), 17, 17, fc="#475569", ec="#94A3B8", lw=0.9))
    ax_c.plot([0, 0], [32, -3], color="#F8FAFC", lw=1.5)
    ax_c.plot([9, 1.2, 1.2, 0.1], [32, 3.2, -2.0, -2.0], color="#FBBF24", lw=1.2)

    # Callouts on Panel C
    ax_c.annotate("J6 Halbach空心音圈\n8.2g动圈 · 零齿轮\n30,000 mm/s²", xy=(6.4, 122), xytext=(15.0, 136),
                  color="#FDBA74", fontproperties=fp_sm, arrowprops=dict(arrowstyle="->", color="#FB923C", lw=0.8))
    ax_c.annotate("0.05 μm 光栅\n+ THK VR1 微导轨", xy=(-15.5, 108), xytext=(-27.2, 136),
                  color="#67E8F9", fontproperties=fp_sm, arrowprops=dict(arrowstyle="->", color="#22D3EE", lw=0.8))
    ax_c.annotate("EDM平行簧片传感(B)\n0.01 mN触脑力解耦", xy=(-11, 56), xytext=(-27.2, 62),
                  color="#7DD3FC", fontproperties=fp_sm, arrowprops=dict(arrowstyle="->", color="#38BDF8", lw=0.8))
    ax_c.annotate("J7 压电粘滑+中空旋转\n驱动 Ø50μm L型勾", xy=(10, 56), xytext=(15.0, 66),
                  color="#FDE047", fontproperties=fp_sm, arrowprops=dict(arrowstyle="->", color="#FBBF24", lw=0.8))
    ax_c.annotate("3球Maxwell磁吸快换\n(±2.5μm · 无菌盒A)", xy=(8, 29), xytext=(15.0, 20),
                  color="#E2E8F0", fontproperties=fp_sm, arrowprops=dict(arrowstyle="->", color="#CBD5E1", lw=0.8))
    ax_c.annotate("双不锈钢导套汇聚:\nØ24μm W-25Re针 + L型勾", xy=(0.5, 0.5), xytext=(-27.0, 2.0),
                  color="#6EE7B7", fontproperties=fp_sm, arrowprops=dict(arrowstyle="->", color="#10B981", lw=0.8))

    # =========================================================================
    # Bottom Panel (D): 7-Axis Drivetrain BOM & Performance Specification Table
    # =========================================================================
    ax_tbl = fig.add_axes([0.032, 0.04, 0.936, 0.315], facecolor="#0F172A")
    ax_tbl.set_xlim(0, 100)
    ax_tbl.set_ylim(0, 100)
    ax_tbl.axis("off")
    ax_tbl.add_patch(patches.Rectangle((0, 0), 100, 100, fc="#111827", ec="#38BDF8", lw=1.0))
    ax_tbl.text(1.0, 92.5, "D. 7轴宏-微耦合电机、导轨轴承、光栅编码器与传动链技术参数总表 (实测 B-Rep 质量与 MuJoCo 验证指标)",
                color="#F8FAFC", fontproperties=fp_hdr)

    cols_x = [1.0, 6.8, 12.2, 35.8, 54.5, 70.8, 79.8, 91.5]
    headers = ["轴号", "层级", "执行电机与传动结构", "导轨/轴承/解耦支撑", "反馈传感器与分辨率", "行程范围", "峰值出力/速度", "重复精度"]
    ax_tbl.add_patch(patches.Rectangle((0.3, 81), 99.4, 9.5, fc="#1E293B", ec="none"))
    for cx, htxt in zip(cols_x, headers):
        ax_tbl.text(cx, 85.5, htxt, color="#7DD3FC", va="center", fontproperties=fp_lbl)

    rows = [
        ("J1 X", "宏级", "Tecnotion UL6 无铁芯直线电机 (0%齿槽)", "双列 THK HSR15 交叉滚子导轨", "Renishaw 0.1 μm 光学尺", "±130 mm", "480 N / 600mm/s", "±2.2 μm"),
        ("J2 Y", "宏级", "Tecnotion UL6 无铁芯直线电机 (正交桥)", "双列 THK HSR15 交叉滚子导轨", "Renishaw 0.1 μm 光学尺", "±110 mm", "480 N / 550mm/s", "±2.2 μm"),
        ("J3 Z", "宏级", "Tecnotion UL6 + Airpel E16气缸 + 断电抱闸", "双立式导轨 + 95%重力抵消", "Renishaw 0.1 μm 光学尺", "±75 mm", "480 N / 450mm/s", "±2.5 μm"),
        ("J4 Roll_Y", "云台", "Kollmorgen TBM2G-11526 (绕Y水平轴)", "IKO CRBH9016 交叉滚子轴承", "24位玻璃光栅码盘 (1.5角秒)", "±35°", "6.03 N·m / 180°/s", "±2.0\" (零背隙)"),
        ("J5 Pitch_X", "云台", "双侧对称 2×TBM2G-11526 (绕X水平轴)", "双列 IKO CRBH6012 pivot轴承", "24位玻璃光栅码盘 (1.5角秒)", "±35°", "12.06 N·m / 150°/s", "±2.0\" (零背隙)"),
        ("J6 植丝针", "微动", "Halbach空心音圈电机 VCA (8.2g · 零齿轮)", "双微型 THK VR1 交叉滚子导轨", "0.05 μm (50 nm) 光栅尺", "12 mm", "3.2 N / 30,000mm/s²", "±0.15 μm"),
        ("J7 L型钩", "微动", "SmarAct SLC-1720 压电粘滑 + 中空微旋", "陶瓷V导轨 + 3球Maxwell磁吸(A)", "1nm编码 + EDM 0.01mN传感(B)", "12mm/±180°", "3.5 N (断电自锁)", "±40 nm"),
    ]
    for r_i, r in enumerate(rows):
        y = 74.5 - r_i * 10.4
        if r_i % 2 == 1:
            ax_tbl.add_patch(patches.Rectangle((0.3, y - 4.8), 99.4, 9.8, fc="#172030", ec="none"))
        c_row = "#6EE7B7" if r[1] == "微动" else ("#E9D5FF" if r[1] == "云台" else "#E2E8F0")
        for cx, val in zip(cols_x, r):
            ax_tbl.text(cx, y, val, color=c_row, va="center", fontproperties=fp_sm)

    fig.savefig(DWG_OUT, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved ISO-A3 blueprint: {DWG_OUT}")


def read_stl_decimated(path: str, max_tris: int = 1600) -> np.ndarray:
    with open(path, "rb") as f:
        f.seek(80)
        n = struct.unpack("<I", f.read(4))[0]
        raw = np.frombuffer(f.read(n * 50), dtype=[("n", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("v3", "<3f4"), ("a", "<u2")])
    step = max(1, n // max_tris)
    sub = raw[::step]
    tris = np.stack([sub["v1"], sub["v2"], sub["v3"]], axis=1)  # (K, 3, 3)
    return tris


def build_offline_3d_viewer(bom: Dict, sim: Dict) -> None:
    color_map = {
        "black_granite": "#1e2430",
        "dark_elastomer": "#24272d",
        "cnc_aluminum": "#b8c0cc",
        "dark_anodized": "#2e3440",
        "black_anodized": "#262b35",
        "blue_anodized": "#2563eb",
        "hardened_steel": "#cfd6e0",
        "stainless_steel": "#c4cbd6",
        "titanium_dark": "#4e5663",
        "copper_coil": "#ea6a28",
        "ndfeb_red_pole": "#dc2626",
        "ndfeb_blue_pole": "#2563eb",
        "brass_gold": "#d99b26",
        "piezo_ceramic": "#eab308",
        "dark_graphite": "#303338",
        "borosilicate_glass": "#7dd3fc",
        "optical_glass_scale": "#38bdf8",
        "cutaway_shell_alu": "#7aa2c4",
        "mat_black_anodized": "#282c34",
        "mat_black_cable_chain": "#1f2329",
        "mat_blue_camera_accent": "#2563eb",
        "mat_cnc_aluminum": "#b4bcc8",
        "mat_dark_titanium_cartridge": "#475569",
        "mat_kapton_fpc": "#d97706",
        "mat_led_emitters": "#bae6fd",
        "mat_optical_glass": "#38bdf8",
        "mat_silver_led_barrels": "#cbd5e1",
        "mat_stainless_steel": "#c4cbd6",
        "mat_white_delrin": "#e2e8f0",
    }

    explode_map = {
        "P01_Granite_Base": [0, 0, -100],
        "P02_Macro_X_Stage": [0, 0, -20],
        "P03_Macro_Y_Stage": [0, 20, 60],
        "P04_Macro_Z_Stage": [0, 140, 140],
        "P05_Gimbal_Roll_Pitch": [0, 0, 50],
        "Paper_Head_1to1": [0, -150, -50],
        "P06_Micro_EE_Stack": [0, -260, -90],
    }

    meshes_js = []
    # Load platform STLs
    for p in sorted(glob.glob(os.path.join(STL_DIR, "P0*_*.stl"))):
        fname = os.path.basename(p)[:-4]
        sub_id, mat_key = fname.split("__", 1)
        tris = read_stl_decimated(p, max_tris=650)
        # Round coordinates to 1 decimal mm for compact JSON size
        flat = np.round(tris.reshape(-1), 1).tolist()
        meshes_js.append({
            "sub": sub_id,
            "name": fname,
            "color": color_map.get(mat_key, "#94a3b8"),
            "alpha": 0.35 if mat_key in ("cutaway_shell_alu", "borosilicate_glass", "optical_glass_scale") else 1.0,
            "explode": explode_map[sub_id],
            "pts": flat,
        })

    # Load decimated 1:1 Paper Head STLs (+135 mm Z)
    for p in sorted(glob.glob(os.path.join(PAPER_STL_DIR, "mat_*.stl"))):
        mat_key = os.path.basename(p)[:-4]
        tris = read_stl_decimated(p, max_tris=420)
        tris[:, :, 2] += 135.0
        flat = np.round(tris.reshape(-1), 1).tolist()
        meshes_js.append({
            "sub": "Paper_Head_1to1",
            "name": f"Head_{mat_key}",
            "color": color_map.get(mat_key, "#94a3b8"),
            "alpha": 0.45 if mat_key == "mat_optical_glass" else 1.0,
            "explode": explode_map["Paper_Head_1to1"],
            "pts": flat,
        })

    payload_json = json.dumps(meshes_js)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>NeuroThread-R1 宏微运动平台与末端传动 3D 交互浏览器 (完全离线)</title>
<style>
  body {{ margin:0; background:#0b1018; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Heiti SC",sans-serif; overflow:hidden; }}
  #ui {{ position:fixed; top:14px; left:14px; width:330px; background:rgba(15,23,42,0.90); border:1px solid #334155; border-radius:10px; padding:14px; z-index:10; box-shadow:0 8px 28px rgba(0,0,0,0.45); }}
  h1 {{ margin:0 0 6px; font-size:15px; color:#38bdf8; }}
  .sub {{ font-size:11.5px; color:#94a3b8; margin-bottom:10px; line-height:1.45; }}
  label {{ display:block; font-size:12px; margin:7px 0 3px; color:#cbd5e1; }}
  input[type=range] {{ width:100%; accent-color:#38bdf8; }}
  .btns {{ display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }}
  button {{ background:#1e293b; color:#e2e8f0; border:1px solid #475569; border-radius:6px; padding:5px 9px; font-size:11.5px; cursor:pointer; }}
  button:hover {{ background:#2563eb; border-color:#60a5fa; }}
  .layers {{ margin-top:10px; font-size:11.5px; max-height:190px; overflow:auto; border-top:1px solid #1e293b; padding-top:8px; }}
  .layers label {{ display:flex; align-items:center; gap:6px; margin:4px 0; cursor:pointer; }}
  .stat {{ margin-top:10px; border-top:1px solid #1e293b; padding-top:8px; font-size:11px; color:#93c5fd; line-height:1.5; }}
  canvas {{ display:block; width:100vw; height:100vh; cursor:grab; }}
</style>
</head>
<body>
<div id="ui">
  <h1>NeuroThread-R1 宏微运动平台 (XYZ + X/Y正交双转动)</h1>
  <div class="sub">无Z轴旋转 | 水平XYZ + 无框直驱 Roll_Y / Pitch_X + 末端 8.2g Halbach VCA &amp; SmarAct 压电 L 钩</div>
  <label>爆炸装配视图 (Explode): <span id="expVal">0%</span></label>
  <input id="expSlider" type="range" min="0" max="100" value="0"/>
  <label><input id="cutToggle" type="checkbox" checked/> 启用外壳半透明剖视 (显示铜线圈/NdFeB/轴承)</label>
  <div class="btns">
    <button onclick="setCam(-0.85, 0.35, 950, [0,150,270])">整机 3/4</button>
    <button onclick="setCam(0.0, 0.08, 720, [0,150,270])">前视 (X-Z)</button>
    <button onclick="setCam(1.57, 0.12, 820, [0,200,290])">侧视 (Y-Z)</button>
    <button onclick="setCam(-0.65, 0.25, 360, [0,10,440])">云台特写</button>
    <button onclick="setCam(-0.55, 0.15, 210, [0,0,210])">末端电机特写</button>
  </div>
  <div class="layers" id="layersBox"></div>
  <div class="stat">
    平台质量: {bom['total_platform_mass_kg']} kg + 1:1头: {bom['paper_head_payload_kg']} kg = {bom['total_system_mass_kg']} kg<br/>
    MuJoCo 阿贝 RCM 均值误差: {sim['abbe_rcm_error_mean_um']:.3f} μm<br/>
    1.2Hz (±150μm) 搏动跟踪 RMS: {sim['pulsation_tracking_rms_um']:.3f} μm
  </div>
</div>
<canvas id="cv"></canvas>
<script>
const MESHES = {payload_json};
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
let W = window.innerWidth, H = window.innerHeight;
function resize() {{ W = cv.width = window.innerWidth; H = cv.height = window.innerHeight; draw(); }}
window.addEventListener('resize', resize);

let yaw = -0.82, pitch = 0.34, dist = 940, target = [0, 150, 270], explode = 0.0, useCutaway = true;
const activeSubs = {{}};
const subLabels = {{
  'P01_Granite_Base': 'P01 花岗岩隔振基座',
  'P02_Macro_X_Stage': 'P02 宏级 X 直线电机轴',
  'P03_Macro_Y_Stage': 'P03 宏级 Y 直线电机轴',
  'P04_Macro_Z_Stage': 'P04 宏级 Z 立柱+Airpel气缸',
  'P05_Gimbal_Roll_Pitch': 'P05 X/Y正交双转动直驱云台',
  'P06_Micro_EE_Stack': 'P06 末端 VCA/压电/柔性传感',
  'Paper_Head_1to1': '1:1 植丝头载荷 (6.58 kg)'
}};
const lbox = document.getElementById('layersBox');
Object.keys(subLabels).forEach(k => {{
  activeSubs[k] = true;
  const lb = document.createElement('label');
  lb.innerHTML = `<input type="checkbox" checked onchange="activeSubs['${{k}}']=this.checked;draw()"/> ${{subLabels[k]}}`;
  lbox.appendChild(lb);
}});

document.getElementById('expSlider').oninput = (e) => {{
  explode = e.target.value / 100.0;
  document.getElementById('expVal').innerText = e.target.value + '%';
  draw();
}};
document.getElementById('cutToggle').onchange = (e) => {{ useCutaway = e.target.checked; draw(); }};

function setCam(y, p, d, t) {{ yaw = y; pitch = p; dist = d; target = t; draw(); }}

let dragging = false, lx = 0, ly = 0;
cv.onmousedown = (e) => {{ dragging = true; lx = e.clientX; ly = e.clientY; }};
window.onmouseup = () => dragging = false;
window.onmousemove = (e) => {{
  if (!dragging) return;
  yaw += (e.clientX - lx) * 0.008;
  pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - ly) * 0.008));
  lx = e.clientX; ly = e.clientY;
  draw();
}};
cv.onwheel = (e) => {{ dist = Math.max(120, Math.min(2400, dist * (1 + e.deltaY * 0.001))); draw(); }};

function shadeHex(hex, f) {{
  const v = parseInt(hex.slice(1), 16);
  const r = Math.min(255, Math.max(0, Math.round(((v >> 16) & 255) * f)));
  const g = Math.min(255, Math.max(0, Math.round(((v >> 8) & 255) * f)));
  const b = Math.min(255, Math.max(0, Math.round((v & 255) * f)));
  return `rgb(${{r}},${{g}},${{b}})`;
}}

function draw() {{
  ctx.fillStyle = '#0b1018';
  ctx.fillRect(0, 0, W, H);
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const fov = Math.min(W, H) * 1.15;
  const tris = [];

  for (const m of MESHES) {{
    if (!activeSubs[m.sub]) continue;
    const ex = m.explode[0] * explode, ey = m.explode[1] * explode, ez = m.explode[2] * explode;
    const pts = m.pts;
    const alpha = useCutaway ? m.alpha : 1.0;
    for (let i = 0; i < pts.length; i += 9) {{
      const p1x = pts[i]+ex-target[0],   p1y = pts[i+1]+ey-target[1], p1z = pts[i+2]+ez-target[2];
      const p2x = pts[i+3]+ex-target[0], p2y = pts[i+4]+ey-target[1], p2z = pts[i+5]+ez-target[2];
      const p3x = pts[i+6]+ex-target[0], p3y = pts[i+7]+ey-target[1], p3z = pts[i+8]+ez-target[2];

      // Camera view transform
      const r = (px, py, pz) => {{
        const x1 = px * cy - py * sy;
        const y1 = px * sy + py * cy;
        const y2 = y1 * cp - pz * sp;
        const z2 = y1 * sp + pz * cp;
        const d = dist - y2;
        if (d < 20) return null;
        return [W * 0.54 + (x1 / d) * fov, H * 0.52 - (z2 / d) * fov, d, x1, y2, z2];
      }};
      const a = r(p1x, p1y, p1z), b = r(p2x, p2y, p2z), c = r(p3x, p3y, p3z);
      if (!a || !b || !c) continue;
      // Normal in camera space for quick shading
      const ux = b[3]-a[3], uy = b[4]-a[4], uz = b[5]-a[5];
      const vx = c[3]-a[3], vy = c[4]-a[4], vz = c[5]-a[5];
      const nx = uy*vz - uz*vy, ny = uz*vx - ux*vz, nz = ux*vy - uy*vx;
      const nlen = Math.hypot(nx, ny, nz) || 1;
      const light = Math.abs(nx*(-0.3) + ny*(-0.7) + nz*(0.65)) / nlen;
      const shade = 0.40 + 0.72 * light;
      const depth = (a[2] + b[2] + c[2]) / 3;
      tris.push([depth, a[0], a[1], b[0], b[1], c[0], c[1], shadeHex(m.color, shade), alpha]);
    }}
  }}
  tris.sort((p, q) => q[0] - p[0]);
  for (const t of tris) {{
    ctx.globalAlpha = t[8];
    ctx.fillStyle = t[7];
    ctx.beginPath();
    ctx.moveTo(t[1], t[2]);
    ctx.lineTo(t[3], t[4]);
    ctx.lineTo(t[5], t[6]);
    ctx.closePath();
    ctx.fill();
  }}
  ctx.globalAlpha = 1.0;
}}
resize();
</script>
</body>
</html>
"""
    with open(HTML_OUT, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[OK] Saved offline 3D viewer: {HTML_OUT} ({len(meshes_js)} mesh layers)")


def main() -> None:
    with open(BOM_JSON, "r", encoding="utf-8") as f:
        bom = json.load(f)
    with open(METRICS_JSON, "r", encoding="utf-8") as f:
        sim = json.load(f)

    build_iso_a3_blueprint(bom, sim)
    build_offline_3d_viewer(bom, sim)


if __name__ == "__main__":
    main()
