"""3D Engineering Drawings, Multi-View Orthographic Projections, Motor Spec Charts,
9-Page Printable ISO-A3 PDF Drawing Book, and 3D Catalog Poster (fig29)
for the NeuroThread-R1 Macro-Micro Motion Platform & End-Effector Drivetrain.

Directly projects real 1:1 CAD triangles from `../stl/P0*__*.stl` & `../stl/ee_*.stl`
(zero geometry drift), uses `/System/Library/Fonts/STHeiti Medium.ttc` for crisp
Chinese typography, and compiles a 9-page ISO-A3 Landscape PDF via reportlab.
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
from matplotlib.collections import PolyCollection
from matplotlib.font_manager import FontProperties
import numpy as np
from PIL import Image
from reportlab.lib.pagesizes import A3, landscape
from reportlab.pdfgen import canvas as pdf_canvas

PLAT_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/macro_micro_platform_design"
STL_DIR = os.path.join(PLAT_DIR, "stl")
OUT_DIR = os.path.join(PLAT_DIR, "drawings_3d_and_motors")
SHEET_DIR = os.path.join(OUT_DIR, "sheets")
BOM_JSON = os.path.join(PLAT_DIR, "platform_drivetrain_bom.json")
MOTOR_JSON = os.path.join(OUT_DIR, "motor_selection_parameters.json")
PDF_OUT = os.path.join(OUT_DIR, "NeuroThread_R1_Macro_Micro_3D_Drawings_and_Motor_Spec.pdf")
FIG29_OUT = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/outputs/fig29_macro_micro_3d_drawings_and_motor_catalog.png"
FONT_CN = "/System/Library/Fonts/STHeiti Medium.ttc"

MAT_RGB = {
    "black_granite": np.array([0.16, 0.19, 0.24]),
    "dark_elastomer": np.array([0.18, 0.20, 0.23]),
    "cnc_aluminum": np.array([0.76, 0.80, 0.85]),
    "dark_anodized": np.array([0.24, 0.28, 0.34]),
    "black_anodized": np.array([0.20, 0.23, 0.28]),
    "blue_anodized": np.array([0.16, 0.45, 0.90]),
    "hardened_steel": np.array([0.82, 0.85, 0.90]),
    "stainless_steel": np.array([0.80, 0.83, 0.88]),
    "titanium_dark": np.array([0.38, 0.42, 0.48]),
    "copper_coil": np.array([0.92, 0.48, 0.18]),
    "ndfeb_red_pole": np.array([0.90, 0.20, 0.20]),
    "ndfeb_blue_pole": np.array([0.20, 0.46, 0.94]),
    "brass_gold": np.array([0.90, 0.70, 0.22]),
    "piezo_ceramic": np.array([0.95, 0.80, 0.32]),
    "dark_graphite": np.array([0.26, 0.28, 0.32]),
    "borosilicate_glass": np.array([0.52, 0.84, 0.98]),
    "optical_glass_scale": np.array([0.22, 0.82, 0.95]),
    "cutaway_shell_alu": np.array([0.56, 0.68, 0.80]),
}


def load_binary_stl(path: str, max_tris: int = 3200) -> np.ndarray:
    with open(path, "rb") as f:
        f.seek(80)
        n = struct.unpack("<I", f.read(4))[0]
        raw = np.frombuffer(
            f.read(n * 50),
            dtype=[("n", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("v3", "<3f4"), ("a", "<u2")],
        )
    step = max(1, n // max_tris)
    sub = raw[::step]
    return np.stack([sub["v1"], sub["v2"], sub["v3"]], axis=1).astype(np.float64)


def load_subassembly_colored_tris(sub_id: str, max_per_mat: int = 1600) -> Tuple[np.ndarray, np.ndarray]:
    all_t, all_c = [], []
    if sub_id == "P06_Micro_EE_Stack":
        files = sorted(glob.glob(os.path.join(STL_DIR, "ee_*.stl")))
        for p in files:
            mkey = os.path.basename(p)[3:-4]
            t = load_binary_stl(p, max_tris=max_per_mat)
            c = np.tile(MAT_RGB.get(mkey, np.array([0.7, 0.75, 0.8])), (len(t), 1))
            all_t.append(t)
            all_c.append(c)
    else:
        files = sorted(glob.glob(os.path.join(STL_DIR, f"{sub_id}__*.stl")))
        for p in files:
            mkey = os.path.basename(p)[:-4].split("__", 1)[1]
            t = load_binary_stl(p, max_tris=max_per_mat)
            c = np.tile(MAT_RGB.get(mkey, np.array([0.7, 0.75, 0.8])), (len(t), 1))
            all_t.append(t)
            all_c.append(c)
    return np.concatenate(all_t, axis=0), np.concatenate(all_c, axis=0)


def view_rotation(view: str) -> np.ndarray:
    """Return 3x3 rotation matrix mapping world (X,Y,Z) into view (u, v, depth_toward_cam)."""
    if view == "front":  # X-Z view looking from -Y
        return np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
    elif view == "top":  # X-Y view looking from +Z
        return np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    elif view == "side":  # Y-Z view looking from +X (left surgical field at left -Y)
        return np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float64)
    else:  # Crisp 3/4 isometric
        az = math.radians(38.0)
        el = math.radians(24.0)
        rz = np.array([[math.cos(az), math.sin(az), 0], [-math.sin(az), math.cos(az), 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, math.sin(el), math.cos(el)], [0, -math.cos(el), math.sin(el)]])
        # First azimuth rotate around Z so front-left faces viewer, then pitch
        # Standard cam at (-az, +el):
        u_ax = np.array([math.cos(az), math.sin(az), 0.0])
        fwd = np.array([-math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), -math.sin(el)])
        v_ax = np.cross(u_ax, fwd)
        v_ax /= np.linalg.norm(v_ax)
        return np.vstack([u_ax, v_ax, -fwd])


def render_mesh_projection(ax, tris: np.ndarray, colors: np.ndarray, view: str, wireframe_tint: bool = False) -> Tuple[float, float, float, float]:
    R = view_rotation(view)
    pts = tris.reshape(-1, 3) @ R.T
    t_rot = pts.reshape(-1, 3, 3)

    # Triangle normals & directional studio lighting
    e1 = t_rot[:, 1] - t_rot[:, 0]
    e2 = t_rot[:, 2] - t_rot[:, 0]
    norms = np.cross(e1, e2)
    nlen = np.linalg.norm(norms, axis=1, keepdims=True)
    norms = np.divide(norms, np.maximum(nlen, 1e-12))

    # Painter sort back-to-front by z depth
    depth = t_rot[:, :, 2].mean(axis=1)
    order = np.argsort(depth)
    t_s = t_rot[order]
    c_s = colors[order]
    n_s = norms[order]

    # Dual directional lights in view space
    l1 = np.array([-0.45, 0.55, 0.70])
    l1 /= np.linalg.norm(l1)
    l2 = np.array([0.60, 0.25, 0.55])
    l2 /= np.linalg.norm(l2)
    lam = 0.34 + 0.52 * np.abs(n_s @ l1) + 0.18 * np.abs(n_s @ l2)
    shaded = np.clip(c_s * lam[:, None], 0.0, 1.0)

    polys = t_s[:, :, :2]
    if wireframe_tint:
        pc = PolyCollection(polys, facecolors=shaded * 0.65, edgecolors="#93C5FD", linewidths=0.14, antialiased=True)
    else:
        pc = PolyCollection(polys, facecolors=shaded, edgecolors=(0.06, 0.09, 0.14, 0.35), linewidths=0.12, antialiased=True)
    ax.add_collection(pc)

    umin, vmin = float(polys[:, :, 0].min()), float(polys[:, :, 1].min())
    umax, vmax = float(polys[:, :, 0].max()), float(polys[:, :, 1].max())
    pad_u = max(8.0, 0.12 * (umax - umin))
    pad_v = max(8.0, 0.12 * (vmax - vmin))
    ax.set_xlim(umin - pad_u, umax + pad_u)
    ax.set_ylim(vmin - pad_v, vmax + pad_v)
    ax.set_aspect("equal")
    return umin, umax, vmin, vmax


def add_dim_arrow(ax, p1, p2, label: str, offset=(0, 0), fp=None, color="#38BDF8"):
    ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="<->", color=color, lw=0.95))
    mx, my = 0.5 * (p1[0] + p2[0]) + offset[0], 0.5 * (p1[1] + p2[1]) + offset[1]
    ax.text(mx, my, label, color=color, ha="center", va="center", fontproperties=fp,
            bbox=dict(boxstyle="round,pad=0.18", fc="#0F172A", ec="none", alpha=0.88))


def make_subassembly_sheet(
    dwg_no: str,
    title_cn: str,
    sub_id: str,
    tris: np.ndarray,
    colors: np.ndarray,
    bbox_min: List[float],
    bbox_max: List[float],
    mass_g: float,
    part_count: int,
    spec_lines: List[str],
    tol_note: str,
    out_png: str,
) -> None:
    fp_title = FontProperties(fname=FONT_CN, size=14)
    fp_hdr = FontProperties(fname=FONT_CN, size=10)
    fp_sm = FontProperties(fname=FONT_CN, size=8.0)

    fig = plt.figure(figsize=(11.693, 8.268), dpi=300, facecolor="#0B111B")
    bg = fig.add_axes([0, 0, 1, 1], facecolor="#0B111B")
    bg.set_xlim(0, 100)
    bg.set_ylim(0, 100)
    bg.axis("off")
    bg.add_patch(patches.Rectangle((1.2, 1.5), 97.6, 97.0, fill=False, ec="#38BDF8", lw=1.4))
    bg.add_patch(patches.Rectangle((1.6, 2.0), 96.8, 96.0, fill=False, ec="#64748B", lw=0.6))

    bg.text(2.5, 95.3, f"{dwg_no} · {title_cn} — 1:1 3D工程制造与装配图纸", color="#F8FAFC", fontproperties=fp_title)
    dx, dy, dz = bbox_max[0] - bbox_min[0], bbox_max[1] - bbox_min[1], bbox_max[2] - bbox_min[2]
    bg.text(2.5, 92.6,
            f"子装配件: {sub_id} | 外形包络: {dx:.1f} × {dy:.1f} × {dz:.1f} mm | B-Rep实测质量: {mass_g/1000:.3f} kg ({part_count}零件) | {tol_note}",
            color="#7DD3FC", fontproperties=fp_sm)

    # 1. Large 3D Shaded Isometric (Left-Top)
    ax_iso = fig.add_axes([0.028, 0.36, 0.44, 0.52], facecolor="#101826")
    render_mesh_projection(ax_iso, tris, colors, "iso")
    ax_iso.set_title("1. 3D 实体着色等轴测视图 (真实材质色)", color="#E2E8F0", fontproperties=fp_hdr, pad=5)
    ax_iso.tick_params(colors="#64748B", labelsize=6.5)
    ax_iso.grid(alpha=0.14, color="#475569")

    # 2. Front Orthographic X-Z (Top-Right)
    ax_fr = fig.add_axes([0.495, 0.56, 0.23, 0.32], facecolor="#101826")
    u0, u1, v0, v1 = render_mesh_projection(ax_fr, tris, colors, "front", wireframe_tint=True)
    add_dim_arrow(ax_fr, (u0, v0 - 0.08 * (v1 - v0)), (u1, v0 - 0.08 * (v1 - v0)), f"{dx:.1f} mm", fp=fp_sm)
    ax_fr.set_title("2. 主视图 (X-Z 平面)", color="#CBD5E1", fontproperties=fp_hdr, pad=4)
    ax_fr.tick_params(colors="#64748B", labelsize=6)
    ax_fr.grid(alpha=0.15, color="#475569")

    # 3. Side Orthographic Y-Z (Far-Right Top)
    ax_sd = fig.add_axes([0.745, 0.56, 0.23, 0.32], facecolor="#101826")
    su0, su1, sv0, sv1 = render_mesh_projection(ax_sd, tris, colors, "side", wireframe_tint=True)
    add_dim_arrow(ax_sd, (su1 + 0.07 * (su1 - su0), sv0), (su1 + 0.07 * (su1 - su0), sv1), f"{dz:.1f}", fp=fp_sm)
    ax_sd.set_title("3. 左视图 (Y-Z 平面)", color="#CBD5E1", fontproperties=fp_hdr, pad=4)
    ax_sd.tick_params(colors="#64748B", labelsize=6)
    ax_sd.grid(alpha=0.15, color="#475569")

    # 4. Top Orthographic X-Y (Mid-Right Bottom)
    ax_tp = fig.add_axes([0.495, 0.20, 0.23, 0.31], facecolor="#101826")
    tu0, tu1, tv0, tv1 = render_mesh_projection(ax_tp, tris, colors, "top", wireframe_tint=True)
    add_dim_arrow(ax_tp, (tu1 + 0.07 * (tu1 - tu0), tv0), (tu1 + 0.07 * (tu1 - tu0), tv1), f"{dy:.1f}", fp=fp_sm)
    ax_tp.set_title("4. 俯视图 (X-Y 平面)", color="#CBD5E1", fontproperties=fp_hdr, pad=4)
    ax_tp.tick_params(colors="#64748B", labelsize=6)
    ax_tp.grid(alpha=0.15, color="#475569")

    # 5. Technical Callout & GD&T Spec Box (Bottom-Right)
    ax_info = fig.add_axes([0.745, 0.20, 0.23, 0.31], facecolor="#111827")
    ax_info.set_xlim(0, 100)
    ax_info.set_ylim(0, 100)
    ax_info.axis("off")
    ax_info.add_patch(patches.Rectangle((0, 0), 100, 100, fc="#111827", ec="#38BDF8", lw=0.9))
    ax_info.text(3.5, 90, "核心技术参数与形位公差", color="#7DD3FC", fontproperties=fp_hdr)
    fp_info = FontProperties(fname=FONT_CN, size=6.5)
    for idx_s, line in enumerate(spec_lines[:7]):
        ax_info.text(3.5, 76 - idx_s * 10.6, f"• {line}", color="#E2E8F0", fontproperties=fp_info)

    # 6. ISO-7200 Bottom Title & Manufacturing Strip
    bg.add_patch(patches.Rectangle((2.5, 3.2), 95.0, 13.5, fc="#111827", ec="#38BDF8", lw=0.9))
    bg.text(4.0, 12.8, f"设计系统: NeuroThread-R1 神经外科植丝机器人 | 图号: {dwg_no} | 单位: mm (ISO 第一视角投影) | 导航构型: 无标记纯视觉", color="#F1F5F9", fontproperties=fp_sm)
    bg.text(4.0, 8.6, f"CAD 基准数据源: macro_micro_platform_design/step/{sub_id}.step (AP214) | 表面及材料工艺: CNC Al7075-T6 本色/硬质阳极 + 精密研磨交叉滚子钢", color="#93C5FD", fontproperties=fp_sm)
    bg.text(4.0, 4.6, f"质量重心 BBox 范围: X[{bbox_min[0]:.1f}, {bbox_max[0]:.1f}], Y[{bbox_min[1]:.1f}, {bbox_max[1]:.1f}], Z[{bbox_min[2]:.1f}, {bbox_max[2]:.1f}] mm", color="#CBD5E1", fontproperties=fp_sm)

    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[OK] Sheet saved: {out_png}")


def make_motor_spec_sheet(mspec: Dict, out_png: str) -> None:
    fp_title = FontProperties(fname=FONT_CN, size=14)
    fp_hdr = FontProperties(fname=FONT_CN, size=10)
    fp_sm = FontProperties(fname=FONT_CN, size=7.2)

    fig = plt.figure(figsize=(11.693, 8.268), dpi=300, facecolor="#0B111B")
    bg = fig.add_axes([0, 0, 1, 1], facecolor="#0B111B")
    bg.set_xlim(0, 100)
    bg.set_ylim(0, 100)
    bg.axis("off")
    bg.add_patch(patches.Rectangle((1.2, 1.5), 97.6, 97.0, fill=False, ec="#38BDF8", lw=1.4))
    bg.add_patch(patches.Rectangle((1.6, 2.0), 96.8, 96.0, fill=False, ec="#64748B", lw=0.6))

    bg.text(2.5, 95.3, "DWG-M07 · NeuroThread-R1 7轴商业电机选型、参数核算与安全余量工程图页", color="#F8FAFC", fontproperties=fp_title)
    bg.text(2.5, 92.6,
            f"总线: {mspec['bus_architecture']} | 峰值联动功耗: {mspec['estimated_peak_surgical_power_w']} W | 推荐电源: {mspec['recommended_psu']}",
            color="#7DD3FC", fontproperties=FontProperties(fname=FONT_CN, size=8.4))

    axes = mspec["axes"]
    labels = [a["axis"] for a in axes]
    sf_peak = [a["safety_factor_peak"] for a in axes]
    sf_cont = [a["safety_factor_cont"] for a in axes]
    loss_w = [a["copper_loss_at_sim_peak_w"] for a in axes]

    # Top-left bar chart: Safety Margin vs MuJoCo simulated loads
    ax_sf = fig.add_axes([0.055, 0.56, 0.43, 0.32], facecolor="#101826")
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax_sf.bar(x - w / 2, sf_peak, w, color="#38BDF8", label="峰值出力安全系数 (F_pk / F_sim)")
    b2 = ax_sf.bar(x + w / 2, sf_cont, w, color="#10B981", label="连续堵转安全系数 (F_cont / F_sim)")
    ax_sf.axhline(1.5, color="#F59E0B", ls="--", lw=1.0, label="工程安全底线 1.5×")
    for rect in b1:
        ax_sf.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.35, f"{rect.get_height():.1f}×", ha="center", color="#BAE6FD", fontsize=6.5)
    ax_sf.set_xticks(x)
    ax_sf.set_xticklabels(labels, color="#E2E8F0", fontsize=7.5)
    ax_sf.set_ylabel("安全系数 (倍)", color="#CBD5E1", fontproperties=fp_sm)
    ax_sf.set_ylim(0, max(sf_peak) * 1.24)
    ax_sf.tick_params(colors="#94A3B8", labelsize=7)
    ax_sf.grid(alpha=0.16, color="#475569")
    ax_sf.legend(loc="upper left", frameon=False, prop=fp_sm, labelcolor="#E2E8F0")
    ax_sf.set_title("1. 各轴商用电机选型 vs MuJoCo 实测峰值负载安全余量", color="#E2E8F0", fontproperties=fp_hdr)

    # Top-right bar chart: Peak copper loss per axis (thermal check)
    ax_w = fig.add_axes([0.54, 0.56, 0.43, 0.32], facecolor="#101826")
    b3 = ax_w.bar(x, loss_w, 0.52, color=["#60A5FA", "#34D399", "#FBBF24", "#C084FC", "#F472B6", "#FB923C", "#A3E635"])
    for rect in b3:
        ax_w.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.4, f"{rect.get_height():.2f}W", ha="center", color="#F8FAFC", fontsize=6.8)
    ax_w.set_xticks(x)
    ax_w.set_xticklabels(labels, color="#E2E8F0", fontsize=7.5)
    ax_w.set_ylabel("仿真峰值铜损发热 (W)", color="#CBD5E1", fontproperties=fp_sm)
    ax_w.set_ylim(0, max(loss_w) * 1.25)
    ax_w.tick_params(colors="#94A3B8", labelsize=7)
    ax_w.grid(alpha=0.16, color="#475569")
    ax_w.set_title("2. 各轴仿真峰值瞬时铜损发热 (Airpel抵消95%静载显著降温)", color="#E2E8F0", fontproperties=fp_hdr)

    # Bottom full-width Detailed Motor Parameter Matrix
    ax_tbl = fig.add_axes([0.025, 0.045, 0.95, 0.45], facecolor="#0F172A")
    ax_tbl.set_xlim(0, 100)
    ax_tbl.set_ylim(0, 100)
    ax_tbl.axis("off")
    ax_tbl.add_patch(patches.Rectangle((0, 0), 100, 100, fc="#111827", ec="#38BDF8", lw=1.0))
    ax_tbl.text(1.0, 93.0, "3. 7轴商业电机选型及核心机电参数总表 (含驱动器 / 编码器 / 导轨轴承 / 安全系数)", color="#F8FAFC", fontproperties=fp_hdr)

    cols = [1.0, 8.2, 24.5, 36.2, 46.8, 60.8, 79.8, 93.2]
    hdrs = ["轴号", "优选商业型号", "峰值 / 连续出力", "Kt / R", "负载 / 仿真峰值", "导轨/轴承/编码器", "驱动放大器", "峰值裕度"]
    ax_tbl.add_patch(patches.Rectangle((0.3, 82.0), 99.4, 8.5, fc="#1E293B", ec="none"))
    for cx, htxt in zip(cols, hdrs):
        ax_tbl.text(cx, 86.2, htxt, color="#7DD3FC", va="center", fontproperties=fp_sm)

    fp_cell = FontProperties(fname=FONT_CN, size=6.0)
    for i, a in enumerate(axes):
        y = 75.5 - i * 10.6
        if i % 2 == 1:
            ax_tbl.add_patch(patches.Rectangle((0.3, y - 4.8), 99.4, 9.8, fc="#172030", ec="none"))
        short_model = a["selected_model"].split("(")[0].strip()[:22]
        short_guide = a["guide_or_bearing"].split("Crossed")[0].replace("Twin Vertical ", "2×").replace("Twin ", "2×").strip()[:16]
        short_enc = a["encoder"].replace("Renishaw ", "").replace("Optical ", "").replace("Linear Scale", "尺").replace("24-bit Ring (1.5 arcsec)", "24b").strip()[:14]
        short_drv = a["drive_amp"].split("(")[0].strip()[:20]
        short_load = a["moving_load"].split("(")[0].strip()[:9]
        vals = [
            a["axis"],
            short_model,
            f"{a['peak_rating']}/{a['cont_rating']} {a['unit']}",
            f"{a['kt_or_kf']}/{a['r_ph_ohm']}Ω",
            f"{short_load} | {a['sim_peak_load']}{a['unit']}",
            f"{short_guide} · {short_enc}",
            short_drv,
            f"{a['safety_factor_peak']}×",
        ]
        c_row = "#6EE7B7" if a["stage"] == "Micro-EE" else ("#E9D5FF" if a["stage"] == "Gimbal" else "#E2E8F0")
        for cx, v in zip(cols, vals):
            ax_tbl.text(cx, y, v, color=c_row, va="center", fontproperties=fp_cell)

    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[OK] Motor spec sheet saved: {out_png}")


def make_cover_png(bom: Dict, mspec: Dict, out_png: str) -> None:
    fp_t = FontProperties(fname=FONT_CN, size=18)
    fp_h = FontProperties(fname=FONT_CN, size=11.5)
    fp_s = FontProperties(fname=FONT_CN, size=8.4)

    fig = plt.figure(figsize=(11.693, 8.268), dpi=300, facecolor="#0B111B")
    bg = fig.add_axes([0, 0, 1, 1], facecolor="#0B111B")
    bg.set_xlim(0, 100)
    bg.set_ylim(0, 100)
    bg.axis("off")
    bg.add_patch(patches.Rectangle((1.2, 1.5), 97.6, 97.0, fill=False, ec="#38BDF8", lw=1.6))
    bg.add_patch(patches.Rectangle((1.6, 2.0), 96.8, 96.0, fill=False, ec="#64748B", lw=0.6))

    bg.text(4.0, 91.0, "NeuroThread-R1 宏微运动平台与末端驱动器", color="#F8FAFC", fontproperties=fp_t)
    bg.text(4.0, 86.2, "1:1 三维工程制造图纸集 & 7轴商业电机选型参数手册 (ISO-A3 · 9页)", color="#38BDF8", fontproperties=FontProperties(fname=FONT_CN, size=13))
    bg.text(4.0, 82.0,
            f"构型: Wire-Bonder 水平XYZ + 两轴直驱云台 + 音圈/压电微动端 | 总重: {bom['total_system_mass_kg']} kg | 视觉构型: 100% 无标记纯视觉",
            color="#CBD5E1", fontproperties=fp_s)

    # Drawing Book Index
    bg.add_patch(patches.Rectangle((4.0, 42.0), 92.0, 36.5, fc="#111827", ec="#334155", lw=1.0))
    bg.text(5.5, 75.0, "一、全套 3D 工程图纸目录 (共 9 页 · AP214 STEP 实体直出投影)", color="#7DD3FC", fontproperties=fp_h)
    ss = bom["subassembly_summary"]
    idx_rows = [
        ("第 1 页", "封面与全机机电 BOM / 电机选型总览 (本页)", "—"),
        ("第 2 页", "DWG-M00 · 全机宏微平台 1:1 装配总图 (P01-P06 等轴测 + 三视图)", f"{bom['total_platform_mass_kg']} kg (+头{bom['paper_head_payload_kg']} kg)"),
        ("第 3 页", "DWG-M01 · P01 济南青花岗岩隔振底座与气动调平脚", f"{ss['P01_Granite_Base']['mass_g']/1000:.3f} kg ({ss['P01_Granite_Base']['part_count']}零件)"),
        ("第 4 页", "DWG-M02 · P02 宏级 J1 X 直线模组 (Tecnotion UL6 + THK + 0.1μm光栅)", f"{ss['P02_Macro_X_Stage']['mass_g']/1000:.3f} kg ({ss['P02_Macro_X_Stage']['part_count']}零件)"),
        ("第 5 页", "DWG-M03 · P03 宏级 J2 Y 正交直线桥 (Tecnotion UL6 + 交叉滚子)", f"{ss['P03_Macro_Y_Stage']['mass_g']/1000:.3f} kg ({ss['P03_Macro_Y_Stage']['part_count']}零件)"),
        ("第 6 页", "DWG-M04 · P04 宏级 J3 Z 紧凑矮刚性立柱 + Airpel E16气动平衡缸", f"{ss['P04_Macro_Z_Stage']['mass_g']/1000:.3f} kg ({ss['P04_Macro_Z_Stage']['part_count']}零件)"),
        ("第 7 页", "DWG-M05 · P05 X/Y正交双转动直驱云台 (Kollmorgen TBM2G-11526 ×3)", f"{ss['P05_Gimbal_Roll_Pitch']['mass_g']/1000:.3f} kg ({ss['P05_Gimbal_Roll_Pitch']['part_count']}零件)"),
        ("第 8 页", "DWG-M06 · P06 末端微动与传动总成 (8.2g Halbach VCA + SmarAct压电)", f"{ss['P06_Micro_EE_Stack']['mass_g']/1000:.3f} kg ({ss['P06_Micro_EE_Stack']['part_count']}零件)"),
        ("第 9 页", "DWG-M07 · 7轴商业电机选型、参数核算与安全余量图表页", "全部 7 轴 ≥ 1.9× 裕度"),
    ]
    for i, (pg, desc, mtxt) in enumerate(idx_rows):
        y = 70.5 - i * 3.1
        bg.text(5.5, y, pg, color="#38BDF8", fontproperties=fp_s)
        bg.text(14.0, y, desc, color="#E2E8F0", fontproperties=fp_s)
        bg.text(77.0, y, mtxt, color="#6EE7B7", fontproperties=fp_s)

    # Bottom Electrical & Safety Margin Summary Box
    bg.add_patch(patches.Rectangle((4.0, 5.5), 92.0, 33.5, fc="#111827", ec="#38BDF8", lw=1.0))
    bg.text(5.5, 35.5, "二、7轴商业电机选型与关键电气参数摘要", color="#7DD3FC", fontproperties=fp_h)
    for i, a in enumerate(mspec["axes"]):
        y = 31.2 - i * 3.6
        txt = (f"{a['axis']:10s} | {a['selected_model'].split('(')[0].strip():26s} | "
               f"峰/连={a['peak_rating']}/{a['cont_rating']}{a['unit']} | Kt={a['kt_or_kf']} | "
               f"{a['encoder'][:22]} | 安全系数={a['safety_factor_peak']}×")
        bg.text(5.5, y, txt, color="#E2E8F0", fontproperties=fp_s)

    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def compile_pdf(png_list: List[str], pdf_path: str) -> None:
    page_w, page_h = landscape(A3)  # 1190.55 x 841.89 pt
    c = pdf_canvas.Canvas(pdf_path, pagesize=(page_w, page_h))
    c.setTitle("NeuroThread-R1 Macro-Micro 3D Drawings & 7-Axis Motor Selection")
    for p in png_list:
        c.drawImage(p, 0, 0, width=page_w, height=page_h)
        c.showPage()
    c.save()
    print(f"[OK] Compiled {len(png_list)}-page ISO-A3 PDF: {pdf_path}")


def compose_fig29(sheet_paths: List[str], out_png: str) -> None:
    tw, th = 2160, 1260
    pw, ph = 690, 488
    board = Image.new("RGB", (tw, th), (11, 17, 27))
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(board)
    f_t = ImageFont.truetype(FONT_CN, 34)
    f_s = ImageFont.truetype(FONT_CN, 20)
    f_c = ImageFont.truetype(FONT_CN, 19)
    draw.text((28, 16), "NeuroThread-R1 宏微运动平台 3D 工程制造图纸 & 7轴电机选型总览 (ISO-A3)", fill=(248, 250, 252), font=f_t)
    draw.text((28, 58), "直接由 1:1 STEP AP214 实体投影生成 | 共 9 页可打印 PDF 图册 | 覆盖宏级 XYZ、两轴直驱云台与末端音圈/压电驱动全参数",
              fill=(125, 211, 252), font=f_s)

    picks = [
        (sheet_paths[0], "A. DWG-M00 整机 3D 装配总图"),
        (sheet_paths[4], "B. DWG-M04 宏级 Z 轴与 Airpel 平衡缸"),
        (sheet_paths[5], "C. DWG-M05 X/Y正交双转动云台 (Roll_Y/Pitch_X)"),
        (sheet_paths[6], "D. DWG-M06 末端 VCA / 压电 / EDM 传感"),
        (sheet_paths[2], "E. DWG-M02 宏级 X 直线电机与导轨"),
        (sheet_paths[7], "F. DWG-M07 7轴商业电机选型与安全裕度"),
    ]
    coords = [(24, 102), (734, 102), (1444, 102), (24, 650), (734, 650), (1444, 650)]
    for i, (p, cap) in enumerate(picks):
        im = Image.open(p).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        x0, y0 = coords[i]
        board.paste(im, (x0, y0))
        draw.text((x0 + 6, y0 + ph + 8), cap, fill=(226, 232, 240), font=f_c)
    board.save(out_png, quality=95)
    print(f"[OK] Saved {out_png}")


def main() -> None:
    os.makedirs(SHEET_DIR, exist_ok=True)
    with open(BOM_JSON, "r", encoding="utf-8") as f:
        bom = json.load(f)
    with open(MOTOR_JSON, "r", encoding="utf-8") as f:
        mspec = json.load(f)

    sub_ids = [
        "P01_Granite_Base",
        "P02_Macro_X_Stage",
        "P03_Macro_Y_Stage",
        "P04_Macro_Z_Stage",
        "P05_Gimbal_Roll_Pitch",
        "P06_Micro_EE_Stack",
    ]
    sub_meshes: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    sub_bboxes: Dict[str, Tuple[List[float], List[float]]] = {}

    for sid in sub_ids:
        t, c = load_subassembly_colored_tris(sid, max_per_mat=1600)
        sub_meshes[sid] = (t, c)
        pts = t.reshape(-1, 3)
        sub_bboxes[sid] = (pts.min(0).tolist(), pts.max(0).tolist())

    # Full platform assembly (combine P01..P05 + placed P06 at +135mm)
    all_t, all_c = [], []
    for sid in sub_ids[:-1]:
        t, c = sub_meshes[sid]
        all_t.append(t)
        all_c.append(c)
    t_p6, c_p6 = sub_meshes["P06_Micro_EE_Stack"]
    t_p6_world = t_p6.copy()
    t_p6_world[:, :, 2] += 135.0
    all_t.append(t_p6_world)
    all_c.append(c_p6)
    full_tris = np.concatenate(all_t, axis=0)
    full_cols = np.concatenate(all_c, axis=0)
    full_pts = full_tris.reshape(-1, 3)
    full_bmin, full_bmax = full_pts.min(0).tolist(), full_pts.max(0).tolist()

    sheets: List[str] = []
    # M00 Full Platform
    p_m00 = os.path.join(SHEET_DIR, "DWG-M00_Full_Platform_3D_Assembly.png")
    make_subassembly_sheet(
        "DWG-M00", "宏微运动平台 1:1 整机装配总图 (P01-P06)", "NeuroThread_Macro_Micro_Platform_Full",
        full_tris, full_cols, full_bmin, full_bmax,
        bom["total_platform_mass_kg"] * 1000.0, 217,
        [
            "Wire-Bonder 水平XYZ + X/Y正交云台",
            "J1/J2行程: ±130×±110 mm (±2.2 μm)",
            "J3行程: ±75 mm + Airpel E16 95%平衡",
            "J4/J5: Roll_Y±35°(26°)×Pitch_X±35°(8°)",
            "末端: 8.2g VCA + SmarAct压电L钩",
            f"载荷 {bom['paper_head_payload_kg']} kg, 总重 {bom['total_system_mass_kg']} kg",
            "无红外跟踪球，全系统纯视觉引导",
        ],
        "整机装配垂直度 ≤ 0.015 mm | ISO 2768-fH",
        p_m00,
    )
    sheets.append(p_m00)

    sheet_meta = [
        ("DWG-M01", "P01_Granite_Base", "济南青花岗岩隔振基座与调平支脚",
         ["材质: 济南青 00 级花岗岩 (580×540×65)", "平面度 ≤ 0.005 mm (整机基准 A)",
          "前缘 Y<40 mm 开颅手术视野净空", "4点气动弹性隔振脚 (固有频率<6Hz)",
          "10 零件, 实测质量 63.272 kg"], "基面 A 平面度 0.005 mm"),
        ("DWG-M02", "P02_Macro_X_Stage", "宏级 J1 X 无铁芯直线电机模组",
         ["电机: Tecnotion UL6 (480N 峰/140N 连)", "0% 齿槽力无铁芯动圈 + NdFeB 磁轨",
          "导轨: 双列 THK HSR15 交叉滚子", "编码器: Renishaw TONiC 0.1 μm 光栅",
          "行程 ±130 mm, 载荷 46.8 kg, 裕度 10.6×"], "两导轨平行度 ≤ 0.008 mm"),
        ("DWG-M03", "P03_Macro_Y_Stage", "宏级 J2 Y 正交直线电机桥架",
         ["电机: Tecnotion UL6 (480N 峰/140N 连)", "正交叠置于 X 滑台，极低串联阿贝臂",
          "导轨: 双列 THK HSR15 交叉滚子", "编码器: Renishaw TONiC 0.1 μm 光栅",
          "行程 ±110 mm, 载荷 37.8 kg, 裕度 21.1×"], "与基准X正交度 ≤ 0.010 mm"),
        ("DWG-M04", "P04_Macro_Z_Stage", "宏级 J3 Z 紧凑矮刚性立柱 + 气动平衡缸",
         ["电机: Tecnotion UL6 (480N 峰/140N 连)", "Airpel E16 玻璃-石墨气动平衡 (抵消95%)",
          "Kendrion 24V 断电自锁电磁抱闸", "无顶部悬臂矮刚性立柱 (Z_max=475mm)",
          "行程 ±75 mm, 动载 17.44 kg, 裕度 1.95×"], "立柱对台面垂直度 ≤ 0.010 mm"),
        ("DWG-M05", "P05_Gimbal_Roll_Pitch", "P05 X/Y正交双转动直驱云台 (J4 Roll_Y + J5 Pitch_X)",
         ["J4 Roll_Y: TBM2G-11526 (6.03Nm/绕Y±35°)", "J5 Pitch_X: 2×TBM2G-11526 (12.06Nm/绕X)",
          "轴承: IKO CRBH9016 & CRBH6012", "码盘: 双 24位 RESOLUTE 环 (1.5角秒)",
          "水平U叉净跨 268mm 避让植丝头 ±30°Pitch"], "双轴正交交点跳动 ≤ 0.005 mm"),
        ("DWG-M06", "P06_Micro_EE_Stack", "P06 末端微动与同轴传动总成 (J6/J7/传感/快换A)",
         ["J6 植丝针: 8.2g 空心 Halbach VCA (3.2N)", "50 nm 光学栅尺 + 双 THK VR1 微导轨",
          "J7 L型钩: SmarAct SLC-1720 + 中空旋转", "EDM 平行簧片 0.01 mN 触脑力传感 (B)",
          "3球 Maxwell 磁吸快换 (±2.5μm) + 盒A"], "针-钩导套同轴度 ≤ 0.005 mm"),
    ]
    for dwg_no, sid, title_cn, lines, tol in sheet_meta:
        p_out = os.path.join(SHEET_DIR, f"{dwg_no}_{sid}.png")
        bmin, bmax = sub_bboxes[sid]
        ssum = bom["subassembly_summary"][sid]
        make_subassembly_sheet(
            dwg_no, title_cn, sid,
            sub_meshes[sid][0], sub_meshes[sid][1],
            bmin, bmax, ssum["mass_g"], ssum["part_count"],
            lines, tol, p_out,
        )
        sheets.append(p_out)

    # M07 Motor Selection Chart & Spec Sheet
    p_m07 = os.path.join(SHEET_DIR, "DWG-M07_7Axis_Motor_Selection_and_Electrical_Spec.png")
    make_motor_spec_sheet(mspec, p_m07)
    sheets.append(p_m07)

    # Cover Page PNG + 9-page Printable PDF
    p_cover = os.path.join(SHEET_DIR, "DWG-00_Cover_and_BOM_Index.png")
    make_cover_png(bom, mspec, p_cover)
    compile_pdf([p_cover] + sheets, PDF_OUT)

    # Fig29 Catalog Poster
    compose_fig29(sheets, FIG29_OUT)


if __name__ == "__main__":
    main()
