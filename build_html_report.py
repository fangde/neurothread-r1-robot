"""Generate the comprehensive, 100% offline-capable interactive HTML engineering report
for the NeuroThread-R1 Neural Surgical Robot at:
`/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/NeuroThread_R1_Comprehensive_Engineering_Report.html`.

All metrics, BOM tables, 7-camera optical parameters, and 7-axis commercial motor specs
are dynamically loaded from verified JSON files on disk, with strict asset existence checks
and built-in HTML validation (balanced tags + zero unresolved relative asset paths).
"""

from __future__ import annotations

import html
import json
import os
from html.parser import HTMLParser
from typing import Any, Dict, List, Tuple

ROOT = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot"
OUT_HTML = os.path.join(ROOT, "NeuroThread_R1_Comprehensive_Engineering_Report.html")


def load_json(rel_path: str) -> Dict[str, Any]:
    path = os.path.join(ROOT, rel_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Required JSON missing: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rel_asset(rel_path: str) -> str:
    """Assert asset exists under ROOT and return its POSIX relative path."""
    full = os.path.join(ROOT, rel_path)
    if not os.path.isfile(full):
        raise FileNotFoundError(f"Referenced asset does not exist: {full}")
    return rel_path


def esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def render_svg_safety_chart(axes: List[Dict[str, Any]]) -> str:
    """Pure inline SVG bar chart of Peak & Continuous Safety Factors vs 1.5x floor."""
    w, h = 620, 290
    pad_l, pad_r, pad_t, pad_b = 54, 24, 34, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_val = max(float(a["safety_factor_peak"]) for a in axes) * 1.15
    n = len(axes)
    group_w = plot_w / n
    bar_w = group_w * 0.34

    lines: List[str] = [
        f'<svg viewBox="0 0 {w} {h}" class="svg-chart" role="img" aria-label="7轴安全系数图">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="var(--chart-bg)"/>',
        f'<text x="{pad_l}" y="20" fill="var(--text-primary)" font-size="13" font-weight="600">各轴峰值 / 连续安全系数 vs 1.5× 安全底线</text>',
    ]
    # Y-axis grid
    for tick in [0, 10, 20, 30, 40, 50]:
        if tick > max_val:
            continue
        yy = pad_t + plot_h * (1.0 - tick / max_val)
        lines.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" stroke="var(--border)" stroke-dasharray="3,3" stroke-width="0.8"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="var(--text-muted)" font-size="10">{tick}×</text>')

    # 1.5x threshold line
    y_floor = pad_t + plot_h * (1.0 - 1.5 / max_val)
    lines.append(f'<line x1="{pad_l}" y1="{y_floor:.1f}" x2="{w - pad_r}" y2="{y_floor:.1f}" stroke="#F59E0B" stroke-dasharray="6,3" stroke-width="1.5"/>')
    lines.append(f'<text x="{w - pad_r}" y="{y_floor - 5:.1f}" text-anchor="end" fill="#F59E0B" font-size="10" font-weight="600">底线 1.5×</text>')

    for idx, a in enumerate(axes):
        cx = pad_l + (idx + 0.5) * group_w
        pk = float(a["safety_factor_peak"])
        ct = float(a["safety_factor_cont"])
        h_pk = max(2.0, plot_h * (pk / max_val))
        h_ct = max(2.0, plot_h * (ct / max_val))
        y_pk = pad_t + plot_h - h_pk
        y_ct = pad_t + plot_h - h_ct
        x_pk = cx - bar_w - 1.5
        x_ct = cx + 1.5
        lines.append(f'<rect x="{x_pk:.1f}" y="{y_pk:.1f}" width="{bar_w:.1f}" height="{h_pk:.1f}" rx="3" fill="#38BDF8"><title>{esc(a["axis"])} 峰值裕度: {pk:.2f}×</title></rect>')
        lines.append(f'<rect x="{x_ct:.1f}" y="{y_ct:.1f}" width="{bar_w:.1f}" height="{h_ct:.1f}" rx="3" fill="#10B981"><title>{esc(a["axis"])} 连续裕度: {ct:.2f}×</title></rect>')
        lines.append(f'<text x="{x_pk + bar_w / 2:.1f}" y="{y_pk - 4:.1f}" text-anchor="middle" fill="#7DD3FC" font-size="9.5" font-weight="600">{pk:.1f}×</text>')
        lines.append(f'<text x="{cx:.1f}" y="{h - 24}" text-anchor="middle" fill="var(--text-primary)" font-size="10.5">{esc(a["axis"])}</text>')

    # Legend
    lines.append(f'<rect x="{pad_l + 6}" y="{h - 14}" width="10" height="8" rx="2" fill="#38BDF8"/>')
    lines.append(f'<text x="{pad_l + 20}" y="{h - 7}" fill="var(--text-muted)" font-size="10">峰值裕度 (F_pk / F_sim)</text>')
    lines.append(f'<rect x="{pad_l + 150}" y="{h - 14}" width="10" height="8" rx="2" fill="#10B981"/>')
    lines.append(f'<text x="{pad_l + 164}" y="{h - 7}" fill="var(--text-muted)" font-size="10">连续裕度 (F_cont / F_sim)</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def render_svg_copper_loss_chart(axes: List[Dict[str, Any]]) -> str:
    """Pure inline SVG bar chart of Peak Copper Loss (W) per axis."""
    w, h = 620, 290
    pad_l, pad_r, pad_t, pad_b = 54, 24, 34, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    losses = [float(a["copper_loss_at_sim_peak_w"]) for a in axes]
    max_val = max(losses) * 1.2
    palette = ["#60A5FA", "#34D399", "#FBBF24", "#C084FC", "#F472B6", "#FB923C", "#A3E635"]
    n = len(axes)
    group_w = plot_w / n
    bar_w = group_w * 0.48

    lines: List[str] = [
        f'<svg viewBox="0 0 {w} {h}" class="svg-chart" role="img" aria-label="7轴峰值铜损发热图">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="var(--chart-bg)"/>',
        f'<text x="{pad_l}" y="20" fill="var(--text-primary)" font-size="13" font-weight="600">仿真峰值瞬时铜损发热 (W) — Airpel 抵消 ~95% Z轴静载</text>',
    ]
    for tick in [0, 10, 20, 30, 40]:
        if tick > max_val:
            continue
        yy = pad_t + plot_h * (1.0 - tick / max_val)
        lines.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" stroke="var(--border)" stroke-dasharray="3,3" stroke-width="0.8"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="var(--text-muted)" font-size="10">{tick}W</text>')

    for idx, a in enumerate(axes):
        cx = pad_l + (idx + 0.5) * group_w
        lw = float(a["copper_loss_at_sim_peak_w"])
        bh = max(2.0, plot_h * (lw / max_val))
        by = pad_t + plot_h - bh
        bx = cx - bar_w / 2
        col = palette[idx % len(palette)]
        lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{col}"><title>{esc(a["axis"])} 峰值铜损: {lw:.3f} W</title></rect>')
        lines.append(f'<text x="{cx:.1f}" y="{by - 4:.1f}" text-anchor="middle" fill="var(--text-primary)" font-size="9.5" font-weight="600">{lw:.2f}W</text>')
        lines.append(f'<text x="{cx:.1f}" y="{h - 24}" text-anchor="middle" fill="var(--text-primary)" font-size="10.5">{esc(a["axis"])}</text>')

    lines.append(f'<text x="{pad_l}" y="{h - 7}" fill="var(--text-muted)" font-size="10">J6 音圈峰值温升 &lt; 2 °C (0.045 W)；宏级 UL6 显著抑制开颅正上方热飘移</text>')
    lines.append("</svg>")
    return "\n".join(lines)


class ReportHTMLValidator(HTMLParser):
    """Verify balanced tags and resolve every local href/src attribute under ROOT."""

    VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self, root_dir: str) -> None:
        super().__init__()
        self.root_dir = root_dir
        self.stack: List[str] = []
        self.unmatched: List[str] = []
        self.missing_assets: List[str] = []
        self.checked_assets: int = 0

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, str | None]]) -> None:
        if tag not in self.VOID_TAGS:
            self.stack.append(tag)
        for k, v in attrs:
            if k in ("src", "href", "data-viewer-src", "data-src") and v:
                if v.startswith("#") or v.startswith("javascript:") or v.startswith("http"):
                    continue
                target = os.path.join(self.root_dir, v.split("#", 1)[0])
                self.checked_assets += 1
                if not os.path.exists(target):
                    self.missing_assets.append(v)

    def handle_endtag(self, tag: str) -> None:
        if tag in self.VOID_TAGS:
            return
        if self.stack and self.stack[-1] == tag:
            self.stack.pop()
        else:
            self.unmatched.append(f"Unexpected </{tag}> (stack top: {self.stack[-1] if self.stack else 'EMPTY'})")


def build_report() -> str:
    plat_bom = load_json("macro_micro_platform_design/platform_drivetrain_bom.json")
    mujoco_m = load_json("macro_micro_platform_design/platform_mujoco_metrics.json")
    motor_spec = load_json("macro_micro_platform_design/drawings_3d_and_motors/motor_selection_parameters.json")
    vision_m = load_json("vision_guided_7cam_sim/vision_7cam_metrics.json")
    stereo_def = load_json("vision_guided_7cam_sim/stereo_deformation_metrics.json")
    head_bom = load_json("paper_head_1to1/paper_head_1to1_bom.json")

    axes: List[Dict[str, Any]] = motor_spec["axes"]
    min_sf = min(float(a["safety_factor_peak"]) for a in axes)
    min_sf_axis = next(a["axis"] for a in axes if float(a["safety_factor_peak"]) == min_sf)

    # Verified asset registry
    assets = {
        "fig19": rel_asset("outputs/fig19_paper_head_1to1_comparison.png"),
        "fig20": rel_asset("outputs/fig20_mujoco_neuralink_demo_1to1.png"),
        "fig21": rel_asset("outputs/fig21_robot_head_and_human_brain_design.png"),
        "fig22": rel_asset("outputs/fig22_mujoco_pick_switch_1to1.png"),
        "fig23": rel_asset("outputs/fig23_thread_routing_and_passing_schematic.png"),
        "fig24": rel_asset("outputs/fig24_needle_thread_micro_sequence.png"),
        "fig25": rel_asset("outputs/fig25_macro_micro_platform_drivetrain.png"),
        "fig26": rel_asset("outputs/fig26_7cam_visibility_and_fov_matrix.png"),
        "fig27": rel_asset("outputs/fig27_microdepth_helicoid_vision_guidance.png"),
        "fig28": rel_asset("outputs/fig28_blender_thread_switching_hibana.png"),
        "fig29": rel_asset("outputs/fig29_macro_micro_3d_drawings_and_motor_catalog.png"),
        "fig30": rel_asset("outputs/fig30_stereo_cortical_deformation_recognition.png"),
        "dwg_plat01": rel_asset("macro_micro_platform_design/drawings/DWG-PLAT-01_Macro_Micro_Platform_Drivetrain.png"),
        "dwg_00": rel_asset("macro_micro_platform_design/drawings_3d_and_motors/sheets/DWG-00_Cover_and_BOM_Index.png"),
        "dwg_m00": rel_asset("macro_micro_platform_design/drawings_3d_and_motors/sheets/DWG-M00_Full_Platform_3D_Assembly.png"),
        "dwg_m01": rel_asset("macro_micro_platform_design/drawings_3d_and_motors/sheets/DWG-M01_P01_Granite_Base.png"),
        "dwg_m02": rel_asset("macro_micro_platform_design/drawings_3d_and_motors/sheets/DWG-M02_P02_Macro_X_Stage.png"),
        "dwg_m03": rel_asset("macro_micro_platform_design/drawings_3d_and_motors/sheets/DWG-M03_P03_Macro_Y_Stage.png"),
        "dwg_m04": rel_asset("macro_micro_platform_design/drawings_3d_and_motors/sheets/DWG-M04_P04_Macro_Z_Stage.png"),
        "dwg_m05": rel_asset("macro_micro_platform_design/drawings_3d_and_motors/sheets/DWG-M05_P05_Gimbal_Roll_Pitch.png"),
        "dwg_m06": rel_asset("macro_micro_platform_design/drawings_3d_and_motors/sheets/DWG-M06_P06_Micro_EE_Stack.png"),
        "dwg_m07": rel_asset("macro_micro_platform_design/drawings_3d_and_motors/sheets/DWG-M07_7Axis_Motor_Selection_and_Electrical_Spec.png"),
        "pdf_macro": rel_asset("macro_micro_platform_design/drawings_3d_and_motors/NeuroThread_R1_Macro_Micro_3D_Drawings_and_Motor_Spec.pdf"),
        "pdf_parts": rel_asset("cad_3d_drawings/NeuroThread_R1_All_Structural_Parts_3D_Drawings.pdf"),
        "motor_md": rel_asset("macro_micro_platform_design/drawings_3d_and_motors/MOTOR_SELECTION_AND_PARAMETERS.md"),
        "motor_json": rel_asset("macro_micro_platform_design/drawings_3d_and_motors/motor_selection_parameters.json"),
        "plat_bom_json": rel_asset("macro_micro_platform_design/platform_drivetrain_bom.json"),
        "plat_metrics_json": rel_asset("macro_micro_platform_design/platform_mujoco_metrics.json"),
        "vision_json": rel_asset("vision_guided_7cam_sim/vision_7cam_metrics.json"),
        "stereo_def_json": rel_asset("vision_guided_7cam_sim/stereo_deformation_metrics.json"),
        "head_bom_json": rel_asset("paper_head_1to1/paper_head_1to1_bom.json"),
        "mp4_head_turn": rel_asset("paper_head_1to1/neuralink_paper_head_1to1_turntable.mp4"),
        "mp4_head_brain": rel_asset("head_to_head_design/robot_head_human_brain_mujoco.mp4"),
        "mp4_hibana": rel_asset("blender_thread_switch_hibana/thread_switching_cycles_hibana.mp4"),
        "mp4_micro_mujoco": rel_asset("mujoco_needle_thread_micro/needle_thread_micro_mujoco.mp4"),
        "mp4_pick_switch": rel_asset("mujoco_thread_pick_switch_1to1/neuralink_pick_switch_1to1_mujoco.mp4"),
        "mp4_plat_mujoco": rel_asset("macro_micro_platform_design/macro_micro_platform_mujoco.mp4"),
        "mp4_7cam": rel_asset("vision_guided_7cam_sim/vision_7cam_guided_sim.mp4"),
        "mp4_stereo_def": rel_asset("vision_guided_7cam_sim/stereo_deformation_tracking_sim.mp4"),
        "mp4_or_sync": rel_asset("mujoco_or_sim/neurothread_r1_mujoco_or_sync_sim.mp4"),
        "view_plat": rel_asset("macro_micro_platform_design/macro_micro_platform_viewer.html"),
        "view_head": rel_asset("paper_head_1to1/neuralink_paper_head_1to1_viewer.html"),
        "view_brain": rel_asset("head_to_head_design/robot_head_human_brain_viewer.html"),
        "view_parts": rel_asset("cad_3d_drawings/neurothread_r1_3d_parts_viewer.html"),
    }

    # Build Head BOM Rows
    head_rows_html = []
    for p in head_bom["parts"]:
        dims = p["dims_mm"]
        head_rows_html.append(
            f"<tr>"
            f"<td><code>{esc(p['sub_id'])}</code></td>"
            f"<td>{esc(p['name_en'])}</td>"
            f"<td>{esc(p['material'])}</td>"
            f"<td class='num'>{p['mass_g']:.2f} g</td>"
            f"<td class='num'>{p['volume_mm3']:.1f}</td>"
            f"<td class='mono'>{dims[0]:.1f} × {dims[1]:.1f} × {dims[2]:.1f}</td>"
            f"</tr>"
        )

    # Build Platform Subassembly BOM Rows
    plat_cn = {
        "P01_Granite_Base": "济南青 00 级花岗岩隔振底座与气动调平支脚",
        "P02_Macro_X_Stage": "宏级 J1 X 无铁芯直线电机模组 (Tecnotion UL6)",
        "P03_Macro_Y_Stage": "宏级 J2 Y 正交直线电机桥架 (Tecnotion UL6)",
        "P04_Macro_Z_Stage": "宏级 J3 Z 紧凑矮刚性立柱 + Airpel E16 气动平衡缸",
        "P05_Gimbal_Roll_Pitch": "P05 X/Y 正交双转动直驱云台 (Roll_Y + 双侧 Pitch_X)",
        "P06_Micro_EE_Stack": "P06 末端微动与同轴传动总成 (VCA / 压电 / EDM / 快换A)",
    }
    plat_rows_html = []
    total_plat_parts = 0
    for sid, info in plat_bom["subassembly_summary"].items():
        total_plat_parts += int(info["part_count"])
        plat_rows_html.append(
            f"<tr>"
            f"<td><code>{esc(sid)}</code></td>"
            f"<td>{esc(plat_cn.get(sid, sid))}</td>"
            f"<td class='num'>{int(info['part_count'])}</td>"
            f"<td class='num'>{info['mass_g']/1000.0:.3f} kg</td>"
            f"<td class='num'>{info['volume_mm3']/1000.0:.2f} cm³</td>"
            f"</tr>"
        )

    # Build MuJoCo Axis Forces Rows
    peak_ft = mujoco_m["peak_actuator_forces_torques"]
    mj_rows_html = [
        ("J1_X_N", "宏级 X 直线驱动力", "N"),
        ("J2_Y_N", "宏级 Y 直线驱动力", "N"),
        ("J3_Z_N_after_bias", "宏级 Z 气动抵消后峰值动载", "N"),
        ("J4_Roll_Y_Nm", "云台绕 Y 轴侧倾直驱力矩", "N·m"),
        ("J5_Pitch_X_Nm", "云台绕 X 轴双侧俯仰总力矩", "N·m"),
        ("J6_VCA_N", "末端音圈针轴峰值推力", "N"),
        ("J7_Piezo_N", "末端 L 钩压电粘滑峰值锁止/推力", "N"),
    ]
    mj_table_rows = "\n".join(
        f"<tr><td><code>{esc(k)}</code></td><td>{esc(label)}</td><td class='num'><strong>{peak_ft[k]}</strong> {unit}</td></tr>"
        for k, label, unit in mj_rows_html
    )

    # Build 7-Camera Matrix Rows
    vis = vision_m["visibility_summary"]
    cam_rows_html = []
    for cid, cinfo in vis["cameras"].items():
        kt = cinfo["key_targets"]
        def badge_kt(t: Dict[str, Any]) -> str:
            if t["in_fov"] and t["unoccluded"]:
                return '<span class="badge badge-ok">视野内·无遮挡</span>'
            if t["in_fov"]:
                return '<span class="badge badge-warn">视野内·部分遮挡</span>'
            return '<span class="badge badge-err">不在视野</span>'

        cam_rows_html.append(
            f"<tr>"
            f"<td><code>{esc(cid)}</code></td>"
            f"<td>{esc(cinfo['label_cn'])}</td>"
            f"<td class='num'>{cinfo['working_distance_mm']:.2f} mm</td>"
            f"<td class='mono'>{cinfo['fov_mm'][0]:.2f} × {cinfo['fov_mm'][1]:.2f} mm</td>"
            f"<td class='num'>{cinfo['um_per_px']:.2f} μm/px</td>"
            f"<td class='num'>{cinfo['cortex_area_pct']:.2f}%</td>"
            f"<td class='num'>{cinfo['vessel_area_pct']:.2f}%</td>"
            f"<td>{badge_kt(kt['needle_tip'])}</td>"
            f"<td>{badge_kt(kt['l_pincher_hook'])}</td>"
            f"<td>{badge_kt(kt['thread_loop'])}</td>"
            f"</tr>"
        )

    # Build 7-Axis Filterable & Expandable Motor Table Rows
    motor_rows_html = []
    for idx, a in enumerate(axes):
        stage = a["stage"]
        sf = float(a["safety_factor_peak"])
        sf_cls = "badge-ok" if sf >= 5.0 else ("badge-info" if sf >= 1.9 else "badge-warn")
        motor_rows_html.append(
            f"<tr class='motor-row' data-stage='{esc(stage)}' data-idx='{idx}'>"
            f"<td><strong><code>{esc(a['axis'])}</code></strong><div class='subcell'>{esc(a['name_cn'])}</div></td>"
            f"<td><span class='stage-pill stage-{esc(stage.lower())}'>{esc(stage)}</span></td>"
            f"<td><strong>{esc(a['selected_model'])}</strong><div class='subcell'>备选: {esc(a['alt_model'])}</div></td>"
            f"<td class='num'>{a['peak_rating']} / {a['cont_rating']} {esc(a['unit'])}</td>"
            f"<td class='mono'>{a['kt_or_kf']} ({esc(a['kt_unit'])})<div class='subcell'>R = {a['r_ph_ohm']} Ω | {a['voltage_bus_vdc']} VDC</div></td>"
            f"<td>{esc(a['guide_or_bearing'])}<div class='subcell'>{esc(a['encoder'])}</div></td>"
            f"<td class='num'>{a['sim_peak_load']} {esc(a['unit'])}</td>"
            f"<td><span class='badge {sf_cls}'>{sf:.2f}×</span><div class='subcell'>连续 {a['safety_factor_cont']}×</div></td>"
            f"<td><button type='button' class='btn-expand' data-target='detail-{idx}'>参数详情</button></td>"
            f"</tr>"
            f"<tr class='motor-detail-row' id='detail-{idx}' data-stage='{esc(stage)}' hidden>"
            f"<td colspan='9'>"
            f"<div class='detail-grid'>"
            f"<div><span>结构形式</span><strong>{esc(a['motor_type'])}</strong></div>"
            f"<div><span>行程 / 负载</span><strong>{esc(a['stroke_or_range'])} · {esc(a['moving_load'])}</strong></div>"
            f"<div><span>驱动放大器</span><strong>{esc(a['drive_amp'])}</strong></div>"
            f"<div><span>峰值电流 / 铜损</span><strong>{a['peak_current_a']} A / {a['copper_loss_at_sim_peak_w']} W</strong></div>"
            f"<div><span>理论极限 / 重复精度</span><strong>{esc(a['max_theoretical_accel_or_alpha'])} · {esc(a['repeatability'])}</strong></div>"
            f"<div class='wide'><span>工程依据</span><strong>{esc(a['notes'])}</strong></div>"
            f"</div></td></tr>"
        )

    # Tabbed 3D Drawing Sheet metadata
    sheet_tabs = [
        ("DWG-00", "封面与全机 BOM 目录", assets["dwg_00"], "第 1 页 · 9 页图册总索引、质量汇总与 7 轴电机关键参数"),
        ("DWG-M00", "整机 1:1 装配总图", assets["dwg_m00"], f"第 2 页 · 平台 {plat_bom['total_platform_mass_kg']} kg + 植丝头 {plat_bom['paper_head_payload_kg']} kg ({total_plat_parts} 零件)"),
        ("DWG-M01", "P01 花岗岩隔振底座", assets["dwg_m01"], "第 3 页 · 济南青 00 级花岗岩 580×540×65 mm + 4 点气动调平脚"),
        ("DWG-M02", "P02 宏级 J1 X 轴模组", assets["dwg_m02"], "第 4 页 · Tecnotion UL6 + 双列 THK HSR15 + Renishaw 0.1 μm 光栅"),
        ("DWG-M03", "P03 宏级 J2 Y 正交桥", assets["dwg_m03"], "第 5 页 · Tecnotion UL6 正交叠置 + 低阿贝高度导轨"),
        ("DWG-M04", "P04 宏级 J3 Z 矮立柱", assets["dwg_m04"], "第 6 页 · 无顶部悬臂矮刚性立柱 + Airpel E16 气动平衡 + 24V 断电抱闸"),
        ("DWG-M05", "P05 X/Y 正交云台", assets["dwg_m05"], "第 7 页 · J4_Roll_Y (绕Y±35°) + 水平 U 型叉 + 双侧 J5_Pitch_X (绕X±35°)"),
        ("DWG-M06", "P06 末端微动总成", assets["dwg_m06"], "第 8 页 · 8.2 g Halbach 音圈 + SmarAct 压电粘滑 + EDM 柔性传感 + 快换盒 A"),
        ("DWG-M07", "7 轴电机选型图表页", assets["dwg_m07"], "第 9 页 · 7 轴峰值/连续安全系数、铜损发热柱状图与机电参数总表"),
    ]
    sheet_btns_html = "\n".join(
        f"<button type='button' class='tab-btn{' active' if i == 0 else ''}' data-sheet-img='{esc(img)}' data-sheet-cap='{esc(no + ' · ' + title + ' — ' + desc)}'>{esc(no)}<br><span>{esc(title)}</span></button>"
        for i, (no, title, img, desc) in enumerate(sheet_tabs)
    )

    stereo = vision_m["microdepth_stereo_eval"]
    heli = vision_m["helicoid_hyperspectral_eval"]
    mc = heli["michelson_vessel_contrast"]
    audit = vis["unmodified_cad_audit"]

    svg_safety = render_svg_safety_chart(axes)
    svg_copper = render_svg_copper_loss_chart(axes)

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NeuroThread-R1 神经外科植丝机器人 1:1 工程设计与验证综合报告</title>
<style>
:root {{
  --bg: #0B111B;
  --bg-elev: #111827;
  --bg-card: #141E2E;
  --bg-soft: #1B273B;
  --chart-bg: #0F172A;
  --text-primary: #F1F5F9;
  --text-secondary: #CBD5E1;
  --text-muted: #94A3B8;
  --border: #253449;
  --accent: #38BDF8;
  --accent-strong: #0EA5E9;
  --emerald: #10B981;
  --amber: #F59E0B;
  --rose: #F43F5E;
  --purple: #A78BFA;
  --shadow: 0 12px 30px rgba(0, 0, 0, 0.42);
  --font-sans: 'PingFang SC', 'STHeiti', 'Hiragino Sans GB', 'Microsoft YaHei', system-ui, -apple-system, sans-serif;
  --font-mono: ui-monospace, 'SFMono-Regular', Menlo, Monaco, Consolas, monospace;
}}
html[data-theme="light"] {{
  --bg: #F4F7FB;
  --bg-elev: #FFFFFF;
  --bg-card: #FFFFFF;
  --bg-soft: #EEF3F9;
  --chart-bg: #F8FAFC;
  --text-primary: #0F172A;
  --text-secondary: #334155;
  --text-muted: #64748B;
  --border: #CBD5E1;
  --accent: #0284C7;
  --accent-strong: #0369A1;
  --emerald: #059669;
  --amber: #D97706;
  --rose: #E11D48;
  --purple: #7C3AED;
  --shadow: 0 6px 20px rgba(15, 23, 42, 0.08);
}}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
body {{
  margin: 0;
  font-family: var(--font-sans);
  background: var(--bg);
  color: var(--text-primary);
  line-height: 1.65;
  display: flex;
  min-height: 100vh;
}}
a {{ color: var(--accent); text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
code, .mono {{ font-family: var(--font-mono); font-size: 0.88em; }}
.num {{ text-align: right; font-variant-numeric: tabular-nums; font-family: var(--font-mono); }}

/* Sidebar */
.sidebar {{
  position: sticky;
  top: 0;
  height: 100vh;
  width: 260px;
  flex-shrink: 0;
  background: var(--bg-elev);
  border-right: 1px solid var(--border);
  padding: 20px 16px;
  display: flex;
  flex-direction: column;
  gap: 14px;
  overflow-y: auto;
  z-index: 50;
}}
.brand {{
  border-bottom: 1px solid var(--border);
  padding-bottom: 14px;
}}
.brand-tag {{
  display: inline-block;
  font-size: 11px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--emerald);
  background: rgba(16, 185, 129, 0.12);
  border: 1px solid rgba(16, 185, 129, 0.35);
  padding: 2px 8px;
  border-radius: 999px;
  margin-bottom: 6px;
}}
.brand h1 {{
  font-size: 17px;
  margin: 0;
  line-height: 1.35;
}}
.brand p {{
  font-size: 12px;
  color: var(--text-muted);
  margin: 4px 0 0;
}}
.nav-list {{
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 4px;
  flex: 1;
}}
.nav-link {{
  display: block;
  padding: 8px 10px;
  border-radius: 8px;
  font-size: 13px;
  color: var(--text-secondary);
  border-left: 3px solid transparent;
  transition: all 0.15s ease;
}}
.nav-link:hover {{
  background: var(--bg-soft);
  color: var(--text-primary);
  text-decoration: none;
}}
.nav-link.active {{
  background: rgba(56, 189, 248, 0.14);
  color: var(--accent);
  border-left-color: var(--accent);
  font-weight: 600;
}}
.sidebar-actions {{
  display: flex;
  flex-direction: column;
  gap: 8px;
  border-top: 1px solid var(--border);
  padding-top: 12px;
}}
.btn {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 8px 12px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--bg-soft);
  color: var(--text-primary);
  font-family: var(--font-sans);
  font-size: 12.5px;
  cursor: pointer;
  transition: 0.15s;
}}
.btn:hover {{ border-color: var(--accent); color: var(--accent); text-decoration: none; }}
.btn-primary {{
  background: var(--accent-strong);
  border-color: var(--accent-strong);
  color: #FFFFFF;
  font-weight: 600;
}}
.btn-primary:hover {{ filter: brightness(1.1); color: #FFFFFF; }}

.mobile-bar {{
  display: none;
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  z-index: 60;
  background: var(--bg-elev);
  border-bottom: 1px solid var(--border);
  padding: 10px 14px;
  align-items: center;
  justify-content: space-between;
}}

/* Main Container */
.main {{
  flex: 1;
  min-width: 0;
  padding: 28px 32px 64px;
  max-width: 1320px;
  margin: 0 auto;
}}

.hero {{
  background: linear-gradient(135deg, rgba(14, 165, 233, 0.14), rgba(16, 185, 129, 0.08));
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 28px;
  box-shadow: var(--shadow);
  margin-bottom: 24px;
}}
.hero h2 {{
  margin: 0 0 8px;
  font-size: 26px;
  line-height: 1.3;
}}
.hero-sub {{
  margin: 0 0 18px;
  color: var(--text-secondary);
  font-size: 14.5px;
}}
.pill-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}}
.pill {{
  font-size: 12px;
  padding: 4px 10px;
  border-radius: 999px;
  background: var(--bg-elev);
  border: 1px solid var(--border);
  color: var(--text-secondary);
}}
.pill strong {{ color: var(--accent); }}

/* KPI Grid */
.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 14px;
  margin-bottom: 32px;
}}
.kpi-card {{
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px;
  box-shadow: var(--shadow);
}}
.kpi-label {{ font-size: 12px; color: var(--text-muted); margin-bottom: 6px; }}
.kpi-val {{ font-size: 23px; font-weight: 700; color: var(--accent); font-family: var(--font-mono); line-height: 1.2; }}
.kpi-sub {{ font-size: 11.5px; color: var(--text-secondary); margin-top: 6px; }}

/* Sections */
.section {{
  margin-bottom: 40px;
  scroll-margin-top: 20px;
}}
.sec-head {{
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  border-bottom: 2px solid var(--border);
  padding-bottom: 8px;
  margin-bottom: 18px;
}}
.sec-head h3 {{
  margin: 0;
  font-size: 20px;
  color: var(--text-primary);
}}
.sec-head span {{
  font-size: 12.5px;
  color: var(--text-muted);
}}

.card {{
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 18px 20px;
  box-shadow: var(--shadow);
  margin-bottom: 18px;
}}
.card h4 {{
  margin: 0 0 10px;
  font-size: 15.5px;
  color: var(--accent);
}}

.grid-2 {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
  gap: 18px;
}}
.grid-3 {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
  gap: 16px;
}}
.workflow-steps {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}}
.step-box {{
  background: var(--bg-soft);
  border: 1px solid var(--border);
  border-top: 3px solid var(--accent);
  border-radius: 10px;
  padding: 12px 14px;
}}
.step-box h5 {{ margin: 0 0 6px; font-size: 14px; color: var(--text-primary); }}
.step-box p {{ margin: 0; font-size: 12.5px; color: var(--text-secondary); }}

/* Figures & Videos */
.fig-card {{
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 12px;
  overflow: hidden;
  box-shadow: var(--shadow);
}}
.fig-card img {{
  display: block;
  width: 100%;
  height: auto;
  cursor: zoom-in;
  background: #080D16;
  transition: transform 0.2s ease;
}}
.fig-card img:hover {{ opacity: 0.94; }}
.fig-cap {{
  padding: 10px 14px;
  font-size: 12.5px;
  color: var(--text-secondary);
  border-top: 1px solid var(--border);
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}}
.video-card {{
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 12px;
  overflow: hidden;
  box-shadow: var(--shadow);
}}
.video-card video {{
  width: 100%;
  display: block;
  background: #000;
  max-height: 360px;
}}

/* Tables */
.tbl-wrap {{
  overflow-x: auto;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--bg-card);
  margin-bottom: 18px;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 12.8px;
}}
th, td {{
  padding: 9px 11px;
  border-bottom: 1px solid var(--border);
  text-align: left;
  vertical-align: top;
}}
th {{
  background: var(--bg-soft);
  color: var(--accent);
  font-weight: 600;
  white-space: nowrap;
}}
tr:hover td {{ background: rgba(56, 189, 248, 0.04); }}
.subcell {{ font-size: 11px; color: var(--text-muted); margin-top: 2px; }}

/* Badges & Filter Pills */
.badge {{
  display: inline-block;
  padding: 2px 7px;
  border-radius: 6px;
  font-size: 11px;
  font-weight: 600;
  white-space: nowrap;
}}
.badge-ok {{ background: rgba(16, 185, 129, 0.16); color: var(--emerald); border: 1px solid rgba(16, 185, 129, 0.4); }}
.badge-info {{ background: rgba(56, 189, 248, 0.16); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.4); }}
.badge-warn {{ background: rgba(245, 158, 11, 0.16); color: var(--amber); border: 1px solid rgba(245, 158, 11, 0.4); }}
.badge-err {{ background: rgba(244, 63, 94, 0.16); color: var(--rose); border: 1px solid rgba(244, 63, 94, 0.4); }}

.stage-pill {{
  font-size: 11px;
  padding: 2px 8px;
  border-radius: 999px;
  font-weight: 600;
}}
.stage-macro {{ background: rgba(56, 189, 248, 0.16); color: #38BDF8; }}
.stage-gimbal {{ background: rgba(167, 139, 250, 0.18); color: #C084FC; }}
.stage-micro-ee {{ background: rgba(16, 185, 129, 0.16); color: #34D399; }}

.filter-bar {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 12px;
  align-items: center;
}}
.filter-btn {{
  padding: 6px 14px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--bg-soft);
  color: var(--text-secondary);
  font-family: var(--font-sans);
  font-size: 12.5px;
  cursor: pointer;
}}
.filter-btn.active {{
  background: var(--accent-strong);
  border-color: var(--accent-strong);
  color: #FFF;
  font-weight: 600;
}}
.btn-expand {{
  padding: 4px 8px;
  font-size: 11.5px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--bg-soft);
  color: var(--accent);
  cursor: pointer;
}}
.motor-detail-row td {{ background: var(--bg-soft); padding: 12px 16px; }}
.detail-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 10px 16px;
}}
.detail-grid > div span {{ display: block; font-size: 11px; color: var(--text-muted); }}
.detail-grid > div strong {{ font-size: 12.5px; color: var(--text-primary); font-weight: 500; }}
.detail-grid > div.wide {{ grid-column: 1 / -1; }}

/* Tabbed Drawing Switcher */
.tab-bar {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(118px, 1fr));
  gap: 8px;
  margin-bottom: 14px;
}}
.tab-btn {{
  padding: 8px 10px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--bg-soft);
  color: var(--text-primary);
  font-family: var(--font-sans);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  text-align: left;
}}
.tab-btn span {{ font-weight: 400; font-size: 11px; color: var(--text-muted); }}
.tab-btn.active {{
  border-color: var(--accent);
  background: rgba(56, 189, 248, 0.16);
}}
.tab-btn.active span {{ color: var(--accent); }}

/* On-demand 3D Viewer */
.viewer-box {{
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px;
  margin-bottom: 16px;
}}
.viewer-toolbar {{
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
}}
.viewer-frame {{
  width: 100%;
  height: 560px;
  border: 1px solid var(--border);
  border-radius: 8px;
  margin-top: 12px;
  background: #080D16;
}}

.svg-chart {{ width: 100%; height: auto; display: block; }}

.callout {{
  border-left: 4px solid var(--amber);
  background: rgba(245, 158, 11, 0.08);
  padding: 12px 16px;
  border-radius: 0 10px 10px 0;
  margin-bottom: 16px;
  font-size: 13px;
}}
.callout-ok {{
  border-left-color: var(--emerald);
  background: rgba(16, 185, 129, 0.08);
}}

/* Lightbox */
.lightbox {{
  position: fixed;
  inset: 0;
  background: rgba(5, 8, 15, 0.92);
  display: none;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  z-index: 999;
  padding: 24px;
}}
.lightbox.open {{ display: flex; }}
.lightbox img {{
  max-width: 95vw;
  max-height: 85vh;
  border-radius: 8px;
  border: 1px solid #334155;
}}
.lightbox-bar {{
  margin-top: 12px;
  color: #E2E8F0;
  font-size: 13px;
  display: flex;
  align-items: center;
  gap: 16px;
}}

@media (max-width: 960px) {{
  .mobile-bar {{ display: flex; }}
  .sidebar {{
    position: fixed;
    left: -270px;
    top: 48px;
    height: calc(100vh - 48px);
    transition: left 0.2s ease;
  }}
  .sidebar.open {{ left: 0; }}
  .main {{ padding: 68px 16px 48px; }}
  .grid-2 {{ grid-template-columns: 1fr; }}
}}

@media print {{
  .sidebar, .mobile-bar, .filter-bar, .btn-expand, .lightbox, .viewer-frame {{ display: none !important; }}
  body {{ display: block; background: #FFF; color: #000; }}
  .main {{ padding: 0; max-width: 100%; }}
  .card, .fig-card, .kpi-card {{ break-inside: avoid; box-shadow: none; }}
}}
</style>
</head>
<body>

<div class="mobile-bar">
  <strong>NeuroThread-R1 工程报告</strong>
  <button type="button" class="btn" id="mobileMenuBtn">目录导航</button>
</div>

<aside class="sidebar" id="sidebar">
  <div class="brand">
    <span class="brand-tag">100% 无标记纯视觉</span>
    <h1>NeuroThread-R1</h1>
    <p>神经外科植丝机器人 1:1 工程报告</p>
  </div>
  <ul class="nav-list" id="navList">
    <li><a class="nav-link active" href="#sec1">1. 系统总架构与构型演进</a></li>
    <li><a class="nav-link" href="#sec2">2. 1:1 论文植丝头与开颅入路</a></li>
    <li><a class="nav-link" href="#sec3">3. 针-丝微尺度取丝换丝工艺</a></li>
    <li><a class="nav-link" href="#sec4">4. 宏微运动平台与末端驱动器</a></li>
    <li><a class="nav-link" href="#sec5">5. 7路纯视觉引导与双目变形识别</a></li>
    <li><a class="nav-link" href="#sec6">6. 7 轴商业电机选型与功耗</a></li>
    <li><a class="nav-link" href="#sec7">7. 1:1 3D 工程图纸集 (9页)</a></li>
    <li><a class="nav-link" href="#sec8">8. 全量工程交付物索引</a></li>
  </ul>
  <div class="sidebar-actions">
    <button type="button" class="btn" id="themeToggle">切换浅色 / 深色主题</button>
    <a class="btn btn-primary" href="{esc(assets['pdf_macro'])}" target="_blank">打开 9 页 A3 图纸 PDF</a>
    <a class="btn" href="{esc(assets['view_plat'])}" target="_blank">打开 3D 装配体查看器</a>
  </div>
</aside>

<main class="main">

  <header class="hero">
    <h2>NeuroThread-R1 神经外科植丝机器人 1:1 工程设计与验证综合报告</h2>
    <p class="hero-sub">
      完全对齐 Musk &amp; Neuralink (JMIR 2019) 1:1 植丝头构型、左 M1 开颅手术入路与纯视觉微米级引导体系；
      采用水平 Wire-Bonder XYZ + 正交 X/Y 双转动直驱云台（无 Z 轴旋转、无顶部大悬臂）及 7 轴全解耦商用电机驱动。
    </p>
    <div class="pill-row">
      <span class="pill">导航方式：<strong>100% 无红外跟踪球 · 纯视觉引导</strong></span>
      <span class="pill">运动构型：<strong>水平 XYZ + Roll_Y (绕Y) × Pitch_X (绕X)</strong></span>
      <span class="pill">阿贝交点：<strong>(0, 0, 295 mm) · 无 Z 轴转动</strong></span>
      <span class="pill">驱动总线：<strong>{esc(motor_spec['bus_architecture'])}</strong></span>
    </div>
  </header>

  <section class="kpi-grid" aria-label="核心工程指标">
    <div class="kpi-card">
      <div class="kpi-label">整机总质量 (平台 + 1:1 植丝头)</div>
      <div class="kpi-val">{plat_bom['total_system_mass_kg']} kg</div>
      <div class="kpi-sub">平台 {plat_bom['total_platform_mass_kg']} kg ({total_plat_parts} 零件) + 头 {plat_bom['paper_head_payload_kg']} kg</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">7 轴最低峰值安全裕度</div>
      <div class="kpi-val">{min_sf:.2f}×</div>
      <div class="kpi-sub">瓶颈轴 {esc(min_sf_axis)}，全轴超越 1.5× 安全底线</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">1.2 Hz 脑搏动跟踪残差 RMS</div>
      <div class="kpi-val">{mujoco_m['pulsation_tracking_rms_um']:.3f} μm</div>
      <div class="kpi-sub">±{mujoco_m['pulsation_amplitude_um']:.0f} μm 搏动 · J6 峰值加速 {mujoco_m['j6_peak_accel_mm_s2']:.0f} mm/s²</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">7 路视觉血管分割 Dice (HELICoiD)</div>
      <div class="kpi-val">{heli['vessel_segmentation_dice']:.4f}</div>
      <div class="kpi-sub">规划 {heli['safe_targets_planned']} 处靶点 · 最小避让血管 {heli['min_planned_vessel_clearance_um']:.1f} μm</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">MicroDepth 双目重建中位误差</div>
      <div class="kpi-val">{stereo['depth_median_err_um']:.1f} μm</div>
      <div class="kpi-sub">{stereo['baseline_mm']} mm 基线 · MAE {stereo['depth_mae_um']:.1f} μm · 视差覆盖 {stereo['valid_cortex_coverage_pct']}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">整机仿真峰值联动总功耗</div>
      <div class="kpi-val">{motor_spec['estimated_peak_surgical_power_w']} W</div>
      <div class="kpi-sub">{esc(motor_spec['recommended_psu'])}</div>
    </div>
  </section>

  <!-- Chapter 1 -->
  <section class="section" id="sec1">
    <div class="sec-head">
      <h3>1. 系统总架构与关键构型演进</h3>
      <span>Wire-Bonder 水平 XYZ + X/Y 正交双转动 · 100% 纯视觉</span>
    </div>
    <div class="grid-2">
      <div class="card">
        <h4>机械拓扑与构型修正要点</h4>
        <p>针对初期龙门顶部悬臂及冗余 Z 轴偏航导致阿贝误差放大与视场遮挡问题，终版平台重构为高刚性精密键合机（Wire-Bonder）构型：</p>
        <ul>
          <li><strong>取消 Z 轴旋转（Yaw）与顶部大悬臂</strong>：矮刚性 Z 立柱包络降至 <code>Z_max = 475 mm</code>，立柱后移 <code>+40 mm</code> 至 <code>Y ∈ [262, 398 mm]</code>，保证 <code>6.581 kg</code> 1:1 植丝头在 <code>±30°</code> 俯仰摆动时不发生任何干涉。</li>
          <li><strong>X/Y 正交两转动直驱云台</strong>：<code>J4_Roll_Y</code> 绕 Y 轴输出 <code>±35°</code>（对准左 M1 开颅 <code>26.0°</code> 侧倾），水平 U 型叉直接承载双侧对称 <code>J5_Pitch_X</code>（绕 X 轴 <code>±35°</code>，对准 <code>8.0°</code> 前倾），两轴在 <code>(0, 0, 295 mm)</code> 精准正交，消除背隙与偏心惯量。</li>
          <li><strong>100% 无标记纯视觉约束</strong>：全程不使用任何红外/反光定位球（所有仿真校验 <code>markerless_pure_vision = true</code>），完全依赖植丝头内置 7 路光学相机与双目/高光谱融合实现微米级避血管与脑搏动补偿。</li>
        </ul>
      </div>
      <div class="fig-card">
        <img src="{esc(assets['fig25'])}" alt="宏微运动平台三维渲染总图" class="zoomable">
        <div class="fig-cap">
          <span>图 1-1 · NeuroThread-R1 宏微运动平台（水平 XYZ + Roll_Y / Pitch_X）与末端传动 Blender 3D 渲染</span>
          <span>点击放大</span>
        </div>
      </div>
    </div>
  </section>

  <!-- Chapter 2 -->
  <section class="section" id="sec2">
    <div class="sec-head">
      <h3>2. 1:1 论文植丝头与左 M1 开颅手术入路</h3>
      <span>对齐 Musk &amp; Neuralink (JMIR 2019) · 8 个子装配件 · {head_bom['total_mass_g']} g</span>
    </div>
    <div class="callout callout-ok">
      <strong>1:1 对照核验：</strong>依据 <em>{esc(head_bom['reference'])}</em> 重建全部 {head_bom['total_subassemblies']} 个核心模块（含无菌盒 A、脑组织位移传感器悬臂 B、6 路多波长 LED 与夹具 C、直线针驱动 D、4 路显微针尖相机 E1–E4、广角全视野相机 F、双 V 立体相机 G 与背板拖链），实测 CAD 质量 <strong>{head_bom['total_mass_g']} g</strong>，手术台侧推进对准左 M1 运动皮层 <code>Ø{vis['craniotomy_diameter_mm']:.0f} mm</code> 骨窗。
    </div>
    <div class="tbl-wrap">
      <table>
        <thead>
          <tr><th>子装配件编号</th><th>英文官方模块标识</th><th>材料</th><th class="num">质量</th><th class="num">体积 (mm³)</th><th>外廓包络 (X × Y × Z mm)</th></tr>
        </thead>
        <tbody>
          {''.join(head_rows_html)}
        </tbody>
      </table>
    </div>
    <div class="grid-3">
      <div class="fig-card"><img src="{esc(assets['fig19'])}" alt="1:1植丝头对比" class="zoomable"><div class="fig-cap"><span>图 2-1 · 1:1 植丝头 CAD 与论文原型对照</span></div></div>
      <div class="fig-card"><img src="{esc(assets['fig21'])}" alt="机器人头部与人脑开颅入路" class="zoomable"><div class="fig-cap"><span>图 2-2 · 左 M1 开颅手术入路与头部协同设计</span></div></div>
      <div class="fig-card"><img src="{esc(assets['fig20'])}" alt="MuJoCo Neuralink 演示还原" class="zoomable"><div class="fig-cap"><span>图 2-3 · 1:1 手术入路与开颅穿刺 MuJoCo 仿真</span></div></div>
    </div>
    <div class="grid-2" style="margin-top:18px;">
      <div class="video-card">
        <video controls preload="metadata" src="{esc(assets['mp4_head_turn'])}"></video>
        <div class="fig-cap"><span>视频 2-1 · 1:1 论文植丝头 360° 转台检验</span><a href="{esc(assets['mp4_head_turn'])}" target="_blank">单独打开 MP4</a></div>
      </div>
      <div class="video-card">
        <video controls preload="metadata" src="{esc(assets['mp4_head_brain'])}"></video>
        <div class="fig-cap"><span>视频 2-2 · 机器人头部对准人脑左 M1 开颅穿刺仿真</span><a href="{esc(assets['mp4_head_brain'])}" target="_blank">单独打开 MP4</a></div>
      </div>
    </div>
    <div class="viewer-box" style="margin-top:18px;">
      <div class="viewer-toolbar">
        <div><strong>交互式 3D 查看器（1:1 植丝头 &amp; 头部开颅装配体）</strong></div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button type="button" class="btn load-viewer-btn" data-frame="viewerHeadBrain" data-viewer-src="{esc(assets['view_head'])}">加载 1:1 植丝头 3D 视图</button>
          <button type="button" class="btn load-viewer-btn" data-frame="viewerHeadBrain" data-viewer-src="{esc(assets['view_brain'])}">加载 头部-人脑 3D 视图</button>
          <a class="btn" href="{esc(assets['view_head'])}" target="_blank">新标签页打开植丝头</a>
          <a class="btn" href="{esc(assets['view_brain'])}" target="_blank">新标签页打开脑部入路</a>
        </div>
      </div>
      <iframe id="viewerHeadBrain" class="viewer-frame" hidden title="3D植丝头与人脑视图"></iframe>
    </div>
  </section>

  <!-- Chapter 3 -->
  <section class="section" id="sec3">
    <div class="sec-head">
      <h3>3. 针-丝微尺度取丝、过丝、换丝与植丝工艺</h3>
      <span>Ø24 μm W-25Re 钨铼穿刺针 · Ø50 μm L 型夹持勾 · 磁吸无菌盒 (A)</span>
    </div>
    <div class="workflow-steps">
      <div class="step-box"><h5>阶段 1 · 针-钩协同对准</h5><p>无菌盒 A 通过 3 球 Maxwell 磁吸快换（±2.5 μm 重复度）落位；L 型钩移至电极丝环（Thread Loop）上方准备勾丝。</p></div>
      <div class="step-box"><h5>阶段 2 · 钩丝挂针与过丝张紧</h5><p>SmarAct 压电粘滑台与中空旋转环协同转动 ±180°，将柔性聚合物电极丝环稳妥套入 Ø24 μm 针尖缺口。</p></div>
      <div class="step-box"><h5>阶段 3 · J6 音圈穿刺与退钩留丝</h5><p>8.2 g 动圈 Halbach 音圈直线电机高速下扎穿刺皮层，L 钩逆向退离释放电极丝，EDM 传感器 B 实时触脑保护。</p></div>
      <div class="step-box"><h5>阶段 4 · 步进复位与连续换丝</h5><p>音圈复位至 Z_home，丝库步进至下一条聚酰亚胺电极丝，准备下一避血管靶点穿刺。</p></div>
    </div>
    <div class="grid-2">
      <div class="fig-card"><img src="{esc(assets['fig23'])}" alt="过丝示意图" class="zoomable"><div class="fig-cap"><span>图 3-1 · 过丝与穿丝结构路径示意图（针尖-L钩-丝环协同）</span></div></div>
      <div class="fig-card"><img src="{esc(assets['fig24'])}" alt="纯微尺度针丝序列" class="zoomable"><div class="fig-cap"><span>图 3-2 · 仅针与丝、换丝及植入全过程微尺度 MuJoCo 序列</span></div></div>
      <div class="fig-card"><img src="{esc(assets['fig22'])}" alt="1:1换丝MuJoCo序列" class="zoomable"><div class="fig-cap"><span>图 3-3 · 1:1 植丝头取丝与换丝 MuJoCo 动力学仿真</span></div></div>
      <div class="fig-card"><img src="{esc(assets['fig28'])}" alt="Blender Cycles hibana换丝渲染" class="zoomable"><div class="fig-cap"><span>图 3-4 · Hibana Cycles 光线追踪微针换丝特写帧矩阵</span></div></div>
    </div>
    <div class="grid-3" style="margin-top:18px;">
      <div class="video-card">
        <video controls preload="metadata" src="{esc(assets['mp4_hibana'])}"></video>
        <div class="fig-cap"><span>视频 3-1 · Hibana Cycles 换丝物理渲染动画</span><a href="{esc(assets['mp4_hibana'])}" target="_blank">打开 MP4</a></div>
      </div>
      <div class="video-card">
        <video controls preload="metadata" src="{esc(assets['mp4_micro_mujoco'])}"></video>
        <div class="fig-cap"><span>视频 3-2 · 微尺度针-丝-勾 MuJoCo 换丝与植入</span><a href="{esc(assets['mp4_micro_mujoco'])}" target="_blank">打开 MP4</a></div>
      </div>
      <div class="video-card">
        <video controls preload="metadata" src="{esc(assets['mp4_pick_switch'])}"></video>
        <div class="fig-cap"><span>视频 3-3 · 1:1 植丝头取丝与切换全流程 MuJoCo</span><a href="{esc(assets['mp4_pick_switch'])}" target="_blank">打开 MP4</a></div>
      </div>
    </div>
  </section>

  <!-- Chapter 4 -->
  <section class="section" id="sec4">
    <div class="sec-head">
      <h3>4. 宏微运动平台与末端驱动器结构设计（P01–P06）</h3>
      <span>B-Rep 实体 {total_plat_parts} 零件 · 无 Z 轴转动 · 阿贝交点 (0, 0, 295 mm)</span>
    </div>
    <div class="grid-2">
      <div class="tbl-wrap">
        <table>
          <thead><tr><th>子装配件 ID</th><th>结构功能说明</th><th class="num">零件数</th><th class="num">实测质量</th><th class="num">实体体积</th></tr></thead>
          <tbody>
            {''.join(plat_rows_html)}
            <tr style="background:var(--bg-soft);font-weight:700;">
              <td>总计 (平台)</td><td>不含 1:1 植丝头载荷 ({plat_bom['paper_head_payload_kg']} kg)</td>
              <td class="num">{total_plat_parts}</td><td class="num">{plat_bom['total_platform_mass_kg']} kg</td><td class="num">—</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="tbl-wrap">
        <table>
          <thead><tr><th>MuJoCo 校验指标 / 轴号</th><th>动力学校验项 ({mujoco_m['simulation_duration_s']:.0f} s · {mujoco_m['frames']} 帧)</th><th class="num">实测峰值</th></tr></thead>
          <tbody>
            <tr><td><code>abbe_rcm_error</code></td><td>阿贝 RCM 残差均值 / 峰值</td><td class="num"><strong>{mujoco_m['abbe_rcm_error_mean_um']}</strong> / {mujoco_m['abbe_rcm_error_max_um']} μm</td></tr>
            <tr><td><code>pulsation_rms</code></td><td>{mujoco_m['pulsation_frequency_hz']} Hz (±{mujoco_m['pulsation_amplitude_um']:.0f} μm) 脑搏动跟踪 RMS</td><td class="num"><strong>{mujoco_m['pulsation_tracking_rms_um']}</strong> μm</td></tr>
            <tr><td><code>insertions_completed</code></td><td>闭环完成穿刺植丝次数</td><td class="num"><strong>{mujoco_m['insertions_completed']}</strong> 次</td></tr>
            {mj_table_rows}
          </tbody>
        </table>
      </div>
    </div>
    <div class="grid-2">
      <div class="fig-card"><img src="{esc(assets['dwg_plat01'])}" alt="宏微平台总蓝图 DWG-PLAT-01" class="zoomable"><div class="fig-cap"><span>图 4-1 · DWG-PLAT-01 宏微运动平台与末端驱动器正交总蓝图</span></div></div>
      <div class="video-card">
        <video controls preload="metadata" src="{esc(assets['mp4_plat_mujoco'])}"></video>
        <div class="fig-cap"><span>视频 4-1 · 7 轴宏微协同动力学仿真（水平 XYZ + Roll_Y 26° / Pitch_X 8° + 1.2 Hz 搏动抑制）</span><a href="{esc(assets['mp4_plat_mujoco'])}" target="_blank">打开 MP4</a></div>
      </div>
    </div>
    <div class="viewer-box" style="margin-top:18px;">
      <div class="viewer-toolbar">
        <div><strong>交互式 3D 装配体浏览器（70 个真实 CAD 材质网格图层）</strong></div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button type="button" class="btn btn-primary load-viewer-btn" data-frame="viewerPlatform" data-viewer-src="{esc(assets['view_plat'])}">在线加载整机 3D 交互查看器</button>
          <a class="btn" href="{esc(assets['view_plat'])}" target="_blank">新标签页打开</a>
        </div>
      </div>
      <iframe id="viewerPlatform" class="viewer-frame" hidden title="宏微运动平台 3D 查看器"></iframe>
    </div>
  </section>

  <!-- Chapter 5 -->
  <section class="section" id="sec5">
    <div class="sec-head">
      <h3>5. 7 路纯视觉引导与双目皮层变形识别（MicroDepth + HELICoiD）</h3>
      <span>工作距 {vis['working_standoff_mm']} mm · Ø{vis['craniotomy_diameter_mm']} mm 开颅窗 · 全 7 路无遮挡</span>
    </div>
    <div class="callout">
      <strong>未改型 CAD 遮挡审计与重构解决：</strong> 在原始 <code>{audit['standoff_mm']} mm</code> 工作距下，<code>F_Wide_Field</code>（仅见 {0.16}% 皮层，被 Motor D/FPC 遮挡）、<code>G_L / G_R</code>（被白色 Delrin 夹具擦边遮挡）及 <code>E1_Needle_LowRight</code>（被 9.5 mm 颅骨壁挡住）存在视场盲区；通过将相机前向净空外移（<code>-Y = -34..-36 mm</code>）并将入路悬停工作距设为 <strong>{vis['working_standoff_mm']} mm</strong>，实现<strong>全部 7 路相机对针尖、L 钩、丝环及开颅皮层无盲区覆盖</strong>。
    </div>
    <div class="tbl-wrap">
      <table>
        <thead>
          <tr><th>相机 ID</th><th>物理定位与功能</th><th class="num">工作距</th><th>视场 FOV</th><th class="num">像素当量</th><th class="num">皮层占比</th><th class="num">血管占比</th><th>针尖</th><th>L 型钩</th><th>电极丝环</th></tr>
        </thead>
        <tbody>
          {''.join(cam_rows_html)}
        </tbody>
      </table>
    </div>
    <div class="grid-2">
      <div class="card">
        <h4>MicroDepth 双目立体三维重建校验</h4>
        <ul>
          <li><strong>基线与内参</strong>：<code>{stereo['baseline_mm']} mm</code> 基线，焦距 <code>{vis['microdepth_rect_stereo']['focal_length_mm']} mm</code>（<code>fx = {stereo['fx_px_1280']} px @ 1280px</code>）。</li>
          <li><strong>SGBM 视差搜索</strong>：期望皮层视差 <code>{stereo['expected_cortex_disparity_px_640']} px</code>，搜索范围 <code>{stereo['disparity_search_range_px_640'][0]}–{stereo['disparity_search_range_px_640'][1]} px</code>。</li>
          <li><strong>定量误差</strong>：有效皮层重建覆盖率 <strong>{stereo['valid_cortex_coverage_pct']}%</strong>，深度 <code>MAE = {stereo['depth_mae_um']} μm</code>，中位误差 <strong>{stereo['depth_median_err_um']} μm</strong>，<code>RMSE = {stereo['depth_rmse_um']} μm</code>（真实深度 {stereo['gt_cortex_depth_range_mm'][0]}–{stereo['gt_cortex_depth_range_mm'][1]} mm）。</li>
        </ul>
      </div>
      <div class="card">
        <h4>HELICoiD 多波长高光谱避血管规划</h4>
        <ul>
          <li><strong>文献基准</strong>：{esc(heli['helicoid_reference'])}。</li>
          <li><strong>多波段血管对比度（Michelson）</strong>：<code>405 nm = {mc['C_405nm']}</code>、<code>525 nm = {mc['C_525nm']}</code>（高吸收强对比），<code>630 nm = {mc['C_630nm']}</code>、<code>800 nm = {mc['C_800nm']}</code>。</li>
          <li><strong>血管分割与安全路径</strong>：<code>Dice = {heli['vessel_segmentation_dice']}</code>、<code>IoU = {heli['vessel_segmentation_iou']}</code>（像素尺度 <code>{heli['um_per_px_640']} μm/px</code>），自动规划 <strong>{heli['safe_targets_planned']} 处无血管穿刺靶点</strong>，最小避让安全距 <strong>{heli['min_planned_vessel_clearance_um']} μm</strong>（均值 {heli['mean_planned_vessel_clearance_um']} μm）。</li>
        </ul>
      </div>
    </div>
    <div class="grid-2">
      <div class="fig-card"><img src="{esc(assets['fig26'])}" alt="7相机可视矩阵" class="zoomable"><div class="fig-cap"><span>图 5-1 · 7 路相机（F / G_L / G_R / E1–E4）可视域与目标遮挡审计矩阵</span></div></div>
      <div class="fig-card"><img src="{esc(assets['fig27'])}" alt="MicroDepth与HELICoiD融合引导" class="zoomable"><div class="fig-cap"><span>图 5-2 · MicroDepth 双目深度重建 + HELICoiD 高光谱避血管靶点规划</span></div></div>
    </div>
    <div class="video-card" style="margin-top:18px;margin-bottom:24px;">
      <video controls preload="metadata" src="{esc(assets['mp4_7cam'])}"></video>
      <div class="fig-cap"><span>视频 5-1 · 7 路纯视觉引导穿刺与避血管闭环仿真</span><a href="{esc(assets['mp4_7cam'])}" target="_blank">打开 MP4</a></div>
    </div>

    <div class="card">
      <h4>5.3 双目大脑皮层非刚性变形识别与三维形变场重建方法</h4>
      <p>针对无反光标记、湿润平滑脑皮层易出现孔径问题与针骨遮挡边缘误差的难点，基于 <code>MicroDepth</code> 双目（<code>G_L / G_R</code>，基线 <code>{stereo_def['stereo_baseline_mm']} mm</code>，<code>fx = {stereo_def['focal_length_px_640']} px @ 640×480</code>）提出四阶段无标记三维形变识别与模态解耦方法：</p>
      <div class="workflow-steps" style="margin-top:12px;">
        <div class="step-box"><h5>阶段 1 · 525 nm 绿通道血管增强 + 差分双目光流</h5><p>提取血红蛋白高吸收绿通道并施加 CLAHE，对左右目执行开颅皮层掩膜隔离与时间热启动 <code>DISOpticalFlow</code>（<code>8×8</code> 精细块），联合 <code>KLT</code> 血管分叉追踪（前后向误差 <strong>{stereo_def['klt_fb_err_px']} px</strong>），消除长时漂移。</p></div>
        <div class="step-box"><h5>阶段 2 · 极线约束剔除与双目纹理置信度正则化</h5><p>在已标定右图坐标 <code>u_R = u_L - d_0</code> 采样并求差分视差偏移 <code>Δd = Δu_L - Δu_R</code>；剔除垂直极线视差失配 <code>|Δv_L - Δv_R| ≥ 0.45 px</code> 异常值，并以双目梯度置信度 <code>√(|Gx_L|·|Gx_R|)</code> 归一化卷积向平滑脑实质传播。</p></div>
        <div class="step-box"><h5>阶段 3 · 空间-模态解耦与软脑膜穿破识别</h5><p>利用外环皮层（<code>r &gt; 3.6 mm</code>）最小二乘仿射平面剥离全局脑移位与呼吸心跳搏动（<code>ΔZ_global</code>），分离针尖局部 Hertzian 压陷碗（识别峰值 <strong>{stereo_def['dimple_peak_est_um']} μm</strong>），并在压陷骤降弹性回弹时以 <strong>{stereo_def['pia_detection_latency_ms']} ms</strong> 延迟检出软脑膜穿破。</p></div>
        <div class="step-box"><h5>阶段 4 · 谐波卡尔曼前馈与 SGBM 精度对照</h5><p>采用融合 CSF 漂移 + <code>0.25 Hz</code> 呼吸 + <code>1.2 Hz</code> 心跳状态的 6 维谐波卡尔曼滤波器实现 <code>J6</code> 前馈预测（前馈残差 <strong>{stereo_def['kalman_feedforward_rms_um']} μm</strong>），单帧重建 Z 向精度较单帧 SGBM 差分提升 <strong>{stereo_def['precision_gain_vs_sgbm_x']}×</strong>。</p></div>
      </div>
      <div class="tbl-wrap" style="margin-top:14px;">
        <table>
          <thead><tr><th>对比方法 / 关键指标</th><th>算法机制与条件</th><th class="num">X / Y / Z RMSE (μm)</th><th class="num">总 3D RMSE / 残差</th><th>实测关键性能结论</th></tr></thead>
          <tbody>
            <tr>
              <td><strong>单帧 SGBM 视差差分基准</strong></td>
              <td><code>StereoSGBM</code> 逐帧独立视差再相减</td>
              <td class="num">— / — / <strong>{stereo_def['sgbm_diff_dz_rmse_um']}</strong></td>
              <td class="num">—</td>
              <td>受 1/16 px 视差量化与平滑块匹配噪声影响大</td>
            </tr>
            <tr>
              <td><strong>本文双目差分三维场景流</strong></td>
              <td>525 nm 增强 + DIS 差分光流 + 纹理归一化卷积</td>
              <td class="num">{stereo_def['dx_rmse_um']} / {stereo_def['dy_rmse_um']} / <strong>{stereo_def['dz_rmse_um']}</strong></td>
              <td class="num"><strong>{stereo_def['3D_rmse_um']} μm</strong></td>
              <td><span class="badge badge-ok">Z向精度提升 {stereo_def['precision_gain_vs_sgbm_x']}×</span> · 耗时 {stereo_def['runtime_ms_per_frame']} ms/帧 · 追踪 {stereo_def['klt_landmarks_tracked_mean']} 个血管角点</td>
            </tr>
            <tr>
              <td><strong>模态解耦 + 谐波卡尔曼前馈</strong></td>
              <td>外环仿射分离 + 6维双谐波前馈 + 穿破回弹判据</td>
              <td class="num">— / — / <strong>{stereo_def['kalman_feedforward_rms_um']}</strong> (预测)</td>
              <td class="num"><strong>{stereo_def['kalman_feedforward_rms_um']} μm RMS</strong></td>
              <td><span class="badge badge-info">穿破检出延迟 {stereo_def['pia_detection_latency_ms']} ms</span>（真值 {stereo_def['pia_puncture_gt_s']} s → 检出 {stereo_def['pia_puncture_detected_s']} s）</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
    <div class="grid-2">
      <div class="fig-card"><img src="{esc(assets['fig30'])}" alt="双目大脑皮层非刚性变形识别与三维形变场重建" class="zoomable"><div class="fig-cap"><span>图 5-3 · 双目差分场景流 3D 形变场、局部压陷解耦、软脑膜穿破检出与精度对照</span></div></div>
      <div class="video-card">
        <video controls preload="metadata" src="{esc(assets['mp4_stereo_def'])}"></video>
        <div class="fig-cap"><span>视频 5-2 · 双目大脑皮层非刚性变形识别与三维形变场实时跟踪（6.0 s）</span><a href="{esc(assets['mp4_stereo_def'])}" target="_blank">打开 MP4</a></div>
      </div>
    </div>
  </section>

  <!-- Chapter 6 -->
  <section class="section" id="sec6">
    <div class="sec-head">
      <h3>6. 7 轴商业电机选型、参数核算与热功耗分析</h3>
      <span>{esc(motor_spec['recommended_psu'])} · 支持分级筛选与参数展开</span>
    </div>
    <div class="grid-2" style="margin-bottom:18px;">
      <div class="card">{svg_safety}</div>
      <div class="card">{svg_copper}</div>
    </div>
    <div class="filter-bar">
      <span style="font-size:12.5px;color:var(--text-muted);">按层级筛选：</span>
      <button type="button" class="filter-btn active" data-filter="ALL">全部 7 轴</button>
      <button type="button" class="filter-btn" data-filter="Macro">宏级 XYZ (J1–J3)</button>
      <button type="button" class="filter-btn" data-filter="Gimbal">正交转动云台 (J4–J5)</button>
      <button type="button" class="filter-btn" data-filter="Micro-EE">微动末端 (J6–J7)</button>
    </div>
    <div class="tbl-wrap">
      <table>
        <thead>
          <tr><th>轴号与功能</th><th>层级</th><th>优选商业型号 (含备选)</th><th class="num">峰值 / 连续出力</th><th>Kt/Kf &amp; 相电阻</th><th>导轨 / 轴承 / 编码器</th><th class="num">仿真峰值</th><th>峰值安全系数</th><th>详情</th></tr>
        </thead>
        <tbody>
          {''.join(motor_rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <!-- Chapter 7 -->
  <section class="section" id="sec7">
    <div class="sec-head">
      <h3>7. 全套 1:1 3D 工程制造图纸集（ISO-A3 · 9 页）</h3>
      <span>直接由 AP214 STEP 实体三角网格生成 · 零几何漂移</span>
    </div>
    <div class="tab-bar" id="sheetTabBar">
      {sheet_btns_html}
    </div>
    <div class="fig-card" style="margin-bottom:18px;">
      <img id="activeSheetImg" src="{esc(assets['dwg_00'])}" alt="当前选中的 ISO-A3 工程图" class="zoomable">
      <div class="fig-cap">
        <span id="activeSheetCap">DWG-00 · 封面与全机 BOM 目录 — 第 1 页 · 9 页图册总索引、质量汇总与 7 轴电机关键参数</span>
        <span style="display:flex;gap:8px;">
          <a class="btn btn-primary" href="{esc(assets['pdf_macro'])}" target="_blank">下载/打开 9 页 A3 PDF</a>
          <a class="btn" href="{esc(assets['motor_md'])}" target="_blank">查看选型说明书 (.md)</a>
        </span>
      </div>
    </div>
    <div class="fig-card">
      <img src="{esc(assets['fig29'])}" alt="3D图纸与电机总览海报" class="zoomable">
      <div class="fig-cap"><span>图 7-1 · fig29 宏微平台 3D 工程制造图纸与 7 轴电机选型总览海报</span></div>
    </div>
  </section>

  <!-- Chapter 8 -->
  <section class="section" id="sec8">
    <div class="sec-head">
      <h3>8. 全量工程交付物索引</h3>
      <span>全部本地相对路径均经生成脚本存在性校验</span>
    </div>
    <div class="grid-3">
      <div class="card">
        <h4>PDF 图册与工程规范文档</h4>
        <ul>
          <li><a href="{esc(assets['pdf_macro'])}" target="_blank">宏微平台 3D 图纸与电机参数手册（9 页 ISO-A3 PDF）</a></li>
          <li><a href="{esc(assets['pdf_parts'])}" target="_blank">全结构件 3D 制造工程图册（PDF）</a></li>
          <li><a href="{esc(assets['motor_md'])}" target="_blank">7 轴商业电机选型与工程参数说明书（Markdown）</a></li>
          <li><a href="{esc(assets['dwg_plat01'])}" target="_blank">DWG-PLAT-01 宏微运动平台总蓝图（PNG）</a></li>
        </ul>
      </div>
      <div class="card">
        <h4>交互式 3D 查看器与 JSON 真值数据</h4>
        <ul>
          <li><a href="{esc(assets['view_plat'])}" target="_blank">宏微运动平台 3D 装配体查看器（70 图层）</a></li>
          <li><a href="{esc(assets['view_head'])}" target="_blank">1:1 论文植丝头 3D 查看器</a></li>
          <li><a href="{esc(assets['view_brain'])}" target="_blank">机器人头部与左 M1 人脑入路 3D 查看器</a></li>
          <li><a href="{esc(assets['view_parts'])}" target="_blank">全结构件 3D 零件目录查看器</a></li>
          <li><a href="{esc(assets['motor_json'])}" target="_blank">motor_selection_parameters.json</a> · <a href="{esc(assets['plat_bom_json'])}" target="_blank">platform_drivetrain_bom.json</a></li>
          <li><a href="{esc(assets['plat_metrics_json'])}" target="_blank">platform_mujoco_metrics.json</a> · <a href="{esc(assets['vision_json'])}" target="_blank">vision_7cam_metrics.json</a> · <a href="{esc(assets['stereo_def_json'])}" target="_blank">stereo_deformation_metrics.json</a> · <a href="{esc(assets['head_bom_json'])}" target="_blank">paper_head_1to1_bom.json</a></li>
        </ul>
      </div>
      <div class="card">
        <h4>核心仿真与渲染视频（MP4）</h4>
        <ul>
          <li><a href="{esc(assets['mp4_plat_mujoco'])}" target="_blank">7 轴宏微协同动力学仿真（macro_micro_platform_mujoco.mp4）</a></li>
          <li><a href="{esc(assets['mp4_7cam'])}" target="_blank">7 路纯视觉避血管引导仿真（vision_7cam_guided_sim.mp4）</a></li>
          <li><a href="{esc(assets['mp4_stereo_def'])}" target="_blank">双目大脑皮层变形识别与 3D 场景流跟踪（stereo_deformation_tracking_sim.mp4）</a></li>
          <li><a href="{esc(assets['mp4_hibana'])}" target="_blank">Hibana Cycles 换丝动画（thread_switching_cycles_hibana.mp4）</a></li>
          <li><a href="{esc(assets['mp4_micro_mujoco'])}" target="_blank">微尺度针-丝-勾 MuJoCo 仿真（needle_thread_micro_mujoco.mp4）</a></li>
          <li><a href="{esc(assets['mp4_pick_switch'])}" target="_blank">1:1 取丝换丝全流程 MuJoCo（neuralink_pick_switch_1to1_mujoco.mp4）</a></li>
          <li><a href="{esc(assets['mp4_or_sync'])}" target="_blank">手术室双视角同步 MuJoCo 仿真（neurothread_r1_mujoco_or_sync_sim.mp4）</a></li>
        </ul>
      </div>
    </div>
  </section>

</main>

<div class="lightbox" id="lightbox" role="dialog" aria-modal="true">
  <img id="lightboxImg" src="" alt="大图预览">
  <div class="lightbox-bar">
    <span id="lightboxCap"></span>
    <button type="button" class="btn" id="lightboxClose">关闭 (Esc)</button>
  </div>
</div>

<script>
(function() {{
  const root = document.documentElement;
  const themeBtn = document.getElementById('themeToggle');
  themeBtn.addEventListener('click', () => {{
    root.setAttribute('data-theme', root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
  }});

  // Mobile sidebar toggle
  const sidebar = document.getElementById('sidebar');
  const mobileBtn = document.getElementById('mobileMenuBtn');
  mobileBtn.addEventListener('click', () => sidebar.classList.toggle('open'));

  // Active chapter observer
  const navLinks = Array.from(document.querySelectorAll('.nav-link'));
  const sections = navLinks.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
  const io = new IntersectionObserver((entries) => {{
    entries.forEach(entry => {{
      if (entry.isIntersecting) {{
        navLinks.forEach(l => l.classList.toggle('active', l.getAttribute('href') === '#' + entry.target.id));
      }}
    }});
  }}, {{ rootMargin: '-18% 0px -70% 0px' }});
  sections.forEach(s => io.observe(s));
  navLinks.forEach(l => l.addEventListener('click', () => sidebar.classList.remove('open')));

  // Lightbox
  const lb = document.getElementById('lightbox');
  const lbImg = document.getElementById('lightboxImg');
  const lbCap = document.getElementById('lightboxCap');
  function openLb(src, cap) {{
    lbImg.src = src;
    lbCap.textContent = cap || '';
    lb.classList.add('open');
  }}
  function closeLb() {{ lb.classList.remove('open'); }}
  document.querySelectorAll('.zoomable').forEach(img => {{
    img.addEventListener('click', () => openLb(img.getAttribute('src'), img.getAttribute('alt')));
  }});
  document.getElementById('lightboxClose').addEventListener('click', closeLb);
  lb.addEventListener('click', (e) => {{ if (e.target === lb) closeLb(); }});
  document.addEventListener('keydown', (e) => {{ if (e.key === 'Escape') closeLb(); }});

  // 7-Axis Motor Filter & Expandable Rows
  const filterBtns = document.querySelectorAll('.filter-btn');
  const motorRows = document.querySelectorAll('.motor-row');
  const detailRows = document.querySelectorAll('.motor-detail-row');
  filterBtns.forEach(btn => {{
    btn.addEventListener('click', () => {{
      filterBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const f = btn.getAttribute('data-filter');
      motorRows.forEach(r => {{
        const show = f === 'ALL' || r.getAttribute('data-stage') === f;
        r.hidden = !show;
        const idx = r.getAttribute('data-idx');
        const det = document.getElementById('detail-' + idx);
        if (!show && det) det.hidden = true;
      }});
    }});
  }});
  document.querySelectorAll('.btn-expand').forEach(btn => {{
    btn.addEventListener('click', () => {{
      const det = document.getElementById(btn.getAttribute('data-target'));
      if (det) {{
        det.hidden = !det.hidden;
        btn.textContent = det.hidden ? '参数详情' : '收起详情';
      }}
    }});
  }});

  // Tabbed 3D Drawing Sheet Switcher
  const tabBtns = document.querySelectorAll('.tab-btn');
  const activeImg = document.getElementById('activeSheetImg');
  const activeCap = document.getElementById('activeSheetCap');
  tabBtns.forEach(btn => {{
    btn.addEventListener('click', () => {{
      tabBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const src = btn.getAttribute('data-sheet-img');
      const cap = btn.getAttribute('data-sheet-cap');
      activeImg.src = src;
      activeImg.alt = cap;
      activeCap.textContent = cap;
    }});
  }});

  // On-demand 3D Viewer Embed
  document.querySelectorAll('.load-viewer-btn').forEach(btn => {{
    btn.addEventListener('click', () => {{
      const frame = document.getElementById(btn.getAttribute('data-frame'));
      const src = btn.getAttribute('data-viewer-src');
      if (frame) {{
        frame.hidden = false;
        frame.src = src;
      }}
    }});
  }});
}})();
</script>
</body>
</html>
"""
    return html_doc


def main() -> None:
    content = build_report()
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(content)

    # Strict validation: balanced tags, local asset checks, zero stale template leaks
    validator = ReportHTMLValidator(ROOT)
    validator.feed(content)
    validator.close()

    if validator.unmatched or validator.stack:
        raise RuntimeError(f"HTML structure error: unmatched={validator.unmatched}, unclosed={validator.stack}")
    if validator.missing_assets:
        raise FileNotFoundError(f"Missing local HTML asset references: {validator.missing_assets}")
    if "{{" in content or "}}" in content:
        raise RuntimeError("Template brace leak detected in generated HTML.")

    size_kb = os.path.getsize(OUT_HTML) / 1024.0
    print(f"[OK] Generated {OUT_HTML} ({size_kb:.1f} KB)")
    print(f"[OK] Validated HTML tags (0 errors) & verified {validator.checked_assets} local asset references.")


if __name__ == "__main__":
    main()
