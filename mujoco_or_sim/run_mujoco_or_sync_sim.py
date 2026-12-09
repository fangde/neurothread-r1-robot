"""NeuroThread-R1 Synchronized 4-Quadrant Neurosurgical OR Simulation (MuJoCo 4.0).

Renders a 1920x1080 @ 30 fps frame-locked multi-view surgical simulation:
  - Top-Left  (940x484): Live Bird's-Eye OR Layout (cam_topdown_or) + zone callouts
  - Top-Right (940x484): Live 3/4 OR Clinical Perspective (cam_persp_wide)
  - Bot-Left  (940x484): Live Head-of-Bed Macro (cam_head_macro) w/ Mayfield & RCM
  - Bot-Right (940x484): Live Synchronized Engineering Oscilloscope (Cart Pose,
                         Floor Brake Normal Force, J4/J5/J6 RCM Kinematics, Clearance)

Features Remote Center of Motion (RCM) Yaw/Pitch compensation on J1 X / J2 Y / J3 Z
so the W-25Re micro-needle pivots cleanly inside the Ø22 mm cortical window.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from typing import Dict, List, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SIM_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/mujoco_or_sim"
XML_PATH = os.path.join(SIM_DIR, "neurothread_r1_or_layout.xml")
METRICS_PATH = os.path.join(SIM_DIR, "mujoco_or_sync_metrics.json")
VIDEO_PATH = os.path.join(SIM_DIR, "neurothread_r1_mujoco_or_sync_sim.mp4")
SNAPSHOT_PATH = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/outputs/fig17_mujoco_or_sync_snapshot.png"
FFMPEG = "/Users/fangdeliu/miniconda3/bin/ffmpeg"
FONT_CN = "/System/Library/Fonts/STHeiti Medium.ttc"


def quintic(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def lerp_quintic(a: float, b: float, t: float, t0: float, t1: float) -> float:
    if t <= t0:
        return a
    if t >= t1:
        return b
    return a + (b - a) * quintic((t - t0) / (t1 - t0))


def build_sync_targets(t: float, docked_err_xy: Tuple[float, float] = (0.0, 0.0)) -> Dict[str, object]:
    """Compute Phase 1-4 actuator targets with RCM pivot compensation."""
    # Phase 1: Wheel-in (-2.35, +0.55, -0.24) -> (-1.58, 0.0, 0.0)
    cx = lerp_quintic(-2.35, -1.58, t, 0.2, 3.8)
    cy = lerp_quintic(0.55, 0.0, t, 0.2, 3.8)
    cyaw = lerp_quintic(-0.24, 0.0, t, 0.2, 3.6)

    u_drive = quintic((t - 0.2) / 3.6) if t > 0.2 else 0.0
    wheel_ang = u_drive * (0.95 / 0.055)

    # Phase 2: Floor brake lock (-0.0725 m lifts ~2 mm off casters -> full normal load) + Mayfield dock (+0.022 m)
    jack = lerp_quintic(0.0, -0.0725, t, 4.0, 4.9)
    dock = lerp_quintic(0.0, 0.022, t, 4.7, 5.7)
    locked = t >= 4.9

    # Phase 3: Telescopic boom descent + cortical normal orientation
    macro_z = lerp_quintic(0.05, -0.200, t, 5.8, 8.0)

    tx, ty, tz_base = 0.0, 0.0, 0.0
    j4yaw = lerp_quintic(0.0, 0.45, t, 6.4, 8.3)
    j5pitch = lerp_quintic(0.0, 0.22, t, 6.6, 8.4)
    j6n = 0.0
    target_idx = 0

    # Phase 4: 4 precision cortical targets inside Ø22 mm craniotomy
    targets = [
        (8.5, 9.85, 0.004, -0.004, -0.014, 0.45, 0.22),
        (9.85, 11.2, -0.005, 0.003, -0.014, 0.95, -0.18),
        (11.2, 12.6, 0.005, 0.005, -0.014, -0.55, 0.20),
        (12.6, 14.0, -0.004, -0.005, -0.014, -1.10, -0.16),
    ]
    if t >= 8.5:
        for idx, (t0, t1, t_x, t_y, t_z, t_yaw, t_pitch) in enumerate(targets, start=1):
            if t0 <= t <= t1:
                target_idx = idx
                u = (t - t0) / (t1 - t0)
                if idx == 1:
                    prev_x, prev_y, prev_yaw, prev_pitch = 0.0, 0.0, 0.45, 0.22
                else:
                    _, _, prev_x, prev_y, _, prev_yaw, prev_pitch = targets[idx - 2]

                if u < 0.30:
                    tx = lerp_quintic(prev_x, t_x, u, 0.0, 0.30)
                    ty = lerp_quintic(prev_y, t_y, u, 0.0, 0.30)
                    tz_base = lerp_quintic(0.0, t_z, u, 0.0, 0.30)
                    j4yaw = lerp_quintic(prev_yaw, t_yaw, u, 0.0, 0.30)
                    j5pitch = lerp_quintic(prev_pitch, t_pitch, u, 0.0, 0.30)
                    j6n = 0.0
                elif u < 0.55:
                    tx, ty, tz_base = t_x, t_y, t_z
                    j4yaw, j5pitch = t_yaw, t_pitch
                    j6n = lerp_quintic(0.0, 0.012, u, 0.30, 0.55)
                elif u < 0.72:
                    tx, ty, tz_base = t_x, t_y, t_z
                    j4yaw, j5pitch = t_yaw, t_pitch
                    j6n = 0.012
                else:
                    tx, ty, tz_base = t_x, t_y, t_z
                    j4yaw, j5pitch = t_yaw, t_pitch
                    j6n = lerp_quintic(0.012, 0.0, u, 0.72, 1.0)
                break

    # RCM pivot compensation: keep needle tip anchored inside Ø22 mm window as Yaw/Pitch tilt
    rcm_blend = quintic((t - 6.0) / 1.8) if t > 6.0 else 0.0
    l_tip = 0.142 + j6n
    dx_tilt = -l_tip * math.sin(j5pitch) * math.cos(j4yaw)
    dy_tilt = -l_tip * math.sin(j5pitch) * math.sin(j4yaw)
    dz_tilt = l_tip * (1.0 - math.cos(j5pitch))

    base_err_x, base_err_y = docked_err_xy
    j1x = float(np.clip(rcm_blend * (tx - dx_tilt - base_err_x), -0.058, 0.058))
    j2y = float(np.clip(rcm_blend * (ty - dy_tilt - base_err_y), -0.058, 0.058))
    j3z = float(np.clip(tz_base + rcm_blend * dz_tilt, -0.058, 0.058))

    if t < 4.0:
        phase_id = 0
        phase_cn = "阶段 1 · 移动机器人由待机区推入床头"
    elif t < 5.8:
        phase_id = 1
        phase_cn = "阶段 2 · 落地支腿液压抱闸 + Mayfield 刚性对接"
    elif t < 8.5:
        phase_id = 2
        phase_cn = "阶段 3 · 悬臂下降对准骨窗 + RCM 脑回法向对齐"
    else:
        phase_id = 3
        phase_cn = f"阶段 4 · Ø22 mm 骨窗 RCM 四靶点植丝 (#{target_idx}/4)"

    return {
        "cart_x": cx, "cart_y": cy, "cart_yaw": cyaw,
        "wheel": wheel_ang, "jack": jack, "dock": dock,
        "macro_z": macro_z,
        "j1_x": j1x, "j2_y": j2y, "j3_z": j3z,
        "j4_yaw": j4yaw, "j5_pitch": j5pitch, "j6_needle": j6n,
        "locked": locked, "phase_id": phase_id, "phase_cn": phase_cn,
    }


def _body_subtree_colliding_geoms(m: mujoco.MjModel, body_name: str, exclude_substrings: Tuple[str, ...] = ()) -> List[int]:
    root_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
    bodies = {root_id}
    changed = True
    while changed:
        changed = False
        for bid in range(m.nbody):
            if m.body_parentid[bid] in bodies and bid not in bodies:
                bodies.add(bid)
                changed = True
    geoms = []
    for gid in range(m.ngeom):
        if m.geom_bodyid[gid] in bodies:
            if m.geom_contype[gid] == 0 and m.geom_conaffinity[gid] == 0:
                continue
            gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if any(ex in gname for ex in exclude_substrings):
                continue
            geoms.append(gid)
    return geoms


def min_body_distance(m: mujoco.MjModel, d: mujoco.MjData, geoms_a: List[int], geoms_b: List[int]) -> float:
    best = 1e6
    f6 = np.zeros(6, dtype=np.float64)
    for ga in geoms_a:
        for gb in geoms_b:
            dist = mujoco.mj_geomDistance(m, d, ga, gb, 5.0, f6)
            if dist < best:
                best = dist
    return float(best)


def jack_normal_load_n(m: mujoco.MjModel, d: mujoco.MjData, jack_gids: set, floor_gid: int) -> float:
    total_fn = 0.0
    f6 = np.zeros(6, dtype=np.float64)
    for c in range(d.ncon):
        con = d.contact[c]
        if (con.geom1 == floor_gid and con.geom2 in jack_gids) or (con.geom2 == floor_gid and con.geom1 in jack_gids):
            mujoco.mj_contactForce(m, d, c, f6)
            total_fn += abs(float(f6[0]))
    return total_fn


def draw_scope_quadrant(
    w: int,
    h: int,
    hist: Dict[str, List[float]],
    frame_idx: int,
    t_total: float,
    fonts: Tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont],
) -> Image.Image:
    """Draw Bottom-Right 940x484 real-time synchronized telemetry oscilloscope."""
    f_hdr, f_sub, f_sm = fonts
    im = Image.new("RGB", (w, h), (15, 23, 42))
    dr = ImageDraw.Draw(im, "RGBA")

    dr.text((16, 10), "4. 实时同步多物理遥测示波器 (Real-Time Physics Scope)", font=f_hdr, fill=(241, 245, 249))
    cur_t = hist["t"][frame_idx]

    # 3 stacked plot regions
    boxes = [
        (68, 46, w - 58, 174),
        (68, 198, w - 58, 326),
        (68, 350, w - 58, 462),
    ]
    t_arr = hist["t"][: frame_idx + 1]

    def x_px(tv: float, bx0: int, bx1: int) -> float:
        return bx0 + (tv / t_total) * (bx1 - bx0)

    def y_px(val: float, vmin: float, vmax: float, by0: int, by1: int) -> float:
        u = max(0.0, min(1.0, (val - vmin) / max(1e-9, vmax - vmin)))
        return by1 - u * (by1 - by0)

    # Helper to draw one axis box with phase markers + playhead cursor
    def prep_box(bx0: int, by0: int, bx1: int, by1: int, title: str) -> None:
        dr.rounded_rectangle([(bx0, by0), (bx1, by1)], radius=6, fill=(22, 32, 52), outline=(51, 65, 85), width=1)
        for pt in (4.0, 5.8, 8.5):
            xp = x_px(pt, bx0, bx1)
            dr.line([(xp, by0 + 2), (xp, by1 - 2)], fill=(71, 85, 105, 160), width=1)
        # Playhead cursor
        xc = x_px(cur_t, bx0, bx1)
        dr.line([(xc, by0), (xc, by1)], fill=(56, 189, 248, 220), width=2)
        dr.text((bx0 + 8, by0 + 3), title, font=f_sm, fill=(203, 213, 225))

    def draw_series(vals: List[float], vmin: float, vmax: float, box: Tuple[int, int, int, int], col: Tuple[int, int, int]) -> None:
        bx0, by0, bx1, by1 = box
        pts = [(x_px(t_arr[k], bx0, bx1), y_px(vals[k], vmin, vmax, by0 + 23, by1 - 7)) for k in range(len(t_arr))]
        if len(pts) >= 2:
            dr.line(pts, fill=col, width=3)
        if pts:
            lx, ly = pts[-1]
            dr.ellipse([(lx - 4, ly - 4), (lx + 4, ly + 4)], fill=col, outline=(255, 255, 255))

    # Subplot 1: Cart X/Y & Floor Brake Normal Force
    b1 = boxes[0]
    prep_box(*b1, "车体推入位姿 X / Y (m) & 液压地脚锁定正压力 (N)")
    draw_series(hist["cart_x"][: frame_idx + 1], -2.5, -1.4, b1, (56, 189, 248))
    draw_series(hist["cart_y"][: frame_idx + 1], -0.1, 0.7, b1, (45, 212, 191))
    draw_series(hist["brake_load_n"][: frame_idx + 1], -50.0, 1900.0, b1, (251, 191, 36))
    dr.text((b1[2] - 285, b1[1] + 3), f"X={hist['cart_x'][frame_idx]:+.2f}m  Y={hist['cart_y'][frame_idx]:+.2f}m  Load={hist['brake_load_n'][frame_idx]:.0f}N", font=f_sm, fill=(251, 191, 36))

    # Subplot 2: J4 Yaw, J5 Pitch, J6 Needle Stroke
    b2 = boxes[1]
    prep_box(*b2, "末端旋转姿态 J4 Yaw (°) · J5 Pitch (°) · J6 穿刺行程 (mm)")
    draw_series(hist["j4_yaw_deg"][: frame_idx + 1], -75.0, 75.0, b2, (96, 165, 250))
    draw_series(hist["j5_pitch_deg"][: frame_idx + 1], -20.0, 20.0, b2, (244, 114, 182))
    draw_series(hist["j6_needle_mm"][: frame_idx + 1], -2.0, 14.0, b2, (52, 211, 153))
    dr.text((b2[2] - 285, b2[1] + 3), f"Yaw={hist['j4_yaw_deg'][frame_idx]:+.1f}°  Pitch={hist['j5_pitch_deg'][frame_idx]:+.1f}°  Zn={hist['j6_needle_mm'][frame_idx]:.1f}mm", font=f_sm, fill=(52, 211, 153))

    # Subplot 3: Min OR Structural Clearance & RCM Tip Lateral Error
    b3 = boxes[2]
    prep_box(*b3, "全室最小防碰净空 (mm) & RCM 针尖横向偏差 (mm)")
    draw_series(hist["min_or_clearance_mm"][: frame_idx + 1], 0.0, 860.0, b3, (167, 139, 250))
    draw_series(hist["tip_lat_err_mm"][: frame_idx + 1], 0.0, 60.0, b3, (248, 113, 113))
    dr.text((b3[2] - 275, b3[1] + 3), f"净空={hist['min_or_clearance_mm'][frame_idx]:.1f}mm  RCM横向={hist['tip_lat_err_mm'][frame_idx]:.1f}mm", font=f_sm, fill=(248, 113, 113))

    dr.text((68, 466), f"0s           Phase1 推入         4.0s  对接  5.8s       Phase3 对准       8.5s        Phase4 RCM 四靶点植丝       {cur_t:4.2f} / 14.0s", font=f_sm, fill=(148, 163, 184))
    return im


def run_sync_simulation() -> None:
    os.makedirs(SIM_DIR, exist_ok=True)
    m = mujoco.MjModel.from_xml_path(XML_PATH)
    d = mujoco.MjData(m)

    act_names = [
        "act_cart_x", "act_cart_y", "act_cart_yaw",
        "act_wheel_fl", "act_wheel_fr", "act_wheel_rl", "act_wheel_rr",
        "act_jack_fl", "act_jack_fr", "act_jack_rl", "act_jack_rr",
        "act_dock_latch", "act_macro_z_lift",
        "act_j1_x", "act_j2_y", "act_j3_z", "act_j4_yaw", "act_j5_pitch", "act_j6_needle",
    ]
    aid = {name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in act_names}

    def set_q(jname: str, val: float) -> None:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
        d.qpos[m.jnt_qposadr[jid]] = val

    def get_q(jname: str) -> float:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
        return float(d.qpos[m.jnt_qposadr[jid]])

    robot_geoms = _body_subtree_colliding_geoms(
        m, "mobile_robot_base", exclude_substrings=("wheel", "jack", "dock_jaw", "w25re_needle", "pincher_wire")
    )
    for ext_name in ("cart_lower_skirt", "cart_mid_column", "cart_top_collar"):
        ext_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, ext_name)
        if ext_gid not in robot_geoms:
            robot_geoms.append(ext_gid)
    table_geoms = _body_subtree_colliding_geoms(m, "or_table", exclude_substrings=("mf_dock",))
    mayo_geoms = _body_subtree_colliding_geoms(m, "mayo_stand")
    anes_geoms = _body_subtree_colliding_geoms(m, "anesthesia_station")
    nav_geoms = _body_subtree_colliding_geoms(m, "nav_console")

    jack_gids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in ("jack_pad_fl", "jack_pad_fr", "jack_pad_rl", "jack_pad_rr")}
    floor_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "or_floor")
    led_gids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in ("cart_status_led", "cart_side_led_L", "cart_side_led_R")]
    tip_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "needle_tip_site")
    cortex_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "cortex_target_site")
    dock_bar_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "mf_dock_bar")
    dock_jaw_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "dock_jaw")

    fps = 30
    total_time = 14.0
    dt = m.opt.timestep
    steps_per_frame = int(round((1.0 / fps) / dt))
    total_frames = int(round(total_time * fps))

    # ------------------------------------------------------------------
    # Pass 1: Fast Physics Pre-Solve (~0.25s) to log exact ground truth
    # ------------------------------------------------------------------
    set_q("cart_x", -2.35)
    set_q("cart_y", 0.55)
    set_q("cart_yaw", -0.24)
    set_q("j_macro_z_lift", 0.05)
    mujoco.mj_forward(m, d)

    hist: Dict[str, List[float]] = {
        "t": [], "cart_x": [], "cart_y": [], "cart_yaw_deg": [],
        "jack_z_mm": [], "brake_load_n": [], "dock_latch_mm": [], "macro_z_mm": [],
        "j4_yaw_deg": [], "j5_pitch_deg": [], "j6_needle_mm": [],
        "min_or_clearance_mm": [], "tip_lat_err_mm": [],
    }
    phase_cns: List[str] = []
    phase_ids: List[int] = []
    locked_flags: List[bool] = []
    docked_err_xy = (0.0, 0.0)
    dock_captured = False

    def apply_ctrl(tgt: Dict[str, object]) -> None:
        d.ctrl[aid["act_cart_x"]] = tgt["cart_x"]
        d.ctrl[aid["act_cart_y"]] = tgt["cart_y"]
        d.ctrl[aid["act_cart_yaw"]] = tgt["cart_yaw"]
        for wn in ("act_wheel_fl", "act_wheel_fr", "act_wheel_rl", "act_wheel_rr"):
            d.ctrl[aid[wn]] = tgt["wheel"]
        for jn in ("act_jack_fl", "act_jack_fr", "act_jack_rl", "act_jack_rr"):
            d.ctrl[aid[jn]] = tgt["jack"]
        d.ctrl[aid["act_dock_latch"]] = tgt["dock"]
        d.ctrl[aid["act_macro_z_lift"]] = tgt["macro_z"]
        d.ctrl[aid["act_j1_x"]] = tgt["j1_x"]
        d.ctrl[aid["act_j2_y"]] = tgt["j2_y"]
        d.ctrl[aid["act_j3_z"]] = tgt["j3_z"]
        d.ctrl[aid["act_j4_yaw"]] = tgt["j4_yaw"]
        d.ctrl[aid["act_j5_pitch"]] = tgt["j5_pitch"]
        d.ctrl[aid["act_j6_needle"]] = tgt["j6_needle"]

    for fidx in range(total_frames + 1):
        t = fidx / fps
        if t >= 5.75 and not dock_captured:
            docked_err_xy = (get_q("cart_x") - (-1.58), get_q("cart_y") - 0.0)
            dock_captured = True
        tgt = build_sync_targets(t, docked_err_xy if dock_captured else (0.0, 0.0))
        apply_ctrl(tgt)
        if fidx > 0:
            for _ in range(steps_per_frame):
                mujoco.mj_step(m, d)
        else:
            mujoco.mj_forward(m, d)

        cx, cy, cyaw = get_q("cart_x"), get_q("cart_y"), get_q("cart_yaw")
        clr = min(
            min_body_distance(m, d, robot_geoms, table_geoms),
            min_body_distance(m, d, robot_geoms, mayo_geoms),
            min_body_distance(m, d, robot_geoms, anes_geoms),
            min_body_distance(m, d, robot_geoms, nav_geoms),
        )
        fn = jack_normal_load_n(m, d, jack_gids, floor_gid)
        tip_rel_mm = (d.site_xpos[tip_sid] - d.site_xpos[cortex_sid]) * 1000.0
        lat_err = float((tip_rel_mm[0] ** 2 + tip_rel_mm[1] ** 2) ** 0.5)

        hist["t"].append(round(t, 4))
        hist["cart_x"].append(round(cx, 5))
        hist["cart_y"].append(round(cy, 5))
        hist["cart_yaw_deg"].append(round(math.degrees(cyaw), 3))
        hist["jack_z_mm"].append(round(get_q("j_jack_fl") * 1000.0, 2))
        hist["brake_load_n"].append(round(fn, 1))
        hist["dock_latch_mm"].append(round(get_q("j_dock_latch") * 1000.0, 2))
        hist["macro_z_mm"].append(round(get_q("j_macro_z_lift") * 1000.0, 2))
        hist["j4_yaw_deg"].append(round(math.degrees(get_q("j4_yaw")), 2))
        hist["j5_pitch_deg"].append(round(math.degrees(get_q("j5_pitch")), 2))
        hist["j6_needle_mm"].append(round(get_q("j6_needle") * 1000.0, 2))
        hist["min_or_clearance_mm"].append(round(clr * 1000.0, 2))
        hist["tip_lat_err_mm"].append(round(lat_err, 2))
        phase_cns.append(str(tgt["phase_cn"]))
        phase_ids.append(int(tgt["phase_id"]))
        locked_flags.append(bool(tgt["locked"]))

    final_dock_gap_mm = float(mujoco.mj_geomDistance(m, d, dock_jaw_gid, dock_bar_gid, 2.0, np.zeros(6)) * 1000.0)

    # ------------------------------------------------------------------
    # Pass 2: Re-run physics in lockstep + Render 3 cameras & pipe to FFmpeg
    # ------------------------------------------------------------------
    mujoco.mj_resetData(m, d)
    set_q("cart_x", -2.35)
    set_q("cart_y", 0.55)
    set_q("cart_yaw", -0.24)
    set_q("j_macro_z_lift", 0.05)
    mujoco.mj_forward(m, d)

    qw, qh = 940, 484
    renderer = mujoco.Renderer(m, height=qh, width=qw)
    try:
        f_title = ImageFont.truetype(FONT_CN, 22)
        f_hdr = ImageFont.truetype(FONT_CN, 17)
        f_sub = ImageFont.truetype(FONT_CN, 15)
        f_sm = ImageFont.truetype(FONT_CN, 13)
    except Exception:
        f_title = f_hdr = f_sub = f_sm = ImageFont.load_default()

    proc = subprocess.Popen(
        [
            FFMPEG, "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
            VIDEO_PATH,
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None

    snap_frame = int(round(9.33 * fps))
    phase_pills = ["P1 推入就位", "P2 抱闸对接", "P3 悬臂对准", "P4 RCM植丝"]

    for fidx in range(total_frames + 1):
        t = fidx / fps
        tgt = build_sync_targets(t, docked_err_xy if t >= 5.75 else (0.0, 0.0))
        led_rgba = np.array([0.08, 0.85, 0.92, 1.0]) if tgt["locked"] else np.array([0.92, 0.62, 0.14, 1.0])
        for lg in led_gids:
            m.geom_rgba[lg] = led_rgba
        apply_ctrl(tgt)
        if fidx > 0:
            for _ in range(steps_per_frame):
                mujoco.mj_step(m, d)
        else:
            mujoco.mj_forward(m, d)

        # Render 3 live OR camera feeds simultaneously
        renderer.update_scene(d, camera="cam_topdown_or")
        im_top = Image.fromarray(renderer.render())
        renderer.update_scene(d, camera="cam_persp_wide")
        im_wide = Image.fromarray(renderer.render())
        renderer.update_scene(d, camera="cam_head_macro")
        im_macro = Image.fromarray(renderer.render())
        im_scope = draw_scope_quadrant(qw, qh, hist, fidx, total_time, (f_hdr, f_sub, f_sm))

        # Subtle viewport header pills inside each 3D camera pane
        for pane_im, lbl in [
            (im_top, "1. 手术室全局俯视布局 (OR Zoning Top-Down)"),
            (im_wide, "2. 手术室 3/4 实时透视 (Patient Supine + Robot Wheel-In)"),
            (im_macro, "3. 头架对接与 Ø22 mm 骨窗 RCM 植丝特写 (Mayfield + 7-Cam)"),
        ]:
            pdr = ImageDraw.Draw(pane_im, "RGBA")
            pdr.rectangle([(0, 0), (qw, 30)], fill=(15, 23, 42, 185))
            pdr.text((12, 6), lbl, font=f_sub, fill=(241, 245, 249, 255))

        # Assemble 1920x1080 composite canvas
        canvas = Image.new("RGB", (1920, 1080), (9, 14, 24))
        cd = ImageDraw.Draw(canvas, "RGBA")

        # Top header bar (0..54 px)
        cd.rectangle([(0, 0), (1920, 54)], fill=(15, 23, 42, 255))
        cd.text((20, 14), f"NeuroThread-R1 神经外科手术室 MuJoCo 四象限同步仿真  |  {phase_cns[fidx]}", font=f_title, fill=(248, 250, 252, 255))
        px = 1230
        pid_cur = phase_ids[fidx]
        for k, plbl in enumerate(phase_pills):
            col_bg = (2, 132, 199, 255) if k == pid_cur else ((21, 128, 61, 200) if k < pid_cur else (30, 41, 59, 255))
            cd.rounded_rectangle([(px, 12), (px + 114, 42)], radius=6, fill=col_bg)
            cd.text((px + 10, 19), plbl, font=f_sm, fill=(255, 255, 255, 255))
            px += 122
        lck = locked_flags[fidx]
        cd.rounded_rectangle([(1735, 11), (1900, 43)], radius=6, fill=(16, 185, 129, 255) if lck else (245, 158, 11, 255))
        cd.text((1752, 18), "LOCKED · DOCKED" if lck else "MOBILE · WHEEL-IN", font=f_sub, fill=(10, 15, 22, 255))

        # Paste 4 quadrants cleanly with 12px gaps
        canvas.paste(im_top, (14, 62))
        canvas.paste(im_wide, (966, 62))
        canvas.paste(im_macro, (14, 554))
        canvas.paste(im_scope, (966, 554))

        # Bottom status bar (1046..1080 px)
        cd.rectangle([(0, 1046), (1920, 1080)], fill=(15, 23, 42, 255))
        foot = (
            f"同步仿真时间 t = {hist['t'][fidx]:5.2f} s / 14.00 s    |    "
            f"车体坐标: X={hist['cart_x'][fidx]:+.3f} m, Y={hist['cart_y'][fidx]:+.3f} m, Yaw={hist['cart_yaw_deg'][fidx]:+.2f}°    |    "
            f"地脚负载: {hist['brake_load_n'][fidx]:6.1f} N    |    "
            f"Yaw={hist['j4_yaw_deg'][fidx]:+.1f}°  Pitch={hist['j5_pitch_deg'][fidx]:+.1f}°  Zn={hist['j6_needle_mm'][fidx]:4.1f} mm    |    "
            f"RCM 针尖横向偏差: {hist['tip_lat_err_mm'][fidx]:5.2f} mm    |    "
            f"全室最小净空: {hist['min_or_clearance_mm'][fidx]:5.1f} mm"
        )
        cd.text((20, 1054), foot, font=f_sub, fill=(203, 213, 225, 255))

        if fidx == snap_frame:
            canvas.save(SNAPSHOT_PATH)

        proc.stdin.write(canvas.tobytes())

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg encoding failed with code {ret}")
    renderer.close()

    # Phase 4 insertion-window RCM lateral error stats
    p4_errors = [hist["tip_lat_err_mm"][i] for i, tv in enumerate(hist["t"]) if 8.8 <= tv <= 13.8 and hist["j6_needle_mm"][i] >= 5.0]
    summary = {
        "mujoco_version": mujoco.__version__,
        "sim_duration_s": total_time,
        "resolution": "1920x1080",
        "fps": fps,
        "total_frames": total_frames + 1,
        "docked_pose_xy_yaw": [hist["cart_x"][-1], hist["cart_y"][-1], round(math.radians(hist["cart_yaw_deg"][-1]), 5)],
        "docking_pos_error_mm": round(float(((hist["cart_x"][-1] - (-1.58)) ** 2 + hist["cart_y"][-1] ** 2) ** 0.5 * 1000.0), 3),
        "dock_jaw_to_mayfield_gap_mm": round(final_dock_gap_mm, 3),
        "max_floor_brake_load_n": round(float(max(hist["brake_load_n"])), 1),
        "min_or_clearance_mm": round(float(min(hist["min_or_clearance_mm"])), 2),
        "rcm_insertion_lat_err_mean_mm": round(float(np.mean(p4_errors)) if p4_errors else 0.0, 2),
        "rcm_insertion_lat_err_max_mm": round(float(np.max(p4_errors)) if p4_errors else 0.0, 2),
        "video_path": VIDEO_PATH,
        "snapshot_path": SNAPSHOT_PATH,
        "trajectory": hist,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "trajectory"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_sync_simulation()
