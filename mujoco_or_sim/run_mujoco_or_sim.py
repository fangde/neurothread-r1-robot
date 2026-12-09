"""NeuroThread-R1 Neurosurgical OR Layout & Mobile Robot Docking Simulation (MuJoCo 4.0).

Simulates the full clinical OR workflow correcting benchtop-only setups:
  Phase 1 (0.0 - 4.0 s): Wheel mobile NeuroThread-R1 cart from staging bay to head-of-bed
  Phase 2 (4.0 - 5.8 s): Extend 4 hydraulic floor-lock brakes & latch rigid Mayfield dock
  Phase 3 (5.8 - 8.5 s): Lower cantilever lift column & align J4 Yaw + J5 Pitch to cortex
  Phase 4 (8.5 - 14.0 s): 4-target X/Y/Z + Yaw/Pitch + J6 VCA micro-needle implantation

Outputs:
  - mujoco_or_metrics.json (docking accuracy, min OR clearances via mj_geomDistance, trajectories)
  - or_view_01_topdown_layout.png (annotated OR functional zoning top-down view)
  - or_view_02_persp_wheelin.png (robot wheeling in from staging bay)
  - or_view_03_persp_docked.png (brakes locked + Mayfield docked + cantilever over cranium)
  - or_view_04_head_macro_insertion.png (close-up of optical head & micro-needle inserting)
  - neurothread_r1_mujoco_or_sim.mp4 (1280x720 @ 30 fps multi-view simulation video w/ HUD)
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from typing import Dict, List, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SIM_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/mujoco_or_sim"
XML_PATH = os.path.join(SIM_DIR, "neurothread_r1_or_layout.xml")
METRICS_PATH = os.path.join(SIM_DIR, "mujoco_or_metrics.json")
VIDEO_PATH = os.path.join(SIM_DIR, "neurothread_r1_mujoco_or_sim.mp4")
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


def build_control_targets(t: float) -> Dict[str, object]:
    """Return joint actuator targets + phase status at simulation time t (0..14 s)."""
    # Phase 1: 0.0 -> 4.0 s: Push wheeled cart from (-2.35, +0.55, yaw=-0.24) to (-1.58, 0.0, yaw=0.0)
    cx = lerp_quintic(-2.35, -1.58, t, 0.2, 3.8)
    cy = lerp_quintic(0.55, 0.0, t, 0.2, 3.8)
    cyaw = lerp_quintic(-0.24, 0.0, t, 0.2, 3.6)

    # Approximate wheel spin matching path arc
    u_drive = quintic((t - 0.2) / 3.6) if t > 0.2 else 0.0
    wheel_ang = u_drive * (0.95 / 0.055)

    # Phase 2: 4.0 -> 5.8 s: Floor-lock jacks extend (-0.069 m -> floor z=0), Mayfield dock latches flush (+0.022 m)
    jack = lerp_quintic(0.0, -0.069, t, 4.0, 4.9)
    dock = lerp_quintic(0.0, 0.022, t, 4.7, 5.7)
    locked = t >= 4.9

    # Phase 3: 5.8 -> 8.5 s: Telescopic lift drops optical head cleanly 20 mm above craniotomy & aligns Yaw/Pitch
    macro_z = lerp_quintic(0.05, -0.200, t, 5.8, 8.0)

    # Default micro-axis poses
    j1x, j2y, j3z = 0.0, 0.0, 0.0
    j4yaw = lerp_quintic(0.0, 0.45, t, 6.4, 8.3)
    j5pitch = lerp_quintic(0.0, 0.22, t, 6.6, 8.4)
    j6n = 0.0

    # Phase 4: 8.5 -> 14.0 s: 4 precision cortical targets avoiding micro-vessels
    targets = [
        (8.5, 9.85, 0.004, -0.004, -0.014, 0.45, 0.22),
        (9.85, 11.2, -0.005, 0.003, -0.014, 0.95, -0.18),
        (11.2, 12.6, 0.005, 0.005, -0.014, -0.55, 0.20),
        (12.6, 14.0, -0.004, -0.005, -0.014, -1.10, -0.16),
    ]
    if t >= 8.5:
        for t0, t1, tx, ty, tz, tyaw, tpitch in targets:
            if t0 <= t <= t1:
                local_u = (t - t0) / (t1 - t0)
                if local_u < 0.30:
                    k = quintic(local_u / 0.30)
                    j1x, j2y, j3z = k * tx, k * ty, lerp_quintic(0.0, tz, local_u, 0.0, 0.30)
                    j4yaw, j5pitch = tyaw, tpitch
                    j6n = 0.0
                elif local_u < 0.55:
                    j1x, j2y, j3z = tx, ty, tz
                    j4yaw, j5pitch = tyaw, tpitch
                    j6n = lerp_quintic(0.0, 0.012, local_u, 0.30, 0.55)
                elif local_u < 0.72:
                    j1x, j2y, j3z = tx, ty, tz
                    j4yaw, j5pitch = tyaw, tpitch
                    j6n = 0.012
                else:
                    j1x, j2y, j3z = tx, ty, tz
                    j4yaw, j5pitch = tyaw, tpitch
                    j6n = lerp_quintic(0.012, 0.0, local_u, 0.72, 1.0)
                break

    if t < 4.0:
        phase_cn = "阶段 1 · 手术台旁推入车体 (Head-of-Bed Approach)"
    elif t < 5.8:
        phase_cn = "阶段 2 · 落地制动抱闸 + Mayfield 头架刚性对接"
    elif t < 8.5:
        phase_cn = "阶段 3 · 悬臂下降对准骨窗 + Yaw/Pitch 脑回法向对齐"
    else:
        phase_cn = "阶段 4 · Ø22mm 骨窗四靶点 X/Y/Z+Yaw/Pitch 植丝"

    return {
        "cart_x": cx,
        "cart_y": cy,
        "cart_yaw": cyaw,
        "wheel": wheel_ang,
        "jack": jack,
        "dock": dock,
        "macro_z": macro_z,
        "j1_x": j1x,
        "j2_y": j2y,
        "j3_z": j3z,
        "j4_yaw": j4yaw,
        "j5_pitch": j5pitch,
        "j6_needle": j6n,
        "locked": locked,
        "phase_cn": phase_cn,
    }


def min_body_distance(m: mujoco.MjModel, d: mujoco.MjData, body_a_geoms: List[int], body_b_geoms: List[int]) -> float:
    best = 1e6
    fromto = np.zeros(6, dtype=np.float64)
    for ga in body_a_geoms:
        for gb in body_b_geoms:
            dist = mujoco.mj_geomDistance(m, d, ga, gb, 5.0, fromto)
            if dist < best:
                best = dist
    return float(best)


def _body_subtree_colliding_geoms(m: mujoco.MjModel, body_name: str, exclude_substrings: Tuple[str, ...] = ()) -> List[int]:
    root_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
    # Collect all descendant bodies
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


def draw_hud(img_arr: np.ndarray, t: float, phase_cn: str, cx: float, cy: float, locked: bool, min_clr_m: float, tip_mm: np.ndarray, j4_deg: float, j5_deg: float) -> Image.Image:
    im = Image.fromarray(img_arr)
    draw = ImageDraw.Draw(im, "RGBA")
    try:
        f_title = ImageFont.truetype(FONT_CN, 21)
        f_sub = ImageFont.truetype(FONT_CN, 16)
    except Exception:
        f_title = ImageFont.load_default()
        f_sub = ImageFont.load_default()

    # Top header strip
    draw.rectangle([(0, 0), (1280, 44)], fill=(12, 18, 28, 205))
    status_col = (16, 185, 129, 255) if locked else (245, 158, 11, 255)
    status_txt = "LOCKED · DOCKED" if locked else "MOBILE · WHEEL-IN"
    draw.text((18, 10), f"NeuroThread-R1 神经外科手术室 MuJoCo 仿真  |  {phase_cn}", font=f_title, fill=(241, 245, 249, 255))
    draw.rounded_rectangle([(1090, 8), (1262, 36)], radius=6, fill=status_col)
    draw.text((1106, 12), status_txt, font=f_sub, fill=(10, 15, 22, 255))

    # Bottom telemetry bar
    draw.rectangle([(0, 676), (1280, 720)], fill=(12, 18, 28, 210))
    telem = (
        f"t={t:5.2f}s   车体位姿: X={cx:+.2f}m, Y={cy:+.2f}m   "
        f"Yaw={j4_deg:+.1f}°  Pitch={j5_deg:+.1f}°   "
        f"距骨窗中心误差={(tip_mm[0]**2 + tip_mm[1]**2)**0.5:5.1f}mm   "
        f"最小防碰净空={min_clr_m*1000:5.1f}mm"
    )
    draw.text((18, 688), telem, font=f_sub, fill=(203, 213, 225, 255))
    return im


def annotate_topdown(img_arr: np.ndarray) -> Image.Image:
    im = Image.fromarray(img_arr)
    draw = ImageDraw.Draw(im, "RGBA")
    try:
        f_lbl = ImageFont.truetype(FONT_CN, 18)
        f_hdr = ImageFont.truetype(FONT_CN, 22)
    except Exception:
        f_lbl = ImageFont.load_default()
        f_hdr = ImageFont.load_default()

    draw.rectangle([(0, 0), (1280, 44)], fill=(12, 18, 28, 210))
    draw.text((20, 10), "神经外科手术室全局功能分区俯视图 (MuJoCo OR Layout · Supine + Mayfield + Wheel-In Robot)", font=f_hdr, fill=(248, 250, 252, 255))

    callouts = [
        (75, 200, "1. 移动车体推入待机区\n(-2.35, +0.55 m)", (14, 116, 144, 225)),
        (240, 290, "2. 床头对接锁定区\n(落地抱闸 + Mayfield 对接)", (15, 118, 110, 225)),
        (560, 395, "3. 仰卧病人 + 头部三钉架\n(Ø22 mm 骨窗)", (30, 58, 138, 225)),
        (420, 575, "4. 主刀医生 / 器械托盘\n(右侧无遮挡操作走廊)", (21, 128, 61, 225)),
        (790, 600, "5. 巡回/器械护士副台", (21, 128, 61, 225)),
        (890, 115, "6. 麻醉工作站 & 长管路\n(床尾左侧隔离区)", (180, 83, 9, 225)),
        (430, 75, "7. 术中视觉与 OCT 监控台\n(纯视觉无标记系统)", (71, 85, 105, 225)),
    ]
    for x, y, txt, bg in callouts:
        bbox = draw.multiline_textbbox((x, y), txt, font=f_lbl)
        pad = 7
        draw.rounded_rectangle([(bbox[0] - pad, bbox[1] - pad), (bbox[2] + pad, bbox[3] + pad)], radius=7, fill=bg)
        draw.multiline_text((x, y), txt, font=f_lbl, fill=(255, 255, 255, 255))
    return im


def run_simulation() -> None:
    os.makedirs(SIM_DIR, exist_ok=True)
    m = mujoco.MjModel.from_xml_path(XML_PATH)
    d = mujoco.MjData(m)

    # Joint/actuator/site lookup
    act_names = [
        "act_cart_x", "act_cart_y", "act_cart_yaw",
        "act_wheel_fl", "act_wheel_fr", "act_wheel_rl", "act_wheel_rr",
        "act_jack_fl", "act_jack_fr", "act_jack_rl", "act_jack_rr",
        "act_dock_latch", "act_macro_z_lift",
        "act_j1_x", "act_j2_y", "act_j3_z", "act_j4_yaw", "act_j5_pitch", "act_j6_needle",
    ]
    aid = {name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in act_names}

    # Initialize qpos at starting staging pose (-2.35, +0.55, yaw=-0.24)
    init_t = build_control_targets(0.0)
    def set_joint_qpos(jname: str, val: float) -> None:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
        d.qpos[m.jnt_qposadr[jid]] = val

    set_joint_qpos("cart_x", float(init_t["cart_x"]))
    set_joint_qpos("cart_y", float(init_t["cart_y"]))
    set_joint_qpos("cart_yaw", float(init_t["cart_yaw"]))
    set_joint_qpos("j_macro_z_lift", float(init_t["macro_z"]))
    mujoco.mj_forward(m, d)

    # Geom groups for real collision clearance checks (exclude intentional cortical micro-needle/pincher penetration & dock jaw)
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

    led_gids = [
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        for g in ("cart_status_led", "cart_side_led_L", "cart_side_led_R")
    ]
    tip_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "needle_tip_site")
    cortex_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "cortex_target_site")
    dock_bar_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "mf_dock_bar")
    dock_jaw_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "dock_jaw")

    renderer = mujoco.Renderer(m, height=720, width=1280)
    fps = 30
    total_time = 14.0
    dt = m.opt.timestep
    steps_per_frame = int(round((1.0 / fps) / dt))
    total_frames = int(round(total_time * fps))

    # Track logs
    logs: Dict[str, List[float]] = {
        "t": [], "cart_x": [], "cart_y": [], "cart_yaw_deg": [],
        "jack_z_mm": [], "dock_latch_mm": [], "macro_z_mm": [],
        "j4_yaw_deg": [], "j5_pitch_deg": [], "j6_needle_mm": [],
        "min_or_clearance_mm": [], "tip_to_cortex_mm": [],
    }

    frames_dir = os.path.join(SIM_DIR, "_frames")
    os.makedirs(frames_dir, exist_ok=True)
    saved_stills: Dict[str, str] = {}

    for frame_idx in range(total_frames + 1):
        t = frame_idx / fps
        tgt = build_control_targets(t)

        # Toggle LED color visually between Amber (mobile) and Cyan (floor locked)
        led_rgba = np.array([0.08, 0.85, 0.92, 1.0]) if tgt["locked"] else np.array([0.92, 0.62, 0.14, 1.0])
        for lg in led_gids:
            m.geom_rgba[lg] = led_rgba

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

        if frame_idx > 0:
            for _ in range(steps_per_frame):
                mujoco.mj_step(m, d)
        else:
            mujoco.mj_forward(m, d)

        # Read actual physics state
        cx = float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cart_x")]])
        cy = float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cart_y")]])
        cyaw = float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cart_yaw")]])
        jack_q = float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "j_jack_fl")]])
        dock_q = float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "j_dock_latch")]])
        mz_q = float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "j_macro_z_lift")]])
        j4_q = float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "j4_yaw")]])
        j5_q = float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "j5_pitch")]])
        j6_q = float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "j6_needle")]])

        # Exact geometric clearance against table, mayo stand, anesthesia, nav tower
        clr_table = min_body_distance(m, d, robot_geoms, table_geoms)
        clr_mayo = min_body_distance(m, d, robot_geoms, mayo_geoms)
        clr_anes = min_body_distance(m, d, robot_geoms, anes_geoms)
        clr_nav = min_body_distance(m, d, robot_geoms, nav_geoms)
        min_clr = min(clr_table, clr_mayo, clr_anes, clr_nav)

        tip_rel_mm = (d.site_xpos[tip_sid] - d.site_xpos[cortex_sid]) * 1000.0
        tip_dist_mm = float(np.linalg.norm(tip_rel_mm))

        logs["t"].append(round(t, 4))
        logs["cart_x"].append(round(cx, 5))
        logs["cart_y"].append(round(cy, 5))
        logs["cart_yaw_deg"].append(round(math.degrees(cyaw), 3))
        logs["jack_z_mm"].append(round(jack_q * 1000.0, 2))
        logs["dock_latch_mm"].append(round(dock_q * 1000.0, 2))
        logs["macro_z_mm"].append(round(mz_q * 1000.0, 2))
        logs["j4_yaw_deg"].append(round(math.degrees(j4_q), 2))
        logs["j5_pitch_deg"].append(round(math.degrees(j5_q), 2))
        logs["j6_needle_mm"].append(round(j6_q * 1000.0, 2))
        logs["min_or_clearance_mm"].append(round(min_clr * 1000.0, 2))
        logs["tip_to_cortex_mm"].append(round(tip_dist_mm, 2))

        # Select cinematic camera per phase for MP4 video
        if t < 4.0:
            cam_name = "cam_persp_wide"
        elif t < 5.8:
            cam_name = "cam_dock_low"
        elif t < 8.5:
            cam_name = "cam_surgeon_pov"
        else:
            cam_name = "cam_head_macro"

        renderer.update_scene(d, camera=cam_name)
        frame_rgb = renderer.render()
        hud_img = draw_hud(frame_rgb, t, str(tgt["phase_cn"]), cx, cy, bool(tgt["locked"]), min_clr, tip_rel_mm, math.degrees(j4_q), math.degrees(j5_q))
        hud_img.save(os.path.join(frames_dir, f"frame_{frame_idx:04d}.png"))

        # Capture 4 key architectural stills
        if frame_idx == int(1.5 * fps):  # mid wheel-in
            renderer.update_scene(d, camera="cam_persp_wide")
            p = os.path.join(SIM_DIR, "or_view_02_persp_wheelin.png")
            draw_hud(renderer.render(), t, str(tgt["phase_cn"]), cx, cy, bool(tgt["locked"]), min_clr, tip_rel_mm, math.degrees(j4_q), math.degrees(j5_q)).save(p)
            saved_stills["wheelin"] = p
        elif frame_idx == int(5.7 * fps):  # docked + floor locked + topdown map
            renderer.update_scene(d, camera="cam_topdown_or")
            p_top = os.path.join(SIM_DIR, "or_view_01_topdown_layout.png")
            annotate_topdown(renderer.render()).save(p_top)
            saved_stills["topdown"] = p_top

            renderer.update_scene(d, camera="cam_dock_low")
            p_dock = os.path.join(SIM_DIR, "or_view_03_persp_docked.png")
            draw_hud(renderer.render(), t, str(tgt["phase_cn"]), cx, cy, bool(tgt["locked"]), min_clr, tip_rel_mm, math.degrees(j4_q), math.degrees(j5_q)).save(p_dock)
            saved_stills["docked"] = p_dock
        elif frame_idx == int(9.35 * fps):  # macro needle insertion close-up at peak dwell
            renderer.update_scene(d, camera="cam_head_macro")
            p_mac = os.path.join(SIM_DIR, "or_view_04_head_macro_insertion.png")
            draw_hud(renderer.render(), t, str(tgt["phase_cn"]), cx, cy, bool(tgt["locked"]), min_clr, tip_rel_mm, math.degrees(j4_q), math.degrees(j5_q)).save(p_mac)
            saved_stills["macro"] = p_mac

    # Compute final dock latch-to-bar separation distance
    mujoco.mj_forward(m, d)
    final_dock_gap_mm = float(mujoco.mj_geomDistance(m, d, dock_jaw_gid, dock_bar_gid, 2.0, np.zeros(6)) * 1000.0)
    renderer.close()

    # Encode video MP4
    subprocess.run(
        [
            FFMPEG, "-v", "error", "-y",
            "-framerate", str(fps),
            "-i", os.path.join(frames_dir, "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-movflags", "+faststart", VIDEO_PATH,
        ],
        check=True,
    )
    shutil.rmtree(frames_dir, ignore_errors=True)

    summary = {
        "mujoco_version": mujoco.__version__,
        "sim_duration_s": total_time,
        "dt_s": dt,
        "total_frames": total_frames + 1,
        "staging_pose_xy_yaw": [-2.35, 0.55, -0.24],
        "docked_pose_xy_yaw": [logs["cart_x"][-1], logs["cart_y"][-1], round(math.radians(logs["cart_yaw_deg"][-1]), 5)],
        "docking_pos_error_mm": round(float(((logs["cart_x"][-1] - (-1.58)) ** 2 + logs["cart_y"][-1] ** 2) ** 0.5 * 1000.0), 3),
        "dock_jaw_to_mayfield_gap_mm": round(final_dock_gap_mm, 3),
        "min_or_clearance_mm": round(float(min(logs["min_or_clearance_mm"])), 2),
        "floor_brake_stroke_mm": round(abs(min(logs["jack_z_mm"])), 2),
        "saved_stills": saved_stills,
        "video_path": VIDEO_PATH,
        "trajectory": logs,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "trajectory"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_simulation()
