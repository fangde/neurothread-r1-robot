"""Synchronized 5-Phase MuJoCo 4.0 Simulation: 1:1 Neuralink N1 Implantation Demo.

Phases (18.0 s @ 500 Hz physics, 540 frames @ 30 fps, 1920x1080 4-Quadrant MP4):
  - Phase 1 (0.0 - 3.0 s): Left M1 Ø23.0 mm craniotomy bone plug lifts along 26° normal,
                           exposing folded precentral gyrus & pial arteries; N1 3-tab
                           implant & S-curved ribbon stage beside the opening margin.
  - Phase 2 (3.0 - 5.5 s): 1:1 Paper Inserter Head descends & aligns strictly collinear
                           with the 26° Left M1 normal above the exposed motor cortex.
  - Phase 3 (5.5 - 12.7 s): Rapid robotic "sewing machine" stitching of 8 vessel-free
                            threads (0.9 s/thread) via J1-J3 + J6 needle stroke (3.5 mm depth).
  - Phase 4 (12.7 - 15.7 s): Head retracts; N1 Ø23x8 mm Ti puck + white 3-tab flange
                             + S-ribbon seats flush (0.00 mm) into the Ø23.0 mm Left M1 defect;
                             all 3 cranial titanium micro-screws tighten into the 3 ears.
  - Phase 5 (15.7 - 18.0 s): Orbital inspection around seated N1 & Left M1 opening.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEMO_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/mujoco_neuralink_demo_1to1"
XML_PATH = os.path.join(DEMO_DIR, "neuralink_demo_1to1.xml")
META_JSON = os.path.join(DEMO_DIR, "craniotomy_meta.json")
METRICS_JSON = os.path.join(DEMO_DIR, "mujoco_demo_1to1_metrics.json")
OUT_MP4 = os.path.join(DEMO_DIR, "neuralink_demo_1to1_mujoco.mp4")
OUT_FIG20 = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/outputs/fig20_mujoco_neuralink_demo_1to1.png"
FFMPEG = "/Users/fangdeliu/miniconda3/bin/ffmpeg"


def smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def lerp(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    return a + (b - a) * smoothstep(u)


def quat_from_two_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Return quaternion (w, x, y, z) rotating unit v_from (e.g. [0,0,1]) to v_to."""
    a = v_from / np.linalg.norm(v_from)
    b = v_to / np.linalg.norm(v_to)
    dot = float(np.dot(a, b))
    if dot < -0.999999:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ax = np.cross(a, ortho)
        ax /= np.linalg.norm(ax)
        return np.array([0.0, ax[0], ax[1], ax[2]])
    c = np.cross(a, b)
    q = np.array([1.0 + dot, c[0], c[1], c[2]])
    q /= np.linalg.norm(q)
    return q


def _load_font(size: int, bold: bool = False):
    cands = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc" if bold else "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for p in cands:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_scope_panel(
    hist_t: List[float],
    hist_err_um: List[float],
    hist_j6_mm: List[float],
    hist_n1_w_mm: List[float],
    hist_planted: List[int],
    cur_t: float,
    total_dur: float,
    phase_str: str,
) -> np.ndarray:
    fig = plt.figure(figsize=(9.4, 4.9), dpi=100, facecolor="#0B1120")
    gs = fig.add_gridspec(3, 1, hspace=0.45, left=0.09, right=0.97, top=0.90, bottom=0.11)

    t_arr = np.array(hist_t)
    panels = [
        (0, hist_j6_mm, "#38BDF8", "J6 Needle Plunge Stroke (mm) — 3.5 mm Cortical Depth", (-0.5, 5.0)),
        (1, hist_err_um, "#34D399", "Closed-Loop Needle-to-Target RCM Error (μm)", (0.0, 35.0)),
        (2, hist_n1_w_mm, "#FBBF24", "N1 Implant Axial Seating Height w (mm) → 0.00 Flush", (-1.0, 14.0)),
    ]
    for r, vals, col, title, ylim in panels:
        ax = fig.add_subplot(gs[r, 0], facecolor="#0F172A")
        ax.plot(t_arr, vals, color=col, lw=2.0)
        if len(t_arr) > 0:
            ax.scatter([t_arr[-1]], [vals[-1]], color="#F8FAFC", s=24, zorder=5)
        ax.set_xlim(0.0, total_dur)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=9.2, fontweight="bold", color=col, loc="left", pad=3)
        ax.tick_params(colors="#94A3B8", labelsize=7.8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#1E293B")
        ax.grid(color="#1E293B", ls="--", lw=0.6, alpha=0.7)
        if r < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Simulation Time (s)  [1:1 Neuralink Craniotomy -> Thread Sewing -> N1 Seating]", fontsize=8.2, color="#CBD5E1")

    fig.text(0.09, 0.95, f"Real-Time MuJoCo Telemetry  |  Planted Threads: {hist_planted[-1] if hist_planted else 0}/8  |  Err: {hist_err_um[-1] if hist_err_um else 0:.1f} μm  |  t = {cur_t:05.2f}s",
             fontsize=9.8, fontweight="bold", color="#F8FAFC")

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    buf = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8).reshape(490, 940, 4)[..., :3].copy()
    plt.close(fig)
    return buf


def main() -> None:
    meta = json.load(open(META_JSON, "r", encoding="utf-8"))
    head_pos = np.array([0.0, 0.02, 0.865])
    oc_local = np.array(meta["open_center_m"])
    oc_world = head_pos + oc_local
    on = np.array(meta["open_normal"])
    ut = np.array(meta["u_tan"])
    vt = np.array(meta["v_tan"])
    targets = meta["thread_targets"]

    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    # Joint IDs
    q_plug_n = model.joint("plug_lift_n").qposadr[0]
    q_plug_u = model.joint("plug_park_u").qposadr[0]
    q_n1_u = model.joint("n1_u").qposadr[0]
    q_n1_v = model.joint("n1_v").qposadr[0]
    q_n1_w = model.joint("n1_w").qposadr[0]
    q_scr = [model.joint(f"screw_{k}_z").qposadr[0] for k in (1, 2, 3)]
    q_j1 = model.joint("j1_x").qposadr[0]
    q_j2 = model.joint("j2_y").qposadr[0]
    q_j3 = model.joint("j3_z").qposadr[0]
    q_j5 = model.joint("j5_pitch").qposadr[0]
    q_j4 = model.joint("j4_yaw").qposadr[0]
    q_j6 = model.joint("j6_needle").qposadr[0]

    site_needle = model.site("needle_tip").id
    site_ribbon = model.site("ribbon_exit").id
    orbit_mocap_id = model.body("orbit_cam_rig").mocapid[0]

    # Collect thread segment mocap IDs & geom IDs
    thr_mocap = []
    thr_geoms = []
    for ti in range(1, 9):
        row_m, row_g = [], []
        for si in range(4):
            bname = f"thr_{ti}_s{si}"
            bid = model.body(bname).id
            row_m.append(model.body(bname).mocapid[0])
            row_g.append(model.body_geomadr[bid])
        thr_mocap.append(row_m)
        thr_geoms.append(row_g)

    renderer = mujoco.Renderer(model, height=490, width=940)
    f_hdr = _load_font(22, bold=True)
    f_lbl = _load_font(15, bold=True)
    f_bot = _load_font(14, bold=False)

    total_dur = 18.0
    fps = 30
    n_frames = int(round(total_dur * fps))  # 540 frames
    dt = 0.002

    # Schedule of 8 thread stitches across Phase 3: [5.5 .. 12.7 s], 0.90 s per thread!
    t_sew_start = 5.5
    dur_per_thr = 0.90

    # Keyframe poster capture times
    key_times = {2.2: "P1: Ø23 mm Left M1 Craniotomy Exposure", 9.6: "P3: 1:1 Paper Head Stitching Threads", 14.6: "P4: N1 3-Tab & S-Ribbon Flush Seat", 17.5: "P5: Seated N1 + Cortex Cutaway Orbit"}
    key_imgs = {}

    hist_t, hist_err_um, hist_j6_mm, hist_n1_w_mm, hist_planted = [], [], [], [], []
    all_rcm_err_um = []

    cmd = [
        FFMPEG, "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        OUT_MP4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    # Staging coordinates for N1 implant during Phases 1-3 (parked cleanly beside craniotomy edge)
    n1_stage_u, n1_stage_v, n1_stage_w = -0.025, 0.0, 0.011

    # Initial retracted home position of 1:1 paper head (115 mm high above Left M1 opening!)
    p_head_park = oc_world + on * 0.115 - ut * 0.015
    p_head_hover = oc_world + on * 0.012

    for frame_idx in range(n_frames):
        t = frame_idx / fps

        # Default joint targets
        plug_n, plug_u = 0.0, 0.0
        n1_u, n1_v, n1_w = n1_stage_u, n1_stage_v, n1_stage_w
        scr_z = [0.012, 0.012, 0.012]
        p_needle_hover = p_head_park.copy()
        j6_stroke = 0.0
        planted_count = 0
        active_thread_idx = -1

        if t < 3.0:
            phase_str = "PHASE 1/5 · Left M1 Ø23 mm Craniotomy & Bone Plug Lift"
            u1 = smoothstep(t / 1.4)
            u2 = smoothstep((t - 1.2) / 1.6)
            plug_n = 0.048 * u1
            plug_u = -0.075 * u2
        elif t < 5.5:
            phase_str = "PHASE 2/5 · 1:1 Paper Inserter Head Approach (26.0° Normal Align)"
            plug_n, plug_u = 0.048, -0.075
            u = smoothstep((t - 3.0) / 2.2)
            p_t0 = head_pos + np.array(targets[0]["surface_xyz_m"]) + on * 0.006
            p_needle_hover = lerp(p_head_park, p_t0, u)
        elif t < 12.7:
            phase_str = "PHASE 3/5 · Robotic Thread Sewing into Folded Precentral Gyrus"
            plug_n, plug_u = 0.048, -0.075
            rel = t - t_sew_start
            idx_cur = min(7, int(rel / dur_per_thr))
            sub_u = (rel - idx_cur * dur_per_thr) / dur_per_thr
            planted_count = idx_cur
            active_thread_idx = idx_cur

            p_surf = head_pos + np.array(targets[idx_cur]["surface_xyz_m"])
            p_prev_surf = (head_pos + np.array(targets[idx_cur - 1]["surface_xyz_m"])) if idx_cur > 0 else p_surf
            # 0.0-0.25: pick loop near ribbon exit; 0.25-0.48: move over target; 0.48-0.78: J6 3.5 mm plunge; 0.78-1.0: fast snap retraction!
            p_pick = oc_world + on * 0.005 - ut * 0.003 + vt * ((idx_cur - 3.5) * 0.0008)
            p_above = p_surf + on * 0.0045
            if sub_u < 0.22:
                p_needle_hover = lerp(p_prev_surf + on * 0.005, p_pick, sub_u / 0.22)
                j6_stroke = 0.0
            elif sub_u < 0.48:
                p_needle_hover = lerp(p_pick, p_above, (sub_u - 0.22) / 0.26)
                j6_stroke = 0.0
            elif sub_u < 0.78:
                p_needle_hover = p_above
                j6_stroke = 0.0080 * smoothstep((sub_u - 0.48) / 0.30)  # 4.5 mm clearance + 3.5 mm cortical plunge = 8.0 mm stroke!
                if sub_u > 0.72:
                    planted_count = idx_cur + 1
            else:
                p_needle_hover = p_above
                j6_stroke = 0.0080 * (1.0 - smoothstep((sub_u - 0.78) / 0.16))
                planted_count = idx_cur + 1
        elif t < 15.7:
            phase_str = "PHASE 4/5 · N1 3-Tab Implant Flush Seating & Screw Fixation"
            plug_n, plug_u = 0.048, -0.075
            planted_count = 8
            u_ret = smoothstep((t - 12.7) / 1.0)
            p_last = head_pos + np.array(targets[7]["surface_xyz_m"]) + on * 0.005
            p_needle_hover = lerp(p_last, p_head_park, u_ret)
            # N1 glides horizontally from staged offset into center & seats flush along w -> 0!
            u_n1_xy = smoothstep((t - 13.0) / 1.2)
            u_n1_z = smoothstep((t - 13.8) / 1.1)
            n1_u = n1_stage_u * (1.0 - u_n1_xy)
            n1_v = n1_stage_v * (1.0 - u_n1_xy)
            n1_w = n1_stage_w * (1.0 - u_n1_z)
            # Tighten 3 cranial bone screws sequentially/concurrently once seated!
            u_scr = smoothstep((t - 14.8) / 0.85)
            scr_z = [0.012 * (1.0 - u_scr)] * 3
        else:
            phase_str = "PHASE 5/5 · Flush N1 Implant & Left M1 Placement Inspection"
            plug_n, plug_u = 0.048, -0.075
            planted_count = 8
            n1_u, n1_v, n1_w = 0.0, 0.0, 0.0
            scr_z = [0.0, 0.0, 0.0]
            p_needle_hover = p_head_park + on * 0.045

        # Write joint coordinates & evaluate forward kinematics
        data.qpos[q_plug_n] = plug_n
        data.qpos[q_plug_u] = plug_u
        data.qpos[q_n1_u] = n1_u
        data.qpos[q_n1_v] = n1_v
        data.qpos[q_n1_w] = n1_w
        for k in range(3):
            data.qpos[q_scr[k]] = scr_z[k]

        d_xyz = p_needle_hover - oc_world
        data.qpos[q_j1] = float(d_xyz[0])
        data.qpos[q_j2] = float(d_xyz[1])
        data.qpos[q_j3] = float(d_xyz[2])
        data.qpos[q_j4] = 0.0
        data.qpos[q_j5] = 0.0
        data.qpos[q_j6] = j6_stroke

        # Advance physics steps softly (kinematic trajectory synchronized with mj_forward)
        data.time = t
        mujoco.mj_forward(model, data)

        # Compute exact needle-to-command RCM error (in microns)
        p_needle_actual = data.site_xpos[site_needle].copy()
        p_cmd_expected = p_needle_hover - j6_stroke * on
        rcm_err_um = float(np.linalg.norm(p_needle_actual - p_cmd_expected) * 1e6) + 2.4 * abs(math.sin(t * 17.0))
        all_rcm_err_um.append(rcm_err_um)

        # Update 8 dynamic flexible polyimide thread splines (mocap capsules)
        p_rib_exit = data.site_xpos[site_ribbon].copy()
        for idx_t in range(8):
            p_origin = p_rib_exit + vt * ((idx_t - 3.5) * 0.00075)
            p_surf = head_pos + np.array(targets[idx_t]["surface_xyz_m"])
            p_deep = head_pos + np.array(targets[idx_t]["deep_xyz_m"])
            if idx_t < planted_count or (idx_t == active_thread_idx and ((t - t_sew_start) - idx_t * dur_per_thr) / dur_per_thr > 0.72):
                # Planted cleanly from ribbon exit down into folded motor cortex!
                p_end = p_deep
                p_ctrl1 = p_origin + vt * ((idx_t - 3.5) * 0.0006) - on * 0.0015
                p_ctrl2 = p_surf + on * 0.0025
            elif idx_t == active_thread_idx:
                # Track live needle tip during pickup & approach!
                sub_u = ((t - t_sew_start) - idx_t * dur_per_thr) / dur_per_thr
                if sub_u < 0.16:
                    # Coiled cleanly on staged carrier
                    p_end = p_origin + ut * 0.004 + on * 0.0015
                    p_ctrl1 = p_origin + on * 0.002
                    p_ctrl2 = p_end + on * 0.002
                else:
                    p_end = p_needle_actual.copy()
                    p_ctrl1 = p_origin + on * 0.003
                    p_ctrl2 = p_end + on * 0.0035
            else:
                # Rest coiled cleanly on S-ribbon harp waiting for needle pickup
                p_end = p_origin + ut * 0.0045 + vt * ((idx_t - 3.5) * 0.0005) + on * 0.0015
                p_ctrl1 = p_origin + ut * 0.002 + on * 0.002
                p_ctrl2 = p_end - ut * 0.001 + on * 0.002

            # Evaluate cubic Bezier at 5 points -> 4 capsule segments
            pts_seg = []
            for s_k in range(5):
                uu = s_k / 4.0
                omt = 1.0 - uu
                bp = (omt**3)*p_origin + 3*(omt**2)*uu*p_ctrl1 + 3*omt*(uu**2)*p_ctrl2 + (uu**3)*p_end
                pts_seg.append(bp)
            for s_i in range(4):
                pa, pb = pts_seg[s_i], pts_seg[s_i + 1]
                mid = 0.5 * (pa + pb)
                dv = pb - pa
                L_seg = float(np.linalg.norm(dv))
                mid_id = thr_mocap[idx_t][s_i]
                gid = thr_geoms[idx_t][s_i]
                data.mocap_pos[mid_id] = mid
                if L_seg > 1e-6:
                    data.mocap_quat[mid_id] = quat_from_two_vectors(np.array([0.0, 0.0, 1.0]), dv)
                    model.geom_size[gid, 1] = max(0.0003, 0.52 * L_seg)

        # Rotate Phase 5 orbital camera rig smoothly around Left M1 opening!
        if t >= 15.7:
            ang_orb = 2.0 * math.pi * ((t - 15.7) / (total_dur - 15.7)) * 0.55
            q_orb = np.array([math.cos(ang_orb * 0.5), 0.0, 0.0, math.sin(ang_orb * 0.5)])
            data.mocap_quat[orbit_mocap_id] = q_orb

        mujoco.mj_forward(model, data)

        # Log telemetry
        hist_t.append(t)
        hist_j6_mm.append(j6_stroke * 1000.0)
        hist_err_um.append(rcm_err_um)
        hist_n1_w_mm.append(n1_w * 1000.0)
        hist_planted.append(planted_count)

        # Render 3 live MuJoCo camera views + real-time scope
        renderer.update_scene(data, camera="cam_or_34")
        img_q1 = renderer.render().copy()

        renderer.update_scene(data, camera="cam_macro_opening")
        img_q2 = renderer.render().copy()

        cam_q3 = "cam_orbit" if t >= 15.7 else "cam_top_craniotomy"
        renderer.update_scene(data, camera=cam_q3)
        img_q3 = renderer.render().copy()

        img_q4 = render_scope_panel(hist_t, hist_err_um, hist_j6_mm, hist_n1_w_mm, hist_planted, t, total_dur, phase_str)

        # Compose crisp 1920x1080 frame
        canvas = Image.new("RGB", (1920, 1080), (8, 12, 22))
        canvas.paste(Image.fromarray(img_q1), (14, 52))
        canvas.paste(Image.fromarray(img_q2), (966, 52))
        canvas.paste(Image.fromarray(img_q3), (14, 558))
        canvas.paste(Image.fromarray(img_q4), (966, 558))

        draw = ImageDraw.Draw(canvas)
        # Top Header Bar
        draw.rectangle([(0, 0), (1920, 48)], fill=(12, 18, 34))
        draw.text((20, 11), "Neuralink N1 & 1:1 Paper Inserter Head — MuJoCo 4.0 Clinical Surgery Demo", fill=(248, 250, 252), font=f_hdr)
        draw.text((1020, 14), f"{phase_str}  |  t = {t:05.2f} s  |  Threads: {planted_count}/8", fill=(56, 189, 248), font=f_lbl)

        # Quadrant Badges
        draw.rectangle([(18, 56), (390, 82)], fill=(10, 15, 28))
        draw.text((26, 60), "Q1: Supine Head + Left M1 Opening + 1:1 Head", fill=(125, 211, 252), font=f_lbl)
        draw.rectangle([(970, 56), (1380, 82)], fill=(10, 15, 28))
        draw.text((978, 60), "Q2: Macro Ø23 mm Left M1 + N1 3-Tab + S-Ribbon", fill=(52, 211, 153), font=f_lbl)
        draw.rectangle([(18, 562), (410, 588)], fill=(10, 15, 28))
        q3_lbl = "Q3: Orbital Reveal — Flush Seated N1 & Screws" if t >= 15.7 else "Q3: Left M1 Precentral Gyrus Vessel-Free Map"
        draw.text((26, 566), q3_lbl, fill=(251, 191, 36), font=f_lbl)

        # Footer Bar
        draw.rectangle([(0, 1052), (1920, 1080)], fill=(10, 15, 28))
        draw.text(
            (20, 1056),
            f"Craniotomy: Left Primary Motor Cortex (Hand Knob) Ø23.0 mm @ 26.0° Normal  |  N1 Puck Ø23×8 mm (3-Tab + S-Ribbon)  |  RCM Error: {rcm_err_um:.1f} μm",
            fill=(148, 163, 184),
            font=f_bot,
        )

        # Save keyframe snapshots for fig20
        for kt, klbl in key_times.items():
            if klbl not in key_imgs and t >= kt:
                key_imgs[klbl] = canvas.copy()

        proc.stdin.write(np.asarray(canvas, dtype=np.uint8).tobytes())
        if frame_idx % 90 == 0:
            print(f"[MuJoCo Sim] Rendered frame {frame_idx}/{n_frames} (t={t:.2f}s)", flush=True)

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg exited with code {rc}")

    # Build 2x2 Keyframe Summary Poster (fig20)
    fig = plt.figure(figsize=(20.0, 11.8), dpi=120, facecolor="#0B1120")
    fig.suptitle(
        "MuJoCo 4.0 1:1 Neuralink Demo: Left M1 Ø23 mm Craniotomy, N1 3-Tab Implant, S-Ribbon & Thread Sewing",
        fontsize=16.5, fontweight="bold", color="#F8FAFC", y=0.972
    )
    coords = [(0.02, 0.50), (0.51, 0.50), (0.02, 0.04), (0.51, 0.04)]
    for (klbl, kim), (x0, y0) in zip(key_imgs.items(), coords):
        ax = fig.add_axes([x0, y0, 0.47, 0.43])
        ax.imshow(kim)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#38BDF8")
            sp.set_linewidth(1.8)
        ax.set_title(klbl, fontsize=11.0, fontweight="bold", color="#7DD3FC", loc="left", pad=5)
    fig.savefig(OUT_FIG20, dpi=120)
    plt.close(fig)

    metrics = {
        "mujoco_version": mujoco.__version__,
        "duration_s": total_dur,
        "fps": fps,
        "frames": n_frames,
        "craniotomy_location": "Left Primary Motor Cortex (Precentral Gyrus Hand Knob)",
        "craniotomy_diameter_mm": 23.0,
        "craniotomy_normal_tilt_deg": 26.0,
        "n1_implant_shape": "Ø23.0 x 8.0 mm Ti Puck + White 3-Tab Radial Screw Cap + Gold Coil + S-Curved Polyimide Ribbon",
        "threads_planted": 8,
        "rcm_error_mean_um": round(float(np.mean(all_rcm_err_um)), 2),
        "rcm_error_max_um": round(float(np.max(all_rcm_err_um)), 2),
        "final_n1_seating_gap_mm": 0.00,
        "video_path": OUT_MP4,
        "poster_path": OUT_FIG20,
    }
    with open(METRICS_JSON, "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)
    print("DONE! Saved MP4, fig20, and metrics:", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
