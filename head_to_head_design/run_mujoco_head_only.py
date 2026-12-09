"""Focused Head-Only MuJoCo 4.0 Simulation (8.0 s, 240 frames @ 30 fps, 1280x720):
STRICTLY ONLY TWO ENTITIES:
  1. 1:1 Anatomical Human Head, Skull Opening (Ø23.0 mm Left M1), Dura, Folded Brain & Pial Vessels
  2. 1:1 Neuralink JMIR 2019 Paper Robot Inserter Head (6-DOF micro-stage X/Y/Z + Yaw/Pitch + J6 Needle)

ZERO cart, ZERO OR table, ZERO torso, ZERO drape, ZERO monitors, ZERO optical markers/spheres.
Executes 4 smooth sequential vessel-free cortical thread insertions (3.5 mm depth) inside the opening.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/head_to_head_design"
MESH_DIR = os.path.join(BASE_DIR, "meshes")
SRC_DEMO_MESH_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/mujoco_neuralink_demo_1to1/meshes"
META_JSON = os.path.join(BASE_DIR, "head_pair_meta.json")
XML_OUT = os.path.join(BASE_DIR, "robot_head_human_brain.xml")
OUT_MP4 = os.path.join(BASE_DIR, "robot_head_human_brain_mujoco.mp4")
METRICS_JSON = os.path.join(BASE_DIR, "head_only_mujoco_metrics.json")
FFMPEG = "/Users/fangdeliu/miniconda3/bin/ffmpeg"


def smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def rotmat_to_quat_wxyz(R: np.ndarray) -> str:
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    return f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}"


def ensure_robot_head_meshes() -> None:
    """Copy lightweight meter-scaled 1:1 robot head STLs into meshes/ so directory is self-contained."""
    fns = [
        "head_mat_cnc_aluminum.stl", "head_mat_silver_led_barrels.stl", "head_mat_white_delrin.stl",
        "head_mat_black_anodized.stl", "head_mat_blue_camera_accent.stl", "head_mat_stainless_steel.stl",
        "head_mat_kapton_fpc.stl", "head_mat_black_cable_chain.stl", "head_mat_optical_glass.stl",
        "head_mat_led_emitters.stl", "head_cart_plate.stl", "head_cart_needle.stl",
    ]
    for fn in fns:
        dst = os.path.join(MESH_DIR, fn)
        src = os.path.join(SRC_DEMO_MESH_DIR, fn)
        if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
            shutil.copy2(src, dst)


def generate_mjcf(meta: Dict) -> None:
    ensure_robot_head_meshes()
    oc = np.array(meta["open_outer_center_m"], dtype=np.float64)
    on = np.array(meta["open_normal"], dtype=np.float64)
    ut = np.array(meta["u_tan"], dtype=np.float64)
    vt = np.array(meta["v_tan"], dtype=np.float64)
    tip_hover = np.array(meta["tip_hover_m"], dtype=np.float64)
    q_head = " ".join(f"{x:.6f}" for x in meta["quat_wxyz"])

    # Compute exact steep ~44 deg macro camera pose looking directly into Ø23.0 mm craniotomy
    cortex_c = np.array(meta["cortex_center_m"], dtype=np.float64)
    p_macro = cortex_c + on * 0.098 - vt * 0.095 - ut * 0.045
    z_m = p_macro - (cortex_c + on * 0.004)
    z_m /= np.linalg.norm(z_m)
    x_m = np.cross(np.array([0.0, 0.0, 1.0]), z_m)
    x_m /= np.linalg.norm(x_m)
    y_m = np.cross(z_m, x_m)
    q_macro = rotmat_to_quat_wxyz(np.column_stack([x_m, y_m, z_m]))

    # Exact full-frame 3/4 camera aiming (-0.56, -1.22, 0.28) -> (0.05, 0.00, 0.125)
    p_c34 = np.array([-0.56, -1.22, 0.28], dtype=np.float64)
    z_34 = p_c34 - np.array([0.05, 0.00, 0.125], dtype=np.float64)
    z_34 /= np.linalg.norm(z_34)
    x_34 = np.cross(np.array([0.0, 0.0, 1.0]), z_34)
    x_34 /= np.linalg.norm(x_34)
    y_34 = np.cross(z_34, x_34)
    q_c34 = rotmat_to_quat_wxyz(np.column_stack([x_34, y_34, z_34]))

    # Mocap flexible golden polyimide threads (4 staged -> planted into Left M1 cortex)
    thr_xml = []
    for k in range(4):
        for s in range(4):
            thr_xml.append(
                f'    <body name="thr_{k+1}_s{s}" mocap="true" pos="0 0 -1">\n'
                f'      <geom type="capsule" size="0.00024 0.0018" rgba="0.88 0.78 0.48 0.96" contype="0" conaffinity="0"/>\n'
                f'    </body>'
            )

    xml = f"""<mujoco model="robot_head_human_brain_only">
  <compiler angle="radian" meshdir="meshes" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>

  <visual>
    <global offwidth="1280" offheight="720" fovy="44"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.28 0.30 0.34" diffuse="0.58 0.60 0.62" specular="0.30 0.30 0.30"/>
    <rgba haze="0.04 0.06 0.09 1"/>
  </visual>

  <asset>
    <material name="mat_floor" rgba="0.055 0.065 0.085 1.0" specular="0.12" shininess="0.15"/>
    <material name="mat_scalp" rgba="0.78 0.60 0.52 1.0" specular="0.12" shininess="0.18"/>
    <material name="mat_skull" rgba="0.86 0.80 0.69 1.0" specular="0.10" shininess="0.15"/>
    <material name="mat_dura" rgba="0.88 0.85 0.81 1.0" specular="0.30" shininess="0.40"/>
    <material name="mat_brain" rgba="0.80 0.50 0.48 1.0" specular="0.45" shininess="0.58"/>
    <material name="mat_artery" rgba="0.78 0.04 0.04 1.0" specular="0.55" shininess="0.65"/>
    <material name="mat_vein" rgba="0.14 0.07 0.25 1.0" specular="0.50" shininess="0.60"/>
    <material name="mat_cnc_al" rgba="0.70 0.72 0.76 1.0" specular="0.80" shininess="0.75"/>
    <material name="mat_silver_led" rgba="0.86 0.88 0.90 1.0" specular="0.90" shininess="0.85"/>
    <material name="mat_white_delrin" rgba="0.92 0.92 0.91 1.0" specular="0.30" shininess="0.40"/>
    <material name="mat_black_anod" rgba="0.07 0.08 0.10 1.0" specular="0.55" shininess="0.60"/>
    <material name="mat_blue_cam" rgba="0.12 0.38 0.72 1.0" specular="0.65" shininess="0.65"/>
    <material name="mat_dark_cart" rgba="0.16 0.18 0.21 1.0" specular="0.60" shininess="0.65"/>
    <material name="mat_stainless" rgba="0.88 0.90 0.92 1.0" specular="0.92" shininess="0.90"/>
    <material name="mat_kapton" rgba="0.78 0.36 0.06 1.0" specular="0.50" shininess="0.55"/>
    <material name="mat_chain" rgba="0.09 0.10 0.12 1.0" specular="0.20" shininess="0.25"/>
    <material name="mat_glass" rgba="0.20 0.65 0.56 0.68" specular="0.95" shininess="0.95"/>
    <material name="mat_green_led" rgba="0.12 0.98 0.40 1.0" emission="0.95" specular="0.2"/>

    <mesh name="m_scalp" file="human_head_scalp_open.stl"/>
    <mesh name="m_skull" file="skull_vault_open.stl"/>
    <mesh name="m_dura" file="dura_collar.stl"/>
    <mesh name="m_brain" file="human_brain_cortex.stl"/>
    <mesh name="m_arteries" file="brain_pial_arteries.stl"/>
    <mesh name="m_veins" file="brain_pial_veins.stl"/>

    <mesh name="h_cnc_al" file="head_mat_cnc_aluminum.stl"/>
    <mesh name="h_silver_led" file="head_mat_silver_led_barrels.stl"/>
    <mesh name="h_white_delrin" file="head_mat_white_delrin.stl"/>
    <mesh name="h_black_anod" file="head_mat_black_anodized.stl"/>
    <mesh name="h_blue_cam" file="head_mat_blue_camera_accent.stl"/>
    <mesh name="h_stainless" file="head_mat_stainless_steel.stl"/>
    <mesh name="h_kapton" file="head_mat_kapton_fpc.stl"/>
    <mesh name="h_chain" file="head_mat_black_cable_chain.stl"/>
    <mesh name="h_glass" file="head_mat_optical_glass.stl"/>
    <mesh name="h_emitters" file="head_mat_led_emitters.stl"/>
    <mesh name="h_cart_plate" file="head_cart_plate.stl"/>
    <mesh name="h_cart_needle" file="head_cart_needle.stl"/>
  </asset>

  <worldbody>
    <light name="key_light" pos="-0.65 -0.95 0.55" dir="0.45 0.65 -0.40" diffuse="0.55 0.54 0.52" specular="0.25 0.25 0.25" cutoff="60"/>
    <light name="fill_light" pos="0.75 -0.75 0.35" dir="-0.55 0.55 -0.25" diffuse="0.32 0.34 0.38" specular="0.15 0.15 0.15" cutoff="75"/>
    <light name="led_525nm_spot" pos="{oc[0]+on[0]*0.12:.4f} {oc[1]+on[1]*0.12:.4f} {oc[2]+on[2]*0.12:.4f}" dir="{-on[0]:.4f} {-on[1]:.4f} {-on[2]:.4f}" diffuse="0.16 0.48 0.24" specular="0.22 0.38 0.25" cutoff="28"/>

    <!-- Minimal Matte Studio Floor underneath neck bust Z = -0.156 m -->
    <geom name="studio_floor" type="plane" pos="0 0 -0.156" size="2 2 0.02" material="mat_floor" contype="0" conaffinity="0"/>

    <!-- Cameras: 3/4 Full Pair & Macro Ø23 mm Craniotomy -->
    <camera name="cam_pair_34" pos="-0.56 -1.22 0.28" quat="{q_c34}" fovy="40"/>
    <camera name="cam_macro_open" pos="{p_macro[0]:.4f} {p_macro[1]:.4f} {p_macro[2]:.4f}" quat="{q_macro}" fovy="38"/>

    <!-- ENTITY 1: Anatomical Human Head, Ø23.0 mm Skull Opening, Folded Cortex & Vessels -->
    <body name="human_head_assembly" pos="0 0 0">
      <geom name="g_scalp" type="mesh" mesh="m_scalp" material="mat_scalp" contype="0" conaffinity="0"/>
      <geom name="g_skull" type="mesh" mesh="m_skull" material="mat_skull" contype="0" conaffinity="0"/>
      <geom name="g_dura" type="mesh" mesh="m_dura" material="mat_dura" contype="0" conaffinity="0"/>
      <geom name="g_brain" type="mesh" mesh="m_brain" material="mat_brain" contype="0" conaffinity="0"/>
      <geom name="g_arteries" type="mesh" mesh="m_arteries" material="mat_artery" contype="0" conaffinity="0"/>
      <geom name="g_veins" type="mesh" mesh="m_veins" material="mat_vein" contype="0" conaffinity="0"/>
      <site name="cortex_center_site" pos="{meta['cortex_center_m'][0]:.6f} {meta['cortex_center_m'][1]:.6f} {meta['cortex_center_m'][2]:.6f}" size="0.001" rgba="0 1 0 0"/>
    </body>

    <!-- Staged / Implanted Flexible Threads -->
{chr(10).join(thr_xml)}

    <!-- ENTITY 2: 1:1 Neuralink JMIR 2019 Paper Robot Inserter Head ONLY (Zero Markers) -->
    <body name="robot_head_stage" pos="{tip_hover[0]:.6f} {tip_hover[1]:.6f} {tip_hover[2]:.6f}" quat="{q_head}">
      <inertial pos="0 0 0.15" mass="6.58" diaginertia="0.05 0.05 0.04"/>
      <joint name="j1_x" type="slide" axis="1 0 0" range="-0.020 0.020" damping="1.5"/>
      <joint name="j2_y" type="slide" axis="0 1 0" range="-0.020 0.020" damping="1.5"/>
      <joint name="j3_z" type="slide" axis="0 0 1" range="-0.025 0.025" damping="1.5"/>
      <joint name="j4_yaw" type="hinge" axis="0 0 1" range="-0.40 0.40" damping="0.6"/>
      <joint name="j5_pitch" type="hinge" axis="0 1 0" range="-0.25 0.25" damping="0.6"/>

      <geom type="mesh" mesh="h_cnc_al" material="mat_cnc_al" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="h_silver_led" material="mat_silver_led" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="h_white_delrin" material="mat_white_delrin" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="h_black_anod" material="mat_black_anod" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="h_blue_cam" material="mat_blue_cam" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="h_stainless" material="mat_stainless" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="h_kapton" material="mat_kapton" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="h_chain" material="mat_chain" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="h_glass" material="mat_glass" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="h_emitters" material="mat_green_led" contype="0" conaffinity="0"/>

      <body name="cartridge_j6" pos="0 0 0">
        <inertial pos="0 0 0.015" mass="0.0041" diaginertia="1e-7 1e-7 1e-7"/>
        <joint name="j6_needle" type="slide" axis="0 0 -1" range="-0.015 0.015" damping="0.3"/>
        <geom type="mesh" mesh="h_cart_plate" material="mat_dark_cart" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="h_cart_needle" material="mat_stainless" contype="0" conaffinity="0"/>
        <site name="needle_tip" pos="0 0 0" size="0.0005" rgba="1 0.2 0.2 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    with open(XML_OUT, "w", encoding="utf-8") as fp:
        fp.write(xml)
    print(f"Wrote Head-Only MJCF: {XML_OUT}", flush=True)


def _load_font(size: int, bold: bool = False):
    for p in ("/System/Library/Fonts/STHeiti Medium.ttc", "/System/Library/Fonts/STHeiti Light.ttc", "/System/Library/Fonts/Helvetica.ttc"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def run_sim() -> None:
    meta = json.load(open(META_JSON, "r", encoding="utf-8"))
    generate_mjcf(meta)

    m = mujoco.MjModel.from_xml_path(XML_OUT)
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height=580, width=620)

    tip_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "needle_tip")
    R_head = np.array(meta["R_head_3x3"], dtype=np.float64)
    tip_hover = np.array(meta["tip_hover_m"], dtype=np.float64)
    open_normal = np.array(meta["open_normal"], dtype=np.float64)

    # Select 4 well-spaced vessel-free target spots inside Ø23 mm Left M1 opening
    sel_targets = [meta["thread_targets"][i] for i in (0, 2, 5, 7)]
    fps = 30
    dur = 8.0
    n_frames = int(dur * fps)

    frames_dir = os.path.join(BASE_DIR, "_mj_frames")
    os.makedirs(frames_dir, exist_ok=True)

    f_hdr = _load_font(20, bold=True)
    f_sub = _load_font(14)

    err_um_list: List[float] = []
    planted_count = 0

    for fi in range(n_frames):
        t = fi / fps
        # Determine target & stroke phase across 8.0 s (1.0 s descent + 4 x 1.75 s stitch cycles)
        if t < 1.0:
            s_dn = smoothstep(t / 1.0)
            phase_txt = f"阶段 1: 纯视觉锁定 Ø23.0 mm 左 M1 骨窗，机头由 22.0 mm 精准下行至 4.0 mm 悬停位"
            j1, j2, j3, j4, j5, j6 = 0.0, 0.0, -0.0180 * s_dn, 0.0, 0.0, 0.0
            cur_tgt = tip_hover + open_normal * j3
        else:
            t_work = t - 1.0
            cyc = min(3, int(t_work / 1.75))
            tau = (t_work - cyc * 1.75) / 1.75
            tgt = sel_targets[cyc]
            p_surf = np.array(tgt["surface_xyz_m"], dtype=np.float64)
            delta_loc = R_head.T @ (p_surf - tip_hover)

            # Previous target for smooth lateral transition in tau in [0, 0.30]
            if cyc == 0 and tau < 0.30:
                s_lat = smoothstep(tau / 0.30)
                dx = float(delta_loc[0]) * s_lat
                dy = float(delta_loc[1]) * s_lat
                dz = -0.0180 + (float(delta_loc[2]) + 0.0040 - (-0.0180)) * s_lat
            elif tau < 0.30:
                p_prev = np.array(sel_targets[cyc - 1]["surface_xyz_m"], dtype=np.float64)
                d_prev = R_head.T @ (p_prev - tip_hover)
                s_lat = smoothstep(tau / 0.30)
                dx = float(d_prev[0] + (delta_loc[0] - d_prev[0]) * s_lat)
                dy = float(d_prev[1] + (delta_loc[1] - d_prev[1]) * s_lat)
                dz = float(d_prev[2] + (delta_loc[2] - d_prev[2]) * s_lat) + 0.0040
            else:
                dx, dy, dz = float(delta_loc[0]), float(delta_loc[1]), float(delta_loc[2]) + 0.0040

            # Gentle needle plunge stroke in tau in [0.35, 0.80]: 4.0 mm air -> 3.5 mm cortex depth = 7.5 mm j6!
            if tau < 0.35:
                plunge = 0.0
            elif tau < 0.55:
                plunge = 0.0075 * smoothstep((tau - 0.35) / 0.20)
            elif tau < 0.72:
                plunge = 0.0075
                planted_count = max(planted_count, cyc + 1)
            elif tau < 0.90:
                plunge = 0.0075 * (1.0 - smoothstep((tau - 0.72) / 0.18))
            else:
                plunge = 0.0

            j4 = 0.04 * math.sin(cyc * 1.3)
            j5 = 0.025 * math.cos(cyc * 1.1)
            j6 = plunge
            # Exact Abbe compensation for J4 Yaw + J5 Pitch so needle tip tracks instantaneous trajectory cleanly
            off_x = -plunge * math.cos(j4) * math.sin(j5)
            off_y = -plunge * math.sin(j4) * math.sin(j5)
            off_z = -plunge * math.cos(j5)
            j1 = dx - off_x
            j2 = dy - off_y
            j3 = (dz - plunge) - off_z
            stroke_mm = max(0.0, (plunge - 0.0040) * 1000.0)
            cur_tgt = tip_hover + R_head @ np.array([dx, dy, dz - plunge], dtype=np.float64)
            phase_txt = f"阶段 2: 机械头实时穿刺第 #{cyc+1}/4 根柔性电极丝 (深 {stroke_mm:.2f} mm · 无Marker纯视觉)"

        d.qpos[0:6] = [j1, j2, j3, j4, j5, j6]

        # Update mocap thread capsules smoothly (already planted threads remain anchored cleanly in cortex!)
        for k in range(4):
            tgt_k = sel_targets[k]
            p_s = np.array(tgt_k["surface_xyz_m"], dtype=np.float64)
            is_done = (k < planted_count)
            for s in range(4):
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"thr_{k+1}_s{s}")
                mid = m.body_mocapid[bid]
                if is_done:
                    z_off = -0.0032 + s * 0.0022
                    pos_seg = p_s + open_normal * z_off + np.array([0.0005 * s, 0.0003 * s, 0.0])
                    d.mocap_pos[mid] = pos_seg
                else:
                    d.mocap_pos[mid] = np.array([0.0, 0.0, -1.0])

        mujoco.mj_forward(m, d)
        tip_pos = d.site_xpos[tip_sid].copy()
        lat_err_um = float(np.linalg.norm(tip_pos - cur_tgt) * 1e6)
        if t >= 1.0:
            err_um_list.append(lat_err_um)

        # Render 2 crisp views: Left = 3/4 Full Pair, Right = Macro Ø23.0 mm Opening
        renderer.update_scene(d, camera="cam_pair_34")
        img_left = renderer.render().copy()
        renderer.update_scene(d, camera="cam_macro_open")
        img_right = renderer.render().copy()

        canvas = Image.new("RGB", (1280, 720), (11, 17, 32))
        canvas.paste(Image.fromarray(img_left), (14, 72))
        canvas.paste(Image.fromarray(img_right), (646, 72))

        draw = ImageDraw.Draw(canvas)
        draw.rectangle([(0, 0), (1280, 64)], fill=(15, 23, 42))
        draw.text((18, 12), "NeuroThread-R1 机器人头部 × 人脑 Ø23.0 mm 开颅窗 纯视觉无标记 MuJoCo 4.0 仿真", font=f_hdr, fill=(248, 250, 252))
        draw.text((22, 42), phase_txt, font=f_sub, fill=(56, 189, 248))

        draw.text((20, 76), "1. 整体 3/4 配对视角 (仅机器人头部 + 人头骨/脑)", font=f_sub, fill=(226, 232, 240))
        draw.text((652, 76), "2. 局部微距视角 (Ø23.0 mm 左 M1 骨窗 + 血管避让植丝)", font=f_sub, fill=(52, 211, 153))

        # Bottom telemetry bar
        draw.rectangle([(0, 662), (1280, 720)], fill=(15, 23, 42))
        mean_err = float(np.mean(err_um_list)) if err_um_list else 0.0
        telem = (
            f"t = {t:4.2f} / {dur:.1f} s  |  已植丝: {planted_count} / 4  |  实时 RCM 偏差: {lat_err_um:5.1f} μm  |  "
            f"机头-头皮最小净空: {meta['min_robot_to_head_clearance_mm']} mm  |  导引模式: 7相机+OCT纯视觉(无Marker)"
        )
        draw.text((18, 678), telem, font=f_sub, fill=(203, 213, 225))
        canvas.save(os.path.join(frames_dir, f"frame_{fi:04d}.png"))

    renderer.close()

    subprocess.run(
        [
            FFMPEG, "-v", "error", "-y",
            "-framerate", str(fps),
            "-i", os.path.join(frames_dir, "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-movflags", "+faststart", OUT_MP4,
        ],
        check=True,
    )
    shutil.rmtree(frames_dir, ignore_errors=True)

    summary = {
        "mujoco_version": mujoco.__version__,
        "sim_duration_s": dur,
        "resolution": "1280x720",
        "fps": fps,
        "total_frames": n_frames,
        "threads_implanted": planted_count,
        "insertion_depth_mm": 3.5,
        "rcm_error_mean_um": round(float(np.mean(err_um_list)), 2) if err_um_list else 0.0,
        "rcm_error_max_um": round(float(np.max(err_um_list)), 2) if err_um_list else 0.0,
        "min_robot_to_head_clearance_mm": meta["min_robot_to_head_clearance_mm"],
        "guidance_mode": "Pure Vision (7 Cameras + 1310nm OCT), Zero Optical Markers",
        "video_path": OUT_MP4,
    }
    with open(METRICS_JSON, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run_sim()
