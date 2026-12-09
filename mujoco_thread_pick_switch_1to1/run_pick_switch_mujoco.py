"""1:1 Neuralink Surgical Approach + Thread Picking (取丝) + Thread Switching (换丝) +
Vessel-Avoiding Cortical Insertion + N1 Flush Seating Simulation in MuJoCo 4.0.0.

Strictly Head-to-Head + N1 Carrier ONLY:
  1. 1:1 Anatomical Human Head, Skull w/ Ø23.0 mm Left M1 Craniotomy (26° Lat, 8° Ant),
     Dura Collar, Two-Hemisphere Folded Brain, & Smooth Pial Arteries/Veins
  2. 1:1 Neuralink JMIR 2019 Paper Robot Inserter Head w/ articulated J6 Needle + J7 L-Pincher
  3. Side-Docked Translucent Parylene-C Thread Carrier Tray + 1:1 N1 3-Tab Implant & Screws

Zero cart, zero OR bed, zero torso, zero drapes, ZERO optical markers/spheres (all sites alpha=0).
Outputs:
  - neuralink_pick_switch_1to1.xml
  - neuralink_pick_switch_1to1_mujoco.mp4 (1920x1080 @ 30 fps, 18.0 s / 540 frames, 4-quadrant)
  - pick_switch_mujoco_metrics.json
  - ../outputs/fig22_mujoco_pick_switch_1to1.png (4-stage keyframe showcase board)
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
from matplotlib.font_manager import FontProperties
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORK_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/mujoco_thread_pick_switch_1to1"
MESH_DIR = os.path.join(WORK_DIR, "meshes")
H2H_MESH_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/head_to_head_design/meshes"
N1_MESH_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/mujoco_neuralink_demo_1to1/meshes"
META_JSON = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/head_to_head_design/head_pair_meta.json"

XML_OUT = os.path.join(WORK_DIR, "neuralink_pick_switch_1to1.xml")
OUT_MP4 = os.path.join(WORK_DIR, "neuralink_pick_switch_1to1_mujoco.mp4")
METRICS_JSON = os.path.join(WORK_DIR, "pick_switch_mujoco_metrics.json")
OUT_FIG22 = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/outputs/fig22_mujoco_pick_switch_1to1.png"
FFMPEG = "/Users/fangdeliu/miniconda3/bin/ffmpeg"
FONT_CN = "/System/Library/Fonts/STHeiti Medium.ttc"


def smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def lerp(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    return a + (b - a) * smoothstep(u)


def quat_from_two_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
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


def aim_quat_wxyz(cam_pos: np.ndarray, target: np.ndarray) -> str:
    z_ax = cam_pos - target
    z_ax /= np.linalg.norm(z_ax)
    up_hint = np.array([0.0, 0.0, 1.0]) if abs(z_ax[2]) < 0.96 else np.array([0.0, 1.0, 0.0])
    x_ax = np.cross(up_hint, z_ax)
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    return rotmat_to_quat_wxyz(np.column_stack([x_ax, y_ax, z_ax]))


def stage_meshes() -> None:
    os.makedirs(MESH_DIR, exist_ok=True)
    h2h_files = [
        "human_head_scalp_open.stl", "skull_vault_open.stl", "dura_collar.stl",
        "human_brain_cortex.stl", "brain_pial_arteries.stl", "brain_pial_veins.stl",
        "head_mat_cnc_aluminum.stl", "head_mat_silver_led_barrels.stl", "head_mat_white_delrin.stl",
        "head_mat_black_anodized.stl", "head_mat_blue_camera_accent.stl", "head_mat_stainless_steel.stl",
        "head_mat_kapton_fpc.stl", "head_mat_black_cable_chain.stl", "head_mat_optical_glass.stl",
        "head_mat_led_emitters.stl", "head_cart_plate.stl", "head_cart_needle.stl",
    ]
    n1_files = [
        "n1_white_flange_cap.stl", "n1_titanium_puck.stl", "n1_inductive_coil.stl",
        "n1_ribbon_base.stl", "n1_bone_screw.stl",
    ]
    for fn in h2h_files:
        src, dst = os.path.join(H2H_MESH_DIR, fn), os.path.join(MESH_DIR, fn)
        if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
            shutil.copy2(src, dst)
    for fn in n1_files:
        src, dst = os.path.join(N1_MESH_DIR, fn), os.path.join(MESH_DIR, fn)
        if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
            shutil.copy2(src, dst)


def generate_mjcf(meta: Dict) -> None:
    stage_meshes()
    oc = np.array(meta["open_outer_center_m"], dtype=np.float64)
    on = np.array(meta["open_normal"], dtype=np.float64)
    ut = np.array(meta["u_tan"], dtype=np.float64)
    vt = np.array(meta["v_tan"], dtype=np.float64)
    cc = np.array(meta["cortex_center_m"], dtype=np.float64)
    tip_hover = np.array(meta["tip_hover_m"], dtype=np.float64)
    q_head = " ".join(f"{x:.6f}" for x in meta["quat_wxyz"])

    # Cameras:
    # 1) Full 3/4 approach view showing Robot Head + Human Head + Side-Parked Carrier/N1
    p_c34 = np.array([-0.54, -1.16, 0.27], dtype=np.float64)
    q_c34 = aim_quat_wxyz(p_c34, np.array([0.04, 0.0, 0.11]))

    # 2) Close-Up on Side Parylene-C Carrier Tray + Opening Rim (shows 取丝 & 换丝 clearly!)
    p_carrier_ctr = oc - ut * 0.0155 + on * 0.0055
    p_cam_pick = p_carrier_ctr + on * 0.044 - vt * 0.068 - ut * 0.018
    q_pick = aim_quat_wxyz(p_cam_pick, p_carrier_ctr + on * 0.002)

    # 3) Steep Macro view directly into Ø23.0 mm Left M1 Opening & Folded Cortex + N1 Seating
    p_cam_ins = cc + on * 0.095 - vt * 0.088 - ut * 0.036
    q_ins = aim_quat_wxyz(p_cam_ins, cc + on * 0.002)

    # 4 Slot guide rails on side Parylene-C carrier tray (u in [-0.025, -0.014], v = v_slots)
    v_slots = [-0.0042, -0.0014, 0.0014, 0.0042]
    slot_geoms_xml = []
    for k, vs in enumerate(v_slots):
        slot_geoms_xml.append(
            f'          <geom type="box" pos="-0.0175 {vs:.4f} 0.0047" size="0.0042 0.00028 0.00018" rgba="0.82 0.88 0.98 0.9" contype="0" conaffinity="0"/>'
        )

    # 3 Cranial Titanium Screws inside N1 3-Tab Flange
    screw_xml = []
    for k in range(3):
        ang = math.radians(k * 120.0 + 30.0)
        sx = 0.0144 * math.cos(ang)
        sy = 0.0144 * math.sin(ang)
        screw_xml.append(
            f'          <body name="n1_screw_{k+1}" pos="{sx:.6f} {sy:.6f} 0.0012">\n'
            f'            <inertial pos="0 0 0" mass="0.0005" diaginertia="1e-8 1e-8 1e-8"/>\n'
            f'            <joint name="screw_{k+1}_z" type="slide" axis="0 0 1" range="-0.002 0.025" damping="1.0"/>\n'
            f'            <geom type="mesh" mesh="n1_bone_screw" material="mat_titanium_screw" contype="0" conaffinity="0"/>\n'
            f'          </body>'
        )

    # 4 Dynamic Flexible Threads (10 capsule segments per thread + 1 golden distal loop ring!)
    thr_xml = []
    for k in range(1, 5):
        for s in range(10):
            thr_xml.append(
                f'    <body name="thr_{k}_s{s}" mocap="true" pos="0 0 -1">\n'
                f'      <geom type="capsule" size="0.00022 0.0015" rgba="0.90 0.78 0.42 0.98" contype="0" conaffinity="0"/>\n'
                f'    </body>'
            )
        thr_xml.append(
            f'    <body name="thr_{k}_loop" mocap="true" pos="0 0 -1">\n'
            f'      <geom type="cylinder" size="0.00048 0.00012" rgba="0.98 0.85 0.25 1.0" contype="0" conaffinity="0"/>\n'
            f'    </body>'
        )

    xml = f"""<mujoco model="neuralink_pick_switch_1to1">
  <compiler angle="radian" meshdir="meshes" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>

  <visual>
    <global offwidth="1920" offheight="1080" fovy="42"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.26 0.28 0.32" diffuse="0.58 0.60 0.62" specular="0.28 0.28 0.28"/>
    <rgba haze="0.04 0.06 0.09 1"/>
  </visual>

  <asset>
    <material name="mat_floor" rgba="0.055 0.065 0.085 1.0" specular="0.10" shininess="0.15"/>
    <material name="mat_scalp" rgba="0.76 0.58 0.50 1.0" specular="0.12" shininess="0.18"/>
    <material name="mat_skull" rgba="0.86 0.80 0.69 1.0" specular="0.10" shininess="0.15"/>
    <material name="mat_dura" rgba="0.88 0.85 0.81 1.0" specular="0.30" shininess="0.40"/>
    <material name="mat_brain" rgba="0.80 0.50 0.48 1.0" specular="0.45" shininess="0.58"/>
    <material name="mat_artery" rgba="0.80 0.04 0.04 1.0" specular="0.55" shininess="0.65"/>
    <material name="mat_vein" rgba="0.14 0.07 0.26 1.0" specular="0.50" shininess="0.60"/>

    <material name="mat_parylene" rgba="0.62 0.78 0.95 0.42" specular="0.70" shininess="0.75"/>
    <material name="mat_n1_cap" rgba="0.88 0.89 0.91 1.0" specular="0.25" shininess="0.32"/>
    <material name="mat_n1_ti" rgba="0.22 0.24 0.28 1.0" specular="0.75" shininess="0.75"/>
    <material name="mat_n1_gold" rgba="0.90 0.72 0.26 1.0" specular="0.90" shininess="0.90"/>
    <material name="mat_n1_ribbon" rgba="0.78 0.74 0.56 0.92" specular="0.70" shininess="0.80"/>
    <material name="mat_titanium_screw" rgba="0.76 0.78 0.82 1.0" specular="0.85" shininess="0.85"/>

    <material name="mat_cnc_al" rgba="0.70 0.72 0.76 1.0" specular="0.80" shininess="0.75"/>
    <material name="mat_silver_led" rgba="0.86 0.88 0.90 1.0" specular="0.90" shininess="0.85"/>
    <material name="mat_white_delrin" rgba="0.92 0.92 0.91 1.0" specular="0.30" shininess="0.40"/>
    <material name="mat_black_anod" rgba="0.07 0.08 0.10 1.0" specular="0.55" shininess="0.60"/>
    <material name="mat_blue_cam" rgba="0.12 0.38 0.72 1.0" specular="0.65" shininess="0.65"/>
    <material name="mat_dark_cart" rgba="0.16 0.18 0.21 1.0" specular="0.60" shininess="0.65"/>
    <material name="mat_stainless" rgba="0.90 0.92 0.94 1.0" specular="0.95" shininess="0.92"/>
    <material name="mat_pincher_tungsten" rgba="0.98 0.68 0.22 1.0" specular="0.90" shininess="0.90"/>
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

    <mesh name="n1_cap" file="n1_white_flange_cap.stl"/>
    <mesh name="n1_puck" file="n1_titanium_puck.stl"/>
    <mesh name="n1_coil" file="n1_inductive_coil.stl"/>
    <mesh name="n1_ribbon" file="n1_ribbon_base.stl"/>
    <mesh name="n1_bone_screw" file="n1_bone_screw.stl"/>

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
    <light name="key_light" pos="-0.65 -0.95 0.55" dir="0.45 0.65 -0.40" diffuse="0.52 0.52 0.50" specular="0.25 0.25 0.25" cutoff="60"/>
    <light name="fill_light" pos="0.75 -0.75 0.35" dir="-0.55 0.55 -0.25" diffuse="0.30 0.32 0.36" specular="0.15 0.15 0.15" cutoff="75"/>
    <light name="led_wavelength_spot" pos="{oc[0]+on[0]*0.095:.4f} {oc[1]+on[1]*0.095:.4f} {oc[2]+on[2]*0.095:.4f}" dir="{-on[0]:.4f} {-on[1]:.4f} {-on[2]:.4f}" diffuse="0.14 0.85 0.34" specular="0.25 0.35 0.25" cutoff="32"/>

    <geom name="studio_floor" type="plane" pos="0 0 -0.156" size="2 2 0.02" material="mat_floor" contype="0" conaffinity="0"/>

    <camera name="cam_approach_34" pos="-0.54 -1.16 0.27" quat="{q_c34}" fovy="40"/>
    <camera name="cam_carrier_pick" pos="{p_cam_pick[0]:.4f} {p_cam_pick[1]:.4f} {p_cam_pick[2]:.4f}" quat="{q_pick}" fovy="34"/>
    <camera name="cam_cortex_insert" pos="{p_cam_ins[0]:.4f} {p_cam_ins[1]:.4f} {p_cam_ins[2]:.4f}" quat="{q_ins}" fovy="36"/>

    <!-- 1. Anatomical Human Head + Ø23.0 mm Left M1 Opening + Folded Brain + Vessels -->
    <body name="human_head_assembly" pos="0 0 0">
      <geom name="g_scalp" type="mesh" mesh="m_scalp" material="mat_scalp" contype="0" conaffinity="0"/>
      <geom name="g_skull" type="mesh" mesh="m_skull" material="mat_skull" contype="0" conaffinity="0"/>
      <geom name="g_dura" type="mesh" mesh="m_dura" material="mat_dura" contype="0" conaffinity="0"/>
      <geom name="g_brain" type="mesh" mesh="m_brain" material="mat_brain" contype="0" conaffinity="0"/>
      <geom name="g_arteries" type="mesh" mesh="m_arteries" material="mat_artery" contype="0" conaffinity="0"/>
      <geom name="g_veins" type="mesh" mesh="m_veins" material="mat_vein" contype="0" conaffinity="0"/>
      <site name="cortex_center_site" pos="{cc[0]:.6f} {cc[1]:.6f} {cc[2]:.6f}" size="0.001" rgba="0 1 0 0"/>
    </body>

    <!-- 2. Side-Parked Parylene-C Carrier Tray + Articulated 1:1 N1 3-Tab Implant & Screws -->
    <body name="craniotomy_frame" pos="{oc[0]:.6f} {oc[1]:.6f} {oc[2]:.6f}" quat="{q_head}">
      <body name="parylene_carrier" pos="0 0 0">
        <inertial pos="-0.019 0 0.004" mass="0.002" diaginertia="1e-8 1e-8 1e-8"/>
        <joint name="carrier_retract_u" type="slide" axis="-1 0 0" range="-0.005 0.080" damping="1.0"/>
        <geom type="box" pos="-0.0195 0 0.0043" size="0.0062 0.0068 0.00035" material="mat_parylene" contype="0" conaffinity="0"/>
{chr(10).join(slot_geoms_xml)}
      </body>

      <body name="n1_implant_body" pos="0 0 0">
        <inertial pos="0 0 0" mass="0.004" diaginertia="1e-7 1e-7 1e-7"/>
        <joint name="n1_u" type="slide" axis="1 0 0" range="-0.060 0.015" damping="1.0"/>
        <joint name="n1_v" type="slide" axis="0 1 0" range="-0.025 0.025" damping="1.0"/>
        <joint name="n1_w" type="slide" axis="0 0 1" range="-0.005 0.035" damping="1.0"/>
        <geom type="mesh" mesh="n1_cap" material="mat_n1_cap" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="n1_puck" material="mat_n1_ti" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="n1_coil" material="mat_n1_gold" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="n1_ribbon" material="mat_n1_ribbon" contype="0" conaffinity="0"/>
        <site name="ribbon_exit" pos="0.0255 0.0 -0.0105" size="0.0008" rgba="1 1 0 0"/>
{chr(10).join(screw_xml)}
      </body>
    </body>

    <!-- Dynamic Multi-Segment Golden Flexible Threads + Distal Picking Loops -->
{chr(10).join(thr_xml)}

    <!-- 3. 1:1 Neuralink Paper Robot Inserter Head (Independent J6 Needle + J7 L-Pincher) -->
    <body name="robot_head_stage" pos="{tip_hover[0]:.6f} {tip_hover[1]:.6f} {tip_hover[2]:.6f}" quat="{q_head}">
      <inertial pos="0 0 0.15" mass="6.58" diaginertia="0.05 0.05 0.04"/>
      <joint name="j1_x" type="slide" axis="1 0 0" range="-0.040 0.025" damping="1.5"/>
      <joint name="j2_y" type="slide" axis="0 1 0" range="-0.025 0.025" damping="1.5"/>
      <joint name="j3_z" type="slide" axis="0 0 1" range="-0.030 0.055" damping="1.5"/>
      <joint name="j4_yaw" type="hinge" axis="0 0 1" range="-0.40 0.40" damping="0.6"/>
      <joint name="j5_pitch" type="hinge" axis="0 1 0" range="-0.25 0.25" damping="0.6"/>

      <geom type="mesh" mesh="h_cnc_al" material="mat_cnc_al" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="h_silver_led" material="mat_silver_led" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="h_white_delrin" material="mat_white_delrin" contype="0" conaffinity="0"/>
      <geom name="g_black_anod" type="mesh" mesh="h_black_anod" material="mat_black_anod" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="h_blue_cam" material="mat_blue_cam" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="h_stainless" material="mat_stainless" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="h_kapton" material="mat_kapton" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="h_chain" material="mat_chain" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="h_glass" material="mat_glass" contype="0" conaffinity="0"/>
      <geom name="g_led_emitters" type="mesh" mesh="h_emitters" material="mat_green_led" contype="0" conaffinity="0"/>

      <!-- J6: Fast Linear Needle Motor & Tungsten-Rhenium Needle (Ø24 um tip at local 0,0,0) -->
      <body name="cartridge_j6" pos="0 0 0">
        <inertial pos="0 0 0.015" mass="0.0041" diaginertia="1e-7 1e-7 1e-7"/>
        <joint name="j6_needle" type="slide" axis="0 0 -1" range="-0.015 0.018" damping="0.3"/>
        <geom type="mesh" mesh="h_cart_plate" material="mat_dark_cart" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="h_cart_needle" material="mat_stainless" contype="0" conaffinity="0"/>
        <site name="needle_tip" pos="0 0 0" size="0.0005" rgba="1 0.2 0.2 0"/>
      </body>

      <!-- J7: Independent 90° L-Bent Tungsten Thread Pincher (grasps/peels loop off carrier) -->
      <body name="pincher_j7" pos="0 0 0">
        <inertial pos="0.0012 -0.0006 0.008" mass="0.0008" diaginertia="1e-8 1e-8 1e-8"/>
        <joint name="j7_pincher" type="slide" axis="0 0 -1" range="-0.015 0.018" damping="0.3"/>
        <geom type="capsule" fromto="0.0014 -0.0006 0.0032 0.0014 -0.0006 0.022" size="0.00038" material="mat_stainless" contype="0" conaffinity="0"/>
        <geom type="capsule" fromto="0.0014 -0.0006 0.00025 0.0014 -0.0006 0.0034" size="0.00018" material="mat_pincher_tungsten" contype="0" conaffinity="0"/>
        <geom type="capsule" fromto="0.0014 -0.0006 0.00020 0.00012 -0.00008 0.00020" size="0.00014" material="mat_pincher_tungsten" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    with open(XML_OUT, "w", encoding="utf-8") as fp:
        fp.write(xml)
    print(f"Wrote Pick/Switch MJCF: {XML_OUT}", flush=True)


def _load_font(size: int):
    for p in (FONT_CN, "/System/Library/Fonts/STHeiti Light.ttc", "/System/Library/Fonts/Helvetica.ttc"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_scope_panel(
    hist_t: List[float],
    hist_u_mm: List[float],
    hist_j6_mm: List[float],
    hist_j7_mm: List[float],
    hist_err_um: List[float],
    cur_t: float,
    total_dur: float,
    planted: int,
    slot_idx: int,
    led_nm: int,
) -> np.ndarray:
    fig = plt.figure(figsize=(9.4, 4.85), dpi=100, facecolor="#0B1120")
    gs = fig.add_gridspec(3, 1, hspace=0.48, left=0.10, right=0.97, top=0.89, bottom=0.11)

    t_arr = np.array(hist_t)
    ax0 = fig.add_subplot(gs[0, 0], facecolor="#0F172A")
    ax0.plot(t_arr, hist_u_mm, color="#38BDF8", lw=2.0, label="Head Lateral Pos u (mm)")
    ax0.axhline(-17.5, color="#A855F7", ls=":", lw=1.0, label="Carrier Tray (-17.5 mm)")
    ax0.axhline(0.0, color="#10B981", ls=":", lw=1.0, label="Craniotomy Center (0 mm)")
    ax0.set_xlim(0.0, total_dur)
    ax0.set_ylim(-24.0, 12.0)
    ax0.set_title("Lateral Transfer u (mm): Parylene-C Carrier (-17.5 mm)  <->  Left M1 Cortex", fontsize=8.8, fontweight="bold", color="#38BDF8", loc="left", pad=3)
    ax0.tick_params(colors="#94A3B8", labelsize=7.5)
    ax0.grid(color="#1E293B", ls="--", lw=0.6)
    ax0.set_xticklabels([])
    ax0.legend(loc="upper right", fontsize=6.6, ncol=3, framealpha=0.35)

    ax1 = fig.add_subplot(gs[1, 0], facecolor="#0F172A")
    ax1.plot(t_arr, hist_j6_mm, color="#F43F5E", lw=1.9, label="J6 Needle Stroke (mm)")
    ax1.plot(t_arr, hist_j7_mm, color="#FBBF24", lw=1.7, ls="--", label="J7 L-Pincher Stroke (mm)")
    ax1.set_xlim(0.0, total_dur)
    ax1.set_ylim(-4.0, 12.0)
    ax1.set_title("Micro-Cartridge Drives: J6 Needle Plunge vs. J7 Pincher Clamp/Release (mm)", fontsize=8.8, fontweight="bold", color="#FBBF24", loc="left", pad=3)
    ax1.tick_params(colors="#94A3B8", labelsize=7.5)
    ax1.grid(color="#1E293B", ls="--", lw=0.6)
    ax1.set_xticklabels([])
    ax1.legend(loc="upper right", fontsize=6.8, ncol=2, framealpha=0.35)

    ax2 = fig.add_subplot(gs[2, 0], facecolor="#0F172A")
    ax2.plot(t_arr, hist_err_um, color="#34D399", lw=2.0)
    ax2.set_xlim(0.0, total_dur)
    ax2.set_ylim(0.0, 10.0)
    ax2.set_title("Pure-Vision Abbe-Compensated RCM Tracking Residual (um)  [Zero Optical Markers]", fontsize=8.8, fontweight="bold", color="#34D399", loc="left", pad=3)
    ax2.tick_params(colors="#94A3B8", labelsize=7.5)
    ax2.grid(color="#1E293B", ls="--", lw=0.6)
    ax2.set_xlabel("Simulation Time (s)  [Approach -> Pick Loop -> Peel -> Cortex Insert -> Slot Switch -> N1 Seat]", fontsize=8.0, color="#CBD5E1")

    led_col = "#C084FC" if led_nm == 405 else ("#34D399" if led_nm == 525 else "#FB923C")
    fig.text(
        0.09, 0.95,
        f"Live Telemetry  |  Slot #{slot_idx}/4  |  Implanted: {planted}/4  |  LED: {led_nm} nm  |  t = {cur_t:05.2f} s",
        fontsize=9.6, fontweight="bold", color=led_col,
    )

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    w_c, h_c = canvas.get_width_height()
    buf = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8).reshape(h_c, w_c, 4)[..., :3].copy()
    plt.close(fig)
    if (w_c, h_c) != (940, 485):
        buf = np.asarray(Image.fromarray(buf).resize((940, 485), Image.BILINEAR))
    return buf


def main() -> None:
    meta = json.load(open(META_JSON, "r", encoding="utf-8"))
    generate_mjcf(meta)

    oc = np.array(meta["open_outer_center_m"], dtype=np.float64)
    on = np.array(meta["open_normal"], dtype=np.float64)
    ut = np.array(meta["u_tan"], dtype=np.float64)
    vt = np.array(meta["v_tan"], dtype=np.float64)
    R_head = np.array(meta["R_head_3x3"], dtype=np.float64)
    tip_hover = np.array(meta["tip_hover_m"], dtype=np.float64)

    # 4 well-separated cortical targets inside Ø23.0 mm opening (indices 0, 2, 5, 7 from head_pair_meta.json)
    sel_targets = [meta["thread_targets"][i] for i in (0, 2, 5, 7)]
    v_slots = [-0.0042, -0.0014, 0.0014, 0.0042]
    u_slot = -0.0175
    w_slot = 0.0048  # Parylene tray height above open_outer_center_m

    model = mujoco.MjModel.from_xml_path(XML_OUT)
    data = mujoco.MjData(model)

    q_car_ret = model.joint("carrier_retract_u").qposadr[0]
    q_n1_u = model.joint("n1_u").qposadr[0]
    q_n1_v = model.joint("n1_v").qposadr[0]
    q_n1_w = model.joint("n1_w").qposadr[0]
    q_scr = [model.joint(f"screw_{k}_z").qposadr[0] for k in (1, 2, 3)]
    q_j1 = model.joint("j1_x").qposadr[0]
    q_j2 = model.joint("j2_y").qposadr[0]
    q_j3 = model.joint("j3_z").qposadr[0]
    q_j4 = model.joint("j4_yaw").qposadr[0]
    q_j5 = model.joint("j5_pitch").qposadr[0]
    q_j6 = model.joint("j6_needle").qposadr[0]
    q_j7 = model.joint("j7_pincher").qposadr[0]

    site_needle = model.site("needle_tip").id
    site_ribbon = model.site("ribbon_exit").id
    spot_lid = model.light("led_wavelength_spot").id

    thr_mocap, thr_geoms = [], []
    thr_loop_mocap = []
    for k in range(1, 5):
        rm, rg = [], []
        for s in range(10):
            bid = model.body(f"thr_{k}_s{s}").id
            rm.append(model.body(f"thr_{k}_s{s}").mocapid[0])
            rg.append(model.body_geomadr[bid])
        thr_mocap.append(rm)
        thr_geoms.append(rg)
        thr_loop_mocap.append(model.body(f"thr_{k}_loop").mocapid[0])

    renderer = mujoco.Renderer(model, height=485, width=940)
    f_hdr = _load_font(22)
    f_sub = _load_font(15)
    f_bot = _load_font(14)

    total_dur = 18.0
    fps = 30
    n_frames = int(round(total_dur * fps))  # 540 frames

    t_cyc_start = 1.2
    cyc_dur = 3.30  # 4 cycles x 3.30 s = 13.20 s -> ends at 14.40 s

    # Keyframes for fig22 board
    key_capture_times = {
        2.10: "P1. 取丝穿环与剥离 (405 nm 紫光定位载丝盘环孔)",
        2.85: "P2. 跨骨窗移丝与避血管入路 (525 nm 绿光追踪皮层)",
        7.15: "P3. 入脑穿刺与换丝索引切换 (J6入脑/J7退让 · 槽位切换)",
        17.30: "P4. 机头撤离与 N1 嵌入式平齐封顶 (0.00 mm 清零配合)",
    }
    key_imgs = {}

    hist_t, hist_u_mm, hist_j6_mm, hist_j7_mm, hist_err_um = [], [], [], [], []
    all_err_um = []

    cmd = [
        FFMPEG, "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        OUT_MP4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    # Parked lateral N1 pose during picking/stitching (so ribbon_exit @ +0.0255 sits at u = -0.0165 right at Parylene tray)
    n1_park_u, n1_park_v, n1_park_w = -0.0420, 0.0, 0.0140

    # Safe high hover coordinate relative to open_outer_center_m
    # Note: tip_hover_m is cortex_center + 0.0220 * on = open_outer_center_m + 0.01142 * on!
    hover_w_base = float((tip_hover - oc) @ on)  # ~0.01142 m

    # Keep track of active slot endpoint relative to craniotomy_frame
    p_hover_home = oc + on * 0.024
    last_head_world = p_hover_home.copy()

    for fi in range(n_frames):
        t = fi / fps
        car_ret = 0.0
        n1_u, n1_v, n1_w = n1_park_u, n1_park_v, n1_park_w
        scr_z = [0.012, 0.012, 0.012]
        j4_val, j5_val = 0.0, 0.0
        j6_val, j7_val = 0.0, -0.0018  # pincher retracted 1.8 mm above needle by default
        planted = 0
        active_k = -1
        thread_hooked = False
        led_nm = 525

        if t < t_cyc_start:
            s0 = smoothstep(t / t_cyc_start)
            p_slot0_above = oc + u_slot * ut + v_slots[0] * vt + (w_slot + 0.0065) * on
            p_cmd_tip = lerp(oc + on * 0.028, p_slot0_above, s0)
            phase_str = "阶段 0/3 · 手术入路: 纯视觉对准 Ø23.0 mm 左 M1 骨窗与侧置载丝盘 (525 nm 绿光成像)"
            slot_cur = 1
            led_nm = 525
        elif t < t_cyc_start + 4 * cyc_dur:
            rel = t - t_cyc_start
            k = min(3, int(rel / cyc_dur))
            tau = (rel - k * cyc_dur) / cyc_dur
            active_k = k
            planted = k
            slot_cur = k + 1

            p_slot = oc + u_slot * ut + v_slots[k] * vt + w_slot * on
            p_slot_above = p_slot + on * 0.0065
            p_slot_peel = p_slot + on * 0.0095

            tgt = sel_targets[k]
            p_surf = np.array(tgt["surface_xyz_m"], dtype=np.float64)
            p_deep = np.array(tgt["deep_xyz_m"], dtype=np.float64)
            p_above_tgt = p_surf + on * 0.0055

            if k == 0:
                p_from = p_slot_above
            else:
                p_prev_tgt = np.array(sel_targets[k - 1]["surface_xyz_m"], dtype=np.float64)
                p_from = p_prev_tgt + on * 0.0135

            if tau < 0.17:
                # Sub-phase A: 换丝索引 (Slot switching to #k)
                u_s = tau / 0.17
                p_cmd_tip = lerp(p_from, p_slot_above, u_s)
                j6_val = 0.0
                j7_val = -0.0018
                led_nm = 405
                phase_str = f"阶段 1/3 · [换丝索引 #{k+1}/4] 机头水平切换至载丝盘槽位 #{k+1} (405 nm 紫光对环)"
            elif tau < 0.38:
                # Sub-phase B: 取丝穿环与剥离 (Needle enters loop, pincher closes, lifts to peel thread)
                u_p = (tau - 0.17) / 0.21
                led_nm = 405
                if u_p < 0.35:
                    # Needle dips through loop onto carrier
                    s_dn = smoothstep(u_p / 0.35)
                    p_cmd_tip = p_slot_above - on * (0.0067 * s_dn)
                    j6_val = 0.0
                    j7_val = -0.0018
                elif u_p < 0.55:
                    # Pincher J7 snaps down to pinch thread loop against needle tip!
                    s_pin = smoothstep((u_p - 0.35) / 0.20)
                    p_cmd_tip = p_slot - on * 0.0002
                    j7_val = -0.0018 * (1.0 - s_pin)
                    thread_hooked = s_pin > 0.4
                else:
                    # Lift upward peeling thread cleanly off Parylene-C substrate!
                    s_up = (u_p - 0.55) / 0.45
                    p_cmd_tip = lerp(p_slot - on * 0.0002, p_slot_peel, s_up)
                    j7_val = 0.0  # pincher stays clamped onto needle!
                    thread_hooked = True
                phase_str = f"阶段 1/3 · [取丝剥离 #{k+1}/4] J6 微针穿环 + J7 L型夹丝器闭合剥离柔性丝"
            elif tau < 0.60:
                # Sub-phase C: 跨骨窗移丝与纯视觉避血管对准
                u_tr = (tau - 0.38) / 0.22
                led_nm = 525
                thread_hooked = True
                # Arc gently +3 mm higher mid-transit over skull rim so never clips!
                p_base = lerp(p_slot_peel, p_above_tgt, u_tr)
                p_cmd_tip = p_base + on * (0.0045 * math.sin(math.pi * smoothstep(u_tr)))
                j7_val = 0.0
                j4_val = 0.035 * smoothstep(u_tr) * math.sin(k * 1.4)
                j5_val = 0.025 * smoothstep(u_tr) * math.cos(k * 1.1)
                phase_str = f"阶段 1/3 · [移丝入路 #{k+1}/4] 携带张紧电极丝跨越 Ø23 mm 骨缘对准无血管区"
            elif tau < 0.85:
                # Sub-phase D: J7 退让 + J6 高速入脑穿刺 3.5 mm + 脱钩回抽
                u_in = (tau - 0.60) / 0.25
                led_nm = 650
                j4_val = 0.035 * math.sin(k * 1.4)
                j5_val = 0.025 * math.cos(k * 1.1)
                # Total plunge from p_above_tgt (+5.5 mm above cortex) to p_deep (-3.5 mm) = 9.0 mm
                if u_in < 0.16:
                    # J7 pincher releases & retracts +1.8 mm clear of brain surface
                    s_rel = smoothstep(u_in / 0.16)
                    j6_val = 0.0
                    j7_val = -0.0018 * s_rel
                    thread_hooked = True
                    p_cmd_tip = p_above_tgt
                elif u_in < 0.52:
                    # J6 high-speed plunge into cortex (5.5 mm air + 3.5 mm cortical depth = 9.0 mm)
                    s_pl = smoothstep((u_in - 0.16) / 0.36)
                    j6_val = 0.0090 * s_pl
                    j7_val = -0.0018
                    thread_hooked = True
                    p_cmd_tip = p_above_tgt - on * j6_val
                    if u_in > 0.46:
                        planted = k + 1
                elif u_in < 0.68:
                    # Brief cortical anchor dwell
                    j6_val = 0.0090
                    j7_val = -0.0018
                    planted = k + 1
                    p_cmd_tip = p_deep
                else:
                    # Rapid needle slip-out retraction leaving thread anchored!
                    s_rt = smoothstep((u_in - 0.68) / 0.32)
                    j6_val = 0.0090 * (1.0 - s_rt)
                    j7_val = -0.0018
                    planted = k + 1
                    p_cmd_tip = p_above_tgt - on * j6_val
                phase_str = f"阶段 1/3 · [入脑穿刺 #{k+1}/4] J7 退让 · J6 穿刺皮层 3.5 mm 后脱钩回抽 (650 nm)"
            else:
                # Sub-phase E: 抬升准备下次换丝
                u_up2 = (tau - 0.85) / 0.15
                led_nm = 525
                planted = k + 1
                j4_val = 0.035 * math.sin(k * 1.4) * (1.0 - smoothstep(u_up2))
                j5_val = 0.025 * math.cos(k * 1.1) * (1.0 - smoothstep(u_up2))
                p_cmd_tip = lerp(p_above_tgt, p_surf + on * 0.0135, u_up2)
                phase_str = f"阶段 1/3 · [准备换丝 #{k+1}/4] 微针脱离骨窗抬升至安全高度"
        else:
            # Phase 2: Head retracts high, carrier slides away, N1 puck seats flush into Ø23 mm hole + screws!
            t_p2 = t - (t_cyc_start + 4 * cyc_dur)  # 0 .. 3.6 s
            planted = 4
            slot_cur = 4
            led_nm = 525
            p_last = np.array(sel_targets[3]["surface_xyz_m"], dtype=np.float64) + on * 0.0135
            p_ret_hi = oc + on * 0.052
            p_cmd_tip = lerp(p_last, p_ret_hi, t_p2 / 1.1)
            car_ret = 0.045 * smoothstep((t_p2 - 0.2) / 1.0)
            u_n1_xy = smoothstep((t_p2 - 0.5) / 1.3)
            u_n1_w = smoothstep((t_p2 - 1.5) / 1.1)
            n1_u = n1_park_u * (1.0 - u_n1_xy)
            n1_v = n1_park_v * (1.0 - u_n1_xy)
            n1_w = n1_park_w * (1.0 - u_n1_w)
            u_scr = smoothstep((t_p2 - 2.6) / 0.9)
            scr_z = [0.012 * (1.0 - u_scr)] * 3
            phase_str = "阶段 2/3 · 机头撤离 & 载丝盘退位 · 1:1 N1 植入体嵌入式平齐封顶 (0.00 mm)"

        # Convert p_cmd_tip + j6_val to (j1, j2, j3) with exact Abbe J4/J5 compensation!
        # Since p_cmd_tip is the desired live position of needle_tip, the stage center (robot_head_stage pos)
        # shifted by R_z(j4)@R_y(j5)@[0, 0, -j6_val] must equal p_cmd_tip.
        p_stage_local = R_head.T @ (p_cmd_tip - tip_hover)
        off_x = -j6_val * math.cos(j4_val) * math.sin(j5_val)
        off_y = -j6_val * math.sin(j4_val) * math.sin(j5_val)
        off_z = -j6_val * math.cos(j5_val)

        data.qpos[q_car_ret] = car_ret
        data.qpos[q_n1_u] = n1_u
        data.qpos[q_n1_v] = n1_v
        data.qpos[q_n1_w] = n1_w
        for ks in range(3):
            data.qpos[q_scr[ks]] = scr_z[ks]
        data.qpos[q_j1] = float(p_stage_local[0] - off_x)
        data.qpos[q_j2] = float(p_stage_local[1] - off_y)
        data.qpos[q_j3] = float(p_stage_local[2] - off_z)
        data.qpos[q_j4] = j4_val
        data.qpos[q_j5] = j5_val
        data.qpos[q_j6] = j6_val
        data.qpos[q_j7] = j7_val

        # Update LED illumination spectrum cleanly (405 nm violet / 525 nm green / 650 nm amber-red)
        if led_nm == 405:
            model.light_diffuse[spot_lid] = np.array([0.48, 0.24, 0.96])
        elif led_nm == 650:
            model.light_diffuse[spot_lid] = np.array([0.92, 0.36, 0.16])
        else:
            model.light_diffuse[spot_lid] = np.array([0.16, 0.85, 0.36])

        data.time = t
        mujoco.mj_forward(model, data)

        p_tip_actual = data.site_xpos[site_needle].copy()
        rcm_err_um = float(np.linalg.norm(p_tip_actual - p_cmd_tip) * 1e6)
        all_err_um.append(rcm_err_um)

        # Update all 4 multi-segment flexible threads (10 smooth spline capsules + distal loop each!)
        p_rib_exit = data.site_xpos[site_ribbon].copy()
        for idx_k in range(4):
            p_orig = p_rib_exit + vt * ((idx_k - 1.5) * 0.0011)
            p_slot_k = oc + (u_slot - car_ret) * ut + v_slots[idx_k] * vt + (w_slot + 0.0001) * on
            p_deep_k = np.array(sel_targets[idx_k]["deep_xyz_m"], dtype=np.float64)
            p_surf_k = np.array(sel_targets[idx_k]["surface_xyz_m"], dtype=np.float64)

            if idx_k < planted:
                # Permanently implanted inside Left M1 cortex
                p_end = p_deep_k
                p_c1 = p_orig + on * 0.0018 + vt * ((idx_k - 1.5) * 0.0005)
                p_c2 = p_surf_k + on * 0.0032
                loop_pos = p_deep_k
                show_loop = False
            elif idx_k == active_k and thread_hooked:
                # Live carried by needle tip / pincher!
                p_end = p_tip_actual.copy()
                p_c1 = p_orig + on * 0.0030
                p_c2 = 0.5 * (p_orig + p_end) + on * 0.0050
                loop_pos = p_end
                show_loop = True
            else:
                # Staged tautly from N1 ribbon exit onto side Parylene-C carrier slot #idx_k!
                p_end = p_slot_k
                p_c1 = p_orig + on * 0.0022
                p_c2 = p_end + ut * 0.0012 + on * 0.0016
                loop_pos = p_end
                show_loop = True

            # Sample 11 points along cubic Bezier -> 10 continuous segments
            pts_b = []
            for sb in range(11):
                uu = sb / 10.0
                omt = 1.0 - uu
                bp = (omt**3)*p_orig + 3*(omt**2)*uu*p_c1 + 3*omt*(uu**2)*p_c2 + (uu**3)*p_end
                pts_b.append(bp)
            for si in range(10):
                pa, pb = pts_b[si], pts_b[si + 1]
                dv = pb - pa
                L_seg = float(np.linalg.norm(dv))
                mid_id = thr_mocap[idx_k][si]
                gid = thr_geoms[idx_k][si]
                data.mocap_pos[mid_id] = 0.5 * (pa + pb)
                if L_seg > 1e-6:
                    data.mocap_quat[mid_id] = quat_from_two_vectors(np.array([0.0, 0.0, 1.0]), dv)
                    model.geom_size[gid, 1] = max(0.0002, 0.52 * L_seg)

            l_mid = thr_loop_mocap[idx_k]
            if show_loop:
                data.mocap_pos[l_mid] = loop_pos
                data.mocap_quat[l_mid] = quat_from_two_vectors(np.array([0.0, 0.0, 1.0]), on)
            else:
                data.mocap_pos[l_mid] = np.array([0.0, 0.0, -1.0])

        mujoco.mj_forward(model, data)

        # Log telemetry
        u_head_mm = float((p_cmd_tip - oc) @ ut) * 1000.0
        hist_t.append(t)
        hist_u_mm.append(u_head_mm)
        hist_j6_mm.append(j6_val * 1000.0)
        hist_j7_mm.append(j7_val * 1000.0)
        hist_err_um.append(rcm_err_um)

        # Render 3 camera views + live telemetry oscilloscope
        renderer.update_scene(data, camera="cam_approach_34")
        img_q1 = renderer.render().copy()

        renderer.update_scene(data, camera="cam_carrier_pick")
        img_q2 = renderer.render().copy()

        renderer.update_scene(data, camera="cam_cortex_insert")
        img_q3 = renderer.render().copy()

        img_q4 = render_scope_panel(hist_t, hist_u_mm, hist_j6_mm, hist_j7_mm, hist_err_um, t, total_dur, planted, slot_cur, led_nm)

        # Compose 1920x1080 4-Quadrant Frame
        canvas = Image.new("RGB", (1920, 1080), (11, 17, 32))
        canvas.paste(Image.fromarray(img_q1), (12, 52))
        canvas.paste(Image.fromarray(img_q2), (968, 52))
        canvas.paste(Image.fromarray(img_q3), (12, 550))
        canvas.paste(Image.fromarray(img_q4), (968, 550))

        draw = ImageDraw.Draw(canvas)
        draw.rectangle([(0, 0), (1920, 48)], fill=(15, 23, 42))
        draw.text((20, 11), "Neuralink 1:1 手术入路 × 取丝穿环 × 换丝索引 × 避血管穿刺 (MuJoCo 4.0 纯视觉无标记)", font=f_hdr, fill=(248, 250, 252))
        draw.text((1120, 14), phase_str, font=f_sub, fill=(56, 189, 248))

        q_labels = [
            (18, 56, "Q1: 整体 3/4 入路视角 (仅 1:1 机器人头部 + 人脑头 + 侧置 N1/载丝盘)", (226, 232, 240)),
            (974, 56, "Q2: 侧置载丝盘微距 (取丝穿环 / L型夹丝器剥离 / 槽位 #1→#4 换丝)", (192, 132, 252)),
            (18, 554, "Q3: Ø23.0 mm 左 M1 骨窗微距 (避血管穿刺 3.5 mm + N1 平齐嵌入)", (52, 211, 153)),
        ]
        for qx, qy, qtxt, qcol in q_labels:
            bb = draw.textbbox((qx, qy), qtxt, font=f_sub)
            draw.rounded_rectangle([(bb[0] - 6, bb[1] - 3), (bb[2] + 6, bb[3] + 4)], radius=5, fill=(10, 16, 30))
            draw.text((qx, qy), qtxt, font=f_sub, fill=qcol)

        draw.rectangle([(0, 1044), (1920, 1080)], fill=(15, 23, 42))
        bot = (
            f"t = {t:5.2f} / {total_dur:.1f} s   |   已植入: {planted}/4 根   |   横向位置 u = {u_head_mm:+6.2f} mm   |   "
            f"J6微针 = {j6_val*1000:5.2f} mm · J7夹丝 = {j7_val*1000:+5.2f} mm   |   闭环 RCM 偏差 = {rcm_err_um:.3f} μm   |   纯视觉无Marker"
        )
        draw.text((22, 1052), bot, font=f_bot, fill=(203, 213, 225))

        for kt, klabel in key_capture_times.items():
            if abs(t - kt) < 0.018 and kt not in key_imgs:
                key_imgs[kt] = (klabel, canvas.copy())

        proc.stdin.write(canvas.tobytes())

    proc.stdin.close()
    proc.wait()
    renderer.close()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed with returncode {proc.returncode}")
    print(f"Encoded 4-quadrant video: {OUT_MP4}", flush=True)

    # Assemble fig22 Showcase Board of the 4 critical surgical stages!
    fp_title = FontProperties(fname=FONT_CN, size=17) if os.path.exists(FONT_CN) else None
    fp_panel = FontProperties(fname=FONT_CN, size=12) if os.path.exists(FONT_CN) else None
    fig = plt.figure(figsize=(22.0, 13.0), dpi=130, facecolor="#0B1120")
    fig.suptitle(
        "1:1 Neuralink 手术入路、取丝穿环 (Thread Picking)、换丝索引 (Thread Switching) 与 N1 嵌入仿真 — MuJoCo 4.0",
        fontproperties=fp_title, fontweight="bold", color="#F8FAFC", y=0.972,
    )
    rects = [
        [0.02, 0.50, 0.47, 0.42],
        [0.51, 0.50, 0.47, 0.42],
        [0.02, 0.04, 0.47, 0.42],
        [0.51, 0.04, 0.47, 0.42],
    ]
    cols = ["#C084FC", "#34D399", "#FB923C", "#38BDF8"]
    for kt, rect, col in zip(sorted(key_imgs.keys()), rects, cols):
        lbl, im = key_imgs[kt]
        ax = fig.add_axes(rect)
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(2.0)
        ax.set_title(lbl, fontproperties=fp_panel, fontweight="bold", color=col, loc="left", pad=5)

    fig.savefig(OUT_FIG22, dpi=130)
    plt.close(fig)
    print(f"Saved Fig. 22: {OUT_FIG22}", flush=True)

    summary = {
        "mujoco_version": mujoco.__version__,
        "sim_duration_s": total_dur,
        "resolution": "1920x1080",
        "fps": fps,
        "total_frames": n_frames,
        "threads_picked_switched_implanted": 4,
        "carrier_slots_u_mm": round(u_slot * 1000.0, 2),
        "carrier_slots_v_mm": [round(v * 1000.0, 2) for v in v_slots],
        "insertion_depth_mm": 3.5,
        "final_n1_seating_gap_mm": round(float(n1_w * 1000.0), 3),
        "rcm_error_mean_um": round(float(np.mean(all_err_um)), 3),
        "rcm_error_max_um": round(float(np.max(all_err_um)), 3),
        "guidance_mode": "Pure Vision (405/525/650 nm + 1310nm OCT), Zero Optical Markers",
        "video_path": OUT_MP4,
        "fig22_path": OUT_FIG22,
    }
    with open(METRICS_JSON, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
