"""Generate `neuralink_demo_1to1.xml` with exact coordinate alignment from `craniotomy_meta.json`."""

from __future__ import annotations

import json
import math
import os
import numpy as np

DEMO_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/mujoco_neuralink_demo_1to1"
META_JSON = os.path.join(DEMO_DIR, "craniotomy_meta.json")
XML_OUT = os.path.join(DEMO_DIR, "neuralink_demo_1to1.xml")


def rotmat_to_quat_wxyz(R: np.ndarray) -> str:
    """Convert 3x3 orthogonal rotation matrix to MuJoCo `(w, x, y, z)` quaternion string."""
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
    return f"{w:.6f} {x:.6f} {y:.6f} {z:.6f}"


def main() -> None:
    meta = json.load(open(META_JSON, "r", encoding="utf-8"))
    oc = np.array(meta["open_center_m"], dtype=np.float64)
    on = np.array(meta["open_normal"], dtype=np.float64)
    ut = np.array(meta["u_tan"], dtype=np.float64)
    vt = np.array(meta["v_tan"], dtype=np.float64)
    R_cran = np.column_stack([ut, vt, on])
    quat_cran = rotmat_to_quat_wxyz(R_cran)

    # Head center in world frame: (0.0, 0.02, 0.865)
    head_pos = np.array([0.0, 0.02, 0.865])
    oc_world = head_pos + oc

    # Dynamic Mocap Thread bodies (8 threads x 4 curved capsule segments each = 32 smooth flexible segments)
    thread_mocap_xml = []
    for t_idx in range(1, 9):
        for s_idx in range(4):
            thread_mocap_xml.append(
                f'    <body name="thr_{t_idx}_s{s_idx}" mocap="true" pos="0 0 0">\n'
                f'      <geom type="capsule" size="0.00028 0.0020" rgba="0.88 0.78 0.48 0.96" contype="0" conaffinity="0"/>\n'
                f'    </body>'
            )

    # Dynamic 3D Cortical Highlight Ring & Screw bodies
    screw_xml = []
    for k in range(3):
        ang = math.radians(k * 120.0 + 30.0)
        sx = 0.0144 * math.cos(ang)
        sy = 0.0144 * math.sin(ang)
        screw_xml.append(
            f'          <body name="n1_screw_{k+1}" pos="{sx:.6f} {sy:.6f} 0.0012">\n'
            f'            <inertial pos="0 0 0" mass="0.0005" diaginertia="1e-8 1e-8 1e-8"/>\n'
            f'            <joint name="screw_{k+1}_z" type="slide" axis="0 0 1" range="-0.002 0.030" damping="1.0"/>\n'
            f'            <geom type="mesh" mesh="n1_bone_screw" material="mat_titanium_screw" contype="0" conaffinity="0"/>\n'
            f'          </body>'
        )

    # Camera angles aimed squarely at Left M1 Opening (`oc_world`) with clear non-clipping framing!
    p_macro = oc_world + on * 0.036 + np.array([0.052, -0.056, 0.008])
    # Angled Left-Anterior Craniotomy View looking cleanly under the LEDs onto Ø23 mm M1 window!
    p_top_cran = oc_world + on * 0.050 + np.array([-0.030, -0.052, 0.014])
    mat_top_aim = None
    z_tc = p_top_cran - oc_world
    z_tc /= np.linalg.norm(z_tc)
    x_tc = np.cross(np.array([0.0, 1.0, 0.0]), z_tc)
    x_tc /= np.linalg.norm(x_tc)
    y_tc = np.cross(z_tc, x_tc)
    quat_top_cran = rotmat_to_quat_wxyz(np.column_stack([x_tc, y_tc, z_tc]))
    # Orbit camera body/pos will be animated via mocap or cam_orbit pos override in Python? Wait: free/mocap camera in MuJoCo:
    # Attach `cam_orbit` inside a mocap body `orbit_cam_rig` centered at `oc_world` so Python can rotate `cam_orbit` seamlessly around N1 in Phase 5!

    xml = f"""<mujoco model="neuralink_demo_1to1">
  <compiler angle="radian" meshdir="meshes" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>

  <visual>
    <global offwidth="1920" offheight="1080" fovy="44"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.24 0.26 0.30" diffuse="0.55 0.56 0.58" specular="0.28 0.28 0.28"/>
    <rgba haze="0.05 0.07 0.11 1"/>
  </visual>

  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512" rgb1="0.16 0.19 0.24" rgb2="0.20 0.24 0.30"/>
    <material name="mat_floor" texture="grid_tex" texrepeat="12 12" reflectance="0.12" shininess="0.25"/>
    <material name="mat_bone" rgba="0.80 0.75 0.65 1.0" specular="0.08" shininess="0.12"/>
    <material name="mat_skin" rgba="0.78 0.63 0.54 1.0" specular="0.08" shininess="0.12"/>
    <material name="mat_drape" rgba="0.08 0.42 0.54 1.0" specular="0.05" shininess="0.08"/>
    <material name="mat_cortex" rgba="0.78 0.48 0.46 1.0" specular="0.35" shininess="0.50"/>
    <material name="mat_artery" rgba="0.86 0.07 0.07 1.0" specular="0.45" shininess="0.60"/>
    <material name="mat_n1_cap" rgba="0.84 0.85 0.87 1.0" specular="0.22" shininess="0.30"/>
    <material name="mat_n1_ti" rgba="0.24 0.26 0.30 1.0" specular="0.75" shininess="0.75"/>
    <material name="mat_n1_gold" rgba="0.88 0.70 0.26 1.0" specular="0.90" shininess="0.90"/>
    <material name="mat_n1_ribbon" rgba="0.76 0.72 0.56 0.90" specular="0.70" shininess="0.80"/>
    <material name="mat_titanium_screw" rgba="0.74 0.76 0.80 1.0" specular="0.85" shininess="0.85"/>
    <material name="mat_cnc_al" rgba="0.72 0.74 0.77 1.0" specular="0.80" shininess="0.75"/>
    <material name="mat_silver_led" rgba="0.86 0.88 0.90 1.0" specular="0.90" shininess="0.85"/>
    <material name="mat_black_anod" rgba="0.08 0.09 0.11 1.0" specular="0.55" shininess="0.60"/>
    <material name="mat_blue_cam" rgba="0.12 0.38 0.72 1.0" specular="0.65" shininess="0.65"/>
    <material name="mat_dark_cart" rgba="0.16 0.18 0.21 1.0" specular="0.60" shininess="0.65"/>
    <material name="mat_stainless" rgba="0.86 0.88 0.90 1.0" specular="0.92" shininess="0.90"/>
    <material name="mat_white_delrin" rgba="0.93 0.93 0.92 1.0" specular="0.30" shininess="0.40"/>
    <material name="mat_kapton" rgba="0.78 0.36 0.06 1.0" specular="0.50" shininess="0.55"/>
    <material name="mat_chain" rgba="0.09 0.10 0.12 1.0" specular="0.20" shininess="0.25"/>
    <material name="mat_glass" rgba="0.22 0.65 0.58 0.65" specular="0.95" shininess="0.95"/>
    <material name="mat_green_led" rgba="0.12 0.98 0.40 1.0" emission="0.95" specular="0.2"/>
    <material name="mat_r1_white" rgba="0.94 0.95 0.97 1.0" specular="0.35" shininess="0.45"/>
    <material name="mat_r1_blue" rgba="0.10 0.45 0.85 1.0" specular="0.45" shininess="0.50"/>
    <material name="mat_or_metal" rgba="0.52 0.56 0.60 1.0" specular="0.75" shininess="0.70"/>
    <material name="mat_mayfield_gold" rgba="0.80 0.62 0.22 1.0" specular="0.80" shininess="0.80"/>

    <mesh name="skull_hole" file="skull_cranium_with_m1_hole.stl"/>
    <mesh name="bone_plug" file="craniotomy_bone_plug.stl"/>
    <mesh name="face_skin" file="head_face_skin.stl"/>
    <mesh name="drape_win" file="sterile_drape_window.stl"/>
    <mesh name="brain_cortex" file="folded_motor_cortex.stl"/>
    <mesh name="brain_arteries" file="cortical_arteries.stl"/>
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
    <mesh name="r1_shroud" file="r1_white_shroud.stl"/>
    <mesh name="r1_trim" file="r1_blue_trim.stl"/>
  </asset>

  <worldbody>
    <light name="or_key" pos="0.35 -0.45 2.05" dir="-0.25 0.35 -1.0" diffuse="0.48 0.50 0.53" specular="0.22 0.22 0.22" directional="false" cutoff="55" castshadow="false"/>
    <light name="or_fill" pos="-0.55 0.15 1.75" dir="0.45 -0.10 -0.90" diffuse="0.32 0.35 0.40" directional="false" cutoff="75" castshadow="false"/>
    <light name="cranial_spot" pos="{oc_world[0]+0.08:.4f} {oc_world[1]-0.08:.4f} {oc_world[2]+0.38:.4f}" dir="{-0.25:.3f} {0.25:.3f} -0.95" diffuse="0.26 0.34 0.30" specular="0.20 0.25 0.22" cutoff="35"/>

    <geom name="or_floor" type="plane" size="4 4 0.05" material="mat_floor" contype="0" conaffinity="0"/>

    <!-- Clinical OR Table & Supine Draped Patient Torso/Shoulders -->
    <body name="or_table" pos="0 -0.58 0.71">
      <geom type="box" size="0.28 0.85 0.05" rgba="0.16 0.20 0.26 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0 -0.35" size="0.16 0.22 0.35" material="mat_or_metal" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="-0.11 -0.55 0.09 -0.11 0.44 0.10" size="0.095" material="mat_drape" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0.11 -0.55 0.09 0.11 0.44 0.10" size="0.095" material="mat_drape" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0.02 0.095" size="0.18 0.48 0.08" material="mat_drape" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 0.52 0.145" zaxis="0 1 0" size="0.045 0.06" material="mat_skin" contype="0" conaffinity="0"/>
    </body>

    <!-- Standard Mayfield 3-Pin Skull Clamp Rig -->
    <body name="mayfield_clamp" pos="0 0.02 0.84">
      <geom type="cylinder" fromto="-0.098 0 0 0.098 0 0" size="0.008" material="mat_or_metal" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="-0.095 0 0" zaxis="1 0 0" size="0.007 0.028" material="mat_mayfield_gold" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0.095 0 0" zaxis="1 0 0" size="0.007 0.028" material="mat_mayfield_gold" contype="0" conaffinity="0"/>
      <geom type="cylinder" fromto="0 0.06 -0.09 0 -0.06 -0.09" size="0.011" material="mat_or_metal" contype="0" conaffinity="0"/>
      <geom type="cylinder" fromto="-0.095 0 0 -0.095 0 -0.09" size="0.009" material="mat_or_metal" contype="0" conaffinity="0"/>
      <geom type="cylinder" fromto="0.095 0 0 0.095 0 -0.09" size="0.009" material="mat_or_metal" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0.12 -0.09" size="0.022 0.12 0.016" material="mat_or_metal" contype="0" conaffinity="0"/>
    </body>

    <!-- Anatomical Supine Patient Head + Left M1 Ø23 mm Craniotomy + N1 Implant -->
    <body name="patient_head" pos="{head_pos[0]:.4f} {head_pos[1]:.4f} {head_pos[2]:.4f}">
      <geom name="skull_geom" type="mesh" mesh="skull_hole" material="mat_bone" contype="0" conaffinity="0"/>
      <geom name="face_geom" type="mesh" mesh="face_skin" material="mat_skin" contype="0" conaffinity="0"/>
      <geom name="drape_geom" type="mesh" mesh="drape_win" material="mat_drape" contype="0" conaffinity="0"/>
      <geom name="cortex_geom" type="mesh" mesh="brain_cortex" material="mat_cortex" contype="0" conaffinity="0"/>
      <geom name="artery_geom" type="mesh" mesh="brain_arteries" material="mat_artery" contype="0" conaffinity="0"/>

      <!-- Animated Removable Ø23.0 mm Circular Bone Plug -->
      <body name="bone_plug_body" pos="0 0 0">
        <inertial pos="0 0 0" mass="0.015" diaginertia="1e-6 1e-6 1e-6"/>
        <joint name="plug_lift_n" type="slide" axis="{on[0]:.6f} {on[1]:.6f} {on[2]:.6f}" range="-0.005 0.080" damping="1.0"/>
        <joint name="plug_park_u" type="slide" axis="{ut[0]:.6f} {ut[1]:.6f} {ut[2]:.6f}" range="-0.12 0.12" damping="1.0"/>
        <geom type="mesh" mesh="bone_plug" material="mat_bone" contype="0" conaffinity="0"/>
      </body>

      <!-- Local Craniotomy Coordinate Frame (+Z = 26° Left M1 Normal) -->
      <body name="craniotomy_frame" pos="{oc[0]:.6f} {oc[1]:.6f} {oc[2]:.6f}" quat="{quat_cran}">
        <site name="cran_center" pos="0 0 0" size="0.001" rgba="0 1 0 0"/>

        <!-- Animated 1:1 N1 Implant (3-Tab White Cap + Ti Puck + Gold Coil + S-Ribbon + 3 Screws) -->
        <body name="n1_implant" pos="0 0 0">
          <inertial pos="0 0 0" mass="0.012" diaginertia="1e-6 1e-6 1e-6"/>
          <joint name="n1_u" type="slide" axis="1 0 0" range="-0.08 0.08" damping="1.0"/>
          <joint name="n1_v" type="slide" axis="0 1 0" range="-0.08 0.08" damping="1.0"/>
          <joint name="n1_w" type="slide" axis="0 0 1" range="-0.02 0.08" damping="1.0"/>
          <geom type="mesh" mesh="n1_cap" material="mat_n1_cap" contype="0" conaffinity="0"/>
          <geom type="mesh" mesh="n1_puck" material="mat_n1_ti" contype="0" conaffinity="0"/>
          <geom type="mesh" mesh="n1_coil" material="mat_n1_gold" contype="0" conaffinity="0"/>
          <geom type="mesh" mesh="n1_ribbon" material="mat_n1_ribbon" contype="0" conaffinity="0"/>
          <site name="ribbon_exit" pos="0.0255 0.0 -0.0105" size="0.001" rgba="1 1 0 0"/>
{chr(10).join(screw_xml)}
        </body>
      </body>
    </body>

    <!-- Dynamic Flexible Polyimide Threads (Staged -> Hooked by Needle -> Implanted in Cortex) -->
{chr(10).join(thread_mocap_xml)}

    <!-- Orbit Inspection Camera Rig centered on Left M1 Opening -->
    <body name="orbit_cam_rig" mocap="true" pos="{oc_world[0]:.6f} {oc_world[1]:.6f} {oc_world[2]:.6f}">
      <camera name="cam_orbit" pos="0.055 -0.055 0.048" xyaxes="0.707 0.707 0 -0.35 0.35 0.87" fovy="40"/>
    </body>

    <!-- Fixed Clinical & Macro Cameras -->
    <camera name="cam_or_34" pos="0.52 -0.46 1.24" xyaxes="0.66 0.75 0 -0.32 0.28 0.90" fovy="43"/>
    <camera name="cam_macro_opening" pos="{p_macro[0]:.4f} {p_macro[1]:.4f} {p_macro[2]:.4f}" xyaxes="0.72 0.69 0 -0.35 0.36 0.86" fovy="40"/>
    <camera name="cam_top_craniotomy" pos="{p_top_cran[0]:.4f} {p_top_cran[1]:.4f} {p_top_cran[2]:.4f}" quat="{quat_top_cran}" fovy="38"/>

    <!-- R1 Surgical Robot Motion Stage + Exact 1:1 Paper Inserter Head -->
    <!-- Base pedestal stands headward behind patient head; XYZ+Yaw/Pitch stage positions needle_tip exact! -->
    <body name="r1_robot_base" pos="0.0 0.38 0.0">
      <geom type="cylinder" pos="0 0 0.48" size="0.16 0.48" material="mat_r1_white" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 -0.10 0.92" size="0.14 0.22 0.08" material="mat_r1_white" contype="0" conaffinity="0"/>

      <!-- J1 X, J2 Y, J3 Z Precision Linear Stage -->
      <body name="stage_xyz" pos="{oc_world[0]:.6f} {oc_world[1] - 0.38:.6f} {oc_world[2]:.6f}">
        <inertial pos="0 0 0.15" mass="4.5" diaginertia="0.05 0.05 0.05"/>
        <joint name="j1_x" type="slide" axis="1 0 0" range="-0.15 0.15" damping="2.0"/>
        <joint name="j2_y" type="slide" axis="0 1 0" range="-0.25 0.25" damping="2.0"/>
        <joint name="j3_z" type="slide" axis="0 0 1" range="-0.15 0.25" damping="2.0"/>

        <!-- Head aligned to Craniotomy Frame + J5 Pitch tilt -->
        <body name="head_gimbal" pos="0 0 0" quat="{quat_cran}">
          <inertial pos="0 0 0.14" mass="6.5" diaginertia="0.06 0.06 0.05"/>
          <joint name="j5_pitch" type="hinge" axis="0 1 0" range="-0.60 0.60" damping="1.0"/>
          <joint name="j4_yaw" type="hinge" axis="0 0 1" range="-1.57 1.57" damping="1.0"/>

          <!-- Stationary 1:1 Paper Inserter Head (H02..H08) + Clinical White R1 Cowl Shroud -->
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
          <geom type="mesh" mesh="r1_shroud" material="mat_r1_white" contype="0" conaffinity="0"/>
          <geom type="mesh" mesh="r1_trim" material="mat_r1_blue" contype="0" conaffinity="0"/>

          <!-- J6 Fast Needle/Cartridge Plunge Axis (local -Z = into cortex!) -->
          <body name="cartridge_j6" pos="0 0 0">
            <inertial pos="0 0 0.015" mass="0.005" diaginertia="1e-7 1e-7 1e-7"/>
            <joint name="j6_needle" type="slide" axis="0 0 -1" range="-0.025 0.025" damping="0.5"/>
            <geom type="mesh" mesh="h_cart_plate" material="mat_dark_cart" contype="0" conaffinity="0"/>
            <geom type="mesh" mesh="h_cart_needle" material="mat_stainless" contype="0" conaffinity="0"/>
            <site name="needle_tip" pos="0 0 0" size="0.0006" rgba="1 0.2 0.2 0"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    with open(XML_OUT, "w", encoding="utf-8") as fp:
        fp.write(xml)
    print("Wrote MuJoCo XML:", XML_OUT, flush=True)


if __name__ == "__main__":
    main()
