"""NeuroThread-R1 Clinical Neurosurgical OR Industrial Design (Blender 5.3 Cycles Metal).

Rebuilds the industrial design in a true neurosurgical operating room layout:
  - Supine patient on radiolucent OR table (10° reverse-Trendelenburg)
  - Brushed-titanium Mayfield 3-pin skull clamp (direct onboard camera/OCT registration, no IR spheres)
  - Mobile floor-standing wheeled NeuroThread-R1 cart rolled to head-of-bed
  - 4 dual medical casters + 4 deployed champagne-amber hydraulic floor brakes
  - Surgical-teal Mayfield docking clamp coupled to the head-frame docking bar
  - Elevated granite sub-deck w/ Wire-Bonder X/Y/Z + Airpel E16 glass cylinder
  - Cantilever boom carrying J4 Yaw + J5 Pitch + 2019 Fig.2 7-camera optical stack
  - Sterile Mayo stand, nurse back table, anesthesia machine & dual-screen nav tower

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b \
    --python build_neurothread_or_blender.py -- --mode stills
  /Applications/Blender.app/Contents/MacOS/Blender -b \
    --python build_neurothread_or_blender.py -- --mode turntable
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

import bmesh
import bpy
from mathutils import Vector


OUT_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/blender_id"
TURNT_FRAMES_DIR = os.path.join(OUT_DIR, "turntable_or_frames")
BLEND_PATH = os.path.join(OUT_DIR, "neurothread_r1_or_industrial_design.blend")
MP4_PATH = os.path.join(OUT_DIR, "neurothread_r1_or_blender_turntable.mp4")
FFMPEG = "/Users/fangdeliu/miniconda3/bin/ffmpeg"


# ---------------------------------------------------------------------------
# Scene Reset & Collections
# ---------------------------------------------------------------------------

def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_or_create_collection(name: str, parent: Optional[bpy.types.Collection] = None) -> bpy.types.Collection:
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col


def configure_cycles(samples: int = 96, width: int = 1920, height: int = 1080) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    has_metal = False
    for dev in prefs.devices:
        is_metal = dev.type == "METAL"
        dev.use = is_metal
        if is_metal:
            has_metal = True

    scene.cycles.device = "GPU" if has_metal else "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -0.35


# ---------------------------------------------------------------------------
# PBR Material Library (Blender 5.3 Safe Principled BSDF)
# ---------------------------------------------------------------------------

def _new_bsdf_mat(
    name: str,
    base_color: Tuple[float, float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.3,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.08,
    transmission: float = 0.0,
    ior: float = 1.48,
    thin_film_nm: float = 0.0,
    thin_film_ior: float = 1.38,
    subsurface: float = 0.0,
    emission_color: Optional[Tuple[float, float, float, float]] = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF") or nt.nodes.new("ShaderNodeBsdfPrincipled")

    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = ior
    if coat_weight > 0.0:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    if transmission > 0.0:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    if thin_film_nm > 0.0:
        bsdf.inputs["Thin Film Thickness"].default_value = thin_film_nm
        bsdf.inputs["Thin Film IOR"].default_value = thin_film_ior
    if subsurface > 0.0:
        bsdf.inputs["Subsurface Weight"].default_value = subsurface
        bsdf.inputs["Subsurface Scale"].default_value = 0.005
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emission_color
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def _make_granite_mat() -> bpy.types.Material:
    mat = _new_bsdf_mat("Granite_Honed", (0.05, 0.055, 0.06, 1.0), metallic=0.04, roughness=0.34, coat_weight=0.18, coat_roughness=0.22)
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 340.0
    ns.inputs["Detail"].default_value = 8.0
    rm = nt.nodes.new("ShaderNodeValToRGB")
    rm.color_ramp.elements[0].position = 0.36
    rm.color_ramp.elements[0].color = (0.030, 0.033, 0.038, 1.0)
    rm.color_ramp.elements[1].position = 0.68
    rm.color_ramp.elements[1].color = (0.125, 0.130, 0.138, 1.0)
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
    nt.links.new(ns.outputs["Fac"], rm.inputs["Fac"])
    nt.links.new(rm.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def _make_or_floor_mat() -> bpy.types.Material:
    mat = _new_bsdf_mat("OR_Cleanroom_Floor", (0.58, 0.63, 0.68, 1.0), metallic=0.0, roughness=0.36, coat_weight=0.22, coat_roughness=0.24)
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = 18.0
    chk.inputs["Color1"].default_value = (0.56, 0.61, 0.66, 1.0)
    chk.inputs["Color2"].default_value = (0.61, 0.66, 0.71, 1.0)
    nt.links.new(tc.outputs["Object"], chk.inputs["Vector"])
    nt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def build_materials() -> Dict[str, bpy.types.Material]:
    return {
        "white_shell": _new_bsdf_mat("Medical_Pearl_White", (0.86, 0.875, 0.895, 1.0), roughness=0.26, coat_weight=0.35, coat_roughness=0.14),
        "warm_gray": _new_bsdf_mat("Medical_Cool_Gray", (0.64, 0.67, 0.71, 1.0), metallic=0.05, roughness=0.34, coat_weight=0.15),
        "titanium_bead": _new_bsdf_mat("Titanium_Bead_Blasted", (0.45, 0.475, 0.505, 1.0), metallic=0.92, roughness=0.27),
        "dark_slate": _new_bsdf_mat("Anodized_Dark_Slate", (0.065, 0.072, 0.085, 1.0), metallic=0.88, roughness=0.24),
        "matte_black": _new_bsdf_mat("Optical_Matte_Black", (0.025, 0.028, 0.032, 1.0), metallic=0.25, roughness=0.52),
        "chrome_steel": _new_bsdf_mat("Stainless_Steel", (0.82, 0.84, 0.86, 1.0), metallic=1.0, roughness=0.10),
        "amber_accent": _new_bsdf_mat("Champagne_Amber", (0.84, 0.56, 0.19, 1.0), metallic=0.94, roughness=0.20),
        "copper_coil": _new_bsdf_mat("Copper_Stator", (0.82, 0.36, 0.16, 1.0), metallic=0.98, roughness=0.19),
        "sterile_teal": _new_bsdf_mat("Surgical_Teal_Sterile", (0.04, 0.48, 0.46, 1.0), metallic=0.10, roughness=0.28, coat_weight=0.35),
        "drape_teal": _new_bsdf_mat("OR_Sterile_Drape", (0.025, 0.30, 0.35, 1.0), roughness=0.72),
        "pad_navy": _new_bsdf_mat("OR_Table_Pad_Navy", (0.07, 0.10, 0.15, 1.0), roughness=0.54),
        "skin_tone": _new_bsdf_mat("Patient_Skin", (0.58, 0.39, 0.31, 1.0), roughness=0.45, subsurface=0.45),
        "cortex_tissue": _new_bsdf_mat("Cortical_Tissue", (0.78, 0.42, 0.40, 1.0), roughness=0.26, coat_weight=0.55, subsurface=0.35),
        "vessel_red": _new_bsdf_mat("Cortical_Vessel", (0.56, 0.04, 0.05, 1.0), roughness=0.18, coat_weight=0.65),
        "graphite": _new_bsdf_mat("Airpel_Graphite", (0.06, 0.06, 0.065, 1.0), metallic=0.18, roughness=0.44),
        "ceramic_ball": _new_bsdf_mat("Ceramic_Si3N4", (0.14, 0.15, 0.165, 1.0), metallic=0.15, roughness=0.06, coat_weight=0.7),
        "glass": _new_bsdf_mat("Borosilicate_Glass", (0.94, 0.98, 0.99, 1.0), roughness=0.025, transmission=0.96, ior=1.47),
        "polycarb": _new_bsdf_mat("Sterile_Polycarb", (0.86, 0.95, 0.97, 1.0), roughness=0.10, transmission=0.78, ior=1.58),
        "lens_ar": _new_bsdf_mat("AR_Coated_Lens", (0.10, 0.14, 0.28, 1.0), roughness=0.015, transmission=0.88, ior=1.54, coat_weight=0.65, thin_film_nm=430.0),
        "dlc": _new_bsdf_mat("DLC_Collar", (0.05, 0.07, 0.10, 1.0), metallic=0.65, roughness=0.14, coat_weight=0.5),
        "polyimide_gold": _new_bsdf_mat("Polyimide_PI", (0.88, 0.62, 0.10, 1.0), metallic=0.15, roughness=0.22, transmission=0.25),
        "rubber": _new_bsdf_mat("Rubber_Caster", (0.04, 0.042, 0.046, 1.0), roughness=0.68),
        "granite": _make_granite_mat(),
        "or_floor": _make_or_floor_mat(),
        "or_wall": _new_bsdf_mat("OR_Studio_Wall", (0.64, 0.68, 0.73, 1.0), roughness=0.72),
        "led_cyan": _new_bsdf_mat("Status_Cyan", (0.10, 0.85, 0.96, 1.0), emission_color=(0.12, 0.88, 1.0, 1.0), emission_strength=5.0),
        "screen_ui": _new_bsdf_mat("Monitor_UI", (0.015, 0.045, 0.085, 1.0), roughness=0.12, coat_weight=0.6, emission_color=(0.05, 0.44, 0.66, 1.0), emission_strength=1.35),
        "lamp_glow": _new_bsdf_mat("Surgical_Lamp_Face", (1.0, 0.99, 0.96, 1.0), emission_color=(1.0, 0.99, 0.96, 1.0), emission_strength=4.5),
        "led_405": _new_bsdf_mat("LED_405", (0.35, 0.12, 0.95, 1.0), emission_color=(0.45, 0.16, 1.0, 1.0), emission_strength=6.5),
        "led_525": _new_bsdf_mat("LED_525", (0.08, 0.90, 0.36, 1.0), emission_color=(0.10, 0.95, 0.40, 1.0), emission_strength=6.0),
        "led_650": _new_bsdf_mat("LED_650", (0.95, 0.12, 0.14, 1.0), emission_color=(1.0, 0.14, 0.16, 1.0), emission_strength=6.0),
        "led_white": _new_bsdf_mat("LED_White", (1.0, 0.96, 0.90, 1.0), emission_color=(1.0, 0.96, 0.90, 1.0), emission_strength=5.5),
    }


# ---------------------------------------------------------------------------
# Blender 5.3 Procedural Mesh Primitives
# ---------------------------------------------------------------------------

def _finalize(
    bm: bmesh.types.BMesh,
    name: str,
    col: bpy.types.Collection,
    mat: Optional[bpy.types.Material] = None,
    location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    bevel_width: float = 0.0,
    bevel_segments: int = 3,
    smooth: bool = True,
    parent: Optional[bpy.types.Object] = None,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if smooth and len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation
    if mat is not None:
        obj.data.materials.append(mat)
    col.objects.link(obj)
    if parent is not None:
        obj.parent = parent

    if bevel_width > 0.0:
        bev = obj.modifiers.new("Bevel", "BEVEL")
        bev.width = bevel_width
        bev.segments = bevel_segments
        bev.limit_method = "ANGLE"
        bev.angle_limit = math.radians(28.0)
        bev.use_clamp_overlap = True
    return obj


def make_box(name, size, center, col, mat, bevel_width=0.004, bevel_segments=3, rotation=(0, 0, 0), parent=None):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    return _finalize(bm, name, col, mat, center, rotation, bevel_width, bevel_segments, True, parent)


def make_cyl(name, r, depth, center, col, mat, segments=56, bevel_width=0.001, rotation=(0, 0, 0), parent=None):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=r, radius2=r, depth=depth)
    return _finalize(bm, name, col, mat, center, rotation, bevel_width, 2, True, parent)


def make_frustum(name, r1, r2, depth, center, col, mat, segments=56, bevel_width=0.0, rotation=(0, 0, 0), parent=None):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=r1, radius2=r2, depth=depth)
    return _finalize(bm, name, col, mat, center, rotation, bevel_width, 2, True, parent)


def make_ring(name, r_out, r_in, depth, center, col, mat, segments=56, bevel_width=0.0006, rotation=(0, 0, 0), parent=None):
    bm = bmesh.new()
    hz = depth * 0.5
    to, ti, bo, bi = [], [], [], []
    for i in range(segments):
        a = 2.0 * math.pi * i / segments
        ca, sa = math.cos(a), math.sin(a)
        to.append(bm.verts.new((r_out * ca, r_out * sa, hz)))
        ti.append(bm.verts.new((r_in * ca, r_in * sa, hz)))
        bo.append(bm.verts.new((r_out * ca, r_out * sa, -hz)))
        bi.append(bm.verts.new((r_in * ca, r_in * sa, -hz)))
    for i in range(segments):
        j = (i + 1) % segments
        bm.faces.new((ti[i], to[i], to[j], ti[j]))
        bm.faces.new((bo[i], bi[i], bi[j], bo[j]))
        bm.faces.new((bo[i], to[i], to[j], bo[j]))
        bm.faces.new((ti[i], bi[i], bi[j], ti[j]))
    return _finalize(bm, name, col, mat, center, rotation, bevel_width, 2, True, parent)


def make_sphere(name, r, center, col, mat, scale=(1.0, 1.0, 1.0), parent=None):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=36, v_segments=22, radius=r)
    bmesh.ops.scale(bm, vec=scale, verts=bm.verts)
    return _finalize(bm, name, col, mat, center, smooth=True, parent=parent)


def make_pipe(name, points, radius, col, mat, parent=None):
    curve = bpy.data.curves.new(name + "_c", type="CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 16
    curve.bevel_depth = radius
    curve.bevel_resolution = 6
    curve.use_fill_caps = True
    sp = curve.splines.new("NURBS")
    sp.points.add(len(points) - 1)
    for i, (px, py, pz) in enumerate(points):
        sp.points[i].co = (px, py, pz, 1.0)
    sp.use_endpoint_u = True
    sp.order_u = min(4, len(points))
    obj = bpy.data.objects.new(name, curve)
    obj.data.materials.append(mat)
    col.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def aim_at(obj: bpy.types.Object, target: Vector) -> None:
    d = target - Vector(obj.location)
    if d.length > 1e-8:
        obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def build_tapered_boom(name, col, mat, x_back, x_front, w_back, w_front, zb_b, zt_b, zb_f, zt_f, bevel_width=0.008):
    bm = bmesh.new()
    v0 = bm.verts.new((x_back, -w_back * 0.5, zb_b))
    v1 = bm.verts.new((x_back, w_back * 0.5, zb_b))
    v2 = bm.verts.new((x_back, w_back * 0.5, zt_b))
    v3 = bm.verts.new((x_back, -w_back * 0.5, zt_b))
    v4 = bm.verts.new((x_front, -w_front * 0.5, zb_f))
    v5 = bm.verts.new((x_front, w_front * 0.5, zb_f))
    v6 = bm.verts.new((x_front, w_front * 0.5, zt_f))
    v7 = bm.verts.new((x_front, -w_front * 0.5, zt_f))
    bm.faces.new((v0, v3, v2, v1))
    bm.faces.new((v4, v5, v6, v7))
    bm.faces.new((v0, v1, v5, v4))
    bm.faces.new((v3, v7, v6, v2))
    bm.faces.new((v0, v4, v7, v3))
    bm.faces.new((v1, v2, v6, v5))
    return _finalize(bm, name, col, mat, bevel_width=bevel_width, bevel_segments=4, smooth=True)


# ---------------------------------------------------------------------------
# Environment & Clinical OR Zones
# ---------------------------------------------------------------------------

def build_or_room(col: bpy.types.Collection, mats: Dict[str, bpy.types.Material]) -> None:
    """Seamless 360-deg cleanroom OR bowl so zero dark background edge appears."""
    bm = bmesh.new()
    n_rad = 64
    profile = [(0.0, 0.0), (5.4, 0.0)]
    r_cove = 1.4
    for k in range(1, 13):
        a = -math.pi * 0.5 + (math.pi * 0.5) * (k / 12.0)
        profile.append((5.4 + r_cove * math.cos(a), r_cove + r_cove * math.sin(a)))
    profile.append((5.4 + r_cove, 4.2))

    rings = []
    c_v = bm.verts.new((0.0, 0.0, 0.0))
    for pr, pz in profile[1:]:
        ring = []
        for s in range(n_rad):
            ang = 2.0 * math.pi * s / n_rad
            ring.append(bm.verts.new((pr * math.cos(ang), pr * math.sin(ang), pz)))
        rings.append(ring)
    for s in range(n_rad):
        sn = (s + 1) % n_rad
        bm.faces.new((c_v, rings[0][s], rings[0][sn]))
    for ri in range(len(rings) - 1):
        for s in range(n_rad):
            sn = (s + 1) % n_rad
            bm.faces.new((rings[ri][s], rings[ri + 1][s], rings[ri + 1][sn], rings[ri][sn]))
    _finalize(bm, "OR_Cleanroom_Shell", col, mats["or_floor"], smooth=True)

    # Architectural North Wall Panel + Dual OR Surgical Displays (Y = +2.55 m)
    make_box("OR_North_Wall_Panel", (4.20, 0.08, 2.40), (-0.15, 2.58, 1.20), col, mats["or_wall"], bevel_width=0.01)
    for x_m in (-0.85, 0.55):
        make_box(f"OR_Wall_Monitor_Bezel_{x_m}", (1.12, 0.04, 0.64), (x_m, 2.52, 1.56), col, mats["dark_slate"], bevel_width=0.008)
        make_box(f"OR_Wall_Monitor_Screen_{x_m}", (1.04, 0.015, 0.56), (x_m, 2.495, 1.56), col, mats["screen_ui"], bevel_width=0.002)


def build_or_table_patient_mayfield(col: bpy.types.Collection, mats: Dict[str, bpy.types.Material]) -> None:
    # Brushed Stainless Pedestal Base & Hydraulic Column
    make_box("Table_Floor_Base", (0.96, 0.52, 0.070), (-0.05, 0.0, 0.035), col, mats["chrome_steel"], bevel_width=0.008)
    make_box("Table_Column", (0.32, 0.30, 0.68), (-0.05, 0.0, 0.40), col, mats["chrome_steel"], bevel_width=0.010)
    make_box("Table_Column_Trim", (0.44, 0.40, 0.06), (-0.05, 0.0, 0.74), col, mats["dark_slate"], bevel_width=0.006)
    # Radiolucent Carbon-Fiber Tabletop (X: -0.90 .. +0.92 m)
    make_box("Table_Frame_Slab", (1.82, 0.54, 0.038), (0.01, 0.0, 0.785), col, mats["dark_slate"], bevel_width=0.006)
    make_box("Table_Pad_Lower", (1.16, 0.51, 0.048), (0.32, 0.0, 0.828), col, mats["pad_navy"], bevel_width=0.012)
    make_box("Table_Pad_Torso", (0.64, 0.51, 0.048), (-0.58, 0.0, 0.838), col, mats["pad_navy"], bevel_width=0.012, rotation=(0.0, -0.09, 0.0))
    # Stainless Accessory Rails & Arm Boards
    for sy in (-1, 1):
        make_cyl(f"Table_Side_Rail_{sy}", 0.009, 1.56, (0.04, sy * 0.295, 0.785), col, mats["chrome_steel"], rotation=(0.0, math.pi * 0.5, 0.0))
        make_box(f"Table_Arm_Board_{sy}", (0.52, 0.15, 0.036), (-0.28, sy * 0.32, 0.822), col, mats["pad_navy"], bevel_width=0.010)

    # Anatomically Sculpted Supine Patient Draped in Sterile Surgical Blue-Teal
    make_box("Patient_Legs_Drape", (0.86, 0.42, 0.135), (0.42, 0.0, 0.905), col, mats["drape_teal"], bevel_width=0.035, bevel_segments=5)
    for sy in (-1, 1):
        make_sphere(f"Patient_Foot_{sy}", 0.055, (0.84, sy * 0.09, 0.94), col, mats["drape_teal"], scale=(1.0, 0.8, 1.4))
        make_pipe(f"Patient_Arm_{sy}", [(-0.68, sy * 0.24, 0.91), (-0.38, sy * 0.28, 0.88), (-0.12, sy * 0.28, 0.865)], 0.046, col, mats["drape_teal"])
    make_box("Patient_Torso_Drape", (0.76, 0.44, 0.18), (-0.36, 0.0, 0.925), col, mats["drape_teal"], bevel_width=0.055, bevel_segments=5, rotation=(0.0, -0.08, 0.0))
    make_pipe("Patient_Neck", [(-0.80, 0.0, 0.945), (-0.96, 0.0, 0.960)], 0.050, col, mats["skin_tone"])
    make_sphere("Patient_Cranium", 0.096, (-1.04, 0.0, 0.968), col, mats["skin_tone"], scale=(1.10, 0.88, 0.96))

    # Sterile Fenestrated Drape Ring + Machined Ti Craniotomy Bezel + Ø22 mm Cortex
    make_ring("Craniotomy_Drape_Ring", 0.038, 0.017, 0.005, (-1.04, 0.0, 1.055), col, mats["drape_teal"], bevel_width=0.001)
    make_ring("Craniotomy_Ti_Collar", 0.018, 0.011, 0.006, (-1.04, 0.0, 1.059), col, mats["titanium_bead"], bevel_width=0.0008)
    make_frustum("Cortical_Dome_Patch", 0.0125, 0.0105, 0.008, (-1.04, 0.0, 1.057), col, mats["cortex_tissue"], bevel_width=0.0012)
    make_pipe("Cortical_Vessel_A", [(-1.049, -0.005, 1.0605), (-1.042, 0.0, 1.0612), (-1.033, 0.005, 1.0605)], 0.00055, col, mats["vessel_red"])
    make_pipe("Cortical_Vessel_B", [(-1.047, 0.006, 1.0605), (-1.040, 0.001, 1.0612), (-1.033, -0.005, 1.0605)], 0.00045, col, mats["vessel_red"])

    # Brushed-Titanium Mayfield 3-Pin Skull Clamp + Docking Bar
    make_box("Mayfield_Table_Bracket", (0.06, 0.24, 0.065), (-0.88, 0.0, 0.84), col, mats["chrome_steel"], bevel_width=0.005)
    make_pipe("Mayfield_Neck_Bar", [(-0.89, 0.0, 0.85), (-1.02, 0.0, 0.885)], 0.015, col, mats["titanium_bead"])
    make_pipe("Mayfield_U_Cross", [(-1.03, -0.135, 0.90), (-1.03, 0.135, 0.90)], 0.013, col, mats["chrome_steel"])
    for sy in (-1, 1):
        make_pipe(f"Mayfield_U_Arm_{sy}", [(-1.03, sy * 0.135, 0.90), (-1.03, sy * 0.128, 0.98)], 0.011, col, mats["chrome_steel"])
    make_pipe("Mayfield_Pin_L", [(-1.03, 0.128, 0.975), (-1.03, 0.080, 0.975)], 0.0045, col, mats["amber_accent"])
    make_pipe("Mayfield_Pin_R1", [(-1.01, -0.125, 0.975), (-1.01, -0.078, 0.975)], 0.0045, col, mats["amber_accent"])
    make_pipe("Mayfield_Pin_R2", [(-1.06, -0.125, 0.975), (-1.06, -0.078, 0.975)], 0.0045, col, mats["amber_accent"])
    make_cyl("Mayfield_Torque_Dial", 0.016, 0.024, (-1.03, -0.152, 0.94), col, mats["amber_accent"], rotation=(math.pi * 0.5, 0.0, 0.0), bevel_width=0.002)

    # Anterior Amber Kinematic Robot-to-Mayfield Docking Receiver Bar (at X = -1.21, Z = 0.90)
    make_pipe("Mayfield_Dock_Stem", [(-1.03, 0.0, 0.885), (-1.21, 0.0, 0.90)], 0.016, col, mats["titanium_bead"])
    make_cyl("Mayfield_Dock_Bar", 0.020, 0.170, (-1.21, 0.0, 0.90), col, mats["amber_accent"], rotation=(math.pi * 0.5, 0.0, 0.0), bevel_width=0.002)


def build_mobile_wheeled_robot(col: bpy.types.Collection, mats: Dict[str, bpy.types.Material]) -> None:
    """Mobile floor-standing wheeled NeuroThread-R1 cart docked at X = -1.58, Y = 0.0."""
    xc = -1.58

    # 4 Dual-Wheel Medical Casters resting at Z = 0.0 (R = 55 mm)
    for sx in (-1, 1):
        for sy in (-1, 1):
            wx, wy = xc + (0.23 if sx > 0 else -0.25), sy * 0.24
            make_cyl(f"Caster_Tire_{sx}_{sy}", 0.055, 0.048, (wx, wy, 0.055), col, mats["rubber"], rotation=(math.pi * 0.5, 0.0, 0.0), bevel_width=0.004)
            make_cyl(f"Caster_Hub_{sx}_{sy}", 0.032, 0.052, (wx, wy, 0.055), col, mats["chrome_steel"], rotation=(math.pi * 0.5, 0.0, 0.0), bevel_width=0.002)

    # 4 Deployed Hydraulic Floor-Lock Outriggers w/ Champagne-Amber Pads anchored at Z = 0.0
    for sx in (-1, 1):
        for sy in (-1, 1):
            jx, jy = xc + sx * 0.30, sy * 0.31
            make_box(f"Brake_Housing_{sx}_{sy}", (0.065, 0.065, 0.075), (jx, jy, 0.135), col, mats["titanium_bead"], bevel_width=0.005)
            make_cyl(f"Brake_Rod_{sx}_{sy}", 0.016, 0.115, (jx, jy, 0.075), col, mats["chrome_steel"])
            make_cyl(f"Brake_Pad_{sx}_{sy}", 0.034, 0.018, (jx, jy, 0.009), col, mats["amber_accent"], bevel_width=0.002)

    # Sculpted Mobile Cart Monocoque Column (Chest height Z = 0.09 .. 0.96 m)
    make_box("Cart_Lower_Skirt", (0.62, 0.60, 0.14), (xc, 0.0, 0.16), col, mats["dark_slate"], bevel_width=0.012)
    make_box("Cart_White_Column", (0.54, 0.52, 0.72), (xc - 0.03, 0.0, 0.57), col, mats["white_shell"], bevel_width=0.026, bevel_segments=5)
    make_box("Cart_Front_Bezel", (0.09, 0.40, 0.66), (xc + 0.22, 0.0, 0.56), col, mats["titanium_bead"], bevel_width=0.010)
    make_box("Cart_Top_Collar", (0.56, 0.54, 0.045), (xc - 0.02, 0.0, 0.945), col, mats["titanium_bead"], bevel_width=0.008)
    # Cyan Locked-State LED Bands
    make_box("Cart_LED_Front", (0.016, 0.34, 0.018), (xc + 0.268, 0.0, 0.62), col, mats["led_cyan"], bevel_width=0.002)
    for sy in (-1, 1):
        make_box(f"Cart_LED_Side_{sy}", (0.30, 0.010, 0.014), (xc - 0.03, sy * 0.262, 0.68), col, mats["led_cyan"], bevel_width=0.002)

    # Ergonomic Stainless Push Handles & Clinical Touchscreen UI
    make_pipe("Cart_Push_Handle", [(xc - 0.28, -0.18, 0.88), (xc - 0.36, -0.18, 0.90), (xc - 0.36, 0.18, 0.90), (xc - 0.28, 0.18, 0.88)], 0.015, col, mats["chrome_steel"])
    make_pipe("Cart_UI_Arm", [(xc - 0.22, -0.22, 0.95), (xc - 0.30, -0.28, 1.12)], 0.014, col, mats["titanium_bead"])
    make_box("Cart_UI_Bezel", (0.024, 0.26, 0.17), (xc - 0.31, -0.29, 1.16), col, mats["titanium_bead"], bevel_width=0.005, rotation=(0.0, 0.35, -0.60))
    make_box("Cart_UI_Screen", (0.008, 0.23, 0.145), (xc - 0.320, -0.298, 1.164), col, mats["screen_ui"], bevel_width=0.001, rotation=(0.0, 0.35, -0.60))

    # Surgical-Teal Mayfield Kinematic Docking Coupler clamped onto (-1.21, 0.0, 0.90)
    make_box("Dock_Coupler_Arm", (0.14, 0.065, 0.044), (xc + 0.27, 0.0, 0.90), col, mats["titanium_bead"], bevel_width=0.005)
    make_box("Dock_Coupler_Jaw", (0.055, 0.115, 0.056), (-1.225, 0.0, 0.90), col, mats["sterile_teal"], bevel_width=0.006)

    # Telescoping Stainless Elevation Mast + Honed Granite Sub-Deck (top Z = 1.08 m)
    make_box("Lift_Mast_Inner", (0.24, 0.24, 0.16), (xc - 0.02, 0.0, 1.00), col, mats["chrome_steel"], bevel_width=0.008)
    make_box("Robot_Plinth_Bezel", (0.48, 0.44, 0.024), (xc + 0.01, 0.0, 1.062), col, mats["white_shell"], bevel_width=0.006)
    make_box("Robot_Granite_Deck", (0.42, 0.38, 0.020), (xc + 0.01, 0.0, 1.076), col, mats["granite"], bevel_width=0.002)

    # ------------------------------------------------------------------
    # Wire-Bonder Precision Module (J1 X, J2 Y, J3 Z + Airpel, Cantilever)
    # ------------------------------------------------------------------
    xd = xc + 0.02
    # J1 X-Stage
    make_box("J1_Bed", (0.34, 0.15, 0.022), (xd, 0.0, 1.097), col, mats["dark_slate"], bevel_width=0.002)
    make_box("J1_Copper_Track", (0.30, 0.032, 0.006), (xd, 0.0, 1.110), col, mats["copper_coil"], bevel_width=0.0008)
    for sy in (-1, 1):
        make_box(f"J1_White_Rail_Shroud_{sy}", (0.35, 0.018, 0.026), (xd, sy * 0.078, 1.099), col, mats["white_shell"], bevel_width=0.004)
        make_cyl(f"J1_VR4_Rail_{sy}", 0.0038, 0.32, (xd, sy * 0.048, 1.111), col, mats["chrome_steel"], rotation=(0.0, math.pi * 0.5, 0.0))
    make_box("J1_Carriage", (0.16, 0.145, 0.014), (xd, 0.0, 1.119), col, mats["titanium_bead"], bevel_width=0.002)

    # J2 Y-Stage
    make_box("J2_Bed", (0.15, 0.22, 0.020), (xd, 0.0, 1.136), col, mats["dark_slate"], bevel_width=0.002)
    make_box("J2_Copper_Track", (0.028, 0.19, 0.005), (xd, 0.0, 1.147), col, mats["copper_coil"], bevel_width=0.0008)
    for sx in (-1, 1):
        make_box(f"J2_White_Shroud_{sx}", (0.018, 0.23, 0.024), (xd + sx * 0.078, 0.0, 1.138), col, mats["white_shell"], bevel_width=0.004)
        make_cyl(f"J2_VR3_Rail_{sx}", 0.0035, 0.20, (xd + sx * 0.046, 0.0, 1.148), col, mats["chrome_steel"], rotation=(math.pi * 0.5, 0.0, 0.0))
    make_box("J2_Carriage_Deck", (0.145, 0.175, 0.016), (xd - 0.01, 0.01, 1.158), col, mats["titanium_bead"], bevel_width=0.002)

    # J3 Z Vertical Column + Exposed Airpel E16 Glass-Graphite Counterbalance
    xz = xd - 0.02
    make_box("J3_Z_Spine", (0.075, 0.078, 0.245), (xz, 0.0, 1.288), col, mats["dark_slate"], bevel_width=0.003)
    make_box("J3_Z_White_Shell", (0.092, 0.106, 0.240), (xz - 0.020, 0.0, 1.288), col, mats["white_shell"], bevel_width=0.013, bevel_segments=5)
    make_box("J3_Cyan_Slit", (0.004, 0.004, 0.125), (xz - 0.012, -0.054, 1.295), col, mats["led_cyan"], bevel_width=0.0006)
    for k in range(5):
        make_box(f"J3_Rear_Louvre_{k}", (0.005, 0.058, 0.006), (xz - 0.067, 0.0, 1.225 + k * 0.018), col, mats["dark_slate"], bevel_width=0.001)
    for sy in (-1, 1):
        make_cyl(f"J3_VR3_Vert_Rail_{sy}", 0.0034, 0.21, (xz + 0.040, sy * 0.028, 1.285), col, mats["chrome_steel"])
    make_box("J3_Z_Saddle", (0.052, 0.088, 0.065), (xz + 0.042, 0.0, 1.355), col, mats["titanium_bead"], bevel_width=0.004)

    # Airpel E16 on +Y flank (Y = +0.074 m, visible in Rear 3/4 view!)
    ay = 0.074
    make_box("Airpel_Bot_Foot", (0.030, 0.042, 0.012), (xz, ay - 0.014, 1.172), col, mats["titanium_bead"], bevel_width=0.002)
    make_cyl("Airpel_Bot_Cap", 0.011, 0.012, (xz, ay, 1.184), col, mats["titanium_bead"], bevel_width=0.001)
    make_ring("Airpel_Glass_Tube", 0.0092, 0.0072, 0.112, (xz, ay, 1.246), col, mats["glass"], bevel_width=0.0003)
    make_cyl("Airpel_Graphite_Piston", 0.0068, 0.022, (xz, ay, 1.254), col, mats["graphite"], bevel_width=0.0008)
    make_cyl("Airpel_Top_Cap", 0.011, 0.012, (xz, ay, 1.308), col, mats["titanium_bead"], bevel_width=0.001)
    make_cyl("Airpel_Rod", 0.0028, 0.092, (xz, ay, 1.308), col, mats["chrome_steel"])
    make_box("Airpel_Top_Tie", (0.054, 0.044, 0.012), (xz + 0.022, ay - 0.016, 1.354), col, mats["titanium_bead"], bevel_width=0.002)
    make_cyl("Airpel_Regulator", 0.0095, 0.020, (xz - 0.028, ay + 0.004, 1.176), col, mats["amber_accent"], bevel_width=0.001)
    make_pipe("Airpel_Tube", [(xz, ay + 0.008, 1.184), (xz - 0.018, ay + 0.014, 1.192), (xz - 0.028, ay + 0.004, 1.186)], 0.0020, col, mats["sterile_teal"])

    # 540 mm Forward Cantilever Boom extending from X = -1.55 m over patient's head at X = -1.04 m
    build_tapered_boom("Boom_Lower_Slate", col, mats["dark_slate"], xz + 0.025, -1.04, 0.072, 0.064, 1.335, 1.358, 1.338, 1.354, bevel_width=0.003)
    build_tapered_boom("Boom_Upper_White", col, mats["white_shell"], xz + 0.015, -1.028, 0.084, 0.074, 1.354, 1.390, 1.350, 1.376, bevel_width=0.008)
    for sy in (-1, 1):
        make_box(f"Boom_Amber_Trim_{sy}", (0.51, 0.003, 0.0045), (-1.29, sy * 0.038, 1.352), col, mats["amber_accent"], bevel_width=0.0008, rotation=(0.0, 0.0, sy * 0.010))

    # ------------------------------------------------------------------
    # J4 Yaw + J5 Pitch + 2019 Fig.2 7-Camera Optical Head over Craniotomy
    # ------------------------------------------------------------------
    xh = -1.04
    make_cyl("J4_Yaw_Boss", 0.038, 0.010, (xh, 0.0, 1.336), col, mats["dark_slate"], bevel_width=0.0012)
    make_cyl("J4_Yaw_Amber", 0.037, 0.008, (xh, 0.0, 1.327), col, mats["amber_accent"], bevel_width=0.001)
    make_cyl("J4_Yaw_Housing", 0.035, 0.020, (xh, 0.0, 1.313), col, mats["titanium_bead"], bevel_width=0.0012)
    make_box("J5_Clevis_Top", (0.044, 0.112, 0.014), (xh, 0.0, 1.298), col, mats["titanium_bead"], bevel_width=0.003)
    for sy in (-1, 1):
        make_box(f"J5_Arm_{sy}", (0.036, 0.012, 0.034), (xh, sy * 0.051, 1.280), col, mats["titanium_bead"], bevel_width=0.002)
        make_cyl(f"J5_Halbach_Cap_{sy}", 0.023, 0.012, (xh, sy * 0.060, 1.274), col, mats["dark_slate"], rotation=(math.pi * 0.5, 0.0, 0.0), bevel_width=0.0015)
        make_cyl(f"J5_Halbach_Amber_{sy}", 0.019, 0.004, (xh, sy * 0.066, 1.274), col, mats["amber_accent"], rotation=(math.pi * 0.5, 0.0, 0.0), bevel_width=0.0008)

    # Pitch Pivot at Z = 1.274 m (tilted 10 deg to follow gyrus normal!)
    pivot = bpy.data.objects.new("Head_Pitch_Pivot", None)
    pivot.location = (xh, 0.0, 1.274)
    pivot.rotation_euler = (0.0, math.radians(10.0), math.radians(20.0))
    col.objects.link(pivot)

    z_tip = -0.195  # hovers needle tip at ~1.080 m (right above craniotomy 1.061 m)
    tip_vec = Vector((0.0, 0.0, z_tip))

    make_cyl("Optical_Pitch_Hub", 0.042, 0.024, (0.0, 0.0, 0.0), col, mats["dark_slate"], bevel_width=0.002, parent=pivot)
    make_cyl("VCA_Core", 0.022, 0.095, (0.0, 0.0, z_tip + 0.115), col, mats["titanium_bead"], bevel_width=0.0015, parent=pivot)
    make_frustum("Optical_White_Visor", 0.046, 0.039, 0.072, (0.0, 0.0, z_tip + 0.110), col, mats["white_shell"], bevel_width=0.005, parent=pivot)
    make_ring("Optical_Dark_Ring", 0.048, 0.024, 0.024, (0.0, 0.0, z_tip + 0.052), col, mats["dark_slate"], bevel_width=0.002, parent=pivot)
    make_ring("Kinematic_Teal_Collar", 0.025, 0.015, 0.010, (0.0, 0.0, z_tip + 0.062), col, mats["sterile_teal"], bevel_width=0.001, parent=pivot)
    for k in range(3):
        a = math.radians(30.0 + 120.0 * k)
        make_sphere(f"Kinematic_Ball_{k}", 0.0032, (0.021 * math.cos(a), 0.021 * math.sin(a), z_tip + 0.054), col, mats["ceramic_ball"], parent=pivot)

    def add_cam(cid, pm, rb, lb, m_bez):
        lx, ly, lz = pm[0] * 0.001, pm[1] * 0.001, z_tip + pm[2] * 0.001
        pod = bpy.data.objects.new(f"{cid}_Pod", None)
        pod.location = (lx, ly, lz)
        aim_at(pod, tip_vec)
        col.objects.link(pod)
        pod.parent = pivot
        make_cyl(f"{cid}_Body", rb, lb, (0.0, 0.0, lb * 0.35), col, mats["matte_black"], bevel_width=0.0007, parent=pod)
        make_cyl(f"{cid}_Bezel", rb * 1.07, lb * 0.24, (0.0, 0.0, -lb * 0.04), col, m_bez, bevel_width=0.0005, parent=pod)
        make_cyl(f"{cid}_Lens", rb * 0.72, 0.003, (0.0, 0.0, -lb * 0.14), col, mats["lens_ar"], bevel_width=0.0002, parent=pod)

    # 2019 Fig. 2 Cameras (rotated +90 around Z locally so stereo/wide face anterior/lateral side)
    for i, (cx, cy) in enumerate([(23.4, 23.4), (-23.4, 23.4), (-23.4, -23.4), (23.4, -23.4)], start=1):
        add_cam(f"CAM_N{i}", (cx, cy, 34.0), 0.0070, 0.020, mats["amber_accent"])
    for i, cy in enumerate([-32.0, 32.0], start=1):
        add_cam(f"CAM_S{i}", (-37.2, cy, 82.0), 0.0088, 0.026, mats["titanium_bead"])
    add_cam("CAM_W1", (-43.1, 0.0, 122.0), 0.0105, 0.030, mats["sterile_teal"])

    for lid, pm, lmat in [
        ("LED_1", (34.0, 0.0, 44.0), mats["led_405"]),
        ("LED_2", (0.0, 34.0, 44.0), mats["led_525"]),
        ("LED_3", (-34.0, 0.0, 44.0), mats["led_650"]),
        ("LED_4", (0.0, -34.0, 44.0), mats["led_white"]),
    ]:
        pod = bpy.data.objects.new(f"{lid}_Pod", None)
        pod.location = (pm[0] * 0.001, pm[1] * 0.001, z_tip + pm[2] * 0.001)
        aim_at(pod, tip_vec)
        col.objects.link(pod)
        pod.parent = pivot
        make_cyl(f"{lid}_Baz", 0.0052, 0.009, (0.0, 0.0, 0.003), col, mats["titanium_bead"], parent=pod)
        make_cyl(f"{lid}_Emit", 0.0038, 0.003, (0.0, 0.0, -0.002), col, lmat, parent=pod)

    # Sterile Cartridge, DLC Collar, W-25Re Micro-Needle & Pincher
    make_frustum("Sterile_Cartridge", 0.010, 0.015, 0.024, (0.0, 0.0, z_tip + 0.042), col, mats["polycarb"], bevel_width=0.001, parent=pivot)
    make_cyl("Load_Cell_Hub", 0.0072, 0.008, (0.0, 0.0, z_tip + 0.029), col, mats["titanium_bead"], parent=pivot)
    make_cyl("DLC_Collar", 0.0021, 0.0055, (0.0, 0.0, z_tip + 0.010), col, mats["dlc"], parent=pivot)
    make_frustum("W25Re_Needle_Prox", 0.00075, 0.00110, 0.018, (0.0, 0.0, z_tip + 0.018), col, mats["chrome_steel"], parent=pivot)
    make_frustum("W25Re_Needle_Tip", 0.00022, 0.00075, 0.0095, (0.0, 0.0, z_tip + 0.0048), col, mats["chrome_steel"], parent=pivot)
    make_pipe("Pincher_Wire", [(0.0026, 0.0, z_tip + 0.025), (0.0020, 0.0, z_tip + 0.011), (0.0007, 0.0, z_tip + 0.0022)], 0.00028, col, mats["amber_accent"], parent=pivot)
    make_pipe("PI_Thread", [(0.0070, 0.004, z_tip + 0.023), (0.0038, 0.002, z_tip + 0.009), (0.0003, 0.0002, z_tip + 0.0008)], 0.00018, col, mats["polyimide_gold"], parent=pivot)


def build_or_peripherals(col: bpy.types.Collection, mats: Dict[str, bpy.types.Material]) -> None:
    # A. Sterile Mayo Instrument Stand (Right of head/bed, unobstructed corridor)
    mx, my = -0.42, -0.78
    make_box("Mayo_Base", (0.42, 0.34, 0.036), (mx, my, 0.018), col, mats["chrome_steel"], bevel_width=0.005)
    make_cyl("Mayo_Pole", 0.016, 0.90, (mx, my - 0.11, 0.48), col, mats["chrome_steel"])
    make_box("Mayo_Tray", (0.46, 0.34, 0.026), (mx, my + 0.04, 0.94), col, mats["drape_teal"], bevel_width=0.005)
    make_box("Mayo_Instr_Pack", (0.28, 0.18, 0.014), (mx, my + 0.04, 0.96), col, mats["chrome_steel"], bevel_width=0.002)

    # B. Scrub Nurse Back Table (Y = -1.35 m)
    sx, sy = 0.35, -1.35
    make_box("Scrub_Top", (1.08, 0.56, 0.038), (sx, sy, 0.88), col, mats["drape_teal"], bevel_width=0.008)
    make_box("Scrub_Shelf", (1.02, 0.50, 0.026), (sx, sy, 0.28), col, mats["chrome_steel"], bevel_width=0.005)
    for lx in (-0.48, 0.48):
        for ly in (-0.23, 0.23):
            make_cyl(f"Scrub_Leg_{lx}_{ly}", 0.016, 0.86, (sx + lx, sy + ly, 0.44), col, mats["chrome_steel"])
    make_box("Scrub_Cartridge_Box", (0.24, 0.18, 0.045), (sx - 0.18, sy, 0.922), col, mats["white_shell"], bevel_width=0.006)
    make_box("Scrub_Tray_Steel", (0.30, 0.22, 0.018), (sx + 0.20, sy, 0.908), col, mats["chrome_steel"], bevel_width=0.003)

    # C. Anesthesia Workstation & Long Breathing Circuit (Foot-Left X = +1.15, Y = +1.08)
    ax, ay = 1.15, 1.08
    make_box("Anes_Cabinet", (0.66, 0.58, 1.18), (ax, ay, 0.62), col, mats["white_shell"], bevel_width=0.016, bevel_segments=4)
    make_box("Anes_Drawer_Ti", (0.54, 0.04, 0.22), (ax - 0.02, ay - 0.28, 0.44), col, mats["titanium_bead"], bevel_width=0.004)
    make_box("Anes_Drawer_Amber", (0.54, 0.04, 0.22), (ax - 0.02, ay - 0.28, 0.72), col, mats["amber_accent"], bevel_width=0.004)
    make_cyl("Anes_Bellows", 0.072, 0.22, (ax + 0.18, ay - 0.14, 1.32), col, mats["glass"])
    make_box("Anes_Mon_Bezel", (0.36, 0.04, 0.26), (ax - 0.08, ay - 0.12, 1.44), col, mats["dark_slate"], bevel_width=0.006, rotation=(0.0, 0.0, -0.55))
    make_box("Anes_Mon_Scr", (0.32, 0.012, 0.22), (ax - 0.092, ay - 0.135, 1.44), col, mats["screen_ui"], bevel_width=0.001, rotation=(0.0, 0.0, -0.55))
    make_pipe("Vent_Breathing_Circuit", [(ax - 0.24, ay - 0.20, 1.02), (0.78, 0.36, 0.85), (-0.30, 0.25, 0.84), (-0.95, 0.12, 0.94)], 0.015, col, mats["sterile_teal"])

    # D. Neuro-Navigation Cart (X = -0.75, Y = +1.76, direct camera/OCT registration without external IR tower)
    nx, ny = -0.75, 1.76
    make_box("Nav_Cart", (0.54, 0.46, 1.02), (nx, ny, 0.54), col, mats["dark_slate"], bevel_width=0.012)
    make_box("Nav_Scr_L_Bez", (0.44, 0.035, 0.28), (nx - 0.18, ny - 0.16, 1.28), col, mats["dark_slate"], bevel_width=0.005, rotation=(0.0, 0.0, 0.14))
    make_box("Nav_Scr_L", (0.40, 0.014, 0.24), (nx - 0.183, ny - 0.174, 1.28), col, mats["screen_ui"], bevel_width=0.002, rotation=(0.0, 0.0, 0.14))
    make_box("Nav_Scr_R_Bez", (0.44, 0.035, 0.28), (nx + 0.26, ny - 0.16, 1.28), col, mats["dark_slate"], bevel_width=0.005, rotation=(0.0, 0.0, -0.14))
    make_box("Nav_Scr_R", (0.40, 0.014, 0.24), (nx + 0.257, ny - 0.174, 1.28), col, mats["screen_ui"], bevel_width=0.002, rotation=(0.0, 0.0, -0.14))

    # E. Dual Ceiling-Mounted Sculpted Surgical Shadowless Lamps (Z = 2.25 .. 2.70 m)
    make_cyl("Ceiling_Lamp_Hub", 0.085, 0.24, (-0.35, 0.0, 2.66), col, mats["chrome_steel"])
    for idx, (lx, ly, tilt_x) in enumerate([(-0.92, -0.78, 0.30), (-0.75, 0.85, -0.32)], start=1):
        make_pipe(f"Lamp_Arm_{idx}", [(-0.35, 0.0, 2.56), (lx * 0.7, ly * 0.7, 2.48), (lx, ly, 2.28)], 0.022, col, mats["white_shell"])
        make_cyl(f"Lamp_Disk_{idx}", 0.22, 0.055, (lx, ly, 2.24), col, mats["white_shell"], bevel_width=0.012, rotation=(tilt_x, 0.10, 0.0))
        make_cyl(f"Lamp_Face_{idx}", 0.18, 0.014, (lx, ly, 2.215), col, mats["lamp_glow"], rotation=(tilt_x, 0.10, 0.0))


# ---------------------------------------------------------------------------
# Studio & OR Lighting + 4 Architectural Camera Views
# ---------------------------------------------------------------------------

def _add_area_light(name, loc, tgt, energy, sx, sy, col_rgb, col):
    ld = bpy.data.lights.new(name=name, type="AREA")
    ld.shape = "RECTANGLE"
    ld.size = sx
    ld.size_y = sy
    ld.energy = energy
    ld.color = col_rgb
    lo = bpy.data.objects.new(name, ld)
    lo.location = loc
    aim_at(lo, Vector(tgt))
    col.objects.link(lo)
    return lo


def build_lights(col: bpy.types.Collection) -> None:
    world = bpy.data.worlds.new("OR_World")
    bpy.context.scene.world = world
    if getattr(world, "node_tree", None) is None:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.36, 0.40, 0.46, 1.0)
        bg.inputs["Strength"].default_value = 0.28

    _add_area_light("OR_Key_Soft", (-2.1, -2.0, 2.45), (-0.7, 0.0, 0.85), 210.0, 1.8, 1.4, (1.0, 0.98, 0.95), col)
    _add_area_light("OR_Fill_Cool", (2.0, -1.5, 2.20), (-0.5, 0.0, 0.85), 95.0, 1.8, 1.4, (0.86, 0.92, 1.0), col)
    _add_area_light("OR_Rim_Back", (-0.5, 2.2, 2.55), (-1.1, 0.0, 1.0), 120.0, 2.2, 0.6, (0.94, 0.97, 1.0), col)
    _add_area_light("OR_Head_Catch", (-1.35, -0.55, 0.92), (-1.04, 0.0, 1.15), 11.0, 0.35, 0.28, (0.94, 0.98, 1.0), col)


def create_cam(name, location, target, lens_mm, col, fstop=8.0, use_dof=False):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens_mm
    cd.clip_start = 0.02
    cd.clip_end = 40.0
    if use_dof:
        cd.dof.use_dof = True
        cd.dof.focus_distance = (Vector(target) - Vector(location)).length
        cd.dof.aperture_fstop = fstop
    co = bpy.data.objects.new(name, cd)
    co.location = location
    aim_at(co, Vector(target))
    col.objects.link(co)
    return co


def build_cameras(col: bpy.types.Collection) -> Dict[str, bpy.types.Object]:
    return {
        "render_01_or_hero_34": create_cam(
            "Cam_OR_Hero_34",
            location=(-3.22, -2.95, 1.82),
            target=(-0.55, 0.05, 0.68),
            lens_mm=35.0,
            col=col,
        ),
        "render_02_or_head_mayfield_closeup": create_cam(
            "Cam_OR_Head_Closeup",
            location=(-1.56, -0.90, 1.16),
            target=(-1.08, 0.0, 1.06),
            lens_mm=42.0,
            col=col,
            fstop=11.0,
            use_dof=True,
        ),
        "render_03_or_side_profile": create_cam(
            "Cam_OR_Side_Profile",
            location=(-0.82, -3.45, 0.92),
            target=(-0.82, 0.0, 0.68),
            lens_mm=38.0,
            col=col,
        ),
        "render_04_or_rear_34_cart_and_drivetrain": create_cam(
            "Cam_OR_Rear_34",
            location=(-3.38, 2.08, 1.54),
            target=(-1.12, 0.0, 0.65),
            lens_mm=36.0,
            col=col,
        ),
    }


def build_scene() -> Dict[str, bpy.types.Object]:
    clear_scene()
    col_env = get_or_create_collection("OR_Architecture")
    col_or = get_or_create_collection("OR_Table_And_Equipment")
    col_bot = get_or_create_collection("NeuroThread_R1_Mobile_Cart")
    col_cam = get_or_create_collection("Studio_Cameras")

    mats = build_materials()
    build_or_room(col_env, mats)
    build_lights(col_env)
    build_or_table_patient_mayfield(col_or, mats)
    build_or_peripherals(col_or, mats)
    build_mobile_wheeled_robot(col_bot, mats)
    return build_cameras(col_cam)


def render_stills(cams: Dict[str, bpy.types.Object]) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    configure_cycles(samples=96, width=1920, height=1080)
    scene = bpy.context.scene
    scene.camera = cams["render_01_or_hero_34"]
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    print(f"[OR-ID] Saved master blend: {BLEND_PATH}", flush=True)

    for key, cam in cams.items():
        scene.camera = cam
        out_png = os.path.join(OUT_DIR, f"{key}.png")
        scene.render.filepath = out_png
        bpy.ops.render.render(write_still=True)
        print(f"[OR-ID] Rendered: {out_png}", flush=True)


def render_turntable(total_frames: int = 120) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TURNT_FRAMES_DIR, exist_ok=True)

    configure_cycles(samples=32, width=1280, height=720)
    scene = bpy.context.scene
    col_cam = get_or_create_collection("Studio_Cameras")
    turnt_cam = create_cam("Cam_OR_Turntable", (-2.6, -2.2, 1.85), (-0.70, 0.0, 0.88), 38.0, col_cam)
    scene.camera = turnt_cam

    center = Vector((-0.70, 0.0, 0.72))
    radius = 3.15
    for f in range(total_frames):
        theta = math.radians(-135.0) + 2.0 * math.pi * (f / total_frames)
        cam_pos = Vector((
            center.x + radius * math.cos(theta),
            center.y + radius * math.sin(theta),
            1.72 + 0.14 * math.sin(2.0 * math.pi * f / total_frames),
        ))
        turnt_cam.location = cam_pos
        aim_at(turnt_cam, center)
        scene.render.filepath = os.path.join(TURNT_FRAMES_DIR, f"frame_{f:04d}.png")
        bpy.ops.render.render(write_still=True)

    subprocess.run(
        [
            FFMPEG, "-v", "error", "-y",
            "-framerate", "30",
            "-i", os.path.join(TURNT_FRAMES_DIR, "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-movflags", "+faststart", MP4_PATH,
        ],
        check=True,
    )
    shutil.rmtree(TURNT_FRAMES_DIR, ignore_errors=True)
    print(f"[OR-ID] Encoded OR orbit video: {MP4_PATH}", flush=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stills", "turntable", "all"], default="stills")
    args = ap.parse_args(argv)

    cams = build_scene()
    if args.mode in ("stills", "all"):
        render_stills(cams)
    if args.mode in ("turntable", "all"):
        render_turntable(total_frames=120)


if __name__ == "__main__":
    main()
