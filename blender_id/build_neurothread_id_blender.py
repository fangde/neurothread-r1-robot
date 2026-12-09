"""NeuroThread-R1 Medical Industrial Design & Blender 5.3 Cycles Metal Renderer.

Builds a production-grade industrial design 3D assembly of NeuroThread-R1
combining Woke-Studio-inspired clinical minimalism (sculpted satin medical white,
bead-blasted anodized titanium, champagne-amber joint accents, surgical-teal
sterile quick-swap boundary) with exact engineering geometry:
  - Wire-Bonder horizontal X (J1) + Y (J2) ironless linear stages on granite slab
  - Rear vertical Z column (J3) + Airpel E16 glass-graphite counterbalance
  - 225 mm forward cantilever boom (100% open overhead surgical corridor)
  - J4 Yaw (±180 deg) turret + J5 Pitch (±25 deg) clevis with OD52 Halbach caps
  - JMIR 2019 Fig. 2 (A-G) 7-camera AR-coated optical stack + 4-LED ring + OCT
  - 3-ball kinematic sterile needle-pincher cartridge above Ø22 mm craniotomy bay

Run with Blender 5.3.0:
  /Applications/Blender.app/Contents/MacOS/Blender -b \
    --python build_neurothread_id_blender.py -- --mode stills
  /Applications/Blender.app/Contents/MacOS/Blender -b \
    --python build_neurothread_id_blender.py -- --mode turntable
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from typing import Dict, Iterable, List, Optional, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector


OUT_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/blender_id"
TURNT_FRAMES_DIR = os.path.join(OUT_DIR, "turntable_frames")
BLEND_PATH = os.path.join(OUT_DIR, "neurothread_r1_industrial_design.blend")
MP4_PATH = os.path.join(OUT_DIR, "neurothread_r1_blender_turntable.mp4")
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


def link_obj(obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# Cycles Metal + AgX Setup
# ---------------------------------------------------------------------------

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
    scene.view_settings.exposure = 0.15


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
    alpha: float = 1.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Alpha"].default_value = alpha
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
        bsdf.inputs["Subsurface Scale"].default_value = 0.004
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emission_color
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def _make_granite_material() -> bpy.types.Material:
    mat = _new_bsdf_mat(
        "Granite_Black_Honed",
        base_color=(0.045, 0.048, 0.052, 1.0),
        metallic=0.04,
        roughness=0.34,
        coat_weight=0.18,
        coat_roughness=0.22,
    )
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 320.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.72
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.36
    ramp.color_ramp.elements[0].color = (0.028, 0.031, 0.036, 1.0)
    ramp.color_ramp.elements[1].position = 0.68
    ramp.color_ramp.elements[1].color = (0.115, 0.120, 0.128, 1.0)
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def build_materials() -> Dict[str, bpy.types.Material]:
    return {
        "white_shell": _new_bsdf_mat(
            "Medical_Pearl_White",
            base_color=(0.86, 0.875, 0.895, 1.0),
            metallic=0.0,
            roughness=0.26,
            coat_weight=0.35,
            coat_roughness=0.14,
        ),
        "warm_gray": _new_bsdf_mat(
            "Medical_Cool_Gray",
            base_color=(0.66, 0.69, 0.725, 1.0),
            metallic=0.05,
            roughness=0.34,
            coat_weight=0.15,
            coat_roughness=0.20,
        ),
        "titanium_bead": _new_bsdf_mat(
            "Titanium_Bead_Blasted",
            base_color=(0.44, 0.465, 0.495, 1.0),
            metallic=0.92,
            roughness=0.28,
        ),
        "dark_slate": _new_bsdf_mat(
            "Anodized_Dark_Slate",
            base_color=(0.065, 0.072, 0.085, 1.0),
            metallic=0.88,
            roughness=0.24,
        ),
        "matte_black": _new_bsdf_mat(
            "Optical_Matte_Black",
            base_color=(0.025, 0.028, 0.032, 1.0),
            metallic=0.25,
            roughness=0.52,
        ),
        "chrome_steel": _new_bsdf_mat(
            "Precision_Ground_Steel",
            base_color=(0.82, 0.84, 0.86, 1.0),
            metallic=1.0,
            roughness=0.09,
        ),
        "amber_accent": _new_bsdf_mat(
            "Champagne_Amber_Anodized",
            base_color=(0.84, 0.56, 0.19, 1.0),
            metallic=0.94,
            roughness=0.20,
        ),
        "copper_coil": _new_bsdf_mat(
            "Copper_Stator_Coil",
            base_color=(0.82, 0.36, 0.16, 1.0),
            metallic=0.98,
            roughness=0.19,
        ),
        "sterile_teal": _new_bsdf_mat(
            "Surgical_Teal_Boundary",
            base_color=(0.04, 0.50, 0.48, 1.0),
            metallic=0.12,
            roughness=0.26,
            coat_weight=0.45,
            coat_roughness=0.10,
        ),
        "graphite": _new_bsdf_mat(
            "Airpel_Graphite_Piston",
            base_color=(0.06, 0.06, 0.065, 1.0),
            metallic=0.18,
            roughness=0.44,
        ),
        "ceramic_ball": _new_bsdf_mat(
            "Si3N4_Ceramic_Ball",
            base_color=(0.14, 0.15, 0.165, 1.0),
            metallic=0.15,
            roughness=0.06,
            coat_weight=0.70,
            coat_roughness=0.03,
        ),
        "glass_borosilicate": _new_bsdf_mat(
            "Borosilicate_Glass",
            base_color=(0.94, 0.98, 0.99, 1.0),
            metallic=0.0,
            roughness=0.025,
            transmission=0.96,
            ior=1.47,
        ),
        "polycarb_sterile": _new_bsdf_mat(
            "Sterile_Polycarbonate",
            base_color=(0.86, 0.95, 0.97, 1.0),
            metallic=0.0,
            roughness=0.10,
            transmission=0.78,
            ior=1.58,
        ),
        "lens_ar": _new_bsdf_mat(
            "Optical_AR_Coated_Lens",
            base_color=(0.10, 0.14, 0.28, 1.0),
            metallic=0.0,
            roughness=0.015,
            transmission=0.88,
            ior=1.54,
            coat_weight=0.65,
            coat_roughness=0.02,
            thin_film_nm=430.0,
            thin_film_ior=1.38,
        ),
        "dlc_collar": _new_bsdf_mat(
            "DLC_Guide_Collar",
            base_color=(0.05, 0.07, 0.10, 1.0),
            metallic=0.65,
            roughness=0.14,
            coat_weight=0.5,
        ),
        "polyimide_gold": _new_bsdf_mat(
            "Polyimide_Thread_PI",
            base_color=(0.88, 0.62, 0.10, 1.0),
            metallic=0.15,
            roughness=0.22,
            transmission=0.25,
        ),
        "cortex_tissue": _new_bsdf_mat(
            "Cortical_Tissue_Phantom",
            base_color=(0.78, 0.44, 0.42, 1.0),
            metallic=0.0,
            roughness=0.28,
            coat_weight=0.55,
            coat_roughness=0.12,
            subsurface=0.35,
        ),
        "vessel_red": _new_bsdf_mat(
            "Cortical_Microvessel",
            base_color=(0.56, 0.04, 0.05, 1.0),
            metallic=0.0,
            roughness=0.18,
            coat_weight=0.65,
            coat_roughness=0.08,
        ),
        "rubber_foot": _new_bsdf_mat(
            "Elastomer_Isolation_Pad",
            base_color=(0.04, 0.042, 0.046, 1.0),
            metallic=0.0,
            roughness=0.68,
        ),
        "granite": _make_granite_material(),
        "led_cyan": _new_bsdf_mat(
            "Status_LED_Cyan",
            base_color=(0.12, 0.85, 0.96, 1.0),
            roughness=0.2,
            emission_color=(0.12, 0.88, 1.0, 1.0),
            emission_strength=5.5,
        ),
        "led_405": _new_bsdf_mat(
            "LED_405nm_Violet",
            base_color=(0.35, 0.12, 0.95, 1.0),
            roughness=0.2,
            emission_color=(0.45, 0.16, 1.0, 1.0),
            emission_strength=7.0,
        ),
        "led_525": _new_bsdf_mat(
            "LED_525nm_Emerald",
            base_color=(0.08, 0.90, 0.36, 1.0),
            roughness=0.2,
            emission_color=(0.10, 0.95, 0.40, 1.0),
            emission_strength=6.5,
        ),
        "led_650": _new_bsdf_mat(
            "LED_650nm_Ruby",
            base_color=(0.95, 0.12, 0.14, 1.0),
            roughness=0.2,
            emission_color=(1.0, 0.14, 0.16, 1.0),
            emission_strength=6.5,
        ),
        "led_white": _new_bsdf_mat(
            "LED_WarmWhite",
            base_color=(1.0, 0.96, 0.90, 1.0),
            roughness=0.2,
            emission_color=(1.0, 0.96, 0.90, 1.0),
            emission_strength=6.0,
        ),
        "studio_cyc": _new_bsdf_mat(
            "Studio_Cyclorama",
            base_color=(0.56, 0.60, 0.65, 1.0),
            metallic=0.0,
            roughness=0.58,
        ),
    }


# ---------------------------------------------------------------------------
# Clean Procedural Mesh Helpers (Blender 5.3 compatible — zero use_auto_smooth)
# ---------------------------------------------------------------------------

def _finalize_mesh(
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


def make_box(
    name: str,
    size: Tuple[float, float, float],
    center: Tuple[float, float, float],
    col: bpy.types.Collection,
    mat: bpy.types.Material,
    bevel_width: float = 0.0025,
    bevel_segments: int = 3,
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent: Optional[bpy.types.Object] = None,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    return _finalize_mesh(
        bm, name, col, mat, location=center, rotation=rotation,
        bevel_width=bevel_width, bevel_segments=bevel_segments, smooth=True, parent=parent
    )


def make_cylinder(
    name: str,
    radius: float,
    depth: float,
    center: Tuple[float, float, float],
    col: bpy.types.Collection,
    mat: bpy.types.Material,
    segments: int = 64,
    bevel_width: float = 0.0008,
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent: Optional[bpy.types.Object] = None,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    return _finalize_mesh(
        bm, name, col, mat, location=center, rotation=rotation,
        bevel_width=bevel_width, bevel_segments=2, smooth=True, parent=parent
    )


def make_cone_frustum(
    name: str,
    radius1: float,
    radius2: float,
    depth: float,
    center: Tuple[float, float, float],
    col: bpy.types.Collection,
    mat: bpy.types.Material,
    segments: int = 48,
    bevel_width: float = 0.0,
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent: Optional[bpy.types.Object] = None,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius1,
        radius2=radius2,
        depth=depth,
    )
    return _finalize_mesh(
        bm, name, col, mat, location=center, rotation=rotation,
        bevel_width=bevel_width, bevel_segments=2, smooth=True, parent=parent
    )


def make_tube_ring(
    name: str,
    r_outer: float,
    r_inner: float,
    depth: float,
    center: Tuple[float, float, float],
    col: bpy.types.Collection,
    mat: bpy.types.Material,
    segments: int = 64,
    bevel_width: float = 0.0006,
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent: Optional[bpy.types.Object] = None,
) -> bpy.types.Object:
    bm = bmesh.new()
    hz = depth * 0.5
    top_out = []
    top_in = []
    bot_out = []
    bot_in = []
    for i in range(segments):
        a = 2.0 * math.pi * i / segments
        ca, sa = math.cos(a), math.sin(a)
        top_out.append(bm.verts.new((r_outer * ca, r_outer * sa, hz)))
        top_in.append(bm.verts.new((r_inner * ca, r_inner * sa, hz)))
        bot_out.append(bm.verts.new((r_outer * ca, r_outer * sa, -hz)))
        bot_in.append(bm.verts.new((r_inner * ca, r_inner * sa, -hz)))
    for i in range(segments):
        j = (i + 1) % segments
        bm.faces.new((top_in[i], top_out[i], top_out[j], top_in[j]))
        bm.faces.new((bot_out[i], bot_in[i], bot_in[j], bot_out[j]))
        bm.faces.new((bot_out[i], top_out[i], top_out[j], bot_out[j]))
        bm.faces.new((top_in[i], bot_in[i], bot_in[j], top_in[j]))

    return _finalize_mesh(
        bm, name, col, mat, location=center, rotation=rotation,
        bevel_width=bevel_width, bevel_segments=2, smooth=True, parent=parent
    )


def make_c_cradle(
    name: str,
    r_outer: float,
    r_inner: float,
    height: float,
    theta_start_deg: float,
    theta_end_deg: float,
    center: Tuple[float, float, float],
    col: bpy.types.Collection,
    mat: bpy.types.Material,
    steps: int = 40,
    bevel_width: float = 0.002,
    parent: Optional[bpy.types.Object] = None,
) -> bpy.types.Object:
    bm = bmesh.new()
    hz = height * 0.5
    top_out, top_in, bot_out, bot_in = [], [], [], []
    for k in range(steps + 1):
        a = math.radians(theta_start_deg + (theta_end_deg - theta_start_deg) * (k / steps))
        ca, sa = math.cos(a), math.sin(a)
        top_out.append(bm.verts.new((r_outer * ca, r_outer * sa, hz)))
        top_in.append(bm.verts.new((r_inner * ca, r_inner * sa, hz)))
        bot_out.append(bm.verts.new((r_outer * ca, r_outer * sa, -hz)))
        bot_in.append(bm.verts.new((r_inner * ca, r_inner * sa, -hz)))
    for k in range(steps):
        bm.faces.new((top_in[k], top_out[k], top_out[k + 1], top_in[k + 1]))
        bm.faces.new((bot_out[k], bot_in[k], bot_in[k + 1], bot_out[k + 1]))
        bm.faces.new((bot_out[k], top_out[k], top_out[k + 1], bot_out[k + 1]))
        bm.faces.new((top_in[k], bot_in[k], bot_in[k + 1], top_in[k + 1]))
    # end caps
    bm.faces.new((bot_in[0], top_in[0], top_out[0], bot_out[0]))
    bm.faces.new((bot_out[-1], top_out[-1], top_in[-1], bot_in[-1]))

    return _finalize_mesh(
        bm, name, col, mat, location=center, bevel_width=bevel_width, bevel_segments=3, smooth=True, parent=parent
    )


def make_curve_pipe(
    name: str,
    points: List[Tuple[float, float, float]],
    radius: float,
    col: bpy.types.Collection,
    mat: bpy.types.Material,
    parent: Optional[bpy.types.Object] = None,
) -> bpy.types.Object:
    curve = bpy.data.curves.new(name + "_curve", type="CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 16
    curve.bevel_depth = radius
    curve.bevel_resolution = 6
    spline = curve.splines.new("NURBS")
    spline.points.add(len(points) - 1)
    for i, (px, py, pz) in enumerate(points):
        spline.points[i].co = (px, py, pz, 1.0)
    spline.use_endpoint_u = True
    spline.order_u = min(4, len(points))

    obj = bpy.data.objects.new(name, curve)
    obj.data.materials.append(mat)
    col.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def make_sphere(
    name: str,
    radius: float,
    center: Tuple[float, float, float],
    col: bpy.types.Collection,
    mat: bpy.types.Material,
    parent: Optional[bpy.types.Object] = None,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=28, v_segments=18, radius=radius)
    return _finalize_mesh(bm, name, col, mat, location=center, smooth=True, parent=parent)


def aim_object_at(obj: bpy.types.Object, target_pos: Vector, axis_local: str = "-Z") -> None:
    direction = target_pos - Vector(obj.location)
    if direction.length < 1e-8:
        return
    if axis_local == "-Z":
        quat = direction.to_track_quat("-Z", "Y")
    else:
        quat = direction.to_track_quat(axis_local, "Z")
    obj.rotation_euler = quat.to_euler()


def build_tapered_boom_shell(
    name: str,
    col: bpy.types.Collection,
    mat: bpy.types.Material,
    y_back: float,
    y_front: float,
    w_back: float,
    w_front: float,
    z_bot_back: float,
    z_top_back: float,
    z_bot_front: float,
    z_top_front: float,
    bevel_width: float = 0.008,
) -> bpy.types.Object:
    bm = bmesh.new()
    v0 = bm.verts.new((-w_back * 0.5, y_back, z_bot_back))
    v1 = bm.verts.new((w_back * 0.5, y_back, z_bot_back))
    v2 = bm.verts.new((w_back * 0.5, y_back, z_top_back))
    v3 = bm.verts.new((-w_back * 0.5, y_back, z_top_back))

    v4 = bm.verts.new((-w_front * 0.5, y_front, z_bot_front))
    v5 = bm.verts.new((w_front * 0.5, y_front, z_bot_front))
    v6 = bm.verts.new((w_front * 0.5, y_front, z_top_front))
    v7 = bm.verts.new((-w_front * 0.5, y_front, z_top_front))

    bm.faces.new((v0, v1, v2, v3))
    bm.faces.new((v5, v4, v7, v6))
    bm.faces.new((v4, v5, v1, v0))
    bm.faces.new((v3, v2, v6, v7))
    bm.faces.new((v4, v0, v3, v7))
    bm.faces.new((v1, v5, v6, v2))

    return _finalize_mesh(bm, name, col, mat, bevel_width=bevel_width, bevel_segments=4, smooth=True)


# ---------------------------------------------------------------------------
# Subassembly Builders (Exact Mechanical Connectivity + Industrial Design)
# ---------------------------------------------------------------------------

def build_studio_cyclorama(col: bpy.types.Collection, mats: Dict[str, bpy.types.Material]) -> None:
    """360-degree seamless concave studio floor & wall bowl so no edge ever shows."""
    bm = bmesh.new()
    n_rad = 64
    # Radial profile (radius r, height z): flat table center -> concave cove -> tall backdrop wall
    profile = [
        (0.0, 0.0),
        (1.45, 0.0),
    ]
    r_cove = 0.85
    for k in range(1, 15):
        a = -math.pi * 0.5 + (math.pi * 0.5) * (k / 14.0)
        profile.append((1.45 + r_cove * math.cos(a), r_cove + r_cove * math.sin(a)))
    profile.append((1.45 + r_cove, 2.2))

    rings = []
    center_v = bm.verts.new((0.0, 0.0, 0.0))
    for pr, pz in profile[1:]:
        ring = []
        for s in range(n_rad):
            ang = 2.0 * math.pi * s / n_rad
            ring.append(bm.verts.new((pr * math.cos(ang), pr * math.sin(ang), pz)))
        rings.append(ring)

    # Center fan (facing +Z upward)
    for s in range(n_rad):
        sn = (s + 1) % n_rad
        bm.faces.new((center_v, rings[0][s], rings[0][sn]))

    # Concentric quads facing inward/upward
    for ri in range(len(rings) - 1):
        for s in range(n_rad):
            sn = (s + 1) % n_rad
            bm.faces.new((rings[ri][s], rings[ri + 1][s], rings[ri + 1][sn], rings[ri][sn]))

    _finalize_mesh(bm, "Studio_Cyclorama", col, mats["studio_cyc"], smooth=True)


def build_base_and_anterior_bay(col: bpy.types.Collection, mats: Dict[str, bpy.types.Material]) -> None:
    # 4 anti-vibration elastomer + brushed titanium feet (Z = 0.000 .. 0.014)
    for sx in (-1, 1):
        for sy in (-1, 1):
            fx, fy = sx * 0.220, sy * 0.225
            make_cylinder(f"Foot_Pad_{sx}_{sy}", 0.025, 0.006, (fx, fy, 0.003), col, mats["rubber_foot"], bevel_width=0.001)
            make_cylinder(f"Foot_Collar_{sx}_{sy}", 0.028, 0.010, (fx, fy, 0.010), col, mats["titanium_bead"], bevel_width=0.0015)

    # Sculpted Satin Medical-White Lower Plinth (540 x 560 mm envelope, Z = 0.014 .. 0.054)
    make_box("Plinth_White_Housing", (0.540, 0.560, 0.040), (0.0, 0.0, 0.034), col, mats["white_shell"], bevel_width=0.010, bevel_segments=4)
    # Recessed lower dark shadow-gap trim
    make_box("Plinth_Dark_Skirt", (0.516, 0.536, 0.008), (0.0, 0.0, 0.014), col, mats["dark_slate"], bevel_width=0.002)
    # Cyan status light strip on front apron
    make_box("Plinth_Status_LED", (0.210, 0.005, 0.0045), (0.0, -0.279, 0.032), col, mats["led_cyan"], bevel_width=0.001)
    # Metallic badge plate right front
    make_box("Plinth_Brand_Plate", (0.068, 0.003, 0.010), (0.165, -0.279, 0.032), col, mats["titanium_bead"], bevel_width=0.0008)

    # Honed Dark Granite Isolation Slab (480 x 520 mm, seats 100% of both XY stage and stereotactic bay)
    make_box("Granite_Isolation_Slab", (0.480, 0.520, 0.028), (0.0, 0.0, 0.046), col, mats["granite"], bevel_width=0.0025)

    # Anterior Open Stereotactic Bay centered at Y = -0.168 m (100% seated on granite)
    y_bay = -0.168
    make_cylinder("Stereo_Bay_Pedestal", 0.094, 0.036, (0.0, y_bay, 0.078), col, mats["dark_slate"], bevel_width=0.003)
    make_cylinder("Stereo_Bay_Warm_Ring", 0.096, 0.006, (0.0, y_bay, 0.064), col, mats["amber_accent"], bevel_width=0.001)
    # Open horseshoe stereotactic cradle (facing forward -Y, gap centered at -90 deg)
    make_c_cradle(
        "Stereotactic_Head_Cradle",
        r_outer=0.092,
        r_inner=0.070,
        height=0.030,
        theta_start_deg=-42.0,
        theta_end_deg=222.0,
        center=(0.0, y_bay, 0.110),
        col=col,
        mat=mats["white_shell"],
        bevel_width=0.0035,
    )
    # Twin knurled amber locking dials on cradle flanks
    for sx in (-1, 1):
        make_cylinder(
            f"Cradle_Lock_Knob_{sx}",
            0.011,
            0.018,
            (sx * 0.098, y_bay, 0.110),
            col,
            mats["amber_accent"],
            rotation=(0.0, math.pi * 0.5, 0.0),
            bevel_width=0.0015,
        )

    # Cortical Surgical Phantom Dome & Ø22 mm Craniotomy Window (top Z = 0.130 m)
    make_cylinder("Cortical_Base_Holder", 0.050, 0.026, (0.0, y_bay, 0.108), col, mats["warm_gray"], bevel_width=0.002)
    make_tube_ring("Craniotomy_Titanium_Collar", 0.024, 0.011, 0.008, (0.0, y_bay, 0.125), col, mats["titanium_bead"], bevel_width=0.001)
    make_cone_frustum("Cortical_Dome_Patch", 0.0125, 0.0105, 0.010, (0.0, y_bay, 0.123), col, mats["cortex_tissue"], bevel_width=0.0015)

    # Subtle micro-vasculature loops on the Ø22 mm cortical surface
    make_curve_pipe(
        "Cortical_Vessel_A",
        [(-0.009, y_bay - 0.005, 0.1282), (-0.003, y_bay - 0.001, 0.1286), (0.004, y_bay + 0.003, 0.1285), (0.009, y_bay + 0.006, 0.1281)],
        0.00042,
        col,
        mats["vessel_red"],
    )
    make_curve_pipe(
        "Cortical_Vessel_B",
        [(-0.008, y_bay + 0.006, 0.1281), (-0.002, y_bay + 0.002, 0.1285), (0.006, y_bay - 0.004, 0.1284)],
        0.00032,
        col,
        mats["vessel_red"],
    )


def build_wirebonder_xyz_stages(col: bpy.types.Collection, mats: Dict[str, bpy.types.Material]) -> None:
    # ------------------------------------------------------------------
    # J1: Horizontal X-Axis Ironless Linear Stage (400 mm span, Y=+0.095)
    # ------------------------------------------------------------------
    y_xstage = 0.095
    make_box("J1_X_Base_Bed", (0.430, 0.175, 0.026), (0.0, y_xstage, 0.073), col, mats["dark_slate"], bevel_width=0.0025)
    # Sculpted satin-white side cowls protecting J1 ends & edges
    for sy in (-1, 1):
        make_box(f"J1_Side_Cover_{sy}", (0.440, 0.022, 0.030), (0.0, y_xstage + sy * 0.088, 0.075), col, mats["white_shell"], bevel_width=0.005)
    for sx in (-1, 1):
        make_box(f"J1_End_Block_{sx}", (0.024, 0.194, 0.032), (sx * 0.214, y_xstage, 0.076), col, mats["titanium_bead"], bevel_width=0.004)
    # Twin THK VR4 ground rails along X + central copper ironless coil track + Invar scale
    for sy in (-1, 1):
        make_cylinder(
            f"J1_VR4_Rail_{sy}",
            0.0042,
            0.390,
            (0.0, y_xstage + sy * 0.056, 0.089),
            col,
            mats["chrome_steel"],
            rotation=(0.0, math.pi * 0.5, 0.0),
            bevel_width=0.0005,
        )
    make_box("J1_Ironless_Coil_Track", (0.370, 0.034, 0.006), (0.0, y_xstage, 0.087), col, mats["copper_coil"], bevel_width=0.0008)
    make_box("J1_Invar_Scale", (0.380, 0.006, 0.002), (0.0, y_xstage - 0.072, 0.087), col, mats["chrome_steel"], bevel_width=0.0003)

    # J1 Moving Carriage Plate
    make_box("J1_Carriage_Plate", (0.188, 0.160, 0.014), (0.0, y_xstage, 0.097), col, mats["titanium_bead"], bevel_width=0.002)

    # ------------------------------------------------------------------
    # J2: Horizontal Y-Axis Orthogonal Stage (stacked directly atop J1)
    # ------------------------------------------------------------------
    y_ystage = 0.095
    make_box("J2_Y_Bed", (0.172, 0.245, 0.022), (0.0, y_ystage, 0.115), col, mats["dark_slate"], bevel_width=0.0025)
    for sx in (-1, 1):
        make_box(f"J2_Side_Cover_{sx}", (0.020, 0.252, 0.026), (sx * 0.086, y_ystage, 0.116), col, mats["white_shell"], bevel_width=0.005)
        make_cylinder(
            f"J2_VR3_Rail_{sx}",
            0.0038,
            0.220,
            (sx * 0.052, y_ystage, 0.128),
            col,
            mats["chrome_steel"],
            rotation=(math.pi * 0.5, 0.0, 0.0),
            bevel_width=0.0005,
        )
    make_box("J2_Ironless_Coil_Track", (0.030, 0.210, 0.005), (0.0, y_ystage, 0.126), col, mats["copper_coil"], bevel_width=0.0008)

    # J2 Carriage Base Deck supporting Rear Z Column + Airpel Regulator (centered at Y = +0.122)
    y_col = 0.122
    make_box("J2_Carriage_Deck", (0.194, 0.144, 0.018), (0.012, y_col, 0.138), col, mats["titanium_bead"], bevel_width=0.0025)

    # ------------------------------------------------------------------
    # J3: Rear Vertical Z-Column + Airpel E16 Counterbalance
    # ------------------------------------------------------------------
    # Internal structural titanium column spine (Z = 0.145 .. 0.408)
    make_box("J3_Z_Core_Spine", (0.086, 0.084, 0.264), (0.0, y_col, 0.277), col, mats["dark_slate"], bevel_width=0.003)
    # Sculpted satin-white monocoque vertical housing with front slot opening for Z carriage
    make_box("J3_White_Shell_Main", (0.116, 0.094, 0.256), (0.0, y_col + 0.016, 0.278), col, mats["white_shell"], bevel_width=0.014, bevel_segments=5)
    # Sleek left-flank cyan light slit & rear cooling vent recesses
    make_box("J3_Status_Slit", (0.003, 0.005, 0.135), (-0.059, y_col - 0.015, 0.285), col, mats["led_cyan"], bevel_width=0.0006)
    for k in range(5):
        make_box(f"J3_Rear_Vent_{k}", (0.064, 0.006, 0.006), (0.0, y_col + 0.063, 0.210 + k * 0.018), col, mats["dark_slate"], bevel_width=0.001)

    # Twin front vertical THK VR3 guide rails on Z column (Y = +0.077)
    for sx in (-1, 1):
        make_cylinder(f"J3_Vertical_Rail_{sx}", 0.0036, 0.220, (sx * 0.032, y_col - 0.044, 0.275), col, mats["chrome_steel"], bevel_width=0.0005)
    # Z-Carriage Saddle riding on vertical rails (Z = 0.312 .. 0.386)
    make_box("J3_Z_Carriage_Saddle", (0.092, 0.056, 0.072), (0.0, y_col - 0.042, 0.348), col, mats["titanium_bead"], bevel_width=0.004)
    make_box("J3_Z_Carriage_Amber_Band", (0.094, 0.058, 0.007), (0.0, y_col - 0.042, 0.376), col, mats["amber_accent"], bevel_width=0.0012)

    # Airpel E16 Glass-Graphite Counterbalance Cylinder mounted on +X flank (X = +0.078, Y = y_col + 0.005)
    ax, ay = 0.078, y_col + 0.004
    make_box("Airpel_Bottom_Bracket", (0.040, 0.028, 0.014), (ax - 0.012, ay, 0.156), col, mats["titanium_bead"], bevel_width=0.002)
    make_cylinder("Airpel_Bot_Cap", 0.012, 0.014, (ax, ay, 0.168), col, mats["titanium_bead"], bevel_width=0.001)
    make_tube_ring("Airpel_Glass_Cylinder", 0.0095, 0.0075, 0.118, (ax, ay, 0.234), col, mats["glass_borosilicate"], bevel_width=0.0003)
    make_cylinder("Airpel_Graphite_Piston", 0.0070, 0.024, (ax, ay, 0.242), col, mats["graphite"], bevel_width=0.0008)
    make_cylinder("Airpel_Top_Cap", 0.012, 0.014, (ax, ay, 0.300), col, mats["titanium_bead"], bevel_width=0.001)
    make_cylinder("Airpel_Stainless_Rod", 0.0030, 0.102, (ax, ay, 0.296), col, mats["chrome_steel"], bevel_width=0.0004)
    make_box("Airpel_Top_Coupler_Arm", (0.048, 0.058, 0.014), (ax - 0.018, ay - 0.024, 0.348), col, mats["titanium_bead"], bevel_width=0.002)
    # Mini precision regulator & curved pneumatic feed tube cleanly seated on carriage deck
    make_cylinder("Airpel_Regulator_Body", 0.010, 0.022, (ax + 0.006, y_col + 0.036, 0.158), col, mats["amber_accent"], bevel_width=0.001)
    make_curve_pipe(
        "Airpel_Feed_Tube",
        [(ax, ay + 0.008, 0.168), (ax + 0.012, ay + 0.024, 0.175), (ax + 0.010, y_col + 0.036, 0.169), (ax + 0.006, y_col + 0.036, 0.160)],
        0.0022,
        col,
        mats["sterile_teal"],
    )

    # ------------------------------------------------------------------
    # Forward Cantilever Boom (Overhang 225 mm to X=0, Y=-0.175, Z=0.352)
    # ------------------------------------------------------------------
    build_tapered_boom_shell(
        "Boom_Lower_Dark_Spine",
        col,
        mats["dark_slate"],
        y_back=y_col - 0.028,
        y_front=-0.168,
        w_back=0.078,
        w_front=0.068,
        z_bot_back=0.326,
        z_top_back=0.350,
        z_bot_front=0.332,
        z_top_front=0.348,
        bevel_width=0.003,
    )
    build_tapered_boom_shell(
        "Boom_Upper_White_Fairing",
        col,
        mats["white_shell"],
        y_back=y_col - 0.018,
        y_front=-0.181,
        w_back=0.090,
        w_front=0.078,
        z_bot_back=0.346,
        z_top_back=0.386,
        z_bot_front=0.344,
        z_top_front=0.372,
        bevel_width=0.009,
    )
    # Twin champagne-amber inlay trim rails on boom flanks
    for sx in (-1, 1):
        make_box(f"Boom_Trim_{sx}", (0.003, 0.250, 0.0045), (sx * 0.041, -0.042, 0.347), col, mats["amber_accent"], bevel_width=0.0008, rotation=(0.0, 0.0, sx * -0.022))


def build_yaw_pitch_and_optical_head(col: bpy.types.Collection, mats: Dict[str, bpy.types.Material]) -> None:
    y_head = -0.168

    # J4 Yaw Turret (±180 deg) under boom front (Z = 0.304 .. 0.338)
    make_cylinder("J4_Yaw_Mount_Boss", 0.039, 0.010, (0.0, y_head, 0.333), col, mats["dark_slate"], bevel_width=0.0015)
    make_cylinder("J4_Yaw_Amber_Collar", 0.038, 0.008, (0.0, y_head, 0.324), col, mats["amber_accent"], bevel_width=0.0012)
    make_cylinder("J4_Yaw_RB3510_Housing", 0.036, 0.020, (0.0, y_head, 0.310), col, mats["titanium_bead"], bevel_width=0.0015)

    # J5 Pitch Clevis Yoke (U-bridge at Z=0.296 stepping down to Pitch axis Z=0.278)
    make_box("J5_Clevis_Crossbar", (0.114, 0.044, 0.014), (0.0, y_head, 0.295), col, mats["titanium_bead"], bevel_width=0.003)
    for sx in (-1, 1):
        make_box(f"J5_Clevis_Arm_{sx}", (0.012, 0.036, 0.032), (sx * 0.052, y_head, 0.279), col, mats["titanium_bead"], bevel_width=0.002)
        # Twin OD52 slotless Halbach torque motor caps on Pitch pivot axis
        make_cylinder(
            f"J5_Halbach_Motor_Cap_{sx}",
            0.024,
            0.012,
            (sx * 0.061, y_head, 0.274),
            col,
            mats["dark_slate"],
            rotation=(0.0, math.pi * 0.5, 0.0),
            bevel_width=0.0018,
        )
        make_cylinder(
            f"J5_Halbach_Amber_Ring_{sx}",
            0.020,
            0.004,
            (sx * 0.067, y_head, 0.274),
            col,
            mats["amber_accent"],
            rotation=(0.0, math.pi * 0.5, 0.0),
            bevel_width=0.0008,
        )

    # ------------------------------------------------------------------
    # Pitch Pivot Empty (10 deg Pitch tilt around local X axis at Z=0.274)
    # ------------------------------------------------------------------
    pitch_pivot = bpy.data.objects.new("Head_Pitch_Pivot", None)
    pitch_pivot.empty_display_type = "PLAIN_AXES"
    pitch_pivot.empty_display_size = 0.02
    pitch_pivot.location = (0.0, y_head, 0.274)
    pitch_pivot.rotation_euler = (math.radians(8.5), 0.0, 0.0)
    col.objects.link(pitch_pivot)

    # Local reference datum: needle tip hovers at O_tip_local = (0, 0, -0.140)
    z_tip = -0.140
    tip_vec = Vector((0.0, 0.0, z_tip))

    # Central VCA (D) & Optical Chassis Core
    make_cylinder("Head_Pitch_Bridge_Hub", 0.044, 0.024, (0.0, 0.0, 0.0), col, mats["dark_slate"], bevel_width=0.0025, parent=pitch_pivot)
    make_cylinder("VCA_D_Core_Housing", 0.024, 0.068, (0.0, 0.0, z_tip + 0.088), col, mats["titanium_bead"], bevel_width=0.0018, parent=pitch_pivot)
    # Sculpted pearl-white upper visor cowling sheltering F/G optics & VCA
    make_cone_frustum("Optical_Visor_White_Cowl", 0.047, 0.040, 0.064, (0.0, 0.0, z_tip + 0.095), col, mats["white_shell"], bevel_width=0.005, parent=pitch_pivot)
    # Anodized dark-slate optical turret ring (carries 4 LEDs + 4x CAM-N1..N4)
    make_tube_ring("Optical_Turret_Ring", 0.048, 0.024, 0.024, (0.0, 0.0, z_tip + 0.044), col, mats["dark_slate"], bevel_width=0.002, parent=pitch_pivot)
    # Teal accent collar marking quick-swap sterile boundary + 3 ceramic balls
    make_tube_ring("Kinematic_3Ball_Collar", 0.025, 0.015, 0.011, (0.0, 0.0, z_tip + 0.052), col, mats["sterile_teal"], bevel_width=0.0012, parent=pitch_pivot)
    for k in range(3):
        a = math.radians(30.0 + 120.0 * k)
        make_sphere(f"Kinematic_Ball_{k}", 0.0032, (0.021 * math.cos(a), 0.021 * math.sin(a), z_tip + 0.046), col, mats["ceramic_ball"], parent=pitch_pivot)

    # ------------------------------------------------------------------
    # JMIR 2019 Fig. 2 Aligned 7 Cameras + 4 Multi-λ LEDs (exact mm)
    # ------------------------------------------------------------------
    def add_camera_pod(
        cam_id: str,
        pos_mm: Tuple[float, float, float],
        r_barrel: float,
        len_barrel: float,
        mat_bezel: bpy.types.Material,
    ) -> None:
        lx, ly, lz = pos_mm[0] * 0.001, pos_mm[1] * 0.001, z_tip + pos_mm[2] * 0.001
        pod = bpy.data.objects.new(f"{cam_id}_Pod", None)
        pod.location = (lx, ly, lz)
        aim_object_at(pod, tip_vec, axis_local="-Z")
        col.objects.link(pod)
        pod.parent = pitch_pivot

        make_cylinder(f"{cam_id}_Housing", r_barrel, len_barrel, (0.0, 0.0, len_barrel * 0.35), col, mats["matte_black"], bevel_width=0.0008, parent=pod)
        make_cylinder(f"{cam_id}_Focus_Ring", r_barrel * 1.07, len_barrel * 0.24, (0.0, 0.0, -len_barrel * 0.04), col, mat_bezel, bevel_width=0.0005, parent=pod)
        make_cylinder(f"{cam_id}_AR_Lens", r_barrel * 0.72, 0.003, (0.0, 0.0, -len_barrel * 0.14), col, mats["lens_ar"], bevel_width=0.0002, parent=pod)
        # Clean structural bracket tucked inward inside visor/turret shell
        strut_mid = (lx * 0.42, ly * 0.42, lz + 0.012)
        make_cylinder(f"{cam_id}_Mount_Strut", r_barrel * 0.65, 0.012, strut_mid, col, mats["dark_slate"], bevel_width=0.001, parent=pitch_pivot)

    # 4x Needle-focused Micro Cameras (E) at (±23.4, ±23.4, +25.9) mm
    for idx, (cx, cy) in enumerate([(23.4, 23.4), (-23.4, 23.4), (-23.4, -23.4), (23.4, -23.4)], start=1):
        add_camera_pod(f"CAM_N{idx}", (cx, cy, 25.9), r_barrel=0.0072, len_barrel=0.022, mat_bezel=mats["amber_accent"])

    # 2x Stereoscopic Cameras (G) at (±32.0, -37.2, +69.6) mm
    for idx, cx in enumerate([-32.0, 32.0], start=1):
        add_camera_pod(f"CAM_S{idx}", (cx, -37.2, 69.6), r_barrel=0.0092, len_barrel=0.028, mat_bezel=mats["titanium_bead"])

    # 1x Wide-Angle Surgical Field Camera (F) at (0.0, -43.1, +106.6) mm
    add_camera_pod("CAM_W1", (0.0, -43.1, 106.6), r_barrel=0.0110, len_barrel=0.032, mat_bezel=mats["sterile_teal"])

    # 4x Multi-λ LED Modules (C) at r = 34 mm, z = +36 mm
    led_specs = [
        ("LED_1_405nm", (34.0, 0.0, 36.0), mats["led_405"]),
        ("LED_2_525nm", (0.0, 34.0, 36.0), mats["led_525"]),
        ("LED_3_650nm", (-34.0, 0.0, 36.0), mats["led_650"]),
        ("LED_4_White", (0.0, -34.0, 36.0), mats["led_white"]),
    ]
    for lid, (lx_mm, ly_mm, lz_mm), lmat in led_specs:
        pod = bpy.data.objects.new(f"{lid}_Pod", None)
        pod.location = (lx_mm * 0.001, ly_mm * 0.001, z_tip + lz_mm * 0.001)
        aim_object_at(pod, tip_vec, axis_local="-Z")
        col.objects.link(pod)
        pod.parent = pitch_pivot
        make_cylinder(f"{lid}_Bezel", 0.0055, 0.010, (0.0, 0.0, 0.003), col, mats["titanium_bead"], bevel_width=0.0005, parent=pod)
        make_cylinder(f"{lid}_Emitter", 0.0040, 0.003, (0.0, 0.0, -0.002), col, lmat, bevel_width=0.0002, parent=pod)

    # ------------------------------------------------------------------
    # (A) Sterile Quick-Swap Cartridge, DLC Collar, W-25Re Needle & Pincher
    # ------------------------------------------------------------------
    make_cone_frustum("Sterile_Cartridge_Sleeve", 0.0105, 0.0155, 0.022, (0.0, 0.0, z_tip + 0.036), col, mats["polycarb_sterile"], bevel_width=0.001, parent=pitch_pivot)
    make_cylinder("Load_Cell_0p01mN_Hub", 0.0075, 0.008, (0.0, 0.0, z_tip + 0.027), col, mats["titanium_bead"], bevel_width=0.0005, parent=pitch_pivot)
    # Sliding DLC anti-buckling guide collar
    make_cylinder("DLC_AntiBuckling_Collar", 0.0022, 0.0055, (0.0, 0.0, z_tip + 0.010), col, mats["dlc_collar"], bevel_width=0.0004, parent=pitch_pivot)
    # Tapered W-25Re insertion needle (proximal shaft -> sub-millimeter tip readable at 1080p)
    make_cone_frustum("W25Re_Needle_Proximal", 0.00075, 0.00110, 0.016, (0.0, 0.0, z_tip + 0.017), col, mats["chrome_steel"], parent=pitch_pivot)
    make_cone_frustum("W25Re_Needle_Tip", 0.00020, 0.00075, 0.0095, (0.0, 0.0, z_tip + 0.0048), col, mats["chrome_steel"], parent=pitch_pivot)
    # Bent 35-deg Tungsten Pincher & Polyimide gold neural thread ribbon
    make_curve_pipe(
        "Pincher_Bent_Tungsten",
        [(0.0028, 0.0, z_tip + 0.024), (0.0022, 0.0, z_tip + 0.011), (0.0007, 0.0, z_tip + 0.0022)],
        0.00028,
        col,
        mats["amber_accent"],
        parent=pitch_pivot,
    )
    make_curve_pipe(
        "Polyimide_Gold_Thread",
        [(0.0075, 0.004, z_tip + 0.022), (0.0040, 0.002, z_tip + 0.009), (0.0003, 0.0002, z_tip + 0.0008)],
        0.00018,
        col,
        mats["polyimide_gold"],
        parent=pitch_pivot,
    )


# ---------------------------------------------------------------------------
# Studio Lighting & Multi-Angle Cameras
# ---------------------------------------------------------------------------

def _add_area_light(
    name: str,
    location: Tuple[float, float, float],
    target: Tuple[float, float, float],
    energy: float,
    size_x: float,
    size_y: float,
    color: Tuple[float, float, float],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.shape = "RECTANGLE"
    ldata.size = size_x
    ldata.size_y = size_y
    ldata.energy = energy
    ldata.color = color
    lobj = bpy.data.objects.new(name, ldata)
    lobj.location = location
    aim_object_at(lobj, Vector(target), axis_local="-Z")
    col.objects.link(lobj)
    return lobj


def build_studio_lights(col: bpy.types.Collection) -> None:
    world = bpy.data.worlds.new("Studio_World")
    bpy.context.scene.world = world
    if getattr(world, "node_tree", None) is None:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.34, 0.38, 0.44, 1.0)
        bg.inputs["Strength"].default_value = 0.25

    target = (0.0, -0.02, 0.20)
    # 1. Main warm-white softbox key light (left-front 45 deg)
    _add_area_light("Light_Key_Softbox", (-0.85, -0.80, 0.92), target, energy=58.0, size_x=0.85, size_y=0.75, color=(1.0, 0.97, 0.94), col=col)
    # 2. Cool architectural fill (right)
    _add_area_light("Light_Fill_Cool", (0.95, -0.45, 0.55), target, energy=26.0, size_x=0.90, size_y=0.70, color=(0.86, 0.92, 1.0), col=col)
    # 3. Overhead rear rim strip light (carves sculpted bevel silhouette)
    _add_area_light("Light_Rim_Strip", (0.05, 0.85, 0.96), (0.0, -0.02, 0.28), energy=48.0, size_x=1.20, size_y=0.22, color=(0.94, 0.97, 1.0), col=col)
    # 4. Gentle anterior optical-head bounce light (makes 7 AR-coated camera lenses gleam)
    _add_area_light("Light_Optics_Catch", (0.14, -0.52, 0.16), (0.0, -0.175, 0.19), energy=6.5, size_x=0.28, size_y=0.22, color=(0.92, 0.97, 1.0), col=col)


def create_camera(
    name: str,
    location: Tuple[float, float, float],
    target: Tuple[float, float, float],
    lens_mm: float,
    col: bpy.types.Collection,
    fstop: float = 8.0,
    use_dof: bool = False,
) -> bpy.types.Object:
    cdata = bpy.data.cameras.new(name)
    cdata.lens = lens_mm
    cdata.clip_start = 0.005
    cdata.clip_end = 20.0
    if use_dof:
        cdata.dof.use_dof = True
        cdata.dof.focus_distance = (Vector(target) - Vector(location)).length
        cdata.dof.aperture_fstop = fstop
    cobj = bpy.data.objects.new(name, cdata)
    cobj.location = location
    aim_object_at(cobj, Vector(target), axis_local="-Z")
    col.objects.link(cobj)
    return cobj


def build_cameras(col: bpy.types.Collection) -> Dict[str, bpy.types.Object]:
    return {
        "render_01_hero_34_studio": create_camera(
            "Cam_Hero_34",
            location=(-1.22, -1.25, 0.60),
            target=(0.0, -0.01, 0.200),
            lens_mm=62.0,
            col=col,
        ),
        "render_02_optical_head_closeup": create_camera(
            "Cam_Head_Closeup",
            location=(-0.36, -0.52, 0.215),
            target=(0.0, -0.168, 0.215),
            lens_mm=48.0,
            col=col,
            fstop=11.0,
            use_dof=True,
        ),
        "render_03_side_profile_wirebonder": create_camera(
            "Cam_Side_Profile",
            location=(-1.62, -0.02, 0.28),
            target=(0.0, -0.01, 0.205),
            lens_mm=68.0,
            col=col,
        ),
        "render_04_rear_34_drivetrain": create_camera(
            "Cam_Rear_34",
            location=(1.16, 1.06, 0.58),
            target=(0.01, 0.0, 0.205),
            lens_mm=62.0,
            col=col,
        ),
    }


def build_scene() -> Dict[str, bpy.types.Object]:
    clear_scene()
    col_env = get_or_create_collection("Studio_Environment")
    col_robot = get_or_create_collection("NeuroThread_R1_ID")
    col_cams = get_or_create_collection("Studio_Cameras")

    mats = build_materials()
    build_studio_cyclorama(col_env, mats)
    build_studio_lights(col_env)
    build_base_and_anterior_bay(col_robot, mats)
    build_wirebonder_xyz_stages(col_robot, mats)
    build_yaw_pitch_and_optical_head(col_robot, mats)
    cams = build_cameras(col_cams)
    return cams


# ---------------------------------------------------------------------------
# Rendering Entrypoints
# ---------------------------------------------------------------------------

def render_stills(cams: Dict[str, bpy.types.Object]) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    configure_cycles(samples=96, width=1920, height=1080)
    scene = bpy.context.scene
    scene.camera = cams["render_01_hero_34_studio"]
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    print(f"[ID] Saved master blend: {BLEND_PATH}", flush=True)

    for key, cam in cams.items():
        scene.camera = cam
        out_png = os.path.join(OUT_DIR, f"{key}.png")
        scene.render.filepath = out_png
        bpy.ops.render.render(write_still=True)
        print(f"[ID] Rendered still: {out_png}", flush=True)


def render_turntable(total_frames: int = 150) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TURNT_FRAMES_DIR, exist_ok=True)

    configure_cycles(samples=32, width=1280, height=720)
    scene = bpy.context.scene
    col_cams = get_or_create_collection("Studio_Cameras")
    turnt_cam = create_camera(
        "Cam_Turntable",
        location=(-0.78, -0.82, 0.44),
        target=(0.0, -0.02, 0.205),
        lens_mm=62.0,
        col=col_cams,
    )
    scene.camera = turnt_cam

    center = Vector((0.0, -0.01, 0.205))
    radius = 1.56
    for f in range(total_frames):
        theta = math.radians(-135.0) + 2.0 * math.pi * (f / total_frames)
        cam_pos = Vector((
            center.x + radius * math.cos(theta),
            center.y + radius * math.sin(theta),
            0.52 + 0.05 * math.sin(2.0 * math.pi * f / total_frames),
        ))
        turnt_cam.location = cam_pos
        aim_object_at(turnt_cam, center, axis_local="-Z")
        frame_path = os.path.join(TURNT_FRAMES_DIR, f"frame_{f:04d}.png")
        scene.render.filepath = frame_path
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
    for fn in os.listdir(TURNT_FRAMES_DIR):
        if fn.endswith(".png"):
            os.remove(os.path.join(TURNT_FRAMES_DIR, fn))
    try:
        os.rmdir(TURNT_FRAMES_DIR)
    except OSError:
        pass
    print(f"[ID] Encoded turntable video: {MP4_PATH}", flush=True)


def main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["stills", "turntable", "all"], default="stills")
    args = parser.parse_args(argv)

    cams = build_scene()
    if args.mode in ("stills", "all"):
        render_stills(cams)
    if args.mode in ("turntable", "all"):
        render_turntable(total_frames=150)


if __name__ == "__main__":
    main()
