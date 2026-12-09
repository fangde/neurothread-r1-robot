"""Photorealistic Blender 5.3 Cycles Metal Studio Renderer for the Head-to-Head Design:
STRICTLY ONLY TWO ENTITIES:
  1. 1:1 Neuralink JMIR 2019 Paper Robot Inserter Head (11 PBR STLs, zero markers)
  2. 1:1 Anatomical Human Head & Brain with Ø23.0 mm Left M1 Craniotomy Opening

Supports:
  --mode stills     Render 4 signature 1920x1080 studio views + save .blend
  --mode turntable  Render 90-frame 360° 1280x720 MP4 orbit turntable
  --mode all        Both stills and turntable
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys

import bpy
from mathutils import Matrix, Vector

BASE_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/head_to_head_design"
HUMAN_MESH_DIR = os.path.join(BASE_DIR, "meshes")
PAPER_STL_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/paper_head_1to1/stl"
RENDERS_DIR = os.path.join(BASE_DIR, "renders")
TURNT_DIR = os.path.join(BASE_DIR, "turntable_frames")
BLEND_OUT = os.path.join(BASE_DIR, "robot_head_human_brain_pair.blend")
MP4_OUT = os.path.join(BASE_DIR, "robot_head_human_brain_turntable.mp4")
META_JSON = os.path.join(BASE_DIR, "head_pair_meta.json")
FFMPEG = "/Users/fangdeliu/miniconda3/bin/ffmpeg"


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_cycles_metal(samples: int = 96, res_x: int = 1920, res_y: int = 1080) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = True
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 10

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.20


def make_pbr_material(
    name: str,
    base_color,
    metallic: float = 0.0,
    roughness: float = 0.35,
    specular: float = 0.5,
    coat_weight: float = 0.0,
    transmission: float = 0.0,
    ior: float = 1.45,
    subsurface_weight: float = 0.0,
    subsurface_scale: float = 0.004,
    emission_color=None,
    emission_strength: float = 0.0,
    anisotropic: float = 0.0,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "IOR Level" in bsdf.inputs:
        bsdf.inputs["IOR Level"].default_value = specular
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = ior
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    if "Anisotropic" in bsdf.inputs:
        bsdf.inputs["Anisotropic"].default_value = anisotropic
    if subsurface_weight > 0.0 and "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = subsurface_weight
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = subsurface_scale
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*emission_color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_brain_cortex_material() -> bpy.types.Material:
    """Moist folded cortex with rich Ambient Occlusion sulcal darkening + wet CSF coat."""
    mat = bpy.data.materials.new(name="Folded_Brain_Cortex")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    bsdf = nodes.get("Principled BSDF")

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = 0.0055

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.26, 0.055, 0.055, 1.0)  # Deep crimson sulcal creases
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[1].color = (0.84, 0.49, 0.47, 1.0)    # Moist pinkish gyral crowns
    links.new(ao.outputs["AO"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.20
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.72
        bsdf.inputs["Coat Roughness"].default_value = 0.06
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.14
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = 0.003
    return mat


def make_scalp_material() -> bpy.types.Material:
    """Refined matte warm medical-clay/alabaster bust finish with AO facial recess shading."""
    mat = bpy.data.materials.new(name="Scalp_Anatomical")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    bsdf = nodes.get("Principled BSDF")

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = 0.022

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.20
    ramp.color_ramp.elements[0].color = (0.31, 0.22, 0.19, 1.0)  # Warm shaded recess under nose/brow/chin
    ramp.color_ramp.elements[1].position = 0.88
    ramp.color_ramp.elements[1].color = (0.55, 0.44, 0.39, 1.0)  # Warm medical-bust matte skin tone contrasting cleanly with bright ivory skull
    links.new(ao.outputs["AO"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.46
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.05
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = 0.003
    return mat


def make_skull_bone_material() -> bpy.types.Material:
    """Cortical ivory bone with micro-porous noise bump (shows 7.5 mm cut bore cleanly)."""
    mat = bpy.data.materials.new(name="Cortical_Skull_Bone")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.86, 0.80, 0.69, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.48
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.08

    tex_coord = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 180.0
    noise.inputs["Detail"].default_value = 6.0
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.0005
    links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_translucent_cutaway_material(name: str, tint_rgb, scale_fac: float = 0.28) -> bpy.types.Material:
    """Crystal-clear Fresnel ghost shell revealing whole folded brain inside with zero milky haze."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    mix = nodes.new("ShaderNodeMixShader")
    transp = nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*tint_rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.18
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.45

    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.14
    math_mul = nodes.new("ShaderNodeMath")
    math_mul.operation = "MULTIPLY"
    math_mul.use_clamp = True
    math_mul.inputs[1].default_value = scale_fac

    links.new(lw.outputs["Fresnel"], math_mul.inputs[0])
    links.new(math_mul.outputs["Value"], mix.inputs["Fac"])
    links.new(transp.outputs["BSDF"], mix.inputs[1])
    links.new(bsdf.outputs["BSDF"], mix.inputs[2])
    links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def import_stl(path: str, name: str, material, scale: float = 1.0, parent=None, smooth_angle_deg: float = 34.0):
    bpy.ops.wm.stl_import(filepath=path, global_scale=scale)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.clear()
    obj.data.materials.append(material)
    if parent is not None:
        obj.parent = parent
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    try:
        bpy.ops.object.shade_auto_smooth(angle=math.radians(smooth_angle_deg))
    except Exception:
        bpy.ops.object.shade_smooth()
    obj.select_set(False)
    return obj


def set_world_bg(color, strength: float) -> None:
    world = bpy.data.worlds.new("MedicalStudioWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (*color, 1.0)
    bg.inputs["Strength"].default_value = strength


def add_area_light(name: str, loc, rot_deg, energy: float, size: float, color=(1.0, 1.0, 1.0)):
    ld = bpy.data.lights.new(name=name, type="AREA")
    ld.energy = energy
    ld.size = size
    ld.color = color
    lo = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(lo)
    lo.location = loc
    lo.rotation_euler = [math.radians(a) for a in rot_deg]
    return lo


def add_spot_light(name: str, loc, target, energy: float, color, spot_deg: float = 42.0, parent=None):
    ld = bpy.data.lights.new(name=name, type="SPOT")
    ld.energy = energy
    ld.color = color
    ld.spot_size = math.radians(spot_deg)
    ld.spot_blend = 0.45
    ld.shadow_soft_size = 0.008
    lo = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(lo)
    lo.location = loc
    if parent is not None:
        lo.parent = parent
    direction = Vector(target) - Vector(loc)
    lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return lo


def aim_camera(cam_obj, loc, target, lens_mm: float = 60.0) -> None:
    cam_obj.location = loc
    cam_obj.data.lens = lens_mm
    cam_obj.data.clip_start = 0.002
    cam_obj.data.clip_end = 25.0
    direction = Vector(target) - Vector(loc)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def build_scene():
    with open(META_JSON, "r", encoding="utf-8") as fp:
        meta = json.load(fp)

    clear_scene()
    setup_cycles_metal(samples=96, res_x=1920, res_y=1080)

    # ---- Materials ----
    mats = {
        # Anatomical Human Head & Brain
        "scalp": make_scalp_material(),
        "skull": make_skull_bone_material(),
        "dura": make_pbr_material("Dura_Mater_Collar", (0.87, 0.84, 0.80), roughness=0.26, coat_weight=0.45),
        "brain": make_brain_cortex_material(),
        "artery": make_pbr_material("Pial_Arteries", (0.72, 0.03, 0.03), roughness=0.18, coat_weight=0.72),
        "vein": make_pbr_material("Pial_Veins", (0.12, 0.06, 0.24), roughness=0.20, coat_weight=0.65),
        "scalp_glass": make_translucent_cutaway_material("Scalp_Translucent", (0.76, 0.72, 0.70), scale_fac=0.20),
        "skull_glass": make_translucent_cutaway_material("Skull_Translucent", (0.70, 0.84, 0.96), scale_fac=0.32),

        # Exact 1:1 Neuralink Paper Inserter Head PBR shaders
        "mat_cnc_aluminum": make_pbr_material("CNC_Aluminum", (0.58, 0.60, 0.63), metallic=0.90, roughness=0.28, anisotropic=0.35),
        "mat_silver_led_barrels": make_pbr_material("Silver_LED_Barrels", (0.80, 0.82, 0.85), metallic=0.95, roughness=0.18, anisotropic=0.45),
        "mat_white_delrin": make_pbr_material("White_Delrin_Clamp", (0.86, 0.86, 0.85), metallic=0.0, roughness=0.28, coat_weight=0.12),
        "mat_black_anodized": make_pbr_material("Matte_Black_Anodized", (0.015, 0.016, 0.020), metallic=0.62, roughness=0.34),
        "mat_blue_camera_accent": make_pbr_material("Camera_Blue_Accent", (0.035, 0.16, 0.38), metallic=0.68, roughness=0.30),
        "mat_dark_titanium_cartridge": make_pbr_material("Dark_Ti_Cartridge", (0.055, 0.062, 0.075), metallic=0.82, roughness=0.30),
        "mat_stainless_steel": make_pbr_material("Polished_Stainless", (0.86, 0.88, 0.90), metallic=0.98, roughness=0.14),
        "mat_kapton_fpc": make_pbr_material("Amber_Kapton_FPC", (0.52, 0.18, 0.015), metallic=0.15, roughness=0.20, coat_weight=0.45),
        "mat_black_cable_chain": make_pbr_material("Black_Nylon_Chain", (0.016, 0.018, 0.022), metallic=0.05, roughness=0.48),
        "mat_optical_glass": make_pbr_material("AR_Optical_Glass", (0.12, 0.34, 0.30), metallic=0.10, roughness=0.05, transmission=0.82, ior=1.52, coat_weight=0.5),
        "mat_led_emitters": make_pbr_material("Emerald_525nm_LED", (0.10, 1.0, 0.38), metallic=0.0, roughness=0.1, emission_color=(0.10, 1.0, 0.38), emission_strength=22.0),
    }

    # ---- 1. Import Anatomical Human Head & Brain (strictly centered at origin, neck cut Z=-0.155m) ----
    scalp_obj = import_stl(os.path.join(HUMAN_MESH_DIR, "human_head_scalp_open.stl"), "Human_Head_Scalp", mats["scalp"], scale=1.0, smooth_angle_deg=55.0)
    skull_obj = import_stl(os.path.join(HUMAN_MESH_DIR, "skull_vault_open.stl"), "Human_Skull_Open", mats["skull"], scale=1.0, smooth_angle_deg=35.0)
    import_stl(os.path.join(HUMAN_MESH_DIR, "dura_collar.stl"), "Human_Dura_Collar", mats["dura"], scale=1.0, smooth_angle_deg=60.0)
    import_stl(os.path.join(HUMAN_MESH_DIR, "human_brain_cortex.stl"), "Human_Brain_Cortex", mats["brain"], scale=1.0, smooth_angle_deg=85.0)
    import_stl(os.path.join(HUMAN_MESH_DIR, "brain_pial_arteries.stl"), "Brain_Pial_Arteries", mats["artery"], scale=1.0, smooth_angle_deg=85.0)
    import_stl(os.path.join(HUMAN_MESH_DIR, "brain_pial_veins.stl"), "Brain_Pial_Veins", mats["vein"], scale=1.0, smooth_angle_deg=85.0)

    # ---- 2. Import 1:1 Paper Robot Inserter Head Aligned to Ø23.0 mm Left M1 Normal ----
    r3 = meta["R_head_3x3"]
    tip = meta["tip_hover_m"]
    mat_4x4 = Matrix((
        (r3[0][0], r3[0][1], r3[0][2], tip[0]),
        (r3[1][0], r3[1][1], r3[1][2], tip[1]),
        (r3[2][0], r3[2][1], r3[2][2], tip[2]),
        (0.0,      0.0,      0.0,      1.0),
    ))
    root_empty = bpy.data.objects.new("Robot_Inserter_Head_Root", None)
    bpy.context.collection.objects.link(root_empty)
    root_empty.matrix_world = mat_4x4

    for mkey in [
        "mat_cnc_aluminum",
        "mat_silver_led_barrels",
        "mat_white_delrin",
        "mat_black_anodized",
        "mat_blue_camera_accent",
        "mat_dark_titanium_cartridge",
        "mat_stainless_steel",
        "mat_kapton_fpc",
        "mat_black_cable_chain",
        "mat_optical_glass",
        "mat_led_emitters",
    ]:
        p = os.path.join(PAPER_STL_DIR, f"{mkey}.stl")
        import_stl(p, f"Robot_{mkey}", mats[mkey], scale=0.001, parent=root_empty, smooth_angle_deg=32.0)

    # Gentler 525 nm Emerald-Green Spotlights illuminating (A)/(B) & gently tinting opening rim without clipping
    add_spot_light("LED_525nm_L", (-0.036, -0.015, 0.068), (0.0, 0.0, -0.005), energy=0.22, color=(0.10, 1.0, 0.36), spot_deg=44.0, parent=root_empty)
    add_spot_light("LED_525nm_R", (0.036, -0.015, 0.068), (0.0, 0.0, -0.005), energy=0.22, color=(0.10, 1.0, 0.36), spot_deg=44.0, parent=root_empty)
    add_spot_light("LED_525nm_CortexWash", (0.0, -0.048, 0.042), (0.0, 0.0, -0.006), energy=0.12, color=(0.12, 1.0, 0.42), spot_deg=55.0, parent=root_empty)

    # ---- 3. Clean Medical Design Studio Lighting & Subtle Matte Pedestal Floor ----
    set_world_bg((0.11, 0.13, 0.16), strength=0.32)

    # Subtle dark matte studio floor just beneath flat bust neck at z=-0.155 m (NO table, NO OR gear!)
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=1.8, depth=0.01, location=(0.0, 0.0, -0.160))
    floor = bpy.context.active_object
    floor.name = "Studio_Matte_Floor"
    floor_mat = make_pbr_material("Studio_Floor_Mat", (0.055, 0.062, 0.075), roughness=0.72)
    floor.data.materials.append(floor_mat)

    add_area_light("Studio_Key_FrontLeft", (-0.85, -1.05, 0.58), (58, 0, -40), energy=42.0, size=0.82, color=(1.0, 0.98, 0.95))
    add_area_light("Studio_Fill_Right", (0.85, -0.82, 0.36), (68, 0, 42), energy=11.0, size=0.95, color=(0.88, 0.94, 1.0))
    add_area_light("Studio_Rim_Back", (0.05, 0.85, 0.68), (-55, 0, 180), energy=22.0, size=0.85, color=(0.94, 0.97, 1.0))

    cam_data = bpy.data.cameras.new("RenderCam")
    cam_obj = bpy.data.objects.new("RenderCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    return meta, mats, scalp_obj, skull_obj, cam_obj


def render_stills() -> None:
    os.makedirs(RENDERS_DIR, exist_ok=True)
    meta, mats, scalp_obj, skull_obj, cam_obj = build_scene()

    open_outer = Vector(meta["open_outer_center_m"])
    open_norm = Vector(meta["open_normal"])
    u_tan = Vector(meta["u_tan"])
    v_tan = Vector(meta["v_tan"])
    cortex_c = Vector(meta["cortex_center_m"])

    # 1. Hero 3/4 View (100% of Both Heads cleanly framed with margin)
    aim_camera(cam_obj, (-0.48, -1.24, 0.28), (0.05, 0.00, 0.125), lens_mm=44.0)
    bpy.context.scene.render.filepath = os.path.join(RENDERS_DIR, "render_01_hero_34_pair.png")
    bpy.ops.render.render(write_still=True)

    # 2. Macro Close-Up at steep ~46 deg elevation directly into Ø23.0 mm Skull Opening & Needle Cartridge
    macro_target = cortex_c + 0.012 * open_norm
    macro_cam = macro_target - 0.105 * v_tan - 0.052 * u_tan + 0.108 * open_norm
    aim_camera(cam_obj, macro_cam, macro_target, lens_mm=60.0)
    bpy.context.scene.render.filepath = os.path.join(RENDERS_DIR, "render_02_macro_opening_needle.png")
    bpy.ops.render.render(write_still=True)

    # 3. Crystal-Clear Translucent Cutaway Revealing Whole Two-Hemisphere Folded Brain
    scalp_obj.data.materials[0] = mats["scalp_glass"]
    skull_obj.data.materials[0] = mats["skull_glass"]
    scalp_obj.visible_shadow = False
    skull_obj.visible_shadow = False
    aim_camera(cam_obj, (-0.44, -1.10, 0.26), (0.04, 0.00, 0.085), lens_mm=45.0)
    bpy.context.scene.render.filepath = os.path.join(RENDERS_DIR, "render_03_translucent_brain_reveal.png")
    bpy.ops.render.render(write_still=True)

    # Restore solid scalp & skull + shadows for View 4 and master .blend save
    scalp_obj.visible_shadow = True
    skull_obj.visible_shadow = True
    scalp_obj.data.materials[0] = mats["scalp"]
    skull_obj.data.materials[0] = mats["skull"]

    # 4. Anterior-Coronal Profile (Highlighting exact 26° lateral craniotomy alignment)
    aim_camera(cam_obj, (0.05, -1.34, 0.18), (0.05, 0.00, 0.125), lens_mm=46.0)
    bpy.context.scene.render.filepath = os.path.join(RENDERS_DIR, "render_04_side_profile_alignment.png")
    bpy.ops.render.render(write_still=True)

    # Set default viewport camera back to hero view & save editable .blend
    aim_camera(cam_obj, (-0.48, -1.24, 0.28), (0.05, 0.00, 0.125), lens_mm=44.0)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_OUT)
    print(f"[H2H] Saved editable scene & 4 Cycles stills -> {BLEND_OUT}", flush=True)


def render_turntable(total_frames: int = 90) -> None:
    os.makedirs(TURNT_DIR, exist_ok=True)
    _, _, _, _, cam_obj = build_scene()
    setup_cycles_metal(samples=32, res_x=1280, res_y=720)
    bpy.context.scene.camera = cam_obj

    center = Vector((0.05, 0.00, 0.125))
    radius = 1.32
    for f in range(total_frames):
        theta = math.radians(-125.0) + 2.0 * math.pi * (f / total_frames)
        cam_pos = Vector((
            center.x + radius * math.cos(theta),
            center.y + radius * math.sin(theta),
            0.26 + 0.06 * math.sin(2.0 * math.pi * f / total_frames),
        ))
        aim_camera(cam_obj, cam_pos, center, lens_mm=44.0)
        bpy.context.scene.render.filepath = os.path.join(TURNT_DIR, f"frame_{f:04d}.png")
        bpy.ops.render.render(write_still=True)

    subprocess.run(
        [
            FFMPEG, "-v", "error", "-y",
            "-framerate", "30",
            "-i", os.path.join(TURNT_DIR, "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-movflags", "+faststart", MP4_OUT,
        ],
        check=True,
    )
    shutil.rmtree(TURNT_DIR, ignore_errors=True)
    print(f"[H2H] Encoded 360° turntable video: {MP4_OUT}", flush=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stills", "turntable", "all"], default="stills")
    args = ap.parse_args(argv)

    if args.mode in ("stills", "all"):
        render_stills()
    if args.mode in ("turntable", "all"):
        render_turntable(total_frames=90)


if __name__ == "__main__":
    main()
