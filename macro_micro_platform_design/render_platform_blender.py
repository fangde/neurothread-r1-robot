"""Photorealistic Blender 5.3 Cycles Metal Studio, Cutaway & Exploded Renderer
for the NeuroThread-R1 Macro-Micro Motion Platform & End-Effector Drivetrain,
mated 1:1 with the Neuralink JMIR 2019 Paper Inserter Head.

Generates:
  - macro_micro_platform.blend
  - renders/render_01_full_platform_34.png
  - renders/render_02_gimbal_yaw_pitch_cutaway.png
  - renders/render_03_micro_ee_motor_drivetrain.png
  - renders/render_04_exploded_drivetrain_stack.png
  - ../outputs/fig25_macro_micro_platform_drivetrain.png (annotated 2x2 board)
"""

from __future__ import annotations

import glob
import math
import os
import sys
from typing import Dict, List

import bpy
from mathutils import Vector

WORK_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/macro_micro_platform_design"
STL_DIR = os.path.join(WORK_DIR, "stl")
PAPER_STL_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/paper_head_1to1/stl"
RENDERS_DIR = os.path.join(WORK_DIR, "renders")
BLEND_OUT = os.path.join(WORK_DIR, "macro_micro_platform.blend")
FIG25_OUT = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/outputs/fig25_macro_micro_platform_drivetrain.png"
FONT_CN = "/System/Library/Fonts/STHeiti Medium.ttc"

MM_TO_M = 0.001
HEAD_OFFSET_Z_M = 0.135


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
    scene.view_settings.exposure = -0.15


def make_pbr(
    name: str,
    color,
    metallic: float = 0.0,
    roughness: float = 0.32,
    coat: float = 0.0,
    transmission: float = 0.0,
    ior: float = 1.48,
    emission=None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = ior
    if emission is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_cutaway_fresnel_mat(name: str, tint_rgb, edge_alpha: float = 0.30) -> bpy.types.Material:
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
    bsdf.inputs["Metallic"].default_value = 0.65
    bsdf.inputs["Roughness"].default_value = 0.22

    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.14
    mul = nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.use_clamp = True
    mul.inputs[1].default_value = edge_alpha

    links.new(lw.outputs["Fresnel"], mul.inputs[0])
    links.new(mul.outputs["Value"], mix.inputs["Fac"])
    links.new(transp.outputs["BSDF"], mix.inputs[1])
    links.new(bsdf.outputs["BSDF"], mix.inputs[2])
    links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def create_material_library() -> Dict[str, bpy.types.Material]:
    return {
        # Platform materials
        "black_granite": make_pbr("Black_Granite", (0.045, 0.048, 0.055), metallic=0.05, roughness=0.22, coat=0.45),
        "dark_elastomer": make_pbr("Dark_Elastomer", (0.04, 0.04, 0.045), metallic=0.0, roughness=0.72),
        "cnc_aluminum": make_pbr("CNC_Aluminum_7075", (0.76, 0.78, 0.81), metallic=0.92, roughness=0.24),
        "dark_anodized": make_pbr("Dark_Anodized_Al", (0.09, 0.10, 0.12), metallic=0.84, roughness=0.28),
        "black_anodized": make_pbr("Black_Anodized", (0.06, 0.065, 0.075), metallic=0.82, roughness=0.30),
        "blue_anodized": make_pbr("Blue_Anodized", (0.07, 0.28, 0.72), metallic=0.88, roughness=0.24),
        "hardened_steel": make_pbr("Hardened_Bearing_Steel", (0.82, 0.84, 0.87), metallic=0.98, roughness=0.14),
        "stainless_steel": make_pbr("Stainless_Steel", (0.78, 0.80, 0.83), metallic=0.96, roughness=0.16),
        "titanium_dark": make_pbr("Titanium_Dark", (0.28, 0.30, 0.34), metallic=0.90, roughness=0.26),
        "copper_coil": make_pbr("Wound_Copper_Coil", (0.86, 0.42, 0.18), metallic=0.95, roughness=0.22),
        "ndfeb_red_pole": make_pbr("NdFeB_North_Red", (0.82, 0.14, 0.14), metallic=0.55, roughness=0.28),
        "ndfeb_blue_pole": make_pbr("NdFeB_South_Blue", (0.14, 0.36, 0.86), metallic=0.55, roughness=0.28),
        "brass_gold": make_pbr("Brass_Gold", (0.84, 0.64, 0.22), metallic=0.94, roughness=0.20),
        "piezo_ceramic": make_pbr("Piezo_PZT_Ceramic", (0.88, 0.78, 0.46), metallic=0.05, roughness=0.30, coat=0.25),
        "dark_graphite": make_pbr("Graphite_Piston", (0.12, 0.12, 0.13), metallic=0.25, roughness=0.45),
        "borosilicate_glass": make_cutaway_fresnel_mat("Airpel_Borosilicate", (0.72, 0.90, 0.98), edge_alpha=0.28),
        "optical_glass_scale": make_cutaway_fresnel_mat("Optical_Glass_Scale", (0.55, 0.88, 0.96), edge_alpha=0.42),
        "cutaway_shell_alu": make_cutaway_fresnel_mat("Cutaway_Housing_Shell", (0.68, 0.76, 0.86), edge_alpha=0.28),
        # Paper head materials
        "mat_black_anodized": make_pbr("Head_Black_Anodized", (0.07, 0.075, 0.085), metallic=0.82, roughness=0.30),
        "mat_black_cable_chain": make_pbr("Head_Cable_Chain", (0.05, 0.05, 0.055), metallic=0.10, roughness=0.55),
        "mat_blue_camera_accent": make_pbr("Head_Blue_Accent", (0.08, 0.32, 0.78), metallic=0.88, roughness=0.24),
        "mat_cnc_aluminum": make_pbr("Head_CNC_Aluminum", (0.76, 0.78, 0.82), metallic=0.92, roughness=0.24),
        "mat_dark_titanium_cartridge": make_pbr("Head_Titanium_Cartridge", (0.26, 0.28, 0.32), metallic=0.90, roughness=0.26),
        "mat_kapton_fpc": make_pbr("Head_Kapton_FPC", (0.85, 0.48, 0.08), metallic=0.20, roughness=0.28),
        "mat_led_emitters": make_pbr("Head_LED_Emitters", (0.85, 0.94, 1.0), metallic=0.1, roughness=0.2, emission=(0.75, 0.90, 1.0), emission_strength=3.2),
        "mat_optical_glass": make_cutaway_fresnel_mat("Head_Optical_Glass", (0.58, 0.86, 0.96), edge_alpha=0.45),
        "mat_silver_led_barrels": make_pbr("Head_Silver_Barrels", (0.84, 0.85, 0.88), metallic=0.95, roughness=0.18),
        "mat_stainless_steel": make_pbr("Head_Stainless_Steel", (0.80, 0.82, 0.85), metallic=0.96, roughness=0.16),
        "mat_white_delrin": make_pbr("Head_White_Delrin", (0.88, 0.89, 0.91), metallic=0.0, roughness=0.35),
    }


def import_stl(path: str, name: str, mat: bpy.types.Material, parent=None, no_shadow: bool = False) -> bpy.types.Object:
    bpy.ops.wm.stl_import(filepath=path, global_scale=MM_TO_M)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    if no_shadow:
        obj.visible_shadow = False
    if parent is not None:
        obj.parent = parent
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    try:
        bpy.ops.object.shade_auto_smooth(angle=math.radians(34.0))
    except Exception:
        pass
    obj.select_set(False)
    return obj


def setup_studio_lighting_and_world() -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("Engineering_Studio_World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.045, 0.055, 0.072, 1.0)
    bg.inputs["Strength"].default_value = 0.85

    def add_area(name: str, loc, target, energy: float, size: float, color=(1.0, 1.0, 1.0)):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        direction = Vector(target) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lo

    # Main platform lighting cluster (around x=0)
    add_area("Key_Warm", (-0.85, -1.05, 1.15), (0.0, 0.15, 0.34), 120.0, 0.95, (1.0, 0.96, 0.91))
    add_area("Fill_Cool", (1.10, -0.75, 0.75), (0.0, 0.22, 0.32), 72.0, 1.10, (0.84, 0.92, 1.0))
    add_area("Rim_Back", (0.20, 1.35, 1.05), (0.0, 0.15, 0.34), 95.0, 0.85, (0.90, 0.96, 1.0))
    add_area("Top_Soft", (0.0, 0.12, 1.55), (0.0, 0.15, 0.30), 65.0, 1.30, (0.98, 0.99, 1.0))

    # Isolated Micro-EE inspection lighting cluster (at x = +2.50 m)
    add_area("EE_Key", (2.22, -0.32, 0.26), (2.50, 0.0, 0.075), 14.0, 0.28, (1.0, 0.97, 0.93))
    add_area("EE_Fill", (2.82, -0.22, 0.18), (2.50, 0.0, 0.075), 9.0, 0.32, (0.82, 0.92, 1.0))
    add_area("EE_Rim", (2.52, 0.32, 0.24), (2.50, 0.0, 0.075), 11.0, 0.24, (0.95, 0.98, 1.0))

    # Subtle matte dark studio pedestal under main machine (Z = -0.026 m)
    bpy.ops.mesh.primitive_plane_add(size=3.2, location=(0.0, 0.25, -0.0265))
    floor = bpy.context.active_object
    floor.name = "Studio_Floor"
    floor.data.materials.append(make_pbr("Floor_Matte_Slate", (0.05, 0.056, 0.066), metallic=0.0, roughness=0.78))


def aim_camera(cam: bpy.types.Object, loc, target, lens_mm: float = 50.0, dof_dist: float = None) -> None:
    cam.location = loc
    direction = Vector(target) - Vector(loc)
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens_mm
    cam.data.clip_start = 0.002
    cam.data.clip_end = 20.0
    if dof_dist is not None:
        cam.data.dof.use_dof = True
        cam.data.dof.focus_distance = dof_dist
        cam.data.dof.aperture_fstop = 8.0
    else:
        cam.data.dof.use_dof = False


def compose_fig25() -> None:
    from PIL import Image, ImageDraw, ImageFont

    paths = [
        (os.path.join(RENDERS_DIR, "render_01_full_platform_34.png"),
         "A. 宏微运动平台整机架构 (Wire-Bonder 水平XYZ + 两轴直驱云台 + 1:1植丝头)"),
        (os.path.join(RENDERS_DIR, "render_02_gimbal_yaw_pitch_cutaway.png"),
         "B. 两轴转动机构剖视 (J4 Yaw 无框直驱力矩电机 / IKO交叉滚子轴承 / 24位光栅码盘 / J5 Pitch)"),
        (os.path.join(RENDERS_DIR, "render_03_micro_ee_motor_drivetrain.png"),
         "C. 末端微动与传动结构剖视 (J6 Halbach音圈电机 / J7压电L钩 / EDM柔性力传感 / 磁吸快换A)"),
        (os.path.join(RENDERS_DIR, "render_04_exploded_drivetrain_stack.png"),
         "D. 全机宏微传动链爆炸装配图 (花岗岩基座 -> 宏X/Y/Z+气动平衡 -> Yaw/Pitch -> 1:1头与微动端)"),
    ]

    font_title = ImageFont.truetype(FONT_CN, 36)
    font_sub = ImageFont.truetype(FONT_CN, 21)
    font_panel = ImageFont.truetype(FONT_CN, 24)

    tw, th = 1920, 1080
    pw, ph = 940, 529
    margin_x, margin_y = 24, 18
    hdr_h = 84

    canvas = Image.new("RGB", (tw, th + hdr_h + 44), (16, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((28, 16), "NeuroThread-R1 宏微运动平台 (XYZ+Yaw/Pitch) 与末端电机/传动结构 — 1:1工业级三维设计",
              fill=(242, 246, 252), font=font_title)
    draw.text((28, 58), "无标记纯视觉架构 | 宏级: 无铁芯直线电机+气动平衡 | 姿态: 双无框直驱力矩电机 | 末端: 8.2g Halbach VCA + 压电L钩 + 0.01 mN柔性力传感",
              fill=(152, 198, 248), font=font_sub)

    positions = [
        (16, hdr_h + 10),
        (16 + pw + 8, hdr_h + 10),
        (16, hdr_h + 10 + ph + 36),
        (16 + pw + 8, hdr_h + 10 + ph + 36),
    ]
    for idx, (p, cap) in enumerate(paths):
        im = Image.open(p).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        x0, y0 = positions[idx]
        canvas.paste(im, (x0, y0))
        draw.rectangle([x0, y0 + ph - 36, x0 + pw, y0 + ph], fill=(12, 16, 22))
        draw.text((x0 + 10, y0 + ph - 31), cap, fill=(235, 242, 250), font=font_panel)

    # Save exact 1920x1208 clean aspect board
    canvas.save(FIG25_OUT, quality=95)
    print(f"[OK] Saved fig25 showcase board: {FIG25_OUT}")


def main() -> None:
    os.makedirs(RENDERS_DIR, exist_ok=True)
    clear_scene()
    setup_cycles_metal(samples=96, res_x=1920, res_y=1080)
    mats = create_material_library()
    setup_studio_lighting_and_world()

    # Create parent empties per subassembly so we can cleanly explode/move layers!
    sub_names = [
        "P01_Granite_Base",
        "P02_Macro_X_Stage",
        "P03_Macro_Y_Stage",
        "P04_Macro_Z_Stage",
        "P05_Gimbal_Roll_Pitch",
        "P06_Micro_EE_Stack",
        "Paper_Head_1to1",
    ]
    parents: Dict[str, bpy.types.Object] = {}
    for sn in sub_names:
        empty = bpy.data.objects.new(sn, None)
        bpy.context.collection.objects.link(empty)
        parents[sn] = empty

    cutaway_objs: List[bpy.types.Object] = []

    # Import full platform STLs split by (sub_id, mat_key)
    for path in sorted(glob.glob(os.path.join(STL_DIR, "P0*_*.stl"))):
        fname = os.path.basename(path)[:-4]
        sub_id, mat_key = fname.split("__", 1)
        no_sh = mat_key in ("cutaway_shell_alu", "borosilicate_glass", "optical_glass_scale")
        obj = import_stl(path, fname, mats[mat_key], parent=parents[sub_id], no_shadow=no_sh)
        if no_sh:
            cutaway_objs.append(obj)

    # Import 1:1 Paper Inserter Head material STLs placed at +135 mm Z
    for path in sorted(glob.glob(os.path.join(PAPER_STL_DIR, "mat_*.stl"))):
        mat_key = os.path.basename(path)[:-4]
        no_sh = mat_key == "mat_optical_glass"
        obj = import_stl(path, f"Head_{mat_key}", mats[mat_key], parent=parents["Paper_Head_1to1"], no_shadow=no_sh)
        obj.location = (0.0, 0.0, HEAD_OFFSET_Z_M)

    # Import isolated dedicated high-res Micro End-Effector stack (`ee_*.stl`) at studio bay X = +2.50 m
    ee_iso = bpy.data.objects.new("Isolated_Micro_EE_Inspect", None)
    bpy.context.collection.objects.link(ee_iso)
    ee_iso.location = (2.50, 0.0, 0.0)
    for path in sorted(glob.glob(os.path.join(STL_DIR, "ee_*.stl"))):
        mat_key = os.path.basename(path)[3:-4]
        no_sh = mat_key in ("cutaway_shell_alu", "borosilicate_glass", "optical_glass_scale")
        import_stl(path, f"IsoEE_{mat_key}", mats[mat_key], parent=ee_iso, no_shadow=no_sh)

    # Camera setup
    cam_data = bpy.data.cameras.new("MainCam")
    cam = bpy.data.objects.new("MainCam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    # Save assembled .blend BEFORE rendering
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_OUT)

    # 1. Full Platform 3/4 Hero View (compact stiff Z-column + horizontal Roll_Y / Pitch_X gimbal + 1:1 Head)
    aim_camera(cam, (-0.98, -0.96, 0.58), (0.0, 0.16, 0.25), lens_mm=42.0)
    bpy.context.scene.render.filepath = os.path.join(RENDERS_DIR, "render_01_full_platform_34.png")
    bpy.ops.render.render(write_still=True)

    # 2. Horizontal Roll_Y + Pitch_X Gimbal Cutaway (frame J4_Roll_Y along Y & twin J5_Pitch_X along X!)
    aim_camera(cam, (-0.40, -0.26, 0.48), (0.0, 0.10, 0.295), lens_mm=34.0)
    bpy.context.scene.render.filepath = os.path.join(RENDERS_DIR, "render_02_gimbal_yaw_pitch_cutaway.png")
    bpy.ops.render.render(write_still=True)

    # 3. Extreme Close-Up Cutaway of Isolated Micro End-Effector Motor & Coaxial Drivetrain (X = +2.50 m)
    aim_camera(cam, (2.28, -0.34, 0.115), (2.50, 0.0, 0.076), lens_mm=42.0)
    bpy.context.scene.render.filepath = os.path.join(RENDERS_DIR, "render_03_micro_ee_motor_drivetrain.png")
    bpy.ops.render.render(write_still=True)

    # 4. Exploded Drivetrain Stack (keep Granite Base ON the studio floor, separate cleanly along Y & Z)
    explode_offsets = {
        "P01_Granite_Base": (0.0, 0.0, 0.0),
        "P02_Macro_X_Stage": (0.0, 0.0, 0.07),
        "P03_Macro_Y_Stage": (0.0, 0.02, 0.14),
        "P04_Macro_Z_Stage": (0.0, 0.15, 0.22),
        "P05_Gimbal_Roll_Pitch": (0.0, 0.01, 0.12),
        "Paper_Head_1to1": (0.0, -0.18, 0.04),
        "P06_Micro_EE_Stack": (0.0, -0.30, 0.0),
    }
    for sn, off in explode_offsets.items():
        parents[sn].location = off

    aim_camera(cam, (-1.12, -1.04, 0.72), (0.0, 0.14, 0.28), lens_mm=40.0)
    bpy.context.scene.render.filepath = os.path.join(RENDERS_DIR, "render_04_exploded_drivetrain_stack.png")
    bpy.ops.render.render(write_still=True)

    # Reset locations and save final clean assembled .blend
    for sn in explode_offsets:
        parents[sn].location = (0.0, 0.0, 0.0)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_OUT)

    try:
        compose_fig25()
    except ImportError:
        print("[INFO] PIL not in Blender python; compose fig25 externally.")
    print("[OK] All 4 Blender Cycles renders complete!")


if __name__ == "__main__":
    main()
