"""100x Extreme-Macro Blender 5.2 Cycles CUDA Thread-Switching Animation Renderer
Designed to run remotely on `hibana` (NVIDIA GeForce MX450 / Cycles CUDA + OIDN).

Scale: 0.10 sim-m = 1.0 mm real (100x macro).
Zero optical tracking markers.
Demonstrates complete 2-thread automatic switching cycle (T1 -> Switch -> T2, T3 staged):
  L-pincher pickup -> needle threading through hollow loop -> peel from Parylene-C strip ->
  vessel-avoiding lateral carry -> J6 3.5 mm deep cortex plunge -> rapid needle retraction ->
  automatic switch & indexing to T2 -> 2nd deep insertion.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import List, Tuple

import bpy
from mathutils import Matrix, Vector
import numpy as np


def smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def lerp(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    return a + (b - a) * smoothstep(u)


def make_pbr(name: str, color, metallic=0.0, roughness=0.25, coat=0.0, emission=None, em_str=0.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if emission is not None and em_str > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = em_str
    return mat


def make_glass_fresnel(name: str, tint, edge_alpha=0.26) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    mix = nodes.new("ShaderNodeMixShader")
    tr = nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*tint, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.12
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.65
    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.14
    mul = nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.use_clamp = True
    mul.inputs[1].default_value = edge_alpha
    links.new(lw.outputs["Fresnel"], mul.inputs[0])
    links.new(mul.outputs["Value"], mix.inputs["Fac"])
    links.new(tr.outputs["BSDF"], mix.inputs[1])
    links.new(bsdf.outputs["BSDF"], mix.inputs[2])
    links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def import_stl(path: str, name: str, mat: bpy.types.Material, parent=None) -> bpy.types.Object:
    bpy.ops.wm.stl_import(filepath=path, global_scale=1.0)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    try:
        bpy.ops.object.shade_auto_smooth(angle=math.radians(36.0))
    except Exception:
        pass
    obj.select_set(False)
    return obj


def setup_cycles(samples: int = 20, use_cuda: bool = True) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    if use_cuda:
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = "CUDA"
            prefs.get_devices()
            cuda_found = False
            for d in prefs.devices:
                if d.type == "CUDA":
                    d.use = True
                    cuda_found = True
            scene.cycles.device = "GPU" if cuda_found else "CPU"
        except Exception:
            scene.cycles.device = "CPU"
    else:
        scene.cycles.device = "CPU"

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 6

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.15


def build_spline_thread(name: str, mat: bpy.types.Material, n_pts: int = 16) -> bpy.types.Object:
    cdata = bpy.data.curves.new(name + "_Curve", type="CURVE")
    cdata.dimensions = "3D"
    cdata.bevel_depth = 0.0023
    cdata.bevel_resolution = 4
    sp = cdata.splines.new("POLY")
    sp.points.add(n_pts - 1)
    obj = bpy.data.objects.new(name, cdata)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def update_spline_thread(
    obj: bpy.types.Object,
    p_start: np.ndarray,
    p_end: np.ndarray,
    sag: float = 0.015,
    implanted: bool = False,
) -> None:
    pts = obj.data.splines[0].points
    n = len(pts)
    if implanted:
        # Realistic implanted cortical slack: curves across cortical surface to entry, then visibly alongside needle shaft (-0.0028 Y) down to -3.5 mm!
        p_surf = np.array([p_end[0] - 0.0022, p_end[1] - 0.0026, 0.004])
        p_tail = np.array([p_end[0] - 0.11, p_end[1] * 0.85, 0.006])
        for i in range(n):
            u = i / (n - 1)
            if u < 0.42:
                v = u / 0.42
                p = (1.0 - v) * p_tail + v * p_surf
                p[2] += 0.014 * math.sin(math.pi * v)
            else:
                v = (u - 0.42) / 0.58
                p_bot = np.array([p_end[0], p_end[1] - 0.0022, p_end[2]])
                p = (1.0 - v) * p_surf + v * p_bot
            pts[i].co = (float(p[0]), float(p[1]), float(p[2]), 1.0)
        return

    for i in range(n):
        u = i / (n - 1)
        p = (1.0 - u) * p_start + u * p_end
        p[2] += sag * math.sin(math.pi * u) + 0.006 * math.sin(2.0 * math.pi * u) * (1.0 - u)
        pts[i].co = (float(p[0]), float(p[1]), float(p[2]), 1.0)


def compute_cycle_pose(fi: int, n_total: int) -> Tuple[np.ndarray, float, float, int, bool, int, float]:
    """Return (p_stage, j6_stroke, j7_stroke, cur_idx, hooked, planted_count, led_hue)."""
    y_slots = [-0.065, 0.000, 0.065]
    x_loop = -0.155
    tgt_pts = [
        np.array([0.105, -0.055, 0.0]),
        np.array([0.225,  0.008, 0.0]),
    ]
    cyc_frames = 66 if n_total <= 150 else (78 if n_total <= 172 else 90)

    if fi < 2 * cyc_frames:
        k = fi // cyc_frames
        tau = (fi % cyc_frames) / float(cyc_frames)
        cur_thr = k
        planted = k
        p_above = np.array([x_loop, y_slots[k], 0.085])
        p_peel = np.array([x_loop, y_slots[k], 0.125])
        p_tgt = np.array([tgt_pts[k][0], tgt_pts[k][1], 0.075])
        p_prev = np.array([x_loop, y_slots[0], 0.140]) if k == 0 else np.array([tgt_pts[0][0], tgt_pts[0][1], 0.140])

        hooked = False
        j6 = 0.0
        j7 = -0.105
        led_nm = 405

        if tau < 0.16:
            p_st = lerp(p_prev, p_above, tau / 0.16)
        elif tau < 0.30:
            u = smoothstep((tau - 0.16) / 0.14)
            p_st = p_above
            j6 = 0.077 * u
            j7 = -0.090
            hooked = u > 0.72
        elif tau < 0.42:
            u = smoothstep((tau - 0.30) / 0.12)
            p_st = p_above
            j6 = 0.077
            j7 = -0.090 + 0.167 * u
            hooked = True
        elif tau < 0.54:
            u = (tau - 0.42) / 0.12
            p_st = lerp(p_above, p_peel, u)
            j6 = 0.077 * (1.0 - smoothstep(u))
            j7 = j6
            hooked = True
        elif tau < 0.68:
            u = (tau - 0.54) / 0.14
            p_st = lerp(p_peel, p_tgt, u) + np.array([0.0, 0.0, 0.032 * math.sin(math.pi * smoothstep(u))])
            j6 = 0.0
            j7 = 0.0
            hooked = True
            led_nm = 525
        elif tau < 0.90:
            u_in = (tau - 0.68) / 0.22
            p_st = p_tgt
            led_nm = 630
            if u_in < 0.18:
                s = smoothstep(u_in / 0.18)
                j6 = 0.0
                j7 = -0.105 * s
                hooked = True
            elif u_in < 0.56:
                s = smoothstep((u_in - 0.18) / 0.38)
                j6 = 0.425 * s  # plunges 3.5 mm deep!
                j7 = -0.055 * (1.0 - s)
                hooked = True
                if u_in > 0.48:
                    planted = k + 1
            elif u_in < 0.72:
                j6 = 0.425
                j7 = 0.0
                planted = k + 1
            else:
                s = smoothstep((u_in - 0.72) / 0.28)
                j6 = 0.425 * (1.0 - s)
                j7 = -0.105 * s
                planted = k + 1
        else:
            u = (tau - 0.90) / 0.10
            p_st = lerp(p_tgt, np.array([tgt_pts[k][0], tgt_pts[k][1], 0.145]), u)
            j6 = 0.0
            j7 = -0.105
            planted = k + 1
            led_nm = 525
    else:
        cur_thr = 1
        planted = 2
        hooked = False
        u = smoothstep((fi - 2 * cyc_frames) / max(1, (n_total - 2 * cyc_frames)))
        p_st = lerp(np.array([tgt_pts[1][0], tgt_pts[1][1], 0.145]), np.array([0.04, 0.0, 0.165]), u)
        j6, j7, led_nm = 0.0, -0.105, 525

    return p_st, j6, j7, cur_thr, hooked, planted, float(led_nm)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mode", choices=["bench", "full"], default="bench")
    parser.add_argument("--samples", type=int, default=20)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])

    os.makedirs(args.out_dir, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_cycles(samples=args.samples, use_cuda=True)

    # World lighting (clean dark microscopy room)
    world = bpy.data.worlds.new("Micro_World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.03, 0.04, 0.06, 1.0)
    bg.inputs["Strength"].default_value = 0.7

    # Materials
    mat_needle = make_pbr("W25Re_Needle", (0.88, 0.91, 0.95), metallic=0.98, roughness=0.14)
    mat_pincher = make_pbr("Tungsten_LPincher", (0.94, 0.66, 0.22), metallic=0.92, roughness=0.20)
    mat_cannula = make_pbr("SS_Cannula", (0.76, 0.78, 0.82), metallic=0.96, roughness=0.18)
    mat_cartridge = make_pbr("Ti_Cartridge", (0.24, 0.26, 0.30), metallic=0.88, roughness=0.28)
    mat_thread = make_pbr("Polyimide_Gold", (1.0, 0.68, 0.10), metallic=0.35, roughness=0.20, coat=0.45,
                          emission=(0.98, 0.64, 0.08), em_str=0.85)
    mat_artery = make_pbr("Pial_Artery", (0.72, 0.02, 0.02), metallic=0.0, roughness=0.14, coat=0.80)
    mat_parylene = make_glass_fresnel("Parylene_C_Film", (0.55, 0.80, 0.98), edge_alpha=0.32)
    mat_cortex = make_glass_fresnel("Translucent_Cortex", (0.86, 0.42, 0.46), edge_alpha=0.22)

    # 1. Translucent Parylene-C Carrier Strip (left, X in [-0.46, -0.14], Z = 0.018)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.30, 0.0, 0.018))
    carrier = bpy.context.active_object
    carrier.name = "Parylene_Carrier_Strip"
    carrier.scale = (0.32, 0.22, 0.004)
    carrier.data.materials.append(mat_parylene)
    carrier.visible_shadow = False

    # 2. Translucent Wet Brain Cortex Slab (right, X in [-0.04, 0.48], Y in [-0.15, 0.15], Z in [-0.40, 0.0])
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.22, 0.0, -0.20))
    cortex = bpy.context.active_object
    cortex.name = "Brain_Cortex_Translucent"
    cortex.scale = (0.52, 0.30, 0.40)
    cortex.data.materials.append(mat_cortex)
    cortex.visible_shadow = False

    # 3. Branching Pial Arteries resting on brain surface
    import_stl(os.path.join(args.mesh_dir, "micro_pial_arteries.stl"), "Pial_Arteries", mat_artery)

    # 4. Stage Carrier & Coaxial Twin Guide Cannulas + Needle (J6) + L-Pincher (J7)
    stage_root = bpy.data.objects.new("Micro_Stage_Root", None)
    bpy.context.collection.objects.link(stage_root)

    # Lower Cartridge Nose & Twin Stainless Cannulas attached to stage_root
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.005, 0.0, 0.40))
    cart_blk = bpy.context.active_object
    cart_blk.name = "Cartridge_Nozzle_Head"
    cart_blk.scale = (0.046, 0.032, 0.14)
    cart_blk.data.materials.append(mat_cartridge)
    cart_blk.parent = stage_root

    for cx, nm in ((0.0, "Cannula_Needle"), (0.0115, "Cannula_Pincher")):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.0045, depth=0.30, location=(cx, 0.0, 0.21))
        cn = bpy.context.active_object
        cn.name = nm
        cn.data.materials.append(mat_cannula)
        cn.parent = stage_root

    needle_obj = import_stl(os.path.join(args.mesh_dir, "micro_beveled_needle.stl"), "J6_Beveled_Needle", mat_needle, parent=stage_root)
    pincher_obj = import_stl(os.path.join(args.mesh_dir, "micro_l_pincher.stl"), "J7_L_Pincher", mat_pincher, parent=stage_root)

    # 5. Three Flexible Polyimide Threads (T1, T2, T3) + Real Open Hollow Loops
    y_slots = [-0.065, 0.000, 0.065]
    x_anchor = -0.355
    x_loop_slot = -0.155
    z_film = 0.022
    tgt_pts = [np.array([0.105, -0.055, 0.0]), np.array([0.225, 0.008, 0.0])]

    threads = []
    for k in range(3):
        loop_o = import_stl(os.path.join(args.mesh_dir, "micro_hollow_loop.stl"), f"Thread_{k+1}_Loop", mat_thread)
        rib_o = build_spline_thread(f"Thread_{k+1}_Ribbon", mat_thread, n_pts=16)
        threads.append((loop_o, rib_o))

    # 6. Studio Key, Rim, & Wavelength Accent Lights (all invisible to camera)
    def add_light(name, ltype, loc, tgt, energy, size, color):
        ld = bpy.data.lights.new(name, type=ltype)
        ld.energy = energy
        ld.color = color
        if ltype == "AREA":
            ld.size = size
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        lo.visible_camera = False
        return lo, ld

    add_light("Key_Warm", "AREA", (-0.65, -0.95, 0.72), (0.0, 0.0, -0.04), 80.0, 0.85, (1.0, 0.96, 0.92))
    add_light("Fill_Cool", "AREA", (0.85, -0.85, 0.40), (0.02, 0.0, -0.06), 36.0, 0.95, (0.78, 0.90, 1.0))
    add_light("Back_Rim", "AREA", (0.0, 0.85, 0.55), (0.0, 0.0, -0.05), 75.0, 0.75, (0.95, 0.98, 1.0))
    _, led_data = add_light("Optical_Wave_Spot", "AREA", (0.0, -0.10, 0.65), (0.0, 0.0, 0.0), 26.0, 0.40, (0.45, 0.25, 1.0))

    # Camera framing full carrier strip + needle switching + translucent cortex
    cdata = bpy.data.cameras.new("MacroCam")
    cdata.lens = 36.0
    cam = bpy.data.objects.new("MacroCam", cdata)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    n_total = 144
    frame_list = [36, 62] if args.mode == "bench" else list(range(n_total))

    t0 = time.time()
    for fi in frame_list:
        p_st, j6, j7, cur_thr, hooked, planted, led_nm = compute_cycle_pose(fi, n_total)
        stage_root.location = tuple(p_st)
        needle_obj.location = (0.0, 0.0, -j6)
        pincher_obj.location = (0.0, 0.0, -j7)

        # Modulate LED accent light color between 405nm violet / 525nm emerald / 630nm warm red
        if led_nm < 450:
            led_data.color = (0.45, 0.25, 1.0)
        elif led_nm < 580:
            led_data.color = (0.18, 1.0, 0.45)
        else:
            led_data.color = (1.0, 0.35, 0.28)

        # Smooth 3/4 parallax orbit framing entire [-0.46, +0.48] surgical theater cleanly
        az = -0.18 + 0.28 * (fi / max(1, n_total - 1))
        cam_loc = Vector((0.00 + 1.02 * math.sin(az), -1.02 * math.cos(az), 0.32))
        cam.location = cam_loc
        cam.rotation_euler = (Vector((-0.01, 0.0, -0.05)) - cam_loc).to_track_quat("-Z", "Y").to_euler()

        # Update all 3 flexible thread loops & curves
        p_needle_notch = p_st + np.array([0.0, 0.0, -j6 + 0.013])
        for k in range(3):
            loop_o, rib_o = threads[k]
            p_anc = np.array([x_anchor, y_slots[k], z_film])
            is_imp = False
            if k < planted:
                p_tip = np.array([tgt_pts[k][0], tgt_pts[k][1], -0.340])
                sag = -0.020
                is_imp = True
            elif k == cur_thr and hooked:
                p_tip = p_needle_notch.copy()
                sag = 0.025
            else:
                p_tip = np.array([x_loop_slot, y_slots[k], z_film])
                sag = 0.002
            loop_o.location = tuple(p_tip)
            d_vec = p_tip - p_anc
            loop_o.rotation_euler = (0.0, 0.0, math.atan2(d_vec[1], max(1e-4, d_vec[0])))
            update_spline_thread(rib_o, p_anc, p_tip, sag=sag, implanted=is_imp)

        out_png = os.path.join(args.out_dir, f"frame_{fi:04d}.png")
        bpy.context.scene.render.filepath = out_png
        bpy.ops.render.render(write_still=True)

    dt = time.time() - t0
    print(f"[HIBANA_RENDER_DONE] frames={len(frame_list)} total_sec={dt:.2f} sec_per_frame={dt/len(frame_list):.2f} device={bpy.context.scene.cycles.device}")


if __name__ == "__main__":
    main()
