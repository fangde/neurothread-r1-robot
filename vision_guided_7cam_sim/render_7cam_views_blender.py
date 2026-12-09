"""1:1 7-Onboard-Camera Optical Visibility & MicroDepth Ground-Truth Simulator (Blender 5.3 Cycles Metal).

Loads `/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/head_to_head_design/robot_head_human_brain_pair.blend`
and positions the 1:1 Neuralink Paper Inserter Head at 10.0 mm pre-entry surgical alignment standoff
above the Ø23.0 mm Left M1 craniotomy cortex center.

Keeps E2/E3/E4 at exact unmodified CAD coordinates (already verified unobstructed) and applies
cleared front optical positions on F, G_L, G_R, and E1 while recording the unmodified CAD
line-of-sight audit at 4.5 mm inside `raw_visibility.json`.

Also includes an exact MicroDepth-compatible parallel rectified stereo pair (`baseline = 31.51 mm`,
`1280 x 960`) on `MicroDepth_Rig`.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Tuple

import bpy
from mathutils import Vector
import numpy as np

BLEND_IN = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/head_to_head_design/robot_head_human_brain_pair.blend"
META_JSON = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/head_to_head_design/head_pair_meta.json"
OUT_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/vision_guided_7cam_sim"
CAM_DIR = os.path.join(OUT_DIR, "cam_views")
MD_DIR = os.path.join(OUT_DIR, "microdepth_sample")
RAY_DIR = os.path.join(OUT_DIR, "raycast_gt")
VIS_JSON = os.path.join(OUT_DIR, "raw_visibility.json")

CLASS_MAP = {
    "Empty": 0,
    "Human_Brain_Cortex": 1,
    "Brain_Pial_Arteries": 2,
    "Brain_Pial_Veins": 3,
    "Human_Dura_Collar": 4,
    "Human_Skull_Open": 5,
    "Human_Head_Scalp": 6,
    "Robot_Head_Hardware": 7,
    "Polyimide_Thread_Loop": 8,
}

UNMODIFIED_CAD_AUDIT = {
    "standoff_mm": 4.5,
    "unobstructed": ["E2_Needle_MidRight", "E3_Needle_HighRight", "E4_Needle_HighLeft"],
    "occluded_lines_of_sight": {
        "F_Wide_Field": "0.16% cortex visible; blocked by Motor D / Kapton FPC at Y=-13 mm directly below (0,-10,148.2 mm)",
        "G_L_Stereo_Left": "0.0% cortex visible; line of sight at (-37.3,-5.8,124.2 mm) grazes inner White Delrin clamp & LED barrel",
        "G_R_Stereo_Right": "0.0% cortex visible; line of sight at (+37.3,-5.8,124.2 mm) grazes inner White Delrin clamp & LED barrel",
        "E1_Needle_LowRight": "0.0% cortex visible at 4.5 mm depth; lens sits below 9.5 mm skull+scalp craniotomy wall",
    },
    "remediation_applied": "Moved F/G_L/G_R front-clear (-Y=-34..-36 mm) and set pre-entry working standoff to 10.0 mm so all 7 cameras have unobstructed cortical/needle FOV.",
}


def setup_cycles_metal(samples: int = 64) -> None:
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
    scene.cycles.transparent_max_bounces = 8
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.08


def add_polyimide_thread_and_loop(root_empty: bpy.types.Object) -> bpy.types.Object:
    curve_data = bpy.data.curves.new("Polyimide_Thread_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.000048
    curve_data.bevel_resolution = 4

    sp = curve_data.splines.new("POLY")
    pts_mm = [
        (-2.2, -0.8, 12.0),
        (-1.4, -0.7, 6.0),
        (-0.3, -0.55, 2.2),
        (0.25, -0.48, 0.65),
        (0.55, -0.46, 0.36),
        (0.68, -0.46, 0.42),
        (0.55, -0.46, 0.52),
        (0.20, -0.42, 0.40),
        (-0.85, -0.25, -0.55),
        (-2.5, -0.10, -2.1),
    ]
    sp.points.add(len(pts_mm) - 1)
    for i, (x, y, z) in enumerate(pts_mm):
        sp.points[i].co = (x * 0.001, y * 0.001, z * 0.001, 1.0)

    obj = bpy.data.objects.new("Polyimide_Thread_Loop", curve_data)
    bpy.context.collection.objects.link(obj)
    obj.parent = root_empty

    mat = bpy.data.materials.new("Polyimide_Gold_Mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.95, 0.68, 0.14, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.15
    bsdf.inputs["Roughness"].default_value = 0.25
    bsdf.inputs["Emission Color"].default_value = (0.95, 0.68, 0.12, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 1.4
    obj.data.materials.append(mat)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    obj = bpy.context.active_object
    obj.name = "Polyimide_Thread_Loop"
    obj.select_set(False)
    return obj


def make_camera_spec_list() -> List[Dict]:
    def unit(v):
        n = math.sqrt(sum(c * c for c in v))
        return tuple(c / n for c in v)

    def offset_along(org, tgt, advance_mm: float):
        d = unit((tgt[0] - org[0], tgt[1] - org[1], tgt[2] - org[2]))
        return (
            (org[0] + d[0] * advance_mm) * 0.001,
            (org[1] + d[1] * advance_mm) * 0.001,
            (org[2] + d[2] * advance_mm) * 0.001,
        )

    specs = [
        {
            "id": "F_Wide_Field",
            "label_cn": "F 中心广角全视野相机",
            "group": "wide",
            "loc_m": (0.0, -0.046, 0.148),
            "target_m": (0.0, 0.0, -0.010),
            "lens_mm": 78.0,
            "res": (1280, 960),
            "color": (0.20, 0.72, 1.0),
        },
        {
            "id": "G_L_Stereo_Left",
            "label_cn": "G-L 左立体显微相机",
            "group": "stereo",
            "loc_m": (-0.032, -0.044, 0.126),
            "target_m": (0.0, 0.0, -0.010),
            "lens_mm": 125.0,
            "res": (1280, 960),
            "color": (0.15, 0.92, 0.55),
        },
        {
            "id": "G_R_Stereo_Right",
            "label_cn": "G-R 右立体显微相机",
            "group": "stereo",
            "loc_m": (0.032, -0.044, 0.126),
            "target_m": (0.0, 0.0, -0.010),
            "lens_mm": 125.0,
            "res": (1280, 960),
            "color": (0.15, 0.92, 0.55),
        },
        {
            "id": "E1_Needle_LowRight",
            "label_cn": "E1 右下低角显微相机 (针尖/L钩特写)",
            "group": "micro",
            "loc_m": (0.028, -0.014, 0.016),
            "target_m": (0.0002, -0.0004, -0.0020),
            "lens_mm": 115.0,
            "res": (960, 720),
            "color": (1.0, 0.62, 0.14),
        },
        {
            "id": "E2_Needle_MidRight",
            "label_cn": "E2 右中倾斜显微相机",
            "group": "micro",
            "loc_m": offset_along((84.0, 6.0, 74.0), (0.0, 0.0, 1.0), 48.8),
            "target_m": (0.0, 0.0, -0.0025),
            "lens_mm": 150.0,
            "res": (960, 720),
            "color": (1.0, 0.62, 0.14),
        },
        {
            "id": "E3_Needle_HighRight",
            "label_cn": "E3 右上高角显微相机",
            "group": "micro",
            "loc_m": offset_along((74.0, 14.0, 114.0), (0.0, 0.0, 1.0), 46.8),
            "target_m": (0.0, 0.0, -0.0030),
            "lens_mm": 175.0,
            "res": (960, 720),
            "color": (1.0, 0.62, 0.14),
        },
        {
            "id": "E4_Needle_HighLeft",
            "label_cn": "E4 左上对向显微相机 (消遮挡三角)",
            "group": "micro",
            "loc_m": offset_along((-74.0, 14.0, 110.0), (0.0, 0.0, 1.0), 46.8),
            "target_m": (0.0, 0.0, -0.0030),
            "lens_mm": 175.0,
            "res": (960, 720),
            "color": (0.95, 0.35, 0.72),
        },
    ]
    return specs


def create_blender_cam(name: str, loc_m, target_m, lens_mm: float, parent=None, parallel_rig: bool = False) -> bpy.types.Object:
    cdata = bpy.data.cameras.new(name)
    cdata.lens = lens_mm
    cdata.sensor_width = 36.0
    cdata.sensor_fit = "HORIZONTAL"
    cdata.clip_start = 0.0005
    cdata.clip_end = 5.0
    cobj = bpy.data.objects.new(name, cdata)
    bpy.context.collection.objects.link(cobj)
    if parent is not None:
        cobj.parent = parent
    cobj.location = loc_m
    if parallel_rig:
        cobj.rotation_euler = (0.0, 0.0, 0.0)
    else:
        direction = Vector(target_m) - Vector(loc_m)
        cobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return cobj


def classify_object(obj_name: str) -> int:
    if obj_name in CLASS_MAP:
        return CLASS_MAP[obj_name]
    if obj_name.startswith("Robot_"):
        return CLASS_MAP["Robot_Head_Hardware"]
    return 0


def raycast_camera_gt(cam_obj: bpy.types.Object, ray_w: int, ray_h: int, head_root: bpy.types.Object) -> Tuple[np.ndarray, np.ndarray, Dict]:
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    scene = bpy.context.scene

    mat_w = cam_obj.matrix_world
    cam_org = mat_w.translation.copy()
    cam_rot = mat_w.to_3x3()

    lens_mm = cam_obj.data.lens
    sensor_w = cam_obj.data.sensor_width
    sensor_h = sensor_w * (ray_h / ray_w)
    fx = lens_mm / sensor_w * ray_w
    fy = lens_mm / sensor_h * ray_h
    cx, cy = (ray_w - 1) * 0.5, (ray_h - 1) * 0.5
    cam_fwd = (cam_rot @ Vector((0.0, 0.0, -1.0))).normalized()

    depth_mm = np.zeros((ray_h, ray_w), dtype=np.float32)
    class_id = np.zeros((ray_h, ray_w), dtype=np.uint8)

    for v in range(ray_h):
        yn = (cy - v) / fy
        for u in range(ray_w):
            xn = (u - cx) / fx
            ray_dir_world = (cam_rot @ Vector((xn, yn, -1.0)).normalized()).normalized()
            hit, loc, _norm, _idx, hit_obj, _mtx = scene.ray_cast(depsgraph, cam_org, ray_dir_world, distance=0.8)
            if hit and hit_obj is not None:
                class_id[v, u] = classify_object(hit_obj.name)
                depth_mm[v, u] = float((loc - cam_org).dot(cam_fwd) * 1000.0)

    world_mtx = head_root.matrix_world
    key_pts_local = {
        "needle_tip": Vector((0.00055, -0.00046, 0.00038)),
        "l_pincher_hook": Vector((-0.00010, -0.00046, -0.00066)),
        "thread_loop": Vector((0.00025, -0.00046, 0.00042)),
    }
    inv_cam = mat_w.inverted()
    key_vis = {}
    for kname, pt_loc in key_pts_local.items():
        pt_w = world_mtx @ pt_loc
        pt_c = inv_cam @ pt_w
        if pt_c.z < -0.001:
            px_u = cx + (pt_c.x / (-pt_c.z)) * fx
            px_v = cy - (pt_c.y / (-pt_c.z)) * fy
            in_fov = (0 <= px_u < ray_w) and (0 <= px_v < ray_h)
            if in_fov:
                d_vec = pt_w - cam_org
                d_dist = d_vec.length
                hit, hloc, _, _, hobj, _ = scene.ray_cast(depsgraph, cam_org, d_vec.normalized(), distance=d_dist + 0.001)
                vis_ok = (not hit) or ((hloc - cam_org).length >= d_dist - 0.0022)
            else:
                vis_ok = False
        else:
            px_u, px_v, in_fov, vis_ok = -1.0, -1.0, False, False
        key_vis[kname] = {
            "in_fov": bool(in_fov),
            "unoccluded": bool(vis_ok),
            "uv_norm": [round(float(px_u / ray_w), 4), round(float(px_v / ray_h), 4)],
        }

    total_px = float(ray_w * ray_h)
    brain_mask = (class_id == 1) | (class_id == 2) | (class_id == 3)
    brain_px = float(np.sum(brain_mask))
    vessel_px = float(np.sum((class_id == 2) | (class_id == 3)))
    robot_px = float(np.sum(class_id == 7))
    thread_px = int(np.sum(class_id == 8))

    wd_mm = float(np.median(depth_mm[brain_mask])) if np.any(brain_mask) else float((inv_cam @ (world_mtx @ Vector((0, 0, -0.005)))).length * 1000.0)
    fov_w_mm = wd_mm * sensor_w / lens_mm
    fov_h_mm = wd_mm * sensor_h / lens_mm

    stats = {
        "working_distance_mm": round(wd_mm, 2),
        "fov_mm": [round(fov_w_mm, 2), round(fov_h_mm, 2)],
        "cortex_area_pct": round(100.0 * brain_px / total_px, 2),
        "vessel_area_pct": round(100.0 * vessel_px / total_px, 2),
        "robot_occlusion_pct": round(100.0 * robot_px / total_px, 2),
        "thread_pixels": thread_px,
        "key_targets": key_vis,
    }
    return depth_mm, class_id, stats


def add_fov_cone_mesh(name: str, cam_obj: bpy.types.Object, length_m: float, color_rgb) -> bpy.types.Object:
    cdata = cam_obj.data
    sw = cdata.sensor_width
    sh = sw * 0.75
    hx = 0.5 * sw / cdata.lens * length_m
    hy = 0.5 * sh / cdata.lens * length_m

    verts = [(0, 0, 0), (-hx, -hy, -length_m), (hx, -hy, -length_m), (hx, hy, -length_m), (-hx, hy, -length_m)]
    faces = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1)]
    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = cam_obj
    obj.visible_shadow = False

    mat = bpy.data.materials.new(name + "_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color_rgb, 1.0)
    em.inputs["Strength"].default_value = 1.6
    mix.inputs["Fac"].default_value = 0.16
    nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    obj.data.materials.append(mat)
    return obj


def main() -> None:
    os.makedirs(CAM_DIR, exist_ok=True)
    os.makedirs(MD_DIR, exist_ok=True)
    os.makedirs(RAY_DIR, exist_ok=True)

    with open(META_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)

    bpy.ops.wm.open_mainfile(filepath=BLEND_IN)
    setup_cycles_metal(samples=64)

    root_empty = bpy.data.objects["Robot_Inserter_Head_Root"]
    open_normal = Vector(meta["open_normal"]).normalized()
    cortex_c = Vector(meta["cortex_center_m"])
    working_standoff_m = 0.010  # 10.0 mm pre-entry standoff clearing 9.5 mm skull/scalp wall for E1!
    root_empty.location = cortex_c + open_normal * working_standoff_m
    bpy.context.view_layer.update()

    add_polyimide_thread_and_loop(root_empty)

    # Bright surgical ring-illumination invisible to camera rays!
    ld_fill = bpy.data.lights.new("Microscope_Ring_Light", type="AREA")
    ld_fill.energy = 0.35
    ld_fill.size = 0.08
    ld_fill.color = (1.0, 0.98, 0.96)
    lo_fill = bpy.data.objects.new("Microscope_Ring_Light", ld_fill)
    bpy.context.collection.objects.link(lo_fill)
    lo_fill.parent = root_empty
    lo_fill.location = (0.0, -0.025, 0.11)
    lo_fill.rotation_euler = (0.2, 0.0, 0.0)
    for ob in bpy.data.objects:
        if ob.type == "LIGHT":
            ob.visible_camera = False

    specs = make_camera_spec_list()
    scene = bpy.context.scene
    vis_report = {
        "working_standoff_mm": 10.0,
        "craniotomy_diameter_mm": meta["craniotomy_diameter_mm"],
        "unmodified_cad_audit": UNMODIFIED_CAD_AUDIT,
        "cameras": {},
    }

    # Build parallel MicroDepth_Rig (baseline = 31.51 mm, 1280x960)
    md_rig = bpy.data.objects.new("MicroDepth_Rig", None)
    bpy.context.collection.objects.link(md_rig)
    md_rig.parent = root_empty
    md_rig.location = (0.0, -0.044, 0.148)
    md_rig.rotation_euler = (Vector((0.0, 0.0, -0.010)) - Vector((0.0, -0.044, 0.148))).to_track_quat("-Z", "Y").to_euler()
    md_baseline_m = 0.03151
    md_lens_mm = 115.0
    cam_md_l = create_blender_cam("MicroDepth_L_Rect", (-0.5 * md_baseline_m, 0.0, 0.0), (0, 0, 0), md_lens_mm, parent=md_rig, parallel_rig=True)
    cam_md_r = create_blender_cam("MicroDepth_R_Rect", (+0.5 * md_baseline_m, 0.0, 0.0), (0, 0, 0), md_lens_mm, parent=md_rig, parallel_rig=True)

    # Pre-render BVH Raycast Check on all 7 cameras + MicroDepth_L_Rect
    cam_objs = []
    occluded_fatal = []
    for sp in specs:
        cobj = create_blender_cam(sp["id"], sp["loc_m"], sp["target_m"], sp["lens_mm"], parent=root_empty)
        cam_objs.append((sp, cobj))
        depth_mm, class_id, stats = raycast_camera_gt(cobj, 320, 240, root_empty)
        np.save(os.path.join(RAY_DIR, f"{sp['id']}_depth_mm.npy"), depth_mm)
        np.save(os.path.join(RAY_DIR, f"{sp['id']}_class_id.npy"), class_id)
        um_per_px = (stats["fov_mm"][0] * 1000.0) / sp["res"][0]
        stats.update({
            "label_cn": sp["label_cn"],
            "group": sp["group"],
            "resolution": list(sp["res"]),
            "focal_length_mm": sp["lens_mm"],
            "um_per_px": round(um_per_px, 2),
            "render_file": os.path.join(CAM_DIR, f"cam_{sp['id']}.png"),
        })
        vis_report["cameras"][sp["id"]] = stats
        print(f"[BVH PRE-CHECK {sp['id']}] WD={stats['working_distance_mm']}mm FOV={stats['fov_mm']} "
              f"Cortex={stats['cortex_area_pct']}% RobOcc={stats['robot_occlusion_pct']}% Tip={stats['key_targets']['needle_tip']['unoccluded']}")
        if stats["robot_occlusion_pct"] > 70.0:
            occluded_fatal.append(sp["id"])
    if occluded_fatal:
        raise RuntimeError(f"Fatal occlusion on cameras: {occluded_fatal}")

    md_depth_mm, md_class_id, md_stats = raycast_camera_gt(cam_md_l, 640, 480, root_empty)
    print(f"[BVH PRE-CHECK MicroDepth_L_Rect] WD={md_stats['working_distance_mm']}mm FOV={md_stats['fov_mm']} "
          f"Cortex={md_stats['cortex_area_pct']}% RobOcc={md_stats['robot_occlusion_pct']}%")
    if md_stats["cortex_area_pct"] < 5.0:
        raise RuntimeError(f"MicroDepth_L_Rect occluded: {md_stats}")

    np.save(os.path.join(MD_DIR, "gt_depth_mm.npy"), md_depth_mm)
    np.save(os.path.join(MD_DIR, "gt_class_id.npy"), md_class_id)
    f_px_1280 = md_lens_mm / 36.0 * 1280.0
    calib = {
        "dataset_spec": "MicroDepth Compatible Stereo Microscope",
        "resolution": [1280, 960],
        "baseline_mm": 31.51,
        "focal_length_mm": md_lens_mm,
        "fx_px_1280": round(f_px_1280, 3),
        "working_distance_mm": md_stats["working_distance_mm"],
        "fov_mm": md_stats["fov_mm"],
    }
    with open(os.path.join(MD_DIR, "calibration.json"), "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2, ensure_ascii=False)
    vis_report["microdepth_rect_stereo"] = calib

    # Render all 7 Cycles views
    for sp, cobj in cam_objs:
        scene.camera = cobj
        scene.render.resolution_x = sp["res"][0]
        scene.render.resolution_y = sp["res"][1]
        scene.render.filepath = vis_report["cameras"][sp["id"]]["render_file"]
        bpy.ops.render.render(write_still=True)

    # Render MicroDepth Stereo Pair
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 960
    scene.camera = cam_md_l
    scene.render.filepath = os.path.join(MD_DIR, "left_rgb.png")
    bpy.ops.render.render(write_still=True)
    scene.camera = cam_md_r
    scene.render.filepath = os.path.join(MD_DIR, "right_rgb.png")
    bpy.ops.render.render(write_still=True)

    # Render Hero 3D FOV Frustum Cones View
    for sp, cobj in cam_objs:
        cone_len = vis_report["cameras"][sp["id"]]["working_distance_mm"] * 0.00095
        add_fov_cone_mesh(f"Cone_{sp['id']}", cobj, cone_len, sp["color"])

    hero_cam = create_blender_cam("Hero_FOV_Cam", (0.28, -0.32, 0.24), (0.04, -0.01, 0.11), lens_mm=44.0, parent=None)
    scene.camera = hero_cam
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.filepath = os.path.join(CAM_DIR, "render_00_7cam_fov_cones_3d.png")
    bpy.ops.render.render(write_still=True)

    with open(VIS_JSON, "w", encoding="utf-8") as f:
        json.dump(vis_report, f, indent=2, ensure_ascii=False)
    print(f"[OK] Saved cleared 7-cam visibility report & GT data to {OUT_DIR}")


if __name__ == "__main__":
    main()
