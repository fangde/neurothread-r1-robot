"""Polish View 2 emerald-green highlight detail & render 120-frame 360° Cycles Metal turntable."""

import math
import os
import subprocess
import bpy
from mathutils import Vector

BASE_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/paper_head_1to1"
BLEND_FILE = os.path.join(BASE_DIR, "neuralink_paper_head_1to1.blend")
RENDERS_DIR = os.path.join(BASE_DIR, "renders")
FRAMES_DIR = os.path.join(BASE_DIR, "_turntable_frames")
OUT_MP4 = os.path.join(BASE_DIR, "neuralink_paper_head_1to1_turntable.mp4")
FFMPEG = "/Users/fangdeliu/miniconda3/bin/ffmpeg"


def aim_camera(cam_obj, loc, target, lens_mm=78.0):
    cam_obj.location = Vector(loc)
    direction = Vector(target) - Vector(loc)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam_obj.data.type = "PERSP"
    cam_obj.data.lens = lens_mm


def main():
    bpy.ops.wm.open_mainfile(filepath=BLEND_FILE)
    scene = bpy.context.scene
    cam_obj = scene.camera
    bg_plane = bpy.data.objects.get("StudioBackdrop")
    bg_mat = bg_plane.data.materials[0] if bg_plane else None
    l_key = bpy.data.objects.get("KeyLight_Left")
    l_fill = bpy.data.objects.get("FillLight_Right")
    g_spots = [bpy.data.objects.get(n) for n in ("GreenLED_L1", "GreenLED_R1", "GreenLED_Wash") if bpy.data.objects.get(n)]

    # 1. Re-render View 2 (1920x1080 @ 96 samples) with crisp non-clipping 525 nm emerald lighting on (B)
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.cycles.samples = 96
    if bg_mat:
        bg_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.06, 0.065, 0.075, 1.0)
    if scene.world:
        scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.09, 0.10, 0.12, 1.0)
        scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.22
    if l_key:
        l_key.data.energy = 16.0
    if l_fill:
        l_fill.data.energy = 10.0
    energies = [0.75, 0.75, 0.28]
    for gs, en in zip(g_spots, energies):
        gs.hide_render = False
        gs.data.energy = en
    aim_camera(cam_obj, (0.008, -0.52, 0.052), (0.008, 0.0, 0.048), lens_mm=78.0)
    scene.render.filepath = os.path.join(RENDERS_DIR, "head_render_02_closeup_inset_match.png")
    bpy.ops.render.render(write_still=True)

    # 2. Render 120-frame (4.0 s @ 30 fps, 1280x720, 32 samples) 360° Turntable!
    os.makedirs(FRAMES_DIR, exist_ok=True)
    if bg_plane:
        bg_plane.hide_render = True
    if scene.world:
        scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.14, 0.16, 0.19, 1.0)
        scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.42
    if l_key:
        l_key.data.energy = 24.0
    if l_fill:
        l_fill.data.energy = 14.0
    for gs, en in zip(g_spots, [0.95, 0.95, 0.35]):
        gs.data.energy = en

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.cycles.samples = 32
    scene.render.image_settings.file_format = "PNG"

    n_frames = 120
    r_orbit = 1.38
    center = Vector((0.0, 0.015, 0.175))
    z_cam = 0.27
    for idx in range(n_frames):
        ang = -math.pi * 0.5 + 2.0 * math.pi * (idx / n_frames)
        loc = (r_orbit * math.cos(ang), r_orbit * math.sin(ang), z_cam)
        aim_camera(cam_obj, loc, center, lens_mm=70.0)
        scene.render.filepath = os.path.join(FRAMES_DIR, f"frame_{idx:04d}.png")
        bpy.ops.render.render(write_still=True)
        if idx % 30 == 0:
            print(f"[Turntable] Rendered frame {idx}/{n_frames}", flush=True)

    subprocess.run(
        [
            FFMPEG, "-v", "error", "-y",
            "-framerate", "30",
            "-i", os.path.join(FRAMES_DIR, "frame_%04d.png"),
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            OUT_MP4,
        ],
        check=True,
    )
    print("DONE encoding turntable MP4:", OUT_MP4, flush=True)


if __name__ == "__main__":
    main()
