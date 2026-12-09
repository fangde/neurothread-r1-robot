"""Build High-Precision Anatomical Skull (Ø23 mm Left M1 Opening), Folded Motor Cortex,
1:1 Neuralink N1 Implant (3-Tab Cap + Ti Puck + Gold Coil + S-Curved Ribbon),
and Lightweight MuJoCo-Ready 1:1 Paper Inserter Head Meshes (all in meters).
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
from typing import Dict, List, Tuple

import numpy as np

# Reuse exact 1:1 Paper Inserter Head OCP 8.0 builders
sys.path.insert(0, "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/paper_head_1to1")
import build_paper_head_cad as phc

from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.gp import gp_Pnt, gp_Trsf, gp_Vec

DEMO_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/mujoco_neuralink_demo_1to1"
MESH_DIR = os.path.join(DEMO_DIR, "meshes")
META_JSON = os.path.join(DEMO_DIR, "craniotomy_meta.json")


def write_binary_stl(tris: np.ndarray, path: str) -> None:
    """Write `(N, 3, 3)` float32 triangle vertices directly to binary STL."""
    tris = np.asarray(tris, dtype=np.float32)
    n_tri = len(tris)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    normals = np.cross(v1 - v0, v2 - v0)
    nrms = np.linalg.norm(normals, axis=1, keepdims=True)
    nrms[nrms < 1e-12] = 1.0
    normals = (normals / nrms).astype(np.float32)

    dt = np.dtype([
        ("normal", np.float32, (3,)),
        ("v0", np.float32, (3,)),
        ("v1", np.float32, (3,)),
        ("v2", np.float32, (3,)),
        ("attr", np.uint16),
    ])
    buf = np.zeros(n_tri, dtype=dt)
    buf["normal"] = normals
    buf["v0"] = v0
    buf["v1"] = v1
    buf["v2"] = v2
    buf["attr"] = 0

    with open(path, "wb") as fp:
        hdr = b"NeuroThread-R1 1:1 MuJoCo Mesh (meters)".ljust(80, b"\0")
        fp.write(hdr)
        fp.write(struct.pack("<I", n_tri))
        fp.write(buf.tobytes())
    print(f"[STL] {os.path.basename(path):34s} | {n_tri:6d} tris | {os.path.getsize(path)/1024:6.1f} KB", flush=True)


def export_ocp_shape_m(
    shape: TopoDS_Shape,
    path: str,
    deflection_mm: float = 0.25,
    angular_rad: float = 0.38,
    shift_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    if any(abs(s) > 1e-6 for s in shift_mm):
        tr = gp_Trsf()
        tr.SetTranslation(gp_Vec(*shift_mm))
        shape = BRepBuilderAPI_Transform(shape, tr, True).Shape()
    mesh = BRepMesh_IncrementalMesh(shape, deflection_mm, False, angular_rad, True)
    mesh.Perform()
    verts, tris = [], []
    v_off = 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trf = loc.Transformation()
            nb_v, nb_t = tri.NbNodes(), tri.NbTriangles()
            fv = np.zeros((nb_v, 3), dtype=np.float32)
            for i in range(1, nb_v + 1):
                p = tri.Node(i).Transformed(trf)
                fv[i - 1] = [p.X() * 0.001, p.Y() * 0.001, p.Z() * 0.001]
            verts.append(fv)
            rev = face.Orientation() == TopAbs_REVERSED
            for j in range(1, nb_t + 1):
                i1, i2, i3 = tri.Triangle(j).Get()
                a, b, c = i1 - 1, i2 - 1, i3 - 1
                if rev:
                    b, c = c, b
                tris.append([v_off + a, v_off + b, v_off + c])
            v_off += nb_v
        exp.Next()
    if not tris:
        raise RuntimeError(f"Empty triangulation for {path}")
    V = np.vstack(verts)
    T = np.asarray(tris, dtype=np.int32)
    write_binary_stl(V[T], path)


# ---------------------------------------------------------------------------
# 1. Anatomical Skull & Ø23.0 mm Left M1 Opening + Removable Bone Plug
# ---------------------------------------------------------------------------

def _skull_radius(u: np.ndarray) -> np.ndarray:
    """Anatomical human neurocranium radius along unit direction u = (x, y, z).
    Head frame (meters): +X = Patient Left, +Y = Cranial Vertex/Superior, +Z = Anterior/Nose.
    Base semi-axes: 76 mm lateral (152 mm biparietal), 94 mm AP, 73 mm craniocaudal-AP.
    Includes frontal bossing, slight temporal flattening, and occipital fullness.
    """
    x, y, z = u[..., 0], u[..., 1], u[..., 2]
    # Ellipsoid base
    rx, ry, rz = 0.076, 0.095, 0.074
    r_ell = 1.0 / np.sqrt((x / rx) ** 2 + (y / ry) ** 2 + (z / rz) ** 2)
    # Subtle anatomical shape modulation (wider parietal bosses around y~0.02, slightly flatter temples)
    parietal_bulge = 1.0 + 0.045 * np.exp(-((y + 0.20) ** 2) / 0.18) * (x ** 2)
    occipital_curve = 1.0 + 0.03 * np.clip(-y, 0.0, 1.0) * (1.0 - np.abs(z))
    return r_ell * parietal_bulge * occipital_curve


def build_anatomical_skull_brain_and_head() -> Dict:
    """Construct anatomical skull with razor-sharp Ø23.0 mm circular Left M1 craniotomy,
    matching Ø23.0 mm removable bone plug, folded precentral/postcentral cortex,
    branching red pial arteries, head skin/face, and sterile drape window.
    """
    # Exact Left Primary Motor Cortex (Precentral Gyrus Hand Knob) opening axis:
    # ~38 mm lateral (+X Patient Left), +10 mm anterior (+Z? Wait: let's keep patient supine:
    # +Y = Superior/Top of head, +Z = Anterior/Face, +X = Patient Left -> Wait!
    # For supine patient facing ceiling (+Z) with head vertex toward +Y:
    # Top of convexity (vertex) has normal toward +Z and +Y?
    # Let's place cranial center at (0,0,0):
    # Top of head vertex = +Y (y=+0.095), Forehead/Nose = +Z (z=+0.074), Occiput = -Z!
    # Wait: if Forehead/Face points toward +Z (ceiling) and Crown points toward +Y:
    # Then Precentral Gyrus (Motor Cortex) sits around 50 deg forward from Crown toward Forehead
    # -> that means Z is high (+0.058..+0.068 m) and Y is around +0.025..+0.040 m!
    # And Left Hand Knob is +36..+38 mm laterally (+X)!
    # Let's compute axis unit vector: nx ~ sin(26 deg)=0.438, ny ~ +0.18, nz ~ +0.880 (normalized):
    raw_ax = np.array([math.sin(math.radians(26.0)), 0.12, math.cos(math.radians(26.0))], dtype=np.float64)
    open_normal = raw_ax / np.linalg.norm(raw_ax)
    # Build orthonormal tangent frame (u_tan, v_tan, open_normal)
    tmp_y = np.array([0.0, 1.0, 0.0])
    u_tan = np.cross(tmp_y, open_normal)
    u_tan /= np.linalg.norm(u_tan)
    v_tan = np.cross(open_normal, u_tan)
    v_tan /= np.linalg.norm(v_tan)

    # Opening outer radius where skull outer surface meets open_normal
    r_surf_open = float(_skull_radius(open_normal))
    open_center = open_normal * r_surf_open
    r_hole = 0.0115  # Exact Ø23.0 mm radius (diameter = 23.0 mm!)
    bone_thick = 0.0075  # 7.5 mm cranial bone thickness
    # Angular radius of hole on spherical cap:
    beta_open = math.asin(r_hole / r_surf_open)
    beta_plug = beta_open * 0.965  # 0.4 mm craniotome kerf clearance

    def polar_grid_mesh(beta_vals: np.ndarray, n_az: int, r_scale: float = 1.0, offset_normal: float = 0.0, cap_flip: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        az = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False)
        pts = np.zeros((len(beta_vals), n_az, 3), dtype=np.float64)
        for ib, bt in enumerate(beta_vals):
            sb, cb = math.sin(bt), math.cos(bt)
            for ia, ph in enumerate(az):
                dir_v = cb * open_normal + sb * (math.cos(ph) * u_tan + math.sin(ph) * v_tan)
                rr = float(_skull_radius(dir_v)) * r_scale + offset_normal
                pts[ib, ia] = dir_v * rr
        tris = []
        for ib in range(len(beta_vals) - 1):
            for ia in range(n_az):
                ia2 = (ia + 1) % n_az
                p00, p01 = pts[ib, ia], pts[ib, ia2]
                p10, p11 = pts[ib + 1, ia], pts[ib + 1, ia2]
                # Cross (p01-p00) x (p10-p00) points along -open_normal (INWARD); flip for OUTWARD normal!
                if cap_flip:
                    tris.append([p00, p01, p10])
                    tris.append([p01, p11, p10])
                else:
                    tris.append([p00, p10, p01])
                    tris.append([p01, p10, p11])
        return pts, np.array(tris, dtype=np.float32)

    # A. Anatomical Skull with Ø23.0 mm M1 Opening
    n_az = 64
    betas_skull = np.linspace(beta_open, math.radians(122.0), 34)
    pts_out, tris_out = polar_grid_mesh(betas_skull, n_az, r_scale=1.0, offset_normal=0.0, cap_flip=False)
    pts_in, tris_in = polar_grid_mesh(betas_skull, n_az, r_scale=1.0, offset_normal=-bone_thick, cap_flip=True)

    # Stitch cylindrical Ø23.0 mm craniotomy wall at beta_open (index 0) and lower base rim (index -1)
    # Bore wall normal should point INWARD toward the opening axis (so viewable from above hole!)
    wall_tris = []
    for ia in range(n_az):
        ia2 = (ia + 1) % n_az
        o0, o1 = pts_out[0, ia], pts_out[0, ia2]
        i0, i1 = pts_in[0, ia], pts_in[0, ia2]
        wall_tris.append([o0, o1, i0])
        wall_tris.append([o1, i1, i0])
        bo0, bo1 = pts_out[-1, ia], pts_out[-1, ia2]
        bi0, bi1 = pts_in[-1, ia], pts_in[-1, ia2]
        wall_tris.append([bo0, bi0, bo1])
        wall_tris.append([bo1, bi0, bi1])

    skull_tris = np.vstack([tris_out, tris_in, np.array(wall_tris, dtype=np.float32)])
    write_binary_stl(skull_tris, os.path.join(MESH_DIR, "skull_cranium_with_m1_hole.stl"))

    # B. Removable Ø23.0 mm Circular Craniotomy Bone Plug
    betas_plug = np.linspace(0.002, beta_plug, 8)
    plug_o_pts, plug_out = polar_grid_mesh(betas_plug, n_az, offset_normal=0.0, cap_flip=False)
    plug_i_pts, plug_in = polar_grid_mesh(betas_plug, n_az, offset_normal=-bone_thick, cap_flip=True)
    plug_side = []
    c_top = open_center
    c_bot = open_center - open_normal * bone_thick
    for ia in range(n_az):
        ia2 = (ia + 1) % n_az
        o0, o1 = plug_o_pts[-1, ia], plug_o_pts[-1, ia2]
        i0, i1 = plug_i_pts[-1, ia], plug_i_pts[-1, ia2]
        plug_side.append([o0, i0, o1])
        plug_side.append([o1, i0, i1])
        plug_side.append([c_top, plug_o_pts[0, ia2], plug_o_pts[0, ia]])
        plug_side.append([c_bot, plug_i_pts[0, ia], plug_i_pts[0, ia2]])
    plug_tris = np.vstack([plug_out, plug_in, np.array(plug_side, dtype=np.float32)])
    write_binary_stl(plug_tris, os.path.join(MESH_DIR, "craniotomy_bone_plug.stl"))

    # C. Anatomical Head / Face / Brow / Nose / Chin / Neck below Sterile Hairline Window!
    # Seamless closed skin envelope with anatomical facial landmarks pointing toward +Z (supine ceiling)
    # and surgical hairline bevel cleanly meeting skull at beta = 35 deg around Left M1 opening!
    nu, nv = 46, 56
    uu = np.linspace(math.radians(33.0), math.radians(162.0), nu)
    vv = np.linspace(0.0, 2.0 * math.pi, nv, endpoint=False)
    head_pts = np.zeros((nu, nv, 3))
    for iu, bt in enumerate(uu):
        sb, cb = math.sin(bt), math.cos(bt)
        taper_in = min(1.0, iu / 3.0)  # Smooth 3-ring bevel from skull surface up to scalp thickness!
        for iv, ph in enumerate(vv):
            dir_v = cb * open_normal + sb * (math.cos(ph) * u_tan + math.sin(ph) * v_tan)
            x, y, z = dir_v[0], dir_v[1], dir_v[2]
            rr = float(_skull_radius(dir_v)) + 0.0038 * taper_in
            # Supine anatomy in head frame (+X=Left, +Y=Vertex/Crown, +Z=Anterior/Face):
            # Face extends inferiorly (y ~ -0.02..-0.10) on anterior (+Z > 0) side
            if y < 0.25 and z > 0.0:
                mid = math.exp(-((x * 3.8) ** 2))
                # Prominent nasal bridge & nose tip around y = -0.18..+0.02, z > 0.55
                nose = 0.024 * (z ** 2.4) * math.exp(-((y + 0.14) ** 2) / 0.032) * math.exp(-((x * 6.5) ** 2))
                # Bilateral supraorbital brow ridge around y ~ +0.08..+0.20
                brow = 0.008 * (z ** 2.0) * math.exp(-((y - 0.10) ** 2) / 0.015) * math.exp(-((x * 2.5) ** 2))
                # Orbital eye sockets tucked slightly under brow
                eye_l = -0.007 * (z ** 2.0) * math.exp(-((y + 0.02) ** 2) / 0.010) * math.exp(-(((x - 0.34) * 5.0) ** 2))
                eye_r = -0.007 * (z ** 2.0) * math.exp(-((y + 0.02) ** 2) / 0.010) * math.exp(-(((x + 0.34) * 5.0) ** 2))
                # Mandible / Chin around y = -0.45..-0.80, z > 0.2
                chin = 0.016 * (z ** 1.5) * math.exp(-((y + 0.52) ** 2) / 0.055) * mid
                rr += (nose + brow + eye_l + eye_r + chin) * taper_in
            # Bilateral ears around |x| > 0.85, y ~ -0.18, z ~ -0.10
            ear = 0.009 * math.exp(-(((abs(x) - 0.92) * 5.0) ** 2)) * math.exp(-((y + 0.20) ** 2) / 0.025) * math.exp(-((z + 0.05) ** 2) / 0.03)
            head_pts[iu, iv] = dir_v * (rr + ear * taper_in)
    face_tris = []
    for iu in range(nu - 1):
        for iv in range(nv):
            iv2 = (iv + 1) % nv
            p00, p01 = head_pts[iu, iv], head_pts[iu, iv2]
            p10, p11 = head_pts[iu + 1, iv], head_pts[iu + 1, iv2]
            # Outward normal winding
            face_tris.append([p00, p10, p01])
            face_tris.append([p01, p10, p11])
    c_neck = np.mean(head_pts[-1], axis=0)
    for iv in range(nv):
        iv2 = (iv + 1) % nv
        face_tris.append([c_neck, head_pts[-1, iv], head_pts[-1, iv2]])
    write_binary_stl(np.array(face_tris, dtype=np.float32), os.path.join(MESH_DIR, "head_face_skin.stl"))

    # Sterile Blue-Teal Surgical Drape Collar hugging outer perimeter (around neck & posterior crown ONLY, leaving face & Left M1 cranium clearly visible!)
    nu_d = 16
    uu_d = np.linspace(math.radians(48.0), math.radians(150.0), nu_d)
    drape_pts = np.zeros((nu_d, nv, 3))
    for iu, bt in enumerate(uu_d):
        sb, cb = math.sin(bt), math.cos(bt)
        taper_d = min(1.0, iu / 3.0)
        for iv, ph in enumerate(vv):
            dir_v = cb * open_normal + sb * (math.cos(ph) * u_tan + math.sin(ph) * v_tan)
            rr = float(_skull_radius(dir_v)) + 0.0052 * taper_d
            if dir_v[2] > 0.25 and dir_v[1] > -0.48:
                rr -= 0.008
            drape_pts[iu, iv] = dir_v * rr
    drape_tris = []
    for iu in range(nu_d - 1):
        for iv in range(nv):
            iv2 = (iv + 1) % nv
            p00, p01 = drape_pts[iu, iv], drape_pts[iu, iv2]
            p10, p11 = drape_pts[iu + 1, iv], drape_pts[iu + 1, iv2]
            drape_tris.append([p00, p10, p01])
            drape_tris.append([p01, p10, p11])
    write_binary_stl(np.array(drape_tris, dtype=np.float32), os.path.join(MESH_DIR, "sterile_drape_window.stl"))

    # D. Realistic Folded Motor Cortex (Precentral Gyrus & Sulci directly beneath Ø23 mm M1 Opening!)
    def cortex_height_local(u_m: float, v_m: float) -> float:
        """Surface offset (meters along open_normal) relative to cortical top beneath skull."""
        # Sinusoidal precentral & postcentral gyri + meandering central sulcus!
        s_warp = v_m + 0.0022 * math.sin(u_m * 180.0)
        gyri = -0.0028 * (0.5 - 0.5 * math.cos(u_m * 420.0 + 0.9 * math.sin(v_m * 280.0)))
        sulcus = -0.0038 * math.exp(-((s_warp - 0.0015) ** 2) / (0.0022 ** 2))
        fine_fold = 0.0005 * math.sin(u_m * 850.0) * math.cos(v_m * 750.0)
        return gyri + sulcus + fine_fold

    # Build thick hemispherical brain mass inside cranium (~10.0 mm recessed from outer bone at opening -> clean 2.5 mm CSF/dural gap below bone inner table!)
    b_betas = np.linspace(0.001, math.radians(110.0), 46)
    b_az = 72
    brain_pts = np.zeros((len(b_betas), b_az, 3))
    cortex_base_depth = 0.0102  # 10.2 mm below outer skull table (7.5 mm bone + 2.7 mm subarachnoid/pial rim)
    for ib, bt in enumerate(b_betas):
        sb, cb = math.sin(bt), math.cos(bt)
        for ia, ph in enumerate(np.linspace(0.0, 2.0 * math.pi, b_az, endpoint=False)):
            dir_v = cb * open_normal + sb * (math.cos(ph) * u_tan + math.sin(ph) * v_tan)
            u_m = r_surf_open * bt * math.cos(ph)
            v_m = r_surf_open * bt * math.sin(ph)
            fold = cortex_height_local(u_m, v_m)
            rr = float(_skull_radius(dir_v)) - cortex_base_depth + fold
            brain_pts[ib, ia] = dir_v * rr

    brain_tris = []
    c_brain_top = open_normal * (r_surf_open - cortex_base_depth + cortex_height_local(0.0, 0.0))
    for ia in range(b_az):
        ia2 = (ia + 1) % b_az
        brain_tris.append([c_brain_top, brain_pts[0, ia2], brain_pts[0, ia]])
    for ib in range(len(b_betas) - 1):
        for ia in range(b_az):
            ia2 = (ia + 1) % b_az
            p00, p01 = brain_pts[ib, ia], brain_pts[ib, ia2]
            p10, p11 = brain_pts[ib + 1, ia], brain_pts[ib + 1, ia2]
            brain_tris.append([p00, p10, p01])
            brain_tris.append([p01, p10, p11])
    write_binary_stl(np.array(brain_tris, dtype=np.float32), os.path.join(MESH_DIR, "folded_motor_cortex.stl"))

    # E. Branching Red Cortical Pial Arteries & Vessel-Free 8 Thread Target Sites inside Ø23 mm Window!
    def surface_pt(u_m: float, v_m: float, lift_m: float = 0.00025) -> Tuple[float, float, float]:
        r_ang = math.sqrt(u_m * u_m + v_m * v_m)
        bt = r_ang / r_surf_open
        ph = math.atan2(v_m, u_m)
        dir_v = math.cos(bt) * open_normal + math.sin(bt) * (math.cos(ph) * u_tan + math.sin(ph) * v_tan)
        rr = float(_skull_radius(dir_v)) - cortex_base_depth + cortex_height_local(u_m, v_m) + lift_m
        p = dir_v * rr
        return (float(p[0]), float(p[1]), float(p[2]))

    # 3 curved branching vessels across the cortical window (hugging surface cleanly!)
    vessel_paths = [
        ([(-0.014, 0.0052), (-0.006, 0.0038), (0.003, 0.0020), (0.014, 0.0018)], 0.36),
        ([(-0.006, 0.0038), (-0.001, 0.0072), (0.006, 0.0105)], 0.26),
        ([(-0.014, -0.0048), (-0.004, -0.0034), (0.005, -0.0050), (0.014, -0.0065)], 0.34),
        ([(0.002, -0.0038), (0.008, -0.0016), (0.014, 0.0004)], 0.24),
    ]
    vessel_shapes = []
    for uv_pts, rad_mm in vessel_paths:
        pts_3d = [surface_pt(u_m, v_m, lift_m=0.00042) for u_m, v_m in uv_pts]
        pts_mm = [(p[0] * 1000.0, p[1] * 1000.0, p[2] * 1000.0) for p in pts_3d]
        vessel_shapes.append(phc.cable_bezier(pts_mm, rad_mm, n_steps=12))
    export_ocp_shape_m(phc.make_compound(vessel_shapes), os.path.join(MESH_DIR, "cortical_arteries.stl"), deflection_mm=0.22)

    # 8 Clean Avascular Cortical Thread Target Points (u_mm, v_mm) inside Ø23 mm window (clear of arteries by >1.8 mm!)
    targets_uv_mm = [
        (-5.8,  1.2),
        (-2.2,  0.4),
        ( 2.8,  5.6),
        ( 6.4,  4.8),
        (-5.5, -1.5),
        (-1.8, -1.8),
        ( 3.2, -1.2),
        ( 6.8, -3.5),
    ]
    thread_targets_m = []
    for idx, (um, vm) in enumerate(targets_uv_mm):
        p_surf = surface_pt(um * 0.001, vm * 0.001, lift_m=0.0)
        p_deep = surface_pt(um * 0.001, vm * 0.001, lift_m=-0.0035)  # 3.5 mm deep cortical implant
        thread_targets_m.append({
            "index": idx + 1,
            "uv_mm": [um, vm],
            "surface_xyz_m": [round(x, 6) for x in p_surf],
            "deep_xyz_m": [round(x, 6) for x in p_deep],
        })

    return {
        "open_center_m": [round(float(x), 6) for x in open_center],
        "open_normal": [round(float(x), 6) for x in open_normal],
        "u_tan": [round(float(x), 6) for x in u_tan],
        "v_tan": [round(float(x), 6) for x in v_tan],
        "craniotomy_diameter_mm": 23.0,
        "bone_thickness_mm": 7.5,
        "normal_tilt_deg": 26.0,
        "cortex_surface_center_m": [round(float(x), 6) for x in surface_pt(0.0, 0.0, 0.0)],
        "thread_targets": thread_targets_m,
    }


# ---------------------------------------------------------------------------
# 2. Exact 1:1 Neuralink N1 Implant & S-Curved Polyimide Ribbon (exploded.png!)
# ---------------------------------------------------------------------------

def build_n1_implant_meshes() -> None:
    """N1 local frame (mm):
    Center of Ø23 mm cylindrical puck at Z = -5.5..+2.0 mm, flush cranial bone rim at Z = 0.0 mm!
    Outer white flange cap sits Z = +0.0..+3.2 mm flush over the skull opening with 3 radial screw ears (120 deg).
    Gold inductive coil ring at Z = -1.2..-0.2 mm & chamfered rim visible around Ø21 mm.
    Wide S-curved polyimide ribbon exits at Z = -5.5 mm along -X/+Z/downward curve cleanly into cortex!
    """
    # A. White Domed Outer Flange Cap (Ø24.6 mm flange lip + 3 triangular radial screw ears @ 0, 120, 240 deg)
    cap_main = phc.cyl_z(12.3, 2.2, 0.0, 0.0, 1.1)
    cap_dome = phc.cyl_z(10.8, 1.2, 0.0, 0.0, 2.4)
    ears = [cap_main, cap_dome]
    screw_holes = []
    for k in range(3):
        ang = math.radians(k * 120.0 + 30.0)
        ca, sa = math.cos(ang), math.sin(ang)
        # Trapezoidal radial tab extending out to R = 16.4 mm with rounded boss at R = 14.5 mm
        p_mid = (11.5 * ca, 11.5 * sa, 0.8)
        p_tip = (14.4 * ca, 14.4 * sa, 0.8)
        tab_arm = phc.box_centered(6.5, 5.4, 1.6, 0, 0, 0)
        # Orient radial tab cleanly
        tab_arm = phc.transform_to_frame(phc.box_centered(5.4, 1.6, 6.2, 0, 0, 0), (11.8 * ca, 11.8 * sa, 0.8), (ca, sa, 0.0), (0, 0, 1))
        tab_boss = phc.cyl_z(2.8, 1.6, 14.4 * ca, 14.4 * sa, 0.8)
        ears.extend([tab_arm, tab_boss])
        screw_holes.append(phc.cyl_z(1.05, 4.0, 14.4 * ca, 14.4 * sa, 0.8))

    flange_cap = phc.cut_seq(phc.fuse_seq(ears), screw_holes)
    export_ocp_shape_m(flange_cap, os.path.join(MESH_DIR, "n1_white_flange_cap.stl"), deflection_mm=0.14)

    # B. Hermetic Dark Titanium Puck (Ø23.0 mm x 7.5 mm)
    puck = phc.cyl_z(11.4, 7.2, 0.0, 0.0, -3.5)
    puck_step = phc.cyl_z(10.2, 1.0, 0.0, 0.0, -7.2)
    export_ocp_shape_m(phc.fuse_seq([puck, puck_step]), os.path.join(MESH_DIR, "n1_titanium_puck.stl"), deflection_mm=0.14)

    # C. Gold Inductive Charging Coil Ring (seen at bottom/perimeter bevel & cutaway look)
    coil_outer = phc.cyl_z(11.6, 0.9, 0.0, 0.0, -0.3)
    coil_inner = phc.cyl_z(9.0, 2.0, 0.0, 0.0, -0.3)
    coil_ring = phc.cut_seq(coil_outer, [coil_inner])
    # Add concentric inductive loop detail at bottom rim
    coil_bot_o = phc.cyl_z(10.5, 0.7, 0.0, 0.0, -7.0)
    coil_bot_i = phc.cyl_z(7.5, 2.0, 0.0, 0.0, -7.0)
    coil_bot = phc.cut_seq(coil_bot_o, [coil_bot_i])
    export_ocp_shape_m(phc.fuse_seq([coil_ring, coil_bot]), os.path.join(MESH_DIR, "n1_inductive_coil.stl"), deflection_mm=0.12)

    # D. Wide S-Curved Flexible Polyimide Ribbon exiting tangentially into craniotomy edge (exploded.png signature!)
    # Runs along +X (craniotomy +u axis toward opening) in crisp S-wave!
    s_pts = [
        (7.5,  0.0, -5.8),
        (11.5, 0.0, -6.2),
        (14.5, 0.0, -8.5),
        (19.0, 0.0, -10.2),
        (24.0, 0.0, -10.5),
    ]
    # Build S-ribbon via extruding S-curve profile along Y = [-3.4, +3.4] mm (width = 6.8 mm!)
    s_dense = phc._eval_bezier(s_pts, n_steps=20)
    # Construct thick ribbon mesh segments with clean boxes/prisms rotated along X-Z
    s_segs = []
    for k in range(len(s_dense) - 1):
        p0, p1 = np.array(s_dense[k]), np.array(s_dense[k + 1])
        d = p1 - p0
        L = float(np.linalg.norm(d))
        if L < 1e-4:
            continue
        mid = 0.5 * (p0 + p1)
        t_hat = d / L
        seg = phc.transform_to_frame(phc.box_centered(0.32, 6.8, L + 0.12, 0, 0, 0), tuple(mid), tuple(t_hat), (1, 0, 0))
        s_segs.append(seg)
    fan = phc.box_centered(4.0, 7.6, 0.34, 25.5, 0.0, -10.5)
    s_segs.append(fan)
    export_ocp_shape_m(phc.make_compound(s_segs), os.path.join(MESH_DIR, "n1_ribbon_base.stl"), deflection_mm=0.10)

    # E. Low-profile Titanium Bone Screw (Ø1.7 x 4.2 mm shaft + Ø3.0 mm head)
    s_shaft = phc.cyl_z(0.85, 4.2, 0.0, 0.0, -2.1)
    s_head = phc.cyl_z(1.55, 0.9, 0.0, 0.0, 0.45)
    screw = phc.fuse_seq([s_shaft, s_head])
    export_ocp_shape_m(screw, os.path.join(MESH_DIR, "n1_bone_screw.stl"), deflection_mm=0.08)


# ---------------------------------------------------------------------------
# 3. Export Lightweight MuJoCo Meshes of Our Exact 1:1 Paper Head + R1 Column Shroud
# ---------------------------------------------------------------------------

def build_paper_head_for_mujoco() -> None:
    needle_shift = (-0.55, 0.46, -0.38)

    # 1. Stationary Head Frame (H02..H08, excluding plunging cartridge H01!)
    ab_stat = phc.AssemblyBuilder()
    phc.build_h02_sensor_yoke(ab_stat)
    phc.build_h03_light_modules(ab_stat)
    phc.build_h04_needle_motor(ab_stat)
    phc.build_h05_needle_cameras(ab_stat)
    phc.build_h06_wide_camera(ab_stat)
    phc.build_h07_stereo_cameras(ab_stat)
    phc.build_h08_backplate_and_chains(ab_stat)

    for mkey, shps in ab_stat.by_mat.items():
        comp = phc.make_compound(shps)
        if mkey == "mat_black_cable_chain":
            defl, ang = 1.60, 1.05
        elif mkey == "mat_stainless_steel":
            defl, ang = 0.25, 0.50
        else:
            defl, ang = 0.38, 0.50
        export_ocp_shape_m(comp, os.path.join(MESH_DIR, f"head_{mkey}.stl"), deflection_mm=defl, angular_rad=ang, shift_mm=needle_shift)

    # 2. Articulated J6 Plunging Cartridge H01 (A) + Twin Cannulas & Needle/Pincher
    ab_cart = phc.AssemblyBuilder()
    phc.build_h01_cartridge(ab_cart, exact_micron_scale=False)
    export_ocp_shape_m(phc.make_compound(ab_cart.by_mat["mat_dark_titanium_cartridge"]), os.path.join(MESH_DIR, "head_cart_plate.stl"), deflection_mm=0.06, angular_rad=0.35, shift_mm=needle_shift)
    export_ocp_shape_m(phc.make_compound(ab_cart.by_mat["mat_stainless_steel"]), os.path.join(MESH_DIR, "head_cart_needle.stl"), deflection_mm=0.04, angular_rad=0.35, shift_mm=needle_shift)

    # 3. Sleek Clinical R1 Column Support Arm behind the open 1:1 Paper Head (doesn't occlude head!)
    cowl = phc.box_centered(120.0, 56.0, 210.0, 0.0, 82.0, 155.0)
    upper_dome = phc.cyl_between((0.0, 82.0, 255.0), (0.0, 118.0, 255.0), 58.0)
    shroud = phc.fuse_seq([cowl, upper_dome])
    export_ocp_shape_m(shroud, os.path.join(MESH_DIR, "r1_white_shroud.stl"), deflection_mm=0.60, shift_mm=needle_shift)

    # Blue Neuralink trim stripe along arm sleeve
    trim = phc.box_centered(124.0, 6.0, 180.0, 0.0, 55.0, 155.0)
    export_ocp_shape_m(trim, os.path.join(MESH_DIR, "r1_blue_trim.stl"), deflection_mm=0.50, shift_mm=needle_shift)


def main() -> None:
    os.makedirs(MESH_DIR, exist_ok=True)
    meta = build_anatomical_skull_brain_and_head()
    build_n1_implant_meshes()
    build_paper_head_for_mujoco()

    with open(META_JSON, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)
    print("Saved craniotomy metadata ->", META_JSON, flush=True)
    print("Craniotomy center (m):", meta["open_center_m"], "| Normal:", meta["open_normal"], flush=True)
    print("ALL MuJoCo 1:1 meshes generated cleanly!", flush=True)


if __name__ == "__main__":
    main()
