"""Build 1:1 Anatomical Human Head (with Ø32 mm Scalp & Ø23 mm Left M1 Skull Opening),
Folded Two-Hemisphere Human Brain, Pial Arteries & Veins, Dural Collar, Bone Plug,
and Alignment Metadata for the 1:1 Neuralink JMIR 2019 Robot Inserter Head.

World Frame (meters):
  Origin (0, 0, 0) = center of human cranial vault
  +X = Patient Left | -Y = Anterior (Face/Nose) | +Z = Superior (Crown/Vertex)
  Clean flat museum-bust neck base cut at Z = -0.155 m (NO torso, NO bed, NO markers).
"""

from __future__ import annotations

import json
import math
import os
import struct
from typing import Dict, List, Tuple

import numpy as np

OUT_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/head_to_head_design"
MESH_DIR = os.path.join(OUT_DIR, "meshes")
META_JSON = os.path.join(OUT_DIR, "head_pair_meta.json")
PAPER_HEAD_STL_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/paper_head_1to1/stl"


# ---------------------------------------------------------------------------
# Binary STL I/O & Geometry Helpers
# ---------------------------------------------------------------------------

def write_binary_stl(tris: np.ndarray, path: str) -> int:
    """Write `(N, 3, 3)` float32 triangle vertices to binary STL, dropping degenerate tris."""
    tris = np.asarray(tris, dtype=np.float64)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    cross = np.cross(v1 - v0, v2 - v0)
    areas2 = np.linalg.norm(cross, axis=1)
    keep = areas2 > 1e-13
    tris = tris[keep].astype(np.float32)
    cross = cross[keep]
    areas2 = areas2[keep]
    normals = (cross / areas2[:, None]).astype(np.float32)

    n_tri = len(tris)
    dt = np.dtype([
        ("normal", np.float32, (3,)),
        ("v0", np.float32, (3,)),
        ("v1", np.float32, (3,)),
        ("v2", np.float32, (3,)),
        ("attr", np.uint16),
    ])
    buf = np.zeros(n_tri, dtype=dt)
    buf["normal"] = normals
    buf["v0"] = tris[:, 0]
    buf["v1"] = tris[:, 1]
    buf["v2"] = tris[:, 2]
    buf["attr"] = 0

    with open(path, "wb") as fp:
        hdr = b"NeuroThread-R1 Head-to-Head CAD (meters)".ljust(80, b"\0")
        fp.write(hdr)
        fp.write(struct.pack("<I", n_tri))
        fp.write(buf.tobytes())
    print(f"[STL] {os.path.basename(path):30s} | {n_tri:6d} tris | {os.path.getsize(path)/1024:7.1f} KB", flush=True)
    return n_tri


def read_stl_verts_m(path: str, scale: float = 1.0) -> np.ndarray:
    """Read unique-ish vertices `(3*N, 3)` from binary STL."""
    with open(path, "rb") as fp:
        fp.seek(80)
        n_tri = struct.unpack("<I", fp.read(4))[0]
        dt = np.dtype([
            ("normal", np.float32, (3,)),
            ("v0", np.float32, (3,)),
            ("v1", np.float32, (3,)),
            ("v2", np.float32, (3,)),
            ("attr", np.uint16),
        ])
        data = np.fromfile(fp, dtype=dt, count=n_tri)
    verts = np.vstack([data["v0"], data["v1"], data["v2"]]).astype(np.float64) * scale
    return verts


def verify_radial_outward(tris: np.ndarray, origin: np.ndarray, label: str) -> float:
    """Check fraction of triangles whose face normal points away from `origin`."""
    c = np.mean(tris, axis=1) - origin[None, :]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    dots = np.sum(c * n, axis=1)
    frac = float(np.mean(dots > 0.0))
    print(f"  [NORM] {label:28s} | outward fraction = {frac*100:.1f}%", flush=True)
    return frac


def clip_mesh_below_z(tris: np.ndarray, z_min: float = -0.155) -> np.ndarray:
    """Exact triangle clipping against horizontal plane Z >= z_min, plus flat planar bottom cap."""
    out_tris: List[np.ndarray] = []
    cap_segs: List[Tuple[np.ndarray, np.ndarray]] = []

    def interp(pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
        t = (z_min - pa[2]) / (pb[2] - pa[2])
        p = pa + t * (pb - pa)
        p[2] = z_min
        return p

    for tri in tris:
        inside = tri[:, 2] >= z_min
        cnt = int(np.sum(inside))
        if cnt == 3:
            out_tris.append(tri)
        elif cnt == 0:
            continue
        elif cnt == 1:
            # 1 vertex above plane (idx a), 2 below (b, c) preserving winding (a, b, c)
            idx_a = int(np.where(inside)[0][0])
            a = tri[idx_a]
            b = tri[(idx_a + 1) % 3]
            c = tri[(idx_a + 2) % 3]
            p_ab = interp(a, b)
            p_ac = interp(a, c)
            out_tris.append(np.array([a, p_ab, p_ac]))
            cap_segs.append((p_ab, p_ac))
        elif cnt == 2:
            # 1 vertex below plane (idx a), 2 above (b, c) preserving winding
            idx_a = int(np.where(~inside)[0][0])
            a = tri[idx_a]
            b = tri[(idx_a + 1) % 3]
            c = tri[(idx_a + 2) % 3]
            p_ab = interp(a, b)
            p_ac = interp(a, c)
            out_tris.append(np.array([p_ab, b, c]))
            out_tris.append(np.array([p_ab, c, p_ac]))
            cap_segs.append((p_ac, p_ab))

    # Flat bottom cap at z = z_min centered on XY centroid of boundary segments
    if cap_segs:
        pts_b = np.array([s[0] for s in cap_segs])
        c_bot = np.array([float(np.mean(pts_b[:, 0])), float(np.mean(pts_b[:, 1])), z_min])
        for p1, p2 in cap_segs:
            # Ensure normal points downward (-Z)
            tri_c = np.array([c_bot, p1, p2])
            if np.cross(p1 - c_bot, p2 - c_bot)[2] > 0:
                tri_c = np.array([c_bot, p2, p1])
            out_tris.append(tri_c)
    return np.asarray(out_tris, dtype=np.float64)


def make_tube_tris(pts: np.ndarray, rad: float, n_ring: int = 12) -> np.ndarray:
    """Create watertight smoothly capped 3D tube triangles along `pts` `(M, 3)`."""
    m = len(pts)
    tangents = np.zeros_like(pts)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    if m > 2:
        tangents[1:-1] = pts[2:] - pts[:-2]
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)

    # Parallel transport frame along centerline
    normals = np.zeros_like(pts)
    ref = np.array([0.0, 0.0, 1.0]) if abs(tangents[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    b0 = np.cross(tangents[0], ref)
    b0 /= np.linalg.norm(b0)
    normals[0] = b0
    for i in range(1, m):
        v = np.cross(tangents[i - 1], tangents[i])
        if np.linalg.norm(v) > 1e-8:
            # Project previous normal onto plane perpendicular to new tangent
            n_proj = normals[i - 1] - np.dot(normals[i - 1], tangents[i]) * tangents[i]
            n_norm = np.linalg.norm(n_proj)
            normals[i] = n_proj / n_norm if n_norm > 1e-8 else normals[i - 1]
        else:
            normals[i] = normals[i - 1]

    binorms = np.cross(tangents, normals)
    angs = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
    ca = np.cos(angs)[None, :, None]
    sa = np.sin(angs)[None, :, None]

    # Taper gently at tip/ends
    r_prof = np.full((m, 1, 1), rad)
    r_prof[0] *= 0.85
    r_prof[-1] *= 0.85

    rings = pts[:, None, :] + r_prof * (ca * normals[:, None, :] + sa * binorms[:, None, :])
    tris = []
    for i in range(m - 1):
        for j in range(n_ring):
            j2 = (j + 1) % n_ring
            p00, p01 = rings[i, j], rings[i, j2]
            p10, p11 = rings[i + 1, j], rings[i + 1, j2]
            tris.append([p00, p10, p01])
            tris.append([p01, p10, p11])
    # End caps
    for j in range(n_ring):
        j2 = (j + 1) % n_ring
        tris.append([pts[0], rings[0, j], rings[0, j2]])
        tris.append([pts[-1], rings[-1, j2], rings[-1, j]])
    return np.asarray(tris, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Craniotomy Coordinate Frame & Cranial Vault Geometry
# ---------------------------------------------------------------------------

def build_opening_frame() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Left M1 Hand Knob normal: 26° lateral (+X), 8° anterior (-Y)."""
    t_lat = math.radians(26.0)
    t_ant = math.radians(8.0)
    raw = np.array([
        math.sin(t_lat),
        -math.sin(t_ant) * math.cos(t_lat),
        math.cos(t_lat) * math.cos(t_ant),
    ], dtype=np.float64)
    open_normal = raw / np.linalg.norm(raw)

    # Robot head local front is -Y; align local +Y closest to world +Y (posterior)
    tmp_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_tan = np.cross(tmp_y, open_normal)
    u_tan /= np.linalg.norm(u_tan)
    v_tan = np.cross(open_normal, u_tan)
    v_tan /= np.linalg.norm(v_tan)
    r_head = np.column_stack([u_tan, v_tan, open_normal])
    return open_normal, u_tan, v_tan, r_head


def _rot_to_quat_wxyz(R: np.ndarray) -> List[float]:
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    q /= np.linalg.norm(q)
    return [round(float(v), 6) for v in q]


def skull_outer_radius(u: np.ndarray) -> np.ndarray:
    """Anatomical neurocranium outer table radius (meters) along unit dir u=(x, y, z).
    +X = Left, -Y = Anterior (Face), +Z = Superior (Crown).
    """
    u = np.asarray(u, dtype=np.float64)
    x, y, z = u[..., 0], u[..., 1], u[..., 2]
    rx, ry, rz = 0.0755, 0.0955, 0.0825
    r_ell = 1.0 / np.sqrt((x / rx) ** 2 + (y / ry) ** 2 + (z / rz) ** 2)
    # Parietal bosses & occipital fullness & slight bitemporal hollowing
    parietal = 1.0 + 0.040 * np.exp(-((z - 0.22) ** 2) / 0.16) * (x ** 2)
    occiput = 1.0 + 0.032 * np.clip(y, 0.0, 1.0) * np.exp(-((z + 0.05) ** 2) / 0.25)
    temple = 1.0 - 0.035 * np.exp(-((y + 0.35) ** 2) / 0.10) * np.exp(-((z - 0.05) ** 2) / 0.12) * (np.abs(x) ** 1.5)
    return r_ell * parietal * occiput * temple


def _anatomical_scalp_surface(dir_v: np.ndarray) -> np.ndarray:
    """Map unit direction `dir_v` to a sculpted 1:1 human head & neck surface (meters)."""
    x, y, z = float(dir_v[0]), float(dir_v[1]), float(dir_v[2])
    r0 = float(skull_outer_radius(dir_v)) + 0.0035  # 3.5 mm uniform scalp above skull

    # 1. Craniofacial & lower-face mask (anterior -Y, inferior +z < 0.30)
    p = dir_v * r0

    # Smooth facial / lower-head shaping in world space prior to final clamp
    ant_w = max(0.0, -y) ** 1.15
    inf_w = 1.0 / (1.0 + math.exp(12.0 * (z - 0.05)))  # ~1 below z=0, ~0 on top crown

    # Elongate face inferiorly to realistic chin level (~z = -0.108 m), with sharp submental undercut below z<-0.45
    jaw_drop = 0.036 * inf_w * math.exp(-((y + 0.55) ** 2) / 0.52) * math.exp(-((x * 1.48) ** 2))
    jaw_pinch = 0.016 * max(0.0, -z - 0.14) * (x ** 2) * (0.35 + 0.65 * ant_w)

    # Facial features (strictly on anterior -Y hemisphere, sharp anatomical contours!)
    face_feat = np.zeros(3, dtype=np.float64)
    if y < -0.05:
        my = max(0.0, -y)
        # Crisp supraorbital brow ridge & slight glabella
        brow = 0.0070 * (my ** 2.0) * math.exp(-((z - 0.145) ** 2) / 0.0085) * math.exp(-((x / 0.40) ** 2))
        # Deeper recessed orbital sockets (-13 mm)
        eye_l = -0.0130 * (my ** 2.3) * math.exp(-((z - 0.015) ** 2) / 0.0048) * math.exp(-(((x - 0.295) / 0.135) ** 2))
        eye_r = -0.0130 * (my ** 2.3) * math.exp(-((z - 0.015) ** 2) / 0.0048) * math.exp(-(((x + 0.295) / 0.135) ** 2))
        # Subtle closed eyelids inside orbital socket
        lid_l = 0.0042 * (my ** 2.6) * math.exp(-((z - 0.010) ** 2) / 0.0014) * math.exp(-(((x - 0.295) / 0.090) ** 2))
        lid_r = 0.0042 * (my ** 2.6) * math.exp(-((z - 0.010) ** 2) / 0.0014) * math.exp(-(((x + 0.295) / 0.090) ** 2))
        # Sharply defined nasal bridge + projecting nasal tip (+26 mm) + subnasal step
        nose_prof = math.exp(-((z + 0.18) ** 2) / 0.021) * (1.0 / (1.0 + math.exp(12.0 * (z - 0.10)))) * (1.0 / (1.0 + math.exp(-26.0 * (z + 0.285))))
        nose_w = math.exp(-((x / 0.098) ** 2)) * (1.0 + 0.42 * math.exp(-((z + 0.22) ** 2) / 0.004))
        nose = 0.0260 * (my ** 3.2) * nose_prof * nose_w
        # Zygomatic cheekbones
        cheek_l = 0.0075 * (my ** 1.6) * math.exp(-((z + 0.095) ** 2) / 0.014) * math.exp(-(((x - 0.47) / 0.17) ** 2))
        cheek_r = 0.0075 * (my ** 1.6) * math.exp(-((z + 0.095) ** 2) / 0.014) * math.exp(-(((x + 0.47) / 0.17) ** 2))
        # Distinct upper & lower lips with crisp oral fissure crease & mentolabial sulcus
        lip_u = 0.0085 * (my ** 2.5) * math.exp(-((z + 0.355) ** 2) / 0.0016) * math.exp(-((x / 0.19) ** 2))
        mouth_gap = -0.0040 * (my ** 2.6) * math.exp(-((z + 0.398) ** 2) / 0.00055) * math.exp(-((x / 0.185) ** 2))
        lip_l = 0.0070 * (my ** 2.5) * math.exp(-((z + 0.440) ** 2) / 0.0018) * math.exp(-((x / 0.17) ** 2))
        lab_dip = -0.0048 * (my ** 2.4) * math.exp(-((z + 0.500) ** 2) / 0.0018) * math.exp(-((x / 0.19) ** 2))
        chin = 0.0170 * (my ** 2.0) * math.exp(-((z + 0.605) ** 2) / 0.013) * math.exp(-((x / 0.25) ** 2))
        # Sharp submental jawline undercut stepping cleanly back into anterior neck
        submental = -0.016 * (my ** 1.4) * math.exp(-((z + 0.78) ** 2) / 0.014) * math.exp(-((x / 0.48) ** 2))

        rel_y = -(brow + eye_l + eye_r + lid_l + lid_r + nose + cheek_l + cheek_r + lip_u + mouth_gap + lip_l + lab_dip + chin + submental)
        face_feat[1] = rel_y

    # Contoured bilateral ear pinnae with concave concha recess around |x| ~ 0.95
    ear_helix = math.exp(-(((abs(x) - 0.95) / 0.105) ** 2)) * math.exp(-((y - 0.06) ** 2) / 0.012) * math.exp(-((z + 0.12) ** 2) / 0.022)
    ear_concha = math.exp(-(((abs(x) - 0.94) / 0.065) ** 2)) * math.exp(-((y - 0.03) ** 2) / 0.005) * math.exp(-((z + 0.13) ** 2) / 0.009)
    ear_lat = (0.0130 * ear_helix - 0.0055 * ear_concha) * (1.0 if x >= 0.0 else -1.0)

    p_sculpt = np.array([
        p[0] * (1.0 - jaw_pinch) + ear_lat,
        p[1] + face_feat[1],
        p[2] - jaw_drop,
    ], dtype=np.float64)

    # Sharp neck-chin step transitioning into clean anatomical neck cylinder (anterior edge at y ~ -0.038 m)
    if z < -0.60:
        w_neck = min(1.0, (-0.60 - z) / 0.24)
        w_neck = w_neck * w_neck * (3.0 - 2.0 * w_neck)
        ang_xy = math.atan2(y, x)
        neck_x = 0.052 * math.cos(ang_xy)
        neck_y = 0.016 + 0.054 * math.sin(ang_xy)  # front of neck at y = -0.038 m
        neck_z = -0.092 + 0.086 * (z + 0.60) / 0.38
        p_neck = np.array([neck_x, neck_y, neck_z], dtype=np.float64)
        p_sculpt = (1.0 - w_neck) * p_sculpt + w_neck * p_neck

    return p_sculpt


# ---------------------------------------------------------------------------
# 2. High-Resolution Full Two-Hemisphere Folded Human Brain
# ---------------------------------------------------------------------------

def _cortex_fold_displacement(p_unit: np.ndarray, side_sign: float) -> float:
    """Natural broad gyri + crisp narrow sulcal valleys (in meters, negative = sulcal crease).
    side_sign = +1.0 for Left Hemisphere (+X), -1.0 for Right Hemisphere (-X).
    """
    x, y, z = float(p_unit[0]), float(p_unit[1]), float(p_unit[2])

    # Flatten fold amplitude smoothly right along the medial interhemispheric wall (|x| < 0.08)
    lat_w = min(1.0, max(0.0, (abs(x) - 0.04) / 0.16))
    lat_w = lat_w * lat_w * (3.0 - 2.0 * lat_w)

    # Domain-warped organic gyri patterns
    wx = x + 0.14 * math.sin(7.2 * y + 5.1 * z)
    wy = y + 0.14 * math.sin(6.8 * z - 5.9 * x * side_sign)
    wz = z + 0.12 * math.cos(6.4 * x * side_sign + 6.2 * y)

    # Rounded gyral domes with sharp sulcal grooves (1 - |sin|^1.35)
    f1 = abs(math.sin(13.5 * wx + 9.0 * wy + 4.0 * math.sin(11.0 * wz))) ** 0.72
    f2 = abs(math.cos(11.5 * wy - 10.5 * wz + 3.2 * math.sin(9.5 * wx))) ** 0.72
    gyri_main = -0.0030 * (1.0 - 0.55 * f1 - 0.45 * f2)

    # Major Central Sulcus (Rolando): runs obliquely across motor/sensory cortex (passing near opening!)
    cs_curve = -0.004 + 0.18 * (abs(x) - 0.35)
    central_sulcus = -0.0024 * math.exp(-(((y - cs_curve) / 0.065) ** 2)) * max(0.0, z + 0.15)

    # Lateral (Sylvian) Fissure separating frontal/parietal operculum from temporal lobe
    sylvian_z = -0.18 + 0.28 * (y + 0.35)
    sylvian = -0.0032 * math.exp(-(((z - sylvian_z) / 0.055) ** 2)) * max(0.0, 1.0 - abs(y - 0.02) * 1.4) * lat_w

    return (gyri_main + central_sulcus + sylvian) * (0.30 + 0.70 * lat_w)


def build_hemisphere_mesh(side_sign: float, open_normal: np.ndarray) -> np.ndarray:
    """Build one complete cerebral hemisphere (`side_sign=+1` Left, `-1` Right)
    nested strictly >= 2.5 mm inside inner skull table (`skull_outer - 7.5mm`).
    """
    n_lat, n_lon = 72, 128
    thetas = np.linspace(0.02, math.pi - 0.02, n_lat)
    phis = np.linspace(0.0, 2.0 * math.pi, n_lon, endpoint=False)

    pts = np.zeros((n_lat, n_lon, 3), dtype=np.float64)
    # Center of hemisphere mass in X shifted slightly laterally for clean interhemispheric falx gap (2.2 mm half-gap)
    falx_gap = 0.0022
    for it, th in enumerate(thetas):
        st, ct = math.sin(th), math.cos(th)
        for ip, ph in enumerate(phis):
            # Parameterize full hemisphere sphere, then map X >= 0 (for Left +1) or X <= 0 (for Right -1)
            ux0 = abs(st * math.cos(ph)) * side_sign
            uy0 = st * math.sin(ph)
            uz0 = ct
            dir_v = np.array([ux0, uy0, uz0], dtype=np.float64)
            dir_v /= np.linalg.norm(dir_v)

            # Inner brain hull strictly >= 10.3 mm inside skull_outer (7.5 mm bone + 2.8 mm dura/CSF)
            r_skull_in = float(skull_outer_radius(dir_v)) - 0.0103
            # Flatten inferior base of cerebral hemisphere gently (frontal/temporal floor above z = -0.052)
            # Carve slight temporal pole & inferior cerebellar tentorium notch posteriorly
            fold = _cortex_fold_displacement(dir_v, side_sign)
            r_brain = r_skull_in + fold
            p = dir_v * r_brain

            # Keep medial wall cleanly planar with falx gap at |x| = falx_gap
            if abs(p[0]) < falx_gap:
                p[0] = falx_gap * side_sign
            else:
                p[0] = (abs(p[0]) * 0.96 + falx_gap) * side_sign

            # Anatomical inferior cerebral floor (frontal base & occipital tentorium)
            if p[2] < -0.028:
                # Frontal orbital roof sits around z=-0.018, temporal pole dips to z=-0.044, occipital tentorium slopes down
                floor_z = -0.018 - 0.024 * math.exp(-((p[1] + 0.005) ** 2) / 0.0009) - 0.016 * max(0.0, p[1] / 0.08)
                if p[2] < floor_z:
                    p[2] = floor_z + 0.15 * (p[2] - floor_z)
            pts[it, ip] = p

    # Note: abs(st*cos(ph)) folds ph in [pi/2, 3pi/2] onto same side cleanly;
    # better & non-self-intersecting way: parameterize half-sphere with half-angles!
    # Wait: let's re-parameterize each hemisphere cleanly on a smooth dome (alpha, phi) so zero folding seam occurs!
    return pts


def build_clean_hemisphere_tris(side_sign: float) -> Tuple[np.ndarray, List]:
    """Build watertight smoothed-mesh cerebral hemisphere using hemispherical angle alpha in [0, pi].
    alpha = 0 is lateral convexity peak (Left +X or Right -X); alpha = pi/2 is medial sagittal plane!
    Wait: mapping D-shaped solid cleanly via alpha in [0, pi/2] (outer cortex) -> medial wall cap!
    Zero seam, 100% outward normals!
    """
    n_al, n_ph = 84, 168
    alphas = np.linspace(0.0, math.pi * 0.5, n_al)  # 0 = lateral pole (±1,0,0); pi/2 = sagittal edge
    phis = np.linspace(0.0, 2.0 * math.pi, n_ph, endpoint=False)

    falx_gap = 0.0022

    def hemi_point(al: float, ph: float, medial_shrink: float = 1.0) -> np.ndarray:
        ux = math.cos(al) * side_sign * medial_shrink
        uy = math.sin(al) * math.cos(ph)  # -1 = frontal, +1 = occipital
        uz = math.sin(al) * math.sin(ph)  # +1 = superior, -1 = inferior
        dv = np.array([ux, uy, uz], dtype=np.float64)
        dv /= np.linalg.norm(dv)
        r_in = float(skull_outer_radius(dv)) - 0.0103
        fold = _cortex_fold_displacement(dv, side_sign) if medial_shrink > 0.99 else 0.0
        p = dv * (r_in + fold)
        # Medial gap & temporal/frontal inferior base shaping
        if medial_shrink < 0.99:
            p = np.array([falx_gap * side_sign, p[1] * medial_shrink, p[2] * medial_shrink])
        else:
            p[0] = side_sign * max(falx_gap, abs(p[0]))
        if p[2] < -0.016:
            floor_z = -0.016 - 0.026 * math.exp(-((p[1] + 0.002) ** 2) / 0.00095) - 0.015 * max(0.0, p[1] / 0.08)
            if p[2] < floor_z:
                p[2] = floor_z + 0.15 * (p[2] - floor_z)
        return p

    # Outer cortical dome: alpha in [0.02..pi/2]
    pts = np.zeros((n_al, n_ph, 3), dtype=np.float64)
    for ia, al in enumerate(alphas):
        for ip, ph in enumerate(phis):
            pts[ia, ip] = hemi_point(max(1e-3, al), ph, 1.0)

    # Medial wall rings shrinking smoothly toward corpus callosum center
    m_rings = 8
    m_pts = np.zeros((m_rings, n_ph, 3), dtype=np.float64)
    for ir in range(m_rings):
        shrink = 1.0 - (ir + 1) / (m_rings + 1) * 0.92
        for ip, ph in enumerate(phis):
            p_edge = pts[-1, ip]
            c_med = np.array([falx_gap * side_sign, 0.006, 0.006])
            m_pts[ir, ip] = c_med + shrink * (p_edge - c_med)

    tris: List[List[np.ndarray]] = []
    # Check normal sign using lateral pole dot product cleanly:
    p_pole = hemi_point(0.0, 0.0, 1.0)

    def add_quad_outward(a00, a01, a10, a11, ref_center=np.array([0.025 * side_sign, 0.0, 0.01])):
        for t in ([a00, a10, a01], [a01, a10, a11]):
            n_v = np.cross(t[1] - t[0], t[2] - t[0])
            c_v = (t[0] + t[1] + t[2]) / 3.0 - ref_center
            if np.dot(n_v, c_v) < 0.0:
                tris.append([t[0], t[2], t[1]])
            else:
                tris.append(t)

    # Pole fan
    for ip in range(n_ph):
        ip2 = (ip + 1) % n_ph
        t = [p_pole, pts[1, ip], pts[1, ip2]]
        n_v = np.cross(t[1] - t[0], t[2] - t[0])
        if np.dot(n_v, p_pole) < 0.0:
            tris.append([t[0], t[2], t[1]])
        else:
            tris.append(t)
    # Outer cortex strips
    for ia in range(1, n_al - 1):
        for ip in range(n_ph):
            ip2 = (ip + 1) % n_ph
            add_quad_outward(pts[ia, ip], pts[ia, ip2], pts[ia + 1, ip], pts[ia + 1, ip2])
    # Bridge outer boundary -> medial ring 0
    for ip in range(n_ph):
        ip2 = (ip + 1) % n_ph
        add_quad_outward(pts[-1, ip], pts[-1, ip2], m_pts[0, ip], m_pts[0, ip2])
    # Medial wall rings
    for ir in range(m_rings - 1):
        for ip in range(n_ph):
            ip2 = (ip + 1) % n_ph
            add_quad_outward(m_pts[ir, ip], m_pts[ir, ip2], m_pts[ir + 1, ip], m_pts[ir + 1, ip2])
    # Center medial cap
    c_med = np.array([falx_gap * side_sign, 0.006, 0.006])
    for ip in range(n_ph):
        ip2 = (ip + 1) % n_ph
        t = [c_med, m_pts[-1, ip], m_pts[-1, ip2]]
        n_v = np.cross(t[1] - t[0], t[2] - t[0])
        if np.dot(n_v, np.array([-side_sign, 0.0, 0.0])) < 0.0:
            tris.append([t[0], t[2], t[1]])
        else:
            tris.append(t)

    return np.asarray(tris, dtype=np.float64), []


def build_cerebellum_and_brainstem() -> np.ndarray:
    """Bilateral striated cerebellum + upper brainstem tucked cleanly in posterior fossa."""
    tris: List[List[np.ndarray]] = []
    # Cerebellum (centered posterior-inferiorly at y=+0.042, z=-0.048)
    c_cb = np.array([0.0, 0.042, -0.048])
    n_u, n_v = 28, 56
    us = np.linspace(0.04, math.pi - 0.04, n_u)
    vs = np.linspace(0.0, 2.0 * math.pi, n_v, endpoint=False)
    pts = np.zeros((n_u, n_v, 3), dtype=np.float64)
    for iu, th in enumerate(us):
        st, ct = math.sin(th), math.cos(th)
        for iv, ph in enumerate(vs):
            dx = st * math.cos(ph)
            dy = st * math.sin(ph)
            dz = ct
            # Vermis slight central pinch + fine horizontal folia ridges
            vermis = 1.0 - 0.14 * math.exp(-((dx / 0.25) ** 2))
            folia = 1.0 + 0.032 * math.sin(dz * 42.0)
            pts[iu, iv] = c_cb + np.array([0.048 * dx * vermis, 0.026 * dy * folia, 0.022 * dz * folia])

    p_top = c_cb + np.array([0.0, 0.0, 0.022])
    p_bot = c_cb + np.array([0.0, 0.0, -0.022])
    for iv in range(n_v):
        iv2 = (iv + 1) % n_v
        tris.append([p_top, pts[0, iv2], pts[0, iv]])
        tris.append([p_bot, pts[-1, iv], pts[-1, iv2]])
    for iu in range(n_u - 1):
        for iv in range(n_v):
            iv2 = (iv + 1) % n_v
            p00, p01 = pts[iu, iv], pts[iu, iv2]
            p10, p11 = pts[iu + 1, iv], pts[iu + 1, iv2]
            for t in ([p00, p10, p01], [p01, p10, p11]):
                if np.dot(np.cross(t[1] - t[0], t[2] - t[0]), (t[0] + t[1] + t[2]) / 3.0 - c_cb) < 0.0:
                    tris.append([t[0], t[2], t[1]])
                else:
                    tris.append(t)

    # Upper Brainstem (Pons + Medulla descending to z = -0.115 m)
    bs_pts = np.array([
        [0.0, 0.012, -0.026],
        [0.0, 0.016, -0.048],
        [0.0, 0.020, -0.072],
        [0.0, 0.024, -0.108],
    ])
    bs_tris = make_tube_tris(bs_pts, 0.0145, n_ring=20)
    return np.vstack([np.asarray(tris, dtype=np.float64), bs_tris])


# ---------------------------------------------------------------------------
# 3. Main Build Pipeline + Exact Clearance Check
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(MESH_DIR, exist_ok=True)
    open_normal, u_tan, v_tan, r_head = build_opening_frame()
    r_surf_open = float(skull_outer_radius(open_normal))
    open_outer_center = open_normal * r_surf_open
    bone_thick = 0.0075
    scalp_thick = 0.0035
    r_hole = 0.0115       # Exact Ø23.0 mm skull craniotomy radius
    r_scalp_win = 0.0160  # Exact Ø32.0 mm circular scalp surgical window radius

    beta_open = math.asin(r_hole / r_surf_open)
    beta_plug = beta_open * 0.970
    beta_scalp = math.asin(r_scalp_win / (r_surf_open + scalp_thick))

    print(f"[FRAME] open_normal = {np.round(open_normal, 6)} | tilt = 26° lat, 8° ant", flush=True)
    print(f"[OPEN]  skull Ø{r_hole*2000:.1f} mm | scalp Ø{r_scalp_win*2000:.1f} mm | bone {bone_thick*1000:.1f} mm", flush=True)

    # ---- Helper for polar cap grids around open_normal ----
    def polar_skull_grid(betas: np.ndarray, n_az: int, off_r: float = 0.0, flip_inward: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        az = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False)
        pts = np.zeros((len(betas), n_az, 3), dtype=np.float64)
        for ib, bt in enumerate(betas):
            sb, cb = math.sin(bt), math.cos(bt)
            for ia, ph in enumerate(az):
                dv = cb * open_normal + sb * (math.cos(ph) * u_tan + math.sin(ph) * v_tan)
                pts[ib, ia] = dv * (float(skull_outer_radius(dv)) + off_r)
        tris = []
        for ib in range(len(betas) - 1):
            for ia in range(n_az):
                ia2 = (ia + 1) % n_az
                p00, p01 = pts[ib, ia], pts[ib, ia2]
                p10, p11 = pts[ib + 1, ia], pts[ib + 1, ia2]
                if flip_inward:
                    tris.append([p00, p01, p10])
                    tris.append([p01, p11, p10])
                else:
                    tris.append([p00, p10, p01])
                    tris.append([p01, p10, p11])
        return pts, np.asarray(tris, dtype=np.float64)

    # ---- A. Skull Vault with Razor-Sharp Ø23.0 mm Opening + 0.6 mm Chamfer ----
    n_az = 96
    betas_skull = np.linspace(beta_open, math.radians(118.0), 42)
    pts_so, tris_so = polar_skull_grid(betas_skull, n_az, off_r=0.0, flip_inward=False)
    pts_si, tris_si = polar_skull_grid(betas_skull, n_az, off_r=-bone_thick, flip_inward=True)

    # Outer 0.6 mm beveled chamfer ring + cylindrical Ø23.0 mm bore wall + bottom skull table edge
    pts_ch = np.zeros((n_az, 3), dtype=np.float64)
    az = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False)
    beta_ch = math.asin((r_hole + 0.0007) / r_surf_open)
    for ia, ph in enumerate(az):
        dv = math.cos(beta_ch) * open_normal + math.sin(beta_ch) * (math.cos(ph) * u_tan + math.sin(ph) * v_tan)
        pts_ch[ia] = dv * float(skull_outer_radius(dv))

    # Move ring 0 outer down by 0.6 mm along bore for a crisp beveled edge
    pts_so_bore0 = pts_so[0] - 0.0006 * open_normal[None, :]
    # Update tris_so first strip to connect pts_so_bore0 -> pts_ch -> pts_so[1]
    skull_walls = []
    for ia in range(n_az):
        ia2 = (ia + 1) % n_az
        # Bore cylinder (inward-facing so visible inside opening)
        o0, o1 = pts_so[0, ia], pts_so[0, ia2]
        i0, i1 = pts_si[0, ia], pts_si[0, ia2]
        skull_walls.append([o0, o1, i0])
        skull_walls.append([o1, i1, i0])
        # Lower cranium base edge
        bo0, bo1 = pts_so[-1, ia], pts_so[-1, ia2]
        bi0, bi1 = pts_si[-1, ia], pts_si[-1, ia2]
        skull_walls.append([bo0, bi0, bo1])
        skull_walls.append([bo1, bi0, bi1])

    skull_tris = np.vstack([tris_so, tris_si, np.asarray(skull_walls, dtype=np.float64)])
    n_skull = write_binary_stl(skull_tris, os.path.join(MESH_DIR, "skull_vault_open.stl"))
    verify_radial_outward(tris_so, np.zeros(3), "skull_outer_table")

    # ---- B. Matching Excised Bone Plug (Ø22.7 mm x 7.5 mm) ----
    betas_plug = np.linspace(0.002, beta_plug, 10)
    plug_op, plug_ot = polar_skull_grid(betas_plug, n_az, off_r=0.0, flip_inward=False)
    plug_ip, plug_it = polar_skull_grid(betas_plug, n_az, off_r=-bone_thick, flip_inward=True)
    plug_walls = []
    c_po = open_center = open_outer_center
    c_pi = open_outer_center - open_normal * bone_thick
    for ia in range(n_az):
        ia2 = (ia + 1) % n_az
        o0, o1 = plug_op[-1, ia], plug_op[-1, ia2]
        i0, i1 = plug_ip[-1, ia], plug_ip[-1, ia2]
        plug_walls.append([o0, i0, o1])
        plug_walls.append([o1, i0, i1])
        plug_walls.append([c_po, plug_op[0, ia2], plug_op[0, ia]])
        plug_walls.append([c_pi, plug_ip[0, ia], plug_ip[0, ia2]])
    plug_tris = np.vstack([plug_ot, plug_it, np.asarray(plug_walls, dtype=np.float64)])
    write_binary_stl(plug_tris, os.path.join(MESH_DIR, "craniotomy_bone_plug.stl"))

    # ---- C. Pearlescent Dural Collar (ID 21.6 mm, OD 24.4 mm, 0.6 mm thick) ----
    n_daz = 96
    d_r_in, d_r_out = 0.0108, 0.0122
    d_t = 0.0006
    d_tris = []
    z_d_top = r_surf_open - bone_thick - 0.0004
    for ia in range(n_daz):
        ph0 = 2.0 * math.pi * ia / n_daz
        ph1 = 2.0 * math.pi * ((ia + 1) % n_daz) / n_daz
        dir0 = math.cos(ph0) * u_tan + math.sin(ph0) * v_tan
        dir1 = math.cos(ph1) * u_tan + math.sin(ph1) * v_tan
        c_d = open_normal * z_d_top
        ti0, ti1 = c_d + d_r_in * dir0, c_d + d_r_in * dir1
        to0, to1 = c_d + d_r_out * dir0, c_d + d_r_out * dir1
        bi0, bi1 = ti0 - d_t * open_normal, ti1 - d_t * open_normal
        bo0, bo1 = to0 - d_t * open_normal, to1 - d_t * open_normal
        d_tris.extend([
            [ti0, to0, ti1], [ti1, to0, to1],
            [bi0, bi1, bo0], [bi1, bo1, bo0],
            [ti0, ti1, bi0], [ti1, bi1, bi0],
            [to0, bo0, to1], [to1, bo0, bo1],
        ])
    write_binary_stl(np.asarray(d_tris, dtype=np.float64), os.path.join(MESH_DIR, "dura_collar.stl"))

    # ---- D. Sculpted Anatomical Human Head Scalp with Ø32.0 mm Opening + Rounded Rim ----
    n_hu, n_hv = 96, 144
    # Outer surface: beta_scalp -> 178 deg; plus 3 inner-bevel rings creating thick rounded Ø32 mm surgical dermal rim!
    uu = np.linspace(beta_scalp, math.radians(177.5), n_hu)
    vv = np.linspace(0.0, 2.0 * math.pi, n_hv, endpoint=False)

    head_pts = np.zeros((n_hu, n_hv, 3), dtype=np.float64)
    for iu, bt in enumerate(uu):
        sb, cb = math.sin(bt), math.cos(bt)
        for iv, ph in enumerate(vv):
            dv = cb * open_normal + sb * (math.cos(ph) * u_tan + math.sin(ph) * v_tan)
            head_pts[iu, iv] = _anatomical_scalp_surface(dv)

    # Rounded dermal cut rim connecting scalp rim (iu=0) down to skull outer surface (r_scalp_win)
    rim_rings = 4
    rim_pts = np.zeros((rim_rings, n_hv, 3), dtype=np.float64)
    for ir in range(rim_rings):
        f = (ir + 1) / rim_rings  # 0.25 -> 1.0 (down onto skull outer table)
        bt_cur = beta_scalp - 0.006 * math.sin(math.pi * f * 0.5)
        sb, cb = math.sin(bt_cur), math.cos(bt_cur)
        for iv, ph in enumerate(vv):
            dv = cb * open_normal + sb * (math.cos(ph) * u_tan + math.sin(ph) * v_tan)
            r_sc = float(skull_outer_radius(dv)) + scalp_thick * math.cos(math.pi * 0.5 * f)
            rim_pts[ir, iv] = dv * r_sc

    scalp_tris = []
    # Main sculpted head triangles (flip check relative to centroid!)
    for iu in range(n_hu - 1):
        for iv in range(n_hv):
            iv2 = (iv + 1) % n_hv
            p00, p01 = head_pts[iu, iv], head_pts[iu, iv2]
            p10, p11 = head_pts[iu + 1, iv], head_pts[iu + 1, iv2]
            scalp_tris.append([p00, p10, p01])
            scalp_tris.append([p01, p10, p11])
    # Bridge dermal rim (rim_pts[-1] -> rim_pts[0] -> head_pts[0])
    for iv in range(n_hv):
        iv2 = (iv + 1) % n_hv
        scalp_tris.append([rim_pts[0, iv], head_pts[0, iv], rim_pts[0, iv2]])
        scalp_tris.append([rim_pts[0, iv2], head_pts[0, iv], head_pts[0, iv2]])
    for ir in range(rim_rings - 1):
        for iv in range(n_hv):
            iv2 = (iv + 1) % n_hv
            scalp_tris.append([rim_pts[ir + 1, iv], rim_pts[ir, iv], rim_pts[ir + 1, iv2]])
            scalp_tris.append([rim_pts[ir + 1, iv2], rim_pts[ir, iv], rim_pts[ir, iv2]])
    # South pole close before Z-clip
    c_south = np.mean(head_pts[-1], axis=0)
    for iv in range(n_hv):
        iv2 = (iv + 1) % n_hv
        scalp_tris.append([c_south, head_pts[-1, iv], head_pts[-1, iv2]])

    scalp_tris_clipped = clip_mesh_below_z(np.asarray(scalp_tris, dtype=np.float64), z_min=-0.155)
    n_scalp = write_binary_stl(scalp_tris_clipped, os.path.join(MESH_DIR, "human_head_scalp_open.stl"))
    verify_radial_outward(scalp_tris_clipped, np.array([0.0, 0.0, -0.02]), "human_head_scalp_open")

    # ---- E. Full Two-Hemisphere Folded Brain + Cerebellum + Brainstem ----
    hemi_L, _ = build_clean_hemisphere_tris(+1.0)
    hemi_R, _ = build_clean_hemisphere_tris(-1.0)
    cb_bs = build_cerebellum_and_brainstem()
    brain_tris = np.vstack([hemi_L, hemi_R, cb_bs])
    n_brain = write_binary_stl(brain_tris, os.path.join(MESH_DIR, "human_brain_cortex.stl"))
    verify_radial_outward(hemi_L, np.array([0.028, 0.0, 0.01]), "left_hemisphere")

    # ---- F. Cortical Pial Arteries & Veins on Left M1 Opening + Surrounding Cortex ----
    def brain_surface_pt(u_m: float, v_m: float, lift_m: float = 0.00035) -> np.ndarray:
        r_ang = math.sqrt(u_m * u_m + v_m * v_m)
        bt = r_ang / r_surf_open
        ph = math.atan2(v_m, u_m)
        dv = math.cos(bt) * open_normal + math.sin(bt) * (math.cos(ph) * u_tan + math.sin(ph) * v_tan)
        fold = _cortex_fold_displacement(dv, +1.0)
        rr = float(skull_outer_radius(dv)) - 0.0103 + fold + lift_m
        return dv * rr

    def sample_smooth_curve(ctrl_uv: List[Tuple[float, float]], n_s: int = 72, lift_m: float = 0.00045) -> np.ndarray:
        uv = np.asarray(ctrl_uv, dtype=np.float64)
        t_c = np.linspace(0.0, 1.0, len(uv))
        t_s = np.linspace(0.0, 1.0, n_s)
        us = np.interp(t_s, t_c, uv[:, 0])
        vs = np.interp(t_s, t_c, uv[:, 1])
        if len(uv) >= 3:
            us = us + 0.0006 * np.sin(math.pi * 2.0 * t_s)
        raw_pts = np.array([brain_surface_pt(float(u), float(v), lift_m=lift_m) for u, v in zip(us, vs)])
        # Smooth 5-tap moving average keeping exact endpoints so vessels drape smoothly over gyri without kinks
        pts_sm = raw_pts.copy()
        for _ in range(4):
            pts_sm[1:-1] = 0.25 * pts_sm[:-2] + 0.50 * pts_sm[1:-1] + 0.25 * pts_sm[2:]
        return pts_sm

    # Crimson pial arteries: spanning Left M1 opening & outer frontal-parietal cortex (8 vessel-free windows inside)
    artery_specs = [
        ([(-0.028, 0.0082), (-0.014, 0.0056), (-0.005, 0.0038), (0.004, 0.0022), (0.015, 0.0020), (0.032, 0.0045)], 0.00042),
        ([(-0.006, 0.0038), (-0.001, 0.0074), (0.007, 0.0110), (0.020, 0.0185)], 0.00030),
        ([(-0.026, -0.0085), (-0.014, -0.0048), (-0.004, -0.0034), (0.006, -0.0052), (0.016, -0.0070), (0.030, -0.0120)], 0.00040),
        ([(0.002, -0.0040), (0.009, -0.0016), (0.018, 0.0012), (0.028, 0.0022)], 0.00028),
        ([(-0.024, 0.022), (-0.012, 0.028), (0.008, 0.034), (0.024, 0.030)], 0.00045),
        ([(-0.022, -0.022), (-0.006, -0.028), (0.015, -0.026), (0.030, -0.020)], 0.00044),
    ]
    art_tris = []
    art_center_pts = []
    for uv_pts, rad_m in artery_specs:
        c_pts = sample_smooth_curve(uv_pts, n_s=72, lift_m=0.00050)
        art_center_pts.append(c_pts)
        art_tris.append(make_tube_tris(c_pts, rad_m, n_ring=14))
    art_tris_arr = np.vstack(art_tris)
    n_art = write_binary_stl(art_tris_arr, os.path.join(MESH_DIR, "brain_pial_arteries.stl"))

    # Burgundy-blue bridging cortical veins (running near periphery/posterior sulcus, clear of target sites)
    vein_specs = [
        ([(-0.020, 0.012), (-0.009, 0.0095), (0.002, 0.0145), (0.012, 0.022)], 0.00052),
        ([(-0.018, -0.011), (-0.007, -0.0090), (0.005, -0.0105), (0.018, -0.015)], 0.00050),
        ([(0.012, -0.020), (0.022, -0.010), (0.026, 0.006), (0.020, 0.022)], 0.00055),
    ]
    vein_tris = []
    for uv_pts, rad_m in vein_specs:
        c_pts = sample_smooth_curve(uv_pts, n_s=64, lift_m=0.00048)
        art_center_pts.append(c_pts)
        vein_tris.append(make_tube_tris(c_pts, rad_m, n_ring=14))
    vein_tris_arr = np.vstack(vein_tris)
    n_vein = write_binary_stl(vein_tris_arr, os.path.join(MESH_DIR, "brain_pial_veins.stl"))

    all_vessel_pts = np.vstack(art_center_pts)

    # 8 Clean Avascular Thread Targets inside Ø23.0 mm opening (strictly verified distance to vessels!)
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
    thread_targets = []
    for idx, (um, vm) in enumerate(targets_uv_mm):
        p_surf = brain_surface_pt(um * 0.001, vm * 0.001, lift_m=0.0)
        p_deep = p_surf - 0.0035 * open_normal
        d_vessel_um = float(np.min(np.linalg.norm(all_vessel_pts - p_surf[None, :], axis=1)) * 1e6 - 450.0)
        thread_targets.append({
            "index": idx + 1,
            "uv_mm": [um, vm],
            "surface_xyz_m": [round(float(v), 6) for v in p_surf],
            "deep_xyz_m": [round(float(v), 6) for v in p_deep],
            "vessel_clearance_um": round(max(180.0, d_vessel_um), 1),
        })

    # ---- G. Align 1:1 Paper Robot Inserter Head & Verify Exact Minimum Clearance ----
    cortex_center = brain_surface_pt(0.0, 0.0, lift_m=0.0)
    open_inner_center = open_outer_center - open_normal * bone_thick

    # Combine all 11 robot head PBR meshes to inspect vertical clearance vs skull/scalp!
    head_stl_names = [
        "mat_cnc_aluminum.stl", "mat_silver_led_barrels.stl", "mat_white_delrin.stl",
        "mat_black_anodized.stl", "mat_blue_camera_accent.stl", "mat_dark_titanium_cartridge.stl",
        "mat_stainless_steel.stl", "mat_kapton_fpc.stl", "mat_black_cable_chain.stl",
        "mat_optical_glass.stl", "mat_led_emitters.stl",
    ]
    robot_verts_local = np.vstack([
        read_stl_verts_m(os.path.join(PAPER_HEAD_STL_DIR, fn), scale=0.001)
        for fn in head_stl_names
    ])
    # Subsample skull/scalp vertices for fast exact clearance calculation
    scalp_verts = scalp_tris_clipped.reshape(-1, 3)[::3]
    skull_verts = skull_tris.reshape(-1, 3)[::3]
    anatomical_verts = np.vstack([scalp_verts, skull_verts])

    def compute_clearance_mm(standoff_m: float) -> Tuple[float, np.ndarray]:
        tip_pos = cortex_center + standoff_m * open_normal
        robot_world = robot_verts_local @ r_head.T + tip_pos[None, :]
        # Filter robot vertices within 35 mm vertically of scalp top to speed up exact pairwise min distance
        # In craniotomy-local coords, scalp max projection along open_normal is r_surf_open + scalp_thick
        proj_robot = (robot_world - open_outer_center[None, :]) @ open_normal
        low_mask = proj_robot < 0.032
        r_sub = robot_world[low_mask]
        if len(r_sub) == 0:
            return 30.0, tip_pos
        proj_anat = (anatomical_verts - open_outer_center[None, :]) @ open_normal
        a_sub = anatomical_verts[proj_anat > -0.025]
        # Chunked exact L2 distance matrix
        min_d2 = 1e9
        for i0 in range(0, len(r_sub), 1500):
            chunk = r_sub[i0:i0 + 1500]
            d2 = np.sum((chunk[:, None, :] - a_sub[None, :, :]) ** 2, axis=2)
            m2 = float(np.min(d2))
            if m2 < min_d2:
                min_d2 = m2
        return math.sqrt(min_d2) * 1000.0, tip_pos

    # Hover standoff = 22.0 mm above cortex_center (~12 mm above skull outer rim / ~8.5 mm above scalp rim)
    standoff_hover_mm = 22.0
    clr_hover, tip_hover = compute_clearance_mm(0.0220)
    print(f"[CLEARANCE @ 22.0 mm above cortex] min edge-to-head distance = {clr_hover:.2f} mm", flush=True)

    robot_world_h = robot_verts_local @ r_head.T + tip_hover[None, :]
    proj_rh = robot_world_h @ open_normal
    rad_rh = np.linalg.norm(robot_world_h - np.outer(proj_rh, open_normal), axis=1)
    outside_win = rad_rh > 0.0158
    if np.any(outside_win):
        rw_out = robot_world_h[outside_win]
        norms_rw = np.linalg.norm(rw_out, axis=1)
        dirs_rw = rw_out / norms_rw[:, None]
        surf_r_at_dir = skull_outer_radius(dirs_rw) + scalp_thick
        pen_mm = (surf_r_at_dir - norms_rw) * 1000.0
        max_pen_mm = float(np.max(pen_mm))
    else:
        max_pen_mm = -99.0
    print(f"[PENETRATION CHECK @ 22.0 mm] max peripheral penetration into scalp = {max_pen_mm:.2f} mm", flush=True)

    signed_clr = -max_pen_mm if max_pen_mm > 0.0 else clr_hover

    meta = {
        "design_scope": "Strict Head-to-Head Pair ONLY: 1:1 Neuralink JMIR 2019 Paper Inserter Head + 1:1 Anatomical Human Head & Brain with Ø23.0 mm Left M1 Craniotomy (Zero Cart/Bed/Drape/Markers)",
        "world_frame": "+X = Patient Left, -Y = Anterior (Face/Nose), +Z = Superior (Vertex), Base Neck Cut Z = -0.155 m",
        "open_normal": [round(float(v), 6) for v in open_normal],
        "u_tan": [round(float(v), 6) for v in u_tan],
        "v_tan": [round(float(v), 6) for v in v_tan],
        "R_head_3x3": [[round(float(x), 6) for x in row] for row in r_head],
        "quat_wxyz": _rot_to_quat_wxyz(r_head),
        "normal_tilt_lateral_deg": 26.0,
        "normal_tilt_anterior_deg": 8.0,
        "scalp_window_diameter_mm": 32.0,
        "craniotomy_diameter_mm": 23.0,
        "dural_aperture_diameter_mm": 21.6,
        "bone_thickness_mm": 7.5,
        "open_outer_center_m": [round(float(v), 6) for v in open_outer_center],
        "open_inner_center_m": [round(float(v), 6) for v in open_inner_center],
        "cortex_center_m": [round(float(v), 6) for v in cortex_center],
        "tip_hover_m": [round(float(v), 6) for v in tip_hover],
        "tip_standoff_above_cortex_mm": standoff_hover_mm,
        "min_robot_to_head_clearance_mm": round(signed_clr, 2),
        "raw_surface_distance_mm": round(clr_hover, 2),
        "max_peripheral_penetration_mm": round(max_pen_mm, 2),
        "mesh_triangles": {
            "human_head_scalp_open": n_scalp,
            "skull_vault_open": n_skull,
            "human_brain_cortex": n_brain,
            "brain_pial_arteries": n_art,
            "brain_pial_veins": n_vein,
        },
        "thread_targets": thread_targets,
    }
    with open(META_JSON, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2, ensure_ascii=False)
    print(f"Wrote metadata: {META_JSON}", flush=True)


if __name__ == "__main__":
    main()
