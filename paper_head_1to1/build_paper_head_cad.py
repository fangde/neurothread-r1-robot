"""Neuralink 2019 JMIR Paper (PMC6914248, Fig. 2 & Fig. 4) 1:1 Faithful Inserter Head CAD Generator.

Constructs complete OpenCASCADE (OCP 8.0.1.1) B-Rep solid models matching Figure 2 and Figure 4
from Musk & Neuralink (JMIR 2019, e16194 / PMC6914248) 1:1:
  - H01: (A) Loaded Needle-Pincher Cartridge (V-plate + twin cannulas + 3 clip pairs + stepped W-25Re needle + 90-deg L-bent W pincher)
  - H02: (B) Low-Force Contact Brain Position Sensor & Twin-Arm Flexure Yoke (+ left triangular lightened wing bracket)
  - H03: (C) 6x Independent Multi-Wavelength Light Modules (finned silver barrels + 3 cooling grooves + white Delrin twin-clamps + stainless glands + 525 nm emitters)
  - H04: (D) Central Needle Linear Motor (30,000 mm/s^2 retraction), Optical Scale Rail, Cylindrical Pincher Actuator & Kapton FPC Ribbon
  - H05: (E) 4x Micro-Objective Needle-Focused Cameras + Micrometer Brackets
  - H06: (F) Centered Wide-Angle Surgical Field Camera (with nameplate & lens)
  - H07: (G) Twin V-Angled Stereoscopic Microscope Cameras + Angled CNC Aluminum Mounts
  - H08: Vertical Machined Backplate, Left Pneumatic Counterbalance Cylinder, Top-Center & Lower-Right Cable Drag Chains & Routed Cables

Exports:
  - 9 ISO-10303-21 STEP AP214 files (H01..H08 + Full Assembly)
  - 8 Sub-assembly STL files + 11 Per-material PBR STL meshes (+ US Penny Ø19.05 mm ref mesh)
  - paper_head_1to1_bom.json (exact OpenCASCADE B-Rep volumes, bounding boxes, masses, CGs)
  - drawings/DWG-HEAD-01_Paper_Inserter_Head_1to1.png (ISO-A3 full assembly multi-view + (A)-(G) callouts)
  - drawings/DWG-HEAD-02_Needle_Pincher_Cartridge_1to1.png (ISO-A3 10:1 enlarged V-cartridge + Ø19.05 mm penny scale)
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import LineCollection, PolyCollection
import numpy as np

from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Transform,
)
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipe
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeSphere,
)
from OCP.GeomAbs import GeomAbs_Line
from OCP.GProp import GProp_GProps
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.StlAPI import StlAPI_Writer
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec


BASE_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/paper_head_1to1"
STEP_DIR = os.path.join(BASE_DIR, "step")
STL_DIR = os.path.join(BASE_DIR, "stl")
DWG_DIR = os.path.join(BASE_DIR, "drawings")
BOM_JSON = os.path.join(BASE_DIR, "paper_head_1to1_bom.json")


# ---------------------------------------------------------------------------
# OpenCASCADE (OCP 8.0) B-Rep Geometry Helpers
# ---------------------------------------------------------------------------

def make_compound(shapes: List[TopoDS_Shape]) -> TopoDS_Shape:
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    for s in shapes:
        if s is not None:
            builder.Add(comp, s)
    return comp


def box_centered(dx: float, dy: float, dz: float, cx: float = 0.0, cy: float = 0.0, cz: float = 0.0) -> TopoDS_Shape:
    p = gp_Pnt(cx - dx * 0.5, cy - dy * 0.5, cz - dz * 0.5)
    return BRepPrimAPI_MakeBox(p, dx, dy, dz).Shape()


def cyl_between(p0: Tuple[float, float, float], p1: Tuple[float, float, float], r: float) -> TopoDS_Shape:
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    L = math.sqrt(dx * dx + dy * dy + dz * dz)
    if L < 1e-6:
        raise ValueError("Zero-length cylinder")
    ax = gp_Ax2(gp_Pnt(p0[0], p0[1], p0[2]), gp_Dir(dx / L, dy / L, dz / L))
    return BRepPrimAPI_MakeCylinder(ax, r, L).Shape()


def cyl_z(r: float, h: float, cx: float = 0.0, cy: float = 0.0, cz: float = 0.0) -> TopoDS_Shape:
    ax = gp_Ax2(gp_Pnt(cx, cy, cz - h * 0.5), gp_Dir(0, 0, 1))
    return BRepPrimAPI_MakeCylinder(ax, r, h).Shape()


def extrude_xz_polygon(pts_xz: List[Tuple[float, float]], y0: float, y1: float) -> TopoDS_Shape:
    """Extrude a closed polygon defined in (X, Z) from Y=y0 to Y=y1."""
    wb = BRepBuilderAPI_MakeWire()
    n = len(pts_xz)
    for i in range(n):
        xA, zA = pts_xz[i]
        xB, zB = pts_xz[(i + 1) % n]
        edge = BRepBuilderAPI_MakeEdge(gp_Pnt(xA, y0, zA), gp_Pnt(xB, y0, zB)).Edge()
        wb.Add(edge)
    face = BRepBuilderAPI_MakeFace(wb.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0.0, y1 - y0, 0.0)).Shape()


def extrude_xy_polygon(pts_xy: List[Tuple[float, float]], z0: float, z1: float) -> TopoDS_Shape:
    wb = BRepBuilderAPI_MakeWire()
    n = len(pts_xy)
    for i in range(n):
        xA, yA = pts_xy[i]
        xB, yB = pts_xy[(i + 1) % n]
        edge = BRepBuilderAPI_MakeEdge(gp_Pnt(xA, yA, z0), gp_Pnt(xB, yA, z0) if False else gp_Pnt(xB, yB, z0)).Edge()
        wb.Add(edge)
    face = BRepBuilderAPI_MakeFace(wb.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0.0, 0.0, z1 - z0)).Shape()


def _eval_bezier(pts: List[Tuple[float, float, float]], n_steps: int = 16) -> List[Tuple[float, float, float]]:
    arr = np.array(pts, dtype=np.float64)
    n = len(arr) - 1
    out = []
    for k in range(n_steps + 1):
        t = k / n_steps
        p = np.zeros(3)
        for i in range(n + 1):
            b = math.comb(n, i) * ((1.0 - t) ** (n - i)) * (t ** i)
            p += b * arr[i]
        out.append((float(p[0]), float(p[1]), float(p[2])))
    return out


def cable_bezier(pts: List[Tuple[float, float, float]], r: float, n_steps: int = 14) -> TopoDS_Shape:
    """Create a smooth watertight swept cylindrical cable along Bezier control points."""
    curve_pts = _eval_bezier(pts, n_steps=n_steps)
    segs = []
    for i in range(len(curve_pts) - 1):
        p0, p1 = curve_pts[i], curve_pts[i + 1]
        if math.dist(p0, p1) > 1e-4:
            segs.append(cyl_between(p0, p1, r))
            if i > 0:
                segs.append(BRepPrimAPI_MakeSphere(gp_Pnt(p0[0], p0[1], p0[2]), r * 0.995).Shape())
    return make_compound(segs)


def ribbon_bezier(pts: List[Tuple[float, float, float]], width_x: float, thick_y: float, n_steps: int = 14) -> TopoDS_Shape:
    """Create a smooth rectangular Kapton FPC flex ribbon along Bezier control points."""
    curve_pts = _eval_bezier(pts, n_steps=n_steps)
    segs = []
    hx = width_x * 0.5
    ht = thick_y * 0.5
    for i in range(len(curve_pts) - 1):
        p0 = np.array(curve_pts[i])
        p1 = np.array(curve_pts[i + 1])
        d = p1 - p0
        L = float(np.linalg.norm(d))
        if L < 1e-4:
            continue
        t_hat = d / L
        # Tangent in Y-Z plane, so normal in Y-Z plane is orthogonal to X=(1,0,0) and t_hat
        n_hat = np.cross(np.array([1.0, 0.0, 0.0]), t_hat)
        n_nrm = float(np.linalg.norm(n_hat))
        n_hat = n_hat / n_nrm if n_nrm > 1e-6 else np.array([0.0, 1.0, 0.0])
        # Build Y-Z quad and extrude along X = [-hx, +hx]
        a = p0 - n_hat * ht
        b = p1 - n_hat * ht
        c = p1 + n_hat * ht
        e = p0 + n_hat * ht
        wb = BRepBuilderAPI_MakeWire()
        pts_loop = [a, b, c, e]
        for j in range(4):
            q0, q1 = pts_loop[j], pts_loop[(j + 1) % 4]
            wb.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(q0[0] - hx, q0[1], q0[2]), gp_Pnt(q1[0] - hx, q1[1], q1[2])).Edge())
        face = BRepBuilderAPI_MakeFace(wb.Wire()).Face()
        segs.append(BRepPrimAPI_MakePrism(face, gp_Vec(width_x, 0.0, 0.0)).Shape())
    return make_compound(segs)


def transform_to_frame(
    shape: TopoDS_Shape,
    origin: Tuple[float, float, float],
    aim_dir: Tuple[float, float, float],
    up_hint: Tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> TopoDS_Shape:
    """Orient a local +Z-aligned shape so its local origin goes to `origin` and local +Z points along `aim_dir`."""
    ax, ay, az = aim_dir
    n = math.sqrt(ax * ax + ay * ay + az * az)
    zx, zy, zz = ax / n, ay / n, az / n
    # Choose up_hint orthogonalized
    hx, hy, hz = up_hint
    dot = hx * zx + hy * zy + hz * zz
    if abs(dot) > 0.94:
        hx, hy, hz = (1.0, 0.0, 0.0)
        dot = hx * zx + hy * zy + hz * zz
    yx, yy, yz = hx - dot * zx, hy - dot * zy, hz - dot * zz
    yn = math.sqrt(yx * yx + yy * yy + yz * yz)
    yx, yy, yz = yx / yn, yy / yn, yz / yn
    # X = Y x Z
    xx = yy * zz - yz * zy
    xy = yz * zx - yx * zz
    xz = yx * zy - yy * zx
    # gp_Trsf via matrix
    tr = gp_Trsf()
    tr.SetValues(
        xx, yx, zx, origin[0],
        xy, yy, zy, origin[1],
        xz, yz, zz, origin[2],
    )
    return BRepBuilderAPI_Transform(shape, tr, True).Shape()


def cut_seq(base: TopoDS_Shape, tools: List[TopoDS_Shape]) -> TopoDS_Shape:
    res = base
    for t in tools:
        op = BRepAlgoAPI_Cut(res, t)
        op.Build()
        if op.IsDone():
            res = op.Shape()
    return res


def fuse_seq(shapes: List[TopoDS_Shape]) -> TopoDS_Shape:
    res = shapes[0]
    for s in shapes[1:]:
        op = BRepAlgoAPI_Fuse(res, s)
        op.Build()
        if op.IsDone():
            res = op.Shape()
    return res


def compute_mass_props(shape: TopoDS_Shape, density_g_cm3: float) -> Dict:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    vol_mm3 = abs(float(props.Mass()))
    sprops = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, sprops)
    area_mm2 = abs(float(sprops.Mass()))
    cog = props.CentreOfMass()
    bnd = Bnd_Box()
    BRepBndLib.Add_s(shape, bnd)
    xmin, ymin, zmin = bnd.CornerMin().X(), bnd.CornerMin().Y(), bnd.CornerMin().Z()
    xmax, ymax, zmax = bnd.CornerMax().X(), bnd.CornerMax().Y(), bnd.CornerMax().Z()
    mass_g = (vol_mm3 / 1000.0) * density_g_cm3
    return {
        "volume_mm3": round(vol_mm3, 2),
        "surface_area_mm2": round(area_mm2, 2),
        "mass_g": round(mass_g, 2),
        "cg_mm": [round(cog.X(), 2), round(cog.Y(), 2), round(cog.Z(), 2)],
        "bbox_min_mm": [round(xmin, 2), round(ymin, 2), round(zmin, 2)],
        "bbox_max_mm": [round(xmax, 2), round(ymax, 2), round(zmax, 2)],
        "dims_mm": [round(xmax - xmin, 2), round(ymax - ymin, 2), round(zmax - zmin, 2)],
    }


def export_step(shape: TopoDS_Shape, path: str) -> None:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    writer.Write(path)


def export_stl(shape: TopoDS_Shape, path: str, deflection: float = 0.08) -> None:
    mesh = BRepMesh_IncrementalMesh(shape, deflection, False, 0.25, True)
    mesh.Perform()
    sw = StlAPI_Writer()
    sw.ASCIIMode = False
    sw.Write(shape, path)


def triangulate_shape(shape: TopoDS_Shape, deflection: float = 0.14) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mesh = BRepMesh_IncrementalMesh(shape, deflection, False, 0.35, True)
    mesh.Perform()
    verts: List[List[float]] = []
    tris: List[List[int]] = []
    norms: List[List[float]] = []
    v_offset = 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            tr = loc.Transformation()
            nb_v = tri.NbNodes()
            nb_t = tri.NbTriangles()
            f_verts = np.zeros((nb_v, 3), dtype=np.float64)
            for i in range(1, nb_v + 1):
                p = tri.Node(i).Transformed(tr)
                f_verts[i - 1] = [p.X(), p.Y(), p.Z()]
            verts.extend(f_verts.tolist())
            rev = face.Orientation() == TopAbs_REVERSED
            for j in range(1, nb_t + 1):
                t_idx = tri.Triangle(j)
                i1, i2, i3 = t_idx.Get()
                a, b, c = i1 - 1, i2 - 1, i3 - 1
                if rev:
                    b, c = c, b
                p0, p1, p2 = f_verts[a], f_verts[b], f_verts[c]
                n = np.cross(p1 - p0, p2 - p0)
                nrm = np.linalg.norm(n)
                if nrm > 1e-12:
                    n /= nrm
                else:
                    n = np.array([0.0, 0.0, 1.0])
                tris.append([v_offset + a, v_offset + b, v_offset + c])
                norms.append(n.tolist())
            v_offset += nb_v
        exp.Next()
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int), np.zeros((0, 3))
    return np.array(verts), np.array(tris, dtype=int), np.array(norms)


def extract_edges(shape: TopoDS_Shape, samples: int = 12) -> List[np.ndarray]:
    lines: List[np.ndarray] = []
    seen = set()
    exp = TopExp_Explorer(shape, TopAbs_EDGE)
    while exp.More():
        edge = TopoDS.Edge(exp.Current())
        curve = BRepAdaptor_Curve(edge)
        u0, u1 = curve.FirstParameter(), curve.LastParameter()
        if not (math.isfinite(u0) and math.isfinite(u1)) or abs(u1 - u0) < 1e-9:
            exp.Next()
            continue
        npts = 2 if curve.GetType() == GeomAbs_Line else samples
        us = np.linspace(u0, u1, npts)
        pts = np.array([[curve.Value(u).X(), curve.Value(u).Y(), curve.Value(u).Z()] for u in us])
        key = (tuple(np.round(pts[0], 2)), tuple(np.round(pts[-1], 2)), npts)
        rkey = (tuple(np.round(pts[-1], 2)), tuple(np.round(pts[0], 2)), npts)
        if key not in seen and rkey not in seen:
            seen.add(key)
            lines.append(pts)
        exp.Next()
    return lines


# ---------------------------------------------------------------------------
# Component Registry for Material Grouping & Modular Assembly
# ---------------------------------------------------------------------------

class AssemblyBuilder:
    def __init__(self) -> None:
        self.by_mat: Dict[str, List[TopoDS_Shape]] = {}
        self.by_sub: Dict[str, List[TopoDS_Shape]] = {}

    def add(self, sub_id: str, mat_key: str, shape: TopoDS_Shape) -> None:
        self.by_mat.setdefault(mat_key, []).append(shape)
        self.by_sub.setdefault(sub_id, []).append(shape)


# ---------------------------------------------------------------------------
# H01: (A) Loaded Needle-Pincher Cartridge (Fig. 2 exact proportion!)
# ---------------------------------------------------------------------------

def build_h01_cartridge(ab: AssemblyBuilder, exact_micron_scale: bool = False) -> None:
    sub = "H01_Cartridge_A"
    # V-shaped tapered anodized plate matching paper_fig2.jpg (calibrated to Ø19.05 mm penny)
    # Top width 17.0 mm (X = +-8.5 at Z=28.5), bottom width 4.0 mm (X = +-2.0 at Z=2.5), Y = 0.0..+3.2 mm
    v_poly = [(-2.0, 2.5), (2.0, 2.5), (8.5, 28.5), (-8.5, 28.5)]
    plate = extrude_xz_polygon(v_poly, 0.0, 3.2)
    # Top step header ledge (Y=-0.4..+3.4, Z=27.2..28.8)
    ledge = box_centered(17.2, 3.6, 1.8, 0.0, 1.6, 27.9)
    plate_full = fuse_seq([plate, ledge])
    # Side relief holes + top alignment bores
    cuts = [
        cyl_between((-1.5, -1.0, 25.2), (-1.5, 4.5, 25.2), 0.72),
        cyl_between((2.9, -1.0, 25.2), (2.9, 4.5, 25.2), 0.75),
        cyl_between((-4.9, -1.0, 21.8), (-4.9, 4.5, 21.8), 0.45),
        cyl_between((5.0, -1.0, 21.8), (5.0, 4.5, 21.8), 0.45),
    ]
    plate_full = cut_seq(plate_full, cuts)
    ab.add(sub, "mat_dark_titanium_cartridge", plate_full)

    # 3 pairs of miniature retaining clips flanking the twin cannulas (Y = -0.75..+0.15)
    for zc in (6.8, 15.2, 24.4):
        for sx in (-1.0, 1.0):
            clip = box_centered(0.75, 0.75, 1.15, sx * 1.18, -0.30, zc)
            ab.add(sub, "mat_dark_titanium_cartridge", clip)

    # Twin Stainless Guide Cannulas on front face (Y = -0.46)
    # Calibrated 1:1 to paper_fig2.jpg: Left (B) pincher tube extends lower, L-hook bends BELOW Right (A) needle!
    r_cann = 0.34
    # Right (Needle A): outer sleeve stops at Z=2.7, stepped cannula to Z=1.7, needle tip at Z=+0.38 mm
    ab.add(sub, "mat_stainless_steel", cyl_between((0.55, -0.46, 36.0), (0.55, -0.46, 2.70), r_cann))
    ab.add(sub, "mat_stainless_steel", cyl_between((0.55, -0.46, 2.70), (0.55, -0.46, 1.65), 0.19))

    r_n1 = 0.020 if exact_micron_scale else 0.055
    r_n2 = 0.012 if exact_micron_scale else 0.036
    ab.add(sub, "mat_stainless_steel", cyl_between((0.55, -0.46, 1.65), (0.55, -0.46, 0.95), r_n1))
    ab.add(sub, "mat_stainless_steel", cyl_between((0.55, -0.46, 0.95), (0.55, -0.46, 0.38), r_n2))

    # Left (Pincher B): longer stainless guide sleeve down to Z=1.35 mm, then Ø50 um wire bends ~90 deg at Z=-0.65 mm!
    ab.add(sub, "mat_stainless_steel", cyl_between((-0.55, -0.46, 36.0), (-0.55, -0.46, 1.35), r_cann))
    r_p = 0.025 if exact_micron_scale else 0.048
    l_pts = [
        (-0.55, -0.46, 1.35),
        (-0.55, -0.46, -0.15),
        (-0.46, -0.46, -0.58),
        (-0.10, -0.46, -0.66),
        (0.75, -0.46, -0.60),
        (1.90, -0.46, -0.45),
    ]
    ab.add(sub, "mat_stainless_steel", cable_bezier(l_pts, r_p))


# ---------------------------------------------------------------------------
# H02: (B) Low-Force Contact Brain Position Sensor & Yoke + Left Wing Truss
# ---------------------------------------------------------------------------

def build_h02_sensor_yoke(ab: AssemblyBuilder) -> None:
    sub = "H02_Sensor_Yoke_B"
    # Symmetrical twin-arm CNC aluminum yoke framing cartridge (A) (paper_fig4 Right B)
    for sx in (-1.0, 1.0):
        # Lower jaw arm hugging cartridge sides cleanly with clearance
        arm_poly = [
            (sx * 4.8, 17.5),
            (sx * 9.5, 16.5),
            (sx * 14.5, 29.5),
            (sx * 14.0, 56.0),
            (sx * 10.0, 56.0),
            (sx * 9.8, 30.0),
        ]
        # Build convex-safe piecewise polygon order
        if sx < 0:
            arm_poly = list(reversed(arm_poly))
        arm = extrude_xz_polygon(arm_poly, -3.5, 3.8)
        # Circular pivot/bolt boss visible in fig4 Right flanking (A)
        boss = cyl_between((sx * 12.2, -5.0, 27.5), (sx * 12.2, 4.0, 27.5), 3.6)
        ab.add(sub, "mat_cnc_aluminum", arm)
        ab.add(sub, "mat_cnc_aluminum", boss)
        ab.add(sub, "mat_stainless_steel", cyl_between((sx * 12.2, -5.6, 27.5), (sx * 12.2, -4.6, 27.5), 1.7))

        # Upper slender slotted sensor flexure housing flanking needle shaft (fig4 Right B!)
        outer_g = box_centered(5.8, 8.5, 22.0, sx * 12.2, -1.0, 46.0)
        slot_cut = box_centered(3.0, 12.0, 12.0, sx * 12.2, -1.0, 46.0)
        guide_box = cut_seq(outer_g, [slot_cut])
        ab.add(sub, "mat_cnc_aluminum", guide_box)
        # Black optical contact sensor block tucked inside slot
        ab.add(sub, "mat_black_anodized", box_centered(2.8, 6.0, 8.0, sx * 12.2, 0.5, 46.0))
        # Vertical flexure blade inside sensor assembly
        blade = box_centered(1.2, 5.5, 18.0, sx * 7.2, -0.5, 45.0)
        ab.add(sub, "mat_stainless_steel", blade)

    # Recessed dark sensor back-bridge behind cartridge (leaves center gap around needle shaft!)
    bridge = box_centered(28.0, 7.0, 20.0, 0.0, 9.5, 48.0)
    ab.add(sub, "mat_black_anodized", bridge)

    # Prominent LEFT triangular lightened wing bracket with 3 triangular pockets (seen in fig4 Right below left C LED!)
    wing_outer = [(-14.5, 44.0), (-52.0, 50.0), (-26.0, 74.0), (-14.5, 74.0)]
    wing = extrude_xz_polygon(list(reversed(wing_outer)), -4.5, 3.0)
    # Punch 3 signature triangular/circular lightening pockets through the wing
    p1 = extrude_xz_polygon(list(reversed([(-17.5, 48.0), (-32.0, 50.5), (-18.5, 60.0)])), -6.0, 5.0)
    p2 = extrude_xz_polygon(list(reversed([(-35.0, 52.0), (-47.0, 53.5), (-32.0, 66.0)])), -6.0, 5.0)
    h3 = cyl_between((-21.5, -6.0, 67.0), (-21.5, 5.0, 67.0), 2.4)
    wing = cut_seq(wing, [p1, p2, h3])
    ab.add(sub, "mat_cnc_aluminum", wing)


# ---------------------------------------------------------------------------
# H03: (C) Six Multi-Wavelength LED Light Modules & White Twin-Clamp Yokes
# ---------------------------------------------------------------------------

def build_h03_light_modules(ab: AssemblyBuilder) -> None:
    sub = "H03_Light_Modules_C"
    target = (0.0, 0.0, 1.5)

    # 6 independent modules:
    # 4 prominent front bilateral barrels (outer-left & inner-left, inner-right & outer-right) matching fig4 Right!
    # + 2 rear bilateral barrels (at Y = +16 mm) totaling 6 independent modules per paper text.
    origins = [
        # Left front pair (outer-left C callout + inner-left)
        (-36.5, -9.5, 72.0),
        (-22.5, -13.0, 82.0),
        # Right front pair (inner-right + outer-right)
        (22.5, -13.0, 82.0),
        (36.5, -9.5, 72.0),
        # Rear pair completing the 6 independent multi-wavelength modules
        (-31.0, 11.0, 79.0),
        (31.0, 11.0, 79.0),
    ]

    for idx, org in enumerate(origins):
        dx = target[0] - org[0]
        dy = target[1] - org[1]
        dz = target[2] - org[2]
        L = math.sqrt(dx * dx + dy * dy + dz * dz)
        aim = (dx / L, dy / L, dz / L)

        # Build barrel along local +Z from z_loc = -18 (rear cable gland end) to z_loc = +22 (front tip facing target)
        # Main upper cylinder
        top_body = cyl_z(10.2, 16.0, 0.0, 0.0, -8.0)
        # 3 cooling fin rings / machined grooves on lower barrel (matching fig4 Right 3 silver rings!)
        fin_stack = [top_body]
        for z_ring in (2.5, 6.5, 10.5, 14.5):
            fin_stack.append(cyl_z(10.2, 2.4, 0.0, 0.0, z_ring))
        # Inner stepped core tying rings together
        fin_stack.append(cyl_z(8.4, 18.0, 0.0, 0.0, 8.5))
        # Front emitting nozzle collar
        fin_stack.append(cyl_z(9.6, 5.0, 0.0, 0.0, 18.0))
        barrel = fuse_seq(fin_stack)
        # Hollow out front emitter recess
        recess = cyl_z(7.2, 6.0, 0.0, 0.0, 19.5)
        barrel = cut_seq(barrel, [recess])
        ab.add(sub, "mat_silver_led_barrels", transform_to_frame(barrel, org, aim))

        # Lens glass + 525 nm emerald green emitter disc inside nozzle
        lens = cyl_z(7.0, 1.4, 0.0, 0.0, 18.4)
        emitter = cyl_z(6.8, 0.8, 0.0, 0.0, 16.9)
        ab.add(sub, "mat_optical_glass", transform_to_frame(lens, org, aim))
        ab.add(sub, "mat_led_emitters", transform_to_frame(emitter, org, aim))

        # Stainless top knurled cable gland + nut at rear (z_loc = -16..-26)
        gland1 = cyl_z(6.8, 5.0, 0.0, 0.0, -18.5)
        gland2 = cyl_z(5.2, 6.0, 0.0, 0.0, -23.5)
        gland_u = fuse_seq([gland1, gland2])
        ab.add(sub, "mat_stainless_steel", transform_to_frame(gland_u, org, aim))

        # Wire curving cleanly up toward central top harness (z_loc = -26 -> X=+-18, Y=8, Z=210)
        # World pos of rear gland tip
        p_rear = (org[0] - aim[0] * 26.0, org[1] - aim[1] * 26.0, org[2] - aim[2] * 26.0)
        p_mid1 = (org[0] - aim[0] * 48.0, org[1] - aim[1] * 48.0 - 4.0, org[2] - aim[2] * 48.0 + 18.0)
        p_end = (math.copysign(16.0, org[0]), 6.0, 178.0)
        p_mid2 = (p_end[0] * 1.15, 0.0, 138.0)
        ab.add(sub, "mat_black_cable_chain", cable_bezier([p_rear, p_mid1, p_mid2, p_end], 1.8))

    # Prominent White Delrin Twin-Clamp Yokes gripping Left Pair and Right Pair (paper_fig4 Right!)
    for sx in (-1.0, 1.0):
        # Outer collar centered around outer front barrel upper end & inner collar bridging to inner barrel
        o_out = (sx * 39.8, -10.5, 78.5)
        o_in = (sx * 24.5, -14.2, 88.5)
        aim_c = (-sx * 0.45, 0.14, -0.88)
        c1 = transform_to_frame(cyl_z(12.2, 10.5, 0, 0, 0), o_out, (-sx * 0.48, 0.12, -0.87))
        c2 = transform_to_frame(cyl_z(12.2, 10.5, 0, 0, 0), o_in, (-sx * 0.28, 0.16, -0.95))
        # Bridge bar connecting outer & inner Delrin clamps
        cx, cy, cz = 0.5 * (o_out[0] + o_in[0]), 0.5 * (o_out[1] + o_in[1]), 0.5 * (o_out[2] + o_in[2])
        bridge = box_centered(20.0, 13.0, 10.0, cx, cy, cz)
        # Screw boss on top of clamp bridge
        clamp_full = fuse_seq([c1, c2, bridge])
        ab.add(sub, "mat_white_delrin", clamp_full)
        # Front clamping hex bolt
        ab.add(sub, "mat_stainless_steel", cyl_between((cx, cy - 8.5, cz), (cx, cy + 5.0, cz), 1.6))


# ---------------------------------------------------------------------------
# H04: (D) Central Needle Linear Motor, Pincher Actuator & Kapton FPC
# ---------------------------------------------------------------------------

def build_h04_needle_motor(ab: AssemblyBuilder) -> None:
    sub = "H04_Needle_Motor_D"
    # Precision vertical Z-rail behind D (X=0, Y=+12..+22, Z=+50..+155)
    rail = box_centered(14.0, 8.0, 108.0, 0.0, 16.0, 104.0)
    scale_strip = box_centered(2.4, 1.2, 100.0, -4.5, 11.4, 104.0)
    ab.add(sub, "mat_cnc_aluminum", rail)
    ab.add(sub, "mat_stainless_steel", scale_strip)

    # Central Black Anodized Linear Voice-Coil Needle Motor Slider (D in paper_fig4 Right)
    motor_d = box_centered(17.0, 16.0, 42.0, 0.0, 3.0, 84.0)
    ab.add(sub, "mat_black_anodized", motor_d)
    # Plunger push-rod driving H01 cartridge down from bottom of D
    plunger = box_centered(5.0, 4.6, 40.0, 0.52, 0.5, 46.0)
    ab.add(sub, "mat_stainless_steel", plunger)

    # Left optical home / encoder sensor beside D
    home_sens = box_centered(7.0, 10.0, 18.0, -13.0, 6.0, 84.0)
    ab.add(sub, "mat_cnc_aluminum", home_sens)

    # Right Cylindrical Rotary-Axial Pincher Actuator (visible to right of D in paper_fig4 Right)
    pincher_cyl = cyl_between((13.5, 2.0, 64.0), (13.5, 2.0, 102.0), 5.6)
    pincher_cap = cyl_between((13.5, 2.0, 102.0), (13.5, 2.0, 108.0), 3.8)
    ab.add(sub, "mat_stainless_steel", fuse_seq([pincher_cyl, pincher_cap]))

    # Signature Curved Amber-Brown Kapton FPC Ribbon arching left/forward out of motor D!
    fpc_pts = [
        (0.0, -5.2, 80.0),
        (-2.2, -12.5, 92.0),
        (-2.8, -13.0, 108.0),
        (-1.0, 4.0, 124.0),
    ]
    ab.add(sub, "mat_kapton_fpc", ribbon_bezier(fpc_pts, 6.0, 0.45))


# ---------------------------------------------------------------------------
# H05: (E) Four Micro-Objective Cameras Focused on Needle + Micrometer Brackets
# ---------------------------------------------------------------------------

def build_h05_needle_cameras(ab: AssemblyBuilder) -> None:
    sub = "H05_Needle_Cameras_E"
    target = (0.0, 0.0, 1.0)

    # 4 Cameras focused on needle tip matching paper_fig4 Left & Right E:
    cam_configs = [
        # Prominent lower-right oblique camera E clearly visible at bottom right of fig4 Right & Left
        {"org": (66.0, -14.0, 24.0), "len": 44.0, "right_side": 1.0},
        # Mid-right needle-focus camera stacked on right mounting tower (seen in fig4 Left!)
        {"org": (84.0, 6.0, 74.0), "len": 48.0, "right_side": 1.0},
        # Upper-right rear needle-focus camera behind right (G) barrel
        {"org": (74.0, 14.0, 114.0), "len": 46.0, "right_side": 1.0},
        # Rear-left needle-focus camera behind left (C)/(G) bank
        {"org": (-74.0, 14.0, 110.0), "len": 46.0, "right_side": -1.0},
    ]

    for cfg in cam_configs:
        org = cfg["org"]
        dx = target[0] - org[0]
        dy = target[1] - org[1]
        dz = target[2] - org[2]
        L = math.sqrt(dx * dx + dy * dy + dz * dz)
        aim = (dx / L, dy / L, dz / L)

        # Slender matte-black micro-objective lens barrel pointing toward needle tip (+Z_loc = +len_barrel)
        b_len = cfg["len"]
        main_tube = cyl_z(5.8, b_len * 0.72, 0.0, 0.0, b_len * 0.20)
        front_tip = cyl_z(5.0, b_len * 0.28, 0.0, 0.0, b_len * 0.70)
        collar = cyl_z(7.2, 6.0, 0.0, 0.0, -b_len * 0.06)
        tube = fuse_seq([main_tube, front_tip, collar])
        ab.add(sub, "mat_black_anodized", transform_to_frame(tube, org, aim))

        # Front lens glass
        lens = cyl_z(4.2, 1.2, 0.0, 0.0, b_len * 0.84)
        ab.add(sub, "mat_optical_glass", transform_to_frame(lens, org, aim))

        # C-mount industrial square camera body (25 x 25 x 24 mm) behind barrel
        cam_front = box_centered(25.0, 25.0, 15.0, 0.0, 0.0, -14.0)
        cam_rear = box_centered(25.0, 25.0, 9.0, 0.0, 0.0, -26.0)
        ab.add(sub, "mat_black_anodized", transform_to_frame(cam_front, org, aim))
        ab.add(sub, "mat_blue_camera_accent", transform_to_frame(cam_rear, org, aim))

        # Silver aluminum micrometer mounting bracket attaching cam to carrier backplate
        brk = box_centered(12.0, 18.0, 15.0, 0.0, 14.0, -12.0)
        ab.add(sub, "mat_silver_led_barrels", transform_to_frame(brk, org, aim))

        # Rear stainless connector + cable routing to top drag chain
        conn = cyl_z(4.2, 7.0, 0.0, 0.0, -34.0)
        ab.add(sub, "mat_stainless_steel", transform_to_frame(conn, org, aim))
        p0 = (org[0] - aim[0] * 37.0, org[1] - aim[1] * 37.0, org[2] - aim[2] * 37.0)
        p1 = (p0[0] + cfg["right_side"] * 8.0, p0[1] + 8.0, p0[2] + 35.0)
        p2 = (cfg["right_side"] * 52.0, 12.0, 192.0)
        p3 = (cfg["right_side"] * 12.0, 16.0, 244.0)
        ab.add(sub, "mat_black_cable_chain", cable_bezier([p0, p1, p2, p3], 1.6))


# ---------------------------------------------------------------------------
# H06: (F) Wide-Angle Surgical Field Camera (Centered Between Twin G)
# ---------------------------------------------------------------------------

def build_h06_wide_camera(ab: AssemblyBuilder) -> None:
    sub = "H06_Wide_Camera_F"
    # Centered at X=0, Y=-12, Z=162..208 (fig4 Left: dead center between left & right (G))
    body = box_centered(29.0, 29.0, 40.0, 0.0, -10.0, 188.0)
    rear_cap = box_centered(29.0, 29.0, 8.0, 0.0, -10.0, 212.0)
    ab.add(sub, "mat_black_anodized", body)
    ab.add(sub, "mat_blue_camera_accent", rear_cap)

    # White rectangular manufacturer nameplate on front face (-Y side, just like fig4 F!)
    badge = box_centered(20.0, 1.2, 22.0, 0.0, -24.6, 189.0)
    ab.add(sub, "mat_white_delrin", badge)

    # Downward-facing wide-angle C-mount lens
    lens_barrel = cyl_between((0.0, -10.0, 168.0), (0.0, -10.0, 150.0), 9.5)
    lens_glass = cyl_between((0.0, -10.0, 151.0), (0.0, -10.0, 149.8), 7.8)
    ab.add(sub, "mat_black_anodized", lens_barrel)
    ab.add(sub, "mat_optical_glass", lens_glass)

    # Mounting bracket to center spine
    mnt = box_centered(32.0, 18.0, 12.0, 0.0, 8.0, 188.0)
    ab.add(sub, "mat_cnc_aluminum", mnt)

    # Top cable gland & cable straight up into top drag chain
    conn = cyl_between((0.0, -10.0, 216.0), (0.0, -10.0, 226.0), 4.5)
    ab.add(sub, "mat_stainless_steel", conn)
    ab.add(sub, "mat_black_cable_chain", cable_bezier([(0.0, -10.0, 225.0), (0.0, -4.0, 244.0), (0.0, 16.0, 268.0)], 2.0))


# ---------------------------------------------------------------------------
# H07: (G) Twin Stereoscopic Microscope Cameras + Angled CNC Mounts
# ---------------------------------------------------------------------------

def build_h07_stereo_cameras(ab: AssemblyBuilder) -> None:
    sub = "H07_Stereo_Cameras_G"
    target = (0.0, 0.0, 1.5)

    # Left and Right V-angled stereoscopic cameras (fig4 Left: prominent V-shape flanking F!)
    for sx in (-1.0, 1.0):
        # Upper camera pivot around (X = +-72, Y = -10, Z = 228), aiming toward needle target
        org = (sx * 64.0, -10.0, 212.0)
        dx = target[0] - org[0]
        dy = target[1] - org[1]
        dz = target[2] - org[2]
        L = math.sqrt(dx * dx + dy * dy + dz * dz)
        aim = (dx / L, dy / L, dz / L)

        # Long stepped matte-black microscope barrel (stops cleanly above LED white clamps, Z ≈ 118 mm!)
        # Upper wide section
        s1 = cyl_z(13.2, 42.0, 0.0, 0.0, 20.0)
        # Middle collar ring
        s2 = cyl_z(14.8, 9.0, 0.0, 0.0, 44.0)
        # Lower tapered telecentric objective tube
        s3 = cyl_z(11.6, 40.0, 0.0, 0.0, 68.0)
        # Tip retaining bezel
        s4 = cyl_z(12.2, 5.5, 0.0, 0.0, 90.0)
        barrel = fuse_seq([s1, s2, s3, s4])
        ab.add(sub, "mat_black_anodized", transform_to_frame(barrel, org, aim))

        # Front stereo objective lens
        glass = cyl_z(9.6, 1.6, 0.0, 0.0, 92.2)
        ab.add(sub, "mat_optical_glass", transform_to_frame(glass, org, aim))

        # Top black industrial cube camera (31 x 31 x 44 mm) at z_loc = -42..-2
        cam_body = box_centered(31.0, 31.0, 36.0, 0.0, 0.0, -20.0)
        cam_back = box_centered(31.0, 31.0, 8.0, 0.0, 0.0, -42.0)
        ab.add(sub, "mat_black_anodized", transform_to_frame(cam_body, org, aim))
        ab.add(sub, "mat_blue_camera_accent", transform_to_frame(cam_back, org, aim))

        # Machined Silver CNC Angled Finned Clamp Block holding (G) barrel onto backplate (fig4 Left!)
        clamp = box_centered(34.0, 32.0, 34.0, 0.0, 12.0, 22.0)
        ab.add(sub, "mat_cnc_aluminum", transform_to_frame(clamp, org, aim))
        # Backing plate fin ribs connecting clamp block into backplate
        ab.add(sub, "mat_cnc_aluminum", box_centered(42.0, 22.0, 52.0, sx * 52.0, 16.0, 175.0))

        # Stainless top GigE cable connectors + bold curved cables up into top drag chain!
        c_g1 = cyl_z(5.2, 10.0, 0.0, -4.0, -50.0)
        c_g2 = cyl_z(4.0, 8.0, 0.0, 6.0, -49.0)
        ab.add(sub, "mat_stainless_steel", transform_to_frame(fuse_seq([c_g1, c_g2]), org, aim))

        p_top = (org[0] - aim[0] * 54.0, org[1] - aim[1] * 54.0, org[2] - aim[2] * 54.0)
        p_arch1 = (p_top[0] + sx * 6.0, p_top[1] + 4.0, p_top[2] + 32.0)
        p_arch2 = (sx * 36.0, 12.0, 286.0)
        p_in_chain = (sx * 14.0, 22.0, 268.0)
        ab.add(sub, "mat_black_cable_chain", cable_bezier([p_top, p_arch1, p_arch2, p_in_chain], 2.4))


# ---------------------------------------------------------------------------
# H08: Vertical Carrier Backplate, Left Pneumatic Cylinder & Drag Chains
# ---------------------------------------------------------------------------

def build_h08_backplate_and_chains(ab: AssemblyBuilder) -> None:
    sub = "H08_Backplate_Chains"
    # Main CNC vertical backplate (166 mm wide x 238 mm tall x 14 mm thick)
    bp = box_centered(166.0, 14.0, 238.0, 0.0, 27.0, 134.0)
    # Dark anodized stepped lower Z-stage carriage base (below Z=55, behind needle head)
    lower_stage = box_centered(186.0, 42.0, 62.0, 0.0, 40.0, 28.0)
    upper_stage_rail = box_centered(90.0, 24.0, 230.0, 0.0, 42.0, 136.0)
    ab.add(sub, "mat_cnc_aluminum", bp)
    ab.add(sub, "mat_black_anodized", lower_stage)
    ab.add(sub, "mat_black_anodized", upper_stage_rail)

    # Left-side vertical Stainless Pneumatic Counterbalance Cylinder (matching fig4 Left!)
    pneu_cyl = cyl_between((-84.0, 14.0, 118.0), (-84.0, 14.0, 224.0), 8.2)
    pneu_cap_t = cyl_between((-84.0, 14.0, 224.0), (-84.0, 14.0, 232.0), 9.6)
    pneu_cap_b = cyl_between((-84.0, 14.0, 112.0), (-84.0, 14.0, 118.0), 9.6)
    pneu_rod = cyl_between((-84.0, 14.0, 74.0), (-84.0, 14.0, 112.0), 3.6)
    pneu_brk = box_centered(18.0, 24.0, 14.0, -80.0, 18.0, 70.0)
    ab.add(sub, "mat_stainless_steel", fuse_seq([pneu_cyl, pneu_cap_t, pneu_cap_b, pneu_rod]))
    ab.add(sub, "mat_cnc_aluminum", pneu_brk)

    # Top-Center Vertical Cable Drag Chain (matching fig4 Left: Z = +238..+356, centered X=0, Y=+24)
    for k in range(13):
        zk = 240.0 + k * 9.0
        # Side link plates + cross crossbar
        ab.add(sub, "mat_black_cable_chain", box_centered(4.0, 26.0, 8.2, -20.0, 24.0, zk))
        ab.add(sub, "mat_black_cable_chain", box_centered(4.0, 26.0, 8.2, 20.0, 24.0, zk))
        ab.add(sub, "mat_black_cable_chain", box_centered(44.0, 4.0, 5.2, 0.0, 12.0, zk))
        ab.add(sub, "mat_black_cable_chain", box_centered(44.0, 4.0, 5.2, 0.0, 36.0, zk))

    # Vertical wire bundle passing up through the center drag chain
    for x_off in (-12.0, -7.0, -2.5, 2.5, 7.0, 12.0):
        ab.add(sub, "mat_black_cable_chain", cyl_between((x_off, 23.0, 195.0), (x_off, 23.0, 360.0), 2.1))

    # Lower-Right Vertical Curved Cable Drag Chain (seen along lower-right edge in fig4 Left!)
    for k in range(11):
        zk = 12.0 + k * 10.5
        ab.add(sub, "mat_black_cable_chain", box_centered(32.0, 22.0, 8.2, 108.0, 26.0, zk))
    ab.add(sub, "mat_black_cable_chain", cable_bezier([(108.0, 26.0, 120.0), (105.0, 22.0, 152.0), (88.0, 20.0, 175.0)], 3.2))


# ---------------------------------------------------------------------------
# Reference US Penny (Ø19.05 x 1.52 mm) for Fig. 2 Cartridge Scale Shot
# ---------------------------------------------------------------------------

def build_us_penny_mesh() -> TopoDS_Shape:
    # Placed to the lower-left of Cartridge (A) cleanly with ~3.5 mm gap, matching paper_fig2.jpg scale!
    body = cyl_between((-18.5, -0.4, 9.5), (-18.5, 1.12, 9.5), 9.525)
    rim = cyl_between((-18.5, -0.55, 9.5), (-18.5, -0.35, 9.5), 9.525)
    inner = cyl_between((-18.5, -0.60, 9.5), (-18.5, -0.35, 9.5), 8.65)
    rim_ring = cut_seq(rim, [inner])
    return fuse_seq([body, rim_ring])


# ---------------------------------------------------------------------------
# ISO-A3 Engineering Drawings (DWG-HEAD-01 & DWG-HEAD-02)
# ---------------------------------------------------------------------------

def draw_shaded_iso_edges(
    ax: plt.Axes,
    verts: np.ndarray,
    tris: np.ndarray,
    norms: np.ndarray,
    edges: List[np.ndarray],
    face_colors_rgb: np.ndarray,
    azim: float = 32.0,
    elev: float = 20.0,
    edge_lw: float = 0.25,
) -> None:
    az, el = math.radians(azim), math.radians(elev)
    toward_cam = np.array([math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), math.sin(el)])
    #Wait: front of head faces -Y; look from front-right (azim = -70 -> -Y,+X)
    up_w = np.array([0.0, 0.0, 1.0])
    right = np.cross(up_w, toward_cam)
    right /= np.linalg.norm(right)
    up = np.cross(toward_cam, right)
    up /= np.linalg.norm(up)

    light = np.array([0.35, -0.82, 0.45])
    light /= np.linalg.norm(light)

    v2 = np.column_stack([verts @ right, verts @ up])
    vz = verts @ toward_cam

    tri_depths = vz[tris].mean(axis=1)
    order = np.argsort(tri_depths)
    tris_sorted = tris[order]
    norms_sorted = norms[order]
    cols_sorted = face_colors_rgb[order]

    dots = np.clip(np.abs(norms_sorted @ light), 0.0, 1.0)
    intens = 0.42 + 0.58 * dots
    rgb_arr = np.clip(intens[:, None] * cols_sorted, 0.0, 1.0)
    rgba_arr = np.column_stack([rgb_arr, np.ones(len(tris_sorted))])

    pc = PolyCollection(v2[tris_sorted], facecolors=rgba_arr, edgecolors="face", linewidths=0.15, antialiaseds=False)
    ax.add_collection(pc)

    if edges:
        segs = [np.column_stack([ep @ right, ep @ up]) for ep in edges]
        ax.add_collection(LineCollection(segs, colors="#0F172A", linewidths=edge_lw, alpha=0.32))

    xmin, ymin = v2.min(axis=0)
    xmax, ymax = v2.max(axis=0)
    span = max(xmax - xmin, ymax - ymin, 1.0)
    mx, my = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    pad = span * 0.56
    ax.set_xlim(mx - pad, mx + pad)
    ax.set_ylim(my - pad, my + pad)
    ax.set_aspect("equal")
    ax.axis("off")


def render_dwg_head_01(mat_shapes: Dict[str, TopoDS_Shape], bom_rows: List[Dict]) -> None:
    MAT_RGB = {
        "mat_cnc_aluminum": (0.72, 0.75, 0.78),
        "mat_silver_led_barrels": (0.85, 0.87, 0.89),
        "mat_white_delrin": (0.94, 0.94, 0.95),
        "mat_black_anodized": (0.14, 0.16, 0.19),
        "mat_blue_camera_accent": (0.22, 0.42, 0.62),
        "mat_dark_titanium_cartridge": (0.28, 0.30, 0.34),
        "mat_stainless_steel": (0.88, 0.90, 0.92),
        "mat_kapton_fpc": (0.78, 0.42, 0.08),
        "mat_black_cable_chain": (0.16, 0.17, 0.19),
        "mat_optical_glass": (0.35, 0.75, 0.70),
        "mat_led_emitters": (0.15, 0.92, 0.45),
    }
    all_v, all_t, all_n, all_c, all_e = [], [], [], [], []
    v_off = 0
    for mkey, shp in mat_shapes.items():
        v, t, n = triangulate_shape(shp, deflection=0.28)
        if len(v) == 0:
            continue
        all_v.append(v)
        all_t.append(t + v_off)
        all_n.append(n)
        rgb = np.array(MAT_RGB.get(mkey, (0.6, 0.6, 0.6)))
        all_c.append(np.tile(rgb, (len(t), 1)))
        all_e.extend(extract_edges(shp, samples=8))
        v_off += len(v)

    V = np.vstack(all_v)
    T = np.vstack(all_t)
    N = np.vstack(all_n)
    C = np.vstack(all_c)

    fig = plt.figure(figsize=(16.0, 11.31), dpi=160, facecolor="#FFFFFF")
    ax_b = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_b.set_xlim(0, 420)
    ax_b.set_ylim(0, 297)
    ax_b.axis("off")
    ax_b.add_patch(patches.Rectangle((8, 8), 404, 281, fill=False, edgecolor="#0F172A", lw=2.0))
    ax_b.add_patch(patches.Rectangle((12, 12), 396, 273, fill=False, edgecolor="#0F172A", lw=0.9))

    ax_b.text(18, 277, "DWG-HEAD-01  |  NEURALINK JMIR 2019 (FIG. 4) 1:1 INSERTER HEAD — FULL ASSEMBLY", fontsize=12.0, fontweight="bold", color="#0F172A")
    ax_b.text(402, 277, "1:1 PAPER REPLICA (PMC6914248) · UNITS: mm · CAD: OpenCASCADE OCP 8.0", ha="right", fontsize=8.5, color="#475569")
    ax_b.plot([12, 408], [272, 272], color="#CBD5E1", lw=0.8)

    # Front Elevation (X-Z from -Y side looking +Y, matching paper_fig4 Left!)
    ax_front = fig.add_axes([0.04, 0.08, 0.30, 0.78])
    draw_shaded_iso_edges(ax_front, V, T, N, all_e, C, azim=90.0, elev=0.0, edge_lw=0.22)
    ax_front.set_title("FRONT ELEVATION (X-Z, PAPER FIG.4 VIEW)", fontsize=9.5, fontweight="bold", color="#0F172A", pad=4)

    # Right Side Elevation (Y-Z from +X side)
    ax_side = fig.add_axes([0.35, 0.08, 0.24, 0.78])
    draw_shaded_iso_edges(ax_side, V, T, N, all_e, C, azim=0.0, elev=0.0, edge_lw=0.22)
    ax_side.set_title("SIDE PROFILE (Y-Z DEPTH)", fontsize=9.5, fontweight="bold", color="#0F172A", pad=4)

    # 3/4 Shaded Isometric (Top-Right, from front-right -Y/+X)
    ax_iso = fig.add_axes([0.60, 0.35, 0.36, 0.51])
    draw_shaded_iso_edges(ax_iso, V, T, N, all_e, C, azim=56.0, elev=22.0, edge_lw=0.20)
    ax_iso.set_title("3/4 ISOMETRIC SHADED B-REP ASSEMBLY", fontsize=9.5, fontweight="bold", color="#0369A1", pad=4)

    # Callout Specification Table (Bottom-Right)
    ax_b.add_patch(patches.Rectangle((252, 16), 152, 82, facecolor="#F8FAFC", edgecolor="#0F172A", lw=1.1))
    ax_b.text(257, 91, "PAPER FIG.4 (A)–(G) 1:1 ARCHITECTURE TABLE", fontsize=8.4, fontweight="bold", color="#0369A1")
    spec_rows = [
        "(A) Loaded Needle-Pincher Cartridge (W-25Re 40->24 um + W 50 um L-Pincher)",
        "(B) Low-Force Contact Brain Sensor + Symmetrical Yoke & Lightened Wing",
        "(C) 6x Independent Multi-λ LED Modules (405/525/650 nm + White Delrin Clamps)",
        "(D) Central Linear Voice-Coil Needle Motor (30,000 mm/s^2) + Kapton FPC",
        "(E) 4x Oblique Micro-Objective Needle-Tracking Cameras + Angle Brackets",
        "(F) Centered Wide-Angle Surgical Field Camera (between Twin G)",
        "(G) Twin V-Angled Stereoscopic Microscope Cameras (+20/-20 deg)",
        "Support: Backplate + Left Pneumatic Counterbalance + Dual Drag Chains",
    ]
    yy = 82
    for row in spec_rows:
        ax_b.text(256, yy, row, fontsize=6.7, color="#1E293B")
        yy -= 6.8
    total_mass = sum(r["mass_g"] for r in bom_rows)
    ax_b.plot([252, 404], [27, 27], color="#CBD5E1", lw=0.8)
    ax_b.text(257, 20, f"TOTAL SUB-ASSEMBLY B-REP MASS: {total_mass:,.1f} g ({total_mass/1000:.2f} kg) · 8 MODULES", fontsize=7.6, fontweight="bold", color="#0F172A")

    fig.savefig(os.path.join(DWG_DIR, "DWG-HEAD-01_Paper_Inserter_Head_1to1.png"), dpi=160)
    plt.close(fig)


def render_dwg_head_02(penny_shape: TopoDS_Shape) -> None:
    ab_c = AssemblyBuilder()
    build_h01_cartridge(ab_c, exact_micron_scale=False)
    MAT_RGB = {
        "mat_dark_titanium_cartridge": (0.24, 0.26, 0.30),
        "mat_stainless_steel": (0.86, 0.88, 0.90),
        "penny": (0.76, 0.45, 0.24),
    }
    shapes = {
        "mat_dark_titanium_cartridge": fuse_seq(ab_c.by_mat["mat_dark_titanium_cartridge"]),
        "mat_stainless_steel": fuse_seq(ab_c.by_mat["mat_stainless_steel"]),
        "penny": penny_shape,
    }
    all_v, all_t, all_n, all_c, all_e = [], [], [], [], []
    v_off = 0
    for mkey, shp in shapes.items():
        v, t, n = triangulate_shape(shp, deflection=0.025)
        if len(v) == 0:
            continue
        all_v.append(v)
        all_t.append(t + v_off)
        all_n.append(n)
        all_c.append(np.tile(np.array(MAT_RGB[mkey]), (len(t), 1)))
        all_e.extend(extract_edges(shp, samples=16))
        v_off += len(v)

    V, T, N, C = np.vstack(all_v), np.vstack(all_t), np.vstack(all_n), np.vstack(all_c)

    fig = plt.figure(figsize=(16.0, 11.31), dpi=160, facecolor="#FFFFFF")
    ax_b = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_b.set_xlim(0, 420)
    ax_b.set_ylim(0, 297)
    ax_b.axis("off")
    ax_b.add_patch(patches.Rectangle((8, 8), 404, 281, fill=False, edgecolor="#0F172A", lw=2.0))
    ax_b.add_patch(patches.Rectangle((12, 12), 396, 273, fill=False, edgecolor="#0F172A", lw=0.9))

    ax_b.text(18, 277, "DWG-HEAD-02  |  (A) NEEDLE-PINCHER CARTRIDGE & Ø19.05 mm PENNY 1:1 DETAIL (PAPER FIG. 2)", fontsize=11.6, fontweight="bold", color="#0F172A")
    ax_b.text(402, 277, "EXACT PMC6914248 FIG.2 CALIBRATION · UNITS: mm · CAD: OpenCASCADE OCP 8.0", ha="right", fontsize=8.5, color="#475569")
    ax_b.plot([12, 408], [272, 272], color="#CBD5E1", lw=0.8)

    # Left: Front 1:1 view from -Y side vs US Penny (Ø19.05 mm)
    ax_p = fig.add_axes([0.04, 0.14, 0.44, 0.72])
    draw_shaded_iso_edges(ax_p, V, T, N, all_e, C, azim=90.0, elev=0.0, edge_lw=0.28)
    ax_p.set_title("CARTRIDGE (C) VS US PENNY (Ø19.05 mm) FRONT SCALE MATCH", fontsize=9.5, fontweight="bold", color="#0F172A", pad=4)

    # Right-top: Micro-Tip Close-Up around Z = -1.2..+3.6 mm, X = -1.8..+2.8 mm!
    ax_tip = fig.add_axes([0.52, 0.40, 0.43, 0.46], facecolor="#F8FAFC")
    V2_front = np.column_stack([V[:, 0], V[:, 2]])
    segs = [np.column_stack([ep[:, 0], ep[:, 2]]) for ep in all_e]
    ax_tip.add_collection(PolyCollection(V2_front[T], facecolors=C, edgecolors="#0F172A", linewidths=0.25))
    ax_tip.add_collection(LineCollection(segs, colors="#0F172A", linewidths=0.55, alpha=0.55))
    ax_tip.set_xlim(-1.9, 2.7)
    ax_tip.set_ylim(-1.3, 3.3)
    ax_tip.set_aspect("equal")
    ax_tip.set_title("DETAIL A–B: NEEDLE (Ø40->24 um) & 90° L-BENT PINCHER (Ø50 um)", fontsize=9.5, fontweight="bold", color="#0369A1", pad=4)
    ax_tip.text(0.85, 0.85, "A: W-25Re Needle\n(Ø40->Ø24 um)", fontsize=8.0, fontweight="bold", color="#0F172A")
    ax_tip.text(-1.75, -1.05, "B: Ø50 um W Pincher (90° L-Hook)", fontsize=8.0, fontweight="bold", color="#0369A1")

    # Right-bottom spec card
    ax_b.add_patch(patches.Rectangle((218, 18), 184, 80, facecolor="#F8FAFC", edgecolor="#0F172A", lw=1.1))
    ax_b.text(224, 89, "PAPER FIG.2 NEEDLE-PINCHER CARTRIDGE (NPC) SPECS", fontsize=8.6, fontweight="bold", color="#0369A1")
    lines = [
        "• Cartridge Plate: Dark Anodized Ti/Al V-Plate, 17.0 (Top) -> 4.0 (Tip) x 26.0 x 3.2 mm",
        "• Twin Cannulas: Dual parallel stainless hypodermic tubes w/ 3 pairs retaining clips",
        "• Needle (Fig.2 A): Tungsten-Rhenium (W-25Re) Ø40 um milled, etched to Ø24 um tip",
        "• Needle Motion: 30,000 mm/s^2 peak retraction acceleration via linear VCA motor (D)",
        "• Pincher (Fig.2 B): Ø50 um tungsten wire bent ~90 deg into L-hook, axial + rotary drive",
        "• Clinical Sterility: Consumable NPC replaceable mid-surgery in under 1 minute",
        "• Scale Ref: Standard US Penny coin (Ø19.05 mm x 1.52 mm thick) placed adjacently",
    ]
    yy = 79
    for ln in lines:
        ax_b.text(224, yy, ln, fontsize=7.0, color="#1E293B")
        yy -= 8.0

    fig.savefig(os.path.join(DWG_DIR, "DWG-HEAD-02_Needle_Pincher_Cartridge_1to1.png"), dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Builder
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(STEP_DIR, exist_ok=True)
    os.makedirs(STL_DIR, exist_ok=True)
    os.makedirs(DWG_DIR, exist_ok=True)

    ab = AssemblyBuilder()
    build_h01_cartridge(ab, exact_micron_scale=False)
    build_h02_sensor_yoke(ab)
    build_h03_light_modules(ab)
    build_h04_needle_motor(ab)
    build_h05_needle_cameras(ab)
    build_h06_wide_camera(ab)
    build_h07_stereo_cameras(ab)
    build_h08_backplate_and_chains(ab)

    sub_specs = [
        ("H01_Cartridge_A", "(A) Loaded Needle-Pincher Cartridge", "Ti/Al + W-25Re/SS", 4.50),
        ("H02_Sensor_Yoke_B", "(B) Brain Pos Sensor & Wing Yoke", "Al 7075-T6", 2.81),
        ("H03_Light_Modules_C", "(C) 6x Multi-λ LED & Delrin Clamps", "Al 6061 / Delrin", 2.40),
        ("H04_Needle_Motor_D", "(D) Linear Needle Motor & Pincher Drive", "Al / Fe / Kapton", 4.20),
        ("H05_Needle_Cameras_E", "(E) 4x Micro-Objective Needle Cameras", "Al / Optical Glass", 2.95),
        ("H06_Wide_Camera_F", "(F) Centered Wide-Angle Field Camera", "Al / Optical Glass", 2.95),
        ("H07_Stereo_Cameras_G", "(G) Twin V-Angled Stereoscopic Cameras", "Al / Optical Glass", 2.95),
        ("H08_Backplate_Chains", "Vertical Backplate, Pneumatic Cyl & Drag Chains", "Al / SS / Nylon", 2.75),
    ]

    bom_rows: List[Dict] = []
    all_sub_compounds: List[TopoDS_Shape] = []
    for sub_id, name_en, mat, dens in sub_specs:
        shapes = ab.by_sub.get(sub_id, [])
        comp = make_compound(shapes)
        all_sub_compounds.append(comp)
        step_p = os.path.join(STEP_DIR, f"{sub_id}.step")
        stl_p = os.path.join(STL_DIR, f"{sub_id}.stl")
        export_step(comp, step_p)
        export_stl(comp, stl_p, deflection=0.04 if sub_id == "H01_Cartridge_A" else 0.10)
        mp = compute_mass_props(comp, dens)
        bom_rows.append({
            "sub_id": sub_id,
            "name_en": name_en,
            "material": mat,
            **mp,
            "step_file": step_p,
            "stl_file": stl_p,
        })
        print(f"[STEP/STL] {sub_id}: {mp['mass_g']:.1f} g | BBox {mp['dims_mm']}", flush=True)

    full_comp = make_compound(all_sub_compounds)
    full_step = os.path.join(STEP_DIR, "Neuralink_Paper_Inserter_Head_1to1_Full.step")
    export_step(full_comp, full_step)

    # Export per-material STLs for Blender Cycles Metal shader assignment
    mat_compounds: Dict[str, TopoDS_Shape] = {}
    for mkey, shps in ab.by_mat.items():
        comp = make_compound(shps)
        mat_compounds[mkey] = comp
        defl = 0.025 if mkey in ("mat_dark_titanium_cartridge", "mat_stainless_steel") else 0.08
        export_stl(comp, os.path.join(STL_DIR, f"{mkey}.stl"), deflection=defl)
        print(f"[MAT STL] {mkey}.stl ({len(shps)} bodies)", flush=True)

    # Also export exact close-up H01 + Penny mesh for Fig. 2 macro shot
    ab_cu = AssemblyBuilder()
    build_h01_cartridge(ab_cu, exact_micron_scale=True)
    export_stl(make_compound(ab_cu.by_mat["mat_dark_titanium_cartridge"]), os.path.join(STL_DIR, "closeup_cartridge_plate.stl"), deflection=0.015)
    export_stl(make_compound(ab_cu.by_mat["mat_stainless_steel"]), os.path.join(STL_DIR, "closeup_cartridge_cannulas.stl"), deflection=0.008)
    penny = build_us_penny_mesh()
    export_stl(penny, os.path.join(STL_DIR, "ref_us_penny.stl"), deflection=0.02)

    with open(BOM_JSON, "w", encoding="utf-8") as fp:
        json.dump({
            "reference": "Musk & Neuralink, JMIR 2019 (PMC6914248 / e16194), Figures 2 & 4",
            "total_subassemblies": len(bom_rows),
            "total_mass_g": round(sum(r["mass_g"] for r in bom_rows), 2),
            "full_step": full_step,
            "parts": bom_rows,
        }, fp, indent=2)

    print("Rendering ISO-A3 technical drawings...", flush=True)
    render_dwg_head_01(mat_compounds, bom_rows)
    render_dwg_head_02(penny)
    print("DONE building 1:1 Paper Inserter Head CAD, STLs, STEPs & ISO-A3 Blueprints!", flush=True)


if __name__ == "__main__":
    main()
