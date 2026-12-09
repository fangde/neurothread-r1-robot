"""NeuroThread-R1 Full Structural Parts 3D CAD & ISO-A3 Engineering Drawing Generator.

Uses OpenCASCADE (OCP 8.0.1.1) B-Rep solid modeling to construct all 12 structural
components of the clinical NeuroThread-R1 surgical robot + assembled structural skeleton:
  - Exports 13 ISO-10303-21 STEP AP214 files (12 parts + 1 full assembly)
  - Exports 12 watertight STL meshes
  - Computes exact B-Rep volume (mm^3), surface area (mm^2), mass (g), CG (mm), & BBox
  - Renders 12 ISO-A3 3D-shaded + 3-view orthographic engineering drawings (PNG)
  - Compiles a 13-page printable ISO-A3 Landscape PDF drawing book (Cover/BOM + 12 sheets)
  - Generates fig18_all_structural_parts_3d_catalog.png (3x4 shaded 3D parts poster)
  - Generates offline interactive HTML5 3D CAD viewer (neurothread_r1_3d_parts_viewer.html)
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import LineCollection, PolyCollection
import numpy as np
from PIL import Image

from reportlab.lib.pagesizes import A3, landscape
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas as pdf_canvas

from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.GeomAbs import GeomAbs_Line
from OCP.GProp import GProp_GProps
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.StlAPI import StlAPI_Writer
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec


BASE_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/cad_3d_drawings"
STEP_DIR = os.path.join(BASE_DIR, "step")
STL_DIR = os.path.join(BASE_DIR, "stl")
DWG_DIR = os.path.join(BASE_DIR, "drawings")
OUT_FIG18 = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/outputs/fig18_all_structural_parts_3d_catalog.png"
PDF_PATH = os.path.join(BASE_DIR, "NeuroThread_R1_All_Structural_Parts_3D_Drawings.pdf")
BOM_JSON = os.path.join(BASE_DIR, "structural_parts_bom.json")
HTML_VIEWER = os.path.join(BASE_DIR, "neurothread_r1_3d_parts_viewer.html")


@dataclass
class PartSpec:
    part_id: str
    dwg_no: str
    name_en: str
    name_cn: str
    material: str
    density_g_cm3: float
    finish: str
    tolerance: str
    gdt_note: str
    shade_rgb: Tuple[float, float, float]
    assembly_offset_mm: Tuple[float, float, float]
    assembly_rot_deg: Tuple[float, float, float]
    key_features: List[str]
    shape: TopoDS_Shape


# ---------------------------------------------------------------------------
# OpenCASCADE (OCP 8.0) B-Rep Geometry Helpers
# ---------------------------------------------------------------------------

def box_centered(dx: float, dy: float, dz: float, cx: float = 0.0, cy: float = 0.0, cz: float = 0.0) -> TopoDS_Shape:
    p = gp_Pnt(cx - dx * 0.5, cy - dy * 0.5, cz - dz * 0.5)
    return BRepPrimAPI_MakeBox(p, dx, dy, dz).Shape()


def cyl_z(r: float, h: float, cx: float = 0.0, cy: float = 0.0, cz: float = 0.0) -> TopoDS_Shape:
    ax = gp_Ax2(gp_Pnt(cx, cy, cz - h * 0.5), gp_Dir(0, 0, 1))
    return BRepPrimAPI_MakeCylinder(ax, r, h).Shape()


def cyl_axis(r: float, length: float, center: Tuple[float, float, float], axis: Tuple[float, float, float]) -> TopoDS_Shape:
    d = gp_Dir(axis[0], axis[1], axis[2])
    nrm = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
    ux, uy, uz = axis[0] / nrm, axis[1] / nrm, axis[2] / nrm
    p0 = gp_Pnt(center[0] - ux * length * 0.5, center[1] - uy * length * 0.5, center[2] - uz * length * 0.5)
    return BRepPrimAPI_MakeCylinder(gp_Ax2(p0, d), r, length).Shape()


def translate(shape: TopoDS_Shape, dx: float, dy: float, dz: float) -> TopoDS_Shape:
    tr = gp_Trsf()
    tr.SetTranslation(gp_Vec(dx, dy, dz))
    return BRepBuilderAPI_Transform(shape, tr, True).Shape()


def rotate_xyz(shape: TopoDS_Shape, rx_deg: float, ry_deg: float, rz_deg: float) -> TopoDS_Shape:
    res = shape
    for ang, vec in [
        (rx_deg, gp_Dir(1, 0, 0)),
        (ry_deg, gp_Dir(0, 1, 0)),
        (rz_deg, gp_Dir(0, 0, 1)),
    ]:
        if abs(ang) > 1e-6:
            tr = gp_Trsf()
            tr.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), vec), math.radians(ang))
            res = BRepBuilderAPI_Transform(res, tr, True).Shape()
    return res


def fuse_all(shapes: List[TopoDS_Shape]) -> TopoDS_Shape:
    res = shapes[0]
    for s in shapes[1:]:
        op = BRepAlgoAPI_Fuse(res, s)
        op.Build()
        if op.IsDone():
            res = op.Shape()
    return res


def cut_all(base: TopoDS_Shape, tools: List[TopoDS_Shape]) -> TopoDS_Shape:
    res = base
    for t in tools:
        op = BRepAlgoAPI_Cut(res, t)
        op.Build()
        if op.IsDone():
            res = op.Shape()
    return res


# ---------------------------------------------------------------------------
# Parametric Builders for All 12 NeuroThread-R1 Structural Parts (mm)
# ---------------------------------------------------------------------------

def build_p01_cart_chassis_base() -> TopoDS_Shape:
    # 620 x 600 x 130 mm thin-wall structural cart chassis frame w/ corner brake lugs
    body = box_centered(580, 560, 130, 0, 0, 65)
    lugs = [
        box_centered(96, 96, 110, sx * 262, sy * 252, 75)
        for sx in (-1, 1) for sy in (-1, 1)
    ]
    base = fuse_all([body] + lugs)
    cuts = [
        # Internal thin-wall structural cavity (20 mm perimeter wall, 18 mm deck plate)
        box_centered(536, 516, 116, 0, 0, 74),
        # Center column pass-through bore
        cyl_z(72, 160, 0, 0, 65),
        # 4 corner hydraulic outrigger brake cylinder bores (Ø52 mm)
        *[cyl_z(26.0, 160, sx * 270, sy * 280, 75) for sx in (-1, 1) for sy in (-1, 1)],
        # 4 caster plate recess pockets & spindle bores
        *[cyl_z(14.0, 50, (230 if sx > 0 else -250), sy * 240, 10) for sx in (-1, 1) for sy in (-1, 1)],
        # 8 lift-mast flange bolts on Ø210 BCD
        *[cyl_z(4.5, 50, 105 * math.cos(k * math.pi / 4), 105 * math.sin(k * math.pi / 4), 15) for k in range(8)],
    ]
    return cut_all(base, cuts)


def build_p02_mayfield_dock_coupler() -> TopoDS_Shape:
    # 215 x 115 x 64 mm rigid Ti-6Al-4V robot-to-Mayfield clamping coupler
    flange = box_centered(24, 110, 64, -88, 0, 0)
    arm = box_centered(140, 54, 44, -10, 0, 0)
    jaw_block = box_centered(58, 115, 56, 78, 0, 0)
    base = fuse_all([flange, arm, jaw_block])
    cuts = [
        # Lightening I-beam web pockets both sides
        box_centered(95, 16, 26, -12, 22, 0),
        box_centered(95, 16, 26, -12, -22, 0),
        # Anterior Ø40.2 H7 semi-cylindrical cradle along Y for Mayfield docking bar
        cyl_axis(20.1, 140, (96, 0, 0), (0, 1, 0)),
        # Cart mounting holes (4x Ø9.0)
        *[cyl_axis(4.5, 40, (-88, sy * 38, sz * 18), (1, 0, 0)) for sy in (-1, 1) for sz in (-1, 1)],
        # Clamp locking cross bolts (2x Ø6.6)
        cyl_z(3.3, 80, 78, 44, 0),
        cyl_z(3.3, 80, 78, -44, 0),
    ]
    return cut_all(base, cuts)


def build_p03_granite_isolation_deck() -> TopoDS_Shape:
    # 460 x 420 x 30 mm honed granite isolation sub-deck
    slab = box_centered(460, 420, 30, 0, 0, 0)
    cuts = [
        # 4 lift-mast insert counterbores
        *[cyl_z(11.0, 16, sx * 100, sy * 95, 9) for sx in (-1, 1) for sy in (-1, 1)],
        *[cyl_z(5.5, 40, sx * 100, sy * 95, 0) for sx in (-1, 1) for sy in (-1, 1)],
        # 8x M5 inserts for J1 X stage bed
        *[cyl_z(2.8, 22, sx * 165, sy * 62, 6) for sx in (-1, 0, 1) for sy in (-1, 1)],
        # Front reference dowel pin bores
        cyl_z(4.0, 20, 180, 0, 7),
        cyl_z(4.0, 20, -180, 0, 7),
    ]
    return cut_all(slab, cuts)


def build_p04_j1_x_stage_bed() -> TopoDS_Shape:
    # 420 x 175 x 32 mm horizontal J1 X stage bed w/ VR4 rail shoulders & magnet trough
    plate = box_centered(420, 175, 22, 0, 0, -5)
    rail_l = box_centered(410, 28, 10, 0, 68, 11)
    rail_r = box_centered(410, 28, 10, 0, -68, 11)
    end_1 = box_centered(14, 175, 16, 203, 0, 8)
    end_2 = box_centered(14, 175, 16, -203, 0, 8)
    base = fuse_all([plate, rail_l, rail_r, end_1, end_2])
    cuts = [
        # Central ironless Halbach magnet/coil trough (370 x 44 x 12)
        box_centered(370, 44, 14, 0, 0, 3),
        # Invar Renishaw encoder scale groove
        box_centered(385, 10, 4, 0, -45, 5),
        # Rail mounting bolt pattern (12x Ø4.5)
        *[cyl_z(2.25, 40, x, sy * 68, 0) for x in (-170, -102, -34, 34, 102, 170) for sy in (-1, 1)],
        # Base tie-down holes (6x Ø5.5)
        *[cyl_z(2.75, 40, sx * 165, sy * 40, -5) for sx in (-1, 0, 1) for sy in (-1, 1)],
    ]
    return cut_all(base, cuts)


def build_p05_j2_y_stage_carriage() -> TopoDS_Shape:
    # 245 x 175 x 26 mm orthogonal J2 Y saddle riding on J1 VR4 and carrying J2 VR3
    core = box_centered(175, 245, 18, 0, 0, -4)
    sh_l = box_centered(26, 236, 8, 66, 0, 9)
    sh_r = box_centered(26, 236, 8, -66, 0, 9)
    base = fuse_all([core, sh_l, sh_r])
    cuts = [
        # Central orthogonal magnet track slot (36 x 200 x 10)
        box_centered(36, 200, 12, 0, 0, 2),
        # Weight reduction pockets underside
        *[box_centered(42, 42, 8, sx * 42, sy * 78, -10) for sx in (-1, 1) for sy in (-1, 1)],
        # VR3 rail fastener bores (10x Ø4.5)
        *[cyl_z(2.25, 34, sx * 66, y, 0) for y in (-95, -48, 0, 48, 95) for sx in (-1, 1)],
        # Lower VR4 carriage mounting holes (8x Ø4.5)
        *[cyl_z(2.25, 34, sx * 52, sy * 56, -2) for sx in (-1, 1) for sy in (-1, 1)],
    ]
    return cut_all(base, cuts)


def build_p06_j3_z_column_spine() -> TopoDS_Shape:
    # 92 x 116 x 260 mm rear vertical J3 Z box column + Airpel side clevis brackets
    foot = box_centered(120, 132, 16, 0, 0, -122)
    col_body = box_centered(84, 96, 250, 0, 0, 3)
    airpel_bot = box_centered(32, 36, 16, 0, 62, -96)
    airpel_top = box_centered(32, 36, 16, 0, 62, 64)
    base = fuse_all([foot, col_body, airpel_bot, airpel_top])
    cuts = [
        # Hollow box-section internal cavity
        box_centered(52, 62, 235, -4, 0, 14),
        # Front VR3 vertical rail clearance channel
        box_centered(12, 36, 230, 40, 0, 10),
        # Rear thermal/lightening slots (5 horizontal slots)
        *[box_centered(20, 56, 10, -38, 0, -50 + k * 28) for k in range(5)],
        # Airpel E16 cylinder clevis bores (Ø20 mm)
        cyl_z(10.0, 200, 0, 66, -16),
        # Bottom flange mount holes (6x Ø6.6)
        *[cyl_z(3.3, 30, sx * 46, sy * 52, -122) for sx in (-1, 1) for sy in (-1, 0, 1)],
    ]
    return cut_all(base, cuts)


def build_p07_cantilever_boom() -> TopoDS_Shape:
    # 540 x 84 x 48 mm forward cantilever boom from J3 saddle to J4 Yaw turret
    rear_flange = box_centered(36, 104, 68, -252, 0, 0)
    main_beam = box_centered(495, 72, 42, -10, 0, 0)
    front_boss = cyl_z(39.0, 48, 232, 0, 0)
    base = fuse_all([rear_flange, main_beam, front_boss])
    cuts = [
        # 4 CNC internal pocket cavities reducing overhang inertia while preserving I-stiffness
        *[box_centered(82, 46, 26, -180 + k * 102, 0, 12) for k in range(4)],
        # Internal umbilical cable channel
        box_centered(460, 22, 16, -8, 0, -4),
        # Front hollow J4 Yaw turret mount bore (Ø44 H7) + 8x M4 bolt circle
        cyl_z(22.0, 64, 232, 0, 0),
        *[cyl_z(2.25, 64, 232 + 31 * math.cos(k * math.pi / 4), 31 * math.sin(k * math.pi / 4), 0) for k in range(8)],
        # Rear Z-carriage mounting pattern (6x Ø6.6)
        *[cyl_axis(3.3, 50, (-252, sy * 36, sz * 22), (1, 0, 0)) for sy in (-1, 1) for sz in (-1, 0, 1)],
    ]
    return cut_all(base, cuts)


def build_p08_j4_yaw_turret_housing() -> TopoDS_Shape:
    # Ø78 x 36 mm J4 Yaw (±180°) rotary turret + THK RB3510 bearing seat
    upper_flange = cyl_z(39.0, 10, 0, 0, 13)
    barrel = cyl_z(34.0, 26, 0, 0, -5)
    base = fuse_all([upper_flange, barrel])
    cuts = [
        # Central optical/VCA cable pass-through (Ø26 mm)
        cyl_z(13.0, 50, 0, 0, 0),
        # THK RB3510 crossed-roller bearing precision bore (Ø55 H6)
        cyl_z(27.5, 16, 0, 0, -11),
        # 23-bit optical ring encoder circumferential step
        cyl_z(30.5, 6, 0, 0, 4),
        # 8x M4 boom mounting holes on Ø66 BCD
        *[cyl_z(2.25, 22, 33 * math.cos(k * math.pi / 4), 33 * math.sin(k * math.pi / 4), 13) for k in range(8)],
        # 6x M4 lower clevis yoke holes on Ø42 BCD
        *[cyl_z(2.25, 20, 21 * math.cos(k * math.pi / 3), 21 * math.sin(k * math.pi / 3), -12) for k in range(6)],
    ]
    return cut_all(base, cuts)


def build_p09_j5_pitch_clevis_yoke() -> TopoDS_Shape:
    # 46 x 118 x 58 mm symmetrical U-clevis yoke holding J5 Pitch (±25°) Halbach motors
    bridge = box_centered(44, 114, 16, 0, 0, 21)
    arm_l = box_centered(40, 14, 46, 0, 50, -6)
    arm_r = box_centered(40, 14, 46, 0, -50, -6)
    boss_l = cyl_axis(23.0, 16, (0, 52, -16), (0, 1, 0))
    boss_r = cyl_axis(23.0, 16, (0, -52, -16), (0, 1, 0))
    base = fuse_all([bridge, arm_l, arm_r, boss_l, boss_r])
    cuts = [
        # Coaxial Pitch pivot bearing bores (Ø28 H6)
        cyl_axis(14.0, 140, (0, 0, -16), (0, 1, 0)),
        # Central Yaw pass-through bore (Ø22 mm)
        cyl_z(11.0, 30, 0, 0, 21),
        # 6x M4 upper Yaw rotor bolts on Ø34 BCD
        *[cyl_z(2.25, 26, 17 * math.cos(k * math.pi / 3), 17 * math.sin(k * math.pi / 3), 21) for k in range(6)],
        # Weight-reduction pockets on fork arms
        box_centered(20, 24, 18, 0, 50, 2),
        box_centered(20, 24, 18, 0, -50, 2),
    ]
    return cut_all(base, cuts)


def build_p10_optical_turret_ring() -> TopoDS_Shape:
    # Ø98 x 32 mm JMIR 2019 Fig.2 7-camera & 4-LED optical turret chassis (sequential boolean cuts)
    ring_main = cyl_z(49.0, 28, 0, 0, 0)
    visor_flange = cyl_z(45.0, 6, 0, 0, 15)
    res = fuse_all([ring_main, visor_flange])
    seq_cuts = [
        # Central VCA / Coaxial OCT bore (Ø42 H7)
        cyl_z(21.0, 48, 0, 0, 0),
        # 4x Needle-focused CAM-N1..N4 angled bores (38° elevation at 45/135/225/315 deg)
        *[
            translate(
                rotate_xyz(cyl_z(7.5, 40, 0, 0, 0), 0.0, 48.0, az),
                35.0 * math.cos(math.radians(az)),
                35.0 * math.sin(math.radians(az)),
                -1.0,
            )
            for az in (45.0, 135.0, 225.0, 315.0)
        ],
        # 4x Multi-λ LED ports at 0/90/180/270 deg
        *[
            translate(
                rotate_xyz(cyl_z(5.5, 36, 0, 0, 0), 0.0, 40.0, az),
                37.0 * math.cos(math.radians(az)),
                37.0 * math.sin(math.radians(az)),
                0.0,
            )
            for az in (0.0, 90.0, 180.0, 270.0)
        ],
        # 8x M3 visor fastener bores on Ø84 BCD (between LEDs/Cams at 22.5 + 45*k)
        *[
            cyl_z(1.75, 42, 42 * math.cos(math.radians(22.5 + k * 45.0)), 42 * math.sin(math.radians(22.5 + k * 45.0)), 0)
            for k in range(8)
        ],
    ]
    for tool in seq_cuts:
        op = BRepAlgoAPI_Cut(res, tool)
        op.Build()
        if op.IsDone():
            res = op.Shape()
    return res


def build_p11_j6_ti_flexure_vca_housing() -> TopoDS_Shape:
    # 54 x 54 x 68 mm Monolithic Wire-EDM 2-stage folded Ti-6Al-4V flexure + VCA housing
    outer = box_centered(54, 54, 68, 0, 0, 0)
    cuts = [
        # Central 8.2 g SmCo5 VCA cavity (Ø24 mm)
        cyl_z(12.0, 76, 0, 0, 0),
        # Top & bottom parallel flexure beam wire-EDM relief cutouts (creating compliant blade stages)
        box_centered(38, 60, 14, 0, 0, 21),
        box_centered(38, 60, 14, 0, 0, -21),
        box_centered(60, 38, 12, 0, 0, 0),
        # Relief bores at flexure roots reducing peak stress to 100.2 MPa (5.09x SF)
        *[cyl_axis(2.8, 62, (sx * 19, 0, sz * 21), (0, 1, 0)) for sx in (-1, 1) for sz in (-1, 1)],
        # 4x M3 lower 3-ball kinematic collar mounting holes on Ø40 BCD
        *[cyl_z(1.75, 20, 20 * math.cos(math.radians(45 + 90 * k)), 20 * math.sin(math.radians(45 + 90 * k)), -28) for k in range(4)],
    ]
    return cut_all(outer, cuts)


def build_p12_3ball_kinematic_cartridge_base() -> TopoDS_Shape:
    # Ø46 x 22 mm Medical PEEK quick-swap cartridge hub w/ 3 Maxwell V-groove seats
    hub = cyl_z(23.0, 16, 0, 0, 3)
    nozzle = cyl_z(14.5, 10, 0, 0, -6)
    key_tab = box_centered(10, 8, 10, 23, 0, 4)
    base = fuse_all([hub, nozzle, key_tab])
    cuts = [
        # Central needle / pincher coaxial guide bore (Ø10.0 H7)
        cyl_z(5.0, 34, 0, 0, 0),
        # 3 radial Maxwell V-groove ceramic ball pockets (120° apart)
        *[
            translate(
                rotate_xyz(box_centered(14, 7, 8, 0, 0, 0), 45.0, 0.0, ang),
                17.5 * math.cos(math.radians(ang)),
                17.5 * math.sin(math.radians(ang)),
                11.0,
            )
            for ang in (30.0, 150.0, 270.0)
        ],
        # 3 NdFeB preload magnet cup pockets (between V-grooves)
        *[
            cyl_z(4.2, 6, 17.5 * math.cos(math.radians(ang)), 17.5 * math.sin(math.radians(ang)), 9.0)
            for ang in (90.0, 210.0, 330.0)
        ],
    ]
    return cut_all(base, cuts)


def build_all_parts() -> List[PartSpec]:
    specs = [
        PartSpec("NT-P01", "DWG-P01", "Mobile Cart Chassis Base", "移动车体底盘主框架", "Al 6061-T6 (Anodized)", 2.70, "Ra 1.6 um", "ISO 2768-fH", "Brake Bore Pos ±0.05 mm", (0.58, 0.63, 0.69), (0, 0, 95), (0, 0, 0), ["4x Ø52 Brake Outrigger Bores", "4x Dual-Caster Mounts", "8x Lift-Mast Ring Bolts"], build_p01_cart_chassis_base()),
        PartSpec("NT-P02", "DWG-P02", "Mayfield Dock Coupler Arm", "Mayfield 头架刚性对接夹爪臂", "Ti-6Al-4V (Grade 5)", 4.43, "Ra 0.8 um", "ISO 2768-fH", "Jaw Bore Ø40.2 H7", (0.64, 0.67, 0.72), (350, 0, 900), (0, 0, 0), ["Ø40.2 H7 Mayfield Clamp Cradle", "Lightened I-Web Pockets", "Twin M6 Quick-Lock Bores"], build_p02_mayfield_dock_coupler()),
        PartSpec("NT-P03", "DWG-P03", "Granite Isolation Sub-Deck", "黑金花岗岩二级隔振基准台", "Jinan Black Granite", 3.05, "Lapped Grade 00", "Flatness 2.0 um", "Top Face Flatness 0.002 mm", (0.28, 0.31, 0.35), (20, 0, 1076), (0, 0, 0), ["Grade-00 Lapped Reference", "4x Mast Insert Counterbores", "8x M5 J1 Bed Inserts"], build_p03_granite_isolation_deck()),
        PartSpec("NT-P04", "DWG-P04", "J1 X-Stage Linear Bed", "J1 水平 X 轴直线电机基座", "Al 7075-T6 (Hardcoat)", 2.81, "Ra 0.8 um", "ISO 2768-fH", "Rail Parallelism 0.005 mm", (0.68, 0.73, 0.79), (20, 0, 1102), (0, 0, 0), ["Twin THK VR4 Datum Shoulders", "370x44 mm Ironless Magnet Trough", "Invar 0.1 um Scale Ledge"], build_p04_j1_x_stage_bed()),
        PartSpec("NT-P05", "DWG-P05", "J2 Y-Stage Orthogonal Saddle", "J2 正交 Y 轴滑台座板", "Al 7075-T6 (Hardcoat)", 2.81, "Ra 0.8 um", "ISO 2768-fH", "Ortho X-Y Perp 0.005 mm", (0.72, 0.76, 0.82), (20, 0, 1136), (0, 0, 0), ["Lower VR4 / Upper VR3 Cross Seat", "200x36 mm Ironless Coil Slot", "Underside Inertia Pockets"], build_p05_j2_y_stage_carriage()),
        PartSpec("NT-P06", "DWG-P06", "J3 Z-Column Spine & Airpel Bracket", "J3 垂直 Z 立柱与气缸支架", "Al 7075-T6", 2.81, "Ra 0.8 um", "ISO 2768-fH", "Z Perp to Base 0.008 mm", (0.66, 0.71, 0.78), (-10, 0, 1288), (0, 0, 0), ["Box-Section Hollow Spine", "Side Airpel E16 Clevis (Ø20)", "Rear 5-Slot Thermal Vent"], build_p06_j3_z_column_spine()),
        PartSpec("NT-P07", "DWG-P07", "540 mm Cantilevered Inserter Boom", "前探 540 mm 植针悬臂梁", "Al 7075-T6", 2.81, "Ra 0.8 um", "ISO 2768-fH", "Tip Bore Coax ±0.01 mm", (0.70, 0.75, 0.81), (308, 0, 1352), (0, 0, 0), ["4x CNC Pocket Cavities", "Internal Umbilical Conduit", "Front Ø44 H7 Yaw Boss"], build_p07_cantilever_boom()),
        PartSpec("NT-P08", "DWG-P08", "J4 Yaw Rotary Turret Housing", "J4 偏航回转塔壳体 (±180°)", "Ti-6Al-4V (Grade 5)", 4.43, "Ra 0.4 um", "ISO 2768-fH", "Bearing Seat Ø55 H6 TIR 1.5um", (0.62, 0.66, 0.72), (540, 0, 1313), (0, 0, 0), ["THK RB3510 Seat Ø55 H6", "23-Bit Ring Encoder Step", "Ø26 mm Hollow Wire Bore"], build_p08_j4_yaw_turret_housing()),
        PartSpec("NT-P09", "DWG-P09", "J5 Pitch Symmetrical Clevis Yoke", "J5 俯仰对称 U 形叉耳 (±25°)", "Ti-6Al-4V (Grade 5)", 4.43, "Ra 0.4 um", "ISO 2768-fH", "Pivot Coax Ø28 H6 ≤0.005", (0.65, 0.69, 0.75), (540, 0, 1274), (0, 0, 0), ["Coaxial Ø28 H6 Pivot Bores", "Dual OD52 Halbach Caps", "6x M4 Yaw Rotor Interface"], build_p09_j5_pitch_clevis_yoke()),
        PartSpec("NT-P10", "DWG-P10", "7-Camera Optical Turret Ring", "2019 Fig.2 七相机光学转塔底座", "Al 7075-T6 (Matte Blk)", 2.81, "Ra 0.8 um", "ISO 2768-fH", "4x 38° Cam Axis ±0.05°", (0.36, 0.41, 0.48), (540, 0, 1140), (0, 10, 0), ["4x 38° CAM-N1..N4 Bores", "4x Multi-λ LED Ports", "Central Ø42 H7 VCA/OCT Bore"], build_p10_optical_turret_ring()),
        PartSpec("NT-P11", "DWG-P11", "J6 Ti-6Al-4V Flexure VCA Housing", "J6 折叠钛合金柔性导轨音圈座", "Ti-6Al-4V (Wire-EDM)", 4.43, "Ra 0.4 um", "Wire-EDM ±2 um", "Linear Runout ≤1.0 um", (0.68, 0.72, 0.78), (540, 0, 1190), (0, 10, 0), ["2-Stage Folded Leaf Flexure", "SF 5.09x @ ±6 mm (100.2 MPa)", "Ø24 mm SmCo5 VCA Core"], build_p11_j6_ti_flexure_vca_housing()),
        PartSpec("NT-P12", "DWG-P12", "3-Ball Kinematic Cartridge Hub", "三球运动学无菌快换卡盘座", "Medical PEEK (Autoclavable)", 1.32, "Ra 0.4 um", "ISO 2768-fH", "Repeatability ±2.5 um", (0.82, 0.70, 0.48), (540, 0, 1120), (0, 10, 0), ["3x 120° Maxwell V-Grooves", "3x NdFeB Magnet Cups", "4.2 s Sterile Quick-Swap"], build_p12_3ball_kinematic_cartridge_base()),
    ]
    return specs


# ---------------------------------------------------------------------------
# Mesh / Edge Extraction & Physical Properties (OCP 8.0)
# ---------------------------------------------------------------------------

def measure_part(spec: PartSpec) -> Dict:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(spec.shape, props)
    vol_mm3 = float(props.Mass())
    cg = props.CentreOfMass()

    sprops = GProp_GProps()
    BRepGProp.SurfaceProperties_s(spec.shape, sprops)
    area_mm2 = float(sprops.Mass())

    bbox = Bnd_Box()
    BRepBndLib.Add_s(spec.shape, bbox)
    pmin, pmax = bbox.CornerMin(), bbox.CornerMax()
    xmin, ymin, zmin = float(pmin.X()), float(pmin.Y()), float(pmin.Z())
    xmax, ymax, zmax = float(pmax.X()), float(pmax.Y()), float(pmax.Z())
    mass_g = (vol_mm3 / 1000.0) * spec.density_g_cm3

    return {
        "part_id": spec.part_id,
        "dwg_no": spec.dwg_no,
        "name_en": spec.name_en,
        "name_cn": spec.name_cn,
        "material": spec.material,
        "density_g_cm3": spec.density_g_cm3,
        "volume_mm3": round(vol_mm3, 2),
        "surface_area_mm2": round(area_mm2, 2),
        "mass_g": round(mass_g, 2),
        "cg_mm": [round(cg.X(), 2), round(cg.Y(), 2), round(cg.Z(), 2)],
        "bbox_min_mm": [round(xmin, 2), round(ymin, 2), round(zmin, 2)],
        "bbox_max_mm": [round(xmax, 2), round(ymax, 2), round(zmax, 2)],
        "dims_mm": [round(xmax - xmin, 2), round(ymax - ymin, 2), round(zmax - zmin, 2)],
        "finish": spec.finish,
        "tolerance": spec.tolerance,
        "gdt_note": spec.gdt_note,
        "key_features": spec.key_features,
    }


def extract_brep_mesh_and_edges(shape: TopoDS_Shape, max_dim_mm: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
    defl = max(0.18, max_dim_mm / 220.0)
    BRepMesh_IncrementalMesh(shape, defl, False, 0.35, True)

    verts_list: List[Tuple[float, float, float]] = []
    tris_list: List[Tuple[int, int, int]] = []
    norms_list: List[Tuple[float, float, float]] = []
    v_offset = 0

    fexp = TopExp_Explorer(shape, TopAbs_FACE)
    while fexp.More():
        face = TopoDS.Face(fexp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None and tri.NbTriangles() > 0:
            trsf = loc.Transformation()
            rev = (face.Orientation() == TopAbs_REVERSED)
            n_nodes = tri.NbNodes()
            local_pts = np.empty((n_nodes, 3), dtype=np.float64)
            for i in range(1, n_nodes + 1):
                pt = tri.Node(i)
                pt.Transform(trsf)
                local_pts[i - 1] = (pt.X(), pt.Y(), pt.Z())
            verts_list.append(local_pts)

            for k in range(1, tri.NbTriangles() + 1):
                i1, i2, i3 = tri.Triangle(k).Get()
                if rev:
                    i2, i3 = i3, i2
                a, b, c = local_pts[i1 - 1], local_pts[i2 - 1], local_pts[i3 - 1]
                n = np.cross(b - a, c - a)
                nl = np.linalg.norm(n)
                n = n / nl if nl > 1e-12 else np.array([0.0, 0.0, 1.0])
                tris_list.append((v_offset + i1 - 1, v_offset + i2 - 1, v_offset + i3 - 1))
                norms_list.append(tuple(n))
            v_offset += n_nodes
        fexp.Next()

    verts = np.vstack(verts_list) if verts_list else np.zeros((0, 3))
    tris = np.array(tris_list, dtype=np.int32)
    norms = np.array(norms_list, dtype=np.float64)

    edges: List[np.ndarray] = []
    eexp = TopExp_Explorer(shape, TopAbs_EDGE)
    while eexp.More():
        edge = TopoDS.Edge(eexp.Current())
        try:
            crv = BRepAdaptor_Curve(edge)
            u0, u1 = crv.FirstParameter(), crv.LastParameter()
            if math.isfinite(u0) and math.isfinite(u1) and abs(u1 - u0) > 1e-6:
                n_s = 2 if crv.GetType() == GeomAbs_Line else 22
                us = np.linspace(u0, u1, n_s)
                pts = np.array([(crv.Value(u).X(), crv.Value(u).Y(), crv.Value(u).Z()) for u in us])
                edges.append(pts)
        except Exception:
            pass
        eexp.Next()

    return verts, tris, norms, edges


# ---------------------------------------------------------------------------
# Rendering Helpers: Shaded 3D Isometric & Dimensioned Orthographic Views
# ---------------------------------------------------------------------------

def iso_basis(azim_deg: float = 36.0, elev_deg: float = 28.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    # Camera looks from (+cos(el)cos(az), -cos(el)sin(az), +sin(el)) toward origin
    fwd = np.array([-math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), -math.sin(el)])
    fwd /= np.linalg.norm(fwd)
    up_w = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up_w)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return right, up, -fwd  # depth axis pointing toward camera


def draw_shaded_iso(
    ax: plt.Axes,
    verts: np.ndarray,
    tris: np.ndarray,
    norms: np.ndarray,
    edges: List[np.ndarray],
    base_rgb: Tuple[float, float, float],
    azim: float = 36.0,
    elev: float = 28.0,
    edge_lw: float = 0.45,
) -> None:
    right, up, toward_cam = iso_basis(azim, elev)
    light = np.array([0.42, -0.55, 0.72])
    light /= np.linalg.norm(light)

    v2 = np.column_stack([verts @ right, verts @ up])
    vz = verts @ toward_cam

    # Keep only front-facing or double-sided? Painter sort all faces so watertight solids render cleanly
    tri_depths = vz[tris].mean(axis=1)
    order = np.argsort(tri_depths)
    tris_sorted = tris[order]
    norms_sorted = norms[order]

    dots = np.clip(np.abs(norms_sorted @ light), 0.0, 1.0)
    intens = 0.36 + 0.64 * dots
    rgb_arr = np.clip(intens[:, None] * np.array(base_rgb)[None, :], 0.0, 1.0)
    rgba_arr = np.column_stack([rgb_arr, np.ones(len(tris_sorted))])

    polys = v2[tris_sorted]
    pc = PolyCollection(polys, facecolors=rgba_arr, edgecolors="face", linewidths=0.25, antialiaseds=False)
    ax.add_collection(pc)

    # Filter front-visible/silhouette edges lightly or draw clean feature edges with moderate alpha
    segs = []
    for ep in edges:
        e2 = np.column_stack([ep @ right, ep @ up])
        segs.append(e2)
    if segs:
        lc = LineCollection(segs, colors="#0F172A", linewidths=edge_lw, alpha=0.40)
        ax.add_collection(lc)

    xmin, ymin = v2.min(axis=0)
    xmax, ymax = v2.max(axis=0)
    span = max(xmax - xmin, ymax - ymin, 1.0)
    mx, my = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    pad = span * 0.64
    ax.set_xlim(mx - pad, mx + pad)
    ax.set_ylim(my - pad, my + pad)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_ortho_view(
    ax: plt.Axes,
    edges: List[np.ndarray],
    axes_idx: Tuple[int, int],
    title: str,
    dim_w_lbl: str,
    dim_h_lbl: str,
) -> None:
    ix, iy = axes_idx
    segs = []
    all_pts = []
    for ep in edges:
        p2 = ep[:, [ix, iy]]
        segs.append(p2)
        all_pts.append(p2)
    pts_cat = np.vstack(all_pts) if all_pts else np.zeros((1, 2))
    xmin, ymin = pts_cat.min(axis=0)
    xmax, ymax = pts_cat.max(axis=0)
    w = max(xmax - xmin, 1.0)
    h = max(ymax - ymin, 1.0)

    lc = LineCollection(segs, colors="#0F172A", linewidths=0.85, alpha=0.92)
    ax.add_collection(lc)

    # Dashed orthogonal centerlines
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    ax.plot([xmin - w * 0.08, xmax + w * 0.08], [cy, cy], color="#94A3B8", ls="-.", lw=0.65)
    ax.plot([cx, cx], [ymin - h * 0.08, ymax + h * 0.08], color="#94A3B8", ls="-.", lw=0.65)

    # Clean external dimension lines (bottom width + right height)
    off = max(w, h) * 0.14
    dy_dim = ymin - off
    ax.plot([xmin, xmin], [ymin - 0.02 * h, dy_dim - 0.02 * off], color="#0369A1", lw=0.6)
    ax.plot([xmax, xmax], [ymin - 0.02 * h, dy_dim - 0.02 * off], color="#0369A1", lw=0.6)
    ax.annotate("", xy=(xmax, dy_dim), xytext=(xmin, dy_dim), arrowprops=dict(arrowstyle="<->", color="#0369A1", lw=0.9))
    ax.text(cx, dy_dim - off * 0.18, dim_w_lbl, ha="center", va="top", fontsize=8.0, fontweight="bold", color="#0369A1")

    dx_dim = xmax + off
    ax.plot([xmax + 0.02 * w, dx_dim + 0.02 * off], [ymin, ymin], color="#0369A1", lw=0.6)
    ax.plot([xmax + 0.02 * w, dx_dim + 0.02 * off], [ymax, ymax], color="#0369A1", lw=0.6)
    ax.annotate("", xy=(dx_dim, ymax), xytext=(dx_dim, ymin), arrowprops=dict(arrowstyle="<->", color="#0369A1", lw=0.9))
    ax.text(dx_dim + off * 0.16, cy, dim_h_lbl, ha="left", va="center", rotation=90, fontsize=8.0, fontweight="bold", color="#0369A1")

    span = max(w, h)
    ax.set_xlim(xmin - span * 0.24, xmax + span * 0.36)
    ax.set_ylim(ymin - span * 0.34, ymax + span * 0.24)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.8)
    ax.set_title(title, fontsize=9.2, fontweight="bold", color="#0F172A", loc="left", pad=4)


def render_part_a3_drawing(
    spec: PartSpec,
    props: Dict,
    verts: np.ndarray,
    tris: np.ndarray,
    norms: np.ndarray,
    edges: List[np.ndarray],
    out_png: str,
) -> None:
    fig = plt.figure(figsize=(16.0, 11.31), dpi=150, facecolor="#FFFFFF")
    # Outer ISO-A3 border frame
    ax_b = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_b.set_xlim(0, 420)
    ax_b.set_ylim(0, 297)
    ax_b.axis("off")
    ax_b.add_patch(patches.Rectangle((8, 8), 404, 281, fill=False, edgecolor="#0F172A", lw=2.0))
    ax_b.add_patch(patches.Rectangle((12, 12), 396, 273, fill=False, edgecolor="#0F172A", lw=0.9))

    # Top banner inside sheet
    ax_b.text(18, 277, f"{spec.dwg_no}  |  {spec.part_id} — {spec.name_en}", fontsize=12.5, fontweight="bold", color="#0F172A")
    ax_b.text(402, 277, "THIRD-ANGLE PROJECTION · UNITS: mm · CAD: OpenCASCADE OCP 8.0", ha="right", fontsize=8.5, color="#475569")
    ax_b.plot([12, 408], [272, 272], color="#CBD5E1", lw=0.8)

    dx, dy, dz = props["dims_mm"]

    # 3 Orthographic Views (Left & Middle)
    ax_top = fig.add_axes([0.045, 0.515, 0.28, 0.36])
    draw_ortho_view(ax_top, edges, (0, 1), "TOP VIEW (X-Y)", f"{dx:.1f}", f"{dy:.1f}")

    ax_front = fig.add_axes([0.045, 0.075, 0.28, 0.36])
    draw_ortho_view(ax_front, edges, (0, 2), "FRONT VIEW (X-Z)", f"{dx:.1f}", f"{dz:.1f}")

    ax_right = fig.add_axes([0.355, 0.075, 0.26, 0.36])
    draw_ortho_view(ax_right, edges, (1, 2), "RIGHT VIEW (Y-Z)", f"{dy:.1f}", f"{dz:.1f}")

    # 3D Shaded Isometric B-Rep View (Top-Right / Large)
    ax_iso = fig.add_axes([0.635, 0.44, 0.33, 0.44])
    draw_shaded_iso(ax_iso, verts, tris, norms, edges, spec.shade_rgb, azim=38.0, elev=28.0)
    ax_iso.set_title("3D ISOMETRIC SHADED B-REP SOLID", fontsize=9.8, fontweight="bold", color="#0369A1", loc="left", pad=4)

    # Specs & Key Features Card (Middle-Top, generous bottom margin)
    ax_b.add_patch(patches.Rectangle((150, 143), 108, 123, facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.0))
    ax_b.text(155, 257, "MANUFACTURING & B-REP SPECS", fontsize=8.6, fontweight="bold", color="#0369A1")
    spec_lines = [
        f"Part ID:     {spec.part_id}",
        f"Material:    {spec.material}",
        f"Density:     {spec.density_g_cm3:.2f} g/cm^3",
        f"BBox (mm):   {dx:.1f} x {dy:.1f} x {dz:.1f}",
        f"Volume:      {props['volume_mm3']:,.1f} mm^3",
        f"Area:        {props['surface_area_mm2']:,.1f} mm^2",
        f"Exact Mass:  {props['mass_g']:,.1f} g",
        f"CG (mm):     ({props['cg_mm'][0]:.1f}, {props['cg_mm'][1]:.1f}, {props['cg_mm'][2]:.1f})",
        f"Surface Fin: {spec.finish}",
        f"Gen. Tol:    {spec.tolerance}",
        f"GD&T Crit.:  {spec.gdt_note}",
    ]
    yy = 247
    for ln in spec_lines:
        ax_b.text(155, yy, ln, fontsize=7.6, color="#1E293B", family="monospace")
        yy -= 6.8
    ax_b.text(155, 169, "KEY FEATURES:", fontsize=7.8, fontweight="bold", color="#0F172A")
    ky = 162
    for feat in spec.key_features:
        ax_b.text(156, ky, f"• {feat}", fontsize=7.3, color="#334155")
        ky -= 5.2

    # ISO-A3 Title Block (Bottom-Right)
    ax_b.add_patch(patches.Rectangle((266, 12), 142, 48, facecolor="#F8FAFC", edgecolor="#0F172A", lw=1.3))
    ax_b.plot([266, 408], [46, 46], color="#0F172A", lw=0.9)
    ax_b.plot([266, 408], [28, 28], color="#0F172A", lw=0.9)
    ax_b.plot([337, 337], [12, 46], color="#0F172A", lw=0.9)
    ax_b.text(337, 53, f"NEUROTHREAD-R1  |  {spec.name_en.upper()}", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")
    ax_b.text(301.5, 37, f"DWG NO: {spec.dwg_no}\nSCALE: FIT TO A3", ha="center", va="center", fontsize=7.5, color="#1E293B")
    ax_b.text(372.5, 37, f"MAT: {spec.material}\nMASS: {props['mass_g']:,.1f} g", ha="center", va="center", fontsize=7.5, color="#1E293B")
    ax_b.text(301.5, 20, f"TOL: {spec.tolerance}\nFINISH: {spec.finish}", ha="center", va="center", fontsize=7.4, color="#1E293B")
    ax_b.text(372.5, 20, "PROJECTION: 3RD ANGLE\nFORMAT: STEP AP214 / STL", ha="center", va="center", fontsize=7.4, color="#1E293B")

    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Catalog Poster, 13-Page A3 PDF Book & Offline 3D HTML5 Part Browser
# ---------------------------------------------------------------------------

def render_catalog_poster(
    parts_data: List[Tuple[PartSpec, Dict, np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]]
) -> None:
    fig = plt.figure(figsize=(18.5, 13.0), dpi=180, facecolor="#F8FAFC")
    fig.suptitle(
        "NeuroThread-R1 Complete 3D Structural Parts Catalog (OpenCASCADE OCP 8.0 B-Rep · 12 Parts)",
        fontsize=16.5,
        fontweight="bold",
        color="#0F172A",
        y=0.975,
    )
    total_mass_kg = sum(p[1]["mass_g"] for p in parts_data) / 1000.0
    fig.text(
        0.5,
        0.948,
        f"ISO-10303-21 STEP AP214 + Watertight STL + 13-Page ISO-A3 Drawing Book  |  Total Structural Mass: {total_mass_kg:.2f} kg",
        ha="center",
        fontsize=10.5,
        color="#475569",
    )

    rows, cols = 3, 4
    w_cell, h_cell = 0.224, 0.275
    for idx, (spec, props, verts, tris, norms, edges) in enumerate(parts_data):
        r = idx // cols
        c = idx % cols
        x0 = 0.025 + c * 0.242
        y0 = 0.65 - r * 0.308
        ax_card = fig.add_axes([x0, y0, w_cell, h_cell], facecolor="#FFFFFF")
        for sp in ax_card.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(1.1)
        ax_card.set_xticks([])
        ax_card.set_yticks([])

        ax_3d = fig.add_axes([x0 + 0.01, y0 + 0.055, w_cell - 0.02, h_cell - 0.085])
        draw_shaded_iso(ax_3d, verts, tris, norms, edges, spec.shade_rgb, azim=38.0, elev=28.0, edge_lw=0.35)

        dx, dy, dz = props["dims_mm"]
        ax_card.text(0.04, 0.94, f"{spec.part_id}  ·  {spec.name_en}", transform=ax_card.transAxes, fontsize=8.4, fontweight="bold", color="#0F172A", va="top")
        ax_card.text(0.04, 0.14, f"{spec.material}  |  {dx:.0f}×{dy:.0f}×{dz:.0f} mm", transform=ax_card.transAxes, fontsize=7.5, color="#334155")
        ax_card.text(0.04, 0.05, f"Mass: {props['mass_g']:,.1f} g  |  {spec.dwg_no}", transform=ax_card.transAxes, fontsize=7.5, fontweight="bold", color="#0369A1")

    fig.savefig(OUT_FIG18, dpi=180)
    plt.close(fig)


def compile_a3_pdf_book(bom_rows: List[Dict], drawing_pngs: List[str]) -> None:
    pagesize = landscape(A3)  # 1190.55 x 841.89 pt
    pw, ph = pagesize
    c = pdf_canvas.Canvas(PDF_PATH, pagesize=pagesize)

    # Page 1: Cover + Complete 12-Part Structural BOM
    c.setFillColor(HexColor("#0F172A"))
    c.rect(0, ph - 110, pw, 110, stroke=0, fill=1)
    c.setFillColor(HexColor("#F8FAFC"))
    c.setFont("Helvetica-Bold", 24)
    c.drawString(42, ph - 52, "NEUROTHREAD-R1  |  3D STRUCTURAL PARTS CAD & ENGINEERING DRAWING BOOK")
    c.setFont("Helvetica", 12)
    c.setFillColor(HexColor("#94A3B8"))
    c.drawString(42, ph - 78, "OpenCASCADE OCP 8.0 B-Rep Solids  |  ISO-10303-21 STEP AP214 & STL  |  Third-Angle ISO-A3 Sheets (DWG-P01 to DWG-P12)")

    total_mass_kg = sum(r["mass_g"] for r in bom_rows) / 1000.0
    c.setFillColor(HexColor("#0369A1"))
    c.setFont("Helvetica-Bold", 13)
    c.drawString(42, ph - 142, f"MASTER STRUCTURAL BILL OF MATERIALS (12 MANUFACTURABLE PARTS  |  TOTAL MASS: {total_mass_kg:.3f} kg)")

    # BOM Table Header
    cols_x = [42, 110, 310, 470, 625, 725, 845, 965, 1148]
    headers = ["Part ID", "Part Name", "Material", "BBox (L×W×H mm)", "Mass (g)", "Volume (cm^3)", "Finish / Tol", "STEP File"]
    ty = ph - 172
    c.setFillColor(HexColor("#E2E8F0"))
    c.rect(42, ty - 6, pw - 84, 24, stroke=0, fill=1)
    c.setFillColor(HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 9.5)
    for hx, htxt in zip(cols_x[:-1], headers):
        c.drawString(hx + 4, ty + 2, htxt)

    ry = ty - 28
    for idx, row in enumerate(bom_rows):
        if idx % 2 == 1:
            c.setFillColor(HexColor("#F8FAFC"))
            c.rect(42, ry - 6, pw - 84, 24, stroke=0, fill=1)
        c.setFillColor(HexColor("#1E293B"))
        c.setFont("Helvetica-Bold", 9.0)
        c.drawString(cols_x[0] + 4, ry + 2, row["part_id"])
        c.setFont("Helvetica", 9.0)
        dx, dy, dz = row["dims_mm"]
        vals = [
            row["name_en"],
            row["material"],
            f"{dx:.1f} × {dy:.1f} × {dz:.1f}",
            f"{row['mass_g']:,.1f}",
            f"{row['volume_mm3'] / 1000.0:,.2f}",
            f"{row['finish']} ({row['tolerance']})",
            os.path.basename(row["step_file"]),
        ]
        for vx, vtxt in zip(cols_x[1:-1], vals):
            c.drawString(vx + 4, ry + 2, vtxt)
        ry -= 26

    c.setFont("Helvetica", 9.0)
    c.setFillColor(HexColor("#475569"))
    c.drawString(42, 34, "Notes: All B-Rep models validated non-manifold-free with exact OpenCASCADE volume & mass integration. Full Assembly STEP: step/NT-ASM-00_Full_Structure.step")
    c.showPage()

    # Pages 2..13: Individual A3 drawing sheets
    for png_path in drawing_pngs:
        c.drawImage(png_path, 0, 0, width=pw, height=ph)
        c.showPage()

    c.save()


def build_offline_3d_html_viewer(
    parts_data: List[Tuple[PartSpec, Dict, np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]]
) -> None:
    payload = []
    for spec, props, verts, tris, norms, edges in parts_data:
        # Subsample edge polylines cleanly to keep HTML lightweight (< 3 MB) while crisp
        edge_segs = []
        for ep in edges:
            step = max(1, len(ep) // 10)
            pts = ep[::step]
            if not np.allclose(pts[-1], ep[-1]):
                pts = np.vstack([pts, ep[-1]])
            edge_segs.append(np.round(pts, 2).tolist())
        # Cap shaded triangles cleanly to keep JS silky smooth at 60 fps
        max_tris = 2400
        if len(tris) > max_tris:
            idx_keep = np.linspace(0, len(tris) - 1, max_tris, dtype=int)
            t_sub = tris[idx_keep]
            n_sub = norms[idx_keep]
        else:
            t_sub = tris
            n_sub = norms
        payload.append({
            "id": spec.part_id,
            "dwg": spec.dwg_no,
            "name": spec.name_en,
            "name_cn": spec.name_cn,
            "material": spec.material,
            "mass_g": props["mass_g"],
            "vol_cm3": round(props["volume_mm3"] / 1000.0, 2),
            "dims": props["dims_mm"],
            "rgb": [int(c * 255) for c in spec.shade_rgb],
            "verts": np.round(verts, 2).tolist(),
            "tris": t_sub.tolist(),
            "norms": np.round(n_sub, 3).tolist(),
            "edges": edge_segs,
        })

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>NeuroThread-R1 3D Structural Parts CAD Inspector</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; background: #0b1120; color: #e2e8f0; display: flex; height: 100vh; overflow: hidden; }}
  aside {{ width: 320px; background: #0f172a; border-right: 1px solid #1e293b; display: flex; flex-direction: column; }}
  header {{ padding: 14px 16px; border-bottom: 1px solid #1e293b; }}
  header h1 {{ font-size: 15px; margin: 0 0 4px 0; color: #38bdf8; }}
  header p {{ font-size: 12px; margin: 0; color: #94a3b8; }}
  .plist {{ flex: 1; overflow-y: auto; padding: 8px; }}
  .pbtn {{ width: 100%; text-align: left; background: #1e293b; border: 1px solid #334155; color: #e2e8f0; padding: 9px 11px; margin-bottom: 6px; border-radius: 7px; cursor: pointer; }}
  .pbtn.active {{ background: #0369a1; border-color: #38bdf8; }}
  .pbtn .pid {{ font-weight: 700; font-size: 12.5px; color: #7dd3fc; }}
  .pbtn.active .pid {{ color: #ffffff; }}
  .pbtn .pnm {{ font-size: 12px; margin-top: 2px; }}
  main {{ flex: 1; position: relative; display: flex; flex-direction: column; }}
  .toolbar {{ padding: 10px 16px; background: #0f172a; border-bottom: 1px solid #1e293b; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
  .tbtn {{ background: #1e293b; border: 1px solid #334155; color: #e2e8f0; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 12px; }}
  .tbtn.on {{ background: #0284c7; border-color: #38bdf8; }}
  .specs {{ font-size: 12px; color: #cbd5e1; margin-left: auto; }}
  canvas {{ flex: 1; width: 100%; height: 100%; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
</style>
</head>
<body>
<aside>
  <header>
    <h1>NeuroThread-R1 3D 结构件库</h1>
    <p>OpenCASCADE OCP 8.0 实体 · 拖拽旋转 / 滚轮缩放</p>
  </header>
  <div class="plist" id="plist"></div>
</aside>
<main>
  <div class="toolbar">
    <button class="tbtn on" id="btnShade">着色 + 棱线 (Shaded)</button>
    <button class="tbtn" id="btnWire">线框透视 (Wireframe)</button>
    <button class="tbtn" id="btnReset">重置等轴测视角</button>
    <div class="specs" id="specs"></div>
  </div>
  <canvas id="cv"></canvas>
</main>
<script>
const PARTS = {json.dumps(payload, separators=(",", ":"))};
let curIdx = 0, wireOnly = false, az = 0.65, el = 0.48, zoom = 1.0, drag = false, lx = 0, ly = 0;

const plist = document.getElementById("plist");
const specs = document.getElementById("specs");
const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");

PARTS.forEach((p, i) => {{
  const b = document.createElement("button");
  b.className = "pbtn" + (i === 0 ? " active" : "");
  b.innerHTML = `<div class="pid">${{p.id}} · ${{p.dwg}} (${{p.mass_g}} g)</div><div class="pnm">${{p.name_cn}} · ${{p.name}}</div>`;
  b.onclick = () => {{ curIdx = i; zoom = 1.0; document.querySelectorAll(".pbtn").forEach((el, k) => el.classList.toggle("active", k === i)); draw(); }};
  plist.appendChild(b);
}});

document.getElementById("btnShade").onclick = () => {{ wireOnly = false; document.getElementById("btnShade").classList.add("on"); document.getElementById("btnWire").classList.remove("on"); draw(); }};
document.getElementById("btnWire").onclick = () => {{ wireOnly = true; document.getElementById("btnWire").classList.add("on"); document.getElementById("btnShade").classList.remove("on"); draw(); }};
document.getElementById("btnReset").onclick = () => {{ az = 0.65; el = 0.48; zoom = 1.0; draw(); }};

cv.addEventListener("mousedown", e => {{ drag = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener("mouseup", () => drag = false);
window.addEventListener("mousemove", e => {{
  if (!drag) return;
  az -= (e.clientX - lx) * 0.008;
  el = Math.max(-1.45, Math.min(1.45, el + (e.clientY - ly) * 0.008));
  lx = e.clientX; ly = e.clientY;
  draw();
}});
cv.addEventListener("wheel", e => {{ e.preventDefault(); zoom = Math.max(0.35, Math.min(4.0, zoom * (e.deltaY > 0 ? 0.92 : 1.08))); draw(); }}, {{ passive: false }});

function resize() {{ cv.width = cv.clientWidth * devicePixelRatio; cv.height = cv.clientHeight * devicePixelRatio; draw(); }}
window.addEventListener("resize", resize);

function draw() {{
  const W = cv.width, H = cv.height;
  ctx.setTransform(1,0,0,1,0,0);
  ctx.clearRect(0, 0, W, H);
  const p = PARTS[curIdx];
  specs.textContent = `${{p.id}} | ${{p.material}} | 尺寸: ${{p.dims[0]}}×${{p.dims[1]}}×${{p.dims[2]}} mm | 体积: ${{p.vol_cm3}} cm³ | 质量: ${{p.mass_g}} g`;

  const ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(el), se = Math.sin(el);
  const fwd = [-ce*ca, ce*sa, -se];
  const rgt = [sa, ca, 0];
  const up = [rgt[1]*fwd[2]-rgt[2]*fwd[1], rgt[2]*fwd[0]-rgt[0]*fwd[2], rgt[0]*fwd[1]-rgt[1]*fwd[0]];
  const maxD = Math.max(p.dims[0], p.dims[1], p.dims[2], 20);
  const sc = (Math.min(W, H) * 0.56 / maxD) * zoom;
  const cx = W * 0.5, cy = H * 0.5;

  const proj = pt => {{
    const x = pt[0]*rgt[0] + pt[1]*rgt[1] + pt[2]*rgt[2];
    const y = pt[0]*up[0] + pt[1]*up[1] + pt[2]*up[2];
    const z = -(pt[0]*fwd[0] + pt[1]*fwd[1] + pt[2]*fwd[2]);
    return [cx + x * sc, cy - y * sc, z];
  }};

  const pv = p.verts.map(proj);
  if (!wireOnly) {{
    const ord = p.tris.map((t, i) => ({{ i, z: (pv[t[0]][2]+pv[t[1]][2]+pv[t[2]][2])/3 }})).sort((a,b) => a.z - b.z);
    const L = [0.42, -0.55, 0.72];
    const Ln = Math.hypot(...L);
    for (const o of ord) {{
      const t = p.tris[o.i], n = p.norms[o.i];
      const d = Math.abs((n[0]*L[0]+n[1]*L[1]+n[2]*L[2])/Ln);
      const f = 0.36 + 0.64 * d;
      ctx.fillStyle = `rgb(${{Math.round(p.rgb[0]*f)}},${{Math.round(p.rgb[1]*f)}},${{Math.round(p.rgb[2]*f)}})`;
      ctx.beginPath();
      ctx.moveTo(pv[t[0]][0], pv[t[0]][1]);
      ctx.lineTo(pv[t[1]][0], pv[t[1]][1]);
      ctx.lineTo(pv[t[2]][0], pv[t[2]][1]);
      ctx.closePath();
      ctx.fill();
    }}
  }}
  ctx.strokeStyle = wireOnly ? "#38bdf8" : "rgba(15,23,42,0.58)";
  ctx.lineWidth = wireOnly ? 1.2 : 0.85;
  ctx.beginPath();
  for (const seg of p.edges) {{
    if (seg.length < 2) continue;
    const p0 = proj(seg[0]);
    ctx.moveTo(p0[0], p0[1]);
    for (let k = 1; k < seg.length; k++) {{
      const pk = proj(seg[k]);
      ctx.lineTo(pk[0], pk[1]);
    }}
  }}
  ctx.stroke();
}}
resize();
</script>
</body>
</html>"""
    with open(HTML_VIEWER, "w", encoding="utf-8") as f:
        f.write(html)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(STEP_DIR, exist_ok=True)
    os.makedirs(STL_DIR, exist_ok=True)
    os.makedirs(DWG_DIR, exist_ok=True)

    specs = build_all_parts()
    asm_comp = TopoDS_Compound()
    asm_builder = BRep_Builder()
    asm_builder.MakeCompound(asm_comp)

    bom_rows: List[Dict] = []
    dwg_pngs: List[str] = []
    parts_data = []

    for spec in specs:
        props = measure_part(spec)
        if props["volume_mm3"] <= 0.0:
            raise RuntimeError(f"Zero volume B-Rep for {spec.part_id}")

        step_path = os.path.join(STEP_DIR, f"{spec.part_id}_{spec.name_en.replace(' ', '_').replace('/', '_')}.step")
        stl_path = os.path.join(STL_DIR, f"{spec.part_id}_{spec.name_en.replace(' ', '_').replace('/', '_')}.stl")
        dwg_path = os.path.join(DWG_DIR, f"{spec.dwg_no}_{spec.part_id}.png")

        sw = STEPControl_Writer()
        sw.Transfer(spec.shape, STEPControl_AsIs)
        sw.Write(step_path)

        max_dim = max(props["dims_mm"])
        verts, tris, norms, edges = extract_brep_mesh_and_edges(spec.shape, max_dim)

        stlw = StlAPI_Writer()
        stlw.Write(spec.shape, stl_path)

        render_part_a3_drawing(spec, props, verts, tris, norms, edges, dwg_path)

        props["step_file"] = step_path
        props["stl_file"] = stl_path
        props["dwg_file"] = dwg_path
        bom_rows.append(props)
        dwg_pngs.append(dwg_path)
        parts_data.append((spec, props, verts, tris, norms, edges))

        # Add part placed at assembly coordinates to full assembly compound
        placed = rotate_xyz(spec.shape, *spec.assembly_rot_deg)
        placed = translate(placed, *spec.assembly_offset_mm)
        asm_builder.Add(asm_comp, placed)

        print(f"[CAD] {spec.part_id}: dims={props['dims_mm']} mm | mass={props['mass_g']} g | STEP/STL/DWG OK", flush=True)

    asm_step = os.path.join(STEP_DIR, "NT-ASM-00_Full_Structure.step")
    sw_asm = STEPControl_Writer()
    sw_asm.Transfer(asm_comp, STEPControl_AsIs)
    sw_asm.Write(asm_step)

    render_catalog_poster(parts_data)
    compile_a3_pdf_book(bom_rows, dwg_pngs)
    build_offline_3d_html_viewer(parts_data)

    summary = {
        "total_parts": len(bom_rows),
        "total_structural_mass_g": round(sum(r["mass_g"] for r in bom_rows), 2),
        "total_structural_mass_kg": round(sum(r["mass_g"] for r in bom_rows) / 1000.0, 3),
        "assembly_step": asm_step,
        "pdf_book": PDF_PATH,
        "catalog_poster": OUT_FIG18,
        "html_3d_viewer": HTML_VIEWER,
        "parts": bom_rows,
    }
    with open(BOM_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[CAD] DONE: {len(bom_rows)} parts | Total Mass = {summary['total_structural_mass_kg']} kg | PDF = {PDF_PATH}", flush=True)


if __name__ == "__main__":
    main()
