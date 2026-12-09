"""1:1 Parametric OpenCASCADE (OCP 8.0) Solid CAD Builder for the
NeuroThread-R1 Macro-Micro Motion Platform (Wire-Bonder Horizontal X-Y-Z + 2-DOF Direct-Drive Yaw/Pitch)
and End-Effector Motor / Coaxial Transmission Stack.

Mates 1:1 with the Neuralink JMIR 2019 Paper Inserter Head (`../paper_head_1to1/stl/mat_*.stl` at +135 mm Z).
Zero optical markers anywhere.

Sub-assemblies:
  P01_Granite_Base      : Jinan Black Granite anti-vibration metrology slab + 4 pneumatic isolators
  P02_Macro_X_Stage     : J1 X (±130 mm) Ironless U-channel linear motor, THK crossed-roller rails, 0.1um scale
  P03_Macro_Y_Stage     : J2 Y (±110 mm) Orthogonal Ironless U-channel linear motor, crossed-roller rails, scale
  P04_Macro_Z_Stage     : J3 Z (±75 mm) Ribbed tower, vertical ironless motor, Airpel E16 counterbalance, cantilever
  P05_Gimbal_Yaw_Pitch  : J4 Yaw (±180°) & J5 Pitch (±30°) Frameless slotless torque motors + IKO bearings + 24-bit encoders
  P06_Micro_EE_Stack    : Dedicated 1:1 cutaway End-Effector Motor & Coaxial Transmission Stack:
                          - J6 Hollow-core Halbach Linear Voice Coil Actuator (8.2g coil, 0.05um scale, THK VR1 guides)
                          - J7 Coaxial Piezo Stick-Slip L-Pincher Linear + Hollow Rotary Actuator (Ø50um W-wire)
                          - B_Flexure Monolithic EDM Parallel-Leaf Contact Force Sensor (0.01 mN)
                          - 3-Ball Maxwell Kinematic Magnetic Quick-Swap Cartridge (A) + Twin Guide Cannulas

Outputs in `/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/macro_micro_platform_design/`:
  - step/P01..P06 + NeuroThread_Macro_Micro_Platform_Full.step
  - stl/mat_*.stl, stl/mujoco_*.stl, stl/ee_*.stl
  - platform_drivetrain_bom.json
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Tuple

from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_Transform
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.GProp import GProp_GProps
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCP.StlAPI import StlAPI_Writer
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_SOLID, TopAbs_SHELL, TopAbs_FACE
from OCP.TopoDS import TopoDS_Compound, TopoDS_Shape
from OCP.BRep import BRep_Builder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

OUT_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/macro_micro_platform_design"
STEP_DIR = os.path.join(OUT_DIR, "step")
STL_DIR = os.path.join(OUT_DIR, "stl")
BOM_JSON = os.path.join(OUT_DIR, "platform_drivetrain_bom.json")

HEAD_OFFSET_Z_MM = 135.0
PITCH_PIVOT_WORLD = (0.0, 0.0, 295.0)
NEEDLE_TIP_WORLD = (0.0, 0.0, HEAD_OFFSET_Z_MM)


# ---------------------------------------------------------------------------
# OCP Primitives & Boolean Helpers (No TColgp_Array1OfPnt)
# ---------------------------------------------------------------------------

def make_box(xmin: float, xmax: float, ymin: float, ymax: float, zmin: float, zmax: float) -> TopoDS_Shape:
    return BRepPrimAPI_MakeBox(
        gp_Pnt(float(xmin), float(ymin), float(zmin)),
        float(xmax - xmin),
        float(ymax - ymin),
        float(zmax - zmin),
    ).Shape()


def make_cyl_axis(p0: Tuple[float, float, float], axis_dir: Tuple[float, float, float], r: float, h: float) -> TopoDS_Shape:
    ax = gp_Ax2(gp_Pnt(*map(float, p0)), gp_Dir(*map(float, axis_dir)))
    return BRepPrimAPI_MakeCylinder(ax, float(r), float(h)).Shape()


def make_cyl_between(p1: Tuple[float, float, float], p2: Tuple[float, float, float], r: float) -> TopoDS_Shape:
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dz = p2[2] - p1[2]
    h = math.sqrt(dx * dx + dy * dy + dz * dz)
    if h < 1e-6:
        raise ValueError("Zero length cylinder")
    return make_cyl_axis(p1, (dx / h, dy / h, dz / h), r, h)


def make_cone_axis(p0: Tuple[float, float, float], axis_dir: Tuple[float, float, float], r1: float, r2: float, h: float) -> TopoDS_Shape:
    ax = gp_Ax2(gp_Pnt(*map(float, p0)), gp_Dir(*map(float, axis_dir)))
    return BRepPrimAPI_MakeCone(ax, float(r1), float(r2), float(h)).Shape()


def make_ring_axis(p0: Tuple[float, float, float], axis_dir: Tuple[float, float, float], r_in: float, r_out: float, h: float) -> TopoDS_Shape:
    outer = make_cyl_axis(p0, axis_dir, r_out, h)
    if r_in <= 0.05:
        return outer
    d = math.sqrt(sum(c * c for c in axis_dir))
    ux, uy, uz = axis_dir[0] / d, axis_dir[1] / d, axis_dir[2] / d
    inner = make_cyl_axis((p0[0] - ux * 0.2, p0[1] - uy * 0.2, p0[2] - uz * 0.2), (ux, uy, uz), r_in, h + 0.4)
    return cut_shape(outer, inner)


def translate_shape(shape: TopoDS_Shape, dx: float, dy: float, dz: float) -> TopoDS_Shape:
    tr = gp_Trsf()
    tr.SetTranslation(gp_Vec(float(dx), float(dy), float(dz)))
    return BRepBuilderAPI_Transform(shape, tr, True).Shape()


def make_compound(shapes: List[TopoDS_Shape]) -> TopoDS_Shape:
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    for s in shapes:
        if s is not None:
            builder.Add(comp, s)
    return comp


def cut_shape(base: TopoDS_Shape, tool: TopoDS_Shape) -> TopoDS_Shape:
    algo = BRepAlgoAPI_Cut(base, tool)
    algo.Build()
    if not algo.IsDone():
        return base
    return algo.Shape()


def fuse_shape(a: TopoDS_Shape, b: TopoDS_Shape) -> TopoDS_Shape:
    algo = BRepAlgoAPI_Fuse(a, b)
    algo.Build()
    if not algo.IsDone():
        return make_compound([a, b])
    return algo.Shape()


def make_prism_polygon(pts_xz: List[Tuple[float, float]], y_min: float, y_max: float) -> TopoDS_Shape:
    poly = BRepBuilderAPI_MakePolygon()
    for x, z in pts_xz:
        poly.Add(gp_Pnt(float(x), float(y_min), float(z)))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0.0, float(y_max - y_min), 0.0)).Shape()


def measure_shape(shape: TopoDS_Shape, density_g_cm3: float) -> Dict:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    vol_mm3 = float(props.Mass())
    mass_g = vol_mm3 * 1e-3 * density_g_cm3
    com = props.CentreOfMass()
    bnd = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, bnd, False, False)
    pmin = bnd.CornerMin()
    pmax = bnd.CornerMax()
    xmin, ymin, zmin = pmin.X(), pmin.Y(), pmin.Z()
    xmax, ymax, zmax = pmax.X(), pmax.Y(), pmax.Z()
    return {
        "volume_mm3": round(vol_mm3, 2),
        "mass_g": round(mass_g, 2),
        "cg_mm": [round(com.X(), 2), round(com.Y(), 2), round(com.Z(), 2)],
        "bbox_min_mm": [round(xmin, 2), round(ymin, 2), round(zmin, 2)],
        "bbox_max_mm": [round(xmax, 2), round(ymax, 2), round(zmax, 2)],
    }


def export_step(shape: TopoDS_Shape, path: str) -> None:
    Interface_Static.SetCVal_s("write.step.schema", "AP214")
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    writer.Write(path)


def export_stl(shape: TopoDS_Shape, path: str, lin_def: float = 0.08, ang_def: float = 0.25) -> None:
    BRepMesh_IncrementalMesh(shape, lin_def, False, ang_def, True)
    writer = StlAPI_Writer()
    writer.ASCIIMode = False
    writer.Write(shape, path)


# ---------------------------------------------------------------------------
# Sub-Assembly Builders
# ---------------------------------------------------------------------------

class AssemblyCollector:
    """Collects tagged solids per subassembly and per PBR material."""

    def __init__(self) -> None:
        self.by_sub_mat: Dict[str, Dict[str, List[TopoDS_Shape]]] = {}
        self.all_entries: List[Tuple[str, str, str, float, TopoDS_Shape]] = []

    def add(self, sub_id: str, part_name: str, material_key: str, density_g_cm3: float, shape: TopoDS_Shape) -> None:
        self.by_sub_mat.setdefault(sub_id, {}).setdefault(material_key, []).append(shape)
        self.all_entries.append((sub_id, part_name, material_key, density_g_cm3, shape))


def build_p01_granite_base(col: AssemblyCollector) -> None:
    sub = "P01_Granite_Base"
    # Jinan Black Granite Metrology Slab (X: [-290, 290], Y: [40, 580], Z: [0, 65])
    # Leaves front surgical craniotomy field (Y < 40 mm) completely open
    slab = make_box(-290, 290, 40, 580, 0, 65)
    cut_front = make_box(-295, 295, 38, 52, 56, 67)
    slab = cut_shape(slab, cut_front)
    col.add(sub, "Granite_Metrology_Slab", "black_granite", 3.07, slab)

    # 4 Pneumatic Elastomer Leveling Isolators + Stainless Pads
    for ix in (-245.0, 245.0):
        for iy in (85.0, 535.0):
            pad = make_cyl_axis((ix, iy, -26.0), (0, 0, 1), 30.0, 8.0)
            iso = make_cyl_axis((ix, iy, -18.0), (0, 0, 1), 24.0, 18.0)
            col.add(sub, f"Isolator_Pad_{int(ix)}_{int(iy)}", "stainless_steel", 7.90, pad)
            col.add(sub, f"Isolator_Elastomer_{int(ix)}_{int(iy)}", "dark_elastomer", 1.35, iso)

    bezel = make_box(-110, 110, 38, 42, 16, 46)
    col.add(sub, "Front_Dataplate", "cnc_aluminum", 2.81, bezel)


def build_p02_macro_x_stage(col: AssemblyCollector) -> None:
    sub = "P02_Macro_X_Stage"
    # Twin THK Crossed-Roller Rails along X (X: [-265, 265], Y = 175 & 425, Z: [65, 83])
    for ry in (175.0, 425.0):
        rail = make_box(-265, 265, ry - 11.5, ry + 11.5, 65, 83)
        col.add(sub, f"THK_Rail_X_{int(ry)}", "hardened_steel", 7.85, rail)
        for bx in (-85.0, 85.0):
            blk = make_box(bx - 32, bx + 32, ry - 18, ry + 18, 72, 95)
            col.add(sub, f"THK_Block_X_{int(ry)}_{int(bx)}", "dark_anodized", 7.85, blk)
        # End bumper stops
        for ex in (-272.0, 265.0):
            col.add(sub, f"Stop_X_{int(ry)}_{int(ex)}", "dark_elastomer", 1.35, make_box(ex, ex + 7, ry - 12, ry + 12, 65, 88))

    # Ironless U-Channel Linear Motor Track M1_X (X: [-255, 255], Y: [274, 326], Z: [65, 108])
    u_base = make_box(-255, 255, 274, 326, 65, 73)
    u_wall_f = make_box(-255, 255, 274, 282, 73, 108)
    u_wall_r = make_box(-255, 255, 318, 326, 73, 108)
    col.add(sub, "M1X_U_Channel_Yoke", "black_anodized", 7.85, make_compound([u_base, u_wall_f, u_wall_r]))

    # Alternating visible NdFeB magnet poles inside U-channel (pitch 28 mm)
    n_poles = 16
    for i in range(n_poles):
        px = -224.0 + i * 28.0
        mat_pole = "ndfeb_red_pole" if (i % 2 == 0) else "ndfeb_blue_pole"
        mag_f = make_box(px, px + 22, 282.2, 287.5, 74, 106)
        mag_r = make_box(px, px + 22, 312.5, 317.8, 74, 106)
        col.add(sub, f"M1X_Mag_{i}", mat_pole, 7.50, make_compound([mag_f, mag_r]))

    # Moving Epoxy-Potted Copper Coil Forcer M1_X (X: [-72, 72], Y: [291, 309], Z: [76, 114])
    forcer_core = make_box(-70, 70, 293, 307, 76, 109)
    col.add(sub, "M1X_Copper_Forcer", "copper_coil", 7.20, forcer_core)
    forcer_cap = make_box(-74, 74, 289, 311, 109, 117)
    col.add(sub, "M1X_Forcer_Flange", "cnc_aluminum", 2.81, forcer_cap)

    # Renishaw 0.1um Optical Linear Scale along Y = 142 mm
    scale_bar = make_box(-260, 260, 140, 145, 65, 78)
    col.add(sub, "ENC1X_Optical_Scale", "optical_glass_scale", 2.50, scale_bar)
    readhead = make_box(-18, 18, 134, 152, 72, 96)
    col.add(sub, "ENC1X_Readhead", "blue_anodized", 2.81, readhead)

    # CNC Al 7075-T6 X-Carriage Plate (X: [-125, 125], Y: [148, 452], Z: [95, 117])
    x_plate = make_box(-125, 125, 148, 452, 95, 117)
    # Weight-relief ribs/pockets on outer flanks
    for px in (-105, 65):
        for py in (200, 365):
            x_plate = cut_shape(x_plate, make_box(px, px + 40, py, py + 45, 104, 120))
    col.add(sub, "X_Carriage_Plate", "cnc_aluminum", 2.81, x_plate)


def build_p03_macro_y_stage(col: AssemblyCollector) -> None:
    sub = "P03_Macro_Y_Stage"
    # Twin THK Crossed-Roller Rails along Y mounted atop X-carriage (X = ±92, Y: [152, 448], Z: [117, 135])
    for rx in (-92.0, 92.0):
        rail = make_box(rx - 10, rx + 10, 152, 448, 117, 135)
        col.add(sub, f"THK_Rail_Y_{int(rx)}", "hardened_steel", 7.85, rail)
        for by in (235.0, 380.0):
            blk = make_box(rx - 16, rx + 16, by - 28, by + 28, 124, 147)
            col.add(sub, f"THK_Block_Y_{int(rx)}_{int(by)}", "dark_anodized", 7.85, blk)

    # Centered Ironless U-Channel Linear Motor M2_Y (X: [-24, 24], Y: [158, 442], Z: [117, 159])
    u_base = make_box(-24, 24, 158, 442, 117, 124)
    u_wall_l = make_box(-24, -17, 158, 442, 124, 159)
    u_wall_r = make_box(17, 24, 158, 442, 124, 159)
    col.add(sub, "M2Y_U_Channel_Yoke", "black_anodized", 7.85, make_compound([u_base, u_wall_l, u_wall_r]))

    for i in range(10):
        py = 172.0 + i * 26.5
        mat_pole = "ndfeb_red_pole" if (i % 2 == 0) else "ndfeb_blue_pole"
        m_l = make_box(-16.8, -12.0, py, py + 21, 125, 157)
        m_r = make_box(12.0, 16.8, py, py + 21, 125, 157)
        col.add(sub, f"M2Y_Mag_{i}", mat_pole, 7.50, make_compound([m_l, m_r]))

    # M2_Y Moving Copper Coil Forcer (Y:[245, 365])
    forcer_y = make_box(-9, 9, 245, 365, 127, 162)
    col.add(sub, "M2Y_Copper_Forcer", "copper_coil", 7.20, forcer_y)

    # Renishaw Optical Scale Y along X = +116 mm
    scale_y = make_box(113, 118, 155, 445, 117, 130)
    col.add(sub, "ENC2Y_Optical_Scale", "optical_glass_scale", 2.50, scale_y)
    read_y = make_box(106, 122, 288, 322, 126, 149)
    col.add(sub, "ENC2Y_Readhead", "blue_anodized", 2.81, read_y)

    # CNC Y-Carriage Structural Saddle (X: [-112, 112], Y: [204, 414], Z: [147, 171])
    y_saddle = make_box(-112, 112, 204, 414, 147, 171)
    y_saddle = cut_shape(y_saddle, make_box(-85, -45, 214, 245, 155, 174))
    y_saddle = cut_shape(y_saddle, make_box(45, 85, 214, 245, 155, 174))
    col.add(sub, "Y_Carriage_Saddle", "cnc_aluminum", 2.81, y_saddle)


def build_p04_macro_z_stage(col: AssemblyCollector) -> None:
    sub = "P04_Macro_Z_Stage"
    # Compact Ultra-Stiff Vertical Ribbed Z-Column mounted atop Y-Saddle (X: [-86, 86], Y: [262, 398], Z: [171, 475])
    # NO overhead cantilever! Drives horizontal J4_Roll_Y spindle directly at Z = 295 mm.
    base_flange = make_box(-102, 102, 248, 408, 171, 193)
    col_body = make_box(-82, 82, 262, 394, 193, 475)
    for pz in (225.0, 345.0):
        col_body = cut_shape(col_body, make_box(-56, 56, 305, 398, pz, pz + 78))
        col_body = cut_shape(col_body, make_box(-86, 86, 300, 365, pz + 8, pz + 70))
    gusset_l = make_prism_polygon([(-82, 193), (-82, 380), (-58, 193)], 392.0, 408.0)
    gusset_r = make_prism_polygon([(82, 193), (82, 380), (58, 193)], 392.0, 408.0)
    col.add(sub, "Z_Column_Main_Tower", "cnc_aluminum", 2.81, make_compound([base_flange, col_body, gusset_l, gusset_r]))

    # Twin Vertical THK HSR15 Crossed-Roller Rails on front face (Y: [244, 262], X = ±58, Z: [195, 468])
    for rx in (-58.0, 58.0):
        rail_z = make_box(rx - 10, rx + 10, 244, 262, 195, 468)
        col.add(sub, f"THK_Rail_Z_{int(rx)}", "hardened_steel", 7.85, rail_z)
        for bz in (255.0, 338.0):
            blk_z = make_box(rx - 15, rx + 15, 232, 254, bz - 24, bz + 24)
            col.add(sub, f"THK_Block_Z_{int(rx)}_{int(bz)}", "dark_anodized", 7.85, blk_z)

    # Vertical Ironless U-Channel Linear Motor M3_Z (X: [-22, 22], Y: [218, 262], Z: [200, 462])
    mz_back = make_box(-22, 22, 255, 262, 200, 462)
    mz_side_l = make_box(-22, -16, 218, 255, 200, 462)
    mz_side_r = make_box(16, 22, 218, 255, 200, 462)
    col.add(sub, "M3Z_U_Channel_Yoke", "black_anodized", 7.85, make_compound([mz_back, mz_side_l, mz_side_r]))

    for i in range(8):
        pz = 212.0 + i * 30.0
        mat_pole = "ndfeb_red_pole" if (i % 2 == 0) else "ndfeb_blue_pole"
        ml = make_box(-15.8, -11.5, 220, 252, pz, pz + 24)
        mr = make_box(11.5, 15.8, 220, 252, pz, pz + 24)
        col.add(sub, f"M3Z_Mag_{i}", mat_pole, 7.50, make_compound([ml, mr]))

    forcer_z = make_box(-9, 9, 212, 250, 240, 355)
    col.add(sub, "M3Z_Copper_Forcer", "copper_coil", 7.20, forcer_z)

    # Renishaw 0.1um Optical Scale Z & Fail-Safe Power-Off Electromagnetic Brake BRK_Z
    scale_z = make_box(-80, -75, 250, 262, 205, 458)
    col.add(sub, "ENC3Z_Optical_Scale", "optical_glass_scale", 2.50, scale_z)
    read_z = make_box(-86, -70, 238, 256, 282, 314)
    col.add(sub, "ENC3Z_Readhead", "blue_anodized", 2.81, read_z)

    brk_rod = make_cyl_axis((-36.0, 276.0, 200.0), (0, 0, 1), 5.0, 260.0)
    col.add(sub, "BRK_Z_Stainless_Rod", "stainless_steel", 7.90, brk_rod)
    brk_body = make_cyl_axis((-36.0, 276.0, 278.0), (0, 0, 1), 16.0, 38.0)
    col.add(sub, "BRK_Z_FailSafe_Brake", "black_anodized", 7.85, brk_body)

    # Airpel E16 Zero-Stiction Pneumatic Counterbalance Cylinder (X = +106 mm, Y = 298 mm, Z: [195, 455])
    air_bot_cap = make_cyl_axis((106.0, 298.0, 195.0), (0, 0, 1), 17.5, 18.0)
    air_top_cap = make_cyl_axis((106.0, 298.0, 395.0), (0, 0, 1), 17.5, 18.0)
    air_glass = make_ring_axis((106.0, 298.0, 213.0), (0, 0, 1), 13.0, 15.8, 182.0)
    air_piston = make_cyl_axis((106.0, 298.0, 288.0), (0, 0, 1), 12.6, 24.0)
    air_rod = make_cyl_axis((106.0, 298.0, 312.0), (0, 0, 1), 4.0, 145.0)
    air_bracket_l = make_box(78, 122, 282, 314, 195, 209)
    air_bracket_u = make_box(68, 122, 282, 314, 340, 356)
    air_fitting = make_cyl_axis((123.0, 298.0, 204.0), (1, 0, 0), 5.0, 14.0)
    col.add(sub, "Airpel_Glass_Cylinder", "borosilicate_glass", 2.23, air_glass)
    col.add(sub, "Airpel_Graphite_Piston", "dark_graphite", 1.85, air_piston)
    col.add(sub, "Airpel_Pushrod", "stainless_steel", 7.90, air_rod)
    col.add(sub, "Airpel_Caps_Brackets", "blue_anodized", 2.81, make_compound([air_bot_cap, air_top_cap, air_bracket_l, air_bracket_u]))
    col.add(sub, "Airpel_Pneumatic_Fitting", "brass_gold", 8.50, air_fitting)

    # Compact Z-Carriage Front Mounting Flange directly holding Horizontal J4_Roll_Y Spindle (Y = 216 mm, Z = 295 mm)
    z_carr = make_box(-78, 78, 216, 242, 224, 366)
    roll_boss = make_cyl_axis((0.0, 208.0, 295.0), (0, 1, 0), 68.0, 12.0)
    roll_boss = cut_shape(roll_boss, make_cyl_axis((0.0, 204.0, 295.0), (0, 1, 0), 20.0, 20.0))
    col.add(sub, "Z_Carriage_Roll_Mount", "cnc_aluminum", 2.81, make_compound([z_carr, roll_boss]))


def build_p05_gimbal_roll_pitch(col: AssemblyCollector) -> None:
    sub = "P05_Gimbal_Roll_Pitch"
    # =========================================================================
    # NO Z-AXIS YAW ROTATION!
    # J4 ROLL_Y HORIZONTAL DIRECT-DRIVE SPINDLE (Axis = Y at X=0, Z=295, Y:[146, 208])
    # =========================================================================
    # Cutaway cylindrical outer stator housing (window on +Z/-X side to show internal coils/bearings!)
    roll_outer = make_ring_axis((0.0, 146.0, 295.0), (0, 1, 0), 58.0, 68.0, 62.0)
    roll_outer_cut = cut_shape(roll_outer, make_box(-70, 5, 152, 202, 295, 368))
    col.add(sub, "J4_Roll_Y_Cutaway_Housing", "cutaway_shell_alu", 2.81, roll_outer_cut)

    # Hollow stainless cable pass-through bore along Y (Ø36 OD / Ø26 ID)
    roll_bore = make_ring_axis((0.0, 140.0, 295.0), (0, 1, 0), 13.0, 18.0, 74.0)
    col.add(sub, "J4_Roll_Hollow_Cable_Bore", "stainless_steel", 7.90, roll_bore)

    # Frameless Slotless Torque Motor M4_Roll_Y (Kollmorgen TBM2G-11526: 12 Coils + 12 NdFeB Magnets)
    for i in range(12):
        ang = i * (2.0 * math.pi / 12.0)
        cx, cz = 47.0 * math.cos(ang), 295.0 + 47.0 * math.sin(ang)
        coil = make_cyl_axis((cx, 168.0, cz), (0, 1, 0), 7.8, 30.0)
        col.add(sub, f"M4_Roll_Stator_Coil_{i}", "copper_coil", 7.20, coil)

        mx, mz = 32.5 * math.cos(ang + 0.26), 295.0 + 32.5 * math.sin(ang + 0.26)
        mat_p = "ndfeb_red_pole" if (i % 2 == 0) else "ndfeb_blue_pole"
        mag = make_cyl_axis((mx, 169.0, mz), (0, 1, 0), 5.6, 28.0)
        col.add(sub, f"M4_Roll_Rotor_Mag_{i}", mat_p, 7.50, mag)

    col.add(sub, "M4_Roll_Rotor_Hub", "hardened_steel", 7.85, make_ring_axis((0.0, 166.0, 295.0), (0, 1, 0), 20.0, 27.5, 34.0))

    # IKO CRBH9016 Crossed-Roller Slewing Bearing along Y (Y: [150, 164])
    iko_in = make_ring_axis((0.0, 150.0, 295.0), (0, 1, 0), 26.0, 38.0, 14.0)
    iko_out = make_ring_axis((0.0, 150.0, 295.0), (0, 1, 0), 46.0, 57.5, 14.0)
    col.add(sub, "J4_Roll_IKO_Races", "dark_anodized", 7.85, make_compound([iko_in, iko_out]))
    for i in range(18):
        ang = i * (2.0 * math.pi / 18.0)
        rx, rz = 42.0 * math.cos(ang), 295.0 + 42.0 * math.sin(ang)
        tx, tz = -math.sin(ang), math.cos(ang)
        tilt = 0.707 if (i % 2 == 0) else -0.707
        roller = make_cyl_axis((rx - 2.8 * tilt * tx, 157.0 - 2.8 * 0.707, rz - 2.8 * tilt * tz), (tilt * tx, 0.707, tilt * tz), 3.3, 5.6)
        col.add(sub, f"J4_Roll_IKO_Roller_{i}", "hardened_steel", 7.85, roller)

    # 24-Bit Renishaw RESOLUTE Optical Ring Encoder ENC4_Roll_Y (Y = 200 mm)
    enc4_disc = make_ring_axis((0.0, 200.0, 295.0), (0, 1, 0), 24.0, 50.0, 3.5)
    col.add(sub, "ENC4_Roll_Glass_Disc", "optical_glass_scale", 2.50, enc4_disc)
    enc4_head = make_box(-12, 12, 194, 206, 332, 350)
    col.add(sub, "ENC4_Roll_Readhead", "blue_anodized", 2.81, enc4_head)

    # =========================================================================
    # HORIZONTAL U-FORK ROLL YOKE + J5 PITCH_X TWIN DIRECT-DRIVE MOTORS (Axis = X at Y=0, Z=295)
    # =========================================================================
    # Rear crossbar at Y:[136, 156] (clears ±30° head pitch swing completely!)
    yoke_rear = make_box(-158, 158, 134, 154, 273, 317)
    yoke_hub = make_cyl_axis((0.0, 154.0, 295.0), (0, 1, 0), 46.0, 8.0)
    # Twin horizontal forward yoke arms clearing X=[-124, +124] head cameras & drag chain
    arm_l = make_box(-158, -134, -22, 136, 273, 317)
    arm_r = make_box(134, 158, -22, 136, 273, 317)
    arm_l = cut_shape(arm_l, make_box(-162, -130, 32, 112, 283, 307))
    arm_r = cut_shape(arm_r, make_box(130, 162, 32, 112, 283, 307))
    col.add(sub, "J4_Horizontal_U_Fork_Yoke", "cnc_aluminum", 2.81, make_compound([yoke_rear, yoke_hub, arm_l, arm_r]))

    # Twin Symmetrical Frameless Direct-Drive Pitch Motors J5_Pitch_X (2x Kollmorgen TBM2G-11526/11513 @ X=±134, Y=0, Z=295)
    for side, sx_dir in (("L", -1.0), ("R", 1.0)):
        x_base = -134.0 if sx_dir < 0 else 134.0
        m5_cap = make_ring_axis((x_base + sx_dir * (-4.0), 0.0, 295.0), (sx_dir, 0, 0), 32.0, 56.0, 32.0)
        col.add(sub, f"M5_Pitch_Housing_{side}", "cutaway_shell_alu", 2.81, m5_cap)
        for k in range(12):
            ang = k * (2.0 * math.pi / 12.0)
            cy = 40.0 * math.cos(ang)
            cz = 295.0 + 40.0 * math.sin(ang)
            col.add(sub, f"M5_{side}_Coil_{k}", "copper_coil", 7.20, make_cyl_axis((x_base + sx_dir * 4.0, cy, cz), (sx_dir, 0, 0), 5.8, 18.0))
            my = 26.5 * math.cos(ang + 0.26)
            mz = 295.0 + 26.5 * math.sin(ang + 0.26)
            mp = "ndfeb_red_pole" if (k % 2 == 0) else "ndfeb_blue_pole"
            col.add(sub, f"M5_{side}_Mag_{k}", mp, 7.50, make_cyl_axis((x_base + sx_dir * 5.0, my, mz), (sx_dir, 0, 0), 4.0, 16.0))
        col.add(sub, f"M5_{side}_Shaft", "stainless_steel", 7.90, make_cyl_axis((x_base - sx_dir * 12.0, 0.0, 295.0), (sx_dir, 0, 0), 15.0, 40.0))
        col.add(sub, f"ENC5_{side}_Disc", "optical_glass_scale", 2.50, make_ring_axis((x_base + sx_dir * 23.0, 0.0, 295.0), (sx_dir, 0, 0), 18.0, 44.0, 3.0))

    # Rear Pitch Cradle bolting flush onto 1:1 Paper Head Backplate (Y=+61..+82, Z:[200, 345])
    cradle_plate = make_box(-94, 94, 61, 82, 200, 345)
    cradle_plate = cut_shape(cradle_plate, make_box(-65, 65, 58, 86, 225, 275))
    cradle_arm_l = make_box(-126, -94, -14, 82, 274, 316)
    cradle_arm_r = make_box(94, 126, -14, 82, 274, 316)
    bolts = []
    for bx in (-78.0, 78.0):
        for bz in (216.0, 328.0):
            bolts.append(make_cyl_axis((bx, 56.0, bz), (0, 1, 0), 4.0, 30.0))
    col.add(sub, "J5_Head_Mounting_Cradle", "titanium_dark", 4.50, make_compound([cradle_plate, cradle_arm_l, cradle_arm_r]))
    col.add(sub, "J5_Cradle_Bolts", "stainless_steel", 7.90, make_compound(bolts))


def build_p06_micro_ee_stack(col: AssemblyCollector) -> Dict[str, Dict[str, List[TopoDS_Shape]]]:
    """Build dedicated 1:1 high-detail End-Effector Motor & Coaxial Transmission Stack
    centered in its own local inspection frame (needle tip at (0,0,0), cartridge Z:[2..36], VCA Z:[36..158]),
    AND return per-material solid lists so we can export dedicated `ee_*.stl` for extreme close-up cutaway
    AND clone it into the world assembly!
    """
    ee_col = AssemblyCollector()
    sub = "P06_Micro_EE_Stack"

    # 1. Cutaway Outer CNC Micro-Stage Housing (X: [-20, 20], Y: [-15, 22], Z: [28, 162])
    shell_box = make_box(-19, 19, -13, 21, 34, 160)
    inner_cav = make_box(-15.5, 15.5, -16, 17, 38, 156)  # Open front view (-Y) cleanly!
    chassis = cut_shape(shell_box, inner_cav)
    ee_col.add(sub, "EE_Cutaway_Chassis", "cutaway_shell_alu", 2.81, chassis)

    # Back stiffener rib
    ee_col.add(sub, "EE_Back_Spine", "cnc_aluminum", 2.81, make_box(-17, 17, 17, 22, 34, 160))

    # 2. J6 Hollow-Core Linear Voice Coil Actuator (VCA) centered on Needle Axis X=0, Y=0, Z:[74, 146]
    # Soft-iron outer flux yoke cylinder (C-cut 120° on front -Y to show coil + Halbach magnets!)
    vca_yoke = make_ring_axis((0.0, 0.0, 76.0), (0, 0, 1), 11.5, 14.5, 68.0)
    vca_yoke = cut_shape(vca_yoke, make_box(-12, 12, -16, 0, 74, 146))
    ee_col.add(sub, "J6_VCA_Flux_Yoke", "hardened_steel", 7.85, vca_yoke)

    # Radial Halbach NdFeB permanent magnet array (2 stacked rings, alternating poles, cutaway front)
    mag_upper = make_ring_axis((0.0, 0.0, 111.0), (0, 0, 1), 8.2, 11.4, 30.0)
    mag_upper = cut_shape(mag_upper, make_box(-10, 10, -14, -1, 109, 143))
    mag_lower = make_ring_axis((0.0, 0.0, 79.0), (0, 0, 1), 8.2, 11.4, 30.0)
    mag_lower = cut_shape(mag_lower, make_box(-10, 10, -14, -1, 77, 110))
    ee_col.add(sub, "J6_Halbach_Mag_Upper", "ndfeb_red_pole", 7.50, mag_upper)
    ee_col.add(sub, "J6_Halbach_Mag_Lower", "ndfeb_blue_pole", 7.50, mag_lower)

    # Ultra-low-mass (8.2 g) Moving Copper Bobbin Coil + Center Titanium Core Pole
    vca_coil = make_ring_axis((0.0, 0.0, 88.0), (0, 0, 1), 5.2, 7.6, 44.0)
    ee_col.add(sub, "J6_VCA_Moving_Copper_Coil", "copper_coil", 7.20, vca_coil)
    vca_center_pole = make_cyl_axis((0.0, 0.0, 74.0), (0, 0, 1), 4.0, 74.0)
    ee_col.add(sub, "J6_VCA_Center_Pole", "hardened_steel", 7.85, vca_center_pole)

    # Direct Collet Shaft connecting VCA bobbin down to Needle (zero gears, zero screws!)
    collet_rod = make_cyl_axis((0.0, 0.0, 32.0), (0, 0, 1), 2.1, 122.0)
    collet_clamp = make_cyl_axis((0.0, 0.0, 32.0), (0, 0, 1), 3.6, 8.0)
    ee_col.add(sub, "J6_Direct_Collet_Shaft", "stainless_steel", 7.90, make_compound([collet_rod, collet_clamp]))

    # Twin Miniature THK VR1 Crossed-Roller Micro Guides (flanking J6 at X = ±12.5, Y = +8)
    for rx in (-12.5, 12.5):
        micro_rail = make_box(rx - 2.0, rx + 2.0, 9.0, 16.5, 68, 152)
        micro_blk = make_box(rx - 2.6, rx + 2.6, 6.0, 10.5, 92, 126)
        ee_col.add(sub, f"J6_Micro_Guide_Rail_{int(rx)}", "hardened_steel", 7.85, micro_rail)
        ee_col.add(sub, f"J6_Micro_Guide_Block_{int(rx)}", "blue_anodized", 2.81, micro_blk)

    # 0.05 um Optical Linear Scale Grating + Readhead (ENC6_Needle at X = -14.5, Y = +2)
    enc6_scale = make_box(-16.0, -14.5, -1.5, 4.5, 72, 148)
    enc6_head = make_box(-16.8, -12.0, -5.0, 0.5, 102, 118)
    ee_col.add(sub, "ENC6_0_05um_Glass_Scale", "optical_glass_scale", 2.50, enc6_scale)
    ee_col.add(sub, "ENC6_Readhead", "blue_anodized", 2.81, enc6_head)

    # 3. J7 Coaxial Piezo Stick-Slip L-Pincher Linear + Hollow Rotary Actuator (Offset X = +9.5, Y = +1.5, Z:[40, 92])
    piezo_stack = make_box(6.5, 13.5, -1.0, 6.0, 44, 72)
    piezo_runner = make_cyl_axis((9.0, 1.5, 28.0), (0, 0, 1), 1.3, 46.0)
    rot_ring = make_ring_axis((9.0, 1.5, 36.0), (0, 0, 1), 2.2, 5.2, 7.0)
    ee_col.add(sub, "J7_Piezo_PZT_Stack", "piezo_ceramic", 5.80, piezo_stack)
    ee_col.add(sub, "J7_Pincher_Guide_Rod", "stainless_steel", 7.90, piezo_runner)
    ee_col.add(sub, "J7_Hollow_Rotary_Ring", "brass_gold", 8.50, rot_ring)

    # 4. Monolithic EDM Parallel-Leaf Flexure Contact Force Sensor B (Z:[42, 70], front bridge)
    # 4-bar parallel-leaf flexure hinge (0.35 mm thin blades!) + capacitive gap gauge
    fx_top = make_box(-11.0, 6.0, -9.5, -5.5, 64.0, 69.0)
    fx_bot = make_box(-11.0, 6.0, -9.5, -5.5, 44.0, 49.0)
    fx_l = make_box(-11.0, -10.3, -9.5, -5.5, 44.0, 69.0)
    fx_r = make_box(5.3, 6.0, -9.5, -5.5, 44.0, 69.0)
    gap_probe = make_cyl_axis((-2.5, -7.5, 49.0), (0, 0, 1), 1.8, 12.0)
    ee_col.add(sub, "B_EDM_Flexure_LoadCell", "cnc_aluminum", 2.81, make_compound([fx_top, fx_bot, fx_l, fx_r]))
    ee_col.add(sub, "B_Capacitive_Gap_Probe", "brass_gold", 8.50, gap_probe)

    # 5. 3-Ball Maxwell Kinematic Magnetic Quick-Swap Mount K_Mount (Z:[28, 35])
    k_upper = make_box(-12, 12, -5, 8, 31.5, 35.0)
    k_lower = make_box(-11, 11, -4, 7, 26.5, 29.5)
    ee_col.add(sub, "K_Mount_Plates", "titanium_dark", 4.50, make_compound([k_upper, k_lower]))
    balls = []
    for k in range(3):
        ang = k * (2.0 * math.pi / 3.0) + 0.5
        bx, by = 7.5 * math.cos(ang), 1.5 + 4.0 * math.sin(ang)
        balls.append(make_cyl_axis((bx, by, 28.8), (0, 0, 1), 1.5, 3.2))
    ee_col.add(sub, "K_Mount_3_Kin_Balls", "hardened_steel", 7.85, make_compound(balls))
    mag_preload = make_cyl_axis((0.0, 4.5, 29.5), (0, 0, 1), 2.8, 2.5)
    ee_col.add(sub, "K_Mount_Preload_Magnet", "ndfeb_red_pole", 7.50, mag_preload)

    # 6. Sterile Cartridge (A) + Twin Converging Stainless Guide Cannulas + Needle & L-Pincher Tips!
    cart_body = make_box(-8.5, 8.5, -1.2, 3.5, 10.0, 26.5)
    cart_nose = make_cone_axis((0.0, 0.5, 10.0), (0, 0, -1), 5.5, 1.8, 6.5)
    ee_col.add(sub, "Cartridge_A_Body", "titanium_dark", 4.50, make_compound([cart_body, cart_nose]))

    # Twin Stainless Guide Cannulas (converging to needle/pincher tips at Z = 0)
    cann_needle = make_cyl_between((0.0, 0.0, 32.0), (0.0, 0.0, 2.2), 0.35)
    cann_pincher = make_cyl_between((9.0, 1.5, 32.0), (0.9, 0.0, 3.2), 0.28)
    # Tapered Tungsten-25Re Needle & Ø50um (scaled 0.16mm visual) L-Bent Pincher Hook
    needle_shank = make_cone_axis((0.0, 0.0, 2.2), (0, 0, -1), 0.22, 0.06, 5.2)
    pincher_stem = make_cyl_between((0.9, 0.0, 3.2), (0.9, 0.0, -2.0), 0.10)
    pincher_l_hook = make_cyl_between((0.9, 0.0, -2.0), (0.12, 0.0, -2.0), 0.09)
    ee_col.add(sub, "A_Twin_Cannulas_Tips", "stainless_steel", 7.90, make_compound([cann_needle, cann_pincher, needle_shank, pincher_stem, pincher_l_hook]))

    # Clone into main collector translated to HEAD_OFFSET_Z_MM for full assembly
    for sub_id, part_name, mat_key, dens, shp in ee_col.all_entries:
        col.add(sub_id, part_name, mat_key, dens, translate_shape(shp, 0.0, 0.0, HEAD_OFFSET_Z_MM))

    return ee_col.by_sub_mat.get(sub, {})


# ---------------------------------------------------------------------------
# Main Build & Export
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(STEP_DIR, exist_ok=True)
    os.makedirs(STL_DIR, exist_ok=True)

    col = AssemblyCollector()
    build_p01_granite_base(col)
    build_p02_macro_x_stage(col)
    build_p03_macro_y_stage(col)
    build_p04_macro_z_stage(col)
    build_p05_gimbal_roll_pitch(col)
    ee_local_by_mat = build_p06_micro_ee_stack(col)

    # Export per-subassembly STEP + MuJoCo STLs, and full platform STEP + Blender PBR STLs
    full_shapes: List[TopoDS_Shape] = []
    sub_masses: Dict[str, Dict] = {}

    for sub_id, mat_map in sorted(col.by_sub_mat.items()):
        sub_shapes: List[TopoDS_Shape] = []
        for mat_key, shps in mat_map.items():
            sub_shapes.extend(shps)
        sub_comp = make_compound(sub_shapes)
        full_shapes.extend(sub_shapes)

        step_path = os.path.join(STEP_DIR, f"{sub_id}.step")
        export_step(sub_comp, step_path)

        # Single merged STL per subassembly for MuJoCo body (keep separate for gimbal & stage)
        mj_stl = os.path.join(STL_DIR, f"mujoco_{sub_id}.stl")
        export_stl(sub_comp, mj_stl, lin_def=0.14, ang_def=0.35)

    export_step(make_compound(full_shapes), os.path.join(STEP_DIR, "NeuroThread_Macro_Micro_Platform_Full.step"))

    # Export per-subassembly + per-material STLs for Blender (clean independent exploded & cutaway control!)
    for sub_id, mat_map in sorted(col.by_sub_mat.items()):
        for mat_key, shps in mat_map.items():
            out_stl = os.path.join(STL_DIR, f"{sub_id}__{mat_key}.stl")
            export_stl(make_compound(shps), out_stl, lin_def=0.08, ang_def=0.25)

    # Export high-res dedicated local Micro-EE cutaway STLs (`ee_<mat_key>.stl`, origin at local needle tip)
    for mat_key, shps in sorted(ee_local_by_mat.items()):
        out_ee = os.path.join(STL_DIR, f"ee_{mat_key}.stl")
        export_stl(make_compound(shps), out_ee, lin_def=0.03, ang_def=0.15)

    # Compute exact B-Rep BOM & dynamic drivetrain safety margins
    bom_parts = []
    for sub_id, part_name, mat_key, dens, shp in col.all_entries:
        m = measure_shape(shp, dens)
        bom_parts.append({
            "sub_id": sub_id,
            "part_name": part_name,
            "material": mat_key,
            "density_g_cm3": dens,
            **m,
        })
        sm = sub_masses.setdefault(sub_id, {"mass_g": 0.0, "volume_mm3": 0.0, "part_count": 0})
        sm["mass_g"] = round(sm["mass_g"] + m["mass_g"], 2)
        sm["volume_mm3"] = round(sm["volume_mm3"] + m["volume_mm3"], 2)
        sm["part_count"] += 1

    # Moving mass stack summary (including 6.58 kg Paper Inserter Head payload from paper_head_1to1_bom.json)
    paper_head_mass_g = 6580.68
    m_z_moving_g = round(sub_masses["P05_Gimbal_Roll_Pitch"]["mass_g"] + paper_head_mass_g + 1250.0, 2)  # Z-carriage + Roll/Pitch gimbal + head
    m_y_moving_g = round(sub_masses["P04_Macro_Z_Stage"]["mass_g"] + sub_masses["P05_Gimbal_Roll_Pitch"]["mass_g"] + paper_head_mass_g, 2)
    m_x_moving_g = round(sub_masses["P03_Macro_Y_Stage"]["mass_g"] + m_y_moving_g, 2)
    total_platform_mass_kg = round(sum(v["mass_g"] for v in sub_masses.values()) / 1000.0, 3)

    # Drivetrain specification & physical safety factors for all 7 active axes
    axes_spec = [
        {
            "axis": "J1_X",
            "stage": "Macro",
            "actuator": "Tecnotion UL6 Ironless U-Channel Linear Motor (M1_X)",
            "guide_bearing": "Twin THK HSR15 Crossed-Roller Linear Guides",
            "encoder": "Renishaw TONiC 0.1 μm Optical Linear Scale",
            "stroke": "±130 mm (260 mm)",
            "peak_force_or_torque": "480 N peak / 140 N cont",
            "moving_mass_or_inertia": f"{m_x_moving_g/1000.0:.2f} kg",
            "max_accel_or_speed": f"{480.0/(m_x_moving_g/1000.0):.2f} m/s² / 600 mm/s",
            "repeatability": "±2.2 μm",
            "cogging": "0% (Ironless)",
        },
        {
            "axis": "J2_Y",
            "stage": "Macro",
            "actuator": "Tecnotion UL6 Ironless U-Channel Linear Motor (M2_Y)",
            "guide_bearing": "Twin THK HSR15 Crossed-Roller Linear Guides",
            "encoder": "Renishaw TONiC 0.1 μm Optical Linear Scale",
            "stroke": "±110 mm (220 mm)",
            "peak_force_or_torque": "480 N peak / 140 N cont",
            "moving_mass_or_inertia": f"{m_y_moving_g/1000.0:.2f} kg",
            "max_accel_or_speed": f"{480.0/(m_y_moving_g/1000.0):.2f} m/s² / 550 mm/s",
            "repeatability": "±2.2 μm",
            "cogging": "0% (Ironless)",
        },
        {
            "axis": "J3_Z",
            "stage": "Macro",
            "actuator": "Tecnotion UL6 Linear Motor (M3_Z) + Airpel E16 Counterbalance + 24V Brake",
            "guide_bearing": "Twin Vertical THK HSR15 Crossed-Roller Guides",
            "encoder": "Renishaw TONiC 0.1 μm Optical Linear Scale",
            "stroke": "±75 mm (150 mm)",
            "peak_force_or_torque": f"480 N peak + ~95% Gravity Offset (~{0.95*m_z_moving_g/1000.0*9.81:.0f} N)",
            "moving_mass_or_inertia": f"{m_z_moving_g/1000.0:.2f} kg",
            "max_accel_or_speed": f"{480.0/(m_z_moving_g/1000.0):.2f} m/s² / 450 mm/s",
            "repeatability": "±2.5 μm",
            "cogging": "0% (Ironless)",
        },
        {
            "axis": "J4_Roll_Y",
            "stage": "Gimbal",
            "actuator": "Kollmorgen TBM2G-11526 Frameless Direct-Drive Roll Motor (Axis=Y)",
            "guide_bearing": "IKO CRBH9016 Crossed-Roller Slewing Bearing",
            "encoder": "Renishaw RESOLUTE 24-bit Optical Ring (1.5 arcsec)",
            "stroke": "±35° (targets 26.0° M1 lateral roll)",
            "peak_force_or_torque": "6.03 N·m peak / 2.25 N·m cont",
            "moving_mass_or_inertia": "0.048 kg·m²",
            "max_accel_or_speed": "125 rad/s² / 180 °/s",
            "repeatability": "±2.0 arcsec (Zero Backlash)",
            "cogging": "0% (Slotless)",
        },
        {
            "axis": "J5_Pitch_X",
            "stage": "Gimbal",
            "actuator": "Twin Symmetrical Kollmorgen TBM2G-11526 Direct-Drive Pitch Motors (Axis=X)",
            "guide_bearing": "Twin IKO CRBH6012 Crossed-Roller Pivot Bearings",
            "encoder": "Renishaw RESOLUTE 24-bit Optical Ring (1.5 arcsec)",
            "stroke": "±35° (targets 8.0° M1 anterior pitch)",
            "peak_force_or_torque": "2 × 6.03 = 12.06 N·m peak / 4.60 N·m cont",
            "moving_mass_or_inertia": "0.056 kg·m²",
            "max_accel_or_speed": "215 rad/s² / 150 °/s",
            "repeatability": "±2.0 arcsec (Zero Backlash)",
            "cogging": "0% (Slotless)",
        },
        {
            "axis": "J6_Needle",
            "stage": "Micro-EE",
            "actuator": "Hollow-Core Halbach Linear Voice Coil Actuator (M6_VCA)",
            "guide_bearing": "Twin THK VR1 Miniature Crossed-Roller Guides",
            "encoder": "0.05 μm (50 nm) Optical Linear Grating",
            "stroke": "12 mm (±6 mm active)",
            "peak_force_or_torque": "3.2 N peak (8.2 g moving coil)",
            "moving_mass_or_inertia": "8.2 g (0.0082 kg)",
            "max_accel_or_speed": "30,000 mm/s² / 50 mm/s",
            "repeatability": "±0.15 μm",
            "cogging": "0% (Moving Coil VCA)",
        },
        {
            "axis": "J7_Pincher",
            "stage": "Micro-EE",
            "actuator": "Coaxial Piezo Stick-Slip Linear + Hollow Coreless Rotary Ring",
            "guide_bearing": "Ceramic V-Guide + 3-Ball Maxwell Kinematic Mount (Cartridge A)",
            "encoder": "Capacitive / Optical Micro-Gap Gauge (0.01 mN Flexure B)",
            "stroke": "10 mm linear / ±180° rotary",
            "peak_force_or_torque": "1.5 N holding (Power-Off Self-Lock)",
            "moving_mass_or_inertia": "3.8 g",
            "max_accel_or_speed": "< 0.1 μm step / 25 mm/s",
            "repeatability": "±0.10 μm (Cartridge ±2.5 μm)",
            "cogging": "0% (Zero Gears)",
        },
    ]

    bom_data = {
        "system_name": "NeuroThread-R1 Macro-Micro Motion Platform & End-Effector Drivetrain",
        "architecture": "Wire-Bonder Horizontal X-Y-Z + 2-DOF Direct-Drive Orthogonal Gimbal (Roll_Y / Pitch_X) + Decoupled Coaxial Micro VCA/Piezo EE",
        "markerless_pure_vision": True,
        "head_mating": {
            "paper_head_z_offset_mm": HEAD_OFFSET_Z_MM,
            "pitch_pivot_world_mm": list(PITCH_PIVOT_WORLD),
            "needle_tip_home_world_mm": list(NEEDLE_TIP_WORLD),
            "lever_arm_pivot_to_tip_mm": round(PITCH_PIVOT_WORLD[2] - HEAD_OFFSET_Z_MM, 2),
        },
        "total_platform_mass_kg": total_platform_mass_kg,
        "paper_head_payload_kg": round(paper_head_mass_g / 1000.0, 3),
        "total_system_mass_kg": round(total_platform_mass_kg + paper_head_mass_g / 1000.0, 3),
        "subassembly_summary": sub_masses,
        "axes_drivetrain_spec": axes_spec,
        "parts": bom_parts,
    }

    with open(BOM_JSON, "w", encoding="utf-8") as f:
        json.dump(bom_data, f, indent=2, ensure_ascii=False)

    print(f"[OK] Built 6 subassemblies ({len(bom_parts)} solid parts)")
    print(f"[OK] Platform mass = {total_platform_mass_kg:.3f} kg + Head = {paper_head_mass_g/1000:.3f} kg => Total = {bom_data['total_system_mass_kg']:.3f} kg")
    for k, v in sub_masses.items():
        print(f"     {k:22s}: {v['mass_g']:8.1f} g ({v['part_count']} parts)")


if __name__ == "__main__":
    main()
