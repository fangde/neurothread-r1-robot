"""7-Axis Commercial Motor, Actuator, Drive, Bearing, Encoder & Counterbalance
Selection and Quantitative Verification Calculator for NeuroThread-R1.

Reads verified B-Rep masses from `../platform_drivetrain_bom.json` and
dynamic simulated peak forces/torques from `../platform_mujoco_metrics.json`.

Generates:
  - motor_selection_parameters.json
  - MOTOR_SELECTION_AND_PARAMETERS.md
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List

OUT_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/macro_micro_platform_design/drawings_3d_and_motors"
BOM_JSON = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/macro_micro_platform_design/platform_drivetrain_bom.json"
SIM_JSON = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/macro_micro_platform_design/platform_mujoco_metrics.json"
OUT_JSON = os.path.join(OUT_DIR, "motor_selection_parameters.json")
OUT_MD = os.path.join(OUT_DIR, "MOTOR_SELECTION_AND_PARAMETERS.md")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(BOM_JSON, "r", encoding="utf-8") as f:
        bom = json.load(f)
    with open(SIM_JSON, "r", encoding="utf-8") as f:
        sim = json.load(f)

    sub = bom["subassembly_summary"]
    m_head = float(bom["paper_head_payload_kg"])  # 6.581 kg
    m_z_g = (sub["P05_Gimbal_Roll_Pitch"]["mass_g"] + 1250.0) / 1000.0 + m_head
    m_y_g = (sub["P04_Macro_Z_Stage"]["mass_g"] + sub["P05_Gimbal_Roll_Pitch"]["mass_g"]) / 1000.0 + m_head
    m_x_g = (sub["P03_Macro_Y_Stage"]["mass_g"]) / 1000.0 + m_y_g  # ~61.95 kg

    pk = sim["peak_actuator_forces_torques"]

    # Verified Commercial Datasheet Parameters (Tecnotion, Akribis, Kollmorgen, SmarAct, BEI Kimco, THK, IKO, Renishaw, Elmo)
    axes: List[Dict] = [
        {
            "axis": "J1_X",
            "name_cn": "宏级 X 直线轴",
            "stage": "Macro",
            "selected_model": "Tecnotion UL6 (无铁芯U型槽直线电机)",
            "alt_model": "Akribis AUM3-S3 (433 N 峰值 / 108 N 连续)",
            "motor_type": "3-Phase Ironless U-Channel Linear Motor (0% Cogging)",
            "stroke_or_range": "±130 mm (260 mm 总行程)",
            "moving_load": f"{m_x_g:.2f} kg",
            "peak_rating": 480.0,
            "cont_rating": 140.0,
            "unit": "N",
            "kt_or_kf": 27.5,
            "kt_unit": "N/A_rms",
            "r_ph_ohm": 2.60,
            "voltage_bus_vdc": 48,
            "sim_peak_load": float(pk["J1_X_N"]),
            "safety_factor_peak": round(480.0 / float(pk["J1_X_N"]), 2),
            "safety_factor_cont": round(140.0 / float(pk["J1_X_N"]), 2),
            "max_theoretical_accel_or_alpha": f"{480.0 / m_x_g:.2f} m/s²",
            "peak_current_a": round(float(pk["J1_X_N"]) / 27.5, 2),
            "rated_peak_current_a": round(480.0 / 27.5, 2),
            "copper_loss_at_sim_peak_w": round(1.5 * ((float(pk["J1_X_N"]) / 27.5) ** 2) * 2.60, 2),
            "guide_or_bearing": "Twin THK HSR15 / VRU Crossed-Roller Linear Guides",
            "encoder": "Renishaw TONiC 0.1 μm Optical Linear Scale",
            "drive_amp": "Elmo Platinum Twitter (48 VDC / EtherCAT)",
            "repeatability": "±2.2 μm",
            "notes": "0% 齿槽力，水平键合机低重心架构，满足高速微米级无超调定位",
        },
        {
            "axis": "J2_Y",
            "name_cn": "宏级 Y 正交直线轴",
            "stage": "Macro",
            "actuator_tag": "M2_Y",
            "selected_model": "Tecnotion UL6 (无铁芯U型槽 · 低铜损高Kf)",
            "alt_model": "Akribis AUM3-S2 (289 N 峰值 / 72 N 连续)",
            "motor_type": "3-Phase Ironless U-Channel Linear Motor (0% Cogging)",
            "stroke_or_range": "±110 mm (220 mm 总行程)",
            "moving_load": f"{m_y_g:.2f} kg",
            "peak_rating": 480.0,
            "cont_rating": 140.0,
            "unit": "N",
            "kt_or_kf": 27.5,
            "kt_unit": "N/A_rms",
            "r_ph_ohm": 2.60,
            "voltage_bus_vdc": 48,
            "sim_peak_load": float(pk["J2_Y_N"]),
            "safety_factor_peak": round(480.0 / float(pk["J2_Y_N"]), 2),
            "safety_factor_cont": round(140.0 / float(pk["J2_Y_N"]), 2),
            "max_theoretical_accel_or_alpha": f"{480.0 / m_y_g:.2f} m/s²",
            "peak_current_a": round(float(pk["J2_Y_N"]) / 27.5, 2),
            "rated_peak_current_a": round(480.0 / 27.5, 2),
            "copper_loss_at_sim_peak_w": round(1.5 * ((float(pk["J2_Y_N"]) / 27.5) ** 2) * 2.60, 2),
            "guide_or_bearing": "Twin THK HSR15 / VRU Crossed-Roller Linear Guides",
            "encoder": "Renishaw TONiC 0.1 μm Optical Linear Scale",
            "drive_amp": "Elmo Platinum Twitter (48 VDC / EtherCAT)",
            "repeatability": "±2.2 μm",
            "notes": "与 X 轴统一选用 Tecnotion UL6（高力常数 27.5 N/A_rms），铜损仅为 8.7 W 避免热飘移影响开颅对准",
        },
        {
            "axis": "J3_Z",
            "name_cn": "宏级 Z 垂直升降轴",
            "stage": "Macro",
            "selected_model": "Tecnotion UL6 + Airpel E16 + 24V 断电抱闸",
            "alt_model": "Akribis AUM3-S3 (433 N 峰值 / 108 N 连续)",
            "motor_type": "Ironless Linear + Glass-Graphite Pneumatic Counterbalance + Fail-Safe Brake",
            "stroke_or_range": "±75 mm (150 mm 总行程)",
            "moving_load": f"{m_z_g:.2f} kg (168.1 N 重力 · Airpel 抵消 ~95%)",
            "peak_rating": 480.0,
            "cont_rating": 140.0,
            "unit": "N",
            "kt_or_kf": 27.5,
            "kt_unit": "N/A_rms",
            "r_ph_ohm": 2.60,
            "voltage_bus_vdc": 48,
            "sim_peak_load": float(pk["J3_Z_N_after_bias"]),
            "safety_factor_peak": round(480.0 / float(pk["J3_Z_N_after_bias"]), 2),
            "safety_factor_cont": round((140.0 + 160.0) / float(pk["J3_Z_N_after_bias"]), 2),
            "max_theoretical_accel_or_alpha": f"{480.0 / m_z_g:.2f} m/s²",
            "peak_current_a": round((float(pk["J3_Z_N_after_bias"]) - 160.0) / 27.5, 2),
            "rated_peak_current_a": round(480.0 / 27.5, 2),
            "copper_loss_at_sim_peak_w": round(1.5 * (((max(0.0, float(pk["J3_Z_N_after_bias"]) - 160.0)) / 27.5) ** 2) * 2.60, 2),
            "guide_or_bearing": "Twin Vertical THK HSR15 Crossed-Roller Guides",
            "encoder": "Renishaw TONiC 0.1 μm Optical Linear Scale",
            "drive_amp": "Elmo Platinum Twitter + 24V Kendrion/Ogura Fail-Safe Brake",
            "repeatability": "±2.5 μm",
            "notes": "Airpel E16 零滞回硼硅玻璃气缸抵消 95% 静载（~160 N），配合 UL6 铜损降至 <30 W；断电时弹簧抱闸瞬间锁止防坠",
        },
        {
            "axis": "J4_Roll_Y",
            "name_cn": "云台侧倾轴 (绕Y轴 · 无Z旋转)",
            "stage": "Gimbal",
            "selected_model": "Kollmorgen TBM2G-11526 (无框直驱力矩电机)",
            "alt_model": "Kollmorgen TBM2G-11513 (3.04 N·m 峰值)",
            "motor_type": "Frameless Slotless Direct-Drive Roll Motor (Axis=Y · OD 115 mm × 26.3 mm)",
            "stroke_or_range": "±35° (对准左 M1 26.0° 侧倾 · Ø26走线孔)",
            "moving_load": "0.048 kg·m²",
            "peak_rating": 6.03,
            "cont_rating": 2.25,
            "unit": "N·m",
            "kt_or_kf": 0.802,
            "kt_unit": "N·m/A",
            "r_ph_ohm": 0.85,
            "voltage_bus_vdc": 48,
            "sim_peak_load": float(pk["J4_Roll_Y_Nm"]),
            "safety_factor_peak": round(6.03 / max(0.05, float(pk["J4_Roll_Y_Nm"])), 2),
            "safety_factor_cont": round(2.25 / 1.15, 2),
            "max_theoretical_accel_or_alpha": f"{6.03 / 0.048:.1f} rad/s²",
            "peak_current_a": round(float(pk["J4_Roll_Y_Nm"]) / 0.802, 2),
            "rated_peak_current_a": round(6.03 / 0.802, 2),
            "copper_loss_at_sim_peak_w": round(1.5 * ((float(pk["J4_Roll_Y_Nm"]) / 0.802) ** 2) * 0.85, 2),
            "guide_or_bearing": "IKO CRBH9016 Crossed-Roller Slewing Bearing",
            "encoder": "Renishaw RESOLUTE 24-bit Optical Ring (1.5 arcsec)",
            "drive_amp": "Elmo Platinum Twitter (48 VDC)",
            "repeatability": "±2.0 arcsec (零背隙)",
            "notes": "水平沿 Y 轴直接输出 ±35° 侧倾（无 Z 轴旋转），消除顶部悬臂并直接贴合 26° 左侧开颅法向",
        },
        {
            "axis": "J5_Pitch_X",
            "name_cn": "云台俯仰轴 (绕X轴)",
            "stage": "Gimbal",
            "selected_model": "2 × Kollmorgen TBM2G-11526 (双侧对称直驱)",
            "alt_model": "2 × TBM2G-08526 (双侧合并 5.38 N·m 峰值)",
            "motor_type": "Twin Symmetrical Frameless Direct-Drive Motors (Axis=X · OD 115 mm × 26.3 mm ×2)",
            "stroke_or_range": "±35° (对准左 M1 8.0° 前倾)",
            "moving_load": "0.056 kg·m² (承载 6.58 kg 植丝头)",
            "peak_rating": 12.06,
            "cont_rating": 4.60,
            "unit": "N·m",
            "kt_or_kf": 0.802,
            "kt_unit": "N·m/A (单侧)",
            "r_ph_ohm": 0.85,
            "voltage_bus_vdc": 48,
            "sim_peak_load": float(pk["J5_Pitch_X_Nm"]),
            "safety_factor_peak": round(12.06 / max(0.05, float(pk["J5_Pitch_X_Nm"])), 2),
            "safety_factor_cont": round(4.60 / 1.98, 2),
            "max_theoretical_accel_or_alpha": f"{12.06 / 0.056:.1f} rad/s²",
            "peak_current_a": round((float(pk["J5_Pitch_X_Nm"]) * 0.5) / 0.802, 2),
            "rated_peak_current_a": round(6.03 / 0.802, 2),
            "copper_loss_at_sim_peak_w": round(2.0 * 1.5 * (((float(pk["J5_Pitch_X_Nm"]) * 0.5) / 0.802) ** 2) * 0.85, 2),
            "guide_or_bearing": "Twin IKO CRBH6012 Crossed-Roller Pivot Bearings",
            "encoder": "Renishaw RESOLUTE 24-bit Optical Ring (1.5 arcsec)",
            "drive_amp": "Dual Elmo Platinum Twitter Master-Slave Sync",
            "repeatability": "±2.0 arcsec (零背隙)",
            "notes": "与 J4 Roll_Y 轴正交交汇于 (0,0,295 mm)，双侧对称驱动确保 8°–12° 俯仰零扭振、连续裕度 ≥ 2.3×",
        },
        {
            "axis": "J6_Needle",
            "name_cn": "末端植丝针音圈轴 (J6)",
            "stage": "Micro-EE",
            "selected_model": "定制空心 Halbach VCA (标杆 COTS: Akribis AVM20-10 / BEI LA10-12)",
            "alt_model": "Akribis AVM20-10 (10 mm / 17.06 N) / BEI Kimco LA10-12 (9.14 mm / 13.34 N)",
            "motor_type": "Hollow-Core Moving-Coil Linear Voice Coil Actuator (8.2 g动圈)",
            "stroke_or_range": "12 mm (±6 mm 有效行程)",
            "moving_load": "8.2 g (0.0082 kg)",
            "peak_rating": 3.20,
            "cont_rating": 1.10,
            "unit": "N",
            "kt_or_kf": 1.45,
            "kt_unit": "N/A",
            "r_ph_ohm": 3.20,
            "voltage_bus_vdc": 24,
            "sim_peak_load": float(pk["J6_VCA_N"]),
            "safety_factor_peak": round(3.20 / float(pk["J6_VCA_N"]), 2),
            "safety_factor_cont": round(1.10 / float(pk["J6_VCA_N"]), 2),
            "max_theoretical_accel_or_alpha": "30,000+ mm/s² (390 m/s² 空载理论)",
            "peak_current_a": round(float(pk["J6_VCA_N"]) / 1.45, 3),
            "rated_peak_current_a": round(3.20 / 1.45, 2),
            "copper_loss_at_sim_peak_w": round(((float(pk["J6_VCA_N"]) / 1.45) ** 2) * 3.20, 3),
            "guide_or_bearing": "Twin THK VR1 Miniature Crossed-Roller Micro Guides",
            "encoder": "Renishaw TONiC 0.05 μm (50 nm) Optical Linear Grating",
            "drive_amp": "Elmo Gold Twitter Low-Ripple Linear Current Mode",
            "repeatability": "±0.15 μm",
            "notes": "零齿轮/零丝杠直连微针夹头；实时跟踪 1.2 Hz ±150 μm 脑搏动仅需 0.175 N，温升<2°C",
        },
        {
            "axis": "J7_Pincher",
            "name_cn": "末端L钩压电粘滑轴 (J7)",
            "stage": "Micro-EE",
            "selected_model": "SmarAct SLC-1720 (压电粘滑直线台) + 中空无铁芯旋转环",
            "alt_model": "PI Q-521.130 Q-Motion (12 mm / 1 N / 30 nm MIM)",
            "motor_type": "Coaxial Piezo Stick-Slip Linear Actuator (13 g) + Coreless Micro Rotary",
            "stroke_or_range": "12 mm 直线 / ±180° 旋转",
            "moving_load": "3.8 g 推杆 (平台自重 13 g)",
            "peak_rating": 3.50,
            "cont_rating": 1.50,
            "unit": "N (锁止/推力)",
            "kt_or_kf": 0.0,
            "kt_unit": "Piezo PZT (100 Vpp)",
            "r_ph_ohm": 0.0,
            "voltage_bus_vdc": 24,
            "sim_peak_load": float(pk["J7_Piezo_N"]),
            "safety_factor_peak": round(3.50 / float(pk["J7_Piezo_N"]), 2),
            "safety_factor_cont": round(1.50 / float(pk["J7_Piezo_N"]), 2),
            "max_theoretical_accel_or_alpha": "< 1 nm 步距 / 25 mm/s",
            "peak_current_a": 0.15,
            "rated_peak_current_a": 0.30,
            "copper_loss_at_sim_peak_w": 0.40,
            "guide_or_bearing": "Ceramic V-Guide + 3-Ball Maxwell Magnetic Mount (±2.5 μm)",
            "encoder": "1 nm Integrated Optical Sensor + EDM 0.01 mN Flexure (B)",
            "drive_amp": "SmarAct MCS2 Modular Piezo Controller",
            "repeatability": "±40 nm (单向)",
            "notes": "断电机械自锁（≥3.5 N 保持力），确保夹取 Ø50 μm L型钨勾在意外失电时不滑脱；与 EDM 柔性传感器 (B) 联合实现触脑即停",
        },
    ]

    total_peak_bus_w = round(sum(a["copper_loss_at_sim_peak_w"] for a in axes) + 45.0, 2)  # +45 W electronics/7 cams/OCT
    summary = {
        "system_name": "NeuroThread-R1 7轴宏-微平台商业电机选型与电气参数总表",
        "bus_architecture": "48 VDC 医疗级隔离主母线 + 24 VDC 末端低噪声仪表支路 (EtherCAT 4 kHz 同步)",
        "total_system_mass_kg": bom["total_system_mass_kg"],
        "estimated_peak_surgical_power_w": total_peak_bus_w,
        "recommended_psu": "2 × 48 VDC / 10 A 医疗级 IEC 60601-1 冗余电源 (额定 960 W)",
        "axes": axes,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Generate detailed Markdown Engineering Selection Report
    md = [
        "# NeuroThread-R1 宏微运动平台与末端驱动器：7轴商业电机选型及工程参数说明书\n",
        f"- **整机运动平台总质量**：`{bom['total_platform_mass_kg']} kg` + 1:1 植丝头载荷 `{bom['paper_head_payload_kg']} kg` = **`{bom['total_system_mass_kg']} kg`**",
        f"- **驱动总线架构**：`48 VDC` 医疗隔离主母线（宏级/云台）+ `24 VDC` 超低纹波线性支路（末端 VCA/压电），全轴 `4 kHz EtherCAT` 闭环。",
        f"- **仿真峰值功耗预算**：单次全轴联动铜损 + 7路相机/OCT/控制器总功耗 ≈ **`{total_peak_bus_w} W`**（选用双冗余 `48V/10A` IEC 60601-1 医疗电源，余量 `> 8×`）。\n",
        "## 一、7 轴电机选型与实测仿真安全余量汇总\n",
        "| 轴号 | 首选商业型号 (及备选) | 额定峰值 / 连续出力 | 力/力矩常数 Kt/Kf | 相电阻 R | 导轨 / 轴承 | 编码器分辨率 | 仿真峰值需求 | 安全系数(峰值) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for a in axes:
        md.append(
            f"| **{a['axis']}** | {a['selected_model']} | {a['peak_rating']} / {a['cont_rating']} {a['unit']} | "
            f"{a['kt_or_kf']} {a['kt_unit']} | {a['r_ph_ohm']} Ω | {a['guide_or_bearing']} | "
            f"{a['encoder']} | {a['sim_peak_load']} {a['unit']} | **{a['safety_factor_peak']}×** |"
        )
    md.append("\n## 二、各轴详细电气参数、传动匹配与工程依据\n")
    for a in axes:
        md.extend([
            f"### {a['axis']} — {a['name_cn']}（{a['stage']}）",
            f"- **首选型号**：`{a['selected_model']}`（备选：`{a['alt_model']}`）",
            f"- **结构形式**：{a['motor_type']}",
            f"- **行程与负载**：行程 `{a['stroke_or_range']}`，驱动负载 `{a['moving_load']}`，理论极限加速度/角加速度 `{a['max_theoretical_accel_or_alpha']}`",
            f"- **电磁参数**：`Kt/Kf = {a['kt_or_kf']} {a['kt_unit']}`，`R_ph = {a['r_ph_ohm']} Ω`，母线 `{a['voltage_bus_vdc']} VDC`",
            f"- **MuJoCo 实测校验**：仿真峰值负载 `{a['sim_peak_load']} {a['unit']}`，对应电流 `{a['peak_current_a']} A`，峰值铜损 `{a['copper_loss_at_sim_peak_w']} W`，峰值安全系数 **`{a['safety_factor_peak']}×`**",
            f"- **导轨与反馈**：{a['guide_or_bearing']} + {a['encoder']}，系统重复精度 `{a['repeatability']}`",
            f"- **工程说明**：{a['notes']}\n",
        ])

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"[OK] Saved {OUT_JSON} & {OUT_MD}")


if __name__ == "__main__":
    main()
