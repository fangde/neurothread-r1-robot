# NeuroThread-R1 宏微运动平台与末端驱动器：7轴商业电机选型及工程参数说明书

- **整机运动平台总质量**：`119.026 kg` + 1:1 植丝头载荷 `6.581 kg` = **`125.607 kg`**
- **驱动总线架构**：`48 VDC` 医疗隔离主母线（宏级/云台）+ `24 VDC` 超低纹波线性支路（末端 VCA/压电），全轴 `4 kHz EtherCAT` 闭环。
- **仿真峰值功耗预算**：单次全轴联动铜损 + 7路相机/OCT/控制器总功耗 ≈ **`119.81 W`**（选用双冗余 `48V/10A` IEC 60601-1 医疗电源，余量 `> 8×`）。

## 一、7 轴电机选型与实测仿真安全余量汇总

| 轴号 | 首选商业型号 (及备选) | 额定峰值 / 连续出力 | 力/力矩常数 Kt/Kf | 相电阻 R | 导轨 / 轴承 | 编码器分辨率 | 仿真峰值需求 | 安全系数(峰值) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **J1_X** | Tecnotion UL6 (无铁芯U型槽直线电机) | 480.0 / 140.0 N | 27.5 N/A_rms | 2.6 Ω | Twin THK HSR15 / VRU Crossed-Roller Linear Guides | Renishaw TONiC 0.1 μm Optical Linear Scale | 45.15 N | **10.63×** |
| **J2_Y** | Tecnotion UL6 (无铁芯U型槽 · 低铜损高Kf) | 480.0 / 140.0 N | 27.5 N/A_rms | 2.6 Ω | Twin THK HSR15 / VRU Crossed-Roller Linear Guides | Renishaw TONiC 0.1 μm Optical Linear Scale | 22.71 N | **21.14×** |
| **J3_Z** | Tecnotion UL6 + Airpel E16 + 24V 断电抱闸 | 480.0 / 140.0 N | 27.5 N/A_rms | 2.6 Ω | Twin Vertical THK HSR15 Crossed-Roller Guides | Renishaw TONiC 0.1 μm Optical Linear Scale | 245.8 N | **1.95×** |
| **J4_Roll_Y** | Kollmorgen TBM2G-11526 (无框直驱力矩电机) | 6.03 / 2.25 N·m | 0.802 N·m/A | 0.85 Ω | IKO CRBH9016 Crossed-Roller Slewing Bearing | Renishaw RESOLUTE 24-bit Optical Ring (1.5 arcsec) | 3.102 N·m | **1.94×** |
| **J5_Pitch_X** | 2 × Kollmorgen TBM2G-11526 (双侧对称直驱) | 12.06 / 4.6 N·m | 0.802 N·m/A (单侧) | 0.85 Ω | Twin IKO CRBH6012 Crossed-Roller Pivot Bearings | Renishaw RESOLUTE 24-bit Optical Ring (1.5 arcsec) | 2.05 N·m | **5.88×** |
| **J6_Needle** | 定制空心 Halbach VCA (标杆 COTS: Akribis AVM20-10 / BEI LA10-12) | 3.2 / 1.1 N | 1.45 N/A | 3.2 Ω | Twin THK VR1 Miniature Crossed-Roller Micro Guides | Renishaw TONiC 0.05 μm (50 nm) Optical Linear Grating | 0.1722 N | **18.58×** |
| **J7_Pincher** | SmarAct SLC-1720 (压电粘滑直线台) + 中空无铁芯旋转环 | 3.5 / 1.5 N (锁止/推力) | 0.0 Piezo PZT (100 Vpp) | 0.0 Ω | Ceramic V-Guide + 3-Ball Maxwell Magnetic Mount (±2.5 μm) | 1 nm Integrated Optical Sensor + EDM 0.01 mN Flexure (B) | 0.0701 N (锁止/推力) | **49.93×** |

## 二、各轴详细电气参数、传动匹配与工程依据

### J1_X — 宏级 X 直线轴（Macro）
- **首选型号**：`Tecnotion UL6 (无铁芯U型槽直线电机)`（备选：`Akribis AUM3-S3 (433 N 峰值 / 108 N 连续)`）
- **结构形式**：3-Phase Ironless U-Channel Linear Motor (0% Cogging)
- **行程与负载**：行程 `±130 mm (260 mm 总行程)`，驱动负载 `46.80 kg`，理论极限加速度/角加速度 `10.26 m/s²`
- **电磁参数**：`Kt/Kf = 27.5 N/A_rms`，`R_ph = 2.6 Ω`，母线 `48 VDC`
- **MuJoCo 实测校验**：仿真峰值负载 `45.15 N`，对应电流 `1.64 A`，峰值铜损 `10.51 W`，峰值安全系数 **`10.63×`**
- **导轨与反馈**：Twin THK HSR15 / VRU Crossed-Roller Linear Guides + Renishaw TONiC 0.1 μm Optical Linear Scale，系统重复精度 `±2.2 μm`
- **工程说明**：0% 齿槽力，水平键合机低重心架构，满足高速微米级无超调定位

### J2_Y — 宏级 Y 正交直线轴（Macro）
- **首选型号**：`Tecnotion UL6 (无铁芯U型槽 · 低铜损高Kf)`（备选：`Akribis AUM3-S2 (289 N 峰值 / 72 N 连续)`）
- **结构形式**：3-Phase Ironless U-Channel Linear Motor (0% Cogging)
- **行程与负载**：行程 `±110 mm (220 mm 总行程)`，驱动负载 `37.82 kg`，理论极限加速度/角加速度 `12.69 m/s²`
- **电磁参数**：`Kt/Kf = 27.5 N/A_rms`，`R_ph = 2.6 Ω`，母线 `48 VDC`
- **MuJoCo 实测校验**：仿真峰值负载 `22.71 N`，对应电流 `0.83 A`，峰值铜损 `2.66 W`，峰值安全系数 **`21.14×`**
- **导轨与反馈**：Twin THK HSR15 / VRU Crossed-Roller Linear Guides + Renishaw TONiC 0.1 μm Optical Linear Scale，系统重复精度 `±2.2 μm`
- **工程说明**：与 X 轴统一选用 Tecnotion UL6（高力常数 27.5 N/A_rms），铜损仅为 8.7 W 避免热飘移影响开颅对准

### J3_Z — 宏级 Z 垂直升降轴（Macro）
- **首选型号**：`Tecnotion UL6 + Airpel E16 + 24V 断电抱闸`（备选：`Akribis AUM3-S3 (433 N 峰值 / 108 N 连续)`）
- **结构形式**：Ironless Linear + Glass-Graphite Pneumatic Counterbalance + Fail-Safe Brake
- **行程与负载**：行程 `±75 mm (150 mm 总行程)`，驱动负载 `17.44 kg (168.1 N 重力 · Airpel 抵消 ~95%)`，理论极限加速度/角加速度 `27.52 m/s²`
- **电磁参数**：`Kt/Kf = 27.5 N/A_rms`，`R_ph = 2.6 Ω`，母线 `48 VDC`
- **MuJoCo 实测校验**：仿真峰值负载 `245.8 N`，对应电流 `3.12 A`，峰值铜损 `37.96 W`，峰值安全系数 **`1.95×`**
- **导轨与反馈**：Twin Vertical THK HSR15 Crossed-Roller Guides + Renishaw TONiC 0.1 μm Optical Linear Scale，系统重复精度 `±2.5 μm`
- **工程说明**：Airpel E16 零滞回硼硅玻璃气缸抵消 95% 静载（~160 N），配合 UL6 铜损降至 <30 W；断电时弹簧抱闸瞬间锁止防坠

### J4_Roll_Y — 云台侧倾轴 (绕Y轴 · 无Z旋转)（Gimbal）
- **首选型号**：`Kollmorgen TBM2G-11526 (无框直驱力矩电机)`（备选：`Kollmorgen TBM2G-11513 (3.04 N·m 峰值)`）
- **结构形式**：Frameless Slotless Direct-Drive Roll Motor (Axis=Y · OD 115 mm × 26.3 mm)
- **行程与负载**：行程 `±35° (对准左 M1 26.0° 侧倾 · Ø26走线孔)`，驱动负载 `0.048 kg·m²`，理论极限加速度/角加速度 `125.6 rad/s²`
- **电磁参数**：`Kt/Kf = 0.802 N·m/A`，`R_ph = 0.85 Ω`，母线 `48 VDC`
- **MuJoCo 实测校验**：仿真峰值负载 `3.102 N·m`，对应电流 `3.87 A`，峰值铜损 `19.07 W`，峰值安全系数 **`1.94×`**
- **导轨与反馈**：IKO CRBH9016 Crossed-Roller Slewing Bearing + Renishaw RESOLUTE 24-bit Optical Ring (1.5 arcsec)，系统重复精度 `±2.0 arcsec (零背隙)`
- **工程说明**：水平沿 Y 轴直接输出 ±35° 侧倾（无 Z 轴旋转），消除顶部悬臂并直接贴合 26° 左侧开颅法向

### J5_Pitch_X — 云台俯仰轴 (绕X轴)（Gimbal）
- **首选型号**：`2 × Kollmorgen TBM2G-11526 (双侧对称直驱)`（备选：`2 × TBM2G-08526 (双侧合并 5.38 N·m 峰值)`）
- **结构形式**：Twin Symmetrical Frameless Direct-Drive Motors (Axis=X · OD 115 mm × 26.3 mm ×2)
- **行程与负载**：行程 `±35° (对准左 M1 8.0° 前倾)`，驱动负载 `0.056 kg·m² (承载 6.58 kg 植丝头)`，理论极限加速度/角加速度 `215.4 rad/s²`
- **电磁参数**：`Kt/Kf = 0.802 N·m/A (单侧)`，`R_ph = 0.85 Ω`，母线 `48 VDC`
- **MuJoCo 实测校验**：仿真峰值负载 `2.05 N·m`，对应电流 `1.28 A`，峰值铜损 `4.17 W`，峰值安全系数 **`5.88×`**
- **导轨与反馈**：Twin IKO CRBH6012 Crossed-Roller Pivot Bearings + Renishaw RESOLUTE 24-bit Optical Ring (1.5 arcsec)，系统重复精度 `±2.0 arcsec (零背隙)`
- **工程说明**：与 J4 Roll_Y 轴正交交汇于 (0,0,295 mm)，双侧对称驱动确保 8°–12° 俯仰零扭振、连续裕度 ≥ 2.3×

### J6_Needle — 末端植丝针音圈轴 (J6)（Micro-EE）
- **首选型号**：`定制空心 Halbach VCA (标杆 COTS: Akribis AVM20-10 / BEI LA10-12)`（备选：`Akribis AVM20-10 (10 mm / 17.06 N) / BEI Kimco LA10-12 (9.14 mm / 13.34 N)`）
- **结构形式**：Hollow-Core Moving-Coil Linear Voice Coil Actuator (8.2 g动圈)
- **行程与负载**：行程 `12 mm (±6 mm 有效行程)`，驱动负载 `8.2 g (0.0082 kg)`，理论极限加速度/角加速度 `30,000+ mm/s² (390 m/s² 空载理论)`
- **电磁参数**：`Kt/Kf = 1.45 N/A`，`R_ph = 3.2 Ω`，母线 `24 VDC`
- **MuJoCo 实测校验**：仿真峰值负载 `0.1722 N`，对应电流 `0.119 A`，峰值铜损 `0.045 W`，峰值安全系数 **`18.58×`**
- **导轨与反馈**：Twin THK VR1 Miniature Crossed-Roller Micro Guides + Renishaw TONiC 0.05 μm (50 nm) Optical Linear Grating，系统重复精度 `±0.15 μm`
- **工程说明**：零齿轮/零丝杠直连微针夹头；实时跟踪 1.2 Hz ±150 μm 脑搏动仅需 0.175 N，温升<2°C

### J7_Pincher — 末端L钩压电粘滑轴 (J7)（Micro-EE）
- **首选型号**：`SmarAct SLC-1720 (压电粘滑直线台) + 中空无铁芯旋转环`（备选：`PI Q-521.130 Q-Motion (12 mm / 1 N / 30 nm MIM)`）
- **结构形式**：Coaxial Piezo Stick-Slip Linear Actuator (13 g) + Coreless Micro Rotary
- **行程与负载**：行程 `12 mm 直线 / ±180° 旋转`，驱动负载 `3.8 g 推杆 (平台自重 13 g)`，理论极限加速度/角加速度 `< 1 nm 步距 / 25 mm/s`
- **电磁参数**：`Kt/Kf = 0.0 Piezo PZT (100 Vpp)`，`R_ph = 0.0 Ω`，母线 `24 VDC`
- **MuJoCo 实测校验**：仿真峰值负载 `0.0701 N (锁止/推力)`，对应电流 `0.15 A`，峰值铜损 `0.4 W`，峰值安全系数 **`49.93×`**
- **导轨与反馈**：Ceramic V-Guide + 3-Ball Maxwell Magnetic Mount (±2.5 μm) + 1 nm Integrated Optical Sensor + EDM 0.01 mN Flexure (B)，系统重复精度 `±40 nm (单向)`
- **工程说明**：断电机械自锁（≥3.5 N 保持力），确保夹取 Ø50 μm L型钨勾在意外失电时不滑脱；与 EDM 柔性传感器 (B) 联合实现触脑即停
