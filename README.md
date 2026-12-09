# NeuroThread-R1 神经外科植丝机器人 1:1 工程设计仓库

> **在线交互式工程综合报告（GitHub Pages）**：[https://fangde.github.io/neurothread-r1-robot/](https://fangde.github.io/neurothread-r1-robot/)

## 系统概述

- **导航架构**：100% 无标记纯视觉引导（无任何红外反光跟踪球），基于植丝头内置 7 路光学相机（广角 `F` + 双目 `G_L / G_R` + 4 路显微物镜 `E1–E4`）结合 MicroDepth 双目立体深度重建、HELICoiD 多光谱高光谱血管避让与 **525 nm 增强双目差分三维皮层变形识别**（三维形变重构 + 软脑膜穿破检测 + 谐波卡尔曼前馈补偿）。
- **植丝头与开颅入路**：1:1 还原 Musk & Neuralink (JMIR 2019) 8 个核心子装配件（实测 CAD 质量 `6.581 kg`），对准左 M1 运动皮层 `Ø23 mm` 开颅骨窗。
- **宏微运动平台**：高刚性 Wire-Bonder 水平 `X-Y-Z`（无 Z 轴旋转、无顶部大悬臂）+ 正交 `J4_Roll_Y (绕Y ±35°)` × `J5_Pitch_X (绕X ±35°)` 双直驱云台 + 同轴解耦末端微动端（`8.2 g` Halbach 音圈 + SmarAct 压电粘滑 + EDM 柔性传感 + 磁吸快换盒 A），总重 `125.607 kg`。

## 核心交付入口

- **交互式综合报告主页**：[`index.html`](index.html) / [`NeuroThread_R1_Comprehensive_Engineering_Report.html`](NeuroThread_R1_Comprehensive_Engineering_Report.html)
- **9 页可打印 ISO-A3 工程图纸与电机手册（PDF）**：[`macro_micro_platform_design/drawings_3d_and_motors/NeuroThread_R1_Macro_Micro_3D_Drawings_and_Motor_Spec.pdf`](macro_micro_platform_design/drawings_3d_and_motors/NeuroThread_R1_Macro_Micro_3D_Drawings_and_Motor_Spec.pdf)
- **7 轴商业电机选型与工程参数说明书**：[`macro_micro_platform_design/drawings_3d_and_motors/MOTOR_SELECTION_AND_PARAMETERS.md`](macro_micro_platform_design/drawings_3d_and_motors/MOTOR_SELECTION_AND_PARAMETERS.md)
- **交互式 3D 查看器**：
  - [宏微运动平台 3D 装配体（70 图层）](macro_micro_platform_design/macro_micro_platform_viewer.html)
  - [1:1 论文植丝头 3D 查看器](paper_head_1to1/neuralink_paper_head_1to1_viewer.html)
  - [机器人头部与左 M1 人脑入路 3D 查看器](head_to_head_design/robot_head_human_brain_viewer.html)
