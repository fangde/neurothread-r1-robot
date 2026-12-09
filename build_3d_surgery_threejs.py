"""
NeuroThread-R1: Interactive 7-Phase Full Surgical Workflow 3D WebGL Simulator
=============================================================================
Builds a standalone offline Three.js 3D surgical theater simulation (`file://` compatible)
saved to `outputs/neurothread_r1_3d_surgery_sim.html`, driven by verified targets,
TSP path, vasculature, and FEM data from:
  - outputs/planning_and_control.npz
  - outputs/neurothread_r1_metrics.json
  - simulate_all_sensors.py vessel geometry

7-Phase Surgical Workflow:
  1 (0%-14%)  : Stereotactic Head Fixation & Ø22 mm Craniotomy Registration
  2 (14%-28%) : 5-Cam Multi-λ (405/525/630 nm) + 1310 nm SS-OCT Cortical Scan
  3 (28%-38%) : 64-Thread Vascular-Avoidance 2-Opt TSP Planning
  4 (38%-58%) : Thread #1 Macro-Micro Zoom Insertion (Dimple -> Puncture -> 3 mm -> Release)
  5 (58%-82%) : 64-Thread High-Throughput Sewing Cycle (Threads 1..64, 1024 Ch)
  6 (82%-92%) : N1 Titanium Hermetic Implant Seating into Ø22 mm Craniotomy
  7 (92%-100%): 1,024-Channel Layer V Neural Activation & Chronic Verification
"""

from __future__ import annotations

import json
import math
import os
import numpy as np

from robot_control_and_planning import generate_cortical_vasculature


def build_3d_surgery_html(out_html: str = "outputs/neurothread_r1_3d_surgery_sim.html"):
    plan_npz = np.load("outputs/planning_and_control.npz")
    with open("outputs/neurothread_r1_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    targets_xy = np.round(plan_npz["targets_xy_mm"], 3).tolist()  # 64 x 2 in mm
    clearances = np.round(plan_npz["clearances_um"], 1).tolist()
    vessels = generate_cortical_vasculature(craniotomy_radius_mm=11.0)
    # Compact vessel segments for 3D tubular draping
    ves_compact = [
        [
            round(s["x0"], 3), round(s["y0"], 3),
            round(s["x1"], 3), round(s["y1"], 3),
            round(s["radius_um"] * 1e-3, 4),
            1 if s["kind"] == "artery" else 0,
        ]
        for s in vessels
    ]

    payload = {
        "targets_xy": targets_xy,
        "clearances": clearances,
        "vessels": ves_compact,
        "metrics": {
            "rss_lat_um": metrics["robot_config"]["error_budget"]["rss_lateral_targeting_um"],
            "puncture_mn": metrics["fem_diameter_study"]["d24_um"]["puncture_force_mn"],
            "dimple_um": metrics["fem_diameter_study"]["d24_um"]["dimpling_depth_um"],
            "oct_rms_um": metrics["oct_pulsation_control"]["compensated_tracking_rms_um"],
            "min_clear_um": metrics["vascular_planning"]["min_vessel_clearance_um"],
            "tsp_len_mm": metrics["vascular_planning"]["tsp_path_length_mm"],
            "chronic_ratio": metrics["fem_chronic_micromotion"]["stress_reduction_factor"],
            "spike_snr_db": metrics.get("all_sensors_observation", {}).get("neural_spike_snr_db", 20.22),
        },
    }

    html = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>NeuroThread-R1 全手术流程 3D 交互仿真系统 (Three.js WebGL)</title>
<style>
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #070b14; color: #e2e8f0; }
  #canvasWrap { position: fixed; inset: 0; }
  #hudTop {
    position: fixed; top: 12px; left: 16px; right: 340px; pointer-events: none;
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
  }
  .titleBox {
    background: rgba(15, 23, 42, 0.86); border: 1px solid #334155; border-radius: 10px;
    padding: 10px 16px; backdrop-filter: blur(8px); pointer-events: auto;
  }
  .titleBox h1 { margin: 0; font-size: 15px; color: #38bdf8; letter-spacing: 0.3px; }
  .titleBox p { margin: 3px 0 0 0; font-size: 11.5px; color: #94a3b8; }
  #phaseBadge {
    background: rgba(15, 23, 42, 0.90); border: 1.5px solid #f59e0b; border-radius: 10px;
    padding: 9px 15px; font-size: 13px; font-weight: 700; color: #fbbf24;
  }
  #sidebar {
    position: fixed; top: 12px; right: 14px; bottom: 82px; width: 314px;
    background: rgba(15, 23, 42, 0.90); border: 1px solid #334155; border-radius: 12px;
    padding: 14px; overflow-y: auto; backdrop-filter: blur(8px);
  }
  #sidebar h2 { margin: 0 0 8px 0; font-size: 12.5px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.6px; }
  .phaseList { list-style: none; padding: 0; margin: 0 0 12px 0; }
  .phaseItem {
    padding: 6px 9px; margin-bottom: 5px; border-radius: 7px; font-size: 12px;
    background: #0f172a; border-left: 3px solid #334155; color: #94a3b8; transition: 0.2s; cursor: pointer;
  }
  .phaseItem.active { border-left-color: #38bdf8; color: #f8fafc; background: #1e293b; font-weight: 600; }
  .phaseItem.done { border-left-color: #10b981; color: #a7f3d0; }
  .kpiGrid { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; margin-bottom: 12px; }
  .kpi { background: #0b1120; border: 1px solid #1e293b; border-radius: 8px; padding: 7px 9px; }
  .kpi .lbl { font-size: 10.5px; color: #64748b; }
  .kpi .val { font-size: 14.5px; font-weight: 700; color: #f8fafc; margin-top: 2px; }
  .camBtns { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 10px; }
  button {
    background: #0284c7; color: #fff; border: none; border-radius: 7px; padding: 7px 10px;
    font-size: 12px; font-weight: 600; cursor: pointer;
  }
  button:hover { background: #0369a1; }
  button.sec { background: #1e293b; border: 1px solid #475569; color: #cbd5e1; }
  button.sec:hover { background: #334155; }
  #hudBottom {
    position: fixed; left: 16px; right: 16px; bottom: 12px; height: 58px;
    background: rgba(15, 23, 42, 0.92); border: 1px solid #334155; border-radius: 12px;
    padding: 0 16px; display: flex; align-items: center; gap: 14px; backdrop-filter: blur(8px);
  }
  #timelineSlider { flex: 1; accent-color: #38bdf8; cursor: pointer; }
  label.chk { font-size: 12px; color: #cbd5e1; display: flex; align-items: center; gap: 5px; cursor: pointer; }
</style>
</head>
<body>
<div id="canvasWrap"></div>

<div id="hudTop">
  <div class="titleBox">
    <h1>NeuroThread-R1 神经外科电极植入全流程 3D 交互仿真</h1>
    <p>8-DOF 全直驱龙门 + 二轴云台 + 1310nm SS-OCT + 真实折叠 M1 脑皮层 + 64 根电极 / 1,024 通道</p>
  </div>
  <div id="phaseBadge">Phase 1: 立体定向固定与开颅配准</div>
</div>

<div id="sidebar">
  <h2>七阶段临床手术流程（点击跳转）</h2>
  <ul class="phaseList" id="phaseList">
    <li class="phaseItem" data-p="0.02">1. 立体定向固定与 Ø22 mm 开颅窗</li>
    <li class="phaseItem" data-p="0.16">2. 5相机多光谱 + 1310nm OCT 扫描</li>
    <li class="phaseItem" data-p="0.30">3. 64根电极避血管 TSP 路径规划</li>
    <li class="phaseItem" data-p="0.41">4. 丝线 #1 微距精细穿刺演示</li>
    <li class="phaseItem" data-p="0.60">5. 64根“缝纫机式”高速自动植入</li>
    <li class="phaseItem" data-p="0.83">6. N1 钛合金密封植入体落位</li>
    <li class="phaseItem" data-p="0.94">7. 1,024 通道在体信号激活验收</li>
  </ul>

  <h2>实时手术与传感器遥测</h2>
  <div class="kpiGrid">
    <div class="kpi"><div class="lbl">已植入电极丝</div><div class="val" id="kThreads">0 / 64</div></div>
    <div class="kpi"><div class="lbl">激活神经通道</div><div class="val" id="kChans">0 / 1024</div></div>
    <div class="kpi"><div class="lbl">微力传感器 Fz</div><div class="val" id="kForce">0.000 mN</div></div>
    <div class="kpi"><div class="lbl">1kHz 电极阻抗</div><div class="val" id="kImp">6191 kΩ</div></div>
    <div class="kpi"><div class="lbl">云台法向倾角</div><div class="val" id="kGimbal">0.0°</div></div>
    <div class="kpi"><div class="lbl">OCT 脉动残差</div><div class="val" id="kOct">3.32 μm</div></div>
  </div>

  <h2>三维视角预设（支持鼠标拖拽/滚轮）</h2>
  <div class="camBtns">
    <button class="sec" onclick="setCam('or')">手术室全景</button>
    <button class="sec" onclick="setCam('macro')">开颅窗俯视</button>
    <button class="sec" onclick="setCam('micro')">针尖微距</button>
    <button class="sec" onclick="setCam('auto')" id="autoCamBtn">自动跟随: 开</button>
  </div>
  <label class="chk"><input type="checkbox" id="xrayChk"> 脑皮层半透明 X-Ray（透视深层血管）</label>
</div>

<div id="hudBottom">
  <button id="playBtn">⏸ 暂停</button>
  <input id="timelineSlider" type="range" min="0" max="1000" value="0">
  <span id="timeTxt" style="font-size:12.5px; font-weight:700; min-width:80px;">0.0%</span>
  <select id="speedSel" style="background:#1e293b; color:#fff; border:1px solid #475569; border-radius:6px; padding:5px 8px;">
    <option value="0.5">0.5× 慢放</option>
    <option value="1.0" selected>1.0× 正常</option>
    <option value="2.0">2.0× 快进</option>
  </select>
</div>

<script src="vendor/three.min.js"></script>
<script src="vendor/OrbitControls.js"></script>
<script>
const SIM = __PAYLOAD__;

// Coordinate system in Three.js:
// 1 scene unit = 1 mm around craniotomy! Y is UP (+Z world), X is X, Z is -Y.
// Wait: let's keep 1 unit = 10 mm? Better: 1 unit = 1 mm! Craniotomy radius = 11 units!
// Gantry columns sit at x = +/- 105 mm, y = -95 mm (back), height ~ 160 mm for crisp framing.

const wrap = document.getElementById("canvasWrap");
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x070b14);
scene.fog = new THREE.FogExp2(0x070b14, 0.0022);

const camera = new THREE.PerspectiveCamera(44, window.innerWidth / window.innerHeight, 0.2, 1200);
camera.position.set(58, 52, 74);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
renderer.shadowMap.enabled = true;
wrap.appendChild(renderer.domElement);

const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.target.set(0, 4, 0);

// Lighting (Surgical OR Spot + Cool Fill + Rim)
scene.add(new THREE.AmbientLight(0x94a3b8, 0.65));
const orSpot = new THREE.DirectionalLight(0xfffbeb, 1.35);
orSpot.position.set(35, 95, 45);
orSpot.castShadow = true;
scene.add(orSpot);
const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.55);
rimLight.position.set(-60, 40, -50);
scene.add(rimLight);

// 1. Granite Operating Base + Mayfield Stereotactic Ring
const matGranite = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.75, metalness: 0.2 });
const basePlate = new THREE.Mesh(new THREE.BoxGeometry(240, 8, 220), matGranite);
basePlate.position.set(0, -34, -20);
scene.add(basePlate);

const matTi = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.3, metalness: 0.85 });
const headRing = new THREE.Mesh(new THREE.TorusGeometry(26, 2.2, 16, 64), matTi);
headRing.rotation.x = Math.PI / 2;
headRing.position.set(0, -7, 0);
scene.add(headRing);

// 3 Mayfield skull clamp pins
for (let k = 0; k < 3; k++) {
  const ang = (k * 2 * Math.PI) / 3 + 0.3;
  const pin = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 0.4, 13, 12), matTi);
  pin.position.set(20 * Math.cos(ang), -7, 20 * Math.sin(ang));
  pin.rotation.z = Math.cos(ang) * 1.2;
  pin.rotation.x = -Math.sin(ang) * 1.2;
  scene.add(pin);
}

// 2. Skull Dome with Ø22 mm Craniotomy Opening
const matSkull = new THREE.MeshStandardMaterial({ color: 0xe2d9c8, roughness: 0.65, side: THREE.DoubleSide });
// Build skull ring around r=11..24 mm
const skullRingGeo = new THREE.RingGeometry(11.1, 24.0, 64, 8);
const srPos = skullRingGeo.attributes.position;
for (let i = 0; i < srPos.count; i++) {
  const x = srPos.getX(i), y = srPos.getY(i);
  const r = Math.hypot(x, y);
  const zCur = -0.028 * Math.max(0, r * r - 121);
  srPos.setZ(i, zCur);
}
skullRingGeo.computeVertexNormals();
const skullMesh = new THREE.Mesh(skullRingGeo, matSkull);
skullMesh.rotation.x = -Math.PI / 2;
skullMesh.position.y = 0.6;
scene.add(skullMesh);

// 3. Realistic Folded M1 Gyrus + Central Sulcus Mesh (dynamic pulsation + dimpling!)
function cortexHeight(x, z) {
  // z_three = -y_world; sulcus running obliquely
  const sulcusX = 1.6 * Math.sin(0.28 * z) + 0.25 * z;
  const dSulcus = x - sulcusX;
  const sulcusDepth = 4.0 * Math.exp(-0.5 * Math.pow(dSulcus / 1.05, 2));
  const gyrusDome = 1.45 * Math.exp(-((x + 2.8) ** 2 + (z - 0.5) ** 2) / 36.0) +
                    1.10 * Math.exp(-((x - 4.2) ** 2 + (z + 1.0) ** 2) / 30.0);
  const micro = 0.18 * Math.sin(0.55 * x + 0.35 * z) * Math.cos(0.42 * z);
  return gyrusDome + micro - sulcusDepth - 0.8;
}

const brainSegs = 68;
const brainGeo = new THREE.CircleGeometry(11.0, brainSegs);
// Replace CircleGeometry with dense PlaneGeometry masked to r<=11.0 for clean vertex dimpling!
const planeGeo = new THREE.PlaneGeometry(22.0, 22.0, 64, 64);
planeGeo.rotateX(-Math.PI / 2);
const bPos = planeGeo.attributes.position;
const baseBrainY = new Float32Array(bPos.count);
for (let i = 0; i < bPos.count; i++) {
  const x = bPos.getX(i), z = bPos.getZ(i);
  const r = Math.hypot(x, z);
  let y = cortexHeight(x, z);
  if (r > 11.0) {
    const scale = 11.0 / r;
    bPos.setX(i, x * scale);
    bPos.setZ(i, z * scale);
    y = cortexHeight(x * scale, z * scale) - 0.5;
  }
  baseBrainY[i] = y;
  bPos.setY(i, y);
}
planeGeo.computeVertexNormals();
const matBrain = new THREE.MeshStandardMaterial({
  color: 0xe68a98, roughness: 0.42, metalness: 0.05, transparent: true, opacity: 1.0,
});
const brainMesh = new THREE.Mesh(planeGeo, matBrain);
scene.add(brainMesh);

// Glowing FEM Dimple Stress Halo ring on cortical surface
const haloGeo = new THREE.RingGeometry(0.05, 0.85, 32);
haloGeo.rotateX(-Math.PI / 2);
const matHalo = new THREE.MeshBasicMaterial({ color: 0xfacc15, transparent: true, opacity: 0.0, side: THREE.DoubleSide });
const stressHalo = new THREE.Mesh(haloGeo, matHalo);
scene.add(stressHalo);

// 4. 3D Draped Red/Blue Pial Vessels + Subsurface Penetrating Arterioles
const vesselGroup = new THREE.Group();
const matArt = new THREE.MeshStandardMaterial({ color: 0xdc2626, roughness: 0.35 });
const matVein = new THREE.MeshStandardMaterial({ color: 0x2563eb, roughness: 0.35 });
for (const seg of SIM.vessels) {
  const [x0, y0, x1, y1, rad, isArt] = seg;
  const r0 = Math.hypot(x0, y0), r1 = Math.hypot(x1, y1);
  if (r0 > 10.8 && r1 > 10.8) continue;
  const p0 = new THREE.Vector3(x0, cortexHeight(x0, -y0) + rad * 0.5, -y0);
  const p1 = new THREE.Vector3(x1, cortexHeight(x1, -y1) + rad * 0.5, -y1);
  const len = p0.distanceTo(p1);
  if (len < 0.05) continue;
  const cyl = new THREE.Mesh(new THREE.CylinderGeometry(rad, rad * 0.92, len, 8), isArt ? matArt : matVein);
  cyl.position.copy(p0).lerp(p1, 0.5);
  cyl.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), p1.clone().sub(p0).normalize());
  vesselGroup.add(cyl);
}
// Add 18 subsurface vertical penetrating arterioles visible when X-Ray mode is toggled!
for (let i = 0; i < 18; i++) {
  const s = SIM.vessels[(i * 7) % SIM.vessels.length];
  const px = s[0], pz = -s[1];
  if (Math.hypot(px, pz) < 9.5) {
    const py = cortexHeight(px, pz);
    const penV = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.03, 3.2, 8), matArt);
    penV.position.set(px, py - 1.6, pz);
    vesselGroup.add(penV);
  }
}
scene.add(vesselGroup);

// 5. 64-Thread TSP Path & Target Markers
const tspPts = SIM.targets_xy.map(pt => new THREE.Vector3(pt[0], cortexHeight(pt[0], -pt[1]) + 0.14, -pt[1]));
const tspGeo = new THREE.BufferGeometry().setFromPoints(tspPts);
const tspLine = new THREE.Line(tspGeo, new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.75 }));
tspLine.visible = false;
scene.add(tspLine);

const targetDots = [];
const dotGeo = new THREE.SphereGeometry(0.16, 10, 10);
for (let i = 0; i < tspPts.length; i++) {
  const m = new THREE.Mesh(dotGeo, new THREE.MeshBasicMaterial({ color: 0x22c55e }));
  m.position.copy(tspPts[i]);
  m.visible = false;
  scene.add(m);
  targetDots.push(m);
}

// 64 Implanted Golden Polyimide Threads + Neural Firing Pulse Beads
const threadMeshes = [];
const spikeBeads = [];
const matThread = new THREE.MeshStandardMaterial({ color: 0xfacc15, emissive: 0x713f12, roughness: 0.3, metalness: 0.4 });
const beadGeo = new THREE.SphereGeometry(0.14, 8, 8);
for (let i = 0; i < tspPts.length; i++) {
  const p = tspPts[i];
  const th = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.045, 3.4, 6), matThread);
  th.position.set(p.x, p.y - 1.5, p.z);
  th.visible = false;
  scene.add(th);
  threadMeshes.push(th);

  const bd = new THREE.Mesh(beadGeo, new THREE.MeshBasicMaterial({ color: 0x4ade80 }));
  bd.position.set(p.x, p.y - 1.2, p.z);
  bd.visible = false;
  scene.add(bd);
  spikeBeads.push(bd);
}

// 6. Full Articulated 8-DOF NeuroThread-R1 Robot Gantry + Stages + Gimbal + End-Effector
const matAlDark = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.4, metalness: 0.75 });
const matAlLight = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.3, metalness: 0.8 });
const matBlue = new THREE.MeshStandardMaterial({ color: 0x0284c7, roughness: 0.3, metalness: 0.5 });
const matGold = new THREE.MeshStandardMaterial({ color: 0xf59e0b, roughness: 0.3, metalness: 0.65 });

// Fixed Dual C-Gantry Columns & Top X-Bridge (at rear z = -72)
const colL = new THREE.Mesh(new THREE.BoxGeometry(12, 92, 14), matAlDark);
colL.position.set(-72, 16, -72);
scene.add(colL);
const colR = new THREE.Mesh(new THREE.BoxGeometry(12, 92, 14), matAlDark);
colR.position.set(72, 16, -72);
scene.add(colR);
const topBridge = new THREE.Mesh(new THREE.BoxGeometry(162, 12, 16), matAlLight);
topBridge.position.set(0, 62, -72);
scene.add(topBridge);

// J1 X-Carriage + Y-Cantilever Arm
const xCarriageGroup = new THREE.Group();
const yArm = new THREE.Mesh(new THREE.BoxGeometry(18, 10, 96), matAlLight);
yArm.position.set(0, 52, -32);
xCarriageGroup.add(yArm);
scene.add(xCarriageGroup);

// J2 Y-Carriage + J3 Z-Slide + Airpel E16 Counterbalance
const yCarriageGroup = new THREE.Group();
const yBlock = new THREE.Mesh(new THREE.BoxGeometry(22, 10, 22), matBlue);
yBlock.position.set(0, 44, 0);
yCarriageGroup.add(yBlock);
xCarriageGroup.add(yCarriageGroup);

const zStageGroup = new THREE.Group();
const zCol = new THREE.Mesh(new THREE.BoxGeometry(12, 32, 12), matAlLight);
zCol.position.set(0, 28, 0);
zStageGroup.add(zCol);
const airpel = new THREE.Mesh(new THREE.CylinderGeometry(2.8, 2.8, 28, 14), matBlue);
airpel.position.set(-9, 29, 0);
zStageGroup.add(airpel);
yCarriageGroup.add(zStageGroup);

// J4/J5 2-Axis Cortical Gimbal + Optical 5-Cam/OCT Turret
const gimbalGroup = new THREE.Group();
gimbalGroup.position.set(0, 12, 0);
const gimbalRing = new THREE.Mesh(new THREE.BoxGeometry(18, 5, 18), matGold);
gimbalGroup.add(gimbalRing);
const turret = new THREE.Mesh(new THREE.CylinderGeometry(11, 10, 6, 24), matAlDark);
turret.position.set(0, -5.5, 0);
gimbalGroup.add(turret);

// 5-Camera Multi-Wavelength + OCT Scan Cone Rays
const scanCones = new THREE.Group();
const matScan = new THREE.MeshBasicMaterial({ color: 0x22c55e, transparent: true, opacity: 0.28, wireframe: true });
const octCone = new THREE.Mesh(new THREE.ConeGeometry(4.5, 16, 20, 1, true), matScan);
octCone.position.set(0, -14, 0);
octCone.rotation.x = Math.PI;
scanCones.add(octCone);
gimbalGroup.add(scanCones);

// J6 VCA + Ti Flexure + Needle Zn
const needleGroup = new THREE.Group();
const vcaCan = new THREE.Mesh(new THREE.CylinderGeometry(3.2, 3.2, 7, 16), matBlue);
vcaCan.position.set(0, -10, 0);
needleGroup.add(vcaCan);
const needleMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.05, 11, 8), new THREE.MeshStandardMaterial({ color: 0xe2e8f0, metalness: 0.9, roughness: 0.15 }));
needleMesh.position.set(0, -18, 0);
needleGroup.add(needleMesh);
// Pincher DLC Collar & Wire
const collarMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.65, 0.65, 1.4, 12), matGold);
collarMesh.position.set(0, -15, 0);
needleGroup.add(collarMesh);
gimbalGroup.add(needleGroup);

zStageGroup.add(gimbalGroup);

// 7. N1 Titanium Hermetic Implant Can (lowers in Phase 6)
const n1Group = new THREE.Group();
const n1Can = new THREE.Mesh(new THREE.CylinderGeometry(11.4, 11.4, 2.4, 48), matTi);
n1Group.add(n1Can);
const n1Cap = new THREE.Mesh(new THREE.CylinderGeometry(9.6, 10.6, 0.8, 36), matAlDark);
n1Cap.position.y = 1.4;
n1Group.add(n1Cap);
n1Group.position.set(0, 32, 0);
n1Group.visible = false;
scene.add(n1Group);

// Camera Presets & Auto Choreography
let camMode = "auto";
window.setCam = (m) => {
  camMode = m;
  document.getElementById("autoCamBtn").textContent = "自动跟随: " + (m === "auto" ? "开" : "关");
  if (m === "or") { camera.position.set(58, 52, 74); controls.target.set(0, 8, 0); }
  else if (m === "macro") { camera.position.set(0, 44, 14); controls.target.set(0, 0, 0); }
  else if (m === "micro") { camera.position.set(9, 10, 12); controls.target.set(-2.5, -1, 0); }
};

document.getElementById("xrayChk").onchange = (e) => {
  matBrain.opacity = e.target.checked ? 0.38 : 1.0;
};

// Timeline State & Animation Loop
let progress = 0.0;  // 0..1 across 24 seconds nominal
let playing = true;
let speedMul = 1.0;
const slider = document.getElementById("timelineSlider");
const playBtn = document.getElementById("playBtn");
playBtn.onclick = () => { playing = !playing; playBtn.textContent = playing ? "⏸ 暂停" : "▶ 播放"; };
slider.oninput = (e) => { playing = false; playBtn.textContent = "▶ 播放"; progress = (+e.target.value) / 1000.0; };
document.getElementById("speedSel").onchange = (e) => { speedMul = +e.target.value; };
document.querySelectorAll(".phaseItem").forEach(el => {
  el.onclick = () => { progress = +el.dataset.p; slider.value = Math.round(progress * 1000); };
});

let lastTime = performance.now();
function updateScene(p, tClock) {
  // Brain living pulsation
  const pulsMm = 0.14 * Math.sin(2 * Math.PI * 1.2 * tClock) + 0.18 * Math.sin(2 * Math.PI * 0.25 * tClock);

  // Determine current phase (0..6)
  let phaseIdx = 0;
  let phaseTitle = "";
  let implantedCount = 0;
  let forceMn = 0.0;
  let impKohm = 6191;
  let gimbalTilt = 0.0;
  let dimpleTargetX = -2.8, dimpleTargetZ = -0.5, dimpleDepth = 0.0;
  let needleOffsetY = 0.0;
  let zPark = 0.0;
  let targetX = 0.0, targetZ = 0.0;

  scanCones.visible = false;
  tspLine.visible = p >= 0.28 && p < 0.84;
  n1Group.visible = p >= 0.82;

  if (p < 0.14) {
    phaseIdx = 0;
    phaseTitle = "Phase 1: 立体定向固定与 Ø22 mm 开颅窗配准";
    const s = p / 0.14;
    zPark = 18 * (1 - s);
    targetX = -15 * (1 - s);
    targetZ = -12 * (1 - s);
  } else if (p < 0.28) {
    phaseIdx = 1;
    phaseTitle = "Phase 2: 5相机多光谱 + 1310nm SS-OCT 血管扫描";
    const s = (p - 0.14) / 0.14;
    scanCones.visible = true;
    targetX = 5.0 * Math.sin(2 * Math.PI * s);
    targetZ = 4.0 * Math.cos(2 * Math.PI * s);
    zPark = 4.0;
  } else if (p < 0.38) {
    phaseIdx = 2;
    phaseTitle = "Phase 3: 64 根电极避血管 2-Opt TSP 路径规划";
    const s = (p - 0.28) / 0.10;
    const visN = Math.floor(s * 64);
    for (let i = 0; i < 64; i++) targetDots[i].visible = i <= visN;
    targetX = tspPts[0].x;
    targetZ = tspPts[0].z;
    zPark = 3.0;
  } else if (p < 0.58) {
    phaseIdx = 3;
    phaseTitle = "Phase 4: 丝线 #1 微距精细穿刺 (14° 脑回法向对准)";
    for (let i = 0; i < 64; i++) targetDots[i].visible = true;
    const s = (p - 0.38) / 0.20;
    targetX = tspPts[0].x;
    targetZ = tspPts[0].z;
    dimpleTargetX = targetX;
    dimpleTargetZ = targetZ;
    gimbalTilt = 0.24 * Math.min(1, s * 4);
    if (s < 0.40) {
      const ds = s / 0.40;
      needleOffsetY = -5.2 * ds;
      dimpleDepth = 0.42 * ds;
      forceMn = 0.515 * ds;
      impKohm = ds < 0.3 ? 421 : 680;
    } else if (s < 0.72) {
      const ds = (s - 0.40) / 0.32;
      needleOffsetY = -5.2 - 3.0 * ds;
      dimpleDepth = 0.05;
      forceMn = 0.055 + 0.09 * ds;
      impKohm = 204;
      implantedCount = 1;
    } else {
      const ds = (s - 0.72) / 0.28;
      needleOffsetY = -8.2 + 8.2 * ds;
      forceMn = -0.071 * (1 - ds);
      impKohm = 204;
      implantedCount = 1;
    }
  } else if (p < 0.82) {
    phaseIdx = 4;
    phaseTitle = "Phase 5: 64 根“缝纫机式”高速连续自动植入";
    const s = (p - 0.58) / 0.24;
    const fIdx = s * 63.99;
    const idx = Math.floor(fIdx);
    const sub = fIdx - idx;
    const pA = tspPts[idx], pB = tspPts[Math.min(63, idx + 1)];
    targetX = THREE.MathUtils.lerp(pA.x, pB.x, sub < 0.35 ? sub / 0.35 : 1.0);
    targetZ = THREE.MathUtils.lerp(pA.z, pB.z, sub < 0.35 ? sub / 0.35 : 1.0);
    const stitch = sub > 0.35 ? Math.sin(((sub - 0.35) / 0.65) * Math.PI) : 0.0;
    needleOffsetY = -6.8 * stitch;
    dimpleDepth = 0.22 * stitch * (stitch > 0.3 ? 0.3 : 1.0);
    dimpleTargetX = pB.x;
    dimpleTargetZ = pB.z;
    gimbalTilt = 0.16 * Math.sin(idx * 0.4);
    implantedCount = idx + (sub > 0.7 ? 1 : 0);
    forceMn = stitch > 0.1 ? (0.48 * stitch) : 0.0;
    impKohm = stitch > 0.2 ? 204 : 6191;
    for (let i = 0; i < 64; i++) targetDots[i].visible = i >= implantedCount;
  } else if (p < 0.92) {
    phaseIdx = 5;
    phaseTitle = "Phase 6: N1 级钛合金密封植入体落位开颅窗";
    for (let i = 0; i < 64; i++) targetDots[i].visible = false;
    implantedCount = 64;
    const s = (p - 0.82) / 0.10;
    zPark = 28 * s;
    n1Group.position.y = THREE.MathUtils.lerp(24.0, 1.0, s * s);
    impKohm = 204;
  } else {
    phaseIdx = 6;
    phaseTitle = "Phase 7: 1,024 通道在体神经信号激活验收";
    for (let i = 0; i < 64; i++) targetDots[i].visible = false;
    implantedCount = 64;
    zPark = 28;
    n1Group.position.y = 1.0;
    impKohm = 204;
  }

  // Update 64 thread visibility + neural firing beads
  for (let i = 0; i < 64; i++) {
    threadMeshes[i].visible = i < implantedCount;
    spikeBeads[i].visible = (phaseIdx === 6);
    if (phaseIdx === 6) {
      const wave = ((tClock * 1.8 + i * 0.11) % 1.0);
      spikeBeads[i].position.y = tspPts[i].y - 3.0 + wave * 3.4;
    }
  }

  // Update Brain Vertex Pulsation + Live 3D Dimpling
  for (let i = 0; i < bPos.count; i++) {
    const x = bPos.getX(i), z = bPos.getZ(i);
    const d2 = (x - dimpleTargetX) ** 2 + (z - dimpleTargetZ) ** 2;
    const dmp = dimpleDepth * Math.exp(-d2 / 0.85);
    bPos.setY(i, baseBrainY[i] + pulsMm - dmp);
  }
  bPos.needsUpdate = true;

  // Stress halo
  matHalo.opacity = dimpleDepth > 0.02 ? Math.min(0.85, dimpleDepth * 2.1) : 0.0;
  stressHalo.position.set(dimpleTargetX, cortexHeight(dimpleTargetX, dimpleTargetZ) + pulsMm - dimpleDepth + 0.08, dimpleTargetZ);

  // Update Robot Articulated Joints (with 1:1 cortical surface alignment)
  const surfY = cortexHeight(targetX, targetZ) + pulsMm;
  xCarriageGroup.position.x = targetX;
  yCarriageGroup.position.z = targetZ;
  zStageGroup.position.y = zPark + surfY * 0.35;
  gimbalGroup.rotation.z = gimbalTilt;
  needleGroup.position.y = needleOffsetY;
  collarMesh.position.y = -15.0 + Math.max(0, -needleOffsetY * 0.4);

  // Auto camera choreography
  if (camMode === "auto") {
    if (p < 0.28) {
      camera.position.lerp(new THREE.Vector3(56, 48, 70), 0.04);
      controls.target.lerp(new THREE.Vector3(0, 6, 0), 0.05);
    } else if (p < 0.38) {
      camera.position.lerp(new THREE.Vector3(0, 38, 22), 0.05);
      controls.target.lerp(new THREE.Vector3(0, 0, 0), 0.06);
    } else if (p < 0.58) {
      camera.position.lerp(new THREE.Vector3(targetX + 9, 9, targetZ + 11), 0.06);
      controls.target.lerp(new THREE.Vector3(targetX, -0.5, targetZ), 0.07);
    } else if (p < 0.82) {
      camera.position.lerp(new THREE.Vector3(16, 22, 24), 0.04);
      controls.target.lerp(new THREE.Vector3(0, 0, 0), 0.05);
    } else {
      camera.position.lerp(new THREE.Vector3(24, 20, 28), 0.04);
      controls.target.lerp(new THREE.Vector3(0, 1, 0), 0.05);
    }
  }

  // Update HUD
  document.getElementById("phaseBadge").textContent = phaseTitle;
  document.getElementById("kThreads").textContent = `${implantedCount} / 64`;
  document.getElementById("kChans").textContent = `${implantedCount * 16} / 1024`;
  document.getElementById("kForce").textContent = `${forceMn.toFixed(3)} mN`;
  document.getElementById("kImp").textContent = `${impKohm} kΩ`;
  document.getElementById("kGimbal").textContent = `${(gimbalTilt * 180 / Math.PI).toFixed(1)}°`;
  document.getElementById("timeTxt").textContent = `${(p * 100).toFixed(1)}%`;

  const items = document.querySelectorAll(".phaseItem");
  items.forEach((el, idx) => {
    el.classList.remove("active", "done");
    if (idx < phaseIdx) el.classList.add("done");
    else if (idx === phaseIdx) el.classList.add("active");
  });
}

function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, (now - lastTime) * 0.001);
  lastTime = now;
  if (playing) {
    progress = (progress + (dt * speedMul) / 24.0) % 1.0;
    slider.value = Math.round(progress * 1000);
  }
  updateScene(progress, now * 0.001);
  controls.update();
  renderer.render(scene, camera);
}
requestAnimationFrame(animate);

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
</script>
</body>
</html>
"""
    os.makedirs(os.path.dirname(out_html), exist_ok=True)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html.replace("__PAYLOAD__", json.dumps(payload)))
    print(f"Generated interactive 3D full-surgery simulator: {out_html}")


if __name__ == "__main__":
    build_3d_surgery_html()
