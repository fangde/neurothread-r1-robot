"""
NeuroThread-R1: 1080p FEM Implantation Video & Interactive HTML5 FEM Explorer
=============================================================================
1. Renders a 1920x1080 (30 fps, H.264) 3-panel synchronized FEM simulation video:
     - Left: 2D Axisymmetric Nonlinear FEM Deformed Mesh + Von Mises Stress Field
     - Top-Right: Live Axial Force Fz(z) & Cortical Dimpling Curve
     - Bottom-Right: Zoomed Needle-Pincher-Thread Cartridge Mechanism & State Telemetry
2. Generates a standalone interactive HTML5/Canvas FEM Explorer (`neurothread_r1_interactive_fem.html`)
   allowing timeline scrubbing, Ø24/Ø40/Ø80 um switching, stress/strain toggling, and
   inspection of the 64-thread cortical vascular-avoidance map.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import PolyCollection
from matplotlib.gridspec import GridSpec
import numpy as np


def render_fem_video(
    npz_path: str = "outputs/fem_tissue_snapshots.npz",
    metrics_path: str = "outputs/neurothread_r1_metrics.json",
    out_mp4: str = "outputs/fem_electrode_insertion_sim.mp4",
):
    data = np.load(npz_path)
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    coords = data["coords"]
    elems = data["elems"]
    z_tip = data["d24_z_tip"]
    forces = data["d24_force_mn"]
    dimples = data["d24_dimple_um"]
    u_all = data["d24_u"]
    vm_all = data["d24_vm"]

    # Interpolate 82 FEM steps smoothly to 300 frames (10 s @ 30 fps) + 30 hold frames = 330 frames (11 s)
    n_steps = len(z_tip)
    s_raw = np.arange(n_steps, dtype=np.float64)
    n_anim = 300
    s_interp = np.linspace(0.0, n_steps - 1, n_anim)
    idx_deep = int(np.argmin(z_tip))

    frame_dir = os.path.join("outputs", "_video_frames")
    os.makedirs(frame_dir, exist_ok=True)

    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.unicode_minus": False,
    })

    for fi in range(n_anim + 30):
        s_val = s_interp[min(fi, n_anim - 1)]
        i0 = int(math.floor(s_val))
        i1 = min(n_steps - 1, i0 + 1)
        w = s_val - i0

        u = (1.0 - w) * u_all[i0] + w * u_all[i1]
        vm = (1.0 - w) * vm_all[i0] + w * vm_all[i1]
        zt = float((1.0 - w) * z_tip[i0] + w * z_tip[i1])
        fz = float((1.0 - w) * forces[i0] + w * forces[i1])
        dmp = float((1.0 - w) * dimples[i0] + w * dimples[i1])

        retracting = s_val > idx_deep + 0.3
        idx_punc_peak = int(np.argmax(forces[: max(2, min(idx_deep, 41))]))
        if not retracting and fz > 0.08 and i0 < idx_punc_peak:
            phase_txt = "PHASE I: PRE-PUNCTURE PIAL DIMPLING"
            phase_col = "#F59E0B"
        elif not retracting and abs(i0 - idx_punc_peak) <= 2:
            phase_txt = "PHASE II: PIAL RUPTURE & PUNCTURE DROP"
            phase_col = "#EF4444"
        elif not retracting:
            phase_txt = "PHASE III: DEEP CORTICAL INSERTION (0->3 mm)"
            phase_col = "#38BDF8"
        else:
            phase_txt = "PHASE IV: PINCHER RELEASE & NEEDLE RETRACTION"
            phase_col = "#10B981"

        fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor="#0F172A")
        gs = GridSpec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1.0, 1.0], wspace=0.18, hspace=0.25)

        # Left (spanning both rows): Axisymmetric FEM Deformed Stress Field
        ax_fem = fig.add_subplot(gs[:, 0], facecolor="#020617")
        def_coords = coords + u.reshape(-1, 2)
        polys_pos = def_coords[elems]
        polys_neg = polys_pos.copy()
        polys_neg[:, :, 0] *= -1.0
        all_polys = np.concatenate([polys_neg, polys_pos], axis=0)
        all_vals = np.concatenate([vm, vm], axis=0)

        pc = PolyCollection(all_polys, array=all_vals, cmap="inferno", clim=(0.0, 220.0), edgecolors="#1E293B", linewidths=0.18)
        ax_fem.add_collection(pc)

        # Draw Needle (and Polyimide Thread!)
        z_needle_pts = np.linspace(zt, 0.38, 30)
        r_needle_pts = np.minimum(0.012, 0.0015 + (z_needle_pts - zt) * math.tan(math.radians(12.0)))
        nx = np.concatenate([-r_needle_pts[::-1], r_needle_pts])
        nz = np.concatenate([z_needle_pts[::-1], z_needle_pts])
        ax_fem.fill(nx, nz, facecolor="#38BDF8", edgecolor="#F8FAFC", lw=0.9, alpha=0.92, zorder=6)

        # Polyimide thread stays down at max reached depth during retraction
        thread_bot = -3.0 if retracting else min(0.0, zt + 0.025)
        if thread_bot < -0.05:
            ax_fem.plot([0.008, 0.008], [thread_bot, 0.38], color="#FACC15", lw=2.4, zorder=7, label="4x16 um Polyimide Thread")

        ax_fem.axhline(0.0, color="#94A3B8", lw=0.8, ls="--", alpha=0.6)
        ax_fem.set_xlim(-0.38, 0.38)
        ax_fem.set_ylim(-3.35, 0.28)
        ax_fem.set_xlabel("Radial Position r (mm)", color="#E2E8F0", fontsize=11)
        ax_fem.set_ylabel("Cortical Depth z (mm)", color="#E2E8F0", fontsize=11)
        ax_fem.tick_params(colors="#CBD5E1")
        ax_fem.set_title("2D Axisymmetric Nonlinear FEM: Von Mises Cauchy Stress (kPa)", color="#F8FAFC", fontsize=13, fontweight="bold", pad=10)
        cbar = fig.colorbar(pc, ax=ax_fem, shrink=0.82, pad=0.02)
        cbar.set_label("Von Mises Stress (kPa)", color="#E2E8F0", fontsize=10)
        cbar.ax.tick_params(colors="#CBD5E1")

        # Top-Right: Live Force-Depth Curve
        ax_f = fig.add_subplot(gs[0, 1], facecolor="#1E293B")
        z_depth = -z_tip
        ax_f.plot(z_depth[: idx_deep + 1], forces[: idx_deep + 1], color="#334155", lw=1.8, ls=":")
        ax_f.plot(z_depth[idx_deep:], forces[idx_deep:], color="#334155", lw=1.5, ls=":")
        if not retracting:
            ax_f.plot(z_depth[: i0 + 1], forces[: i0 + 1], color="#38BDF8", lw=2.8, label="Insertion Fz(z)")
        else:
            ax_f.plot(z_depth[: idx_deep + 1], forces[: idx_deep + 1], color="#38BDF8", lw=2.0, alpha=0.55)
            ax_f.plot(z_depth[idx_deep : i0 + 1], forces[idx_deep : i0 + 1], color="#10B981", lw=2.8, label="Retraction Drag Fz(z)")
        ax_f.scatter([-zt], [fz], color="#FACC15", s=95, edgecolor="#FFFFFF", zorder=6)
        ax_f.axhline(0, color="#64748B", lw=0.8)
        ax_f.set_xlim(-0.05, 3.15)
        ax_f.set_ylim(-0.32, max(0.85, float(np.max(forces)) * 1.25))
        ax_f.set_xlabel("Needle Tip Command Depth (mm)", color="#E2E8F0", fontsize=10.5)
        ax_f.set_ylabel("Axial Force Fz (mN)", color="#E2E8F0", fontsize=10.5)
        ax_f.tick_params(colors="#CBD5E1")
        ax_f.grid(True, color="#334155", alpha=0.6)
        ax_f.legend(loc="upper right", facecolor="#0F172A", labelcolor="#F8FAFC", fontsize=9.5)
        ax_f.set_title("FEM Insertion & Retraction Force Signature (Ø24 um, 2.0 mm/s)", color="#F8FAFC", fontsize=12, fontweight="bold")

        # Bottom-Right: Mechanism Telemetry + Zoomed Needle/Pincher State
        ax_m = fig.add_subplot(gs[1, 1], facecolor="#1E293B")
        ax_m.set_xlim(0, 100)
        ax_m.set_ylim(0, 100)
        ax_m.axis("off")

        ax_m.add_patch(patches.FancyBboxPatch((3, 74), 94, 20, boxstyle="round,pad=1.5", facecolor="#0F172A", edgecolor=phase_col, lw=2.0))
        ax_m.text(50, 84, phase_txt, color=phase_col, ha="center", va="center", fontsize=12.5, fontweight="bold")

        telemetry = (
            f"Needle Tip Depth      : {-zt:6.3f} mm\n"
            f"Pial Dimpling Depth   : {dmp:6.1f} um\n"
            f"Axial Force Fz        : {fz:+6.4f} mN\n"
            f"Peak Von Mises Stress : {float(np.max(vm)):6.1f} kPa\n"
            f"Min Element Jac. detJ : {metrics['fem_diameter_study']['d24_um']['min_jacobian_det']:6.4f}\n"
            f"Pincher Support       : {'RELEASED (Retracting)' if retracting else 'ENGAGED (L_eff=1.45 mm)'}\n"
            f"Buckling Safety Factor: {metrics['fem_needle_buckling']['pincher_supported_safety_factor']:.2f}x (free) / {metrics['fem_needle_buckling']['pincher_engaged_safety_factor']:.1f}x (dimple)"
        )
        ax_m.text(
            6, 65, telemetry, va="top", family="monospace", fontsize=10.8,
            color="#E2E8F0", linespacing=1.55,
        )

        fig.suptitle(
            "NeuroThread-R1 Finite Element Electrode Implantation Simulation (Total Lagrangian SRI Q4 FEM)",
            color="#F8FAFC", fontsize=15.5, fontweight="bold", y=0.96,
        )
        plt.savefig(os.path.join(frame_dir, f"frame_{fi:04d}.png"), dpi=100, facecolor="#0F172A")
        plt.close(fig)

    # Encode via ffmpeg
    cmd = [
        "ffmpeg", "-y", "-framerate", "30",
        "-i", os.path.join(frame_dir, "frame_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
        out_mp4,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print(f"Rendered video: {out_mp4}")


def build_interactive_html(
    npz_path: str = "outputs/fem_tissue_snapshots.npz",
    plan_npz_path: str = "outputs/planning_and_control.npz",
    metrics_path: str = "outputs/neurothread_r1_metrics.json",
    out_html: str = "outputs/neurothread_r1_interactive_fem.html",
):
    data = np.load(npz_path)
    plan_data = np.load(plan_npz_path)
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    coords = data["coords"]
    elems = data["elems"]
    # Filter elements inside display window r <= 0.45 mm and z >= -3.45 mm so HTML payload is crisp & fast
    xe_c = np.mean(coords[elems], axis=1)
    vis_mask = (xe_c[:, 0] <= 0.45) & (xe_c[:, 1] >= -3.45)
    vis_elems = elems[vis_mask]

    # Sample ~28 keyframes across each diameter dataset (24, 40, 80 um) for smooth browser scrubbing
    def _pack_dataset(prefix: str) -> Dict:
        z_t = data[f"{prefix}_z_tip"]
        n_tot = len(z_t)
        idx_d = int(np.argmin(z_t))
        idx_p = int(np.argmax(data[f"{prefix}_force_mn"][: max(2, min(idx_d, 41))]))
        sel = sorted(set(list(np.linspace(0, n_tot - 1, 28, dtype=int)) + [idx_p, idx_d]))
        # Store vertex positions for vis_elems or nodal u for all nodes
        # Actually only 1500 nodes -> rounding to 4 decimals keeps JSON very compact!
        return {
            "z_tip": [round(float(z_t[i]), 4) for i in sel],
            "force": [round(float(data[f"{prefix}_force_mn"][i]), 4) for i in sel],
            "dimple": [round(float(data[f"{prefix}_dimple_um"][i]), 1) for i in sel],
            "u": np.round(data[f"{prefix}_u"][sel], 4).tolist(),
            "vm": np.round(data[f"{prefix}_vm"][sel][:, vis_mask], 1).tolist(),
            "eps": np.round(data[f"{prefix}_eps"][sel][:, vis_mask], 3).tolist(),
        }

    payload = {
        "coords": np.round(coords, 4).tolist(),
        "elems": vis_elems.tolist(),
        "datasets": {
            "d24": _pack_dataset("d24"),
            "d40": _pack_dataset("d40"),
            "d80": _pack_dataset("d80"),
        },
        "targets_xy": np.round(plan_data["targets_xy_mm"], 3).tolist(),
        "clearances": np.round(plan_data["clearances_um"], 1).tolist(),
        "metrics": metrics,
    }

    html_template = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>NeuroThread-R1 有限元电极植入交互式仿真平台</title>
<style>
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { margin: 0; background: #0f172a; color: #e2e8f0; }
  header { padding: 14px 24px; background: #1e293b; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; }
  header h1 { margin: 0; font-size: 18px; color: #38bdf8; }
  .badge { background: #0284c7; color: #fff; padding: 4px 10px; border-radius: 12px; font-size: 12px; font-weight: 600; }
  .grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; padding: 16px 24px; max-width: 1520px; margin: 0 auto; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }
  .card h2 { margin: 0 0 10px 0; font-size: 14px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; }
  canvas { width: 100%; background: #020617; border-radius: 8px; border: 1px solid #334155; display: block; }
  .controls { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-top: 12px; background: #0f172a; padding: 10px 14px; border-radius: 8px; }
  button, select { background: #0284c7; color: #fff; border: none; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 13px; font-weight: 600; }
  button:hover { background: #0369a1; }
  input[type=range] { flex: 1; min-width: 180px; accent-color: #38bdf8; }
  .kpi-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 10px; }
  .kpi { background: #0f172a; padding: 10px; border-radius: 8px; border-left: 3px solid #38bdf8; }
  .kpi .lbl { font-size: 11px; color: #94a3b8; }
  .kpi .val { font-size: 17px; font-weight: 700; color: #f8fafc; margin-top: 2px; }
</style>
</head>
<body>
<header>
  <h1>NeuroThread-R1 神经电极植入机器人 — 非线性有限元 (FEM) 交互仿真器</h1>
  <span class="badge">Total Lagrangian Q4-SRI FEM | 64 Threads / 1,024 Channels</span>
</header>
<div class="grid">
  <div class="card">
    <h2>2D 轴对称脑皮层非线性有限元变形网格与应力/应变场</h2>
    <canvas id="femCanvas" width="760" height="540"></canvas>
    <div class="controls">
      <button id="playBtn">▶ 播放 / 暂停</button>
      <input id="stepSlider" type="range" min="0" max="29" value="0">
      <select id="diamSel">
        <option value="d24">Ø24 μm 钨铼微针 (NeuroThread-R1)</option>
        <option value="d40">Ø40 μm 未减薄微针</option>
        <option value="d80">Ø80 μm 传统刚性探针</option>
      </select>
      <select id="fieldSel">
        <option value="vm">Von Mises 等效应力 (kPa)</option>
        <option value="eps">对数等效应变 ε_eq</option>
      </select>
    </div>
  </div>
  <div style="display:flex; flex-direction:column; gap:16px;">
    <div class="card">
      <h2>实时轴向植入/回撤力-深度曲线 Fz(z)</h2>
      <canvas id="forceCanvas" width="580" height="240"></canvas>
      <div class="kpi-grid">
        <div class="kpi"><div class="lbl">当前针尖深度</div><div class="val" id="kDepth">0.00 mm</div></div>
        <div class="kpi"><div class="lbl">软脑膜凹陷 Dimple</div><div class="val" id="kDimple">0.0 μm</div></div>
        <div class="kpi"><div class="lbl">轴向力 Fz</div><div class="val" id="kForce">0.000 mN</div></div>
        <div class="kpi"><div class="lbl">软脑膜刺破峰值</div><div class="val" id="kPunc">-</div></div>
        <div class="kpi"><div class="lbl">微针屈曲安全系数</div><div class="val" id="kSF">-</div></div>
        <div class="kpi"><div class="lbl">慢性微动降应力比</div><div class="val" id="kChron">-</div></div>
      </div>
    </div>
    <div class="card">
      <h2>Ø22 mm 开颅窗 64 根电极避血管 TSP 规划图 (≥150 μm 安全边距)</h2>
      <canvas id="planCanvas" width="580" height="220"></canvas>
    </div>
  </div>
</div>

<script>
const DATA = __PAYLOAD__;
const femCvs = document.getElementById("femCanvas");
const fctx = femCvs.getContext("2d");
const forceCvs = document.getElementById("forceCanvas");
const pctx = forceCvs.getContext("2d");
const planCvs = document.getElementById("planCanvas");
const vctx = planCvs.getContext("2d");

let curDiam = "d24", curField = "vm", curIdx = 0, playing = true, timer = null;

function infernoColor(t) {
  t = Math.max(0, Math.min(1, t));
  const r = Math.round(255 * Math.min(1, 1.6 * t));
  const g = Math.round(255 * Math.pow(t, 1.8));
  const b = Math.round(255 * (0.25 + 0.65 * Math.sin(Math.PI * t)) * (1 - 0.55 * t));
  return `rgb(${r},${g},${b})`;
}

function drawAll() {
  const ds = DATA.datasets[curDiam];
  const slider = document.getElementById("stepSlider");
  slider.max = ds.z_tip.length - 1;
  if (curIdx >= ds.z_tip.length) curIdx = 0;
  slider.value = curIdx;

  // 1. FEM Mesh Canvas
  const W = femCvs.width, H = femCvs.height;
  fctx.fillStyle = "#020617";
  fctx.fillRect(0, 0, W, H);
  const rLim = 0.36, zTop = 0.25, zBot = -3.30;
  const toX = r => W * 0.5 + (r / rLim) * (W * 0.44);
  const toY = z => 25 + ((zTop - z) / (zTop - zBot)) * (H - 50);

  const u = ds.u[curIdx];
  const vals = ds[curField][curIdx];
  const vmax = curField === "vm" ? 210.0 : 0.45;
  const elems = DATA.elems, coords = DATA.coords;

  for (let e = 0; e < elems.length; e++) {
    const q = elems[e];
    fctx.fillStyle = infernoColor(vals[e] / vmax);
    fctx.strokeStyle = "rgba(15,23,42,0.45)";
    fctx.lineWidth = 0.5;
    for (const sgn of [-1, 1]) {
      fctx.beginPath();
      for (let k = 0; k < 4; k++) {
        const nid = q[k];
        const rx = sgn * (coords[nid][0] + u[2 * nid]);
        const zx = coords[nid][1] + u[2 * nid + 1];
        const px = toX(rx), py = toY(zx);
        if (k === 0) fctx.moveTo(px, py); else fctx.lineTo(px, py);
      }
      fctx.closePath();
      fctx.fill();
      fctx.stroke();
    }
  }

  // Draw needle
  const zt = ds.z_tip[curIdx];
  const diamUm = curDiam === "d24" ? 24 : (curDiam === "d40" ? 40 : 80);
  const rShaft = diamUm * 0.0005;
  const yTip = toY(zt), yTop = toY(0.25);
  const halfPx = (rShaft / rLim) * (W * 0.44);
  fctx.fillStyle = "#38bdf8";
  fctx.strokeStyle = "#f8fafc";
  fctx.lineWidth = 1.2;
  fctx.beginPath();
  fctx.moveTo(W * 0.5 - halfPx, yTop);
  fctx.lineTo(W * 0.5 - halfPx, yTip - 10);
  fctx.lineTo(W * 0.5, yTip);
  fctx.lineTo(W * 0.5 + halfPx, yTip - 10);
  fctx.lineTo(W * 0.5 + halfPx, yTop);
  fctx.closePath();
  fctx.fill();
  fctx.stroke();

  // 2. Force-Depth Curve
  const FW = forceCvs.width, FH = forceCvs.height;
  pctx.fillStyle = "#020617";
  pctx.fillRect(0, 0, FW, FH);
  pctx.strokeStyle = "#334155"; pctx.lineWidth = 1;
  const fMin = -0.35, fMax = Math.max(1.2, Math.max(...ds.force) * 1.15);
  const fx = d => 48 + (d / 3.1) * (FW - 70);
  const fy = fv => FH - 28 - ((fv - fMin) / (fMax - fMin)) * (FH - 48);
  pctx.beginPath(); pctx.moveTo(48, fy(0)); pctx.lineTo(FW - 20, fy(0)); pctx.stroke();

  pctx.strokeStyle = "#38bdf8"; pctx.lineWidth = 2.4;
  pctx.beginPath();
  for (let i = 0; i <= curIdx; i++) {
    const px = fx(-ds.z_tip[i]), py = fy(ds.force[i]);
    if (i === 0) pctx.moveTo(px, py); else pctx.lineTo(px, py);
  }
  pctx.stroke();
  pctx.fillStyle = "#facc15";
  pctx.beginPath(); pctx.arc(fx(-zt), fy(ds.force[curIdx]), 5, 0, Math.PI * 2); pctx.fill();

  pctx.fillStyle = "#94a3b8"; pctx.font = "11px sans-serif";
  pctx.fillText("Fz (mN)", 8, 18); pctx.fillText("植入深度 (mm)", FW - 90, FH - 6);

  // 3. KPIs
  const mKey = curDiam + "_um";
  const mEntry = DATA.metrics.fem_diameter_study[mKey];
  document.getElementById("kDepth").textContent = (-zt).toFixed(2) + " mm";
  document.getElementById("kDimple").textContent = ds.dimple[curIdx].toFixed(1) + " μm";
  document.getElementById("kForce").textContent = ds.force[curIdx].toFixed(3) + " mN";
  document.getElementById("kPunc").textContent = mEntry.puncture_force_mn.toFixed(3) + " mN";
  document.getElementById("kSF").textContent = DATA.metrics.fem_needle_buckling.pincher_supported_safety_factor.toFixed(2) + "x (Pincher)";
  document.getElementById("kChron").textContent = DATA.metrics.fem_chronic_micromotion.stress_reduction_factor + "x";

  // 4. Planning Map
  const PW = planCvs.width, PH = planCvs.height;
  vctx.fillStyle = "#020617"; vctx.fillRect(0, 0, PW, PH);
  const cx = PW * 0.5, cy = PH * 0.5, sc = 8.8;
  vctx.strokeStyle = "#475569"; vctx.lineWidth = 1.6;
  vctx.beginPath(); vctx.arc(cx, cy, 11 * sc, 0, Math.PI * 2); vctx.stroke();
  const pts = DATA.targets_xy;
  vctx.strokeStyle = "rgba(56,189,248,0.4)"; vctx.lineWidth = 1;
  vctx.beginPath();
  for (let i = 0; i < pts.length; i++) {
    const px = cx + pts[i][0] * sc, py = cy - pts[i][1] * sc;
    if (i === 0) vctx.moveTo(px, py); else vctx.lineTo(px, py);
  }
  vctx.stroke();
  for (let i = 0; i < pts.length; i++) {
    const px = cx + pts[i][0] * sc, py = cy - pts[i][1] * sc;
    vctx.fillStyle = i === 0 ? "#22c55e" : "#facc15";
    vctx.beginPath(); vctx.arc(px, py, 3.0, 0, Math.PI * 2); vctx.fill();
  }
  vctx.fillStyle = "#94a3b8"; vctx.font = "11px sans-serif";
  vctx.fillText(`64 根电极均距血管 ≥150 μm (最小净空 ${DATA.metrics.vascular_planning.min_vessel_clearance_um} μm, TSP路径缩短 ${DATA.metrics.vascular_planning.path_reduction_pct}%)`, 12, 18);
}

document.getElementById("playBtn").onclick = () => { playing = !playing; };
document.getElementById("stepSlider").oninput = e => { playing = false; curIdx = +e.target.value; drawAll(); };
document.getElementById("diamSel").onchange = e => { curDiam = e.target.value; curIdx = 0; drawAll(); };
document.getElementById("fieldSel").onchange = e => { curField = e.target.value; drawAll(); };

drawAll();
setInterval(() => {
  if (!playing) return;
  const n = DATA.datasets[curDiam].z_tip.length;
  curIdx = (curIdx + 1) % n;
  drawAll();
}, 140);
</script>
</body>
</html>
"""
    html_out = html_template.replace("__PAYLOAD__", json.dumps(payload))
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html_out)
    print(f"Generated interactive HTML5 FEM viewer: {out_html}")


if __name__ == "__main__":
    render_fem_video()
    build_interactive_html()
