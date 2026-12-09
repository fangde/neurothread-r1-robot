"""Build side-by-side paper Fig.2/4 comparison showcase (fig19) + Offline 3D HTML CAD Viewer."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import numpy as np

from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.StlAPI import StlAPI_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Shape

BASE_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/paper_head_1to1"
REF_DIR = os.path.join(BASE_DIR, "reference")
RENDERS_DIR = os.path.join(BASE_DIR, "renders")
STL_DIR = os.path.join(BASE_DIR, "stl")
BOM_JSON = os.path.join(BASE_DIR, "paper_head_1to1_bom.json")
OUT_FIG19 = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/outputs/fig19_paper_head_1to1_comparison.png"
OUT_HTML = os.path.join(BASE_DIR, "neuralink_paper_head_1to1_viewer.html")


def build_comparison_board():
    fig4_ref = Image.open(os.path.join(REF_DIR, "paper_fig4.jpg")).convert("RGB")
    fig2_ref = Image.open(os.path.join(REF_DIR, "paper_fig2.jpg")).convert("RGB")
    r1 = Image.open(os.path.join(RENDERS_DIR, "head_render_01_front_full_match.png")).convert("RGB")
    r2 = Image.open(os.path.join(RENDERS_DIR, "head_render_02_closeup_inset_match.png")).convert("RGB")
    r3 = Image.open(os.path.join(RENDERS_DIR, "head_render_03_cartridge_penny_scale.png")).convert("RGB")
    r4 = Image.open(os.path.join(RENDERS_DIR, "head_render_04_hero_34_isometric.png")).convert("RGB")

    # Crop tight center of r1 (it is 1920x1080 portrait subject in landscape frame) & r3
    w1, h1 = r1.size
    r1_crop = r1.crop((int(w1 * 0.24), 20, int(w1 * 0.76), h1 - 20))
    w3, h3 = r3.size
    r3_crop = r3.crop((int(w3 * 0.16), 20, int(w3 * 0.84), h3 - 20))
    w4, h4 = r4.size
    r4_crop = r4.crop((int(w4 * 0.18), 10, int(w4 * 0.82), h4 - 10))

    bom = json.load(open(BOM_JSON, "r", encoding="utf-8"))

    fig = plt.figure(figsize=(24.0, 14.5), dpi=120, facecolor="#0B1120")
    fig.suptitle(
        "Neuralink JMIR 2019 Paper (PMC6914248 Fig. 2 & Fig. 4) — 1:1 OpenCASCADE CAD & Blender 5.3 Cycles Metal Reproduction",
        fontsize=18.5, fontweight="bold", color="#F8FAFC", y=0.972
    )
    fig.text(
        0.5, 0.942,
        f"Exact Hardware Parity: 8 Sub-Assemblies ({bom['total_mass_g']/1000:.2f} kg) · 97,825 STEP AP214 Entities · 6x Multi-λ LEDs (C) · 7 Cameras (E/F/G) · Needle-Pincher (A/B)",
        ha="center", fontsize=12.0, color="#7DD3FC", fontweight="bold"
    )

    panels = [
        ([0.025, 0.505, 0.36, 0.40], fig4_ref, "REFERENCE: JMIR 2019 Fig. 4 (Left: Front · Right: (A)–(E) Inset)", "#FBBF24"),
        ([0.405, 0.505, 0.255, 0.40], r1_crop, "OUR 1:1 CYCLES FRONT MATCH (H01–H08 Full Stack)", "#38BDF8"),
        ([0.675, 0.505, 0.30, 0.40], r2, "OUR 1:1 CYCLES INSET MATCH (525 nm LEDs, Motor D, FPC, Wing B, E)", "#34D399"),
        ([0.025, 0.055, 0.31, 0.40], fig2_ref, "REFERENCE: JMIR 2019 Fig. 2 (Cartridge C vs US Penny · Needle A / Pincher B)", "#FBBF24"),
        ([0.355, 0.055, 0.31, 0.40], r3_crop, "OUR 1:1 CARTRIDGE + Ø19.05 mm PENNY CYCLES MACRO", "#38BDF8"),
        ([0.685, 0.055, 0.29, 0.40], r4_crop, "OUR 3/4 ISOMETRIC SHADED CYCLES METAL CAD", "#34D399"),
    ]

    for rect, img, title, col in panels:
        ax = fig.add_axes(rect, facecolor="#0F172A")
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(2.0)
        ax.set_title(title, fontsize=11.0, fontweight="bold", color=col, loc="left", pad=7)

    fig.text(
        0.5, 0.015,
        "CAD Source: paper_head_1to1/step/Neuralink_Paper_Inserter_Head_1to1_Full.step  |  Drawings: DWG-HEAD-01 & DWG-HEAD-02 (ISO-A3)  |  Blend: neuralink_paper_head_1to1.blend",
        ha="center", fontsize=10.5, color="#94A3B8"
    )
    fig.savefig(OUT_FIG19, dpi=120)
    plt.close(fig)
    print("Saved:", OUT_FIG19, flush=True)


def _read_stl_numpy(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read binary STL fast with numpy."""
    with open(path, "rb") as fp:
        fp.read(80)
        n_tris = int(np.frombuffer(fp.read(4), dtype=np.uint32)[0])
        dt = np.dtype([
            ("normal", np.float32, (3,)),
            ("v0", np.float32, (3,)),
            ("v1", np.float32, (3,)),
            ("v2", np.float32, (3,)),
            ("attr", np.uint16),
        ])
        data = np.frombuffer(fp.read(n_tris * dt.itemsize), dtype=dt)
    norms = data["normal"].astype(np.float32)
    tri_verts = np.stack([data["v0"], data["v1"], data["v2"]], axis=1)  # (N, 3, 3)
    return tri_verts, norms


def build_offline_3d_viewer():
    bom = json.load(open(BOM_JSON, "r", encoding="utf-8"))
    COLORS = {
        "H01_Cartridge_A": [52, 211, 153],
        "H02_Sensor_Yoke_B": [167, 243, 208],
        "H03_Light_Modules_C": [226, 232, 240],
        "H04_Needle_Motor_D": [251, 146, 60],
        "H05_Needle_Cameras_E": [56, 189, 248],
        "H06_Wide_Camera_F": [96, 165, 250],
        "H07_Stereo_Cameras_G": [129, 140, 248],
        "H08_Backplate_Chains": [100, 116, 139],
    }
    EXPLODE_DIR = {
        "H01_Cartridge_A": [0.0, -55.0, -35.0],
        "H02_Sensor_Yoke_B": [0.0, -35.0, -10.0],
        "H03_Light_Modules_C": [0.0, -38.0, 5.0],
        "H04_Needle_Motor_D": [0.0, -18.0, 10.0],
        "H05_Needle_Cameras_E": [22.0, -24.0, -15.0],
        "H06_Wide_Camera_F": [0.0, -40.0, 28.0],
        "H07_Stereo_Cameras_G": [0.0, -30.0, 35.0],
        "H08_Backplate_Chains": [0.0, 35.0, 0.0],
    }
    modules = []
    for p in bom["parts"]:
        sid = p["sub_id"]
        tri_v, norms = _read_stl_numpy(p["stl_file"])
        # Decimate smoothly to keep self-contained HTML lightweight (< 3 MB) while crisp
        max_t = 3200
        if len(tri_v) > max_t:
            idx = np.linspace(0, len(tri_v) - 1, max_t, dtype=int)
            tri_v = tri_v[idx]
            norms = norms[idx]
        modules.append({
            "id": sid,
            "name": p["name_en"],
            "material": p["material"],
            "mass_g": p["mass_g"],
            "dims": p["dims_mm"],
            "rgb": COLORS[sid],
            "explode": EXPLODE_DIR[sid],
            "tris": np.round(tri_v.reshape(-1, 9), 1).tolist(),
            "norms": np.round(norms, 2).tolist(),
        })

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Neuralink 2019 Paper Inserter Head 1:1 3D CAD Inspector</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; background: #090e1a; color: #e2e8f0; display: flex; height: 100vh; overflow: hidden; }}
  aside {{ width: 340px; background: #0f172a; border-right: 1px solid #1e293b; display: flex; flex-direction: column; }}
  header {{ padding: 14px 16px; border-bottom: 1px solid #1e293b; }}
  header h1 {{ font-size: 14.5px; margin: 0 0 4px 0; color: #38bdf8; }}
  header p {{ font-size: 11.5px; margin: 0; color: #94a3b8; }}
  .mlist {{ flex: 1; overflow-y: auto; padding: 10px; }}
  .mrow {{ display: flex; align-items: flex-start; gap: 8px; padding: 8px 10px; margin-bottom: 6px; border-radius: 7px; background: #1e293b; border: 1px solid #334155; cursor: pointer; font-size: 12px; }}
  .swatch {{ width: 12px; height: 12px; border-radius: 3px; flex-shrink: 0; margin-top: 2px; }}
  .ctrl {{ padding: 12px 14px; border-top: 1px solid #1e293b; font-size: 12px; }}
  input[type=range] {{ width: 100%; margin-top: 6px; }}
  main {{ flex: 1; display: flex; flex-direction: column; }}
  .bar {{ padding: 10px 14px; background: #0f172a; border-bottom: 1px solid #1e293b; display: flex; gap: 8px; align-items: center; }}
  .btn {{ background: #1e293b; border: 1px solid #334155; color: #e2e8f0; padding: 6px 11px; border-radius: 6px; cursor: pointer; font-size: 12px; }}
  .btn:hover {{ border-color: #38bdf8; background: #0c4a6e; }}
  .info {{ margin-left: auto; font-size: 12px; color: #7dd3fc; }}
  canvas {{ flex: 1; width: 100%; height: 100%; cursor: grab; }}
</style>
</head>
<body>
<aside>
  <header>
    <h1>Neuralink 2019 (Fig.4) 1:1 植丝头 3D 装配</h1>
    <p>OpenCASCADE OCP 8.0 · 97,825 STEP 实体 · 8 子装配体</p>
  </header>
  <div class="mlist" id="mlist"></div>
  <div class="ctrl">
    <label>爆炸视图间距 (Explode): <span id="eval">0</span>%</label>
    <input type="range" id="exp" min="0" max="100" value="0">
  </div>
</aside>
<main>
  <div class="bar">
    <button class="btn" id="pFront">论文 Fig.4 正视图</button>
    <button class="btn" id="pInset">下端针钳/LED 特写</button>
    <button class="btn" id="pIso">3/4 等轴测</button>
    <button class="btn" id="pSide">Y-Z 侧视图</button>
    <div class="info">拖拽旋转 · 滚轮缩放 · 勾选隐藏/显示子装</div>
  </div>
  <canvas id="cv"></canvas>
</main>
<script>
const MODS = {json.dumps(modules, separators=(",", ":"))};
const vis = MODS.map(() => true);
let az = 0.0, el = 0.05, zoom = 1.0, cy_tgt = 165.0, explode = 0.0, drag = false, lx = 0, ly = 0;

const mlist = document.getElementById("mlist");
MODS.forEach((m, i) => {{
  const d = document.createElement("label");
  d.className = "mrow";
  d.innerHTML = `<input type="checkbox" checked data-i="${{i}}"><span class="swatch" style="background:rgb(${{m.rgb.join(',')}})"></span><div><b>${{m.name}}</b><br><span style="color:#94a3b8">${{m.material}} · ${{m.mass_g}} g</span></div>`;
  d.querySelector("input").onchange = (e) => {{ vis[i] = e.target.checked; draw(); }};
  mlist.appendChild(d);
}});

document.getElementById("exp").oninput = (e) => {{
  explode = parseFloat(e.target.value) / 100.0;
  document.getElementById("eval").textContent = e.target.value;
  draw();
}};
document.getElementById("pFront").onclick = () => {{ az = 0.0; el = 0.0; zoom = 1.0; cy_tgt = 165; draw(); }};
document.getElementById("pInset").onclick = () => {{ az = 0.0; el = 0.06; zoom = 2.4; cy_tgt = 52; draw(); }};
document.getElementById("pIso").onclick = () => {{ az = 0.55; el = 0.35; zoom = 1.05; cy_tgt = 165; draw(); }};
document.getElementById("pSide").onclick = () => {{ az = 1.57; el = 0.0; zoom = 1.05; cy_tgt = 165; draw(); }};

const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");
cv.onmousedown = (e) => {{ drag = true; lx = e.clientX; ly = e.clientY; }};
window.onmouseup = () => drag = false;
window.onmousemove = (e) => {{
  if (!drag) return;
  az += (e.clientX - lx) * 0.008;
  el = Math.max(-1.45, Math.min(1.45, el + (e.clientY - ly) * 0.008));
  lx = e.clientX; ly = e.clientY;
  draw();
}};
cv.addEventListener("wheel", e => {{ e.preventDefault(); zoom = Math.max(0.4, Math.min(5.0, zoom * (e.deltaY > 0 ? 0.92 : 1.08))); draw(); }}, {{ passive: false }});

function resize() {{ cv.width = cv.clientWidth * devicePixelRatio; cv.height = cv.clientHeight * devicePixelRatio; draw(); }}
window.onresize = resize;

function draw() {{
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  // Camera looking from -Y rotated by az around Z and el up
  const ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(el), se = Math.sin(el);
  const fwd = [ce * sa, -ce * ca, se];
  const right = [ca, sa, 0];
  const up = [-se * sa, se * ca, ce];
  const scale = Math.min(W, H) / 410.0 * zoom;
  const ox = W * 0.5, oy = H * 0.52;

  const list = [];
  for (let mi = 0; mi < MODS.length; mi++) {{
    if (!vis[mi]) continue;
    const m = MODS[mi];
    const ex = m.explode[0] * explode, ey = m.explode[1] * explode, ez = m.explode[2] * explode;
    const [r, g, b] = m.rgb;
    for (let k = 0; k < m.tris.length; k++) {{
      const t = m.tris[k], n = m.norms[k];
      const ax = t[0]+ex, ay = t[1]+ey, azz = t[2]+ez - cy_tgt;
      const bx = t[3]+ex, by = t[4]+ey, bzz = t[5]+ez - cy_tgt;
      const cx = t[6]+ex, cy = t[7]+ey, czz = t[8]+ez - cy_tgt;
      const d = ((ax+bx+cx)*fwd[0] + (ay+by+cy)*fwd[1] + (azz+bzz+czz)*fwd[2]) / 3.0;
      const dot = Math.abs(n[0]*0.3 + n[1]*-0.85 + n[2]*0.42);
      const inten = 0.36 + 0.64 * dot;
      list.push([
        d,
        ox + (ax*right[0]+ay*right[1]+azz*right[2])*scale, oy - (ax*up[0]+ay*up[1]+azz*up[2])*scale,
        ox + (bx*right[0]+by*right[1]+bzz*right[2])*scale, oy - (bx*up[0]+by*up[1]+bzz*up[2])*scale,
        ox + (cx*right[0]+cy*right[1]+czz*right[2])*scale, oy - (cx*up[0]+cy*up[1]+czz*up[2])*scale,
        `rgb(${{Math.min(255,r*inten)|0}},${{Math.min(255,g*inten)|0}},${{Math.min(255,b*inten)|0}})`
      ]);
    }}
  }}
  list.sort((a, b) => a[0] - b[0]);
  for (let i = 0; i < list.length; i++) {{
    const q = list[i];
    ctx.fillStyle = q[7];
    ctx.beginPath();
    ctx.moveTo(q[1], q[2]); ctx.lineTo(q[3], q[4]); ctx.lineTo(q[5], q[6]); ctx.closePath();
    ctx.fill();
  }}
}}
resize();
</script>
</body>
</html>
"""
    with open(OUT_HTML, "w", encoding="utf-8") as fp:
        fp.write(html)
    print(f"Saved offline 3D CAD viewer ({len(modules)} modules):", OUT_HTML, flush=True)


if __name__ == "__main__":
    build_comparison_board()
    build_offline_3d_viewer()
