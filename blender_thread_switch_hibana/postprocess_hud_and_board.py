"""Post-process raw Blender 5.2 Cycles video rendered on `hibana` into:
  1. Stage-annotated Chinese HUD H.264 MP4 (`thread_switching_cycles_hibana.mp4`)
  2. 6-Keyframe Showcase Board (`../outputs/fig28_blender_thread_switching_hibana.png`)
"""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORK_DIR = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/blender_thread_switch_hibana"
RAW_MP4 = os.path.join(WORK_DIR, "thread_switching_raw_hibana.mp4")
OUT_MP4 = os.path.join(WORK_DIR, "thread_switching_cycles_hibana.mp4")
FIG28_OUT = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot/outputs/fig28_blender_thread_switching_hibana.png"
FFMPEG = "/Users/fangdeliu/miniconda3/bin/ffmpeg"
FONT_CN = "/System/Library/Fonts/STHeiti Medium.ttc"


def stage_info(fi: int, n_total: int) -> Tuple[str, str, int, float, float]:
    """Return (stage_title, sub_detail, cur_thread, j6_mm, j7_mm)."""
    if n_total <= 150:
        cyc = 66
    elif n_total <= 172:
        cyc = 78
    else:
        cyc = 90

    if fi < 2 * cyc:
        k = fi // cyc
        tau = (fi % cyc) / float(cyc)
        t_idx = k + 1
        if tau < 0.16:
            return (f"Stage {1 if k==0 else 5}/6: {'对准 T1 取丝槽' if k==0 else '自动换丝 -> 索引至 T2 丝槽'}",
                    f"J1/J2 宏级定位至 Parylene-C 载带槽位 #{t_idx} (405 nm 紫光)", t_idx, 0.0, 1.05)
        elif tau < 0.30:
            return (f"Stage {2 if k==0 else 5}/6: 针尖穿环过丝 (#{t_idx})",
                    f"J6 W-25Re 斜面微针下行穿过空心聚酰亚胺丝环，缺口勾住环前缘", t_idx, 0.77, 0.90)
        elif tau < 0.42:
            return (f"Stage {2 if k==0 else 5}/6: L型钩压合锁丝 (#{t_idx})",
                    f"J7 90° L型钨勾压电闭合并将柔性丝环从载体剥离", t_idx, 0.77, 0.00)
        elif tau < 0.54:
            return (f"Stage {3 if k==0 else 5}/6: 携丝剥离离带 (#{t_idx})",
                    f"微针-L钩同步上抬，将柔性聚酰亚胺丝剥离 Parylene-C 基底膜", t_idx, 0.15, 0.15)
        elif tau < 0.68:
            return (f"Stage {3 if k==0 else 6}/6: 跨血管无损移载 (#{t_idx})",
                    f"525 nm 绿光避开软脑膜动脉分支，悬链携带柔性丝至无血管安全靶点", t_idx, 0.0, 0.0)
        elif tau < 0.90:
            return (f"Stage {4 if k==0 else 6}/6: 深刺 3.5 mm 植丝与脱钩 (#{t_idx})",
                    f"J7 止步脑表面上方 · J6 音圈深刺 3.5 mm 后高速脱钩抽回留丝", t_idx, 3.50, 1.05)
        else:
            return (f"Stage {4 if k==0 else 6}/6: 植入完成 #{t_idx} · 准备{'换丝' if k==0 else '总览'}",
                    f"电极丝 #{t_idx} 已锚定于半透明脑皮层 3.5 mm 深度", t_idx, 0.0, 1.05)
    else:
        return ("Stage 6/6: 双丝自动换丝与 3.5 mm 植入全部完成 (T3 待命)",
                "无标记纯视觉闭环 | T1 & T2 柔性丝锚定脑内，T3 位于载带等待下一次换丝", 2, 0.0, 1.05)


def main() -> None:
    tmp_dec = "/tmp/hibana_raw_dec"
    tmp_hud = "/tmp/hibana_hud_frames"
    shutil.rmtree(tmp_dec, ignore_errors=True)
    shutil.rmtree(tmp_hud, ignore_errors=True)
    os.makedirs(tmp_dec, exist_ok=True)
    os.makedirs(tmp_hud, exist_ok=True)

    subprocess.run([FFMPEG, "-y", "-i", RAW_MP4, os.path.join(tmp_dec, "raw_%04d.png")],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    files = sorted(f for f in os.listdir(tmp_dec) if f.endswith(".png"))
    n_total = len(files)
    assert n_total > 10, f"No frames decoded from {RAW_MP4}"

    font_hdr = ImageFont.truetype(FONT_CN, 24)
    font_sub = ImageFont.truetype(FONT_CN, 16)
    font_tag = ImageFont.truetype(FONT_CN, 14)

    keyframes = {}
    pick_indices = [
        int(0.11 * n_total),
        int(0.20 * n_total),
        int(0.38 * n_total),
        int(0.56 * n_total),
        int(0.74 * n_total),
        int(0.95 * n_total),
    ]
    pick_set = set(pick_indices)

    for idx, fn in enumerate(files):
        im = Image.open(os.path.join(tmp_dec, fn)).convert("RGB")
        w, h = im.size
        if (w, h) != (1280, 720):
            im = im.resize((1280, 720), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(im)

        st_title, st_sub, cur_t, j6_mm, j7_mm = stage_info(idx, n_total)
        # Top dark HUD strip
        draw.rectangle([0, 0, 1280, 62], fill=(12, 16, 24))
        draw.text((20, 8), f"NeuroThread-R1 100× 微针-L钩换丝与植入仿真 | {st_title}",
                  fill=(242, 247, 252), font=font_hdr)
        draw.text((20, 38), st_sub, fill=(125, 211, 252), font=font_sub)

        # Bottom timeline & hardware telemetry bar
        draw.rectangle([0, 682, 1280, 720], fill=(12, 16, 24))
        prog_w = int(380 * (idx + 1) / n_total)
        draw.rectangle([20, 696, 400, 708], fill=(30, 41, 59), outline=(71, 85, 105), width=1)
        draw.rectangle([20, 696, 20 + prog_w, 708], fill=(56, 189, 248))
        draw.text((420, 692),
                  f"帧 {idx+1:03d}/{n_total} ({idx/24.0:.2f}s) | 当前丝 #{cur_t} | J6下扎={j6_mm:.2f}mm | J7 L钩间隙={j7_mm:.2f}mm | Rendered on hibana (Blender 5.2 Cycles)",
                  fill=(203, 213, 225), font=font_tag)

        out_f = os.path.join(tmp_hud, f"hud_{idx:04d}.png")
        im.save(out_f)
        if idx in pick_set:
            keyframes[idx] = (im.copy(), st_title)

    subprocess.run([
        FFMPEG, "-y", "-framerate", "24",
        "-i", os.path.join(tmp_hud, "hud_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart",
        OUT_MP4,
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Compose 3x2 6-panel fig28 showcase board
    tw, th = 1920, 960
    pw, ph = 620, 349
    board = Image.new("RGB", (tw, th), (13, 18, 26))
    bdraw = ImageDraw.Draw(board)
    f_bt = ImageFont.truetype(FONT_CN, 32)
    f_bs = ImageFont.truetype(FONT_CN, 19)
    f_bc = ImageFont.truetype(FONT_CN, 18)
    bdraw.text((24, 16), "NeuroThread-R1 100× 换丝全流程 Blender 5.2 Cycles 光追仿真序列 (hibana 远程渲染)", fill=(248, 250, 252), font=f_bt)
    bdraw.text((24, 56), "Parylene-C 透明载带取丝 -> 空心丝环穿环过丝 -> 90° L钩夹丝剥离 -> 跨血管携丝 -> 半透明脑皮层 3.5 mm 深刺植丝 -> 自动换丝 T2",
               fill=(125, 211, 252), font=f_bs)

    coords = [
        (20, 102), (650, 102), (1280, 102),
        (20, 510), (650, 510), (1280, 510),
    ]
    for i, kidx in enumerate(pick_indices):
        kim, ktitle = keyframes[kidx]
        x0, y0 = coords[i]
        board.paste(kim.resize((pw, ph), Image.Resampling.LANCZOS), (x0, y0))
        bdraw.text((x0 + 4, y0 + ph + 8), ktitle, fill=(226, 232, 240), font=f_bc)

    board.save(FIG28_OUT, quality=95)
    shutil.rmtree(tmp_dec, ignore_errors=True)
    shutil.rmtree(tmp_hud, ignore_errors=True)
    print(f"[OK] Saved {OUT_MP4} & {FIG28_OUT}")


if __name__ == "__main__":
    main()
