"""Markerless Stereo Cortical Deformation Recognition & 3D Scene-Flow Pipeline
using Calibrated MicroDepth Stereo Pair (G_L / G_R, B = 31.51 mm, fx = 4088.89 px @ 1280).

Outputs:
  - vision_guided_7cam_sim/stereo_deformation_metrics.json
  - outputs/fig30_stereo_cortical_deformation_recognition.png
  - vision_guided_7cam_sim/stereo_deformation_tracking_sim.mp4
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.font_manager import FontProperties
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter

ROOT = "/Volumes/KIOXIA/neuralSurrgicalRobot/neurothread_r1_robot"
OUT_DIR = os.path.join(ROOT, "vision_guided_7cam_sim")
MD_DIR = os.path.join(OUT_DIR, "microdepth_sample")
METRICS_OUT = os.path.join(OUT_DIR, "stereo_deformation_metrics.json")
FIG30_OUT = os.path.join(ROOT, "outputs", "fig30_stereo_cortical_deformation_recognition.png")
MP4_OUT = os.path.join(OUT_DIR, "stereo_deformation_tracking_sim.mp4")
FFMPEG = "/Users/fangdeliu/miniconda3/bin/ffmpeg"
FONT_CN = "/System/Library/Fonts/STHeiti Medium.ttc"


def enhance_green_vessel_channel(bgr: np.ndarray) -> np.ndarray:
    """Extract 525 nm green channel + CLAHE to boost pial vessel contrast without markers."""
    g = bgr[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return clahe.apply(g)


def invert_forward_flow_to_pull_map(
    du_fwd: np.ndarray, dv_fwd: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert forward displacement field (x_t = x_0 + du(x_0)) into exact backward
    cv2.remap sampling coordinates (x_0 = x_t - du(x_0)) via 4 fixed-point iterations.
    """
    h, w = du_fwd.shape
    xg, yg = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    src_x = xg.copy()
    src_y = yg.copy()
    for _ in range(4):
        sx = np.clip(src_x, 0.0, w - 1.001)
        sy = np.clip(src_y, 0.0, h - 1.001)
        u_s = cv2.remap(du_fwd.astype(np.float32), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        v_s = cv2.remap(dv_fwd.astype(np.float32), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        src_x = xg - u_s
        src_y = yg - v_s
    return np.clip(src_x, 0.0, w - 1.0), np.clip(src_y, 0.0, h - 1.0)


def fill_right_flow_from_left(
    u_l: np.ndarray,
    v_l: np.ndarray,
    d0: np.ndarray,
    du_r_on_l: np.ndarray,
    dv_r_on_l: np.ndarray,
    valid_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project (du_R, dv_R) from valid Left ROI pixels to Right image grid u_R = u_L - d0
    so I_R(t) receives the exact physical 3D deformation of I_L(t).
    """
    h, w = d0.shape
    vy, vx = np.where(valid_mask)
    ur_f = vx.astype(np.float64) - d0[vy, vx]
    keep = (ur_f >= 1.0) & (ur_f <= w - 2.0)
    vy = vy[keep]
    vx = vx[keep]
    ur_i = np.round(ur_f[keep]).astype(np.int32)

    acc_u = np.zeros((h, w), dtype=np.float64)
    acc_v = np.zeros((h, w), dtype=np.float64)
    cnt = np.zeros((h, w), dtype=np.float64)
    np.add.at(acc_u, (vy, ur_i), du_r_on_l[vy, vx])
    np.add.at(acc_v, (vy, ur_i), dv_r_on_l[vy, vx])
    np.add.at(cnt, (vy, ur_i), 1.0)

    has = cnt > 0
    du_r = np.zeros((h, w), dtype=np.float64)
    dv_r = np.zeros((h, w), dtype=np.float64)
    du_r[has] = acc_u[has] / cnt[has]
    dv_r[has] = acc_v[has] / cnt[has]

    # Nearest-neighbor fill + smooth taper outside active region for clean cv2.remap boundaries
    _, nn_idx = distance_transform_edt(~has, return_indices=True)
    du_r_fill = du_r[nn_idx[0], nn_idx[1]]
    dv_r_fill = dv_r[nn_idx[0], nn_idx[1]]
    dist_px = distance_transform_edt(~has)
    taper = np.exp(-np.square(np.maximum(0.0, dist_px - 2.0)) / (2.0 * 14.0 * 14.0))
    return (
        gaussian_filter(du_r_fill * taper, sigma=1.2).astype(np.float32),
        gaussian_filter(dv_r_fill * taper, sigma=1.2).astype(np.float32),
    )


def compute_gt_3d_field(
    t_s: float,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    x_tgt_mm: float,
    y_tgt_mm: float,
    roi_taper: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Physically realistic non-rigid cortical 3D displacement field (in mm):
      1) Cardiac pulsation (1.2 Hz, ±0.150 mm)
      2) Respiratory wave (0.25 Hz, ±0.220 mm)
      3) CSF brain shift (low-order spatial drift up to +0.32 mm X, -0.18 mm Y, +0.25 mm Z)
      4) Localized Hertzian needle-tip indentation (t=2.0..3.6s, peak +0.340 mm Z depression)
         followed by pia mater puncture elastic snap-back at t_pia = 3.75 s.
    """
    tau = t_s / 6.0
    rx = x_mm - x_tgt_mm
    ry = y_mm - y_tgt_mm
    r2 = rx * rx + ry * ry
    r = np.sqrt(r2 + 1e-6)

    # 1+2. Cardiac + respiratory pulsation with gentle radial curvature across exposed cortex
    spatial_mod = np.exp(-r2 / (2.0 * 11.0 * 11.0))
    cardiac_z = 0.150 * math.sin(2.0 * math.pi * 1.2 * t_s)
    resp_z = 0.220 * math.sin(2.0 * math.pi * 0.25 * t_s)
    pulse_z = (cardiac_z + resp_z) * (0.85 + 0.15 * spatial_mod)

    # 3. Non-rigid CSF brain shift (gentle spatial gradient)
    shift_x = 0.320 * math.sin(0.5 * math.pi * tau) * (1.0 + 0.08 * (ry / 8.0))
    shift_y = -0.180 * (1.0 - math.cos(0.75 * math.pi * tau)) * (1.0 - 0.06 * (rx / 8.0))
    shift_z = 0.250 * (0.5 - 0.5 * math.cos(math.pi * tau)) * (1.0 + 0.05 * (rx / 8.0))

    # Lateral breathing swell (subtle divergence)
    radial_pull = 0.045 * (cardiac_z + resp_z)
    lat_exp_x = radial_pull * (rx / 8.0)
    lat_exp_y = radial_pull * (ry / 8.0)

    # 4. Localized needle-tip Hertzian dimpling + Pia puncture snap-back at t = 3.75 s
    sigma_d = 1.85  # mm
    if t_s < 1.8:
        dimple_amp = 0.0
    elif t_s < 3.60:
        # Smooth ramp up to 0.340 mm depression into cortex (+Z)
        s = (t_s - 1.8) / (3.60 - 1.8)
        dimple_amp = 0.340 * (0.5 - 0.5 * math.cos(math.pi * min(1.0, s)))
    elif t_s < 3.75:
        dimple_amp = 0.340
    else:
        # Rapid elastic rebound at t = 3.75 s (>75% release in 0.12 s), leaving small insertion drag
        dt_p = t_s - 3.75
        rebound = math.exp(-dt_p / 0.08)
        dimple_amp = 0.075 + (0.340 - 0.075) * rebound

    bowl = np.exp(-r2 / (2.0 * sigma_d * sigma_d))
    local_dz = dimple_amp * bowl
    # Inward surface contraction during indentation
    pull_r = -0.22 * dimple_amp * (r / (sigma_d * sigma_d)) * bowl
    local_dx = pull_r * (rx / np.maximum(r, 0.2))
    local_dy = pull_r * (ry / np.maximum(r, 0.2))

    dx_tot = (shift_x + lat_exp_x + local_dx) * roi_taper
    dy_tot = (shift_y + lat_exp_y + local_dy) * roi_taper
    dz_tot = (pulse_z + shift_z + local_dz) * roi_taper

    meta = {
        "global_z_tgt_um": float((pulse_z + shift_z)[0, 0] if np.ndim(pulse_z) > 0 else 0.0),
        "dimple_amp_um": float(dimple_amp * 1000.0),
    }
    return dx_tot, dy_tot, dz_tot, meta


class HarmonicKalman1D:
    """6-state Harmonic Kalman Filter tracking DC CSF shift + 0.25 Hz respiratory + 1.2 Hz cardiac."""

    def __init__(self, dt: float) -> None:
        self.dt = dt
        w1 = 2.0 * math.pi * 0.25
        w2 = 2.0 * math.pi * 1.20
        c1, s1 = math.cos(w1 * dt), math.sin(w1 * dt)
        c2, s2 = math.cos(w2 * dt), math.sin(w2 * dt)
        # States: [drift, drift_vel, r_c, r_s, c_c, c_s]
        self.F = np.array([
            [1.0, dt,  0.0, 0.0, 0.0, 0.0],
            [0.0, 0.995, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, c1, -s1, 0.0, 0.0],
            [0.0, 0.0, s1,  c1, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, c2, -s2],
            [0.0, 0.0, 0.0, 0.0, s2,  c2],
        ], dtype=np.float64)
        self.H = np.array([[1.0, 0.0, 1.0, 0.0, 1.0, 0.0]], dtype=np.float64)
        self.Q = np.diag([25.0, 2.5, 18.0, 18.0, 18.0, 18.0])
        self.R = np.array([[64.0]])
        self.x = np.zeros((6, 1), dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64) * 500.0

    def step(self, z_meas_um: float) -> Tuple[float, float]:
        # One-step ahead prediction BEFORE measurement -> true feedforward residual
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q
        z_pred = float((self.H @ x_pred)[0, 0])

        # Measurement update
        S = float((self.H @ P_pred @ self.H.T + self.R)[0, 0])
        K = (P_pred @ self.H.T) / S
        innov = z_meas_um - z_pred
        self.x = x_pred + K * innov
        self.P = (np.eye(6) - K @ self.H) @ P_pred
        z_filt = float((self.H @ self.x)[0, 0])
        return z_pred, z_filt


def main() -> None:
    with open(os.path.join(MD_DIR, "calibration.json"), "r", encoding="utf-8") as f:
        calib = json.load(f)

    l_bgr_0 = cv2.resize(cv2.imread(os.path.join(MD_DIR, "left_rgb.png")), (640, 480), interpolation=cv2.INTER_AREA)
    r_bgr_0 = cv2.resize(cv2.imread(os.path.join(MD_DIR, "right_rgb.png")), (640, 480), interpolation=cv2.INTER_AREA)
    z0_map = np.load(os.path.join(MD_DIR, "gt_depth_mm.npy")).astype(np.float64)  # (480, 640)
    cls_map = np.load(os.path.join(MD_DIR, "gt_class_id.npy"))

    fx = float(calib["fx_px_1280"]) * 0.5  # 2044.4445 px
    fy = fx
    B_mm = float(calib["baseline_mm"])     # 31.51 mm
    h, w = 480, 640
    cx, cy = w * 0.5, h * 0.5

    # Cortical ROI mask strictly inside craniotomy & visible in both L/R views
    brain_mask = (cls_map == 1) | (cls_map == 2) | (cls_map == 3)
    d0_map = np.where(z0_map > 10.0, (fx * B_mm) / z0_map, 0.0)
    xg, yg = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    stereo_overlap = (xg - d0_map) >= 12.0
    roi_mask = brain_mask & stereo_overlap & (z0_map > 120.0)
    # Interior evaluation core (eroded away from metal needle / bone occlusion boundary)
    eval_mask = cv2.erode(roi_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0

    # Enhance 525 nm green vessel channels at t=0
    g_l0 = enhance_green_vessel_channel(l_bgr_0)
    g_r0 = enhance_green_vessel_channel(r_bgr_0)

    # Texture gradient weight (aperture-problem confidence: high on pial vessels/capillaries, low on flat patches)
    gx_l = cv2.Sobel(g_l0, cv2.CV_64F, 1, 0, ksize=3)
    gy_l = cv2.Sobel(g_l0, cv2.CV_64F, 0, 1, ksize=3)
    grad_l2 = gx_l ** 2 + gy_l ** 2
    gx_r = cv2.Sobel(g_r0, cv2.CV_64F, 1, 0, ksize=3)
    gy_r = cv2.Sobel(g_r0, cv2.CV_64F, 0, 1, ksize=3)
    grad_r2_on_l = cv2.remap((gx_r ** 2 + gy_r ** 2).astype(np.float32),
                             np.clip(xg - d0_map, 0.0, w - 1.001).astype(np.float32),
                             yg.astype(np.float32), cv2.INTER_LINEAR).astype(np.float64)
    # Require horizontal stereo texture on BOTH Left and Right cameras (epipolar baseline along X)
    stereo_tex_conf = np.sqrt(np.maximum(gx_l ** 2, 1.0) * np.maximum(
        cv2.remap((gx_r ** 2).astype(np.float32),
                  np.clip(xg - d0_map, 0.0, w - 1.001).astype(np.float32),
                  yg.astype(np.float32), cv2.INTER_LINEAR).astype(np.float64), 1.0))

    # Target point near center of unobstructed cortical window (pick well-textured capillary/vessel vicinity)
    ys_e, xs_e = np.where(eval_mask)
    u_tgt = int(np.median(xs_e))
    v_tgt = int(np.median(ys_e))
    z_tgt0 = float(z0_map[v_tgt, u_tgt])
    x_mm_grid = ((xg - cx) / fx) * z0_map
    y_mm_grid = ((yg - cy) / fy) * z0_map
    x_tgt_mm = float(x_mm_grid[v_tgt, u_tgt])
    y_tgt_mm = float(y_mm_grid[v_tgt, u_tgt])

    dist_out = distance_transform_edt(~roi_mask)
    roi_taper = np.exp(-np.square(np.maximum(0.0, dist_out - 2.0)) / (2.0 * 16.0 * 16.0))

    # Precompute isolated cortical grayscale background mask (suppress stationary skull/needle edges outside ROI)
    # and DIS Optical Flow solver (fine 8x8 patch resolves localized needle dimple cleanly)
    dis_l = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis_l.setPatchSize(8)
    dis_l.setPatchStride(2)
    dis_l.setGradientDescentIterations(32)
    dis_l.setVariationalRefinementIterations(8)
    dis_r = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis_r.setPatchSize(8)
    dis_r.setPatchStride(2)
    dis_r.setGradientDescentIterations(32)
    dis_r.setVariationalRefinementIterations(8)

    r_roi_mask = np.zeros((h, w), dtype=bool)
    vy_m, vx_m = np.where(roi_mask)
    ur_m = np.round(vx_m - d0_map[vy_m, vx_m]).astype(np.int32)
    km = (ur_m >= 0) & (ur_m < w)
    r_roi_mask[vy_m[km], ur_m[km]] = True
    r_roi_mask = binary_dilation(r_roi_mask, iterations=4)
    l_roi_dil = binary_dilation(roi_mask, iterations=4)

    def mask_isolate(gray: np.ndarray, m: np.ndarray) -> np.ndarray:
        med = int(np.median(gray[m])) if np.any(m) else 128
        return np.where(m, gray, med).astype(np.uint8)

    g_l0_iso = mask_isolate(g_l0, l_roi_dil)
    g_r0_iso = mask_isolate(g_r0, r_roi_mask)

    # Sparse KLT landmarks on cortical vessels (markerless)
    roi_u8 = (cv2.erode(roi_mask.astype(np.uint8), np.ones((11, 11), np.uint8)) * 255).astype(np.uint8)
    klt_pts0 = cv2.goodFeaturesToTrack(g_l0, maxCorners=64, qualityLevel=0.015, minDistance=9, mask=roi_u8)
    n_klt_init = int(len(klt_pts0)) if klt_pts0 is not None else 0

    # Baseline single-frame SGBM for comparison (sampled every 6 frames for runtime benchmarking)
    d_med = float(np.median(d0_map[eval_mask]))
    d_min = max(16, int(math.floor(d_med - 96)) // 16 * 16)
    sgbm = cv2.StereoSGBM_create(
        minDisparity=d_min, numDisparities=192, blockSize=7,
        P1=8 * 3 * 49, P2=32 * 3 * 49, disp12MaxDiff=2, uniquenessRatio=8,
        speckleWindowSize=120, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp0_sgbm = sgbm.compute(cv2.cvtColor(l_bgr_0, cv2.COLOR_BGR2GRAY), cv2.cvtColor(r_bgr_0, cv2.COLOR_BGR2GRAY)).astype(np.float64) / 16.0
    z0_sgbm = np.where(disp0_sgbm > d_min + 2.0, (fx * B_mm) / np.maximum(disp0_sgbm, 1.0), 0.0)

    # Decoupling masks around needle target
    r_tgt_mm = np.sqrt((x_mm_grid - x_tgt_mm) ** 2 + (y_mm_grid - y_tgt_mm) ** 2)
    outer_ring_mask = eval_mask & (r_tgt_mm > 3.6)
    inner_bowl_mask = eval_mask & (r_tgt_mm <= 1.2)
    # Build design matrix [1, dx_mm, dy_mm] for fast affine global fit
    oy, ox = np.where(outer_ring_mask)
    A_global = np.column_stack([np.ones(len(oy)), x_mm_grid[oy, ox] - x_tgt_mm, y_mm_grid[oy, ox] - y_tgt_mm])
    A_pinv = np.linalg.pinv(A_global)

    n_frames = 120
    fps = 20.0
    dt = 1.0 / fps
    rng = np.random.default_rng(42)
    kf = HarmonicKalman1D(dt)

    # Tracking logs
    t_arr, rmse_3d_list, rmse_dx_list, rmse_dy_list, rmse_dz_list = [], [], [], [], []
    sgbm_t_list, sgbm_dz_rmse_list = [], []
    gt_global_z_um, est_global_z_um, kf_pred_z_um = [], [], []
    gt_dimple_um, est_dimple_um = [], []
    klt_valid_counts, klt_fb_errs, runtime_ms_list = [], [], []
    snap_snapshots: Dict[int, Dict] = {}

    prev_l = g_l0.copy()
    prev_r = g_r0.copy()
    acc_flow_l = np.zeros((h, w, 2), dtype=np.float32)
    acc_flow_r = np.zeros((h, w, 2), dtype=np.float32)

    pia_detected_t = None
    pia_gt_t = 3.75

    # Precompute MP4 pipe
    os.makedirs(os.path.dirname(FIG30_OUT), exist_ok=True)
    cmd_ff = [
        FFMPEG, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", "1280x720",
        "-pix_fmt", "rgb24", "-r", str(int(fps)), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "medium", MP4_OUT,
    ]
    ff_proc = subprocess.Popen(cmd_ff, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    fig_v = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0B111B")
    canvas_v = FigureCanvasAgg(fig_v)
    fp_t = FontProperties(fname=FONT_CN, size=13)
    fp_h = FontProperties(fname=FONT_CN, size=10.5)
    fp_s = FontProperties(fname=FONT_CN, size=8.5)

    try:
        for k in range(n_frames):
            t_s = k * dt
            dx_gt, dy_gt, dz_gt, meta = compute_gt_3d_field(t_s, x_mm_grid, y_mm_grid, x_tgt_mm, y_tgt_mm, roi_taper)

            # Exact pinhole-stereo forward pixel displacement
            du_l_gt = fx * (dx_gt / z0_map) - ((xg - cx) / z0_map) * dz_gt
            dv_l_gt = fy * (dy_gt / z0_map) - ((yg - cy) / z0_map) * dz_gt
            dd_gt = -(fx * B_mm / (z0_map ** 2)) * dz_gt
            du_r_on_l_gt = du_l_gt - dd_gt

            du_r_gt, dv_r_gt = fill_right_flow_from_left(xg, yg, d0_map, du_r_on_l_gt, dv_l_gt, roi_mask)
            lx_map, ly_map = invert_forward_flow_to_pull_map(du_l_gt.astype(np.float32), dv_l_gt.astype(np.float32))
            rx_map, ry_map = invert_forward_flow_to_pull_map(du_r_gt, dv_r_gt)

            l_bgr_t = cv2.remap(l_bgr_0, lx_map, ly_map, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            r_bgr_t = cv2.remap(r_bgr_0, rx_map, ry_map, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            if k > 0:
                noise_l = rng.normal(0.0, 1.3, l_bgr_t.shape).astype(np.float32)
                noise_r = rng.normal(0.0, 1.3, r_bgr_t.shape).astype(np.float32)
                l_bgr_t = np.clip(l_bgr_t.astype(np.float32) + noise_l, 0, 255).astype(np.uint8)
                r_bgr_t = np.clip(r_bgr_t.astype(np.float32) + noise_r, 0, 255).astype(np.uint8)

            # ---- Markerless Stereo Deformation Recognition Pipeline ----
            t0_alg = time.perf_counter()
            g_lt = enhance_green_vessel_channel(l_bgr_t)
            g_rt = enhance_green_vessel_channel(r_bgr_t)
            g_lt_iso = mask_isolate(g_lt, l_roi_dil)
            g_rt_iso = mask_isolate(g_rt, r_roi_mask)

            if k == 0:
                flow_l_tot = np.zeros((h, w, 2), dtype=np.float32)
                flow_r_tot = np.zeros((h, w, 2), dtype=np.float32)
                klt_tracked = klt_pts0.reshape(-1, 2) if klt_pts0 is not None else np.zeros((0, 2))
                klt_fb_mean = 0.0
            else:
                # Fine-patch DIS Optical Flow with temporal warm-start against t=0 reference (zero drift)
                flow_l_tot = dis_l.calc(g_l0_iso, g_lt_iso, acc_flow_l.copy())
                flow_r_tot = dis_r.calc(g_r0_iso, g_rt_iso, acc_flow_r.copy())
                acc_flow_l = flow_l_tot.copy()
                acc_flow_r = flow_r_tot.copy()

                # Sparse KLT vessel bifurcation tracking with Forward-Backward check
                if klt_pts0 is not None:
                    p1, st1, _ = cv2.calcOpticalFlowPyrLK(g_l0, g_lt, klt_pts0, None, winSize=(21, 21), maxLevel=3)
                    p0_rec, st2, _ = cv2.calcOpticalFlowPyrLK(g_lt, g_l0, p1, None, winSize=(21, 21), maxLevel=3)
                    fb = np.linalg.norm(klt_pts0.reshape(-1, 2) - p0_rec.reshape(-1, 2), axis=1)
                    good_k = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.5)
                    klt_tracked = p1.reshape(-1, 2)[good_k]
                    klt_fb_mean = float(np.mean(fb[good_k])) if np.any(good_k) else 0.0
                else:
                    klt_tracked = np.zeros((0, 2))
                    klt_fb_mean = 0.0

            prev_l = g_lt
            prev_r = g_rt

            du_l_est = flow_l_tot[:, :, 0].astype(np.float64)
            dv_l_est = flow_l_tot[:, :, 1].astype(np.float64)

            # Sample Right flow at calibrated rectified right coordinates u_R = u_L - d0
            ur_sample = np.clip(xg - d0_map, 0.0, w - 1.001).astype(np.float32)
            vr_sample = yg.astype(np.float32)
            du_r_aligned = cv2.remap(flow_r_tot[:, :, 0], ur_sample, vr_sample, cv2.INTER_LINEAR).astype(np.float64)
            dv_r_aligned = cv2.remap(flow_r_tot[:, :, 1], ur_sample, vr_sample, cv2.INTER_LINEAR).astype(np.float64)

            # Epipolar consistency gating + texture-confidence normalized convolution
            # (mitigates aperture problem on featureless cortical parenchyma between pial vessels)
            epi_ok = eval_mask & (np.abs(dv_l_est - dv_r_aligned) < 0.45)
            dd_raw = du_l_est - du_r_aligned
            w_epi = np.where(epi_ok, np.clip(stereo_tex_conf, 0.25, 25.0), 0.0)
            w_den = np.maximum(gaussian_filter(w_epi, sigma=3.5), 1e-6)
            dd_reg = np.where(eval_mask, gaussian_filter(dd_raw * w_epi, sigma=3.5) / w_den, 0.0)

            w_lat = np.where(eval_mask, np.clip(np.sqrt(grad_l2), 0.5, 25.0), 0.0)
            w_lat_den = np.maximum(gaussian_filter(w_lat, sigma=2.2), 1e-6)
            du_reg = np.where(eval_mask, gaussian_filter(du_l_est * w_lat, sigma=2.2) / w_lat_den, 0.0)
            dv_reg = np.where(eval_mask, gaussian_filter(dv_l_est * w_lat, sigma=2.2) / w_lat_den, 0.0)

            dz_est_sm = -((z0_map ** 2) / (fx * B_mm)) * dd_reg
            dx_est_sm = (z0_map / fx) * du_reg + ((xg - cx) / fx) * dz_est_sm
            dy_est_sm = (z0_map / fy) * dv_reg + ((yg - cy) / fy) * dz_est_sm

            # Stage 3: Spatial-Modal Decoupling (outer ring affine plane -> global shift/pulsation)
            beta_z = A_pinv @ dz_est_sm[oy, ox]
            dz_global_plane = beta_z[0] + beta_z[1] * (x_mm_grid - x_tgt_mm) + beta_z[2] * (y_mm_grid - y_tgt_mm)
            dz_local_est = dz_est_sm - dz_global_plane

            # Global mean pulsation + CSF drift at target, and localized dimple amplitude (in um)
            g_z_est_um = float(beta_z[0] * 1000.0)
            # Peak local indentation over target zone
            loc_inner_um = float(np.percentile(dz_local_est[inner_bowl_mask], 90) * 1000.0)

            # Stage 4: Harmonic Kalman feedforward prediction
            z_kf_pred_um, _ = kf.step(g_z_est_um)

            alg_ms = (time.perf_counter() - t0_alg) * 1000.0
            runtime_ms_list.append(alg_ms)

            # Compute Ground Truth modal breakdown at target
            gt_global_at_tgt_um = float((dz_gt[v_tgt, u_tgt] * 1000.0) - meta["dimple_amp_um"])
            gt_dimple_um.append(meta["dimple_amp_um"])
            est_dimple_um.append(loc_inner_um)
            gt_global_z_um.append(gt_global_at_tgt_um)
            est_global_z_um.append(g_z_est_um)
            kf_pred_z_um.append(z_kf_pred_um)
            klt_valid_counts.append(int(len(klt_tracked)))
            klt_fb_errs.append(klt_fb_mean)

            # Detect Pia puncture snap-back event robustly (requires sustained >105 μm drop + rapid rebound rate)
            if pia_detected_t is None and len(est_dimple_um) >= 6:
                peak_so_far = float(max(est_dimple_um))
                cur_sm = float(np.mean(est_dimple_um[-2:]))
                prev_sm = float(np.mean(est_dimple_um[-6:-3]))
                dz_rate_um_s = (cur_sm - prev_sm) / (3.0 * dt)
                if peak_so_far > 200.0 and (peak_so_far - cur_sm) > 105.0 and dz_rate_um_s < -450.0:
                    pia_detected_t = t_s

            # Quantitative 3D RMSE over interior ROI
            valid_eval = epi_ok if np.sum(epi_ok) > 100 else eval_mask
            err_x_um = (dx_est_sm[valid_eval] - dx_gt[valid_eval]) * 1000.0
            err_y_um = (dy_est_sm[valid_eval] - dy_gt[valid_eval]) * 1000.0
            err_z_um = (dz_est_sm[valid_eval] - dz_gt[valid_eval]) * 1000.0
            rx_rmse = float(np.sqrt(np.mean(err_x_um ** 2)))
            ry_rmse = float(np.sqrt(np.mean(err_y_um ** 2)))
            rz_rmse = float(np.sqrt(np.mean(err_z_um ** 2)))
            r3_rmse = float(math.sqrt(rx_rmse ** 2 + ry_rmse ** 2 + rz_rmse ** 2))
            t_arr.append(t_s)
            rmse_dx_list.append(rx_rmse)
            rmse_dy_list.append(ry_rmse)
            rmse_dz_list.append(rz_rmse)
            rmse_3d_list.append(r3_rmse)

            # Single-frame SGBM baseline evaluation every 6 frames
            if k % 6 == 0:
                dt_sgbm = sgbm.compute(
                    cv2.cvtColor(l_bgr_t, cv2.COLOR_BGR2GRAY),
                    cv2.cvtColor(r_bgr_t, cv2.COLOR_BGR2GRAY),
                ).astype(np.float64) / 16.0
                zt_sgbm = np.where(dt_sgbm > d_min + 2.0, (fx * B_mm) / np.maximum(dt_sgbm, 1.0), 0.0)
                sgbm_valid = eval_mask & (z0_sgbm > 120.0) & (zt_sgbm > 120.0) & (np.abs(zt_sgbm - z0_sgbm) < 2.5)
                if np.sum(sgbm_valid) > 100:
                    dz_sgbm_um = (zt_sgbm[sgbm_valid] - z0_sgbm[sgbm_valid]) * 1000.0
                    err_sgbm_um = dz_sgbm_um - dz_gt[sgbm_valid] * 1000.0
                    # Trim extreme 1% matching blunders for fair baseline comparison
                    lo, hi = np.percentile(err_sgbm_um, [1, 99])
                    trimmed = err_sgbm_um[(err_sgbm_um >= lo) & (err_sgbm_um <= hi)]
                    sgbm_dz_rmse_list.append(float(np.sqrt(np.mean(trimmed ** 2))))
                else:
                    sgbm_dz_rmse_list.append(120.0)
                sgbm_t_list.append(t_s)

            # Save key snapshots for Fig30
            if k in (71, 76):  # t = 3.55 s (peak indentation), t = 3.80 s (post pia puncture)
                snap_snapshots[k] = {
                    "t_s": t_s,
                    "g_lt": g_lt.copy(),
                    "l_bgr": l_bgr_t.copy(),
                    "dx_est_um": dx_est_sm * 1000.0,
                    "dy_est_um": dy_est_sm * 1000.0,
                    "dz_est_um": dz_est_sm * 1000.0,
                    "dz_gt_um": dz_gt * 1000.0,
                    "dz_local_um": dz_local_est * 1000.0,
                    "klt": klt_tracked.copy(),
                }

            # ---- Render Video Frame (1280x720) ----
            fig_v.clear()
            fig_v.text(0.02, 0.955, f"NeuroThread-R1 双目大脑皮层非刚性变形识别与三维形变场跟踪  |  t = {t_s:4.2f} s  |  3D RMSE = {r3_rmse:5.1f} μm",
                       color="#F8FAFC", fontproperties=fp_t)
            pia_tag = "状态: 软脑膜穿破回弹已检出!" if pia_detected_t is not None else ("状态: 针尖 Hertzian 压陷加载中" if meta["dimple_amp_um"] > 60.0 else "状态: 心跳 1.2Hz + 呼吸 0.25Hz + 脑移位跟踪")
            pia_col = "#F59E0B" if pia_detected_t is not None else "#34D399"
            fig_v.text(0.72, 0.955, pia_tag, color=pia_col, fontproperties=fp_h)

            # Crop view centered around craniotomy [u: 375..635, v: 130..375]
            u0, u1, v0, v1 = 375, 635, 130, 375
            ax1 = fig_v.add_axes([0.03, 0.49, 0.45, 0.42], facecolor="#0F172A")
            ax1.imshow(g_lt[v0:v1, u0:u1], cmap="gray")
            if len(klt_tracked) > 0:
                ax1.scatter(klt_tracked[:, 0] - u0, klt_tracked[:, 1] - v0, s=14, c="#10B981", marker="+", linewidths=1.1)
            # Sparse flow arrows inside eval_mask
            step_q = 14
            qy, qx = np.mgrid[v0 + 8:v1 - 8:step_q, u0 + 8:u1 - 8:step_q]
            qm = eval_mask[qy, qx]
            ax1.quiver(qx[qm] - u0, qy[qm] - v0, du_l_est[qy, qx][qm] * 5.0, dv_l_est[qy, qx][qm] * 5.0,
                       color="#38BDF8", angles="xy", scale_units="xy", scale=1.0, width=0.004)
            ax1.plot(u_tgt - u0, v_tgt - v0, "o", ms=7, mec="#F43F5E", mfc="none", mew=1.8)
            ax1.set_title("1. G_L 525 nm 绿通道血管增强 + KLT 特征点与光流矢量", color="#E2E8F0", fontproperties=fp_h)
            ax1.axis("off")

            ax2 = fig_v.add_axes([0.52, 0.49, 0.45, 0.42], facecolor="#0F172A")
            dz_show = np.where(eval_mask, dz_est_sm * 1000.0, np.nan)[v0:v1, u0:u1]
            ax2.imshow(cv2.cvtColor(l_bgr_t[v0:v1, u0:u1], cv2.COLOR_BGR2RGB), alpha=0.55)
            im2 = ax2.imshow(dz_show, cmap="turbo", vmin=-300, vmax=850, alpha=0.75)
            ax2.plot(u_tgt - u0, v_tgt - v0, "+", ms=10, c="#FFFFFF", mew=1.8)
            ax2.set_title(f"2. 重建三维 ΔZ 形变热图 (全局 {g_z_est_um:+.0f} μm | 局部压陷 {loc_inner_um:+.0f} μm)", color="#E2E8F0", fontproperties=fp_h)
            ax2.axis("off")

            ax3 = fig_v.add_axes([0.06, 0.08, 0.42, 0.34], facecolor="#101826")
            row_dz_gt = dz_gt[v_tgt, u0:u1] * 1000.0
            row_dz_est = np.where(eval_mask[v_tgt, u0:u1], dz_est_sm[v_tgt, u0:u1] * 1000.0, np.nan)
            ux_mm = (np.arange(u0, u1) - u_tgt) * (z_tgt0 / fx)
            ax3.plot(ux_mm, row_dz_gt, color="#F8FAFC", lw=2.0, label="真值 ΔZ(x)")
            ax3.plot(ux_mm, row_dz_est, color="#38BDF8", ls="--", lw=1.8, label="双目流重建 ΔZ(x)")
            ax3.set_xlim(ux_mm.min(), ux_mm.max())
            ax3.set_ylim(-380, 920)
            ax3.set_xlabel("沿靶点水平剖面 X (mm)", color="#CBD5E1", fontproperties=fp_s)
            ax3.set_ylabel("Z 向位移 (μm)", color="#CBD5E1", fontproperties=fp_s)
            ax3.tick_params(colors="#94A3B8", labelsize=7.5)
            ax3.grid(alpha=0.16, color="#475569")
            ax3.legend(loc="upper right", frameon=False, prop=fp_s, labelcolor="#E2E8F0")
            ax3.set_title("3. 穿刺针尖剖面皮层压陷与回弹曲线", color="#E2E8F0", fontproperties=fp_h)

            ax4 = fig_v.add_axes([0.55, 0.08, 0.42, 0.34], facecolor="#101826")
            ax4.plot(t_arr, gt_global_z_um, color="#64748B", lw=1.2, label="全局脑搏动+移位真值")
            ax4.plot(t_arr, est_global_z_um, color="#38BDF8", lw=1.6, label="模态解耦估计 ΔZ_global")
            ax4.plot(t_arr, gt_dimple_um, color="#F43F5E", lw=1.4, label="局部压陷真值 ΔZ_local")
            ax4.plot(t_arr, est_dimple_um, color="#10B981", ls="--", lw=1.6, label="双目识别局部压陷 ΔZ_local")
            if pia_detected_t is not None:
                ax4.axvline(pia_detected_t, color="#F59E0B", ls=":", lw=1.6, label=f"软脑膜穿破检出 ({pia_detected_t:.2f}s)")
            ax4.set_xlim(0.0, 6.0)
            ax4.set_ylim(-420, 620)
            ax4.set_xlabel("时间 (s)", color="#CBD5E1", fontproperties=fp_s)
            ax4.set_ylabel("位移模态 (μm)", color="#CBD5E1", fontproperties=fp_s)
            ax4.tick_params(colors="#94A3B8", labelsize=7.5)
            ax4.grid(alpha=0.16, color="#475569")
            ax4.legend(loc="upper left", ncol=2, frameon=False, prop=FontProperties(fname=FONT_CN, size=7.2), labelcolor="#E2E8F0")
            ax4.set_title("4. 全局呼吸心跳/脑移位 与 局部针尖压陷实时解耦轨迹", color="#E2E8F0", fontproperties=fp_h)

            canvas_v.draw()
            buf = np.asarray(canvas_v.buffer_rgba())[:, :, :3].copy()
            ff_proc.stdin.write(buf.tobytes())
    finally:
        plt.close(fig_v)
        if ff_proc.stdin:
            ff_proc.stdin.close()
        ff_proc.wait()

    # Aggregate quantitative metrics (frames k >= 1 where motion exists)
    kf_res = np.array(gt_global_z_um[20:]) - np.array(kf_pred_z_um[20:])
    dx_rmse_mean = float(np.mean(rmse_dx_list[1:]))
    dy_rmse_mean = float(np.mean(rmse_dy_list[1:]))
    dz_rmse_mean = float(np.mean(rmse_dz_list[1:]))
    total_3d_rmse = float(np.mean(rmse_3d_list[1:]))
    sgbm_dz_mean = float(np.mean(sgbm_dz_rmse_list[1:]))
    gain_x = float(sgbm_dz_mean / max(dz_rmse_mean, 1e-6))

    metrics = {
        "method": "525nm-Enhanced Differential Stereo Optical Flow + Epipolar Gating + Spatial-Modal Decoupling + Harmonic Kalman",
        "stereo_baseline_mm": B_mm,
        "focal_length_px_640": round(fx, 2),
        "frames_evaluated": n_frames,
        "duration_s": round(n_frames * dt, 2),
        "dx_rmse_um": round(dx_rmse_mean, 2),
        "dy_rmse_um": round(dy_rmse_mean, 2),
        "dz_rmse_um": round(dz_rmse_mean, 2),
        "3D_rmse_um": round(total_3d_rmse, 2),
        "sgbm_diff_dz_rmse_um": round(sgbm_dz_mean, 2),
        "precision_gain_vs_sgbm_x": round(gain_x, 2),
        "dimple_peak_gt_um": round(max(gt_dimple_um), 2),
        "dimple_peak_est_um": round(max(est_dimple_um), 2),
        "pia_puncture_gt_s": pia_gt_t,
        "pia_puncture_detected_s": round(float(pia_detected_t), 3) if pia_detected_t is not None else None,
        "pia_detection_latency_ms": round((float(pia_detected_t) - pia_gt_t) * 1000.0, 1) if pia_detected_t is not None else None,
        "klt_landmarks_init": n_klt_init,
        "klt_landmarks_tracked_mean": round(float(np.mean(klt_valid_counts[1:])), 1),
        "klt_fb_err_px": round(float(np.mean(klt_fb_errs[1:])), 4),
        "kalman_feedforward_rms_um": round(float(np.sqrt(np.mean(kf_res ** 2))), 2),
        "runtime_ms_per_frame": round(float(np.mean(runtime_ms_list[1:])), 1),
        "video_file": "vision_guided_7cam_sim/stereo_deformation_tracking_sim.mp4",
        "figure_file": "outputs/fig30_stereo_cortical_deformation_recognition.png",
    }
    with open(METRICS_OUT, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"[OK] Saved {METRICS_OUT}: {json.dumps(metrics, ensure_ascii=False)}")

    # ---- Compose Publication-Grade 6-Panel Figure fig30 ----
    fig = plt.figure(figsize=(18.0, 10.6), dpi=200, facecolor="#0B111B")
    fig.text(0.025, 0.962, "NeuroThread-R1 双目大脑皮层非刚性变形识别与三维形变场重建（MicroDepth G_L / G_R 无标记协同）",
             color="#F8FAFC", fontproperties=FontProperties(fname=FONT_CN, size=17))
    fig.text(0.025, 0.935,
             f"基线 {B_mm} mm | Z向RMSE: {metrics['dz_rmse_um']} μm (vs 单帧SGBM {metrics['sgbm_diff_dz_rmse_um']} μm · 提升 {metrics['precision_gain_vs_sgbm_x']}×) | "
             f"总3D RMSE: {metrics['3D_rmse_um']} μm | 软脑膜穿破检出延迟: {metrics['pia_detection_latency_ms']} ms | 谐波卡尔曼残差: {metrics['kalman_feedforward_rms_um']} μm",
             color="#7DD3FC", fontproperties=FontProperties(fname=FONT_CN, size=10.5))

    sn71 = snap_snapshots[71]
    sn76 = snap_snapshots[76]
    u0, u1, v0, v1 = 375, 635, 130, 375

    # Panel A
    axA = fig.add_axes([0.03, 0.50, 0.29, 0.39], facecolor="#101826")
    axA.imshow(sn71["g_lt"][v0:v1, u0:u1], cmap="gray")
    if len(sn71["klt"]) > 0:
        axA.scatter(sn71["klt"][:, 0] - u0, sn71["klt"][:, 1] - v0, s=16, c="#10B981", marker="+", lw=1.2, label="KLT 血管分叉角点")
    qy, qx = np.mgrid[v0 + 10:v1 - 10:15, u0 + 10:u1 - 10:15]
    qm = eval_mask[qy, qx]
    axA.quiver(qx[qm] - u0, qy[qm] - v0, sn71["dx_est_um"][qy, qx][qm] * 0.04, sn71["dy_est_um"][qy, qx][qm] * 0.04,
               color="#38BDF8", angles="xy", scale_units="xy", scale=1.0, width=0.0045)
    axA.plot(u_tgt - u0, v_tgt - v0, "o", ms=7, mec="#F43F5E", mfc="none", mew=2.0)
    axA.set_title("A. 525 nm 绿通道血管增强 + KLT 追踪点 (t=3.55s)", color="#E2E8F0", fontproperties=fp_h)
    axA.axis("off")

    # Panel B
    axB = fig.add_axes([0.355, 0.50, 0.29, 0.39], facecolor="#101826")
    axB.imshow(cv2.cvtColor(sn71["l_bgr"][v0:v1, u0:u1], cv2.COLOR_BGR2RGB), alpha=0.52)
    imB = axB.imshow(np.where(eval_mask, sn71["dz_est_um"], np.nan)[v0:v1, u0:u1], cmap="turbo", vmin=-100, vmax=800, alpha=0.80)
    cbB = fig.colorbar(imB, ax=axB, fraction=0.042, pad=0.02)
    cbB.ax.tick_params(colors="#CBD5E1", labelsize=7.5)
    axB.set_title("B. 差分双目光流三维 ΔZ 重建场 (t=3.55s, μm)", color="#E2E8F0", fontproperties=fp_h)
    axB.axis("off")

    # Panel C
    axC = fig.add_axes([0.69, 0.50, 0.285, 0.39], facecolor="#101826")
    axC.imshow(cv2.cvtColor(sn71["l_bgr"][v0:v1, u0:u1], cv2.COLOR_BGR2RGB), alpha=0.42)
    imC = axC.imshow(np.where(eval_mask, sn71["dz_local_um"], np.nan)[v0:v1, u0:u1], cmap="inferno", vmin=-30, vmax=350, alpha=0.86)
    cbC = fig.colorbar(imC, ax=axC, fraction=0.042, pad=0.02)
    cbC.ax.tick_params(colors="#CBD5E1", labelsize=7.5)
    axC.plot(u_tgt - u0, v_tgt - v0, "+", ms=10, c="#38BDF8", mew=2.0)
    axC.set_title(f"C. 模态解耦: 局部针尖压陷碗 (峰值 {metrics['dimple_peak_est_um']:.0f} μm)", color="#E2E8F0", fontproperties=fp_h)
    axC.axis("off")

    # Panel D
    axD = fig.add_axes([0.045, 0.075, 0.275, 0.345], facecolor="#101826")
    axD.plot(sgbm_t_list, sgbm_dz_rmse_list, "o-", ms=4, color="#F59E0B", lw=1.6, label=f"单帧 SGBM 差分 Z-RMSE ({metrics['sgbm_diff_dz_rmse_um']} μm)")
    axD.plot(t_arr, rmse_dz_list, color="#38BDF8", lw=1.9, label=f"本文双目差分流 Z-RMSE ({metrics['dz_rmse_um']} μm)")
    axD.plot(t_arr, rmse_3d_list, color="#10B981", ls="--", lw=1.5, label=f"本文总 3D RMSE ({metrics['3D_rmse_um']} μm)")
    axD.set_xlabel("时间 (s)", color="#CBD5E1", fontproperties=fp_s)
    axD.set_ylabel("全视野重建误差 RMSE (μm)", color="#CBD5E1", fontproperties=fp_s)
    axD.set_ylim(0, max(sgbm_dz_rmse_list) * 1.25)
    axD.tick_params(colors="#94A3B8", labelsize=8)
    axD.grid(alpha=0.16, color="#475569")
    axD.legend(loc="upper right", frameon=False, prop=fp_s, labelcolor="#E2E8F0")
    axD.set_title("D. 逐帧三维形变识别精度 vs 单帧 SGBM 基准", color="#E2E8F0", fontproperties=fp_h)

    # Panel E
    axE = fig.add_axes([0.375, 0.075, 0.275, 0.345], facecolor="#101826")
    axE.plot(t_arr, gt_global_z_um, color="#64748B", lw=1.3, label="全局脑搏动+移位真值")
    axE.plot(t_arr, kf_pred_z_um, color="#38BDF8", lw=1.6, label=f"谐波卡尔曼前馈预测 (残差 {metrics['kalman_feedforward_rms_um']} μm)")
    axE.plot(t_arr, gt_dimple_um, color="#F43F5E", lw=1.5, label="局部针尖压陷真值")
    axE.plot(t_arr, est_dimple_um, color="#10B981", ls="--", lw=1.7, label="双目解耦识别局部压陷")
    if pia_detected_t is not None:
        axE.axvline(pia_detected_t, color="#FBBF24", ls=":", lw=1.8, label=f"软脑膜穿破检出 ({pia_detected_t:.2f}s)")
    axE.set_xlabel("时间 (s)", color="#CBD5E1", fontproperties=fp_s)
    axE.set_ylabel("位移模态 (μm)", color="#CBD5E1", fontproperties=fp_s)
    axE.set_ylim(-420, 650)
    axE.tick_params(colors="#94A3B8", labelsize=8)
    axE.grid(alpha=0.16, color="#475569")
    axE.legend(loc="upper left", ncol=1, frameon=False, prop=FontProperties(fname=FONT_CN, size=7.6), labelcolor="#E2E8F0")
    axE.set_title("E. 软脑膜穿破回弹识别与谐波卡尔曼前馈补偿", color="#E2E8F0", fontproperties=fp_h)

    # Panel F
    axF = fig.add_axes([0.705, 0.075, 0.275, 0.345], facecolor="#101826")
    ux_mm = (np.arange(u0, u1) - u_tgt) * (z_tgt0 / fx)
    axF.plot(ux_mm, sn71["dz_gt_um"][v_tgt, u0:u1], color="#F43F5E", lw=2.0, label="穿刺前真值 (t=3.55s)")
    axF.plot(ux_mm, np.where(eval_mask[v_tgt, u0:u1], sn71["dz_est_um"][v_tgt, u0:u1], np.nan),
             color="#FB923C", ls="--", lw=1.8, label="穿刺前识别 (t=3.55s)")
    axF.plot(ux_mm, sn76["dz_gt_um"][v_tgt, u0:u1], color="#38BDF8", lw=2.0, label="穿破回弹真值 (t=3.80s)")
    axF.plot(ux_mm, np.where(eval_mask[v_tgt, u0:u1], sn76["dz_est_um"][v_tgt, u0:u1], np.nan),
             color="#34D399", ls="--", lw=1.8, label="穿破回弹识别 (t=3.80s)")
    axF.set_xlabel("过靶点水平剖面 X (mm)", color="#CBD5E1", fontproperties=fp_s)
    axF.set_ylabel("皮层 Z 向位移 (μm)", color="#CBD5E1", fontproperties=fp_s)
    axF.tick_params(colors="#94A3B8", labelsize=8)
    axF.grid(alpha=0.16, color="#475569")
    axF.legend(loc="lower right", frameon=False, prop=FontProperties(fname=FONT_CN, size=7.8), labelcolor="#E2E8F0")
    axF.set_title("F. 软脑膜穿刺前后剖面形变对比（真实 vs 重建）", color="#E2E8F0", fontproperties=fp_h)

    fig.savefig(FIG30_OUT, dpi=200)
    plt.close(fig)
    print(f"[OK] Saved {FIG30_OUT} & {MP4_OUT}")


if __name__ == "__main__":
    main()
