"""
NeuroThread-R1: 64-Thread Vascular-Avoidance Planning & 2 kHz OCT Pulsation Control
=====================================================================================
1. Simulated Ø22 mm craniotomy cortical surface vasculature map (multi-wavelength
   5-camera stereo + SS-OCT segmentation) with branching pial arteries & veins.
2. Automated 64-thread target placement respecting >= 150 um vessel keep-out margin,
   followed by Nearest-Neighbor + 2-opt TSP trajectory optimization.
3. Closed-loop 2 kHz Voice-Coil Needle Servo with 200 Hz OCT surface-tracking
   (Kalman state-space predictor compensating 1.2 Hz cardiac +/-140 um and 0.25 Hz
   respiratory +/-220 um brain pulsation), directly coupled to the FEM insertion
   force-depth profile F_z(z) for autonomous puncture detection (dF/dt drop).
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Simulated Cortical Vasculature & 64-Thread Target Planner
# ---------------------------------------------------------------------------

def generate_cortical_vasculature(craniotomy_radius_mm: float = 11.0, seed: int = 42) -> List[Dict]:
    """
    Generate realistic branching cortical pial vessels (arterioles & venules)
    over a Ø22 mm craniotomy window. Each segment stores (x0, y0, x1, y1, radius_um, kind).
    """
    rng = np.random.default_rng(seed)
    segments: List[Dict] = []

    def _grow_tree(x0: float, y0: float, angle: float, length: float, r_um: float, depth: int, kind: str):
        if depth > 4 or r_um < 28.0:
            return
        steps = 6
        cx, cy = x0, y0
        cur_ang = angle
        ds = length / steps
        for s in range(steps):
            cur_ang += float(rng.normal(0.0, 0.14))
            nx = cx + ds * math.cos(cur_ang)
            ny = cy + ds * math.sin(cur_ang)
            if math.hypot(nx, ny) <= craniotomy_radius_mm + 1.5:
                segments.append({
                    "x0": cx, "y0": cy, "x1": nx, "y1": ny,
                    "radius_um": r_um * (1.0 - 0.05 * s),
                    "kind": kind,
                })
            # Branch occasionally
            if s in (2, 4) and depth < 4:
                b_sign = 1.0 if rng.random() > 0.5 else -1.0
                b_ang = cur_ang + b_sign * float(rng.uniform(0.42, 0.78))
                _grow_tree(nx, ny, b_ang, length * 0.68, r_um * 0.64, depth + 1, kind)
            cx, cy = nx, ny

    # Major cortical branches entering from craniotomy perimeter
    trunks = [
        (-10.5, 4.0, -0.25, 11.5, 185.0, "artery"),
        (10.2, -3.5, 2.85, 11.0, 170.0, "vein"),
        (-3.0, -10.4, 1.35, 10.5, 160.0, "artery"),
        (3.5, 10.4, -1.75, 10.2, 195.0, "vein"),
        (-8.0, -7.2, 0.72, 9.5, 145.0, "vein"),
        (7.8, 7.2, -2.35, 9.0, 140.0, "artery"),
    ]
    for x0, y0, ang, L, r_um, kind in trunks:
        _grow_tree(x0, y0, ang, L, r_um, 1, kind)

    return segments


def _point_to_segments_clearance_um(px_mm: float, py_mm: float, segments: List[Dict]) -> float:
    """Minimum surface-to-surface clearance (um) from point (px, py) to all vessel walls."""
    min_clear = 1e6
    for seg in segments:
        x0, y0, x1, y1 = seg["x0"], seg["y0"], seg["x1"], seg["y1"]
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            d_mm = math.hypot(px_mm - x0, py_mm - y0)
        else:
            t = max(0.0, min(1.0, ((px_mm - x0) * dx + (py_mm - y0) * dy) / l2))
            proj_x = x0 + t * dx
            proj_y = y0 + t * dy
            d_mm = math.hypot(px_mm - proj_x, py_mm - proj_y)
        clear_um = d_mm * 1000.0 - seg["radius_um"]
        if clear_um < min_clear:
            min_clear = clear_um
    return float(min_clear)


def _tsp_2opt(pts: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Nearest-neighbor initial tour + 2-opt refinement."""
    n = len(pts)
    dist = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)

    # Naive row-major baseline length
    naive_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))

    # Nearest neighbor starting near center-left
    visited = np.zeros(n, dtype=bool)
    order = [0]
    visited[0] = True
    for _ in range(n - 1):
        cur = order[-1]
        d_cur = dist[cur].copy()
        d_cur[visited] = 1e9
        nxt = int(np.argmin(d_cur))
        order.append(nxt)
        visited[nxt] = True

    # 2-opt refinement
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                a, b = order[i - 1], order[i]
                c, d = order[j], order[j + 1]
                if dist[a, c] + dist[b, d] + 1e-9 < dist[a, b] + dist[c, d]:
                    order[i : j + 1] = order[i : j + 1][::-1]
                    improved = True

    opt_pts = pts[order]
    opt_len = float(np.sum(np.linalg.norm(np.diff(opt_pts, axis=0), axis=1)))
    return np.asarray(order, dtype=np.int64), naive_len, opt_len


def plan_64_threads_vascular_avoidance(
    num_threads: int = 64,
    keepout_um: float = 150.0,
    craniotomy_radius_mm: float = 11.0,
) -> Dict:
    """Place 64 cortical targets inside Ø22 mm craniotomy avoiding all pial vessels."""
    segments = generate_cortical_vasculature(craniotomy_radius_mm=craniotomy_radius_mm)

    # Candidate hex/jittered grid inside r <= 9.6 mm (full Ø22 mm craniotomy excluding outer 1.4 mm bone rim)
    candidates = []
    spacing = 1.15
    for gx in np.arange(-9.4, 9.5, spacing):
        row_shift = 0.45 * spacing if (int(round((gx + 9.4) / spacing)) % 2 == 1) else 0.0
        for gy in np.arange(-9.4, 9.5, spacing):
            px, py = float(gx), float(gy + row_shift)
            r = math.hypot(px, py)
            if 1.0 <= r <= 9.6:
                clr = _point_to_segments_clearance_um(px, py, segments)
                if clr >= keepout_um:
                    candidates.append((px, py, clr))

    # If > 64 candidates, pick well-distributed 64 preferring larger clearances and uniform radial spread
    candidates.sort(key=lambda c: (-min(c[2], 650.0), math.hypot(c[0], c[1])))
    chosen = np.array([[c[0], c[1]] for c in candidates[:num_threads]], dtype=np.float64)
    clearances = np.array([c[2] for c in candidates[:num_threads]], dtype=np.float64)

    # Sort spatially first for naive baseline (grid scan order)
    grid_idx = np.lexsort((chosen[:, 1], np.round(chosen[:, 0], 1)))
    chosen = chosen[grid_idx]
    clearances = clearances[grid_idx]

    order, naive_len_mm, opt_len_mm = _tsp_2opt(chosen)
    ordered_pts = chosen[order]
    ordered_clr = clearances[order]

    # Estimate total surgical transit + insertion time
    step_dists = np.linalg.norm(np.diff(ordered_pts, axis=0), axis=1)
    # 180 mm/s stage max speed, 6000 mm/s^2 accel -> trapezoidal move + 60 ms settle
    move_times = []
    for d in step_dists:
        t_tri = 2.0 * math.sqrt(d / 6000.0)
        move_times.append(t_tri + 0.06)
    mean_transit_s = float(np.mean(move_times))

    return {
        "num_planned_threads": len(ordered_pts),
        "vessel_segments": segments,
        "keepout_margin_um": keepout_um,
        "targets_xy_mm": ordered_pts.tolist(),
        "clearances_um": ordered_clr.tolist(),
        "min_vessel_clearance_um": round(float(np.min(ordered_clr)), 1),
        "mean_vessel_clearance_um": round(float(np.mean(ordered_clr)), 1),
        "naive_path_length_mm": round(naive_len_mm, 2),
        "tsp_path_length_mm": round(opt_len_mm, 2),
        "path_reduction_pct": round((1.0 - opt_len_mm / naive_len_mm) * 100.0, 1),
        "mean_xy_transit_s": round(mean_transit_s, 3),
    }


# ---------------------------------------------------------------------------
# 2 kHz Voice-Coil Servo with 200 Hz OCT Brain-Pulsation Compensation
# ---------------------------------------------------------------------------

def simulate_oct_pulsation_control(
    fem_z_tip_mm: np.ndarray,
    fem_force_mn: np.ndarray,
    insertion_speed_mm_s: float = 2.0,
    target_depth_mm: float = 3.0,
) -> Dict:
    """
    Simulate 2 kHz closed-loop Voice-Coil Needle Servo tracking living brain surface
    motion (1.2 Hz cardiac +/-140 um + 0.25 Hz respiratory +/-220 um) measured by
    200 Hz Swept-Source OCT (10 um axial resolution, 3.2 um RMS noise, 5 ms latency).
    """
    dt = 0.0005  # 2 kHz servo
    t_total = 1.95
    t = np.arange(0.0, t_total, dt)
    n = len(t)

    # True cortical surface z_cortex(t) in um (positive = upward toward needle)
    # 1.2 Hz cardiac (140 um amp + 2nd harmonic) + 0.25 Hz respiratory (220 um amp)
    z_cortex_um = (
        140.0 * (0.78 * np.sin(2.0 * math.pi * 1.20 * t) + 0.22 * np.sin(4.0 * math.pi * 1.20 * t + 0.4))
        + 220.0 * np.sin(2.0 * math.pi * 0.25 * t + 0.3)
    )

    # 200 Hz OCT measurement (10 steps = 5 ms ZOH + 3.2 um RMS sensor noise)
    rng = np.random.default_rng(7)
    oct_meas_um = np.zeros(n)
    last_meas = z_cortex_um[0]
    for k in range(n):
        if k % 10 == 0:
            # 1-sample (5 ms) pipeline delay
            src = max(0, k - 10)
            last_meas = z_cortex_um[src] + float(rng.normal(0.0, 3.2))
        oct_meas_um[k] = last_meas

    # Constant-velocity-acceleration Kalman Filter at 2 kHz to fuse OCT & predict across 5 ms latency
    x_kf = np.array([oct_meas_um[0], 0.0, 0.0])  # [z, vz, az]
    P_kf = np.diag([100.0, 1000.0, 1e5])
    F_kf = np.array([
        [1.0, dt, 0.5 * dt * dt],
        [0.0, 1.0, dt],
        [0.0, 0.0, 0.998],
    ])
    Q_kf = np.diag([0.005, 0.5, 2.0e5])
    H_kf = np.array([[1.0, 0.0, 0.0]])
    R_kf = np.array([[10.24]])

    z_est_um = np.zeros(n)
    vz_est_um_s = np.zeros(n)
    az_est_um_s2 = np.zeros(n)
    for k in range(n):
        x_kf = F_kf @ x_kf
        P_kf = F_kf @ P_kf @ F_kf.T + Q_kf
        if k % 10 == 0:
            y = oct_meas_um[k] - (H_kf @ x_kf)[0]
            S = (H_kf @ P_kf @ H_kf.T + R_kf)[0, 0]
            K = (P_kf @ H_kf.T)[:, 0] / S
            x_kf = x_kf + K * y
            P_kf = (np.eye(3) - np.outer(K, H_kf[0])) @ P_kf
        # 5 ms forward phase-lead prediction to cancel OCT pipeline delay
        tau_pred = 0.0050
        z_est_um[k] = x_kf[0] + x_kf[1] * tau_pred + 0.5 * x_kf[2] * tau_pred * tau_pred
        vz_est_um_s[k] = x_kf[1] + x_kf[2] * tau_pred
        az_est_um_s2[k] = x_kf[2]

    # Smooth C1-continuous commanded needle insertion depth relative to cortex (25 ms cosine velocity ramps)
    rel_cmd_um = np.zeros(n)
    v_cmd_um_s = np.zeros(n)
    for k, tk in enumerate(t):
        if tk < 0.15:
            v_cmd_um_s[k] = 0.0
        elif tk < 0.45:
            v_cmd_um_s[k] = -2000.0 * math.sin(min(1.0, (tk - 0.15) / 0.025) * math.pi * 0.5)
        elif tk < 1.35:
            v_cmd_um_s[k] = -2000.0 - 944.4 * math.sin(min(1.0, (tk - 0.45) / 0.030) * math.pi * 0.5)
        elif tk < 1.50:
            v_cmd_um_s[k] = -2944.4 * (1.0 - math.sin(min(1.0, (tk - 1.35) / 0.020) * math.pi * 0.5))
        else:
            v_cmd_um_s[k] = 7500.0 * math.sin(min(1.0, (tk - 1.50) / 0.025) * math.pi * 0.5)

    rel_cmd_um[0] = 250.0
    for k in range(1, n):
        rel_cmd_um[k] = min(250.0, max(-3000.0, rel_cmd_um[k - 1] + 0.5 * (v_cmd_um_s[k - 1] + v_cmd_um_s[k]) * dt))

    # Voice-coil closed-loop dynamics (moving mass 8.2 g, 2 kHz PID, zeta=0.95, 4 physics sub-steps)
    m_kg = 0.0082
    kp, kd = 7500.0, 14.9
    z_needle_world_um = np.zeros(n)
    v_needle_um_s = 0.0
    z_needle_world_um[0] = z_cortex_um[0] + rel_cmd_um[0]

    # Sort FEM forward/retraction profiles for interpolation
    # Forward segment ends at min(fem_z_tip_mm)
    idx_min_z = int(np.argmin(fem_z_tip_mm))
    fwd_z = fem_z_tip_mm[: idx_min_z + 1]
    fwd_f = fem_force_mn[: idx_min_z + 1]
    ret_z = fem_z_tip_mm[idx_min_z:]
    ret_f = fem_force_mn[idx_min_z:]
    # Sort ascending in z for np.interp
    fwd_ord = np.argsort(fwd_z)
    ret_ord = np.argsort(ret_z)

    load_cell_mn = np.zeros(n)
    puncture_detected_t = None

    for k in range(1, n):
        z_target_world_um = z_est_um[k] + rel_cmd_um[k]
        dz_est_um_s = vz_est_um_s[k]
        dcmd_um_s = v_cmd_um_s[k]
        acmd_um_s2 = (v_cmd_um_s[k] - v_cmd_um_s[k - 1]) / dt
        v_ref_m = (dz_est_um_s + dcmd_um_s) * 1e-6
        a_ff_m_s2 = acmd_um_s2 * 1e-6

        # Tissue reaction from FEM
        rel_actual_mm = (z_needle_world_um[k - 1] - z_cortex_um[k - 1]) * 1e-3
        if rel_actual_mm >= 0.0:
            f_tissue_mn = 0.0
        elif t[k] < 1.50:
            f_tissue_mn = float(np.interp(rel_actual_mm, fwd_z[fwd_ord], fwd_f[fwd_ord]))
        else:
            f_tissue_mn = float(np.interp(rel_actual_mm, ret_z[ret_ord], ret_f[ret_ord]))

        z_cur = z_needle_world_um[k - 1]
        v_m = v_needle_um_s * 1e-6
        dt_sub = dt * 0.25
        for _ in range(4):
            err_m = (z_target_world_um - z_cur) * 1e-6
            f_vca_n = m_kg * a_ff_m_s2 + kp * err_m + kd * (v_ref_m - v_m)
            f_vca_n = max(-4.5, min(4.5, f_vca_n))
            a_m_s2 = (f_vca_n + f_tissue_mn * 1e-3) / m_kg
            v_m_next = v_m + a_m_s2 * dt_sub
            z_cur = z_cur + 0.5 * (v_m + v_m_next) * dt_sub * 1e6
            v_m = v_m_next
        z_needle_world_um[k] = z_cur
        v_needle_um_s = v_m * 1e6
        load_cell_mn[k] = f_tissue_mn + float(rng.normal(0.0, 0.008))

        if puncture_detected_t is None and k > 20 and t[k] < 1.0:
            if (load_cell_mn[k - 8] - load_cell_mn[k]) > 0.22 and load_cell_mn[k - 8] > 0.35:
                puncture_detected_t = float(t[k])

    rel_actual_um = z_needle_world_um - z_cortex_um
    tracking_err_um = rel_actual_um - rel_cmd_um
    # Evaluate steady-state tracking RMS during active insertion & retraction (t >= 0.15 s, post initial 150 ms lock-in)
    active_mask = t >= 0.15
    uncompensated_err_rms_um = float(np.sqrt(np.mean(z_cortex_um[active_mask] ** 2)))
    compensated_err_rms_um = float(np.sqrt(np.mean(tracking_err_um[active_mask] ** 2)))

    # Downsample to 200 Hz for compact storage
    ds = 10
    return {
        "uncompensated_pulsation_rms_um": round(uncompensated_err_rms_um, 2),
        "compensated_tracking_rms_um": round(compensated_err_rms_um, 2),
        "pulsation_attenuation_db": round(20.0 * math.log10(uncompensated_err_rms_um / compensated_err_rms_um), 2),
        "puncture_detected_time_s": round(puncture_detected_t, 4) if puncture_detected_t else None,
        "peak_load_cell_mn": round(float(np.max(load_cell_mn)), 4),
        "t_s": t[::ds].tolist(),
        "z_cortex_um": z_cortex_um[::ds].tolist(),
        "z_est_um": z_est_um[::ds].tolist(),
        "rel_cmd_um": rel_cmd_um[::ds].tolist(),
        "rel_actual_um": rel_actual_um[::ds].tolist(),
        "tracking_err_um": tracking_err_um[::ds].tolist(),
        "load_cell_mn": load_cell_mn[::ds].tolist(),
    }


if __name__ == "__main__":
    plan = plan_64_threads_vascular_avoidance()
    print(
        f"Planned {plan['num_planned_threads']} threads: min_clearance={plan['min_vessel_clearance_um']} um, "
        f"TSP path={plan['tsp_path_length_mm']} mm (saved {plan['path_reduction_pct']}%)"
    )
