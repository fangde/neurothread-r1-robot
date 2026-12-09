"""
NeuroThread-R1: Anatomically Realistic 3D Folded Human Cortex FEM on CUDA GPU
==============================================================================
Target Hardware: `hibana` NVIDIA GeForce MX450 (or Google Colab T4/A100 GPU)

Models an anatomically realistic folded M1 sensorimotor gyrus & central sulcus:
  - Conformal curved 3D gyral crown + 14-deg slope: z_pia(x, y) across
    1.40 x 1.40 x 2.20 mm domain (18 x 18 x 16 = 5,184 curved H8 elements,
    6,137 nodes, 18,411 DOFs).
  - 6-Layer Cortical Stratification + Subcortical White Matter:
      * 25 um conformal Pia-Arachnoid Complex (PAC, E = 1.15 MPa, nu = 0.45)
      * Layer I Molecular (0-180 um, mu_0 = 0.95 kPa)
      * Layer II-III External Granular/Pyramidal (180-850 um, mu_0 = 1.15 kPa)
      * Layer IV-V Betz Cell Target Zone (850-1600 um, mu_0 = 1.35 kPa)
      * Layer VI Multiform (1600-2000 um, mu_0 = 1.55 kPa)
      * Subcortical White Matter (> 2000 um, mu_0 = 2.20 kPa)
      * All parenchyma scaled by 1.523x viscoelastic factor at 2.0 mm/s, nu = 0.465.
  - 3D Intracortical Penetrating Arteriole (Ø50 um, E_ves = 450 kPa) diving
    perpendicularly into the folded cortex at 160 um lateral offset from target.
  - Compares on MX450 GPU:
      Case A: With 2-Axis Cortical Gimbal (aligned normal to 14-deg gyral slope)
      Case B: Without Gimbal (vertical World-Z into 14-deg slope -> oblique shear)
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, Tuple

import numpy as np
import torch


def gyral_surface_z(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Smooth anatomically realistic M1 hand-knob gyral crown curving down into a sulcus.
    At (x=0, y=0), local slope dz/dx = -tan(14 deg) = -0.2493.
    """
    # Combination of gyral dome curvature and 14-deg sulcal bank slope along +X
    return -0.2493 * x - 0.11 * (x ** 2) - 0.08 * (y ** 2)


def gyral_normal_vec(x0: float = 0.0, y0: float = 0.0) -> np.ndarray:
    """Outward (+Z-pointing) unit normal to z = gyral_surface_z(x, y) at (x0, y0)."""
    dzdx = -0.2493 - 0.22 * x0
    dzdy = -0.16 * y0
    n = np.array([-dzdx, -dzdy, 1.0], dtype=np.float64)
    return n / np.linalg.norm(n)


def build_folded_cortex_3d_mesh(
    nx: int = 18, ny: int = 18, nz: int = 16,
    half_xy: float = 0.70, depth_total: float = 2.20, pia_h: float = 0.025,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build conformal curved H8 mesh following the folded 3D cortical pia surface.
    """
    def _graded_1d(n_half: int, lim: float) -> np.ndarray:
        s = np.linspace(0.0, 1.0, n_half + 1)
        pos = lim * (0.32 * s + 0.68 * (s ** 1.60))
        return np.concatenate([-pos[::-1][:-1], pos])

    xs = _graded_1d(nx // 2, half_xy)
    ys = _graded_1d(ny // 2, half_xy)
    s_d = np.linspace(0.0, 1.0, nz)
    d_sub = pia_h + (depth_total - pia_h) * (0.35 * s_d[1:] + 0.65 * (s_d[1:] ** 1.45))
    depths = np.concatenate([[0.0, pia_h], d_sub])  # depth beneath conformal pia

    nnx, nny, nnz = len(xs), len(ys), len(depths)
    coords = np.zeros((nnx * nny * nnz, 3), dtype=np.float64)

    def _nid(ix: int, iy: int, iz: int) -> int:
        return (ix * nny + iy) * nnz + iz

    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            z_s = float(gyral_surface_z(np.array([x]), np.array([y]))[0])
            for iz, d_val in enumerate(depths):
                # Conformal extrusion downward along Z (keeps vertical side walls clean)
                coords[_nid(ix, iy, iz)] = [x, y, z_s - d_val]

    def _mu_lam(E_kpa: float, nu: float) -> Tuple[float, float]:
        mu = E_kpa / (2.0 * (1.0 + nu))
        lam = E_kpa * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return mu, lam

    mu_pia, lam_pia = _mu_lam(1150.0, 0.45)
    mu_ves, lam_ves = _mu_lam(450.0, 0.45)
    visco = 1.5231
    nu_c = 0.465

    elems = []
    mu_list = []
    lam_list = []
    region_list = []  # 0: cortex layers I-VI, 1: PAC pia, 2: penetrating arteriole, 3: white matter

    for ix in range(nnx - 1):
        for iy in range(nny - 1):
            for iz in range(nnz - 1):
                n0 = _nid(ix, iy, iz + 1)
                n1 = _nid(ix + 1, iy, iz + 1)
                n2 = _nid(ix + 1, iy + 1, iz + 1)
                n3 = _nid(ix, iy + 1, iz + 1)
                n4 = _nid(ix, iy, iz)
                n5 = _nid(ix + 1, iy, iz)
                n6 = _nid(ix + 1, iy + 1, iz)
                n7 = _nid(ix, iy + 1, iz)
                elems.append([n0, n1, n2, n3, n4, n5, n6, n7])

                cx = 0.5 * (xs[ix] + xs[ix + 1])
                cy = 0.5 * (ys[iy] + ys[iy + 1])
                cd = 0.5 * (depths[iz] + depths[iz + 1])

                # 3D Penetrating Arteriole at (x = +0.16 mm, y = 0.0 mm), radius ~0.040 mm, depth 0..1.8 mm
                # plus horizontal pial surface feeder branch along y in [-0.35, 0.35] at x in [0.14, 0.22]
                dist_art = math.hypot(cx - 0.16, cy)
                in_pen_arteriole = (dist_art <= 0.048 and cd <= 1.80) or (0.135 <= cx <= 0.215 and abs(cy) <= 0.32 and cd <= 0.08)

                if in_pen_arteriole:
                    mu_list.append(mu_ves)
                    lam_list.append(lam_ves)
                    region_list.append(2)
                elif cd <= pia_h + 1e-9:
                    mu_list.append(mu_pia)
                    lam_list.append(lam_pia)
                    region_list.append(1)
                else:
                    if cd <= 0.18:
                        mu0 = 0.95
                        reg = 0
                    elif cd <= 0.85:
                        mu0 = 1.15
                        reg = 0
                    elif cd <= 1.60:
                        mu0 = 1.35
                        reg = 0
                    elif cd <= 2.00:
                        mu0 = 1.55
                        reg = 0
                    else:
                        mu0 = 2.20
                        reg = 3
                    mu_e = mu0 * visco
                    lam_e = 2.0 * mu_e * nu_c / (1.0 - 2.0 * nu_c)
                    mu_list.append(mu_e)
                    lam_list.append(lam_e)
                    region_list.append(reg)

    return (
        coords,
        np.asarray(elems, dtype=np.int64),
        np.asarray(mu_list, dtype=np.float64),
        np.asarray(lam_list, dtype=np.float64),
        np.asarray(region_list, dtype=np.int64),
    )


def _h8_shape_grads(xi: float, eta: float, zeta: float):
    signs = np.array([
        [-1, -1, -1], [+1, -1, -1], [+1, +1, -1], [-1, +1, -1],
        [-1, -1, +1], [+1, -1, +1], [+1, +1, +1], [-1, +1, +1],
    ], dtype=np.float64)
    dN = np.zeros((8, 3), dtype=np.float64)
    dN[:, 0] = 0.125 * signs[:, 0] * (1 + signs[:, 1] * eta) * (1 + signs[:, 2] * zeta)
    dN[:, 1] = 0.125 * (1 + signs[:, 0] * xi) * signs[:, 1] * (1 + signs[:, 2] * zeta)
    dN[:, 2] = 0.125 * (1 + signs[:, 0] * xi) * (1 + signs[:, 1] * eta) * signs[:, 2]
    return dN


def precompute_sri(coords: np.ndarray, elems: np.ndarray, device: torch.device, dtype: torch.dtype):
    Xe = coords[elems]
    ne = len(elems)
    gp = 1.0 / math.sqrt(3.0)
    pts8 = [(sx * gp, sy * gp, sz * gp) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]

    def _build(pts, wt):
        nq = len(pts)
        dNdX = np.zeros((ne, nq, 8, 3), dtype=np.float64)
        wV = np.zeros((ne, nq), dtype=np.float64)
        for q, (xi, eta, zeta) in enumerate(pts):
            dN_xi = _h8_shape_grads(xi, eta, zeta)
            Jmat = np.einsum("eai,aj->eij", Xe, dN_xi)
            detJ = np.linalg.det(Jmat)
            if np.any(detJ <= 0):
                raise RuntimeError(f"Negative ref detJ={detJ.min()}")
            invJ = np.linalg.inv(Jmat)
            dNdX[:, q, :, :] = np.einsum("aj,ejk->eak", dN_xi, invJ)
            wV[:, q] = detJ * wt
        return torch.tensor(dNdX, device=device, dtype=dtype), torch.tensor(wV, device=device, dtype=dtype)

    dN8, w8 = _build(pts8, 1.0)
    dN1, w1 = _build([(0.0, 0.0, 0.0)], 8.0)
    return dN8, w8, dN1, w1


def solve_folded_cortex_case(
    use_gimbal: bool,
    coords: np.ndarray,
    elems: np.ndarray,
    mu_np: np.ndarray,
    lam_np: np.ndarray,
    region_np: np.ndarray,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Dict:
    """
    Simulate indentation on the 14-deg folded M1 gyral slope:
      - use_gimbal=True:  needle axis aligned along gyral surface normal n_gyrus
      - use_gimbal=False: needle axis vertical (0, 0, +1), resulting in 14-deg oblique shear
    """
    t0 = time.time()
    dN8, w8, dN1, w1 = precompute_sri(coords, elems, device, dtype)
    elems_t = torch.tensor(elems, device=device, dtype=torch.long)
    coords_t = torch.tensor(coords, device=device, dtype=dtype)
    mu_t = torch.tensor(mu_np, device=device, dtype=dtype)
    lam_t = torch.tensor(lam_np, device=device, dtype=dtype)

    # Boundary: bottom face (iz = nnz-1) fixed, outer lateral faces fixed in X/Y
    xy_max = max(abs(coords[:, 0]).max(), abs(coords[:, 1]).max())
    z_surf_xy = gyral_surface_z(coords[:, 0], coords[:, 1])
    depth_of_node = z_surf_xy - coords[:, 2]
    is_bot = depth_of_node > (depth_of_node.max() - 1e-4)
    is_side = (np.abs(np.abs(coords[:, 0]) - xy_max) < 1e-5) | (np.abs(np.abs(coords[:, 1]) - xy_max) < 1e-5)
    is_top = depth_of_node < 1e-5

    free_mask = np.ones((len(coords), 3), dtype=bool)
    free_mask[is_bot, :] = False
    free_mask[is_side, 0] = False
    free_mask[is_side, 1] = False
    free_idx = torch.tensor(np.where(free_mask.ravel())[0], device=device, dtype=torch.long)

    top_nodes_np = np.where(is_top)[0]
    top_nodes_t = torch.tensor(top_nodes_np, device=device, dtype=torch.long)
    top_ref_r = torch.sqrt(coords_t[top_nodes_t, 0] ** 2 + coords_t[top_nodes_t, 1] ** 2)
    tip_grip_w = torch.sigmoid((0.036 - top_ref_r) * 140.0)

    n_gyrus = gyral_normal_vec(0.0, 0.0)
    if use_gimbal:
        n_up_np = n_gyrus  # needle aligned to local gyral normal (0 deg relative obliquity)
    else:
        n_up_np = np.array([0.0, 0.0, 1.0], dtype=np.float64)  # vertical world Z (14 deg oblique!)

    n_up = torch.tensor(n_up_np, device=device, dtype=dtype)
    tan_b = math.tan(math.radians(12.0))
    u_free = torch.zeros(len(free_idx), device=device, dtype=dtype, requires_grad=True)
    eye3 = torch.eye(3, device=device, dtype=dtype).view(1, 1, 3, 3)
    eye3_1 = torch.eye(3, device=device, dtype=dtype).view(1, 3, 3)

    # Advance 0.18 mm along (-n_up) into the curved gyral surface at (0, 0, 0)
    for d_mm in [0.03, 0.06, 0.09, 0.12, 0.15, 0.18]:
        p_tip = -d_mm * n_up

        def _closure():
            optimizer.zero_grad()
            u_full = torch.zeros(len(coords) * 3, device=device, dtype=dtype)
            u_full[free_idx] = u_free
            u_nodes = u_full.view(-1, 3)
            ue = u_nodes[elems_t]

            grad8 = torch.einsum("eai,eqaj->eqij", ue, dN8)
            F8 = eye3 + grad8
            J8 = torch.linalg.det(F8)
            J8_safe = torch.clamp(J8, min=0.05)
            barrier8 = 1.0e5 * torch.sum(torch.relu(0.15 - J8) ** 2)
            I1_8 = torch.sum(F8 * F8, dim=(-2, -1))
            E_mu = torch.sum(0.5 * mu_t.view(-1, 1) * (I1_8 - 3.0 - 2.0 * torch.log(J8_safe)) * w8) + barrier8

            grad1 = torch.einsum("eai,eaj->eij", ue, dN1[:, 0, :, :])
            F1 = eye3_1 + grad1
            J1 = torch.linalg.det(F1)
            J1_safe = torch.clamp(J1, min=0.05)
            barrier1 = 1.0e5 * torch.sum(torch.relu(0.15 - J1) ** 2)
            E_lam = torch.sum(0.5 * lam_t * (torch.log(J1_safe) ** 2) * w1[:, 0]) + barrier1

            # 3D contact on curved gyral PAC surface
            x_top = coords_t[top_nodes_t] + u_nodes[top_nodes_t]
            rel = x_top - p_tip.view(1, 3)
            s_ax = torch.matmul(rel, n_up)
            r_perp_vec = rel - s_ax.unsqueeze(1) * n_up.view(1, 3)
            r_perp = torch.sqrt(torch.sum(r_perp_vec ** 2, dim=1) + 1e-10)
            s_cone = torch.clamp((r_perp - 0.002) / tan_b, min=0.0)
            in_foot = torch.sigmoid((0.052 - r_perp) * 130.0)
            gap_ax = torch.clamp(s_ax - s_cone, min=0.0) * in_foot
            E_pen = 0.5 * 950.0 * torch.sum(gap_ax ** 2) + 0.5 * 140.0 * torch.sum(tip_grip_w * (r_perp ** 2))

            loss = E_mu + E_lam + E_pen
            loss.backward()
            return loss

        optimizer = torch.optim.LBFGS(
            [u_free], lr=0.45, max_iter=32, tolerance_grad=1e-5, tolerance_change=1e-7, line_search_fn="strong_wolfe"
        )
        optimizer.step(_closure)

    with torch.no_grad():
        u_full = torch.zeros(len(coords) * 3, device=device, dtype=dtype)
        u_full[free_idx] = u_free
        u_nodes = u_full.view(-1, 3)
        ue = u_nodes[elems_t]
        grad1 = torch.einsum("eai,eaj->eij", ue, dN1[:, 0, :, :])
        F1 = eye3_1 + grad1
        J1 = torch.linalg.det(F1)
        min_J = float(torch.min(J1).item())
        invFT = torch.linalg.inv(F1).transpose(-2, -1)
        P1 = mu_t.view(-1, 1, 1) * (F1 - invFT) + (lam_t * torch.log(J1)).view(-1, 1, 1) * invFT
        sig = torch.matmul(P1, F1.transpose(-2, -1)) / J1.view(-1, 1, 1)
        s00, s11, s22 = sig[:, 0, 0], sig[:, 1, 1], sig[:, 2, 2]
        s01, s02, s12 = sig[:, 0, 1], sig[:, 0, 2], sig[:, 1, 2]
        vm = torch.sqrt(0.5 * ((s00 - s11) ** 2 + (s11 - s22) ** 2 + (s22 - s00) ** 2) + 3.0 * (s01 ** 2 + s02 ** 2 + s12 ** 2))
        vm_np = vm.cpu().numpy()
        s02_np = torch.abs(s02).cpu().numpy()
        u_np = u_nodes.cpu().numpy()

    elapsed_s = time.time() - t0
    top_x = coords[top_nodes_np, 0]
    top_disp_n = np.sum(-u_np[top_nodes_np] * n_gyrus[None, :], axis=1) * 1000.0
    max_dimple = float(np.max(top_disp_n))
    pos_skew = float(np.max(top_disp_n[(top_x > 0.03) & (top_x < 0.25)]))
    neg_skew = float(np.max(top_disp_n[(top_x < -0.03) & (top_x > -0.25)]))

    ves_mask = region_np == 2
    pia_mask = region_np == 1
    ctx_mask = (region_np == 0) | (region_np == 3)

    return {
        "alignment_mode": "0deg_normal_with_gimbal" if use_gimbal else "14deg_oblique_no_gimbal",
        "solve_time_s": round(elapsed_s, 3),
        "min_jacobian_det": round(min_J, 4),
        "max_normal_dimple_um": round(max_dimple, 2),
        "dimple_skew_asymmetry_um": round(abs(pos_skew - neg_skew), 2),
        "peak_pac_vm_kpa": round(float(np.max(vm_np[pia_mask])), 2),
        "peak_cortex_vm_kpa": round(float(np.max(vm_np[ctx_mask])), 2),
        "peak_lateral_shear_xz_kpa": round(float(np.max(s02_np)), 2),
        "penetrating_arteriole_peak_vm_kpa": round(float(np.max(vm_np[ves_mask])), 3),
        "penetrating_arteriole_mean_vm_kpa": round(float(np.mean(vm_np[ves_mask])), 4),
        "u_nodes": u_np,
        "vm_elems": vm_np,
    }


def main():
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    coords, elems, mu_np, lam_np, region_np = build_folded_cortex_3d_mesh()
    print(f"[Realistic Folded-Cortex 3D FEM] Device={gpu_name} | H8={len(elems)} | DOFs={len(coords)*3}")

    res_g = solve_folded_cortex_case(True, coords, elems, mu_np, lam_np, region_np, device)
    print(f"  With Gimbal (0 deg rel):  dimple={res_g['max_normal_dimple_um']} um, skew={res_g['dimple_skew_asymmetry_um']} um, art_vm={res_g['penetrating_arteriole_peak_vm_kpa']} kPa, minJ={res_g['min_jacobian_det']}, t={res_g['solve_time_s']}s")

    res_ng = solve_folded_cortex_case(False, coords, elems, mu_np, lam_np, region_np, device)
    print(f"  No Gimbal (14 deg slope): dimple={res_ng['max_normal_dimple_um']} um, skew={res_ng['dimple_skew_asymmetry_um']} um, art_vm={res_ng['penetrating_arteriole_peak_vm_kpa']} kPa, minJ={res_ng['min_jacobian_det']}, t={res_ng['solve_time_s']}s")

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if use_cuda else 0.0
    os.makedirs("outputs", exist_ok=True)
    summary = {
        "device": gpu_name,
        "cuda_used": bool(use_cuda),
        "gyral_slope_deg": 14.0,
        "num_h8_elements": int(len(elems)),
        "num_nodes": int(len(coords)),
        "num_dofs": int(len(coords) * 3),
        "peak_vram_mb": peak_vram_mb,
        "with_gimbal_normal": {k: v for k, v in res_g.items() if k not in ("u_nodes", "vm_elems")},
        "without_gimbal_14deg": {k: v for k, v in res_ng.items() if k not in ("u_nodes", "vm_elems")},
    }
    with open("outputs/gpu_realistic_cortex_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    np.savez_compressed(
        "outputs/gpu_realistic_cortex_field.npz",
        coords=coords,
        elems=elems,
        region=region_np,
        u_gimbal=res_g["u_nodes"].astype(np.float32),
        vm_gimbal=res_g["vm_elems"].astype(np.float32),
        u_nogimbal=res_ng["u_nodes"].astype(np.float32),
        vm_nogimbal=res_ng["vm_elems"].astype(np.float32),
    )
    print(f"[Realistic Folded-Cortex 3D FEM] Peak VRAM={peak_vram_mb} MB")


if __name__ == "__main__":
    main()
