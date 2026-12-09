"""
NeuroThread-R1: True 3D Nonlinear Hexahedral (H8) Hyperelastic Brain FEM on CUDA GPU
====================================================================================
Designed for execution on NVIDIA GPU (tested on `hibana` GeForce MX450 2GB & Colab T4/A100).

Formulation:
  - 3D Total Lagrangian 8-Node Hexahedral (H8) Elements (16x16x16 = 4,096 elements, 14,739 DOFs)
  - Selective Reduced Integration (SRI): 2x2x2 Gauss quadrature for shear/deviatoric energy
    and 1x1x1 centroid quadrature for volumetric (ln J)^2 energy to prevent volumetric locking.
  - Graded 3D cortical tissue block [-0.55, 0.55] x [-0.55, 0.55] x [-1.50, 0.0] mm:
      * Top 25 um Pia Mater (E = 1150 kPa, nu = 0.45)
      * Gray Matter Cortex (mu_eff = 1.828 kPa, nu = 0.465)
      * Adjacent Pial Blood Vessel Wall at x in [0.14, 0.21] mm, z in [-0.08, 0.0] mm
        (150 um vascular keep-out margin, E_vessel = 450 kPa, nu = 0.45)
  - Compares two 3D surgical alignment cases during cortical indentation (0.18 mm depth):
      Case A: 0 deg Normal Insertion (With 2-Axis Cortical Gimbal)
      Case B: 15 deg Oblique Insertion toward adjacent vessel (Without Gimbal)
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, Tuple

import numpy as np
import torch


def build_graded_3d_hex_mesh(
    nx: int = 16, ny: int = 16, nz: int = 16,
    half_xy: float = 0.55, depth_z: float = 1.50, pia_h: float = 0.025,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build graded 3D H8 mesh centered at (0, 0, 0)."""
    def _graded_1d(n_half: int, lim: float) -> np.ndarray:
        s = np.linspace(0.0, 1.0, n_half + 1)
        pos = lim * (0.35 * s + 0.65 * (s ** 1.55))
        return np.concatenate([-pos[::-1][:-1], pos])

    xs = _graded_1d(nx // 2, half_xy)
    ys = _graded_1d(ny // 2, half_xy)
    s_z = np.linspace(0.0, 1.0, nz)
    z_sub = -pia_h - (depth_z - pia_h) * (0.35 * s_z[1:] + 0.65 * (s_z[1:] ** 1.55))
    zs = np.concatenate([[0.0, -pia_h], z_sub])

    XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()]).astype(np.float64)

    nnx, nny, nnz = len(xs), len(ys), len(zs)
    elems = []
    mu_list = []
    lam_list = []
    region_list = []  # 0: cortex, 1: pia, 2: adjacent pial vessel

    def _mu_lam(E_kpa: float, nu: float) -> Tuple[float, float]:
        mu = E_kpa / (2.0 * (1.0 + nu))
        lam = E_kpa * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return mu, lam

    mu_pia, lam_pia = _mu_lam(1150.0, 0.45)
    mu_gray = 1.20 * 1.5231  # 1.8277 kPa at 2 mm/s viscoelastic rate
    nu_gray = 0.465
    lam_gray = 2.0 * mu_gray * nu_gray / (1.0 - 2.0 * nu_gray)
    mu_ves, lam_ves = _mu_lam(450.0, 0.45)

    def _nid(ix: int, iy: int, iz: int) -> int:
        return (ix * nny + iy) * nnz + iz

    for ix in range(nnx - 1):
        for iy in range(nny - 1):
            for iz in range(nnz - 1):
                # Standard right-handed H8 node order: (-1,-1,-1)..(+1,+1,+1)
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
                cz = 0.5 * (zs[iz] + zs[iz + 1])

                if (0.135 <= cx <= 0.225) and (abs(cy) <= 0.35) and (cz >= -0.09):
                    mu_list.append(mu_ves)
                    lam_list.append(lam_ves)
                    region_list.append(2)
                elif cz >= -pia_h - 1e-9:
                    mu_list.append(mu_pia)
                    lam_list.append(lam_pia)
                    region_list.append(1)
                else:
                    mu_list.append(mu_gray)
                    lam_list.append(lam_gray)
                    region_list.append(0)

    return (
        coords,
        np.asarray(elems, dtype=np.int64),
        np.asarray(mu_list, dtype=np.float64),
        np.asarray(lam_list, dtype=np.float64),
        np.asarray(region_list, dtype=np.int64),
    )


def _h8_shape_grads(xi: float, eta: float, zeta: float) -> Tuple[np.ndarray, np.ndarray]:
    signs = np.array([
        [-1, -1, -1], [+1, -1, -1], [+1, +1, -1], [-1, +1, -1],
        [-1, -1, +1], [+1, -1, +1], [+1, +1, +1], [-1, +1, +1],
    ], dtype=np.float64)
    N = 0.125 * (1 + signs[:, 0] * xi) * (1 + signs[:, 1] * eta) * (1 + signs[:, 2] * zeta)
    dN = np.zeros((8, 3), dtype=np.float64)
    dN[:, 0] = 0.125 * signs[:, 0] * (1 + signs[:, 1] * eta) * (1 + signs[:, 2] * zeta)
    dN[:, 1] = 0.125 * (1 + signs[:, 0] * xi) * signs[:, 1] * (1 + signs[:, 2] * zeta)
    dN[:, 2] = 0.125 * (1 + signs[:, 0] * xi) * (1 + signs[:, 1] * eta) * signs[:, 2]
    return N, dN


def precompute_3d_sri(coords: np.ndarray, elems: np.ndarray, device: torch.device, dtype: torch.dtype):
    """Precompute dN/dX and reference weights for 2x2x2 (deviatoric) and 1x1x1 (volumetric)."""
    Xe = coords[elems]  # (ne, 8, 3)
    ne = len(elems)
    gp = 1.0 / math.sqrt(3.0)
    pts8 = [(sx * gp, sy * gp, sz * gp) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]

    def _build(pts, wt):
        nq = len(pts)
        dNdX = np.zeros((ne, nq, 8, 3), dtype=np.float64)
        wV = np.zeros((ne, nq), dtype=np.float64)
        for q, (xi, eta, zeta) in enumerate(pts):
            _, dN_xi = _h8_shape_grads(xi, eta, zeta)
            Jmat = np.einsum("eai,aj->eij", Xe, dN_xi)  # (ne, 3, 3)
            detJ = np.linalg.det(Jmat)
            if np.any(detJ <= 0):
                raise RuntimeError(f"Negative 3D ref detJ={detJ.min()}")
            invJ = np.linalg.inv(Jmat)
            dNdX[:, q, :, :] = np.einsum("aj,ejk->eak", dN_xi, invJ)
            wV[:, q] = detJ * wt
        return (
            torch.tensor(dNdX, device=device, dtype=dtype),
            torch.tensor(wV, device=device, dtype=dtype),
        )

    dN8, w8 = _build(pts8, 1.0)
    dN1, w1 = _build([(0.0, 0.0, 0.0)], 8.0)
    return dN8, w8, dN1, w1


def solve_3d_case(
    tilt_deg: float,
    coords: np.ndarray,
    elems: np.ndarray,
    mu_np: np.ndarray,
    lam_np: np.ndarray,
    region_np: np.ndarray,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Dict:
    """Solve 3D nonlinear indentation at tilt_deg using CUDA batched Total Lagrangian energy + L-BFGS."""
    t_start = time.time()
    dN8, w8, dN1, w1 = precompute_3d_sri(coords, elems, device, dtype)
    elems_t = torch.tensor(elems, device=device, dtype=torch.long)
    coords_t = torch.tensor(coords, device=device, dtype=dtype)
    mu_t = torch.tensor(mu_np, device=device, dtype=dtype)
    lam_t = torch.tensor(lam_np, device=device, dtype=dtype)

    # Boundary: bottom z = -1.50 fixed (ux=uy=uz=0), outer |x|, |y| = 0.55 fixed laterally
    z_min = coords[:, 2].min()
    xy_max = max(abs(coords[:, 0]).max(), abs(coords[:, 1]).max())
    is_bot = np.abs(coords[:, 2] - z_min) < 1e-6
    is_side = (np.abs(np.abs(coords[:, 0]) - xy_max) < 1e-6) | (np.abs(np.abs(coords[:, 1]) - xy_max) < 1e-6)
    free_mask_np = np.ones((len(coords), 3), dtype=bool)
    free_mask_np[is_bot, :] = False
    free_mask_np[is_side, 0] = False
    free_mask_np[is_side, 1] = False
    free_idx = torch.tensor(np.where(free_mask_np.ravel())[0], device=device, dtype=torch.long)

    # Top pia nodes eligible for needle contact
    top_nodes_np = np.where(np.abs(coords[:, 2]) < 1e-6)[0]
    top_nodes_t = torch.tensor(top_nodes_np, device=device, dtype=torch.long)
    top_ref_r = torch.sqrt(coords_t[top_nodes_t, 0] ** 2 + coords_t[top_nodes_t, 1] ** 2)
    tip_grip_w = torch.sigmoid((0.032 - top_ref_r) * 160.0)

    # Needle geometry: Ø24 um shaft (R = 0.012 mm), 12 deg bevel, entering at (0,0,0)
    theta = math.radians(tilt_deg)
    # Unit vector along needle pointing INTO brain (+z_local along shaft upward -> axis u_vec pointing up)
    n_up = torch.tensor([-math.sin(theta), 0.0, math.cos(theta)], device=device, dtype=dtype)
    r_shaft = 0.012
    tan_b = math.tan(math.radians(12.0))
    k_contact = 1600.0  # mN/mm

    u_free = torch.zeros(len(free_idx), device=device, dtype=dtype, requires_grad=True)
    eye3 = torch.eye(3, device=device, dtype=dtype).view(1, 1, 3, 3)
    eye3_1 = torch.eye(3, device=device, dtype=dtype).view(1, 3, 3)

    # 6 incremental depth steps up to 0.18 mm vertical penetration
    depths = [0.03, 0.06, 0.09, 0.12, 0.15, 0.18]
    last_J_min = 1.0

    for d_mm in depths:
        p_tip = torch.tensor([d_mm * math.tan(theta), 0.0, -d_mm], device=device, dtype=dtype)

        def _closure():
            optimizer.zero_grad()
            u_full = torch.zeros(len(coords) * 3, device=device, dtype=dtype)
            u_full[free_idx] = u_free
            u_nodes = u_full.view(-1, 3)
            ue = u_nodes[elems_t]  # (ne, 8, 3)

            # 2x2x2 deviatoric part
            grad8 = torch.einsum("eai,eqaj->eqij", ue, dN8)  # (ne, 8, 3, 3)
            F8 = eye3 + grad8
            J8 = torch.linalg.det(F8)
            min_j8 = torch.min(J8).item()
            if min_j8 <= 0.06:
                return torch.tensor(1e9 + (0.06 - min_j8) * 1e6, device=device, dtype=dtype)
            I1_8 = torch.sum(F8 * F8, dim=(-2, -1))
            W_mu = 0.5 * mu_t.view(-1, 1) * (I1_8 - 3.0 - 2.0 * torch.log(J8))
            E_mu = torch.sum(W_mu * w8)

            # 1x1x1 volumetric part
            grad1 = torch.einsum("eai,eaj->eij", ue, dN1[:, 0, :, :])
            F1 = eye3_1 + grad1
            J1 = torch.linalg.det(F1)
            min_j1 = torch.min(J1).item()
            if min_j1 <= 0.06:
                return torch.tensor(1e9 + (0.06 - min_j1) * 1e6, device=device, dtype=dtype)
            W_lam = 0.5 * lam_t * (torch.log(J1) ** 2)
            E_lam = torch.sum(W_lam * w1[:, 0])

            # 3D Needle-Cone Unilateral Axial Indentation Penalty + Tip Stiction on top pia surface
            x_top = coords_t[top_nodes_t] + u_nodes[top_nodes_t]
            rel = x_top - p_tip.view(1, 3)
            s_ax = torch.matmul(rel, n_up)  # axial distance along needle above tip
            r_perp_vec = rel - s_ax.unsqueeze(1) * n_up.view(1, 3)
            r_perp = torch.sqrt(torch.sum(r_perp_vec ** 2, dim=1) + 1e-10)
            s_cone = torch.clamp((r_perp - 0.002) / tan_b, min=0.0)
            in_foot = torch.sigmoid((0.048 - r_perp) * 140.0)
            gap_ax = torch.clamp(s_ax - s_cone, min=0.0) * in_foot
            # Tangential stiction at bevel tip prevents unphysical sideways slip in oblique insertion
            E_pen = 0.5 * 950.0 * torch.sum(gap_ax ** 2) + 0.5 * 120.0 * torch.sum(tip_grip_w * (r_perp ** 2))

            loss = E_mu + E_lam + E_pen
            loss.backward()
            return loss

        optimizer = torch.optim.LBFGS(
            [u_free], lr=0.8, max_iter=35, tolerance_grad=1e-5, tolerance_change=1e-7, line_search_fn="strong_wolfe"
        )
        optimizer.step(_closure)

    # Evaluate final 3D Cauchy Stress & Jacobian on GPU
    with torch.no_grad():
        u_full = torch.zeros(len(coords) * 3, device=device, dtype=dtype)
        u_full[free_idx] = u_free
        u_nodes = u_full.view(-1, 3)
        ue = u_nodes[elems_t]
        grad1 = torch.einsum("eai,eaj->eij", ue, dN1[:, 0, :, :])
        F1 = eye3_1 + grad1
        J1 = torch.linalg.det(F1)
        last_J_min = float(torch.min(J1).item())
        invFT = torch.linalg.inv(F1).transpose(-2, -1)
        P1 = mu_t.view(-1, 1, 1) * (F1 - invFT) + (lam_t * torch.log(J1)).view(-1, 1, 1) * invFT
        sig = torch.matmul(P1, F1.transpose(-2, -1)) / J1.view(-1, 1, 1)
        s00, s11, s22 = sig[:, 0, 0], sig[:, 1, 1], sig[:, 2, 2]
        s01, s02, s12 = sig[:, 0, 1], sig[:, 0, 2], sig[:, 1, 2]
        vm = torch.sqrt(0.5 * ((s00 - s11) ** 2 + (s11 - s22) ** 2 + (s22 - s00) ** 2) + 3.0 * (s01 ** 2 + s02 ** 2 + s12 ** 2))

        vm_np = vm.cpu().numpy()
        s02_np = torch.abs(s02).cpu().numpy()
        u_np = u_nodes.cpu().numpy()

    elapsed_s = time.time() - t_start
    cortex_mask = region_np == 0
    pia_mask = region_np == 1
    vessel_mask = region_np == 2

    # Compute top surface z-displacement asymmetry (x > 0 vs x < 0 near needle)
    top_x = coords[top_nodes_np, 0]
    top_uz = u_np[top_nodes_np, 2] * 1000.0
    max_dimple_um = float(-np.min(top_uz))
    pos_x_dimple = float(-np.min(top_uz[(top_x > 0.02) & (top_x < 0.25)]))
    neg_x_dimple = float(-np.min(top_uz[(top_x < -0.02) & (top_x > -0.25)]))

    return {
        "tilt_deg": tilt_deg,
        "solve_time_s": round(elapsed_s, 3),
        "min_jacobian_det": round(last_J_min, 4),
        "max_dimple_um": round(max_dimple_um, 2),
        "dimple_asymmetry_um": round(pos_x_dimple - neg_x_dimple, 2),
        "peak_cortex_vm_kpa": round(float(np.max(vm_np[cortex_mask])), 2),
        "peak_pia_vm_kpa": round(float(np.max(vm_np[pia_mask])), 2),
        "peak_lateral_shear_xz_kpa": round(float(np.max(s02_np[cortex_mask | pia_mask])), 2),
        "adjacent_vessel_peak_vm_kpa": round(float(np.max(vm_np[vessel_mask])), 3),
        "adjacent_vessel_mean_vm_kpa": round(float(np.mean(vm_np[vessel_mask])), 4),
        "u_nodes": u_np,
        "vm_elems": vm_np,
        "shear_xz_elems": s02_np,
    }


def main():
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    coords, elems, mu_np, lam_np, region_np = build_graded_3d_hex_mesh(nx=16, ny=16, nz=16)
    print(f"[GPU 3D FEM] Device={gpu_name} | Elements={len(elems)} H8 | Nodes={len(coords)} | DOFs={len(coords)*3}")

    res_0 = solve_3d_case(0.0, coords, elems, mu_np, lam_np, region_np, device, dtype=torch.float32)
    print(f"  Case A (0 deg Normal):  vessel_vm={res_0['adjacent_vessel_peak_vm_kpa']} kPa, shear_xz={res_0['peak_lateral_shear_xz_kpa']} kPa, minJ={res_0['min_jacobian_det']}, t={res_0['solve_time_s']}s")

    res_15 = solve_3d_case(15.0, coords, elems, mu_np, lam_np, region_np, device, dtype=torch.float32)
    print(f"  Case B (15 deg Oblique): vessel_vm={res_15['adjacent_vessel_peak_vm_kpa']} kPa, shear_xz={res_15['peak_lateral_shear_xz_kpa']} kPa, minJ={res_15['min_jacobian_det']}, t={res_15['solve_time_s']}s")

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if use_cuda else 0.0
    vessel_stress_ratio = round(
        res_15["adjacent_vessel_peak_vm_kpa"] / max(1e-6, res_0["adjacent_vessel_peak_vm_kpa"]), 2
    )

    os.makedirs("outputs", exist_ok=True)
    summary = {
        "device": gpu_name,
        "cuda_used": bool(use_cuda),
        "num_h8_elements": int(len(elems)),
        "num_nodes": int(len(coords)),
        "num_dofs": int(len(coords) * 3),
        "peak_vram_mb": peak_vram_mb,
        "normal_0deg": {k: v for k, v in res_0.items() if k not in ("u_nodes", "vm_elems", "shear_xz_elems")},
        "oblique_15deg": {k: v for k, v in res_15.items() if k not in ("u_nodes", "vm_elems", "shear_xz_elems")},
        "gimbal_vessel_stress_reduction_ratio": vessel_stress_ratio,
    }
    with open("outputs/gpu_3d_fem_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    np.savez_compressed(
        "outputs/gpu_3d_fem_field.npz",
        coords=coords,
        elems=elems,
        region=region_np,
        u_0=res_0["u_nodes"].astype(np.float32),
        vm_0=res_0["vm_elems"].astype(np.float32),
        shear_0=res_0["shear_xz_elems"].astype(np.float32),
        u_15=res_15["u_nodes"].astype(np.float32),
        vm_15=res_15["vm_elems"].astype(np.float32),
        shear_15=res_15["shear_xz_elems"].astype(np.float32),
    )
    print(f"[GPU 3D FEM] Saved outputs/gpu_3d_fem_results.json & npz (Peak VRAM={peak_vram_mb} MB)")


if __name__ == "__main__":
    main()
