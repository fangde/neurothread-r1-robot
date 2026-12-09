"""
NeuroThread-R1: 1D Beam Finite Element Analysis for Needle Buckling & Deflection
================================================================================
Hermite Cubic Euler-Bernoulli Beam FEM with exact elastic stiffness matrix K_e
and geometric stiffness matrix K_g (eigenvalue problem: K_e phi = P_cr K_g phi).

Verifies:
  1. Analytical Euler buckling benchmark (< 0.05% error for cantilever & clamped-pinned).
  2. Bare 4x16 um Polyimide thread buckling load vs pial puncture force (proving
     flexible threads cannot self-insert without a shuttle needle).
  3. Unsupported W-25Re tapered needle (Ø40 -> Ø24 um, L = 6.0 mm) vs
     Pincher-supported W-25Re tapered needle (L_eff = 2.4 mm + collar lateral spring).
  4. Lateral tip deflection under 5-degree off-normal pial contact during dimpling.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.linalg import eigh


def _hermite_ke_kg(EI: float, L: float) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 4x4 Euler-Bernoulli elastic and geometric stiffness matrices for a beam element."""
    Ke = (EI / (L ** 3)) * np.array([
        [12.0, 6.0 * L, -12.0, 6.0 * L],
        [6.0 * L, 4.0 * L * L, -6.0 * L, 2.0 * L * L],
        [-12.0, -6.0 * L, 12.0, -6.0 * L],
        [6.0 * L, 2.0 * L * L, -6.0 * L, 4.0 * L * L],
    ], dtype=np.float64)

    Kg = (1.0 / (30.0 * L)) * np.array([
        [36.0, 3.0 * L, -36.0, 3.0 * L],
        [3.0 * L, 4.0 * L * L, -3.0 * L, -1.0 * L * L],
        [-36.0, -3.0 * L, 36.0, -3.0 * L],
        [3.0 * L, -1.0 * L * L, -3.0 * L, 4.0 * L * L],
    ], dtype=np.float64)
    return Ke, Kg


def solve_beam_buckling_fem(
    node_x_mm: np.ndarray,
    EI_elem_n_mm2: np.ndarray,
    fixed_dofs: List[int],
    spring_dofs: List[Tuple[int, float]] | None = None,
    n_modes: int = 3,
) -> Dict:
    """
    Solve generalized eigenvalue buckling problem: Ke * phi = P_cr * Kg * phi.
    Units: Length in mm, Force in N (converted to mN on output), EI in N*mm^2.
    """
    nn = len(node_x_mm)
    ne = nn - 1
    ndof = 2 * nn
    Ke = np.zeros((ndof, ndof), dtype=np.float64)
    Kg = np.zeros((ndof, ndof), dtype=np.float64)

    for e in range(ne):
        L = float(node_x_mm[e + 1] - node_x_mm[e])
        ke_e, kg_e = _hermite_ke_kg(float(EI_elem_n_mm2[e]), L)
        dofs = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
        for a in range(4):
            for b in range(4):
                Ke[dofs[a], dofs[b]] += ke_e[a, b]
                Kg[dofs[a], dofs[b]] += kg_e[a, b]

    if spring_dofs:
        for dof, k_val in spring_dofs:
            Ke[dof, dof] += k_val

    free = np.setdiff1d(np.arange(ndof), np.asarray(fixed_dofs, dtype=np.int64))
    Ke_ff = Ke[np.ix_(free, free)]
    Kg_ff = Kg[np.ix_(free, free)]

    eigvals, eigvecs = eigh(Ke_ff, Kg_ff)
    pos = np.where(eigvals > 1e-15)[0]
    eigvals = eigvals[pos][:n_modes]
    eigvecs = eigvecs[:, pos][:, :n_modes]

    modes_w = []
    for m in range(len(eigvals)):
        full = np.zeros(ndof)
        full[free] = eigvecs[:, m]
        w = full[0::2]
        w = w / max(1e-12, np.max(np.abs(w)))
        modes_w.append(w)

    return {
        "p_cr_n": [float(v) for v in eigvals],
        "p_cr_mn": [float(v * 1000.0) for v in eigvals],
        "modes_w": np.asarray(modes_w),
        "Ke": Ke,
        "free": free,
    }


def needle_diameter_profile_mm(x_from_base_mm: np.ndarray, total_len_mm: float = 6.0) -> np.ndarray:
    """
    Tapered W-25Re needle profile:
      - Proximal shank (0 to total_len - 4.2 mm): Ø40 um
      - Taper zone (0.7 mm transition): Ø40 um -> Ø24 um
      - Distal etched tip (last 3.5 mm): Ø24 um
    """
    d_prox = 0.040
    d_dist = 0.024
    x_tip = total_len_mm
    x_taper_end = max(0.0, x_tip - 3.5)
    x_taper_start = max(0.0, x_taper_end - 0.7)
    d = np.full_like(x_from_base_mm, d_dist, dtype=np.float64)
    d = np.where(x_from_base_mm <= x_taper_start, d_prox, d)
    mask_taper = (x_from_base_mm > x_taper_start) & (x_from_base_mm < x_taper_end)
    if np.any(mask_taper):
        s = (x_from_base_mm[mask_taper] - x_taper_start) / max(1e-9, x_taper_end - x_taper_start)
        d[mask_taper] = d_prox + (d_dist - d_prox) * s
    return d


def run_buckling_benchmark() -> Dict:
    """Verify Hermite beam FEM against exact analytical Euler buckling formulas."""
    E_gpa = 430.0
    E_n_mm2 = E_gpa * 1e3  # 1 GPa = 1e3 N/mm^2
    d_mm = 0.024
    I_mm4 = math.pi * (d_mm ** 4) / 64.0
    EI = E_n_mm2 * I_mm4
    L = 3.0
    ne = 60
    x = np.linspace(0.0, L, ne + 1)
    EI_arr = np.full(ne, EI)

    # Case 1: Cantilever (fixed at x=0: w0=0, theta0=0; free tip), K = 2.0
    res_cant = solve_beam_buckling_fem(x, EI_arr, fixed_dofs=[0, 1])
    p_exact_cant_mn = (math.pi ** 2 * EI / ((2.0 * L) ** 2)) * 1000.0
    err_cant_pct = abs(res_cant["p_cr_mn"][0] - p_exact_cant_mn) / p_exact_cant_mn * 100.0

    # Case 2: Fixed-Pinned (fixed at x=0, w=0 at x=L), K = 0.6991556...
    # Exact transcendental equation tan(kL) = kL -> kL = 4.4934094579
    res_fp = solve_beam_buckling_fem(x, EI_arr, fixed_dofs=[0, 1, 2 * ne])
    p_exact_fp_mn = ((4.4934094579 ** 2) * EI / (L ** 2)) * 1000.0
    err_fp_pct = abs(res_fp["p_cr_mn"][0] - p_exact_fp_mn) / p_exact_fp_mn * 100.0

    return {
        "cantilever_fem_mn": round(res_cant["p_cr_mn"][0], 5),
        "cantilever_exact_mn": round(p_exact_cant_mn, 5),
        "cantilever_err_pct": round(err_cant_pct, 6),
        "fixed_pinned_fem_mn": round(res_fp["p_cr_mn"][0], 5),
        "fixed_pinned_exact_mn": round(p_exact_fp_mn, 5),
        "fixed_pinned_err_pct": round(err_fp_pct, 6),
        "passed": bool(err_cant_pct < 0.05 and err_fp_pct < 0.05),
    }


def run_all_buckling_analyses(puncture_force_mn: float = 0.72) -> Dict:
    """
    Run full needle buckling & lateral deflection study.
    """
    bench = run_buckling_benchmark()
    ne = 60
    E_wre_n_mm2 = 430.0e3  # 430 GPa

    # 1. Bare Polyimide Thread (4 x 16 um rectangular cross-section, E = 3.5 GPa, L = 3.0 mm)
    E_pi_n_mm2 = 3.5e3
    b_pi, h_pi = 0.016, 0.004  # weak-axis bending about thickness h=4 um
    I_pi = b_pi * (h_pi ** 3) / 12.0
    L_pi = 3.0
    x_pi = np.linspace(0.0, L_pi, ne + 1)
    res_pi = solve_beam_buckling_fem(x_pi, np.full(ne, E_pi_n_mm2 * I_pi), fixed_dofs=[0, 1])

    # 2. Unsupported W-25Re tapered needle (L = 6.0 mm, cantilevered from cartridge hub)
    L_total = 6.0
    x_n = np.linspace(0.0, L_total, ne + 1)
    x_mid = 0.5 * (x_n[:-1] + x_n[1:])
    d_mid = needle_diameter_profile_mm(x_mid, total_len_mm=L_total)
    EI_wre = E_wre_n_mm2 * (math.pi * (d_mid ** 4) / 64.0)
    res_unsup = solve_beam_buckling_fem(x_n, EI_wre, fixed_dofs=[0, 1])

    # 3. Pincher-Supported W-25Re tapered needle:
    # Sliding pincher guide collar rides down to x_pincher = 4.55 mm from hub (leaving L_eff = 1.45 mm overhang)
    # Modeled with lateral collar spring (k_collar = 2.8 N/mm) + collar guide rotational stiffness (k_rot = 0.06 N*mm/rad)
    idx_pincher = int(round(4.55 / L_total * ne))
    k_collar_n_mm = 2.80
    k_rot_collar = 0.06
    # Conservative case A: pincher collar guide ONLY (free tip before cortical contact)
    res_pincher_free = solve_beam_buckling_fem(
        x_n, EI_wre, fixed_dofs=[0, 1],
        spring_dofs=[(2 * idx_pincher, k_collar_n_mm), (2 * idx_pincher + 1, k_rot_collar)]
    )
    # Realistic case B: pincher collar guide + tip engaged in pial dimple (k_tip=0.12 N/mm)
    res_pincher_engaged = solve_beam_buckling_fem(
        x_n, EI_wre, fixed_dofs=[0, 1],
        spring_dofs=[(2 * idx_pincher, k_collar_n_mm), (2 * idx_pincher + 1, k_rot_collar), (2 * ne, 0.12)]
    )

    # 4. Sweep unsupported length L_eff from 1.2 mm to 6.0 mm (distal Ø24 um)
    sweep_L = np.linspace(1.2, 6.0, 17)
    sweep_pcr_free_mn = []
    sweep_pcr_pinned_mn = []
    I_24 = math.pi * (0.024 ** 4) / 64.0
    EI_24 = E_wre_n_mm2 * I_24
    for L_val in sweep_L:
        xs = np.linspace(0.0, float(L_val), 40)
        r_f = solve_beam_buckling_fem(xs, np.full(39, EI_24), fixed_dofs=[0, 1])
        r_p = solve_beam_buckling_fem(xs, np.full(39, EI_24), fixed_dofs=[0, 1], spring_dofs=[(2 * 39, 0.12)])
        sweep_pcr_free_mn.append(r_f["p_cr_mn"][0])
        sweep_pcr_pinned_mn.append(r_p["p_cr_mn"][0])

    # 5. Lateral tip deflection under 5-degree off-normal pial load at F = puncture_force_mn
    F_lat_n = (puncture_force_mn * 1e-3) * math.sin(math.radians(5.0))
    def _tip_deflection_um(res_obj: Dict) -> float:
        Ke_ff = res_obj["Ke"][np.ix_(res_obj["free"], res_obj["free"])]
        f_vec = np.zeros(len(res_obj["free"]))
        # Tip transverse DOF is 2*ne
        tip_local = int(np.where(res_obj["free"] == 2 * ne)[0][0])
        f_vec[tip_local] = F_lat_n
        u_ff = np.linalg.solve(Ke_ff, f_vec)
        return float(u_ff[tip_local] * 1000.0)

    defl_unsup_um = _tip_deflection_um(res_unsup)
    defl_pincher_um = _tip_deflection_um(res_pincher_free)

    pcr_pincher = res_pincher_free["p_cr_mn"][0]
    pcr_pincher_engaged = res_pincher_engaged["p_cr_mn"][0]

    return {
        "benchmark": bench,
        "puncture_force_ref_mn": round(puncture_force_mn, 4),
        "polyimide_thread_pcr_mn": round(res_pi["p_cr_mn"][0], 6),
        "polyimide_safety_factor": round(res_pi["p_cr_mn"][0] / puncture_force_mn, 5),
        "unsupported_needle_6mm_pcr_mn": round(res_unsup["p_cr_mn"][0], 3),
        "unsupported_safety_factor": round(res_unsup["p_cr_mn"][0] / puncture_force_mn, 2),
        "pincher_supported_pcr_mn": round(pcr_pincher, 3),
        "pincher_supported_safety_factor": round(pcr_pincher / puncture_force_mn, 2),
        "pincher_engaged_pcr_mn": round(pcr_pincher_engaged, 3),
        "pincher_engaged_safety_factor": round(pcr_pincher_engaged / puncture_force_mn, 2),
        "tip_deflection_5deg_unsup_um": round(defl_unsup_um, 3),
        "tip_deflection_5deg_pincher_um": round(defl_pincher_um, 3),
        "x_mm": x_n.tolist(),
        "diam_profile_um": (needle_diameter_profile_mm(x_n, L_total) * 1000.0).tolist(),
        "mode1_unsup": res_unsup["modes_w"][0].tolist(),
        "mode1_pincher": res_pincher_free["modes_w"][0].tolist(),
        "mode1_pincher_engaged": res_pincher_engaged["modes_w"][0].tolist(),
        "sweep_length_mm": sweep_L.tolist(),
        "sweep_pcr_free_mn": sweep_pcr_free_mn,
        "sweep_pcr_engaged_mn": sweep_pcr_pinned_mn,
    }


if __name__ == "__main__":
    res = run_all_buckling_analyses(puncture_force_mn=0.72)
    print("Benchmark:", res["benchmark"])
    print(f"Polyimide thread P_cr: {res['polyimide_thread_pcr_mn']} mN (SF={res['polyimide_safety_factor']}x)")
    print(f"Unsupported W-25Re 6mm P_cr: {res['unsupported_needle_6mm_pcr_mn']} mN (SF={res['unsupported_safety_factor']}x)")
    print(f"Pincher-supported W-25Re P_cr: {res['pincher_supported_pcr_mn']} mN (SF={res['pincher_supported_safety_factor']}x)")
    print(f"Pincher+dimple-engaged P_cr: {res['pincher_engaged_pcr_mn']} mN (SF={res['pincher_engaged_safety_factor']}x)")
    print(f"5-deg tip deflection: unsup={res['tip_deflection_5deg_unsup_um']} um -> pincher={res['tip_deflection_5deg_pincher_um']} um")
