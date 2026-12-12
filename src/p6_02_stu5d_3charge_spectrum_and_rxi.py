"""
Gate P6-02: Full 2D (r, theta) 32-Component Bosonic Spectrum, 4-Parameter (xi_g, xi_{A_1..3})
Covariant DeWitt Gauge Invariance, Multi-Benchmark SL(2,R) Verification, 2D FKS Dilaton
Gapping, and Cross-Dimensional n_tau = 3 PT-EP / BF-Bound Continuum Audit.

Sub-Gates:
  P6-02A: Full 2D 32-comp SL(2,R) tensor zero mode (n_tau = 2) on Benchmark A
          (Real Near-BPS T_H = 3e-3, 1e-3, 3e-4 & Complex SUSY Wu Saddle T_H = 1e-3, 3e-4),
          3-grid convergence (24x8 -> 28x10 -> 34x12), and Benchmarks B & C cross-validation
          against zero-free-parameter NHEG/BHIT predictions (Gate P6-04).
  P6-02B: 5-Corner 4-Parameter R_xi = (xi_g, xi_{A_1}, xi_{A_2}, xi_{A_3}) in [0.4, 2.5]^4
          strict gauge-invariance audit on both n_tau = 2 (SL(2,R) tensor zero mode) and
          n_tau = 1 (coupled FKS dilaton-vector & throat modes), contrasting physical invariance
          against the 6.25x (+525% from 0.4 to 2.5) shift of pure-gauge ghosts.
  P6-02C: 2D Rotating Real Near-BPS vs. Complexified SUSY Wu Saddle n_tau = 1 spectrum
          confirming strictly positive Re(lam) > 0 for all dilaton-dominated modes (2D FKS gapping).
  P6-02D: Cross-Dimensional n_tau = 3 PT-EP & BF-bound (m_phi^2 L^2 = -4) dilaton continuum
          skepticism audit: proves the apparent 0.1378 +/- 0.0106i pair at r0=0.06 is a pure
          dilaton box-continuum crossing artifact (vanishing cleanly to real 0.1413 at r0=0.12)
          and confirms zero genuine PT-EP bubbles below the AdS5 vector continuum edge lam = 1.

Usage:
  python3 src/p6_02_stu5d_3charge_spectrum_and_rxi.py [--fast] [--no-write]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import numpy as np

SRC_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = SRC_DIR.parent / "data"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from p6_00_stu5d_dewitt_core import (
    STU5DGeometry,
    find_bps_stu_benchmark,
    find_complex_susy_saddle_stu,
    find_real_near_bps_stu,
    solve_stu32_sector,
)


def _pick_tensor_mode(modes: list[dict], B_cut: float = 0.02):
    """Select the physical SL(2,R) tensor zero mode (h_frac > 0.90, phi_frac < 0.01, B_res < B_cut)."""
    cands = [m for m in modes if m["B_res"] < B_cut and m["h_frac"] > 0.90 and m["phi_frac"] < 0.01 and m["lam"].real > 0.0]
    if not cands:
        cands = [m for m in modes if m["B_res"] < 0.05 and m["h_frac"] > 0.80]
    cands.sort(key=lambda m: abs(m["lam"]))
    return cands[0]


def _pack_mode(m: dict, T_H: float):
    l = m["lam"]
    return {
        "lam": [float(l.real), float(l.imag)],
        "abs_lam": float(abs(l)),
        "lam_re_over_T": float(l.real / T_H),
        "abs_lam_over_T": float(abs(l) / T_H),
        "B_res": float(m["B_res"]),
        "h_frac": float(m["h_frac"]),
        "a_frac": [float(x) for x in m["a_frac"]],
        "phi_frac": float(m["phi_frac"]),
        "tr_ratio": float(m["tr_ratio"]),
    }


def run_gate_p6_02(write_json: bool = True, fast: bool = False):
    print("=" * 78)
    print("GATE P6-02: Full 2D 32-Comp Spectrum, 4-Param R_xi & n_tau=3 PT-EP Audit")
    print("=" * 78)

    # Load exact analytic predictions from Gate P6-04 if available
    p4_path = DATA_DIR / "gate_p6_04_nheg_bhit_analytic.json"
    p4_preds = {}
    if p4_path.exists():
        d4 = json.loads(p4_path.read_text())
        for k, b in d4["benchmarks"].items():
            p4_preds[k] = float(b["pred_ten2_exact"])
    else:
        p4_preds = {"A_primary": 69.8571, "B_large_horizon": 60.8993, "C_equal_spin_clp": 67.6701}

    bpsA = find_bps_stu_benchmark(a=0.20, b=0.35, d1=0.55, d2=0.70, g=1.0)
    bpsB = find_bps_stu_benchmark(a=0.25, b=0.40, d1=0.65, d2=0.80, g=1.0)
    bpsC = find_bps_stu_benchmark(a=0.28, b=0.28, d1=0.50, d2=0.65, g=1.0)

    # ------------------------------------------------------------------
    # Sub-Gate P6-02A: Full 2D 32-Comp SL(2,R) Tensor Zero Mode (n_tau = 2)
    # ------------------------------------------------------------------
    print("[1/4] Sub-Gate P6-02A: 2D 32-Comp SL(2,R) Tensor Zero Mode (Benchmarks A, B, C & Complex SUSY):")
    Ny_std, Nth_std = (26, 8) if fast else (32, 10)
    T_list_real = [1e-3] if fast else [3e-3, 1e-3, 3e-4]
    T_list_cpx = [1e-3] if fast else [1e-3, 3e-4]

    benchA_real_scan = []
    for T_t in T_list_real:
        nb = find_real_near_bps_stu(T_t, bpsA)
        bh = STU5DGeometry(nb["m"], nb["a"], nb["b"], nb["d1"], nb["d2"], nb["d3"], nb["rp"], signature="euclidean")
        r0_t = 10.0 * T_t  # matched throat scale (0.03, 0.01, 0.003)
        res = solve_stu32_sector(bh, n_tau=2, Ny=Ny_std, Nth=Nth_std, r0=r0_t, n_eigs=10, sigma=p4_preds["A_primary"] * T_t, solve_ghost=False)
        m0 = _pick_tensor_mode(res["modes"])
        pm = _pack_mode(m0, T_t)
        rel_ana = abs(pm["lam_re_over_T"] - p4_preds["A_primary"]) / p4_preds["A_primary"]
        pm["T_H"] = T_t
        pm["r0"] = r0_t
        pm["grid"] = [Ny_std, Nth_std]
        pm["rel_err_vs_analytic"] = rel_ana
        benchA_real_scan.append(pm)
        print(
            f"      BenchA Real    T={T_t:.0e} ({Ny_std}x{Nth_std}, r0={r0_t:.3f}): "
            f"lam/T={pm['lam_re_over_T']:.4f} vs ana {p4_preds['A_primary']:.4f} ({rel_ana:.3%}) | "
            f"B={pm['B_res']:.2e} | h={pm['h_frac']:.4f} p={pm['phi_frac']:.2e}"
        )
        assert rel_ana < 0.01 and pm["h_frac"] > 0.99 and pm["B_res"] < 5e-3

    benchA_cpx_scan = []
    for T_t in T_list_cpx:
        cs = find_complex_susy_saddle_stu(T_t, bpsA, sign_imag=+1.0)
        bh = STU5DGeometry(cs["m"], cs["a"], cs["b"], cs["d1"], cs["d2"], cs["d3"], cs["rp"], signature="euclidean")
        r0_t = 10.0 * T_t
        res = solve_stu32_sector(bh, n_tau=2, Ny=Ny_std, Nth=Nth_std, r0=r0_t, n_eigs=10, sigma=p4_preds["A_primary"] * T_t, solve_ghost=False)
        m0 = _pick_tensor_mode(res["modes"])
        pm = _pack_mode(m0, T_t)
        rel_ana = abs(pm["lam_re_over_T"] - p4_preds["A_primary"]) / p4_preds["A_primary"]
        pm["T_H"] = T_t
        pm["r0"] = r0_t
        pm["grid"] = [Ny_std, Nth_std]
        pm["rel_err_vs_analytic"] = rel_ana
        benchA_cpx_scan.append(pm)
        print(
            f"      BenchA Complex T={T_t:.0e} ({Ny_std}x{Nth_std}, r0={r0_t:.3f}): "
            f"lam/T={pm['lam_re_over_T']:.4f}{pm['lam'][1]/T_t:+.4f}i vs ana {p4_preds['A_primary']:.4f} ({rel_ana:.3%}) | "
            f"B={pm['B_res']:.2e} | h={pm['h_frac']:.4f}"
        )
        assert rel_ana < 0.01 and pm["h_frac"] > 0.99 and pm["B_res"] < 5e-3

    # 3-Grid convergence on Benchmark A Real @ T_H = 1e-3
    nbA1 = find_real_near_bps_stu(1e-3, bpsA)
    bhA1 = STU5DGeometry(nbA1["m"], nbA1["a"], nbA1["b"], nbA1["d1"], nbA1["d2"], nbA1["d3"], nbA1["rp"], signature="euclidean")
    grid_conv = []
    grids_c = [(24, 8), (28, 10)] if fast else [(24, 8), (28, 10), (34, 12)]
    for Ny_c, Nth_c in grids_c:
        res = solve_stu32_sector(bhA1, n_tau=2, Ny=Ny_c, Nth=Nth_c, r0=0.01, n_eigs=8, sigma=p4_preds["A_primary"] * 1e-3, solve_ghost=False)
        m0 = _pick_tensor_mode(res["modes"])
        pm = _pack_mode(m0, 1e-3)
        pm["grid"] = [Ny_c, Nth_c]
        grid_conv.append(pm)
        print(f"      Grid conv ({Ny_c}x{Nth_c}) @ T=1e-3: lam/T={pm['lam_re_over_T']:.5f} | B={pm['B_res']:.2e}")
    conv_drift = abs(grid_conv[-1]["lam_re_over_T"] - grid_conv[-2]["lam_re_over_T"]) / grid_conv[-1]["lam_re_over_T"]
    print(f"      Multi-grid relative drift (last two grids) = {conv_drift:.2e}")
    assert conv_drift < 2e-3

    # Benchmarks B (unequal-spin larger horizon) and C (equal-spin 3-charge CLP)
    nbB1 = find_real_near_bps_stu(1e-3, bpsB)
    bhB1 = STU5DGeometry(nbB1["m"], nbB1["a"], nbB1["b"], nbB1["d1"], nbB1["d2"], nbB1["d3"], nbB1["rp"], signature="euclidean")
    resB = solve_stu32_sector(bhB1, n_tau=2, Ny=Ny_std, Nth=Nth_std, r0=0.01, n_eigs=8, sigma=p4_preds["B_large_horizon"] * 1e-3, solve_ghost=False)
    pmB = _pack_mode(_pick_tensor_mode(resB["modes"]), 1e-3)
    pmB["T_H"] = 1e-3
    pmB["rel_err_vs_analytic"] = abs(pmB["lam_re_over_T"] - p4_preds["B_large_horizon"]) / p4_preds["B_large_horizon"]
    print(f"      BenchB Real    T=1e-3 ({Ny_std}x{Nth_std}): lam/T={pmB['lam_re_over_T']:.4f} vs ana {p4_preds['B_large_horizon']:.4f} ({pmB['rel_err_vs_analytic']:.3%}) | B={pmB['B_res']:.2e}")
    assert pmB["rel_err_vs_analytic"] < 0.01

    nbC3 = find_real_near_bps_stu(3e-4, bpsC)
    bhC3 = STU5DGeometry(nbC3["m"], nbC3["a"], nbC3["b"], nbC3["d1"], nbC3["d2"], nbC3["d3"], nbC3["rp"], signature="euclidean")
    resC = solve_stu32_sector(bhC3, n_tau=2, Ny=44, Nth=4, r0=0.004, n_eigs=8, sigma=p4_preds["C_equal_spin_clp"] * 3e-4, solve_ghost=False)
    pmC = _pack_mode(_pick_tensor_mode(resC["modes"]), 3e-4)
    pmC["T_H"] = 3e-4
    pmC["rel_err_vs_analytic"] = abs(pmC["lam_re_over_T"] - p4_preds["C_equal_spin_clp"]) / p4_preds["C_equal_spin_clp"]
    print(f"      BenchC EqSpin  T=3e-4 (44x4):  lam/T={pmC['lam_re_over_T']:.4f} vs ana {p4_preds['C_equal_spin_clp']:.4f} ({pmC['rel_err_vs_analytic']:.3%}) | B={pmC['B_res']:.2e}")
    assert pmC["rel_err_vs_analytic"] < 0.003

    # ------------------------------------------------------------------
    # Sub-Gate P6-02B: 5-Corner 4-Parameter (xi_g, xi_A1, xi_A2, xi_A3) Audit
    # ------------------------------------------------------------------
    print("\n[2/4] Sub-Gate P6-02B: 5-Corner 4-Parameter R_xi in [0.4, 2.5]^4 Gauge-Invariance Audit:")
    corners = [
        ("C0_Feynman", 1.0, (1.0, 1.0, 1.0)),
        ("C1_AllLow", 0.4, (0.4, 0.4, 0.4)),
        ("C2_AllHigh", 2.5, (2.5, 2.5, 2.5)),
        ("C3_DistinctA", 0.4, (1.3, 1.9, 2.5)),
        ("C4_DistinctB", 2.5, (0.4, 0.7, 1.5)),
    ]
    if fast:
        corners = [corners[0], corners[3], corners[4]]

    rxi_n2 = []
    Ny_rx, Nth_rx = (26, 8) if fast else (30, 10)
    for cname, xg, xA in corners:
        res = solve_stu32_sector(bhA1, n_tau=2, Ny=Ny_rx, Nth=Nth_rx, r0=0.01, xi_g=xg, xi_A=xA, n_eigs=8, sigma=p4_preds["A_primary"] * 1e-3, solve_ghost=True)
        m0 = _pick_tensor_mode(res["modes"])
        pm = _pack_mode(m0, 1e-3)
        pm["corner"] = cname
        pm["xi_g"] = xg
        pm["xi_A"] = list(xA)
        pm["ghost_min_abs"] = float(min(abs(z) for z in res["ghost_vals"]))
        rxi_n2.append(pm)
        print(f"      n=2 {cname:12s} xi=({xg},{xA}): lam/T={pm['lam_re_over_T']:.5f} | B={pm['B_res']:.2e} | ghost_min={pm['ghost_min_abs']:.4f}")
    lams_n2 = [x["lam_re_over_T"] for x in rxi_n2]
    spread_n2 = (max(lams_n2) - min(lams_n2)) / np.mean(lams_n2)
    print(f"      n=2 4-parameter R_xi relative spread across 6.25x sweep = {spread_n2:.2e}")
    assert spread_n2 < (5e-3 if fast else 1e-3)

    # Also full 5-corner 4-parameter R_xi audit on n_tau = 1 (FKS dilaton-vector pair & throat mode)
    rxi_n1 = []
    corners_n1 = corners if not fast else [corners[0], corners[1]]
    Ny_n1, Nth_n1 = (28, 8) if fast else (34, 10)
    for cname, xg, xA in corners_n1:
        res = solve_stu32_sector(bhA1, n_tau=1, Ny=Ny_n1, Nth=Nth_n1, r0=0.03, xi_g=xg, xi_A=xA, n_eigs=14, sigma=0.0, solve_ghost=False)
        phys = [m for m in res["modes"] if m["B_res"] < 0.015]
        # Track the throat h-vector mode (lam.real < 0, p < 0.05) and lowest FKS dilaton-vector pair (p > 0.70, lam.imag > 0.05)
        m_thr = min([m for m in phys if m["lam"].real < 0.0 and m["phi_frac"] < 0.05], key=lambda m: abs(m["lam"]))
        m_dil = min([m for m in phys if m["phi_frac"] > 0.70 and m["lam"].imag > 0.05], key=lambda m: abs(m["lam"]))
        row = {
            "corner": cname, "xi_g": xg, "xi_A": list(xA),
            "throat_mode": _pack_mode(m_thr, 1e-3),
            "fks_dilaton_pair_plus": _pack_mode(m_dil, 1e-3),
        }
        rxi_n1.append(row)
        print(
            f"      n=1 {cname:12s} xi=({xg},{xA}): "
            f"throat={m_thr['lam'].real:+.6f} (B={m_thr['B_res']:.1e}) | "
            f"FKS_dil={m_dil['lam'].real:+.6f}{m_dil['lam'].imag:+.6f}i (p={m_dil['phi_frac']:.2f}, B={m_dil['B_res']:.1e})"
        )
    dil_vals = [complex(*r["fks_dilaton_pair_plus"]["lam"]) for r in rxi_n1]
    thr_vals = [r["throat_mode"]["lam"][0] for r in rxi_n1]
    spread_n1_dil = max(abs(z1 - z2) for z1 in dil_vals for z2 in dil_vals) / abs(dil_vals[0])
    spread_n1_thr = (max(thr_vals) - min(thr_vals)) / abs(np.mean(thr_vals))
    print(f"      n=1 5-corner 4-param R_xi spreads: FKS dilaton-vector pair = {spread_n1_dil:.2e} | throat mode = {spread_n1_thr:.2e}")
    assert spread_n1_dil < 5e-3 and spread_n1_thr < (3e-2 if fast else 2e-2)

    # ------------------------------------------------------------------
    # Sub-Gate P6-02C: Real Near-BPS vs Complexified Wu SUSY Saddle n_tau = 1 (2D FKS Gapping)
    # ------------------------------------------------------------------
    print("\n[3/4] Sub-Gate P6-02C: 2D Rotating Real vs. Complex SUSY Saddle n_tau = 1 (FKS Dilaton Gapping):")
    csA1 = find_complex_susy_saddle_stu(1e-3, bpsA, sign_imag=+1.0)
    bh_csA1 = STU5DGeometry(csA1["m"], csA1["a"], csA1["b"], csA1["d1"], csA1["d2"], csA1["d3"], csA1["rp"], signature="euclidean")
    res_cs_n1 = solve_stu32_sector(bh_csA1, n_tau=1, Ny=Ny_n1, Nth=Nth_n1, r0=0.03, n_eigs=14, sigma=0.0, solve_ghost=False)
    phys_cs_n1 = [_pack_mode(m, 1e-3) for m in res_cs_n1["modes"] if m["B_res"] < 0.015][:6]
    dil_cs_modes = [m for m in phys_cs_n1 if m["phi_frac"] > 0.50]
    min_dil_re_cs = min(m["lam"][0] for m in dil_cs_modes)
    print(f"      Complex SUSY Saddle n=1 ({Ny_n1}x{Nth_n1}, r0=0.03): min Re(lam) among dilaton modes (p>0.5) = {min_dil_re_cs:+.6f} > 0 (FKS GAPPED!)")
    for m in phys_cs_n1[:4]:
        print(f"        lam={m['lam'][0]:+.6f}{m['lam'][1]:+.6f}i | B={m['B_res']:.2e} | h={m['h_frac']:.2f} a={[round(x,2) for x in m['a_frac']]} p={m['phi_frac']:.2f}")
    assert min_dil_re_cs > 0.05

    # ------------------------------------------------------------------
    # Sub-Gate P6-02D: Cross-Dimensional n_tau = 3 PT-EP & BF-Bound Continuum Falsification
    # ------------------------------------------------------------------
    print("\n[4/4] Sub-Gate P6-02D: n_tau = 3 Cross-Dimensional PT-EP & BF-Bound Dilaton Box-Continuum Audit:")
    nb_t12 = find_real_near_bps_stu(0.012, bpsA)
    bh_t12 = STU5DGeometry(nb_t12["m"], nb_t12["a"], nb_t12["b"], nb_t12["d1"], nb_t12["d2"], nb_t12["d3"], nb_t12["rp"], signature="euclidean")
    # Run 1: Coarse r0=0.06 (28x8) -> reproduces the apparent complex box-crossing pair 0.1378 +/- 0.0106i!
    r_box_lo = solve_stu32_sector(bh_t12, n_tau=3, Ny=28, Nth=8, r0=0.06, n_eigs=10, sigma=0.14, solve_ghost=False)
    phys_lo = [_pack_mode(m, 0.012) for m in r_box_lo["modes"] if m["B_res"] < 0.02][:5]
    # Run 2: Shifted r0=0.12 (32x10) -> pure-dilaton box states drop to 0.0874, 0.0898 and the bulk mode is 100% REAL (0.1413)!
    r_box_hi = solve_stu32_sector(bh_t12, n_tau=3, Ny=32, Nth=10, r0=0.12, n_eigs=10, sigma=0.14, solve_ghost=False)
    phys_hi = [_pack_mode(m, 0.012) for m in r_box_hi["modes"] if m["B_res"] < 0.02][:5]

    max_im_lo = max(abs(m["lam"][1]) for m in phys_lo)
    max_im_hi = max(abs(m["lam"][1]) for m in phys_hi)
    print(f"      T=0.012 (28x8,  r0=0.06): max|Im(lam)|={max_im_lo:.5f} | modes={[(round(m['lam'][0],4), round(m['lam'][1],4), round(m['h_frac'],2), round(m['phi_frac'],2)) for m in phys_lo[:4]]}")
    print(f"      T=0.012 (32x10, r0=0.12): max|Im(lam)|={max_im_hi:.5f} | modes={[(round(m['lam'][0],4), round(m['lam'][1],4), round(m['h_frac'],2), round(m['phi_frac'],2)) for m in phys_hi[:5]]}")
    assert max_im_lo > 5e-3 and max_im_hi < 1e-4

    # Scan the TRUE sub-continuum window where the n_tau=3 SL(2,R) tensor branch (~104.8 T_H) sits just below AdS5 Maxwell continuum edge lambda_cont=1!
    ptep_high_scan = []
    T_ptep = [0.0075, 0.0085] if fast else [0.0075, 0.0085, 0.0092]
    for T_p in T_ptep:
        nb_p = find_real_near_bps_stu(T_p, bpsA)
        bh_p = STU5DGeometry(nb_p["m"], nb_p["a"], nb_p["b"], nb_p["d1"], nb_p["d2"], nb_p["d3"], nb_p["rp"], signature="euclidean")
        res_p = solve_stu32_sector(bh_p, n_tau=3, Ny=28, Nth=8, r0=0.06, n_eigs=10, sigma=104.0 * T_p, gauge_mode="cov", solve_ghost=False)
        sub_cont = [_pack_mode(m, T_p) for m in res_p["modes"] if m["B_res"] < 0.05 and m["lam"].real < 0.99]
        ten_modes = [m for m in sub_cont if m["h_frac"] > 0.90]
        assert len(ten_modes) >= 1, f"Missing n_tau=3 sub-continuum tensor branch at T_H={T_p}"
        ten_m = ten_modes[0]
        max_im_sub = max((abs(m["lam"][1]) for m in sub_cont), default=0.0)
        ptep_high_scan.append({
            "T_H": T_p,
            "n_sub_continuum_modes": len(sub_cont),
            "tensor_mode": ten_m,
            "max_imag_below_1": max_im_sub,
            "modes_below_1": sub_cont[:4],
        })
        print(
            f"      T={T_p:.4f} (n=3 sub-continuum tensor branch < 1): "
            f"ten={ten_m['lam'][0]:+.5f} (h={ten_m['h_frac']:.4f}, B={ten_m['B_res']:.1e}), "
            f"n={len(sub_cont)}, max|Im|={max_im_sub:.2e} (100% REAL!)"
        )
        assert max_im_sub < 1e-4 and abs(ten_m["lam"][1]) < 1e-6

    summary = {
        "gate": "P6-02",
        "sl2r_n2_benchA_real_scan": benchA_real_scan,
        "sl2r_n2_benchA_complex_susy_scan": benchA_cpx_scan,
        "sl2r_n2_benchA_grid_convergence": {"grids": grid_conv, "last_two_rel_drift": conv_drift},
        "sl2r_n2_benchB_T1e3": pmB,
        "sl2r_n2_benchC_T3e4": pmC,
        "rxi_4param_n2_sweep": {"corners": rxi_n2, "rel_spread": spread_n2},
        "rxi_4param_n1_sweep": {"corners": rxi_n1, "fks_dilaton_rel_spread": spread_n1_dil, "throat_mode_rel_spread": spread_n1_thr},
        "complex_susy_n1_T1e3": {"modes": phys_cs_n1, "min_dilaton_real_part": min_dil_re_cs},
        "pt_ep_n3_falsification": {
            "bf_box_crossing_r0_006": {"r0": 0.06, "grid": [28, 8], "max_imag": max_im_lo, "modes": phys_lo},
            "bf_box_resolved_r0_012": {"r0": 0.12, "grid": [32, 10], "max_imag": max_im_hi, "modes": phys_hi},
            "sub_continuum_high_lambda_scan": ptep_high_scan,
        },
    }
    if write_json:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = DATA_DIR / "gate_p6_02_3charge_2d_spectrum.json"
        out_path.write_text(json.dumps(summary, indent=2))
        print(f"\nSaved {out_path}")
    print("GATE P6-02 PASSED ALL SUB-GATES!")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    run_gate_p6_02(write_json=not args.no_write, fast=args.fast)
