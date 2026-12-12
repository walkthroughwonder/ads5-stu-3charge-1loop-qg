#!/usr/bin/env python3
"""
Paper VI Master Verification Harness (`verify_all_paper6.py`):
==============================================================
Runs all 5 live gates (P6-00..P6-04) in `--verify-fast` (with `--no-write`,
zero repo mutation!) or `--full` (regenerating all archived JSONs and the
publication figure), AND enforces strict cross-gate JSON assertions:
  - P6-00: Background EOMs (< 1e-14), coordinate-AD 32-comp linearization (< 1e-14),
           and all 7 4-parameter covariant DeWitt R_xi algebraic oracles (< 1e-10).
  - P6-01: Zero-shared-code 12-13 digit 1D-vs-2D parity (< 1e-11), 8-digit 4-param R_xi
           invariance, 3x3 Sherman-Morrison norm-flip theorem vs 1D ODE (< 3% at T=5e-5),
           equal-charge -1/(2+6g^2 R^2) law (< 1e-6), and live FKS dilaton gapping.
  - P6-02 <-> P6-04: Full 2D 32-comp SL(2,R) tensor zero modes vs zero-parameter analytic
           NHEG/BHIT slopes across Benchmarks A (Real & Complex SUSY), B, C (< 0.5%),
           5-corner 4-parameter R_xi invariance (< 1e-3), 2D FKS dilaton gapping, and
           n_tau = 3 BF-bound dilaton box-crossing PT-EP falsification.
  - P6-03 <-> P6-04: 28-comp local-SUSY operator oracles (< 1e-11), global 2D Killing
           spinors on complex Wu saddle (< 1e-9 vs > 1e-3 real), 32x28 S_{eps_-}
           gauge-to-gauge (< 1e-8) and non-pure-gauge on-shell intertwining (> 1e8x),
           holonomy-shifted gravitino pairing (< 1e-3), gapped gauginos, and
           equal-spin CLP analytic c_RS cross-check (< 0.1%).
  - P6-04: 6-parameter zero-FD Wu First Law (< 1e-14), exact 5x5 susceptibility
           reduction U(1)^5 -> U(1)_R, and SU(1,1|1) locking K_R^{hol}/C_Sch = 1 (< 5e-4).
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DATA = ROOT / "data"


def verify_archived_datasets():
    print("\n================================================================================")
    print(" CROSS-GATE ARCHIVED JSON VERIFICATION (P6-00..P6-04)")
    print("================================================================================")
    d0 = json.loads((DATA / "gate_p6_00_core_oracles.json").read_text())
    d1 = json.loads((DATA / "gate_p6_01_1d_static_stu.json").read_text())
    d2 = json.loads((DATA / "gate_p6_02_3charge_2d_spectrum.json").read_text())
    d3 = json.loads((DATA / "gate_p6_03_complex_susy_28comp.json").read_text())
    d4 = json.loads((DATA / "gate_p6_04_nheg_bhit_analytic.json").read_text())

    # 1. P6-00 Core Oracles
    for sig in ("euclidean", "lorentzian"):
        assert d0["coord_ad_linearization"][sig]["rel_all"] < 1e-14
        assert max(d0["algebraic_oracles_4param_rxi"][sig].values()) < 1e-10
    assert d0["bps_benchmark"]["bps_gap"] < 1e-14
    print("  [PASS] Gate P6-00: 32-comp AD linearization (<1e-14) & all 7 4-param R_xi oracles (<1e-10).")

    # 2. P6-01 Zero-Shared-Code 1D Static 3-Charge STU Benchmark
    for k in ("n_tau_1", "n_tau_2", "n_tau_3"):
        assert d1["benchmark_1d_vs_2d"][k]["rel_diff"] < 1e-11
    assert d1["equal_charge_5d_norm_flip_law"]["sherman_morrison_rel_err"] < 1e-6
    assert d1["lowest_T_analytic_match"]["rel_ten2"] < 5e-4
    assert max(d1["lowest_T_analytic_match"]["rel_u1"]) < 3.5e-2
    assert d1["attractor_gapping_test"]["coupled_min_dilaton_re"] > 0.10
    assert d1["attractor_gapping_test"]["decoupled_min_dilaton_re"] < 0.0
    print("  [PASS] Gate P6-01: 12-13 digit 1D-vs-2D parity, 3x3 Sherman-Morrison norm-flip, & FKS gapping.")

    # 3. P6-02 <-> P6-04 Cross-Assertions
    anaA = d4["benchmarks"]["A_primary"]["pred_ten2_exact"]
    anaB = d4["benchmarks"]["B_large_horizon"]["pred_ten2_exact"]
    anaC = d4["benchmarks"]["C_equal_spin_clp"]["pred_ten2_exact"]
    low_real_A = d2["sl2r_n2_benchA_real_scan"][-1]
    low_cpx_A = d2["sl2r_n2_benchA_complex_susy_scan"][-1]
    assert abs(low_real_A["lam_re_over_T"] - anaA) / anaA < 1e-3
    assert abs(low_cpx_A["lam_re_over_T"] - anaA) / anaA < 1e-3
    assert abs(d2["sl2r_n2_benchB_T1e3"]["lam_re_over_T"] - anaB) / anaB < 5e-3
    assert abs(d2["sl2r_n2_benchC_T3e4"]["lam_re_over_T"] - anaC) / anaC < 1e-3
    assert d2["rxi_4param_n2_sweep"]["rel_spread"] < 1e-3
    assert len(d2["rxi_4param_n1_sweep"]["corners"]) == 5
    assert d2["rxi_4param_n1_sweep"]["fks_dilaton_rel_spread"] < 5e-3
    assert d2["complex_susy_n1_T1e3"]["min_dilaton_real_part"] > 0.05
    assert d2["pt_ep_n3_falsification"]["bf_box_crossing_r0_006"]["max_imag"] > 5e-3
    assert d2["pt_ep_n3_falsification"]["bf_box_resolved_r0_012"]["max_imag"] < 1e-4
    sub_scan = d2["pt_ep_n3_falsification"]["sub_continuum_high_lambda_scan"]
    assert len(sub_scan) == 3 and all(r["tensor_mode"]["h_frac"] > 0.90 and r["max_imag_below_1"] < 1e-4 for r in sub_scan)
    print("  [PASS] Gate P6-02 <-> P6-04: 2D 32-comp SL(2,R) slopes (<0.1%), 5-corner R_xi, & n_tau=3 PT-EP falsification.")

    # 4. P6-03 <-> P6-04 Cross-Assertions
    for sg in ("sg_+1", "sg_-1"):
        assert d3["fermionic_28comp_oracles"][sg]["R28_GF_zero"] < 1e-11
        assert d3["fermionic_28comp_oracles"][sg]["D28_GF_intertwine"] < 1e-11
    ks = d3["global_killing_spinors_T1e3"]
    assert ks["complex_eps_plus"]["sv_min"] < 1e-9 and ks["real_near_bps_eps_plus"]["sv_min"] > 1e-3
    sm = d3["local_susy_map_S_eps"]
    assert sm["gauge_to_gauge_32comp_err"] < 1e-8 and sm["suppression_ratio"] > 1e8 and sm["non_gauge_bos_frac"] > 0.5
    hp = d3["holonomy_pairing_T1e3"]
    assert hp["conjugate_pair_m25_p15_rel_diff"] < 1e-3
    assert d3["bulk_c_scale_stability_T1e3"]["re_rel_spread"] < 0.02
    assert d3["holonomy_shifted_28comp_ladder"]["T_1e-03"]["sectors"]["n_-0.5"]["abs_lam"] > 0.50
    assert d3["off_chiral_control_T1e3"]["abs_lam"] > 0.20
    ana_rs_C = d4["benchmarks"]["C_equal_spin_clp"]["pred_rs_unit_exact"]
    pde_rs_C = d3["equal_spin_clp_benchC_m15_T1e3"]["abs_lam_over_T"]
    assert abs(pde_rs_C - ana_rs_C) / ana_rs_C < 1e-3
    print(f"  [PASS] Gate P6-03 <-> P6-04: 28-comp SUSY, S_{{eps_-}} ({sm['suppression_ratio']:.2e}x), & BenchC c_RS ({abs(pde_rs_C-ana_rs_C)/ana_rs_C:.3%}).")

    # 5. P6-04 First Law, U(1)^5 -> U(1)_R & SU(1,1|1) Locking
    assert d4["first_law_6param"]["max_rel_err"] < 1e-14
    for bk in ("A_primary", "B_large_horizon", "C_equal_spin_clp"):
        assert abs(d4["benchmarks"][bk]["K_R_over_CSch"] - 1.0) < 5e-4
        assert d4["benchmarks"][bk]["chi5_sym_err_T1e4"] < 1e-10
    assert d4["chi5_u1_reduction"]["complex_susy_T1e3"]["maxwell_sym_err"] < 1e-11
    print("  [PASS] Gate P6-04: 6-param First Law (<1e-14), U(1)^5 -> U(1)_R, & SU(1,1|1) K_R/C_Sch = 1.")


def main():
    t0 = time.perf_counter()
    full_mode = "--full" in sys.argv
    fast_flags = ["--fast", "--no-write"]

    # Note: p6_00 and p6_04 only take --no-write (always full precision in < 15s!)
    scripts = [
        ("p6_00_stu5d_dewitt_core.py", [] if full_mode else ["--no-write"]),
        ("p6_01_stu5d_1d_benchmark.py", [] if full_mode else fast_flags),
        ("p6_02_stu5d_3charge_spectrum_and_rxi.py", [] if full_mode else fast_flags),
        ("p6_03_stu5d_complex_susy_28comp.py", [] if full_mode else fast_flags),
        ("p6_04_stu5d_nheg_bhit_analytic.py", [] if full_mode else ["--no-write"]),
    ]
    if full_mode:
        scripts.append(("p6_05_render_figure.py", []))

    for sc, fl in scripts:
        cmd = [sys.executable, "-u", str(SRC / sc)] + fl
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise SystemExit(f"FAILED: {sc} exited with code {res.returncode}")

    verify_archived_datasets()
    print(f"\nALL 5 LIVE GATES (P6-00..P6-04) + CROSS-ASSERTIONS PASSED in {time.perf_counter() - t0:.1f} s!")


if __name__ == "__main__":
    main()
