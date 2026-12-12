#!/usr/bin/env python3
"""
Paper VI Publication Figure Renderer (`p6_05_render_figure.py`):
================================================================
100% JSON-driven 300-DPI 4-panel figure (`paper/fig_p6_5d_stu_3charge.png`)
reading exclusively from archived Gate P6-01..P6-04 JSON datasets:
  (a) 3-Charge Static STU 3x3 Sherman-Morrison Covariant DeWitt Norm-Flip
      Theorem & Live Dynamical FKS Dilaton Attractor Gapping (`gate_p6_01`);
  (b) Full 2D 32-Comp SL(2,R) Tensor Zero Mode vs. Zero-Parameter NHEG/BHIT
      Slopes across Benchmarks A, B, C (Real & Complex SUSY) + 5-Corner
      4-Parameter R_xi Gauge-Invariance Inset (`gate_p6_02`, `gate_p6_04`);
  (c) Full 2D 28-Comp Holonomy-Shifted Gravitino + 2-Gaugino Spectrum on
      Complexified Wu SUSY Saddle & 32x28 Local-SUSY Map S_{eps_-} (`gate_p6_03`);
  (d) Exact Zero-FD 5x5 Susceptibility Reduction U(1)^5 -> U(1)_R, SU(1,1|1)
      Locking K_R^{hol}/C_Sch = 1, & n_tau = 3 BF-Box PT-EP Falsification
      (`gate_p6_04`, `gate_p6_02`).
"""

from __future__ import annotations

import json
import math
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PAPER = ROOT / "paper"


def _fmt_sci_tex(val: float, digits: int = 1) -> str:
    """Format a positive float as clean LaTeX `a.b \\times 10^{n}` (never `e-04` inside $...$)."""
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    return rf"{mant:.{digits}f}\times 10^{{{exp}}}"


def render_figure():
    d1 = json.loads((DATA / "gate_p6_01_1d_static_stu.json").read_text())
    d2 = json.loads((DATA / "gate_p6_02_3charge_2d_spectrum.json").read_text())
    d3 = json.loads((DATA / "gate_p6_03_complex_susy_28comp.json").read_text())
    d4 = json.loads((DATA / "gate_p6_04_nheg_bhit_analytic.json").read_text())

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.7,
        "axes.linewidth": 0.9,
        "mathtext.fontset": "cm",
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.2), dpi=300)
    plt.subplots_adjust(left=0.075, right=0.975, bottom=0.07, top=0.935, wspace=0.26, hspace=0.33)

    # ------------------------------------------------------------------
    # PANEL (a): Static 3-Charge RN-STU 3x3 Sherman-Morrison Norm-Flip & FKS Attractor Gapping
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    rows1 = d1["lowT_zero_mode_scaling"]
    Ts1 = np.array([r["T_H"] for r in rows1])
    ten2_1 = np.array([r["ten2_over_T"] for r in rows1])
    u1_0 = np.array([r["u1_over_T"][0] for r in rows1])
    u1_1 = np.array([r["u1_over_T"][1] for r in rows1])
    u1_2 = np.array([r["u1_over_T"][2] for r in rows1])
    an1 = d1["analytic_predictions"]

    ax.plot(Ts1 * 1e4, ten2_1, "o-", color="#1b4f72", lw=1.8, ms=5.2, label=r"$\mathrm{SL}(2,\mathbb{R})$ $n_\tau{=}2$ ($\mathrm{DW}>0$)")
    ax.axhline(an1["pred_ten2_slope"], color="#1b4f72", ls="--", lw=1.1, alpha=0.8)

    ax.plot(Ts1 * 1e4, u1_2, "s-", color="#b9770e", lw=1.8, ms=5.2, label=r"$U(1)_R$ norm-flipped ($\chi>0, \mathrm{DW}>0$)")
    ax.axhline(an1["pred_u1_cov_slopes_n1"][2], color="#b9770e", ls="--", lw=1.1, alpha=0.8)

    ax.plot(Ts1 * 1e4, u1_1, "^-", color="#117a65", lw=1.8, ms=5.2, label=r"$U(1)_{\mathrm{rel},2}$ ($\chi<0, \mathrm{DW}<0$)")
    ax.axhline(an1["pred_u1_cov_slopes_n1"][1], color="#117a65", ls="--", lw=1.1, alpha=0.8)

    ax.plot(Ts1 * 1e4, u1_0, "D-", color="#922b21", lw=1.8, ms=4.8, label=r"$U(1)_{\mathrm{rel},1}$ ($\chi<0, \mathrm{DW}<0$)")
    ax.axhline(an1["pred_u1_cov_slopes_n1"][0], color="#922b21", ls="--", lw=1.1, alpha=0.8)

    ax.axhline(0.0, color="#666666", lw=0.7, ls=":")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlim(12.5, 0.38)
    ax.set_ylim(-208, 56)
    ax.set_xlabel(r"Hawking temperature $T_H \times 10^{4}$ (extremal limit $\rightarrow$)")
    ax.set_ylabel(r"Covariant DeWitt slope $\lambda / T_H$")
    ax.set_title(r"(a) 3-Charge STU Norm-Flip Theorem & FKS Dilaton Gapping", pad=8)
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(loc="lower left", framealpha=0.94, ncol=1, fontsize=7.1, borderpad=0.30, labelspacing=0.25)

    # Inset box: FKS Attractor Gapping + 1D vs 2D parity!
    fks = d1["attractor_gapping_test"]
    b1d2d = d1["benchmark_1d_vs_2d"]["n_tau_3"]["rel_diff"]
    txt_a = (
        r"$\mathbf{1\mathrm{D}\;vs.\;2\mathrm{D}}$: $" + _fmt_sci_tex(b1d2d, 1) + r"$ ($n_\tau{=}3$)" + "\n"
        r"Equal-$q$: $\lambda^{\mathrm{cov}}/\lambda^{\mathrm{dec}} = -\frac{1}{2+6g^2 R^2}$" + "\n"
        r"$\mathbf{FKS\;Attractor}$ ($T_H{=}10^{-4}$):" + "\n"
        rf"  Coupled $\phi$: $\mathrm{{Re}}\,\lambda = +{fks['coupled_min_dilaton_re']:.4f}$" + "\n"
        rf"  Decoupled $\phi$: $\lambda = {fks['decoupled_min_dilaton_re']:.6f} < 0$"
    )
    ax.text(
        0.97, 0.05, txt_a, transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7.3, bbox=dict(boxstyle="round,pad=0.35", fc="#f8f9fa", ec="#7f8c8d", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # PANEL (b): Full 2D 32-Comp SL(2,R) Zero Mode vs Analytic NHEG/BHIT & 4-Param R_xi Inset
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    real_A = d2["sl2r_n2_benchA_real_scan"]
    cpx_A = d2["sl2r_n2_benchA_complex_susy_scan"]
    pB = d2["sl2r_n2_benchB_T1e3"]
    pC = d2["sl2r_n2_benchC_T3e4"]
    anaA = d4["benchmarks"]["A_primary"]["pred_ten2_exact"]
    anaB = d4["benchmarks"]["B_large_horizon"]["pred_ten2_exact"]
    anaC = d4["benchmarks"]["C_equal_spin_clp"]["pred_ten2_exact"]

    errA_pct = 100.0 * abs(real_A[-1]["lam_re_over_T"] - anaA) / anaA
    errB_pct = 100.0 * abs(pB["lam_re_over_T"] - anaB) / anaB
    errC_pct = 100.0 * abs(pC["lam_re_over_T"] - anaC) / anaC
    ax.plot([r["T_H"] * 1e3 for r in real_A], [r["lam_re_over_T"] for r in real_A], "o-", color="#1b4f72", lw=1.9, ms=5.8, label=r"Bench A Real Near-BPS ($a{=}0.20, b{=}0.35$)")
    ax.plot([r["T_H"] * 1e3 for r in cpx_A], [r["lam_re_over_T"] for r in cpx_A], "s--", color="#c0392b", lw=1.4, ms=5.2, mfc="none", mew=1.5, label=r"Bench A Complex SUSY Saddle")
    ax.axhline(anaA, color="#1b4f72", ls=":", lw=1.2)
    ax.text(0.16, anaA + 0.35, rf"Analytic A: ${anaA:.4f}$ (${errA_pct:.3f}\%$)", fontsize=7.6, color="#1b4f72")

    ax.plot([pC["T_H"] * 1e3], [pC["lam_re_over_T"]], "D", color="#117a65", ms=6.0, label=r"Bench C Eq.-Spin CLP ($a{=}b{=}0.28$)")
    ax.axhline(anaC, color="#117a65", ls=":", lw=1.2)
    ax.text(0.16, anaC - 1.15, rf"Analytic C: ${anaC:.4f}$ (${errC_pct:.3f}\%$)", fontsize=7.6, color="#117a65")

    ax.plot([pB["T_H"] * 1e3], [pB["lam_re_over_T"]], "^", color="#7d3c98", ms=6.2, label=r"Bench B Large Hor. ($a{=}0.25, b{=}0.40$)")
    ax.axhline(anaB, color="#7d3c98", ls=":", lw=1.2)
    ax.text(0.16, anaB + 0.35, rf"Analytic B: ${anaB:.4f}$ (${errB_pct:.3f}\%$)", fontsize=7.6, color="#7d3c98")

    ax.set_xlim(0.0, 3.35)
    ax.set_ylim(59.2, 72.2)
    ax.set_xlabel(r"Hawking temperature $T_H \times 10^{3}$")
    ax.set_ylabel(r"2D 32-comp $\mathrm{SL}(2,\mathbb{R})$ slope $\mathrm{Re}\,\lambda_2^{\mathrm{ten}} / T_H$")
    ax.set_title(r"(b) 2D 32-Comp $\mathrm{SL}(2,\mathbb{R})$ Slopes & 4-Parameter $R_\xi$ Audit", pad=8)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="lower right", framealpha=0.93, fontsize=7.4)

    # Inset: 5-Corner 4-parameter R_xi invariance on n_tau=2
    ax_in = ax.inset_axes([0.46, 0.29, 0.50, 0.28])
    c_rows = d2["rxi_4param_n2_sweep"]["corners"]
    xc = np.arange(len(c_rows))
    yc = [r["lam_re_over_T"] for r in c_rows]
    ax_in.plot(xc, yc, "o-", color="#1b4f72", lw=1.5, ms=4.5)
    ax_in.set_ylim(min(yc) - 0.12, max(yc) + 0.12)
    ax_in.set_xticks(xc)
    ax_in.set_xticklabels([f"C{i}" for i in range(len(c_rows))], fontsize=7.0)
    ax_in.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax_in.tick_params(axis="y", labelsize=7.0)
    sp_n2 = d2["rxi_4param_n2_sweep"]["rel_spread"]
    ax_in.set_title(rf"4-param $R_\xi$ spread: ${_fmt_sci_tex(sp_n2, 1)}$", fontsize=7.4, pad=3)
    ax_in.grid(True, ls=":", alpha=0.4)

    # ------------------------------------------------------------------
    # PANEL (c): Full 2D 28-Comp Gravitino + 2-Gaugino Holonomy-Shifted Ladder
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    nts = [-2.5, -1.5, -0.5, +0.5, +1.5, +2.5]
    nt_keys = [f"n_{nt:+.1f}" for nt in nts]
    T_keys = [
        ("T_3e-03", r"$T_H = 3\times 10^{-3}$", "o-", "#2874a6", 7.4, "none"),
        ("T_1e-03", r"$T_H = 10^{-3}$", "s-", "#117a65", 5.6, "none"),
        ("T_4e-04", r"$T_H = 4\times 10^{-4}$", "D-", "#c0392b", 4.2, "#c0392b"),
    ]
    c_rs_ref = d3["holonomy_pairing_T1e3"]["c_rs_m15"]
    # Plot exact V-shaped analytic holonomy line |n_tau + 1/2| * c_RS
    xs_line = np.linspace(-2.7, 2.7, 200)
    ax.plot(xs_line, np.abs(xs_line + 0.5) * c_rs_ref, ":", color="#555555", lw=1.3, label=rf"Exact $|n_\tau + \frac{{1}}{{2}}|\,c_{{\mathrm{{RS}}}}$ ($c_{{\mathrm{{RS}}}}={c_rs_ref:.3f}$)")

    for tk, lbl, sty, col, ms_v, mfc_v in T_keys:
        if tk not in d3["holonomy_shifted_28comp_ladder"]:
            continue
        sec = d3["holonomy_shifted_28comp_ladder"][tk]["sectors"]
        # Plot LEFT branch (-5/2, -3/2) and RIGHT branch (+3/2, +5/2) separately (no line crossing gapped G_{+-1/2} band!)
        for bi, branch in enumerate(([-2.5, -1.5], [+1.5, +2.5])):
            ys_b = [sec[f"n_{nt:+.1f}"]["abs_lam_over_T"] for nt in branch]
            ax.plot(branch, ys_b, sty, color=col, lw=1.4, ms=ms_v, mfc=mfc_v, mew=1.3, label=(lbl if bi == 0 else None))

    # Mark gapped superconformal modes n = -1/2, +1/2 cleanly as shaded band (100% JSON-driven!)
    gap_vals = []
    gap_chis = []
    for tk_g in d3["holonomy_shifted_28comp_ladder"].values():
        for nk_g in ("n_-0.5", "n_+0.5"):
            gap_vals.append(tk_g["sectors"][nk_g]["abs_lam"])
            gap_chis.append(tk_g["sectors"][nk_g]["chi_frac"])
    gap_lo = math.floor(min(gap_vals) * 100.0) / 100.0
    chi_lo = math.floor(min(gap_chis) * 100.0) / 100.0
    ax.axvspan(-0.82, 0.82, color="#f5b7b1", alpha=0.28)
    ax.text(0.0, 21.8, rf"Gapped $G_{{\pm 1/2}}$" + "\n& 2 Gauginos\n" + rf"($|\lambda|\!>\!{gap_lo:.2f}$," + "\n" + rf"$\chi_{{\mathrm{{frac}}}}\!>\!{chi_lo:.2f}$)", ha="center", va="top", fontsize=7.5, color="#78281f", bbox=dict(boxstyle="round,pad=0.28", fc="#fdf2e9", ec="#c0392b", alpha=0.92))

    # Real near-BPS n=+3/2 point
    m_real_p15 = d3["real_near_bps_p15_T1e3"]["abs_lam_over_T"]
    ax.plot([+1.5], [m_real_p15], "*", color="#d4ac0d", ms=9.5, mec="#7d6608", mew=0.8, label=rf"Real near-BPS $n{{=}}+3/2$ (${m_real_p15:.2f}$)")

    ax.set_xlim(-2.85, 2.85)
    ax.set_ylim(-1.0, 26.5)
    ax.set_xticks(nts)
    ax.set_xticklabels([r"$-\frac{5}{2}$", r"$-\frac{3}{2}$", r"$-\frac{1}{2}$", r"$+\frac{1}{2}$", r"$+\frac{3}{2}$", r"$+\frac{5}{2}$"])
    ax.set_xlabel(r"Matsubara frequency $n_\tau$ (sector $m_\phi = m_\psi = +\frac{1}{2}$)")
    ax.set_ylabel(r"28-comp gravitino slope $|\lambda^{\mathrm{RS}}| / T_H$")
    ax.set_title(r"(c) 28-Comp Complex SUSY Holonomy Ladder & $S_{\epsilon_-}$ Pairing", pad=8)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="upper left", framealpha=0.93, fontsize=7.2)

    s_map = d3["local_susy_map_S_eps"]
    pair_d = d3["holonomy_pairing_T1e3"]["conjugate_pair_m25_p15_rel_diff"]
    txt_c = (
        r"$\mathbf{32\times 28\;Map}\;S_{\epsilon_-}$:" + "\n"
        rf"  Gauge$\to$gauge: ${_fmt_sci_tex(s_map['gauge_to_gauge_32comp_err'], 1)}$" + "\n"
        rf"  On-shell supp.: ${_fmt_sci_tex(s_map['suppression_ratio'], 1)}\times$" + "\n"
        rf"  $(-\frac{{5}}{{2}}\!\leftrightarrow\!+\frac{{3}}{{2}})$: ${_fmt_sci_tex(pair_d, 1)}$"
    )
    ax.text(
        0.97, 0.05, txt_c, transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7.3, bbox=dict(boxstyle="round,pad=0.32", fc="#f8f9fa", ec="#7f8c8d", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # PANEL (d): Exact Zero-FD 5x5 Susceptibility U(1)^5 -> U(1)_R Reduction & PT-EP Falsification
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    c_rows4 = d4["chi5_u1_reduction"]["real_near_bps_T_scan"]
    Ts4 = np.array([r["T_H"] for r in c_rows4])
    fin4 = np.array([abs(r["finite_eig"]) for r in c_rows4])
    div0 = np.array([abs(r["diverging_eigs"][0]) for r in c_rows4])  # negative Cvetic-Gubser branch
    div1 = np.array([abs(r["diverging_eigs"][1]) for r in c_rows4])
    div2 = np.array([abs(r["diverging_eigs"][2]) for r in c_rows4])
    div3 = np.array([abs(r["diverging_eigs"][3]) for r in c_rows4])

    t_div_lo = c_rows4[-1]["T_times_diverging_eigs"]
    ax.loglog(Ts4, div0, "D-", color="#922b21", lw=1.7, ms=5.0, label=rf"$|\chi_{{\mathrm{{CG}},1}}| \sim {abs(t_div_lo[0]):.3f} / T_H$ ($\chi < 0$)")
    ax.loglog(Ts4, div3, "^-", color="#1f618d", lw=1.5, ms=4.8, label=rf"$\chi_{{\mathrm{{div}},4}} \sim {abs(t_div_lo[3]):.3f} / T_H$")
    ax.loglog(Ts4, div2, "v-", color="#2e86c1", lw=1.4, ms=4.6, label=rf"$\chi_{{\mathrm{{div}},3}} \sim {abs(t_div_lo[2]):.3f} / T_H$")
    ax.loglog(Ts4, div1, "s-", color="#117a65", lw=1.4, ms=4.5, label=rf"$\chi_{{\mathrm{{div}},2}} \sim {abs(t_div_lo[1]):.3f} / T_H$")
    ax.loglog(Ts4, fin4, "o-", color="#d4ac0d", lw=2.3, ms=6.2, mec="#7d6608", mew=0.9, label=rf"Unique finite $U(1)_R$: $\chi_0 = +{fin4[-1]:.4f}$")

    # Reference 1/T_H guide line
    ax.loglog(Ts4, 0.5 / Ts4, ":", color="#666666", lw=1.0, label=r"Reference $\propto T_H^{-1}$")

    ax.invert_xaxis()
    ax.set_xlim(1.5e-3, 6.5e-6)
    ax.set_ylim(0.06, 1.2e5)
    ax.set_xlabel(r"Hawking temperature $T_H$ (BPS limit $\rightarrow$)")
    ax.set_ylabel(r"Susceptibility eigenvalues $|\chi_k|$ of $\chi_{5\times 5}$")
    ax.set_title(r"(d) Exact $U(1)^5 \to U(1)_R$ Reduction & $\mathrm{SU}(1,1|1)$ Locking", pad=8)
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(loc="upper left", framealpha=0.93, fontsize=7.1, ncol=1)

    krA = d4["benchmarks"]["A_primary"]["K_R_over_CSch"]
    krB = d4["benchmarks"]["B_large_horizon"]["K_R_over_CSch"]
    krC = d4["benchmarks"]["C_equal_spin_clp"]["K_R_over_CSch"]
    pt_lo = d2["pt_ep_n3_falsification"]["bf_box_crossing_r0_006"]["max_imag"]
    pt_hi = d2["pt_ep_n3_falsification"]["bf_box_resolved_r0_012"]["max_imag"]
    txt_d = (
        r"$\mathbf{SU(1,1|1)\;Locking}$ ($K_R^{\mathrm{hol}}/C_{\mathrm{Sch}}$):" + "\n"
        rf"  A: ${krA:.4f}$,  B: ${krB:.4f}$,  C: ${krC:.4f}$" + "\n"
        r"$\mathbf{n_\tau{=}3\;\mathcal{PT}\text{-}EP\;Audit}$ ($T_H{=}0.012$):" + "\n"
        rf"  $r_0{{=}}0.06$: $\max|\mathrm{{Im}}\,\lambda|={pt_lo:.4f}$ (BF box)" + "\n"
        rf"  $r_0{{=}}0.12$: $\max|\mathrm{{Im}}\,\lambda|={_fmt_sci_tex(pt_hi, 1)}$ (real)"
    )
    ax.text(
        0.97, 0.05, txt_d, transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7.2, bbox=dict(boxstyle="round,pad=0.32", fc="#f8f9fa", ec="#7f8c8d", alpha=0.95),
    )

    fig.suptitle(
        r"Full-Spacetime 2D $(r,\theta)$ One-Loop Quantum Gravity on 3-Charge Unequal-Spin 5D $\mathcal{N}=2$ $\mathrm{U}(1)^3$ STU $\mathrm{AdS}_5$ Black Holes",
        fontsize=11.3, fontweight="bold", y=0.985,
    )

    PAPER.mkdir(parents=True, exist_ok=True)
    out_png = PAPER / "fig_p6_5d_stu_3charge.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Rendered 300-DPI 4-panel figure -> {out_png}")


if __name__ == "__main__":
    render_figure()
