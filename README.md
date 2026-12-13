# Paper VI: Full-Spacetime 2D $(r,\theta)$ One-Loop Quantum Gravity on 3-Charge Unequal-Spin 5D $\mathcal{N}=2$ $\mathrm{U}(1)^3$ STU Gauged Supergravity $\mathrm{AdS}_5$ Black Holes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25143345.svg)](https://doi.org/10.5281/zenodo.25143345)

**Author:** Edwin Rosero (Independent Researcher; computational architecture, symbolic/numerical implementation, and verification assisted by Google Gemini)  
**Zenodo Archive (`v1.0.0`):** DOI [`10.5281/zenodo.25143345`](https://doi.org/10.5281/zenodo.25143345) (Concept DOI: [`10.5281/zenodo.25143344`](https://doi.org/10.5281/zenodo.25143344))  
**Companion Papers:**
- **Paper I (4D Vacuum Kerr & Kerr–$\mathrm{AdS}_4$):** Zenodo DOI `10.5281/zenodo.24717016`
- **Paper II (4D Coupled KN–$\mathrm{AdS}_4$):** Zenodo DOI `10.5281/zenodo.24738198`
- **Paper III (4D Spin-3/2 Rarita–Schwinger Gravitino):** Zenodo DOI `10.5281/zenodo.24760109`
- **Paper IV (5D 1/16-BPS CCLP & DeWitt $R_\xi$ Audit, v2.0):** Zenodo DOI `10.5281/zenodo.25087061`
- **Paper V (4D Cross-Dimensional DeWitt $R_\xi$ Audit):** Zenodo DOI `10.5281/zenodo.25145410` ([GitHub](https://github.com/walkthroughwonder/kerr-ads4-dewitt-rxi-susy-audit))

---

## Overview & Epistemological Framing

Moving beyond minimal 5D $\mathcal{N}=2$ gauged supergravity (Paper IV, equal-charge CCLP, $20_B + 20_F$) to the full 3-charge, unequal-spin $\mathrm{U}(1)^3$ STU truncation of 5D $\mathcal{N}=2$ gauged supergravity coupled to two vector multiplets (Wu 2012, $a \neq b$, $q_1 \neq q_2 \neq q_3$, $32_B + 28_F$) introduces two dynamical Breitenlohner–Freedman ($m_\phi^2 L^2 = -4$) dilatons, a spatially varying $32 \times 32$ DeWitt supermetric $\mathcal{G}_{\mathrm{DW}}(r,\theta)$, four independent covariant $R_\xi$ gauge parameters $(\xi_g, \xi_{A_1}, \xi_{A_2}, \xi_{A_3})$, matrix-valued Cvetič–Gubser flavor susceptibilities, 28-component gravitino + 2-gaugino mixing, and a five-to-one commuting symmetry reduction $\mathrm{U}(1)^5 \to \mathrm{U}(1)_R$.

All findings below are presented strictly as independently reproducible symbolic and numerical results open to peer critique and verification rather than settled analytical proofs.

---

## Principal Verified Results (Gates `P6-00`–`P6-04`)

1. **Exact 32-Component STU Action, Wu Background, & 4-Parameter Covariant DeWitt $R_\xi$ Oracles (`src/p6_00_stu5d_dewitt_core.py`):**
   - Exact 2-jet forward-mode automatic differentiation (`ComplexDual`, `ComplexJet2`, `ObjJet2`) with factored horizon polynomial $\Delta_r(r) = (r^2 - r_+^2)(g^2 r^4 + \cdots)$ and spatially varying $32 \times 32$ DeWitt supermetric $\mathcal{G}_{\mathrm{DW}}(r,\theta)$ + $8 \times 8$ ghost metric $M_8(r,\theta) = \operatorname{diag}(\eta_{ab}, X_1^2, X_2^2, X_3^2)$.
   - Non-circular coordinate-space AD linearization check across all 32 components: **`5.64 × 10⁻¹⁶`** (Euclidean) and **`5.74 × 10⁻¹⁶`** (Lorentzian).
   - All 7 2D algebraic gauge/self-adjointness/BRST/adjoint oracles (`1A`–`1E`, $\xi_g = 0.4$, $\xi_A = (1.3, 1.9, 2.5)$): **`1.39 × 10⁻¹⁵`–`3.10 × 10⁻¹²`** (Euclidean) and **`2.47 × 10⁻¹⁶`–`6.70 × 10⁻¹²`** (Lorentzian).
   - Background EOMs across 5 regimes (`10⁻¹⁶`–`10⁻¹⁵` bulk; `1.47 × 10⁻⁸` at $u = 10^{-9}$), horizon bolt regularity `1.66 × 10⁻¹³`, Benchmark A BPS saturation `6.66 × 10⁻¹⁶`, complexified finite-$T_H$ Wu SUSY saddle holonomy `−0.999999999997` (`-2πi`).

2. **Zero-Shared-Code 1D Static 3-Charge Benchmark, $3\times 3$ Sherman–Morrison Norm-Flip Theorem, & Live FKS Gapping (`src/p6_01_stu5d_1d_benchmark.py`):**
   - Completely independent 12-component 1D radial ODE validates the full 2D 32-component code to **12–13 significant digits**: **`8.11 × 10⁻¹²`** ($n_\tau = 1$), **`1.92 × 10⁻¹²`** ($n_\tau = 2$), **`4.81 × 10⁻¹³`** ($n_\tau = 3$); 8-digit 4-parameter $R_\xi$ invariance (`3.60 × 10⁻⁸` on $\mathrm{SL}(2,\mathbb{R})$, `6.63 × 10⁻⁸`–`1.77 × 10⁻⁷` on $\mathrm{U}(1)^3$).
   - Exact $3\times 3$ Sherman–Morrison covariant DeWitt norm-flip theorem predicts $\mathrm{U}(1)^3$ slopes `(-76.1706, -24.7168, -2.9254)` vs. decoupled `(-76.9556, -25.3389, +34.4091)`: the two negative Cvetič–Gubser flavor modes stay negative (`DW < 0`) while the thermodynamically stable $R$-charge mode flips norm sign (`DW = +0.023 > 0`) and eigenvalue sign (`+34.41 → -2.93`), verified by live 1D ODE at $T_H = 5\times 10^{-5}$ to `0.018%` (`SL(2,R)`) and `0.76%`–`2.92%` (`U(1)^3`).
   - Exact equal-charge 5D closed-form law $\lambda_n^{\mathrm{cov}}/\lambda_n^{\mathrm{dec}} = -1/(2 + 6g^2 R^2)$ verified to **`3.62 × 10⁻⁷`** at $R = 0.80$ (cf. $-1/(1 + 6g^2 R^2)$ in 4D Paper V).
   - **Live dynamical FKS attractor gapping ($T_H = 10^{-4}$):** Both BF-bound dilatons lift strictly above zero in the coupled system ($\operatorname{Re}\lambda = \mathbf{+0.123204, +0.128392}$), whereas switching off vector–dilaton couplings drops the lowest dilaton mode falsely tachyonic ($\lambda = \mathbf{-0.000545 < 0}$).

3. **Full 2D 32-Component Bosonic Spectrum, 4-Parameter $R_\xi$ Sweep, & $n_\tau = 3$ $\mathcal{PT}$-EP Falsification (`src/p6_02_stu5d_3charge_spectrum_and_rxi.py`):**
   - Zero-free-parameter $\mathrm{SL}(2,\mathbb{R})$ tensor zero-mode agreement: Benchmark A real near-BPS **`69.8369` vs. `69.8571` (`0.029%`)** and complexified Wu SUSY saddle **`69.8342 − 0.0248i` (`0.033%`)** at $T_H = 3\times 10^{-4}$ ($h_{\mathrm{frac}} = 1.0000$, $\phi_{\mathrm{frac}} = 3.97\times 10^{-9}$, $\mathcal{B}_{\mathrm{res}} = 3.2\times 10^{-5}$); 3-grid convergence drift `2.01 × 10⁻⁴`; Benchmark B `61.0374` vs. `60.8993` (`0.227%`, $T_H = 10^{-3}$); Benchmark C equal-spin CLP **`67.6377` vs. `67.6701` (`0.048%`)**.
   - 5-corner 4-parameter $R_\xi \in [0.4, 2.5]^4$ sweep (a $6.25\times$ sweep, $+525\%$ from $0.4$ to $2.5$, shifting the pure-gauge sector $\Xi\mathcal{K}_{\mathrm{cov}}$ by $6.25\times$): spread **`8.20 × 10⁻⁴`** ($n_\tau = 2$), **`2.37 × 10⁻⁴`** ($n_\tau = 1$ FKS dilaton–vector pair $+0.10782$–$+0.10785 \pm 0.13355$–$0.13358\mathrm{i}$, $\phi_{\mathrm{frac}} = 0.86$), and `1.37 × 10⁻²` ($n_\tau = 1$ Cvetič–Gubser throat mode $-0.03598$ to $-0.03549$). On the complex Wu saddle at $n_\tau = 1$, all dilaton modes remain strictly gapped ($\min\operatorname{Re}\lambda = +0.106489 > 0$).
   - **$n_\tau = 3$ $\mathcal{PT}$-EP falsification:** An apparent complex pair `0.1378 ± 0.0106i` at `28 × 8, r_0 = 0.06` (`max |Im| = 0.01058`) is a BF-bound ($m_\phi^2 L^2 = -4$) dilaton box-continuum crossing artifact; increasing $r_0 = 0.06 \to 0.12$ (`32 × 10`) snaps the bulk mode strictly real (**`0.1413 + 0.0000i`**, `max |Im| = 1.6 × 10⁻¹³`), and scanning the true sub-continuum tensor window $T_H \in \{0.0075, 0.0085, 0.0092\}$ ($\lambda_3^{\mathrm{ten}} = +0.7740, +0.8755, +0.9464 < 1$, $h_{\mathrm{frac}} > 0.995$) confirms a 100% real spectrum (`max |Im| <= 9.90 × 10⁻¹⁵`).

4. **28-Component Gravitino + 2-Gaugino Complex SUSY Saddle, $32\times 28$ Local-SUSY Map $S_{\epsilon_-}$, & Holonomy Pairing (`src/p6_03_stu5d_complex_susy_28comp.py`):**
   - 28-component local-SUSY gauge invariance & BRST intertwining ($s_g = \pm 1$): `3.62 × 10⁻¹² / 3.57 × 10⁻¹²` and `2.96 × 10⁻¹² / 2.92 × 10⁻¹²`.
   - Global 2D Killing spinors on the complexified Wu saddle: **`1.894 × 10⁻¹⁰`** (`grav 1.89 × 10⁻¹⁰`, `gaug 1.75 × 10⁻¹³`) vs. **`3.565 × 10⁻³`** on the real near-BPS slice (7.3 decades larger).
   - Non-circular $32 \times 28$ Bose–Fermi map $S_{\epsilon_-}$: global 2D gauge-to-gauge intertwining **`5.28 × 10⁻⁹`**; non-pure-gauge on-shell intertwining **`8.50 × 10⁻⁶` vs. `2.82 × 10³`** (**`3.32 × 10⁸×`** suppression, `71.6%` non-gauge bosonic output with all five blocks $h, a^1, a^2, a^3, \delta\phi_\alpha$ excited).
   - Full 2D 28-component holonomy-shifted ladder (standardized unsquared $\Gamma$-trace ratio $\|\Gamma\cdot\psi\|/(\sqrt{5}\|\psi\|) \le 1.0 \times 10^{-5}$ at $T_H \le 10^{-3}$ on $28\times 10$, $\le 7.5 \times 10^{-5}$ at $T_H = 3\times 10^{-3}$): $|\lambda_{n_\tau}^{\mathrm{RS}}|/T_H = |n_\tau + \frac{1}{2}| c_{\mathrm{RS}}$ ($c_{\mathrm{RS}} \approx 7.342$, conjugate $-5/2 \leftrightarrow +3/2$ pairing **`3.56 × 10⁻⁴`** at $T_H = 10^{-3}$, `1.3 × 10⁻⁴` at $4\times 10^{-4}$), strictly bulk-resolved $O(1)$ gapped $G_{\pm 1/2}$ ($|\lambda| = 0.812 \to 0.837 \to 0.862$, $\operatorname{Re}\lambda = +0.445 \to +0.447 \to +0.449$, 4× $c_{\mathrm{scale}}$ Re-spread `9.71 × 10⁻⁴`), gapped off-chiral `(-,-)` ($|\lambda| = 0.26577$), gapped gauginos ($\chi_{\mathrm{frac}} \le 10^{-5}$ on zero modes), real near-BPS shift `13.258` vs. holonomy formula `13.264` (`0.045%`), and equal-spin CLP `BenchC` **`6.8815` vs. analytic `6.8771` (`0.065%`)**.

5. **Zero-Free-Parameter NHEG/BHIT Slopes, $\mathrm{U}(1)^5 \to \mathrm{U}(1)_R$ Theorem, & $\mathrm{SU}(1,1|1)$ Locking (`src/p6_04_stu5d_nheg_bhit_analytic.py`):**
   - Exact zero-FD 6-parameter Wu First Law: **`1.043 × 10⁻¹⁵`**; exact $S^3$ horizon measure $\sqrt{\det g_{S^3}} \propto \sin\theta\cos\theta$ to **`5.56 × 10⁻¹⁵`**.
   - Exact $5\times 5$ susceptibility scaling ($T_H = 10^{-3} \to 10^{-5}$, `sym = 3.1 × 10⁻¹³ → 1.2 × 10⁻¹⁰`): **1 unique finite $O(1)$ eigenvalue** (`+0.188464`) + **4 diverging $O(1/T_H)$ eigenvalues** (`T_H · χ = [-0.35429, +0.11242, +0.13694, +0.18323]`).
   - Exact $\mathrm{SU}(1,1|1)$ super-Schwarzian locking identity $K_R^{\mathrm{hol}} / C_{\mathrm{Sch}} = (\mathbf{n}_{\mathrm{hol}}^T \chi_{5\times 5}^{-1} \mathbf{n}_{\mathrm{hol}})^{-1} / C_{\mathrm{Sch}} \to 1$ ($\mathbf{n}_{\mathrm{hol}} = (1,1,-1,-1,-1)^T$): **`0.99970` (Bench A), `0.99976` (Bench B), `0.99977` (Bench C)** at $T_H = 10^{-4}$; complex saddle uninverted Maxwell integrability **`6.79 × 10⁻¹³`**.

---

## Reproducing All Results

Requirements: Python 3.10+, `numpy`, `scipy`, `matplotlib`.

```bash
# Fast 5-gate live verification (P6-00..P6-04 with --no-write, zero mutation) + cross-assertions + SHA-256 (~10 min):
bash reproduce_all.sh --verify-fast

# Full recomputation of all archived JSON datasets & 300-DPI 4-panel figure from scratch:
bash reproduce_all.sh --full
```

---

## Repository Layout

- `src/p6_00_stu5d_dewitt_core.py` — Gate `P6-00`: Exact 32-component 5D STU DeWitt 4-parameter $R_\xi$ core & 7 algebraic oracles
- `src/p6_01_stu5d_1d_benchmark.py` — Gate `P6-01`: Zero-shared-code 12-component 1D static RN–STU ODE, 12–13 digit parity, $3\times 3$ Sherman–Morrison norm-flip theorem, & live FKS gapping
- `src/p6_02_stu5d_3charge_spectrum_and_rxi.py` — Gate `P6-02`: Full 2D 32-component bosonic spectrum across Benchmarks A/B/C & complex Wu saddle, 5-corner 4-param $R_\xi$ sweep, & $n_\tau = 3$ BF-box $\mathcal{PT}$-EP falsification
- `src/p6_03_stu5d_complex_susy_28comp.py` — Gate `P6-03`: 28-component gravitino + 2-gaugino complex SUSY saddle, global Killing spinors, $32\times 28$ map $S_{\epsilon_-}$, & holonomy-shifted ladder
- `src/p6_04_stu5d_nheg_bhit_analytic.py` — Gate `P6-04`: Zero-FD 6-param First Law, zero-parameter analytic NHEG/BHIT slopes, $\mathrm{U}(1)^5 \to \mathrm{U}(1)_R$ reduction, & $\mathrm{SU}(1,1|1)$ locking
- `src/p6_05_render_figure.py` — 100% JSON-driven 300-DPI 4-panel publication figure renderer
- `src/verify_all_paper6.py` — Master 5-gate live verification & cross-gate assertion harness
- `data/gate_p6_00..04*.json` — Archived JSON datasets for all 5 gates
- `paper/paper.tex`, `paper/references.bib`, `paper/fig_p6_5d_stu_3charge.png`, `paper/kerr_ads5_stu_3charge_paper6_2026.pdf` — Manuscript sources, 300-DPI figure, & compiled 13-page PDF
- `MANIFEST_SHA256.txt` — Cryptographic SHA-256 manifest of all tracked repository files
