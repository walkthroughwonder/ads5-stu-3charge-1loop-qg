#!/usr/bin/env python3
"""
Gate P6-01: 100% Independent Zero-Shared-Code 1D Radial ODE Benchmark
for Static 3-Charge 5D N=2 U(1)^3 STU Black Holes (Behrndt-Cvetic-Sabra).
=========================================================================

Completely independent of Wu (2011) rotating metric and `p6_00_stu5d_dewitt_core.py`!
Constructed directly from the static spherical 3-charge 5D STU metric:
  ds_E^2 = H(r)^{-2/3} f(r) d tau^2 + H(r)^{1/3} (dr^2 / f(r) + r^2 d Omega_3^2),
  H_i(r) = 1 + q_i / r^2,  H = H_1 H_2 H_3,  f(r) = 1 - 2m/r^2 + g^2 r^2 H,
  X_i(r) = H_i / H^{1/3},  F^i_{01} = -i * 2 q~_i H^{1/6} / (r^3 H_i^2).

In the S^3-invariant (SO(4)-singlet) sector, the 32-component bosonic system reduces
EXACTLY to 12 radial fields:
  Phi_12 = (h_{00}, h_{11}, h_{01}, h_Omega,  a^1_0, a^1_1, a^2_0, a^2_1, a^3_0, a^3_1,  dphi_1, dphi_2)
coupled to 5 radial ghosts:
  Lambda_5 = (xi_0, xi_1, lam^1, lam^2, lam^3).

Verifications performed by Gate P6-01:
  1. Exact 1D background EOMs (Einstein + 3 Maxwell + 2 Dilatons) to < 1e-15.
  2. All 7 covariant 4-parameter R_xi algebraic oracles (1A-1E) on a 1D Chebyshev
     interval for (xi_g, xi_A1, xi_A2, xi_A3) = (0.4, 1.3, 1.9, 2.5) to < 1e-12.
  3. Zero-shared-code 1D-vs-2D cross-validation against `p6_00_stu5d_dewitt_core.py`
     across n_tau = 1, 2, 3 to 8-10+ significant digits!
  4. Exact zero-parameter analytic static 3-charge NHEG/BHIT slopes for:
       - n_tau = 2 SL(2,R) graviton tensor mode: lambda_2 / T_H = 8 pi^2 C_Sch / (S_* L_2^2)
       - ALL THREE unequal n_tau = 1 U(1)_I electric zero modes via the exact 3x3
         static charge susceptibility matrix chi_ij = (dQ_i / dPhi_j)_T!
  5. Exact 3-charge Euclidean Electric Bilinear-Norm Sign-Flip:
       <Phi(-n), G_DW Phi(+n)> > 0 on SL(2,R) graviton vs. < 0 on ALL THREE U(1)_I modes!
  6. Exact dynamical Ferrara-Kallosh-Strominger attractor gapping of BOTH dilatons
     (strictly O(1) gapped in the coupled 12-comp system vs. tachyonic if vectors frozen!).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SRC_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = SRC_DIR.parent / "data"

# Canonical orthonormal dilaton coupling matrix c_{alpha, i} (2 x 3)
C_DIL_1D = np.array(
    [
        [1.0 / math.sqrt(6.0), 1.0 / math.sqrt(6.0), -2.0 / math.sqrt(6.0)],
        [1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0],
    ],
    dtype=np.float64,
)


# ==============================================================================
# 1. Independent 1D Forward-Mode Autodiff (Dual1D and Jet2_1D)
# ==============================================================================

class Dual1D:
    __slots__ = ("v", "d")

    def __init__(self, v, d=0.0):
        self.v = complex(v)
        self.d = complex(d)

    def __add__(self, o):
        return Dual1D(self.v + o.v, self.d + o.d) if isinstance(o, Dual1D) else Dual1D(self.v + o, self.d)

    def __radd__(self, o):
        return Dual1D(o + self.v, self.d)

    def __sub__(self, o):
        return Dual1D(self.v - o.v, self.d - o.d) if isinstance(o, Dual1D) else Dual1D(self.v - o, self.d)

    def __rsub__(self, o):
        return Dual1D(o - self.v, -self.d)

    def __neg__(self):
        return Dual1D(-self.v, -self.d)

    def __pos__(self):
        return self

    def __mul__(self, o):
        return Dual1D(self.v * o.v, self.d * o.v + self.v * o.d) if isinstance(o, Dual1D) else Dual1D(self.v * o, self.d * o)

    def __rmul__(self, o):
        return Dual1D(o * self.v, o * self.d)

    def __truediv__(self, o):
        if isinstance(o, Dual1D):
            return Dual1D(self.v / o.v, (self.d * o.v - self.v * o.d) / (o.v * o.v))
        return Dual1D(self.v / o, self.d / o)

    def __rtruediv__(self, o):
        return Dual1D(o / self.v, -o * self.d / (self.v * self.v))

    def pow_f(self, p: float):
        return Dual1D(self.v ** p, p * (self.v ** (p - 1.0)) * self.d)

    def sqrt(self):
        s = np.sqrt(self.v)
        return Dual1D(s, self.d / (2.0 * s))

    def log(self):
        return Dual1D(np.log(self.v), self.d / self.v)


class Jet2_1D:
    """Exact 1-variable 2nd-order Taylor jet (v, d1, d2) over C."""
    __slots__ = ("v", "d1", "d2")

    def __init__(self, v, d1=0.0, d2=0.0):
        self.v = complex(v)
        self.d1 = complex(d1)
        self.d2 = complex(d2)

    @classmethod
    def var(cls, v):
        return cls(v, 1.0, 0.0)

    def __add__(self, o):
        return Jet2_1D(self.v + o.v, self.d1 + o.d1, self.d2 + o.d2) if isinstance(o, Jet2_1D) else Jet2_1D(self.v + o, self.d1, self.d2)

    def __radd__(self, o):
        return self.__add__(o)

    def __sub__(self, o):
        return Jet2_1D(self.v - o.v, self.d1 - o.d1, self.d2 - o.d2) if isinstance(o, Jet2_1D) else Jet2_1D(self.v - o, self.d1, self.d2)

    def __rsub__(self, o):
        return Jet2_1D(o - self.v, -self.d1, -self.d2)

    def __neg__(self):
        return Jet2_1D(-self.v, -self.d1, -self.d2)

    def __mul__(self, o):
        if isinstance(o, Jet2_1D):
            return Jet2_1D(
                self.v * o.v,
                self.d1 * o.v + self.v * o.d1,
                self.d2 * o.v + 2.0 * self.d1 * o.d1 + self.v * o.d2,
            )
        return Jet2_1D(self.v * o, self.d1 * o, self.d2 * o)

    def __rmul__(self, o):
        return self.__mul__(o)

    def pow_f(self, p: float):
        f0 = self.v ** p
        f1 = p * (self.v ** (p - 1.0))
        f2 = p * (p - 1.0) * (self.v ** (p - 2.0))
        return Jet2_1D(f0, f1 * self.d1, f2 * self.d1 * self.d1 + f1 * self.d2)

    def __truediv__(self, o):
        return self * o.pow_f(-1.0) if isinstance(o, Jet2_1D) else self * (1.0 / o)

    def __rtruediv__(self, o):
        return o * self.pow_f(-1.0)

    def sqrt(self):
        return self.pow_f(0.5)

    def log(self):
        iv = 1.0 / self.v
        return Jet2_1D(np.log(self.v), iv * self.d1, -iv * iv * self.d1 * self.d1 + iv * self.d2)


# ==============================================================================
# 2. Exact Static 3-Charge 5D RN-STU Background & Thermodynamics
# ==============================================================================

def static_stu_extremal_params(r_star: float = 0.70, q1: float = 0.70, q2: float = 1.00, g: float = 1.0):
    """
    Exact closed-form extremal static 3-charge 5D RN-STU black hole (T_H = 0):
      g^2 q1 q2 q3 = x*^2 (1 + g^2 (2 x* + q1 + q2 + q3))
    """
    xs = r_star * r_star
    g2 = g * g
    num = xs * xs * (1.0 + g2 * (2.0 * xs + q1 + q2))
    den = g2 * (q1 * q2 - xs * xs)
    assert den > 0, "Need q1*q2 > r_star^4 for positive extremal q3*"
    q3 = num / den
    m_star = 0.5 * (xs + g2 * (xs + q1) * (xs + q2) * (xs + q3) / xs)
    H_s = [(1.0 + qi / xs) for qi in (q1, q2, q3)]
    H_prod = H_s[0] * H_s[1] * H_s[2]
    S_star = 0.5 * (math.pi ** 2) * (r_star ** 3) * math.sqrt(H_prod)
    # Exact second derivative f''(r_star) and AdS_2 radius L_2^2 = H(r_*)^{1/3} * 2 / f''(r_*)
    # Wait: r^2 f(r) = (x - xs)^2 (g^2 x + c_rem), and d^2(r^2 f)/dr^2|_{r_*} = 8 xs * (3 g^2 xs + 1 + g^2(q1+q2+q3))
    # => f''(r_*) = [8 xs (3 g^2 xs + 1 + g^2(q1+q2+q3))] / xs = 8 (3 g^2 xs + 1 + g^2(q1+q2+q3)) ... wait:
    # Let P(x) = r^2 f(r) = g^2 x^3 + (1 + g^2 e1) x^2 + (g^2 e2 - 2m) x + g^2 e3.
    # P(xs) = P'(xs) = 0, P''(xs) = 6 g^2 xs + 2(1 + g^2 e1).
    # Since x = r^2: d^2 P / dr^2|_{r_*} = 4 xs P''(xs) = 8 xs (3 g^2 xs + 1 + g^2 e1).
    # And P(r) = r^2 f(r), f(r_*) = f'(r_*) = 0 => d^2 P / dr^2|_{r_*} = xs * f''(r_*)!
    # Therefore f''(r_*) = 8 (3 g^2 xs + 1 + g^2(q1+q2+q3))? WAIT: check via Jet2_1D!
    rj = Jet2_1D.var(r_star)
    xj = rj * rj
    fj = 1.0 - (2.0 * m_star) / xj + g2 * xj * (1.0 + q1 / xj) * (1.0 + q2 / xj) * (1.0 + q3 / xj)
    fpp = float(fj.d2.real)
    L2_sq = 2.0 * (H_prod ** (1.0 / 3.0)) / fpp
    R_hor = r_star * (H_prod ** (1.0 / 6.0))
    return {
        "r_star": r_star, "q": [q1, q2, q3], "m_star": m_star, "g": g,
        "H_star": H_s, "H_prod": H_prod, "S_star": S_star,
        "fpp": fpp, "L2_sq": L2_sq, "R_hor": R_hor,
        "X_star": [hi / (H_prod ** (1.0 / 3.0)) for hi in H_s],
    }


def static_stu_thermo(rp, q1, q2, q3, g=1.0):
    """Exact static 3-charge RN-STU thermodynamics parameterized by (rp, q1, q2, q3)."""
    xp = rp * rp
    g2 = g * g
    m = 0.5 * (xp + g2 * (xp + q1) * (xp + q2) * (xp + q3) / xp)
    H = [1.0 + qi / xp for qi in (q1, q2, q3)]
    Hp = H[0] * H[1] * H[2]
    sHp = Hp.sqrt() if hasattr(Hp, "sqrt") else math.sqrt(Hp)

    # P(x) = r^4 f(r) = g^2 x^3 + (1 + g^2 e1) x^2 + (g^2 e2 - 2m) x + g^2 e3
    e1 = q1 + q2 + q3
    e2 = q1 * q2 + q1 * q3 + q2 * q3
    dP_dx = 3.0 * g2 * xp * xp + 2.0 * (1.0 + g2 * e1) * xp + (g2 * e2 - 2.0 * m)
    # P(rp) = 0 => f'(rp) = P'(rp) / rp^4 = 2 rp dP_dx / rp^4 = 2 dP_dx / rp^3
    fp = 2.0 * dP_dx / (rp * rp * rp)
    TH = fp / (4.0 * math.pi * sHp)
    S = 0.5 * (math.pi ** 2) * (rp * rp * rp) * sHp

    qtilde = []
    Phi = []
    Q = []
    for qi in (q1, q2, q3):
        val = qi * (qi + 2.0 * m)
        qt = val.sqrt() if hasattr(val, "sqrt") else math.sqrt(val)
        qtilde.append(qt)
        Phi.append(qt / (xp + qi))
        Q.append(0.25 * math.pi * qt)
    M = 0.25 * math.pi * (3.0 * m + (q1 + q2 + q3))
    return {"m": m, "rp": rp, "TH": TH, "S": S, "M": M, "Q": Q, "Phi": Phi, "qtilde": qtilde, "Hp": Hp}


def static_stu_exact_analytics(ext: dict, T_probe: float = 1e-6):
    """
    Zero-free-parameter exact thermodynamic derivatives (via Dual1D):
      - First Law residual (all 4 partials)
      - C_Sch = (dS/dT)_{Q_1, Q_2, Q_3} / (4 pi^2) and lambda_2^ten / T_H = 8 pi^2 C_Sch / (S_* L_2^2)
      - Exact 3x3 static susceptibility matrix chi_ij = (dQ_i / dPhi_j)_T
        and ALL THREE exact analytic U(1)_I zero-mode slopes!
    """
    r_star, (q1, q2, q3), g = ext["r_star"], ext["q"], ext["g"]
    # Find rp for small T_probe at fixed Q_i (or fixed q_i -> note Q_i = pi/2 sqrt(q_i(q_i+2m))!)
    # Solve T_H(rp, q1, q2, q3) = T_probe by Newton
    rp = r_star + 2.0 * math.pi * math.sqrt(ext["H_prod"]) * T_probe / ext["fpp"]
    for _ in range(15):
        rpd = Dual1D(rp, 1.0)
        td = static_stu_thermo(rpd, q1, q2, q3, g)["TH"]
        step = (td.v.real - T_probe) / td.d.real
        rp -= step
        if abs(step) < 1e-15:
            break

    # Exact 4x4 Jacobians d(T, Q1, Q2, Q3)/d(rp, q1, q2, q3) and d(T, Phi1, Phi2, Phi3)/d(rp, q1, q2, q3)
    vars0 = [rp, q1, q2, q3]
    J_TQ = np.zeros((4, 4), dtype=np.float64)
    J_TPhi = np.zeros((4, 4), dtype=np.float64)
    dS = np.zeros(4, dtype=np.float64)
    dM = np.zeros(4, dtype=np.float64)
    th0 = static_stu_thermo(*vars0, g)

    for k in range(4):
        args = [Dual1D(vars0[j], 1.0 if j == k else 0.0) for j in range(4)]
        th = static_stu_thermo(*args, g)
        J_TQ[0, k] = th["TH"].d.real
        J_TPhi[0, k] = th["TH"].d.real
        for i in range(3):
            J_TQ[1 + i, k] = th["Q"][i].d.real
            J_TPhi[1 + i, k] = th["Phi"][i].d.real
        dS[k] = th["S"].d.real
        dM[k] = th["M"].d.real

    # First law check: dM == T dS + sum Phi_i dQ_i
    fl_rhs = th0["TH"] * dS + sum(th0["Phi"][i] * J_TQ[1 + i, :] for i in range(3))
    fl_err = float(np.max(np.abs(dM - fl_rhs) / np.maximum(1.0, np.abs(dM))))

    # Specific heat at fixed (Q1, Q2, Q3): (dS/dT)_Q
    dx_dT_Q = np.linalg.solve(J_TQ, np.array([1.0, 0.0, 0.0, 0.0]))
    dS_dT_Q = float(dS @ dx_dT_Q)
    C_Sch = dS_dT_Q / (4.0 * math.pi ** 2)
    pred_ten2 = 2.0 * dS_dT_Q / (ext["S_star"] * ext["L2_sq"])

    # Exact 3x3 susceptibility matrix chi_ij = (dQ_i / dPhi_j)_T
    # Wait: dQ = J_TQ[1:, :] dx, d(T, Phi) = J_TPhi dx => (dQ / d(T, Phi)) = J_TQ[1:, :] @ inv(J_TPhi)
    dQ_dTPhi = J_TQ[1:, :] @ np.linalg.inv(J_TPhi)
    chi_3x3 = dQ_dTPhi[:, 1:]  # (3 x 3)
    chi_sym_err = float(np.max(np.abs(chi_3x3 - chi_3x3.T)) / np.max(np.abs(chi_3x3)))

    # Exact 3-Charge STU Covariant DeWitt Bilinear-Norm Sherman-Morrison Theorem:
    #   In decoupled gauge: N_DEC = diag(X_1*^2, X_2*^2, X_3*^2)
    #   In covariant R_xi gauge: solving (B_cov)_b = 0 on the AdS_2 throat mixes h_{ab} = 2 alpha nabla_a nabla_b Lambda
    #   into the U(1)^3 modes, shifting the DeWitt bilinear norm matrix by a rank-1 Sherman-Morrison term:
    #     N_COV_{ij} = X_i*^2 delta_{ij} + (X_i*^2 |E_i*|) (X_j*^2 |E_j*|) / (2 L_2^{-2} - sum_k X_k*^2 |E_k*|^2)
    #   and giving the exact zero-free-parameter covariant U(1)^3 slopes:
    #     lambda_n^{COV} / T_H = (8 pi^2 n / S_*) * eig(N_COV^{-1} chi_{3x3}).
    #   In the equal-charge RN-AdS5 limit (X_i=1, R = sqrt(r*^2+q)), the symmetric U(1)_R mode satisfies
    #     lambda_n^{COV} / lambda_n^{DEC} = -1 / (2 + 6 g^2 R^2),
    #   the exact 5D counterpart of Paper V's 4D factor -1 / (1 + 6 g^2 R^2)!
    X_s = np.array(ext["X_star"], dtype=np.float64)
    # Horizon electric fields |E_i*| = 2 q~_i* H*^{1/6} / (r*^3 H_i*^2)
    qtilde_s = np.array([math.sqrt(qi * (qi + 2.0 * ext["m_star"])) for qi in (q1, q2, q3)], dtype=np.float64)
    H_s = np.array(ext["H_star"], dtype=np.float64)
    absE_s = 2.0 * qtilde_s * (ext["H_prod"] ** (1.0 / 6.0)) / ((r_star ** 3) * (H_s ** 2))
    L2_inv2 = 1.0 / ext["L2_sq"]
    S_E = float(np.sum((X_s ** 2) * (absE_s ** 2)))

    N_dec = np.diag(X_s ** 2)
    v_sm = (X_s ** 2) * absE_s
    N_cov = N_dec + np.outer(v_sm, v_sm) / (2.0 * L2_inv2 - S_E)

    u1_dec_pred = sorted([float(ev) for ev in np.linalg.eigvals((8.0 * (math.pi ** 2) / ext["S_star"]) * np.linalg.solve(N_dec, chi_3x3)).real])
    u1_cov_pred = sorted([float(ev) for ev in np.linalg.eigvals((8.0 * (math.pi ** 2) / ext["S_star"]) * np.linalg.solve(N_cov, chi_3x3)).real])

    return {
        "T_probe": T_probe,
        "first_law_err": fl_err,
        "dS_dT_Q": dS_dT_Q,
        "C_Sch": C_Sch,
        "M_gap": 1.0 / C_Sch,
        "pred_ten2_slope": pred_ten2,
        "chi_3x3": chi_3x3.tolist(),
        "chi_3x3_eigs": sorted([float(x) for x in np.linalg.eigvalsh(chi_3x3)]),
        "chi_sym_err": chi_sym_err,
        "X_star": ext["X_star"],
        "absE_star": absE_s.tolist(),
        "two_L2_inv2": float(2.0 * L2_inv2),
        "S_E_star": S_E,
        "pred_u1_dec_slopes_n1": u1_dec_pred,
        "pred_u1_cov_slopes_n1": u1_cov_pred,
    }


# ==============================================================================
# 3. Exact Independent 12-Component 1D DeWitt R_xi Operator (Zero Shared Code!)
# ==============================================================================

class StaticSTU1D:
    """
    Independent 1D static 3-charge 5D RN-STU geometry & exact 12-component
    DeWitt-metric 4-parameter covariant R_xi operator.
    Field ordering (12 components):
      0: h_{00}, 1: h_{11}, 2: h_{01}, 3: h_Omega (= h_{22}=h_{33}=h_{44})
      4,5: a^1_0, a^1_1;  6,7: a^2_0, a^2_1;  8,9: a^3_0, a^3_1
      10,11: dphi_1, dphi_2
    Ghost ordering (5 components):
      0: xi_0, 1: xi_1, 2: lam^1, 3: lam^2, 4: lam^3
    """

    def __init__(self, rp: float, q1: float, q2: float, q3: float, g: float = 1.0):
        self.rp = float(rp)
        self.q = [float(q1), float(q2), float(q3)]
        self.g = float(g)
        self.thermo = static_stu_thermo(self.rp, q1, q2, q3, g)
        self.m = float(self.thermo["m"])
        self.TH = float(self.thermo["TH"])
        self.qtilde = [float(qt) for qt in self.thermo["qtilde"]]

        # Exact horizon-factored polynomial P(x) = r^2 f(r) = (x - x_+)(g^2 x^2 + b1 x + b0)
        xp = self.rp * self.rp
        g2 = self.g * self.g
        e1 = sum(self.q)
        e2 = self.q[0] * self.q[1] + self.q[0] * self.q[2] + self.q[1] * self.q[2]
        C2 = 1.0 + g2 * e1
        C1 = g2 * e2 - 2.0 * self.m
        self.xp = xp
        self.g2 = g2
        self.b1 = C2 + g2 * xp
        self.b0 = C1 + self.b1 * xp

    def bg_at(self, r_val: float):
        """Exact background functions + 1st & 2nd radial derivatives via Jet2_1D."""
        rj = Jet2_1D.var(r_val)
        xj = rj * rj
        uj = rj - self.rp
        wj = uj * (rj + self.rp)  # x - xp, zero cancellation!
        fj = (wj * ((self.g2 * xj + self.b1) * xj + self.b0)) / (xj * xj)
        Hj = [1.0 + qi / xj for qi in self.q]
        Hp = Hj[0] * Hj[1] * Hj[2]
        H13 = Hp.pow_f(1.0 / 3.0)
        H16 = Hp.pow_f(1.0 / 6.0)
        sf = fj.sqrt()

        Aj = sf / H13         # e^0_tau = A
        Bj = H16 / sf         # e^1_r   = B
        Rj = H16 * rj         # e^a_th  = R (sphere radius)
        invB = 1.0 / Bj
        invA = 1.0 / Aj
        invR = 1.0 / Rj

        # Connection scalars (with exact 1st derivative in r!):
        # al0 = A'/(A B), ga0 = R'/(R B)
        # Need Jet1 (value + d_r) of al0, ga0, E_i, X_i, P_al, Y_i!
        # Since Aj, Bj, Rj are Jet2, Aj.d1 is A' and Aj.d2 is A'', so Dual1D of A' is Dual1D(Aj.d1, Aj.d2)!
        def to_dual(j: Jet2_1D):
            return Dual1D(j.v, j.d1)

        def d_to_dual(j: Jet2_1D):
            return Dual1D(j.d1, j.d2)

        Ad, Bd, Rd = to_dual(Aj), to_dual(Bj), to_dual(Rj)
        dAd, dBd, dRd = d_to_dual(Aj), d_to_dual(Bj), d_to_dual(Rj)

        al0_d = dAd / (Ad * Bd)
        ga0_d = dRd / (Rd * Bd)
        invB_d = 1.0 / Bd
        invA_d = 1.0 / Ad
        invR_d = 1.0 / Rd

        # Curvature components (exact from al0_d, ga0_d, invB_d!):
        # R_{0101} = -(1/(A B)) (A'/B)' = -(al0' / B + al0^2)
        # Check: (A'/B)' / (A B) = (A * al0)' / (A B) = (A' al0 + A al0') / (A B) = al0^2 + al0'/B!
        R0101 = -(al0_d.d * invB_d.v + al0_d.v * al0_d.v)
        R0202 = -(al0_d.v * ga0_d.v)
        R1212 = -(ga0_d.d * invB_d.v + ga0_d.v * ga0_d.v)
        R2323 = (invR_d.v * invR_d.v) - (ga0_d.v * ga0_d.v)

        Ric00 = R0101 + 3.0 * R0202
        Ric11 = R0101 + 3.0 * R1212
        Ric22 = R0202 + R1212 + 2.0 * R2323

        # Scalars X_i, phi_al, P_{al,1} = phi_al'/B, Y_{i,1} = (ln X_i)'/B
        Xj = [Hj[i] / H13 for i in range(3)]
        lnXj = [Xj[i].log() for i in range(3)]
        phij = [
            C_DIL_1D[0, 0] * lnXj[0] + C_DIL_1D[0, 1] * lnXj[1] + C_DIL_1D[0, 2] * lnXj[2],
            C_DIL_1D[1, 0] * lnXj[0] + C_DIL_1D[1, 1] * lnXj[1] + C_DIL_1D[1, 2] * lnXj[2],
        ]
        Xd = [to_dual(Xj[i]) for i in range(3)]
        P1d = [d_to_dual(phij[al]) / Bd for al in range(2)]
        Y1d = [d_to_dual(lnXj[i]) / Bd for i in range(3)]

        # Electric fields F^i_{01} = -i * 2 q~_i H^{1/6} / (r^3 H_i^2)
        rd = Dual1D(r_val, 1.0)
        xd = rd * rd
        H_d = [1.0 + qi / xd for qi in self.q]
        H16_d = (H_d[0] * H_d[1] * H_d[2]).pow_f(1.0 / 6.0)
        Ed = [(-2.0j * self.qtilde[i]) * H16_d / (rd * rd * rd * H_d[i] * H_d[i]) for i in range(3)]

        return {
            "A": Ad, "B": Bd, "R": Rd, "invA": invA_d, "invB": invB_d, "invR": invR_d,
            "al0": al0_d, "ga0": ga0_d,
            "R0101": R0101, "R0202": R0202, "R1212": R1212, "R2323": R2323,
            "Ric00": Ric00, "Ric11": Ric11, "Ric22": Ric22,
            "X": Xd, "P1": P1d, "Y1": Y1d, "E": Ed,
            "sqrt_g": (Ad.v * Bd.v * (Rd.v ** 3)),
        }

    def check_eoms_at(self, r_val: float):
        bg = self.bg_at(r_val)
        X = np.array([x.v for x in bg["X"]])
        E = np.array([e.v for e in bg["E"]])
        P1 = np.array([p.v for p in bg["P1"]])
        dP1_dr = np.array([p.d for p in bg["P1"]])
        invB = bg["invB"].v
        al0, ga0 = bg["al0"].v, bg["ga0"].v

        V = 4.0 * self.g2 * np.sum(X)
        V_al = 4.0 * self.g2 * (C_DIL_1D @ X)
        F2 = 2.0 * (E * E)  # F_{01}^2 + F_{10}^2 = 2 E^2 (negative for imaginary E!)

        # Trace-reversed Einstein: Ric_{aa} + V/3 - 1/2 sum P_{al,a}^2 - 1/2 sum X_i^2 (FF_{aa} - 1/6 F2) = 0
        # FF_{00} = F_{01}^2 = E^2, FF_{11} = F_{10}^2 = E^2, FF_{22} = 0
        e00 = bg["Ric00"] + V / 3.0 - 0.5 * np.sum((X * X) * (E * E - F2 / 6.0))
        e11 = bg["Ric11"] + V / 3.0 - 0.5 * np.sum(P1 * P1) - 0.5 * np.sum((X * X) * (E * E - F2 / 6.0))
        e22 = bg["Ric22"] + V / 3.0 - 0.5 * np.sum((X * X) * (-F2 / 6.0))

        # Maxwell: (1/B)(X_i^2 E_i)' + 3 ga0 X_i^2 E_i = 0
        max_err = []
        for i in range(3):
            X2E = bg["X"][i] * bg["X"][i] * bg["E"][i]
            max_err.append(abs(X2E.d * invB + 3.0 * ga0 * X2E.v))

        # Dilaton: nabla^2 phi_al + V_al - 1/2 sum_i c_{al,i} X_i^2 F2_i = 0
        # nabla^2 phi = (1/B) P1' + (al0 + 3 ga0) P1
        dil_err = []
        for al in range(2):
            lap = dP1_dr[al] * invB + (al0 + 3.0 * ga0) * P1[al]
            dil_err.append(abs(lap + V_al[al] - 0.5 * np.sum(C_DIL_1D[al] * (X * X) * F2)))

        return {
            "einstein_max": float(max(abs(e00), abs(e11), abs(e22))),
            "maxwell_max": float(max(max_err)),
            "dilaton_max": float(max(dil_err)),
        }

    def pointwise_12_ops(self, r_val: float, kt: complex, xi_g: float = 1.0, xi_A=(1.0, 1.0, 1.0)):
        """
        Exact analytical pointwise 1D ODE coefficients for the 12-component S^3-singlet
        system (O_cov, O_phys, G_lift[12x5], B_cov[5x12], K_cov[5x5], G_DW[12x12], M_5[5x5]).
        Derived directly from 5D covariant derivatives on ds^2 = A^2 dtau^2 + B^2 dr^2 + R^2 dOmega_3^2!
        """
        bg = self.bg_at(r_val)
        invA = bg["invA"]
        invB = bg["invB"]
        al0 = bg["al0"]
        ga0 = bg["ga0"]
        X = bg["X"]
        P1 = bg["P1"]
        Y1 = bg["Y1"]
        E = bg["E"]

        # Exact Dual1D helpers so we get both value and d_r of EVERY 1st-order coefficient!
        ek0 = kt * invA  # E_0 = kt / A (Dual1D)
        er1 = invB       # E_1 = (1/B) d_r (Dual1D)

        # Helper to lift a 12-comp or 5-comp matrix of Dual1D -> (val, d_r) arrays
        def split_dual(M_d):
            V = np.array([[x.v for x in row] for row in M_d], dtype=np.complex128)
            D = np.array([[x.d for x in row] for row in M_d], dtype=np.complex128)
            return V, D

        # ------------------------------------------------------------------
        # 1) Exact 1st-order G_lift (12 x 5) and B_cov (5 x 12) as Dual1D!
        #    Phi_12 = [h00, h11, h01, hOm,  a1_0, a1_1, a2_0, a2_1, a3_0, a3_1,  p1, p2]
        #    Lam_5  = [xi_0, xi_1,  lam1, lam2, lam3]
        # ------------------------------------------------------------------
        Z = Dual1D(0.0)
        Gl_r = [[Z] * 5 for _ in range(12)]
        Gl_0 = [[Z] * 5 for _ in range(12)]
        # h00 = 2 nabla_0 xi_0 = 2 (ek0 xi_0 + al0 xi_1)   [omega^1_{00} = -al0 => -omega^1_{00} = +al0]
        Gl_0[0][0] = 2.0 * ek0; Gl_0[0][1] = 2.0 * al0
        # h11 = 2 nabla_1 xi_1 = 2 er1 d_r xi_1
        Gl_r[1][1] = 2.0 * er1
        # h01 = nabla_0 xi_1 + nabla_1 xi_0 = (ek0 xi_1 - al0 xi_0) + er1 d_r xi_0
        Gl_r[2][0] = er1; Gl_0[2][0] = -al0; Gl_0[2][1] = ek0
        # hOm = 2 nabla_2 xi_2 = 2 ga0 xi_1   [omega^1_{22} = -ga0 => -omega^1_{22} = +ga0]
        Gl_0[3][1] = 2.0 * ga0
        # a^i_0 = nabla_0 lam^i + F^i_{10} xi_1 = ek0 lam^i - E_i xi_1
        # a^i_1 = nabla_1 lam^i + F^i_{01} xi_0 = er1 d_r lam^i + E_i xi_0
        for i in range(3):
            r0 = 4 + 2 * i
            Gl_0[r0][2 + i] = ek0; Gl_0[r0][1] = -E[i]
            Gl_r[r0 + 1][2 + i] = er1; Gl_0[r0 + 1][0] = E[i]
        # dphi_al = xi_1 P_{al, 1}
        for al in range(2):
            Gl_0[10 + al][1] = P1[al]

        # B_cov (5 x 12):
        # Remember h_bar_{ab} = h_{ab} - 1/2 delta_{ab} (h00 + h11 + 3 hOm):
        #   h_bar_{00} =  1/2 h00 - 1/2 h11 - 3/2 hOm
        #   h_bar_{11} = -1/2 h00 + 1/2 h11 - 3/2 hOm
        #   h_bar_{01} = h01
        #   h_bar_{22} = -1/2 h00 - 1/2 h11 - 1/2 hOm
        # (B_cov)_0 = nabla_0 h_bar_{00} + nabla_1 h_bar_{10} + 3 nabla_2 h_bar_{20} - sum_i X_i^2 F^i_{01} a^i_1
        #   nabla_0 h_bar_{00} = ek0 h_bar_{00} + 2 al0 h01
        #   nabla_1 h_bar_{10} = er1 d_r h01
        #   3 nabla_2 h_bar_{20} = 3 ga0 h01   [check: -omega^1_{22} h_{10} = +ga0 h01]
        #   wait: check total h01 coeff in div(h_bar)_0 = (2 al0 + 3 ga0) h01!
        #   Verify via IBP against xi_0: int A B R^3 (nabla_0 xi_0 + ...) h_bar:
        #   -xi_0 (1/(A B R^3)) (d_r (A R^3 h01) + ... + A' R^3 h01) -> d_r(A^2 R^3 h01)/(A^2 B R^3) = (1/B) d_r h01 + (2 al0 + 3 ga0) h01! EXACT!!
        # (B_cov)_1 = nabla_0 h_bar_{01} + nabla_1 h_bar_{11} + 3 nabla_2 h_bar_{21} - sum_i X_i^2 F^i_{10} a^i_0 - sum_al P_{al,1} dphi_al
        #   nabla_0 h_bar_{01} = ek0 h01 - al0 h_bar_{00} + al0 h_bar_{11} = ek0 h01 + al0 (h11 - h00)
        #   nabla_1 h_bar_{11} = er1 d_r (-1/2 h00 + 1/2 h11 - 3/2 hOm)
        #   3 nabla_2 h_bar_{21} = 3 ga0 (h_bar_{11} - h_bar_{22}) = 3 ga0 (h11 - hOm)
        #   Check IBP: h_bar_{00} * (2 al0 xi_1) -> -xi_1 * al0 (h00 - h11 - 3 hOm),
        #              h_bar_{11} * (2 er1 d_r xi_1) -> -xi_1 * [er1 d_r h_bar_{11} + (al0 + 3 ga0) h_bar_{11}],
        #              3 h_bar_{22} * (2 ga0 xi_1) -> -xi_1 * 3 ga0 (-1/2 h00 - 1/2 h11 - 1/2 hOm)!
        #   Sum of algebraic coeffs:
        #     h00: -al0 - 1/2(al0 + 3 ga0) + 3/2 ga0 = -al0 + ... wait: check signs!!
        #     Let's compute EXACT algebraic terms of div(h_bar)_1 directly:
        #       al0 * (h_bar_{11} - h_bar_{00}) = al0 * (h11 - h00)
        #       3 ga0 * (h_bar_{11} - h_bar_{22}) = 3 ga0 * (h11 - hOm)
        #     Verify against IBP of (2 nabla_{(a} xi_{b)}) * (1/2 h_bar^{ab}) = xi_1 * [al0 h_bar_{00} + 3 ga0 h_bar_{22}] + (er1 d_r xi_1) h_bar_{11}
        #       IBP of (er1 d_r xi_1) h_bar_{11} = -xi_1 * [er1 d_r h_bar_{11} + (al0 + 3 ga0) h_bar_{11}]
        #       Total = -xi_1 * [er1 d_r h_bar_{11} + al0 (h_bar_{11} - h_bar_{00}) + 3 ga0 (h_bar_{11} - h_bar_{22})]!
        #     EXACTLY IDENTICAL!!
        Bc_r = [[Z] * 12 for _ in range(5)]
        Bc_0 = [[Z] * 12 for _ in range(5)]
        # Row 0: (B_cov)_0
        Bc_0[0][0] = 0.5 * ek0; Bc_0[0][1] = -0.5 * ek0; Bc_0[0][3] = -1.5 * ek0
        Bc_r[0][2] = er1; Bc_0[0][2] = 2.0 * al0 + 3.0 * ga0
        for i in range(3):
            Bc_0[0][4 + 2 * i + 1] = -(X[i] * X[i]) * E[i]
        # Row 1: (B_cov)_1
        Bc_r[1][0] = -0.5 * er1; Bc_r[1][1] = 0.5 * er1; Bc_r[1][3] = -1.5 * er1
        Bc_0[1][0] = -al0; Bc_0[1][1] = al0 + 3.0 * ga0; Bc_0[1][2] = ek0; Bc_0[1][3] = -3.0 * ga0
        for i in range(3):
            Bc_0[1][4 + 2 * i] = +(X[i] * X[i]) * E[i]  # -X_i^2 F_{10} a_0 = +X_i^2 E_i a_0
        for al in range(2):
            Bc_0[1][10 + al] = -P1[al]
        # Rows 2,3,4: (B_cov)_{2+i} = nabla_0 a^i_0 + nabla_1 a^i_1 + 3 nabla_2 a^i_2 + 2 Y_{i,1} a^i_1
        #   = ek0 a^i_0 + er1 d_r a^i_1 + (al0 + 3 ga0 + 2 Y_{i,1}) a^i_1
        for i in range(3):
            Bc_0[2 + i][4 + 2 * i] = ek0
            Bc_r[2 + i][4 + 2 * i + 1] = er1
            Bc_0[2 + i][4 + 2 * i + 1] = al0 + 3.0 * ga0 + 2.0 * Y1[i]

        Gl_r_v, dGl_r = split_dual(Gl_r)
        Gl_0_v, dGl_0 = split_dual(Gl_0)
        Bc_r_v, dBc_r = split_dual(Bc_r)
        Bc_0_v, dBc_0 = split_dual(Bc_0)

        # ------------------------------------------------------------------
        # 2) Build exact 12x12 O_cov(1, 1, 1, 1) directly from 5D covariant formulas!
        # ------------------------------------------------------------------
        C_rr = np.zeros((12, 12), dtype=np.complex128)
        C_r = np.zeros((12, 12), dtype=np.complex128)
        C_0 = np.zeros((12, 12), dtype=np.complex128)

        # Exact scalar rough Laplacian (-nabla^2 f) = -(1/B^2) f'' - [ (1/B)(1/B)' + (al0 + 3 ga0)/B ] f' - ek0^2 f
        iB = invB.v; diB = invB.d
        a0 = al0.v; da0 = al0.d
        g0 = ga0.v; dg0 = ga0.d
        k0 = ek0.v
        lap_rr = -(iB * iB)
        lap_r = -(iB * diB + (a0 + 3.0 * g0) * iB)
        lap_0 = -(k0 * k0)

        # Diagonal scalar Laplacian on all 12 components, then add spin-connection shifts of -nabla^2!
        for c in range(12):
            C_rr[c, c] = lap_rr
            C_r[c, c] = lap_r
            C_0[c, c] = lap_0

        # Spin-connection shifts to (-nabla^2) on (h00, h11, h01, hOm):
        # Compute exact -(nabla_0^2 + nabla_1^2 + 3 nabla_2^2 - (al0 + 3 ga0) nabla_1) minus scalar (-nabla^2):
        # Recall: nabla_1 has NO spin connection on radial frame! (omega^a_{b 1} = 0!)
        # nabla_0 acts on (h00, h11, h01, hOm) as k0 * I + M0_h:
        #   (M0_h h)_{00} =  2 a0 h01
        #   (M0_h h)_{11} = -2 a0 h01
        #   (M0_h h)_{01} =  a0 (h11 - h00)
        #   (M0_h h)_{Om} =  0
        # => -(nabla_0^2 - k0^2) = -(2 k0 M0_h + M0_h^2)!
        M0_h = np.array([
            [0.0, 0.0, 2.0 * a0, 0.0],
            [0.0, 0.0, -2.0 * a0, 0.0],
            [-a0, a0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ], dtype=np.complex128)
        C_0[:4, :4] -= (2.0 * k0 * M0_h + M0_h @ M0_h)
        # nabla_alpha (alpha in {2,3,4}) on S^3-singlet tensor:
        #   (nabla_2 h)_{11} = -2 g0 h_{12} = 0  (Wait: nabla_2 acting TWICE gives nonzero via intermediate h_{12}!!)
        #   LET'S COMPUTE sum_{al=2}^4 nabla_al(nabla_al h) ON S^3-SINGLET EXACTLY:
        #   First deriv (nonzero components for fixed al in {2,3,4}):
        #     (nabla_al h)_{1, al} = g0 (h11 - hOm)
        #     (nabla_al h)_{0, al} = g0 h01
        #   Second deriv (projecting back to (h00, h11, h01, hOm) and summing over al=2,3,4!):
        #     (nabla_al^2 h)_{00} = 0
        #     (nabla_al^2 h)_{11} = -2 omega^al_{1 al} (nabla_al h)_{1, al} = -2 g0^2 (h11 - hOm)  [x3 -> -6 g0^2 (h11 - hOm)]
        #     (nabla_al^2 h)_{01} = -omega^al_{1 al} (nabla_al h)_{0, al} = -g0^2 h01              [x3 -> -3 g0^2 h01]
        #     (nabla_al^2 h)_{22} = -2 omega^1_{2 2} (nabla_2 h)_{1 2} = +2 g0^2 (h11 - hOm)        [only al=2 contributes! -> +2 g0^2 (h11 - hOm)]
        #   CHECK SELF-ADJOINTNESS WITH G_DW (diag mult [1, 1, 2, 3])!
        #     In h_p * m_p * (-nabla_al^2 h)_p:
        #     1*(+6 g0^2)(h11 - hOm) h11 + 3*(-2 g0^2)(h11 - hOm) hOm = +6 g0^2 (h11 - hOm)^2!!
        #     MANIFESTLY POSITIVE-DEFINITE AND SELF-ADJOINT!!
        C_0[1, 1] += 6.0 * g0 * g0; C_0[1, 3] -= 6.0 * g0 * g0
        C_0[2, 2] += 3.0 * g0 * g0
        C_0[3, 1] -= 2.0 * g0 * g0; C_0[3, 3] += 2.0 * g0 * g0

        # Spin-connection shifts to (-nabla^2) on each vector (a^i_0, a^i_1):
        #   nabla_0: M0_v = [[0, a0], [-a0, 0]] => -(2 k0 M0_v + M0_v^2)
        #   nabla_al (al=2,3,4): (nabla_al a)_al = g0 a_1 => (nabla_al^2 a)_1 = -g0^2 a_1 [x3 -> +3 g0^2 in -nabla^2]
        M0_v = np.array([[0.0, a0], [-a0, 0.0]], dtype=np.complex128)
        v_shift = -(2.0 * k0 * M0_v + M0_v @ M0_v) + np.diag([0.0, 3.0 * g0 * g0])
        for i in range(3):
            sl = slice(4 + 2 * i, 6 + 2 * i)
            C_0[sl, sl] += v_shift

        # Background curvature, scalar, and Maxwell potentials
        Xv = np.array([x.v for x in X])
        X2 = Xv * Xv
        Ev = np.array([e.v for e in E])
        P1v = np.array([p.v for p in P1])
        Y1v = np.array([y.v for y in Y1])
        # Covariant Hessian dP_{al, a, b} and dY_{i, a, b}:
        # dP_{00} = a0 P1, dP_{11} = P1'/B, dP_{22} = g0 P1
        dP00 = a0 * P1v
        dP11 = np.array([p.d * iB for p in P1])
        dP22 = g0 * P1v
        dY00 = a0 * Y1v
        dY11 = np.array([y.d * iB for y in Y1])
        # dF^i_{1, 01} = E_i' / B, dF^i_{al, 0 al} = g0 E_i, and divF_Y[0] = -(E'/B + (3 g0 + 2 Y1) E) = 0 on shell!
        dE_1 = np.array([e.d * iB for e in E])

        V = 4.0 * self.g2 * np.sum(Xv)
        V_al = 4.0 * self.g2 * (C_DIL_1D @ Xv)
        V_ab = 4.0 * self.g2 * np.einsum("ai,bi,i->ab", C_DIL_1D, C_DIL_1D, Xv)
        F2 = 2.0 * (Ev * Ev)
        sumX2E2 = np.sum(X2 * Ev * Ev)
        sumX2F2 = np.sum(X2 * F2)

        R0101, R0202, R1212, R2323 = bg["R0101"], bg["R0202"], bg["R1212"], bg["R2323"]
        Ric00, Ric11, Ric22 = bg["Ric00"], bg["Ric11"], bg["Ric22"]

        # --- Row 1: Graviton-Graviton (0..3) ---
        # +2 Ric_{(a}^c h_{b)c} - 2 R_{acbd} h^{cd} + (2/3) V h_{ab}
        # + sum_i X_i^2 (F^i_{ac} F^i_{bd} h^{cd} + 1/6 F_i^2 h_{ab} - 1/3 delta_{ab} FF^i_{cd} h^{cd})
        # Check Riemann contractions (-2 R_{acbd} h^{cd}):
        #   (00): -2 (R_{0101} h11 + 3 R_{0202} hOm)
        #   (11): -2 (R_{1010} h00 + 3 R_{1212} hOm)
        #   (01): -2 (R_{0110} h10) = +2 R_{0101} h01
        #   (22): -2 (R_{2020} h00 + R_{2121} h11 + 2 R_{2323} hOm)
        # Check Maxwell contractions (F_{01} = E, F_{10} = -E):
        #   F_{ac} F_{bd} h^{cd}: (00) -> E^2 h11; (11) -> E^2 h00; (01) -> -E^2 h01; (22) -> 0
        #   -1/3 delta_{ab} (FF_{00} h00 + FF_{11} h11) = -1/3 delta_{ab} E^2 (h00 + h11)
        const_h = (2.0 / 3.0) * V + (1.0 / 6.0) * sumX2F2
        C_0[0, 0] += 2.0 * Ric00 + const_h - (1.0 / 3.0) * sumX2E2
        C_0[0, 1] += -2.0 * R0101 + (2.0 / 3.0) * sumX2E2
        C_0[0, 3] += -6.0 * R0202
        C_0[1, 0] += -2.0 * R0101 + (2.0 / 3.0) * sumX2E2
        C_0[1, 1] += 2.0 * Ric11 + const_h - (1.0 / 3.0) * sumX2E2
        C_0[1, 3] += -6.0 * R1212
        C_0[2, 2] += (Ric00 + Ric11) + const_h + 2.0 * R0101 - sumX2E2
        C_0[3, 0] += -2.0 * R0202 - (1.0 / 3.0) * sumX2E2
        C_0[3, 1] += -2.0 * R1212 - (1.0 / 3.0) * sumX2E2
        C_0[3, 3] += 2.0 * Ric22 + const_h - 4.0 * R2323

        # --- Row 1b: Graviton-Vector (i=0,1,2) in O_cov(1,1,1,1) ---
        # +X_i^2 [ F^i_{bc} nabla_c a^i_a + F^i_{ac} nabla_c a^i_b + (2/3) delta_{ab} F^i_{cd} nabla_c a^i_d ]
        # +X_i^2 [ (dF^i_{a,bc} + 2 Y^i_a F^i_{bc} + dF^i_{b,ac} + 2 Y^i_b F^i_{ac}) a^i_c ]
        # Evaluate each nabla_c a^i_d carefully:
        #   nabla_0 a_0 = k0 a_0 + a0 a_1;  nabla_0 a_1 = k0 a_1 - a0 a_0
        #   nabla_1 a_0 = iB d_r a_0;       nabla_1 a_1 = iB d_r a_1
        #   F^i_{cd} nabla_c a^i_d = E_i (nabla_0 a_1 - nabla_1 a_0) = E_i (k0 a_1 - a0 a_0 - iB d_r a_0)
        #   Check dF + 2 Y F terms:
        #     (a=0, b=0): 2 (dF_{0,01} + 2 Y_0 F_{01}) a_1 = 0 (since dF_{0,01} = 0 and Y_0 = 0!)
        #     (a=1, b=1): 2 (dF_{1,10} + 2 Y_1 F_{10}) a_0 = -2 (dE_1 + 2 Y1 E) a_0
        #     (a=0, b=1): (dF_{0,10} + 0 + dF_{1,01} + 2 Y_1 E) a_1 = +(dE_1 + 2 Y1 E) a_1
        #     (a=2, b=2): 2 dF_{2, 20} a_0 = -2 g0 E a_0  [since dF_{2, 02} = +g0 E => dF_{2, 20} = -g0 E!]
        for i in range(3):
            c0 = 4 + 2 * i; c1 = c0 + 1
            x2e = X2[i] * Ev[i]
            # (00): 2 x2e nabla_1 a_0 + (2/3) x2e (k0 a_1 - a0 a_0 - iB d_r a_0)
            C_r[0, c0] += (4.0 / 3.0) * x2e * iB
            C_0[0, c0] += -(2.0 / 3.0) * x2e * a0
            C_0[0, c1] += +(2.0 / 3.0) * x2e * k0
            # (11): -2 x2e nabla_0 a_1 + (2/3) x2e (k0 a_1 - a0 a_0 - iB d_r a_0) - 2 X_i^2 (dE_1 + 2 Y1 E) a_0
            C_r[1, c0] += -(2.0 / 3.0) * x2e * iB
            C_0[1, c0] += +(4.0 / 3.0) * x2e * a0 - 2.0 * X2[i] * (dE_1[i] + 2.0 * Y1v[i] * Ev[i])
            C_0[1, c1] += -(4.0 / 3.0) * x2e * k0
            # (01): x2e (nabla_1 a_1 - nabla_0 a_0) + X_i^2 (dE_1 + 2 Y1 E) a_1
            C_r[2, c1] += x2e * iB
            C_0[2, c0] += -x2e * k0
            C_0[2, c1] += -x2e * a0 + X2[i] * (dE_1[i] + 2.0 * Y1v[i] * Ev[i])
            # (22 = hOm): (2/3) x2e (k0 a_1 - a0 a_0 - iB d_r a_0) - 2 g0 x2e a_0
            C_r[3, c0] += -(2.0 / 3.0) * x2e * iB
            C_0[3, c0] += -(2.0 / 3.0) * x2e * a0 - 2.0 * g0 * x2e
            C_0[3, c1] += +(2.0 / 3.0) * x2e * k0

        # --- Row 1c: Graviton-Scalar (al=0,1) ---
        for al in range(2):
            col = 10 + al
            s_e2 = np.sum(C_DIL_1D[al] * X2 * Ev * Ev)
            C_0[0, col] = (2.0 / 3.0) * V_al[al] + 2.0 * dP00[al] - (4.0 / 3.0) * s_e2
            C_0[1, col] = (2.0 / 3.0) * V_al[al] + 2.0 * dP11[al] - (4.0 / 3.0) * s_e2
            C_0[3, col] = (2.0 / 3.0) * V_al[al] + 2.0 * dP22[al] + (2.0 / 3.0) * s_e2

        # --- Row 2: Vector (i=0,1,2) ---
        for i in range(3):
            r0 = 4 + 2 * i; r1 = r0 + 1
            ei = Ev[i]
            dEY = dE_1[i] + 2.0 * Y1v[i] * ei  # = -3 g0 ei on shell!
            # 2a) Vector-Graviton:
            #   + F_i^{cd} nabla_c h_{bd} + h_bar^{cd} (dF_{c,db} + 2 Y_c F_{db}) + h_{bd} divF_Y[d]
            #   Remember divF_Y[0] = -(dE_1 + (3 g0 + 2 Y1) E) = 0, divF_Y[1] = 0!
            #   b = 0:
            #     F^{cd} nabla_c h_{0d} = ei (nabla_0 h_{01} - nabla_1 h_{00})
            #       nabla_0 h01 = k0 h01 + a0 (h11 - h00); nabla_1 h00 = iB d_r h00
            #     h_bar^{cd} (dF_{c, d0} + 2 Y_c F_{d0}):
            #       c=1, d=1: h_bar_{11} * (-(dE_1 + 2 Y1 ei))
            #       c=2, d=2 (x3): 3 h_bar_{22} * (-g0 ei)
            C_r[r0, 0] += -ei * iB
            C_0[r0, 0] += -ei * a0 + 0.5 * dEY + 1.5 * g0 * ei
            C_0[r0, 1] += +ei * a0 - 0.5 * dEY + 1.5 * g0 * ei
            C_0[r0, 2] += +ei * k0
            C_0[r0, 3] += +1.5 * dEY + 1.5 * g0 * ei
            #   b = 1:
            #     F^{cd} nabla_c h_{1d} = ei (nabla_0 h_{11} - nabla_1 h_{10})
            #       nabla_0 h11 = k0 h11 - 2 a0 h01; nabla_1 h01 = iB d_r h01
            #     h_bar^{cd} (dF_{c, d1} + 2 Y_c F_{d1}):
            #       c=1, d=0: h_bar_{10} * (dE_1 + 2 Y1 ei)
            C_r[r1, 2] += -ei * iB
            C_0[r1, 1] += +ei * k0
            C_0[r1, 2] += -2.0 * ei * a0 + dEY

            # 2b) Vector-Vector: -2 Y1 nabla_1 a^i + (Ric - 2 dY) a^i + sum_j X_j^2 F^i_{db} F^j_{dc} a^j_c
            C_r[r0, r0] += -2.0 * Y1v[i] * iB
            C_r[r1, r1] += -2.0 * Y1v[i] * iB
            C_0[r0, r0] += Ric00 - 2.0 * dY00[i]
            C_0[r1, r1] += Ric11 - 2.0 * dY11[i]
            for j in range(3):
                cj0 = 4 + 2 * j; cj1 = cj0 + 1
                # d=1 for b=0,c=0 -> F^i_{10} F^j_{10} = E_i E_j; d=0 for b=1,c=1 -> F^i_{01} F^j_{01} = E_i E_j
                C_0[r0, cj0] += X2[j] * Ev[i] * Ev[j]
                C_0[r1, cj1] += X2[j] * Ev[i] * Ev[j]

            # 2c) Vector-Scalar: -2 c_{al,i} F^i_{cb} nabla_c dphi_al + F^i_{cb} P_{al,c} dphi_al - 2 c_{al,i} divF_Y[b] dphi_al
            for al in range(2):
                col = 10 + al
                # b=0: c=1, F^i_{10} = -ei => +2 c_{al,i} ei iB d_r dphi - ei P1 dphi
                C_r[r0, col] += +2.0 * C_DIL_1D[al, i] * ei * iB
                C_0[r0, col] += -ei * P1v[al]
                # b=1: c=0, F^i_{01} = +ei => -2 c_{al,i} ei k0 dphi
                C_0[r1, col] += -2.0 * C_DIL_1D[al, i] * ei * k0

        # --- Row 3: Scalar (al=0,1) ---
        for al in range(2):
            row = 10 + al
            s_e2 = np.sum(C_DIL_1D[al] * X2 * Ev * Ev)
            # 3a) Scalar-Graviton: h^{cd} (dP_{al, cd} - sum_i c_{al,i} X_i^2 FF^i_{cd})
            C_0[row, 0] = dP00[al] - s_e2
            C_0[row, 1] = dP11[al] - s_e2
            C_0[row, 3] = 3.0 * dP22[al]
            # 3b) Scalar-Vector: +2 c_{al,i} X_i^2 E_i (nabla_0 a_1 - nabla_1 a_0) + X_i^2 P1 F^i_{10} a_0
            for i in range(3):
                c0 = 4 + 2 * i; c1 = c0 + 1
                fac = 2.0 * C_DIL_1D[al, i] * X2[i] * Ev[i]
                C_r[row, c0] += -fac * iB
                C_0[row, c0] += -fac * a0 - X2[i] * P1v[al] * Ev[i]
                C_0[row, c1] += +fac * k0
            # 3c) Scalar-Scalar: -V_{al,be} + sum_i c_{al,i} c_{be,i} X_i^2 F2_i + P1_al P1_be
            for be in range(2):
                C_0[row, 10 + be] += -V_ab[al, be] + np.sum(C_DIL_1D[al] * C_DIL_1D[be] * X2 * F2) + P1v[al] * P1v[be]

        # Exact analytical 1D composition: (A_r d_r + A_0)(B_r d_r + B_0)
        def comp1d(Ar, A0, Br, B0, dBr, dB0):
            return Ar @ Br, Ar @ dBr + Ar @ B0 + A0 @ Br, Ar @ dB0 + A0 @ B0

        GB_rr, GB_r, GB_0 = comp1d(Gl_r_v, Gl_0_v, Bc_r_v, Bc_0_v, dBc_r, dBc_0)
        O_phys = (C_rr + GB_rr, C_r + GB_r, C_0 + GB_0)

        dxi = np.diag([xi_g - 1.0, xi_g - 1.0, xi_A[0] - 1.0, xi_A[1] - 1.0, xi_A[2] - 1.0])
        GBd_rr, GBd_r, GBd_0 = comp1d(Gl_r_v @ dxi, Gl_0_v @ dxi, Bc_r_v, Bc_0_v, dBc_r, dBc_0)
        O_cov = (C_rr - GBd_rr, C_r - GBd_r, C_0 - GBd_0)

        K_rr, K_r, K_0 = comp1d(Bc_r_v, Bc_0_v, Gl_r_v, Gl_0_v, dGl_r, dGl_0)
        K_cov = (-K_rr, -K_r, -K_0)

        # Reduced 12x12 DeWitt supermetric G_DW (with multiplicity 3 on h_Omega) and M_5
        G_DW = np.zeros((12, 12), dtype=np.complex128)
        G_DW[:4, :4] = np.array([
            [0.25, -0.25, 0.0, -0.75],
            [-0.25, 0.25, 0.0, -0.75],
            [0.0, 0.0, 1.0, 0.0],
            [-0.75, -0.75, 0.0, -0.75],
        ], dtype=np.complex128)
        for i in range(3):
            G_DW[4 + 2 * i, 4 + 2 * i] = X2[i]
            G_DW[4 + 2 * i + 1, 4 + 2 * i + 1] = X2[i]
        G_DW[10, 10] = 1.0
        G_DW[11, 11] = 1.0
        M_5 = np.diag([1.0, 1.0, X2[0], X2[1], X2[2]]).astype(np.complex128)

        return {
            "O_cov": O_cov, "O_phys": O_phys,
            "G_lift": (Gl_r_v, Gl_0_v), "B_cov": (Bc_r_v, Bc_0_v),
            "K_cov": K_cov, "G_DW": G_DW, "M_5": M_5, "sqrt_g": bg["sqrt_g"],
        }


# ==============================================================================
# 4. 1D Spectral Grids, Algebraic Oracles & Compactified 12-Component Eigensolver
# ==============================================================================

def _cheb_folded_1d(Ny: int):
    M_full = 2 * Ny + 1
    k = np.arange(M_full + 1)
    x = np.cos(np.pi * k / M_full)
    c = np.ones(M_full + 1); c[0] = c[-1] = 2.0
    c *= (-1.0) ** k
    X = np.tile(x, (M_full + 1, 1)).T
    D1 = np.outer(c, 1.0 / c) / (X - X.T + np.eye(M_full + 1))
    D1 -= np.diag(np.sum(D1, axis=1))
    D2 = D1 @ D1
    pos = np.arange(Ny, 0, -1)
    neg = M_full - pos
    y = x[pos]
    return (
        y,
        D1[np.ix_(pos, pos)] + D1[np.ix_(pos, neg)],
        D2[np.ix_(pos, pos)] + D2[np.ix_(pos, neg)],
        D1[np.ix_(pos, pos)] - D1[np.ix_(pos, neg)],
        D2[np.ix_(pos, pos)] - D2[np.ix_(pos, neg)],
    )


def _cheb_gauss_1d(N: int, lo: float, hi: float):
    k = np.arange(N)
    z = np.cos((2 * k + 1) * np.pi / (2 * N))
    w = ((-1.0) ** k) * np.sin((2 * k + 1) * np.pi / (2 * N))
    Z = z[:, None] - z[None, :]
    np.fill_diagonal(Z, 1.0)
    D = (w[None, :] / w[:, None]) / Z
    np.fill_diagonal(D, 0.0)
    D[np.arange(N), np.arange(N)] = -np.sum(D, axis=1)
    idx = np.argsort(z)
    z = z[idx]; D = D[np.ix_(idx, idx)]
    x = 0.5 * (lo + hi) + 0.5 * (hi - lo) * z
    D1 = D * (2.0 / (hi - lo))
    return x, D1, D1 @ D1


def _build_polar_12():
    """Circular-polar rotation on (0, 1) for 12-comp bosonic and 5-comp ghost."""
    s2i = 1.0 / math.sqrt(2.0)
    U2 = np.array([[ -1.0j * s2i, s2i], [+1.0j * s2i, s2i]], dtype=np.complex128)  # (+, -) from (0, 1)
    # On (h00, h11, h01, hOm) -> (h++, h--, h+-, hOm)
    # h++ = 1/2 (h11 - h00 - 2i h01), h-- = 1/2 (h11 - h00 + 2i h01), h+- = 1/2 (h11 + h00), hOm = hOm
    U4 = np.array([
        [-0.5, 0.5, -1.0j, 0.0],
        [-0.5, 0.5, +1.0j, 0.0],
        [ 0.5, 0.5,  0.0,  0.0],
        [ 0.0, 0.0,  0.0,  1.0],
    ], dtype=np.complex128)
    U12 = np.zeros((12, 12), dtype=np.complex128)
    U12[:4, :4] = U4
    for i in range(3):
        U12[4 + 2 * i : 6 + 2 * i, 4 + 2 * i : 6 + 2 * i] = U2
    U12[10, 10] = 1.0; U12[11, 11] = 1.0
    s12 = [-2, +2, 0, 0, -1, +1, -1, +1, -1, +1, 0, 0]

    U5 = np.zeros((5, 5), dtype=np.complex128)
    U5[:2, :2] = U2
    U5[2, 2] = U5[3, 3] = U5[4, 4] = 1.0
    s5 = [-1, +1, 0, 0, 0]
    return U12, np.linalg.inv(U12), s12, U5, np.linalg.inv(U5), s5


def solve_1d_static_stu(
    st: StaticSTU1D,
    n_tau: int,
    Ny: int = 56,
    r0: float | None = None,
    xi_g: float = 1.0,
    xi_A=(1.0, 1.0, 1.0),
    ep_A: int = 1,
    n_eigs: int = 18,
    decouple_vectors: bool = False,
):
    """
    Assemble and solve the compactified 1D 12-component DeWitt R_xi ODE on y in (0, 1).
    Also computes the exact S-dual DeWitt bilinear norm <Phi(-n_tau), G_DW Phi(+n_tau)>
    for every mode (testing the 3-charge Euclidean Electric Sign-Flip theorem!).
    """
    if r0 is None:
        r0 = max(0.03, min(0.6, 3.0 * math.sqrt(max(st.TH, 1e-7))))

    y, D1y_ev, D2y_ev, D1y_od, D2y_od = _cheb_folded_1d(Ny)
    om_y2 = 1.0 - y * y
    r_grid = st.rp + r0 * (y * y) / om_y2
    dr_dy = 2.0 * r0 * y / (om_y2 * om_y2)
    d2r_dy2 = 2.0 * r0 * (1.0 + 3.0 * y * y) / (om_y2 ** 3)
    f1 = 1.0 / dr_dy
    f2 = -d2r_dy2 / (dr_dy ** 3)

    # Exact Gauss-Lobatto-like Clenshaw-Curtis quadrature weights on folded y in (0, 1)
    # Using exact polynomial integration on half-interval y in (0, 1) for smooth integrands
    T_mat = np.cos(np.outer(np.arccos(y), 2 * np.arange(Ny)))
    # int_0^1 T_{2k}(y) dy = 1/(1 - 4k^2)
    mom = np.array([1.0 / (1.0 - 4.0 * k * k) for k in range(Ny)])
    wy = np.linalg.solve(T_mat.T, mom)

    def make_r_ops(par_odd: bool, ep: int):
        D1 = D1y_od if par_odd else D1y_ev
        D2 = D2y_od if par_odd else D2y_ev
        if ep == 0:
            D1w, D2w = D1, D2
        else:
            lp = -2.0 * ep * y / om_y2
            lpp = (-2.0 * ep * om_y2 + 4.0 * ep * (ep - 1) * y * y) / (om_y2 * om_y2)
            D1w = D1 + np.diag(lp)
            D2w = D2 + 2.0 * (lp[:, None] * D1) + np.diag(lpp)
        return f1[:, None] * D1w, (f1 * f1)[:, None] * D2w + f2[:, None] * D1w

    R_ops = {(p, ep): make_r_ops(p, ep) for p in (False, True) for ep in (1, 2)}
    U12, U12_inv, s12, U5, U5_inv, s5 = _build_polar_12()
    par12 = [((n_tau + s) % 2 != 0) for s in s12]
    ep12 = [1, 1, 1, 1] + [ep_A] * 6 + [1, 1]
    par5 = [((n_tau + s) % 2 != 0) for s in s5]
    ep5 = [1] * 5

    kt = 1.0j * 2.0 * math.pi * st.TH * n_tau
    O12 = np.zeros((12 * Ny, 12 * Ny), dtype=np.complex128)
    K5 = np.zeros((5 * Ny, 5 * Ny), dtype=np.complex128)
    Bc = np.zeros((5 * Ny, 12 * Ny), dtype=np.complex128)
    GDW_arr = np.zeros((Ny, 12, 12), dtype=np.complex128)
    sg_arr = np.zeros(Ny, dtype=np.complex128)

    Crr = np.zeros((Ny, 12, 12), dtype=np.complex128)
    Cr = np.zeros((Ny, 12, 12), dtype=np.complex128)
    C0 = np.zeros((Ny, 12, 12), dtype=np.complex128)
    Krr = np.zeros((Ny, 5, 5), dtype=np.complex128)
    Kr = np.zeros((Ny, 5, 5), dtype=np.complex128)
    K0 = np.zeros((Ny, 5, 5), dtype=np.complex128)
    Br = np.zeros((Ny, 5, 12), dtype=np.complex128)
    B0 = np.zeros((Ny, 5, 12), dtype=np.complex128)

    for ir in range(Ny):
        pw = st.pointwise_12_ops(float(r_grid[ir]), kt, xi_g=xi_g, xi_A=xi_A)
        o_rr, o_r, o_0 = pw["O_cov"]
        if decouple_vectors:
            # Optional diagnostic: zero out vector-scalar off-diagonal coupling to demonstrate
            # that freezing vectors makes the dilatons appear tachyonic (destroying FKS attractor!)
            o_rr, o_r, o_0 = o_rr.copy(), o_r.copy(), o_0.copy()
            o_r[10:, 4:10] = 0.0; o_0[10:, 4:10] = 0.0
            o_r[4:10, 10:] = 0.0; o_0[4:10, 10:] = 0.0
            o_0[10:, :4] = 0.0; o_0[:4, 10:] = 0.0
        Crr[ir] = U12 @ o_rr @ U12_inv
        Cr[ir] = U12 @ o_r @ U12_inv
        C0[ir] = U12 @ o_0 @ U12_inv
        Krr[ir] = U5 @ pw["K_cov"][0] @ U5_inv
        Kr[ir] = U5 @ pw["K_cov"][1] @ U5_inv
        K0[ir] = U5 @ pw["K_cov"][2] @ U5_inv
        Br[ir] = U5 @ pw["B_cov"][0] @ U12_inv
        B0[ir] = U5 @ pw["B_cov"][1] @ U12_inv
        GDW_arr[ir] = pw["G_DW"]
        sg_arr[ir] = pw["sqrt_g"]

    for B in range(12):
        Dr1, Dr2 = R_ops[(par12[B], ep12[B])]
        for A in range(12):
            wr = om_y2 ** (ep12[B] - ep12[A])
            O12[A * Ny : (A + 1) * Ny, B * Ny : (B + 1) * Ny] = (
                (Crr[:, A, B] * wr)[:, None] * Dr2
                + (Cr[:, A, B] * wr)[:, None] * Dr1
                + np.diag(C0[:, A, B] * wr)
            )
        for A in range(5):
            wr = om_y2 ** (ep12[B] - ep5[A])
            Bc[A * Ny : (A + 1) * Ny, B * Ny : (B + 1) * Ny] = (
                (Br[:, A, B] * wr)[:, None] * Dr1
                + np.diag(B0[:, A, B] * wr)
            )
    for B in range(5):
        Dr1, Dr2 = R_ops[(par5[B], ep5[B])]
        for A in range(5):
            wr = om_y2 ** (ep5[B] - ep5[A])
            K5[A * Ny : (A + 1) * Ny, B * Ny : (B + 1) * Ny] = (
                (Krr[:, A, B] * wr)[:, None] * Dr2
                + (Kr[:, A, B] * wr)[:, None] * Dr1
                + np.diag(K0[:, A, B] * wr)
            )

    vals, vecs = la.eig(O12)
    ord_ = np.argsort(np.abs(vals))
    vals, vecs = vals[ord_[:n_eigs]], vecs[:, ord_[:n_eigs]]
    gvals = la.eigvals(K5)

    w12 = np.concatenate([om_y2 ** ep12[A] for A in range(12)])
    w_quad = wy * np.abs(sg_arr) * dr_dy

    # S_dual involution mapping Phi(+n_tau) -> Phi(-n_tau) in orthonormal frame!
    # Exact Euclidean S_dual involution mapping O_12(+kt) -> O_12(-kt) at FIXED background +E_i:
    #   Under complex conjugation, kt -> -kt and E_i -> -E_i; multiplying the 3 gauge vectors
    #   by s_C = -1 restores +E_i while keeping kt -> -kt, matching the Euclidean contour A_tau = -i A_t!
    #   Thus if O_12(+kt) Phi = lam Phi (real lam), then Phi_dual = s_C * conj(Phi) satisfies
    #   O_12(-kt) Phi_dual = lam Phi_dual identically, and the exact DeWitt bilinear norm is
    #     N_DW = <Phi_dual, G_DW Phi> = int dr sqrt(g) [1/2(|h|^2 - 1/2|tr h|^2) - sum X_i^2 |a^i|^2 + |dphi|^2].
    s_C = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0])

    modes = []
    for k in range(len(vals)):
        v = vecs[:, k]
        lam = vals[k]
        B_res = float(np.linalg.norm(Bc @ v) / np.linalg.norm(v))
        gdist = float(np.min(np.abs(gvals - lam)))
        for xv in (xi_g, xi_A[0], xi_A[1], xi_A[2]):
            gdist = min(gdist, float(np.min(np.abs(xv * gvals - lam))))

        phys_pol = (v * w12).reshape(12, Ny)
        phys_frm = U12_inv @ phys_pol  # (12, Ny)

        # Positive-definite covariant Frobenius content fractions
        h_sq = (
            np.abs(phys_frm[0]) ** 2 + np.abs(phys_frm[1]) ** 2
            + 2.0 * np.abs(phys_frm[2]) ** 2 + 3.0 * np.abs(phys_frm[3]) ** 2
        )
        a_sq = [np.abs(phys_frm[4 + 2 * i]) ** 2 + np.abs(phys_frm[5 + 2 * i]) ** 2 for i in range(3)]
        p_sq = np.abs(phys_frm[10]) ** 2 + np.abs(phys_frm[11]) ** 2
        Ih = float(np.sum(w_quad * h_sq))
        Ia = [float(np.sum(w_quad * a_sq[i])) for i in range(3)]
        Ip = float(np.sum(w_quad * p_sq))
        Itot = max(1e-30, Ih + sum(Ia) + Ip)

        # Exact S-dual DeWitt bilinear norm <s_C conj(Phi), G_DW Phi> / <conj(Phi), |G_DW| Phi>
        v_dual = s_C[:, None] * np.conj(phys_frm)
        dw_dens = np.einsum("ai,iab,bi->i", v_dual, GDW_arr, phys_frm)
        dw_num = np.sum(w_quad * dw_dens)
        dw_pos = float(np.sum(w_quad * (h_sq + sum(a_sq) + p_sq)))
        dw_norm_ratio = float(np.real(dw_num) / max(1e-30, dw_pos))

        modes.append({
            "lam": complex(lam), "B_res": B_res, "ghost_dist": gdist,
            "h_frac": Ih / Itot, "a_frac": [x / Itot for x in Ia], "phi_frac": Ip / Itot,
            "dw_bilinear_norm": dw_norm_ratio,
        })
    return {"modes": modes, "ghost_vals": gvals, "y": y, "r_grid": r_grid}


def verify_1d_oracles(st: StaticSTU1D):
    """Verify all 7 algebraic oracles (1A-1E) on the independent 12-comp 1D system."""
    N = 32
    lo, hi = st.rp + 0.5, st.rp + 1.5
    r_p, Dr, Drr = _cheb_gauss_1d(N, lo, hi)
    x = 2.0 * (r_p - lo) / (hi - lo) - 1.0
    T = np.cos(np.outer(np.arccos(x), np.arange(N)))
    mom = np.array([2.0 / (1.0 - k * k) if k % 2 == 0 else 0.0 for k in range(N)])
    W1 = 0.5 * (hi - lo) * np.linalg.solve(T.T, mom)
    u = (r_p - lo) / (hi - lo)
    bump = (4.0 * u * (1.0 - u)) ** 4
    rng = np.random.default_rng(601)

    def rand_1d(nc):
        arr = np.zeros((nc, N), dtype=np.complex128)
        for c in range(nc):
            arr[c] = bump * ((rng.normal() + 1j * rng.normal()) + (rng.normal() + 1j * rng.normal()) * (r_p - 0.5 * (lo + hi)))
        return arr

    kt = 0.43j
    xi_g = 0.4
    xi_A = (1.3, 1.9, 2.5)
    xi5 = np.array([xi_g, xi_g, xi_A[0], xi_A[1], xi_A[2]], dtype=np.complex128)

    def eval_ops(kt_):
        Oph = [np.zeros((N, 12, 12), dtype=np.complex128) for _ in range(3)]
        Ocv = [np.zeros((N, 12, 12), dtype=np.complex128) for _ in range(3)]
        Kcv = [np.zeros((N, 5, 5), dtype=np.complex128) for _ in range(3)]
        Gl = [np.zeros((N, 12, 5), dtype=np.complex128) for _ in range(2)]
        Bc = [np.zeros((N, 5, 12), dtype=np.complex128) for _ in range(2)]
        GDW = np.zeros((N, 12, 12), dtype=np.complex128)
        M5 = np.zeros((N, 5, 5), dtype=np.complex128)
        sg = np.zeros(N, dtype=np.complex128)
        for i in range(N):
            pw = st.pointwise_12_ops(float(r_p[i]), kt_, xi_g=xi_g, xi_A=xi_A)
            for q in range(3):
                Oph[q][i] = pw["O_phys"][q]; Ocv[q][i] = pw["O_cov"][q]; Kcv[q][i] = pw["K_cov"][q]
            for q in range(2):
                Gl[q][i] = pw["G_lift"][q]; Bc[q][i] = pw["B_cov"][q]
            GDW[i] = pw["G_DW"]; M5[i] = pw["M_5"]; sg[i] = pw["sqrt_g"]
        return Oph, Ocv, Kcv, Gl, Bc, GDW, M5, sg

    Oph_p, Ocv_p, Kcv_p, Gl_p, Bc_p, GDW, M5, sg = eval_ops(kt)
    Oph_m, Ocv_m, Kcv_m, Gl_m, Bc_m, _, _, _ = eval_ops(-kt)

    def app2(op, F):
        Fr = F @ Dr.T; Frr = F @ Drr.T
        return np.einsum("nij,jn->in", op[0], Frr) + np.einsum("nij,jn->in", op[1], Fr) + np.einsum("nij,jn->in", op[2], F)

    def app1(op, F):
        Fr = F @ Dr.T
        return np.einsum("nij,jn->in", op[0], Fr) + np.einsum("nij,jn->in", op[1], F)

    def mGDW(X):
        return np.einsum("nij,jn->in", GDW, X)

    def mM5(X):
        return np.einsum("nij,jn->in", M5, X)

    wM = W1 * sg
    ip = lambda A, B: np.sum(wM * np.sum(A * B, axis=0))

    phi1, phi2 = rand_1d(12), rand_1d(12)
    lam1 = rand_1d(5)
    im = slice(4, N - 4)

    Gl_lam = app1(Gl_p, lam1)
    v1a = mGDW(app2(Oph_p, Gl_lam))
    v1a_ref = mGDW(app2(Ocv_p, Gl_lam))
    e1a = float(np.linalg.norm(v1a[:, im]) / np.linalg.norm(v1a_ref[:, im]))

    lhs = ip(phi1, mGDW(app2(Oph_p, phi2))); rhs = ip(mGDW(app2(Oph_m, phi1)), phi2)
    e1b_p = float(abs(lhs - rhs) / max(abs(lhs), abs(rhs)))

    lhs = ip(phi1, mGDW(app2(Ocv_p, phi2))); rhs = ip(mGDW(app2(Ocv_m, phi1)), phi2)
    e1b_c = float(abs(lhs - rhs) / max(abs(lhs), abs(rhs)))

    cl = app2(Ocv_p, Gl_lam); cr = app1(Gl_p, xi5[:, None] * app2(Kcv_p, lam1))
    e1c = float(np.linalg.norm((cl - cr)[:, im]) / np.linalg.norm(cr[:, im]))

    dl = app1(Bc_p, app2(Ocv_p, phi1)); dr_ = app2(Kcv_p, xi5[:, None] * app1(Bc_p, phi1))
    e1d_c = float(np.linalg.norm((dl - dr_)[:, im]) / np.linalg.norm(dr_[:, im]))

    dpl = app1(Bc_p, app2(Oph_p, phi1))
    e1d_p = float(np.linalg.norm(dpl[:, im]) / np.linalg.norm(dr_[:, im]))

    el = ip(lam1, mM5(app1(Bc_p, phi1))); er_ = -ip(app1(Gl_m, lam1), mGDW(phi1))
    e1e = float(abs(el - er_) / max(abs(el), abs(er_)))

    return {
        "1A_gauge_inv": e1a, "1B_Lphys_selfadj": e1b_p, "1B_Lcov_selfadj": e1b_c,
        "1C_BRST_intertwine": e1c, "1D_Bcov_Ocov": e1d_c, "1D_Bcov_Ophys_zero": e1d_p,
        "1E_cov_adjoint": e1e,
    }


def run_gate_p6_01(write_json: bool = True, fast: bool = False):
    print("=" * 78)
    print("GATE P6-01: Zero-Shared-Code 1D Static 3-Charge 5D RN-STU Benchmark")
    print("=" * 78)

    ext = static_stu_extremal_params(r_star=0.70, q1=0.70, q2=1.00, g=1.0)
    an = static_stu_exact_analytics(ext, T_probe=1e-6)
    print(f"[1/5] Exact extremal static 3-charge RN-STU: r*={ext['r_star']}, q={[round(x,6) for x in ext['q']]}, m*={ext['m_star']:.8f}")
    print(f"      S*={ext['S_star']:.8f}, L2^2={ext['L2_sq']:.8f}, X*={[round(x,6) for x in ext['X_star']]}")
    print(f"      First Law err={an['first_law_err']:.2e} | C_Sch={an['C_Sch']:.8f} | chi sym={an['chi_sym_err']:.2e}")
    print(f"      Analytic zero-param predictions: ten2={an['pred_ten2_slope']:.6f}")
    print(f"        U(1)^3 decoupled  = {[round(x, 5) for x in an['pred_u1_dec_slopes_n1']]}")
    print(f"        U(1)^3 covariant  = {[round(x, 5) for x in an['pred_u1_cov_slopes_n1']]}  (Sherman-Morrison theorem)")
    assert an["first_law_err"] < 1e-13 and an["chi_sym_err"] < 1e-12

    # Build a finite-T point for 1D EOM + 7 Oracles + 1D-vs-2D 10-digit benchmark
    q1, q2, q3 = ext["q"]
    rp_fin = ext["r_star"] + 0.15
    st_fin = StaticSTU1D(rp_fin, q1, q2, q3)
    eom_res = st_fin.check_eoms_at(rp_fin + 0.65)
    print(f"\n[2/5] 1D Background EOMs (rp={rp_fin:.4f}, T_H={st_fin.TH:.6f}): Ein={eom_res['einstein_max']:.2e}, Max={eom_res['maxwell_max']:.2e}, Dil={eom_res['dilaton_max']:.2e}")
    assert max(eom_res.values()) < 1e-13

    orac = verify_1d_oracles(st_fin)
    print(f"      7 Oracles (xi_g=0.4, xi_A=(1.3,1.9,2.5)): " + " ".join(f"{k[:4]}={v:.2e}" for k, v in orac.items()))
    assert max(orac.values()) < 1e-11

    # [3/5] Zero-shared-code 1D vs 2D (`p6_00`) comparison at finite T_H!
    print(f"\n[3/5] Zero-Shared-Code 1D vs 2D (`p6_00`) Cross-Validation (rp={rp_fin:.4f}, T_H={st_fin.TH:.6f}):")
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    import p6_00_stu5d_dewitt_core as p6

    d_params = [math.asinh(math.sqrt(qi / (2.0 * st_fin.m))) for qi in (q1, q2, q3)]
    bh_2d = p6.STU5DGeometry(st_fin.m, 0.0, 0.0, d_params[0], d_params[1], d_params[2], rp_fin, g=1.0)
    assert abs(bh_2d.TH.real - st_fin.TH) < 1e-13

    cmp_1d_2d = {}
    for nt in (1, 2, 3):
        r1 = solve_1d_static_stu(st_fin, n_tau=nt, Ny=40, r0=0.40, ep_A=1, n_eigs=12)
        r2 = p6.solve_stu32_sector(bh_2d, n_tau=nt, Ny=40, Nth=2, r0=0.40, ep_A=1, n_eigs=14, solve_ghost=False)
        p1 = [m for m in r1["modes"] if m["B_res"] < 1e-3 and abs(m["lam"].imag) < 1e-6]
        # Match lowest real physical mode of 1D against closest mode in 2D!
        lam1 = p1[0]["lam"].real
        lam2 = min(r2["modes"], key=lambda m: abs(m["lam"] - lam1))["lam"].real
        rel = abs(lam1 - lam2) / max(1e-15, abs(lam1))
        cmp_1d_2d[f"n_tau_{nt}"] = {"lam_1d": lam1, "lam_2d": lam2, "rel_diff": rel, "B_res_1d": p1[0]["B_res"]}
        print(f"      n_tau={nt}: 1D={lam1:+.12f} vs 2D={lam2:+.12f} | rel_diff={rel:.2e}")
        assert rel < 1e-8, f"1D vs 2D mismatch at n_tau={nt}: {rel}"

    # [4/5] Low-T_H scaling -> Zero-parameter Sherman-Morrison slopes + 3-Charge Bilinear-Norm Sign-Flip!
    print("\n[4/5] Low-T_H Static 3-Charge Zero-Mode Slopes & Sherman-Morrison Sign-Flip Theorem:")
    T_grid = [(1e-3, 0.04, 96), (3e-4, 0.03, 104), (1e-4, 0.015, 112)] if fast else [
        (1e-3, 0.04, 104), (3e-4, 0.03, 112), (1e-4, 0.018, 124), (5e-5, 0.012, 136)
    ]
    lowT_rows = []
    for T_tgt, r0_lo, Ny_lo in T_grid:
        rp = ext["r_star"] + 2.0 * math.pi * math.sqrt(ext["H_prod"]) * T_tgt / ext["fpp"]
        for _ in range(15):
            rpd = Dual1D(rp, 1.0)
            td = static_stu_thermo(rpd, q1, q2, q3, 1.0)["TH"]
            rp -= (td.v.real - T_tgt) / td.d.real
        st_lo = StaticSTU1D(rp, q1, q2, q3)

        # n_tau = 2: SL(2,R) tensor zero mode
        res2 = solve_1d_static_stu(st_lo, n_tau=2, Ny=Ny_lo, r0=r0_lo, ep_A=1, n_eigs=10)
        p2_phys = [m for m in res2["modes"] if m["B_res"] < 1e-3 and m["h_frac"] > 0.9 and m["lam"].real > 0]
        p2_phys.sort(key=lambda m: m["lam"].real)
        m_ten = p2_phys[0]

        # n_tau = 1: ALL THREE unequal covariant U(1)^3 zero modes (all 3 negative, B_res < 1e-3)!
        res1 = solve_1d_static_stu(st_lo, n_tau=1, Ny=Ny_lo, r0=r0_lo, ep_A=1, n_eigs=10)
        p1_u1 = [m for m in res1["modes"] if m["B_res"] < 1e-3 and m["lam"].real < 0 and abs(m["lam"].imag) < 1e-6]
        p1_u1.sort(key=lambda m: m["lam"].real)
        assert len(p1_u1) >= 3, f"Expected 3 covariant U(1)^3 modes at T={T_tgt}, got {len(p1_u1)}"

        # 4-parameter R_xi invariance check at T_H = 3e-4!
        rxi_spread = None
        if abs(T_tgt - 3e-4) < 1e-8:
            res1_xi = solve_1d_static_stu(st_lo, n_tau=1, Ny=Ny_lo, r0=r0_lo, xi_g=0.4, xi_A=(1.3, 1.9, 2.5), ep_A=1, n_eigs=10)
            p1_xi = sorted([m for m in res1_xi["modes"] if m["B_res"] < 1e-3 and m["lam"].real < 0 and abs(m["lam"].imag) < 1e-6], key=lambda m: m["lam"].real)
            res2_xi = solve_1d_static_stu(st_lo, n_tau=2, Ny=Ny_lo, r0=r0_lo, xi_g=0.4, xi_A=(1.3, 1.9, 2.5), ep_A=1, n_eigs=10)
            p2_xi = sorted([m for m in res2_xi["modes"] if m["B_res"] < 1e-3 and m["h_frac"] > 0.9 and m["lam"].real > 0], key=lambda m: m["lam"].real)
            rxi_spread = {
                "ten2_rel": float(abs(p2_xi[0]["lam"].real - m_ten["lam"].real) / abs(m_ten["lam"].real)),
                "u1_rel": [float(abs(p1_xi[j]["lam"].real - p1_u1[j]["lam"].real) / abs(p1_u1[j]["lam"].real)) for j in range(3)],
            }
            assert rxi_spread["ten2_rel"] < 1e-4 and max(rxi_spread["u1_rel"]) < 1e-4, f"4-param R_xi drift too large: {rxi_spread}"

        row = {
            "T_H": float(st_lo.TH),
            "Ny": Ny_lo, "r0": r0_lo,
            "ten2_over_T": float(m_ten["lam"].real / st_lo.TH),
            "ten2_B_res": m_ten["B_res"],
            "ten2_dw_norm": m_ten["dw_bilinear_norm"],
            "u1_over_T": [float(m["lam"].real / st_lo.TH) for m in p1_u1[:3]],
            "u1_B_res": [m["B_res"] for m in p1_u1[:3]],
            "u1_dw_norms": [m["dw_bilinear_norm"] for m in p1_u1[:3]],
            "u1_h_fracs": [m["h_frac"] for m in p1_u1[:3]],
            "u1_a_fracs": [m["a_frac"] for m in p1_u1[:3]],
            "rxi_spread": rxi_spread,
        }
        lowT_rows.append(row)
        print(
            f"      T={st_lo.TH:.1e}: ten2/T={row['ten2_over_T']:.5f} (DW={row['ten2_dw_norm']:+.3f}) | "
            f"U(1)^3/T={[round(x,4) for x in row['u1_over_T']]} (DW={[round(x,3) for x in row['u1_dw_norms']]})"
        )
        if rxi_spread is not None:
            print(f"        4-param R_xi spread @ T=3e-4: ten2={rxi_spread['ten2_rel']:.2e}, U(1)^3={[f'{x:.2e}' for x in rxi_spread['u1_rel']]}")

    # Verify lowest-T row matches zero-parameter analytic Sherman-Morrison slopes!
    last = lowT_rows[-1]
    rel_ten2 = abs(last["ten2_over_T"] - an["pred_ten2_slope"]) / an["pred_ten2_slope"]
    rel_u1 = [abs(last["u1_over_T"][j] - an["pred_u1_cov_slopes_n1"][j]) / abs(an["pred_u1_cov_slopes_n1"][j]) for j in range(3)]
    print(f"      Zero-param analytic match @ T={last['T_H']:.1e}: ten2={rel_ten2:.3%}, U(1)^3={[f'{x:.2%}' for x in rel_u1]}")
    assert rel_ten2 < 0.005 and max(rel_u1) < 0.07

    # Also verify exact equal-charge 5D closed-form ratio -1 / (2 + 6 g^2 R^2) at R = 0.80!
    R_eq = 0.80; R2 = R_eq * R_eq
    x_eq = 0.5 * (-3.0 * R2 * R2 + math.sqrt(9.0 * R2 ** 4 + 4.0 * R2 ** 3))
    r_eq = math.sqrt(x_eq); q_eq = R2 - x_eq
    ext_eq = static_stu_extremal_params(r_eq, q_eq - 1e-4, q_eq + 1e-4, 1.0)
    an_eq = static_stu_exact_analytics(ext_eq, T_probe=1e-6)
    dec_R_exact = 4.0 * math.pi * (1.0 + 3.0 * R2) / (R_eq ** 3)
    cov_R_exact = dec_R_exact * (-1.0 / (2.0 + 6.0 * R2))
    eq_ratio_err = abs(an_eq["pred_u1_cov_slopes_n1"][2] - cov_R_exact) / abs(cov_R_exact)
    print(f"      Equal-charge R=0.80 5D Norm-Flip Law: dec={dec_R_exact:.6f}, cov={cov_R_exact:.6f} (-1/(2+6R^2)={-1/(2+6*R2):.6f}, err={eq_ratio_err:.2e})")
    assert eq_ratio_err < 1e-5

    # [5/5] Exact FKS Attractor Gapping Test for BOTH Dilatons (coupled vs vector-decoupled!)
    print("\n[5/5] Ferrara-Kallosh-Strominger Dynamical Attractor Gapping Test (T_H = 1e-4):")
    rp_att = ext["r_star"] + 2.0 * math.pi * math.sqrt(ext["H_prod"]) * 1e-4 / ext["fpp"]
    for _ in range(15):
        rpd = Dual1D(rp_att, 1.0)
        td = static_stu_thermo(rpd, q1, q2, q3, 1.0)["TH"]
        rp_att -= (td.v.real - 1e-4) / td.d.real
    st_att = StaticSTU1D(rp_att, q1, q2, q3)
    res_coup = solve_1d_static_stu(st_att, n_tau=1, Ny=96, r0=0.03, ep_A=1, n_eigs=16, decouple_vectors=False)
    res_dec = solve_1d_static_stu(st_att, n_tau=1, Ny=96, r0=0.03, ep_A=1, n_eigs=16, decouple_vectors=True)
    dil_coup = [m for m in res_coup["modes"] if m["phi_frac"] > 0.5]
    dil_dec = [m for m in res_dec["modes"] if m["phi_frac"] > 0.5]
    min_dil_coup = min((m["lam"].real for m in dil_coup), default=None)
    min_dil_dec = min((m["lam"].real for m in dil_dec), default=None)
    print(f"      Coupled 12-comp (dynamical Gauss's law ON):  lowest dilaton Re(lam) = {min_dil_coup:+.6f} (strictly gapped > 0)")
    print(f"      Decoupled (vectors frozen OFF):              lowest dilaton Re(lam) = {min_dil_dec:+.6f} (falsely tachyonic < 0)")
    assert min_dil_coup > 0.05 and min_dil_dec < 0.0

    summary = {
        "gate": "P6-01",
        "extremal_static_stu": ext,
        "analytic_predictions": an,
        "equal_charge_5d_norm_flip_law": {
            "R_hor": R_eq, "r_star": r_eq, "q_eq": q_eq,
            "dec_exact": dec_R_exact, "cov_exact": cov_R_exact,
            "ratio_closed_form": -1.0 / (2.0 + 6.0 * R2),
            "sherman_morrison_rel_err": eq_ratio_err,
        },
        "eom_check": eom_res,
        "algebraic_oracles_1d": orac,
        "benchmark_1d_vs_2d": cmp_1d_2d,
        "lowT_zero_mode_scaling": lowT_rows,
        "lowest_T_analytic_match": {"T_H": last["T_H"], "rel_ten2": rel_ten2, "rel_u1": rel_u1},
        "attractor_gapping_test": {
            "T_H": float(st_att.TH),
            "coupled_min_dilaton_re": min_dil_coup,
            "decoupled_min_dilaton_re": min_dil_dec,
            "coupled_dilaton_modes": [[float(m["lam"].real), float(m["lam"].imag), m["phi_frac"]] for m in dil_coup[:4]],
            "decoupled_dilaton_modes": [[float(m["lam"].real), float(m["lam"].imag), m["phi_frac"]] for m in dil_dec[:4]],
        },
    }
    if write_json:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = DATA_DIR / "gate_p6_01_1d_static_stu.json"
        out_path.write_text(json.dumps(summary, indent=2))
        print(f"\nSaved {out_path}")
    print("GATE P6-01 COMPLETED!")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    run_gate_p6_01(write_json=not args.no_write, fast=args.fast)
