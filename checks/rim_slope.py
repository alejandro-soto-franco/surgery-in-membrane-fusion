"""Local line tension of the rim energy under the two pore-radius conventions.

Pre-registered hypothesis, fixed before running (objection F5).

    The paper's R is the radius of the tube centre line and the radius reported by
    Starke et al. is the radius of the water pore, so the two differ by the tube
    radius: R = R_Starke + l. Over the window in which the line tensions are fitted,
    1.6 <= R_Starke <= 2.6 nm, the local slope of eq:rim-energy with respect to rim
    length is predicted to lie inside the measured range of 40 to 100 pN.

Falsification: a local slope outside 40 to 100 pN anywhere in the shifted window, or a
slope of either sign that disagrees with the measurement in sign.

Quantities. With rho = R/l,

    F_rim(rho) = pi kappa [rho^2 I(rho) - 8] - 4 pi kbar,
    I(rho)     = (2 / sqrt(rho^2 - 1)) [pi - 2 arctan sqrt((rho-1)/(rho+1))],

and the local line tension is the derivative with respect to rim length,

    lambda(rho) = (1 / 2 pi) dF/dR = (kappa / 2 l) d/drho [rho^2 I(rho)],

whose limit at large rho is the asymptotic line tension pi kappa / 2 l.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

KB = 1.380649e-23
#: Monolayer bending modulus in units of k_B T, with the temperature at which it is defined.
KAPPA_KT = 9.66
T_DEFINED = 300.0
#: Tube radius, the monolayer thickness, in metres.
ELL = 1.4e-9
#: Window over which the line tensions are fitted, in metres, as the water-pore radius.
WINDOW_NM = (1.6, 2.6)
#: Measured range of the line tension over the eight membranes, in newtons.
MEASURED = (40e-12, 100e-12)


def I_closed(rho: np.ndarray) -> np.ndarray:
    return (2.0 / np.sqrt(rho**2 - 1.0)) * (
        np.pi - 2.0 * np.arctan(np.sqrt((rho - 1.0) / (rho + 1.0)))
    )


def I_quad(rho: float) -> float:
    return quad(lambda w: 1.0 / (rho - np.cos(w)), -np.pi / 2, np.pi / 2)[0]


def g(rho: np.ndarray) -> np.ndarray:
    """The dimensionless shape factor rho^2 I(rho)."""
    return rho**2 * I_closed(rho)


def dg(rho: np.ndarray, h: float = 1e-6) -> np.ndarray:
    return (g(rho + h) - g(rho - h)) / (2.0 * h)


def line_tension(rho: np.ndarray, kappa_j: float) -> np.ndarray:
    """Local line tension in newtons."""
    return kappa_j / (2.0 * ELL) * dg(rho)


def main() -> None:
    for t_k in (T_DEFINED, 310.0):
        kappa_j = KAPPA_KT * KB * t_k
        print(f"\nT = {t_k:.0f} K   kappa_m = {KAPPA_KT} kT = {kappa_j:.3e} J")
        print(f"  asymptotic line tension pi kappa / 2 l = {np.pi * kappa_j / (2 * ELL) * 1e12:.1f} pN")

        chk = max(abs(I_closed(np.array(r)) - I_quad(r)) for r in (1.2, 2.0, 3.5, 8.0))
        print(f"  closed form against quadrature, worst error {chk:.2e}")

        turn = float(brentq(lambda r: float(dg(np.array(r))), 1.0001, 10.0))
        print(f"  turning point of the shape factor at rho* = {turn:.4f},"
              f" R = {turn * ELL * 1e9:.2f} nm")

        for label, shift in (("paper convention R = R_Starke", 0.0), ("corrected R = R_Starke + l", ELL)):
            lo = (WINDOW_NM[0] * 1e-9 + shift) / ELL
            hi = (WINDOW_NM[1] * 1e-9 + shift) / ELL
            rr = np.linspace(lo, hi, 9)
            lam = line_tension(rr, kappa_j) * 1e12
            inside = MEASURED[0] * 1e12 <= lam.min() and lam.max() <= MEASURED[1] * 1e12
            fine = np.linspace(lo, hi, 201)
            fit = np.polyfit(fine * ELL, np.pi * kappa_j * g(fine), 1)[0] / (2.0 * np.pi) * 1e12
            print(
                f"  {label:<32s} rho {lo:.2f} to {hi:.2f}"
                f"   slope {lam.min():+.1f} to {lam.max():+.1f} pN"
                f"   linear fit {fit:+.1f} pN"
                f"   turning point inside: {lo <= turn <= hi}"
                f"   inside 40 to 100 pN: {inside}"
            )


if __name__ == "__main__":
    main()
