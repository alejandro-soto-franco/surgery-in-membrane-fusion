"""Check the logarithmic bending barrier and the pore radius equation.

Check 1 (Proposition K2.1). On the hyperboloids of rem:smooth-pinch, the
bending energy inside B_R grows like a line in log R whose slope is
(1/4) int_gamma k_g^2 ds, equal to pi cos^2(alpha) / sin(alpha) for the circular
cone. Predicted to hold on both sides of the event.
Falsifier: a slope away from that value beyond discretisation error, or a
different slope on the two sides.

Check 2 (Proposition K4). The radius equation 2 eta_s da/dt = sigma(a) a - gamma
with sigma(a) = sigma_0 - K_a a^2 / (4 R_v^2) at sigma_0 = 5 mN/m and
R_v = 100 nm settles at 22.3 nm from a = 11 nm and closes from a = 9 nm.
Falsifier: any other end state.

The tables of K2, K3 and K4 are recomputed from the stated inputs as well.

numpy and scipy.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

K_B = 1.380649e-23
T_K = 310.0
KT = K_B * T_K              # joule
KAPPA_M = 9.66              # monolayer bending modulus, in k_B T
KBAR_RATIO = -0.83          # kbar_m / kappa_m
GAMMA = 44.9e-12            # bending line tension, newton
K_A = 0.24                  # area stretch modulus, newton per metre


# --------------------------------------------------------------------------
# Check 1: bending energy of a hyperboloid inside a ball
# --------------------------------------------------------------------------

def revolution_sq_mean_curvature(r, z, dr, dz, d2r, d2z):
    """Mean curvature of a surface of revolution from its profile."""
    speed2 = dr**2 + dz**2
    speed = np.sqrt(speed2)
    k_meridian = (dr * d2z - dz * d2r) / speed2**1.5
    k_parallel = dz / (r * speed)
    return 0.5 * (k_meridian + k_parallel)


def bending_inside_ball(a_cone, c_cone, eps, R, sheets, n=4_000_001):
    """int H^2 dA over the hyperboloid inside the ball of radius R.

    `sheets` is 1 for the hyperboloid of one sheet, which has a waist of radius
    eps*a_cone, and 2 for one sheet of the hyperboloid of two sheets, whose
    vertex sits at z = eps*c_cone. Both are asymptotic to the cone r/z =
    a_cone/c_cone.
    """
    u_max = np.arcsinh(2.0 * R / (eps * min(a_cone, c_cone)))
    u = np.linspace(0.0, u_max, n)
    if sheets == 1:
        r = eps * a_cone * np.cosh(u)
        z = eps * c_cone * np.sinh(u)
        dr = eps * a_cone * np.sinh(u)
        dz = eps * c_cone * np.cosh(u)
        d2r = eps * a_cone * np.cosh(u)
        d2z = eps * c_cone * np.sinh(u)
    else:
        r = eps * a_cone * np.sinh(u)
        z = eps * c_cone * np.cosh(u)
        dr = eps * a_cone * np.cosh(u)
        dz = eps * c_cone * np.sinh(u)
        d2r = eps * a_cone * np.sinh(u)
        d2z = eps * c_cone * np.cosh(u)

    inside = (r**2 + z**2) <= R**2
    inside &= r > 0.0
    if inside.sum() < 1000:
        raise RuntimeError("too few profile nodes inside the ball")

    H = revolution_sq_mean_curvature(r[inside], z[inside], dr[inside],
                                     dz[inside], d2r[inside], d2z[inside])
    speed = np.sqrt(dr[inside]**2 + dz[inside]**2)
    # Both parametrisations cover half of their surface over u >= 0 and are
    # symmetric in z, so each doubles. For the hyperboloid of two sheets the
    # second half is the opposite cap, and the slice on that side of the event
    # is both caps together, asymptotic to both nappes of the cone.
    weight = 2.0
    integrand = H**2 * 2.0 * np.pi * r[inside] * speed
    return weight * float(np.trapezoid(integrand, u[inside]))


def predicted_slope(alpha_deg: float) -> float:
    a = np.radians(alpha_deg)
    return np.pi * np.cos(a)**2 / np.sin(a)


def check_bending_slope() -> list[str]:
    fails = []
    print("=" * 74)
    print("Check 1: slope of int H^2 dA in log R against pi cos^2 a / sin a")
    print("=" * 74)
    eps = 1e-4
    radii = np.array([4.0, 8.0, 16.0, 32.0])
    for alpha in (45.0, 60.0, 75.0):
        want = predicted_slope(alpha)
        # the cone r/z = tan(alpha) with alpha measured from the axis
        a_cone, c_cone = np.tan(np.radians(alpha)), 1.0
        print(f"\n  half-angle {alpha:>4.0f} deg   predicted slope {want:.6f}")
        for sheets, name in ((1, "one sheet "), (2, "two sheets")):
            vals = [bending_inside_ball(a_cone, c_cone, eps, R, sheets)
                    for R in radii]
            slope = float(np.polyfit(np.log(radii), vals, 1)[0])
            resid = np.array(vals) - np.polyval(
                np.polyfit(np.log(radii), vals, 1), np.log(radii))
            err = abs(slope - want)
            flag = "ok" if err < 2e-3 else "FAIL"
            print(f"    {name}  int H^2 = "
                  + " ".join(f"{v:9.4f}" for v in vals)
                  + f"   slope {slope:.6f}  err {err:.2e}  "
                    f"max resid {np.abs(resid).max():.1e}  {flag}")
            if err >= 2e-3:
                fails.append(f"slope at {alpha} deg, {name.strip()}")
    return fails


# --------------------------------------------------------------------------
# Check 2: the pore radius equation
# --------------------------------------------------------------------------

def pore_rhs(a, sigma_0, R_v):
    return (sigma_0 - K_A * a**2 / (4.0 * R_v**2)) * a - GAMMA


def pore_roots(sigma_0, R_v):
    """Positive roots of sigma(a) a - gamma, smallest first."""
    coeff = [-K_A / (4.0 * R_v**2), 0.0, sigma_0, -GAMMA]
    roots = np.roots(coeff)
    real = sorted(float(r.real) for r in roots
                  if abs(r.imag) < 1e-18 * max(1.0, abs(r.real)) and r.real > 0)
    return real


def check_pore() -> list[str]:
    fails = []
    print()
    print("=" * 74)
    print("Check 2: the radius equation at sigma_0 = 5 mN/m, R_v = 100 nm")
    print("=" * 74)
    sigma_0, R_v, eta_s = 5e-3, 100e-9, 1e-9
    roots = pore_roots(sigma_0, R_v)
    print(f"  positive roots of sigma(a) a - gamma: "
          + ", ".join(f"{r * 1e9:.4f} nm" for r in roots))
    if len(roots) != 2:
        fails.append(f"{len(roots)} positive roots, not two")
    else:
        if abs(roots[0] * 1e9 - 10.3) > 0.1:
            fails.append(f"unstable radius {roots[0]*1e9:.2f} nm, not 10.3")
        if abs(roots[1] * 1e9 - 22.3) > 0.1:
            fails.append(f"stable radius {roots[1]*1e9:.2f} nm, not 22.3")

    def rhs(_t, y):
        return [pore_rhs(y[0], sigma_0, R_v) / (2.0 * eta_s)]

    for a0_nm, expect in ((11.0, "settles at 22.3 nm"), (9.0, "closes")):
        sol = solve_ivp(rhs, [0.0, 2e-3], [a0_nm * 1e-9], rtol=1e-10,
                        atol=1e-18, dense_output=True, max_step=1e-5)
        end = float(sol.y[0, -1]) * 1e9
        traj = sol.y[0] * 1e9
        closed = traj.min() <= 1e-3
        verdict = "closed" if closed or end <= 1e-3 else f"settled at {end:.3f} nm"
        ok = (("settles" in expect and abs(end - 22.3) < 0.1 and not closed)
              or ("closes" in expect and (closed or end <= 1e-3)))
        print(f"  a(0) = {a0_nm:>4.1f} nm   expected {expect:<20}  "
              f"got {verdict:<22}  {'ok' if ok else 'FAIL'}")
        if not ok:
            fails.append(f"trajectory from {a0_nm} nm")
    return fails


# --------------------------------------------------------------------------
# the tables of the note, recomputed
# --------------------------------------------------------------------------

def check_tables() -> list[str]:
    fails = []
    print()
    print("=" * 74)
    print("Tables of the note, recomputed from its stated inputs")
    print("=" * 74)

    print("\n  K2, c(alpha) = 2 pi kappa cos^2 a / sin a in k_B T per e-fold")
    for alpha, want, b2, b3 in ((45.0, 42.9, 29.7, 47.2), (60.0, 17.5, 12.1, 19.2),
                                (75.0, 4.2, 2.9, 4.6), (80.0, 1.9, 1.3, 2.0),
                                (85.0, 0.46, 0.3, 0.5)):
        a = np.radians(alpha)
        c = 2.0 * np.pi * KAPPA_M * np.cos(a)**2 / np.sin(a)
        got2, got3 = c * np.log(2.0), c * np.log(3.0)
        ok = abs(c - want) < 0.06 and abs(got2 - b2) < 0.06 and abs(got3 - b3) < 0.12
        print(f"    alpha {alpha:>4.0f}  c {c:8.4f} (note {want})   "
              f"log2 {got2:7.3f} (note {b2})   log3 {got3:7.3f} (note {b3})"
              f"   {'ok' if ok else 'FAIL'}")
        if not ok:
            fails.append(f"c(alpha) row at {alpha}")

    step = 4.0 * np.pi * abs(KBAR_RATIO) * KAPPA_M
    print(f"\n  4 pi |kbar_m| = {step:.3f} k_B T   (note 101)")
    if abs(step - 101.0) > 0.5:
        fails.append("the topological step is not 101 k_B T")

    print("\n  K3, R* = gamma / sigma and the barrier pi gamma^2 / sigma")
    for sig_mn, r_note, bar_note in ((1.0, 44.9, 1480.0), (5.0, 9.0, 296.0),
                                     (10.0, 4.5, 148.0)):
        sigma = sig_mn * 1e-3
        r_star = GAMMA / sigma * 1e9
        barrier = np.pi * GAMMA**2 / sigma / KT
        ok = abs(r_star - r_note) < 0.06 and abs(barrier - bar_note) / bar_note < 0.01
        print(f"    sigma {sig_mn:>5.1f} mN/m   R* {r_star:8.3f} nm (note {r_note})"
              f"   barrier {barrier:9.1f} kT (note {bar_note})"
              f"   {'ok' if ok else 'FAIL'}")
        if not ok:
            fails.append(f"K3 row at sigma {sig_mn}")

    print("\n  K4, R_crit = (3 gamma / 4 sigma_0) sqrt(3 K_a / sigma_0)")
    for sig_mn, note in ((1.0, 904.0), (5.0, 81.0), (10.0, 29.0)):
        sigma = sig_mn * 1e-3
        r_crit = (3.0 * GAMMA / (4.0 * sigma)) * np.sqrt(3.0 * K_A / sigma) * 1e9
        ok = abs(r_crit - note) <= 1.0
        print(f"    sigma_0 {sig_mn:>5.1f} mN/m   R_crit {r_crit:9.2f} nm "
              f"(note {note})   {'ok' if ok else 'FAIL'}")
        if not ok:
            fails.append(f"R_crit row at sigma_0 {sig_mn}")

    print("\n  K4, the two radii at sigma_0 = 5 mN/m for three vesicle sizes")
    for rv_nm, lo_note, hi_note in ((100.0, 10.3, 22.3), (200.0, 9.2, 52.6),
                                    (1000.0, 9.0, 284.0)):
        roots = pore_roots(5e-3, rv_nm * 1e-9)
        if len(roots) != 2:
            fails.append(f"R_v {rv_nm} nm gives {len(roots)} roots")
            continue
        lo, hi = roots[0] * 1e9, roots[1] * 1e9
        ok = abs(lo - lo_note) < 0.1 and abs(hi - hi_note) / hi_note < 0.01
        print(f"    R_v {rv_nm:>7.0f} nm   radii {lo:8.3f} and {hi:9.3f} nm "
              f"(note {lo_note} and {hi_note})   {'ok' if ok else 'FAIL'}")
        if not ok:
            fails.append(f"K4 radii at R_v {rv_nm}")
    return fails


def main() -> int:
    fails = check_bending_slope() + check_pore() + check_tables()
    print()
    print("=" * 74)
    if fails:
        print("FAILURES:")
        for f in fails:
            print("  -", f)
        return 1
    print("every prediction and every table entry holds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
