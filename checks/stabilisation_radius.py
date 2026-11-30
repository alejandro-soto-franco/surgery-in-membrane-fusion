"""The stabilisation radius of a homogeneous event and the birth amplitude.

Check A. R_0 = max (s/P(theta))^{1/d} over the critical points theta of P on S^2,
for those with s/P(theta) > 0. Predicted: chi of {P=s} inside B_R is constant for
R > R_0, and R_0 < 4 for both quartics, which is why the measured chi stabilised at
once. Falsifier: chi changing beyond R_0. An R_0 below a radius where chi was
already stable makes the bound loose, not wrong.

Check B. The model h(x) = x^3 - tau x has critical values at -+(2/(3 sqrt 3))
tau^{3/2}, so the amplitude between them scales as tau^{3/2}.
Falsifier: a fitted exponent away from 3/2.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize

def crit_values_on_sphere(poly, grad, d, n_start=4000, tol=1e-12):
    """Critical values of P restricted to S^2.

    A critical point satisfies grad P(y) = lambda y with lambda = d P(y) by Euler's
    identity, so we minimise the squared residual of the tangential gradient.
    """
    rng = np.random.default_rng(0)
    starts = rng.normal(size=(n_start, 3))
    starts /= np.linalg.norm(starts, axis=1, keepdims=True)

    def resid(y):
        y = y / np.linalg.norm(y)
        g = grad(y[0], y[1], y[2])
        lam = d * poly(y[0], y[1], y[2])
        r = g - lam * y
        return float(r @ r)

    vals = []
    for s0 in starts:
        out = minimize(resid, s0, method="BFGS",
                       options={"gtol": 1e-14, "maxiter": 400})
        if out.fun < 1e-14:
            y = out.x / np.linalg.norm(out.x)
            vals.append(float(poly(y[0], y[1], y[2])))
    uniq = []
    for v in sorted(vals):
        if not uniq or abs(v - uniq[-1]) > 1e-7:
            uniq.append(v)
    return uniq

def r0(crit, s, d):
    cands = [(s / c) ** (1.0 / d) for c in crit if s / c > 0]
    return max(cands) if cands else float("nan")

def p_q(x, y, z): return x**4 + y**4 - z**4
def g_q(x, y, z): return np.array([4*x**3, 4*y**3, -4*z**3])
def p_c3(x, y, z): return x**4 - 6*x**2*y**2 + y**4 + z**4
def g_c3(x, y, z): return np.array([4*x**3 - 12*x*y**2, 4*y**3 - 12*x**2*y, 4*z**3])
def p_cu(x, y, z): return x**3 + y**3 + z**3
def g_cu(x, y, z): return np.array([3*x**2, 3*y**2, 3*z**2])

print("=" * 74)
print("Check A: the stabilisation radius R_0")
print("=" * 74)
fails = []
for name, poly, grad, d in (("x^4+y^4-z^4", p_q, g_q, 4),
                            ("Re(x+iy)^4+z^4", p_c3, g_c3, 4),
                            ("x^3+y^3+z^3", p_cu, g_cu, 3)):
    crit = crit_values_on_sphere(poly, grad, d)
    print(f"\n  P = {name}   degree {d}")
    print("    critical values of P on S^2: "
          + ", ".join(f"{v:+.6f}" for v in crit))
    for s in (+1.0, -1.0):
        R = r0(crit, s, d)
        print(f"    s = {s:+.0f}   R_0 = {R:.6f}   below 4: {R < 4.0}")
        if not R < 4.0:
            fails.append(f"R_0 for {name} at s={s:+.0f} is {R:.3f}")

print()
print("=" * 74)
print("Check B: amplitude of the birth model x^3 - tau x")
print("=" * 74)
taus = np.array([1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 5.0])
amps = []
for tau in taus:
    xs = np.array([np.sqrt(tau / 3.0), -np.sqrt(tau / 3.0)])
    vals = xs**3 - tau * xs
    amps.append(float(vals.max() - vals.min()))
amps = np.array(amps)
slope, intercept = np.polyfit(np.log(taus), np.log(amps), 1)
pref = np.exp(intercept)
print("    tau       amplitude     amplitude / tau^{3/2}")
for t, a in zip(taus, amps):
    print(f"  {t:8.4f}   {a:12.8f}   {a / t**1.5:.10f}")
print(f"\n  fitted exponent {slope:.10f}   predicted 1.5")
print(f"  fitted prefactor {pref:.10f}   predicted 4/(3 sqrt 3) = "
      f"{4.0/(3*np.sqrt(3)):.10f}")
if abs(slope - 1.5) > 1e-9:
    fails.append(f"amplitude exponent {slope:.6f}")

print()
print("=" * 74)
if fails:
    print("FAILURES:")
    for f in fails: print("  -", f)
    raise SystemExit(1)
print("both checks hold")
