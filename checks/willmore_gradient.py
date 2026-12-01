"""The Willmore gradient, its linearisation and the dissipation identities.

Every surface here is a doubly periodic immersion of the torus differentiated by
the fast Fourier transform, under which a trig polynomial of modest degree is
resolved to roundoff and derivatives up to fourth order are exact. The base
surface is a round torus displaced along its normal by a trig polynomial, whose
umbilic defect H^2 - K and gradient of mean curvature are both bounded away from
zero on the grid. Orientation is fixed by h_ab = N . X_ab with N the normalised
cross product of the coordinate tangents. The sphere of radius r then has
H = -1/r and the evolution identities of Section 9 hold as printed.

A normal motion is realised as the straight-line map X + e phi N. It differs
from the integral curve of phi N at second order in e, in a term even in e that
the central differences below remove.

Check A. The first variation of the Willmore energy. Predicted:
d/de W[X + e phi N] = integral of phi (Laplacian H + 2H(H^2 - K)) dA.
Falsifier: a relative error above 1e-6 that does not fall with the step.

Check B. The Jacobi operator of Proposition 9.11. Predicted: the pointwise
derivative of the Willmore gradient along a normal motion of speed phi equals
L[phi] = (1/2) Laplacian^2 phi + a^ij nabla_i nabla_j phi + b^k nabla_k phi
+ c phi with the coefficients a, b and c as printed there. Falsifier: a maximum
relative error above 1e-4 on the generic surface. The test is run against four
independent perturbations. Since a, b and c multiply derivatives of phi of
different orders, an error in any one of them moves the residual far above the
threshold.

Check C. The umbilic specialisation of Corollary 9.12. Predicted: substituting the round sphere
into a, b and c gives a^ij = r^-2 g^ij and b = c = 0 exactly. The operator
L = (1/2) Laplacian^2 + r^-2 Laplacian then has eigenvalue (1/2) lam_k (lam_k -
2 r^-2) on the k-th spherical harmonic, zero at k = 0 and k = 1 and positive
beyond. Falsifier: a nonzero remainder, or an eigenvalue of the wrong sign.

Check D. The integral of the correction term, Proposition 9.3. A normal motion
of prescribed speed is integrated by the classical fourth-order Runge-Kutta
method and both sides of the identity are evaluated by Simpson quadrature in
time. Predicted: equality. Falsifier: a relative error above 1e-5 that does not
fall with the time step.

Check E. The conjugate densities of Proposition 9.17. Predicted: under a normal
motion of speed phi the volume varies by the integral of phi, the area by minus
the integral of 2H phi and the total mean curvature by minus the integral of
K phi. Falsifier: a relative error above 1e-6 in any of the three.

Check F. The constrained gradient flow of Definition 9.1. Predicted: the
velocity v = -P(gradient) pairs to zero with each of 1, 2H and K, leaves the
volume, the area and the total mean curvature stationary to first order and
gives dW/dt = -||v||^2. Falsifier: a pairing above 1e-9 of the unprojected
pairing, a constraint derivative above 1e-8 of its own quantity, or a
dissipation mismatch above 1e-7.

Check G. The area factor of Lemma 9.6 and what Proposition 9.15 and
Corollary 9.16 derive from it. Predicted: the parallel surface at distance s has
area equal to the integral of 1 - 2Hs + Ks^2, whose moments in s give the slab
volume and the leaflet area difference -4l times the integral of H. Falsifier: a
relative error above 1e-8 in the area factor or in the area difference, or above
1e-7 in either slab volume. The term in chi of Proposition 9.15 is not tested
here, since every doubly periodic immersion has chi = 0.

Every tolerance above is a relative error. Each derivative in e is a pair of
central differences at e and e/2 combined by Richardson extrapolation, whose
error is of order e^4.
"""
from __future__ import annotations
import numpy as np

# --------------------------------------------------------------------------
# Spectral differentiation

def wavenumbers(n):
    return np.fft.fftfreq(n, d=1.0 / n)


def dd(f, axis, order=1, kcache={}):
    """Spectral derivative of a doubly periodic array along one axis."""
    n = f.shape[axis]
    key = (n, axis, order, f.ndim)
    if key not in kcache:
        k = wavenumbers(n)
        shape = [1] * f.ndim
        shape[axis] = n
        kcache[key] = (1j * k.reshape(shape)) ** order
    return np.real(np.fft.ifft(np.fft.fft(f, axis=axis) * kcache[key], axis=axis))


def grad2(f):
    return np.stack([dd(f, -2), dd(f, -1)])


# --------------------------------------------------------------------------
# Surface geometry

class Surface:
    """Geometry of a doubly periodic immersion X of shape (3, n, n)."""

    def __init__(self, X):
        self.X = X
        Xa = np.stack([dd(X, 1), dd(X, 2)])                       # (2,3,n,n)
        self.Xa = Xa
        cross = np.cross(Xa[0], Xa[1], axis=0)
        self.sqrtg = np.linalg.norm(cross, axis=0)
        self.N = cross / self.sqrtg

        g = np.einsum("aixy,bixy->abxy", Xa, Xa)
        self.g = g
        det = g[0, 0] * g[1, 1] - g[0, 1] * g[1, 0]
        self.ginv = np.stack([
            np.stack([g[1, 1] / det, -g[0, 1] / det]),
            np.stack([-g[1, 0] / det, g[0, 0] / det]),
        ])

        Xab = np.stack([np.stack([dd(Xa[a], b + 1) for b in (0, 1)]) for a in (0, 1)])
        h = np.einsum("ixy,abixy->abxy", self.N, Xab)
        self.h = h
        S = np.einsum("acxy,cbxy->abxy", self.ginv, h)            # shape operator
        self.H = 0.5 * (S[0, 0] + S[1, 1])
        self.K = S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0]
        self.hup = np.einsum("acxy,bdxy,cdxy->abxy", self.ginv, self.ginv, h)

        # dg[i, a, b] = d_i g_ab. The bracket of the Christoffel symbol is
        # B[i, j, l] = d_i g_jl + d_j g_il - d_l g_ij.
        dg = np.stack([dd(g, ax + 2) for ax in (0, 1)])           # (2,2,2,n,n)
        bracket = (dg.transpose(0, 1, 2, 3, 4)
                   + dg.transpose(1, 0, 2, 3, 4)
                   - dg.transpose(1, 2, 0, 3, 4))
        self.Gamma = 0.5 * np.einsum("klxy,ijlxy->kijxy", self.ginv, bracket)

        # Operators

    def lap(self, f):
        """Laplace-Beltrami operator in divergence form."""
        gf = grad2(f)
        flux = np.einsum("xy,abxy,bxy->axy", self.sqrtg, self.ginv, gf)
        return (dd(flux[0], 0) + dd(flux[1], 1)) / self.sqrtg

    def hess(self, f):
        gf = grad2(f)
        second = np.stack([np.stack([dd(gf[a], b) for b in (0, 1)]) for a in (0, 1)])
        return second - np.einsum("kijxy,kxy->ijxy", self.Gamma, gf)

    def integrate(self, f):
        n = self.sqrtg.shape[-1]
        return float(np.sum(f * self.sqrtg) * (2 * np.pi / n) ** 2)

        # The gradient and its linearisation

    def gradW(self):
        return self.lap(self.H) + 2 * self.H * (self.H**2 - self.K)

    def willmore(self):
        return self.integrate(self.H**2)

    def volume(self):
        return self.integrate(np.einsum("ixy,ixy->xy", self.X, self.N)) / 3.0

    def jacobi(self, phi):
        """L[phi] of Proposition 9.11."""
        H, K, g, ginv, hup = self.H, self.K, self.g, self.ginv, self.hup
        a = (H**2 - 2 * K) * ginv + 2 * H * hup
        dH = grad2(H)
        dHup = np.einsum("kjxy,jxy->kxy", ginv, dH)
        dKup = np.einsum("kjxy,jxy->kxy", ginv, grad2(K))
        b = 6 * H * dHup + 2 * np.einsum("kjxy,jxy->kxy", hup, dH) - 2 * dKup
        hessH = self.hess(H)
        lapH = self.lap(H)
        c = (4 * H * lapH
             + 2 * np.einsum("ijxy,ijxy->xy", hup, hessH)
             - self.lap(K)
             + 6 * np.einsum("ijxy,ixy,jxy->xy", ginv, dH, dH)
             + 12 * H**4 - 14 * H**2 * K + 2 * K**2)
        return (0.5 * self.lap(self.lap(phi))
                + np.einsum("ijxy,ijxy->xy", a, self.hess(phi))
                + np.einsum("kxy,kxy->xy", b, grad2(phi))
                + c * phi)


# --------------------------------------------------------------------------
# Test surfaces

def base_torus(n=96, R=2.0, r=0.8, amp=0.12):
    """A round torus displaced along its normal by a trig polynomial."""
    u = np.linspace(0, 2 * np.pi, n, endpoint=False)
    U, V = np.meshgrid(u, u, indexing="ij")
    rho = R + r * np.cos(U)
    T = np.stack([rho * np.cos(V), rho * np.sin(V), r * np.sin(U)])
    plain = Surface(T)
    w = amp * (np.cos(U) * np.sin(V) + 0.6 * np.sin(2 * U) + 0.4 * np.cos(U + 3 * V)
               + 0.25 * np.sin(3 * U - V))
    return Surface(T + w * plain.N), (U, V)


def perturbations(U, V):
    return {
        "cos u sin v": np.cos(U) * np.sin(V),
        "sin 2u": np.sin(2 * U),
        "cos(u+3v)": np.cos(U + 3 * V),
        "mixed": 0.7 * np.sin(U) + 0.5 * np.cos(2 * V) + 0.3 * np.sin(U - 2 * V),
    }


def moved(S, phi, eps):
    return Surface(S.X + eps * phi * S.N)


def deriv(S, phi, fun, eps=1e-4):
    """Derivative of a functional along the normal motion of speed phi.

    Two central differences at eps and eps/2 are combined by Richardson
    extrapolation, which removes the term of order eps^2.
    """
    d1 = (fun(moved(S, phi, eps)) - fun(moved(S, phi, -eps))) / (2 * eps)
    d2 = (fun(moved(S, phi, eps / 2)) - fun(moved(S, phi, -eps / 2))) / eps
    return (4 * d2 - d1) / 3.0


def flow_step(X, speed, t, dt):
    """One classical fourth-order Runge-Kutta step of dX/dt = speed(t) N(X)."""
    def rhs(Y, s):
        return speed(s) * Surface(Y).N
    k1 = rhs(X, t)
    k2 = rhs(X + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = rhs(X + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = rhs(X + dt * k3, t + dt)
    return X + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0


def simpson(vals, dt):
    vals = np.asarray(vals, dtype=float)
    m = len(vals) - 1
    w = np.ones(m + 1)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return float(np.sum(w * vals) * dt / 3.0)


# --------------------------------------------------------------------------
# Checks

failures = []
rule = "=" * 74

S, (U, V) = base_torus()
phis = perturbations(U, V)

print(rule)
print("Surface: round torus R = 2, r = 0.8 displaced normally by a trig polynomial")
print(rule)
print(f"  grid                      {S.H.shape[0]} x {S.H.shape[1]}")
print(f"  Willmore energy           {S.willmore():.10f}")
print(f"  total Gaussian curvature  {S.integrate(S.K):.3e}   (2 pi chi = 0)")
print(f"  least value of H^2 - K    {np.min(S.H**2 - S.K):.6e}")
print(f"  min |grad H|              {np.min(np.linalg.norm(grad2(S.H), axis=0)):.6f}")
lap_div = S.lap(S.H)
lap_cov = np.einsum("ijxy,ijxy->xy", S.ginv, S.hess(S.H))
print("  Laplacian in divergence and covariant form agree to "
      f"{np.max(np.abs(lap_div - lap_cov)) / np.max(np.abs(lap_div)):.2e}")

print()
print(rule)
print("Check A: first variation of the Willmore energy")
print(rule)
print("    perturbation       finite difference        integral of phi grad W     rel err")
for name, phi in phis.items():
    pred = S.integrate(phi * S.gradW())
    fd = deriv(S, phi, lambda Q: Q.willmore())
    rel = abs(fd - pred) / abs(pred)
    print(f"    {name:<16s}  {fd:>20.10f}  {pred:>24.10f}  {rel:8.2e}")
    if not rel < 1e-6:
        failures.append(f"Check A, {name}: relative error {rel:.2e}")

print()
print(rule)
print("Check B: the Jacobi operator of Proposition 9.11")
print(rule)
print("    perturbation       max |L[phi]|        max residual     rel err   corr")
for name, phi in phis.items():
    L = S.jacobi(phi)
    fd = deriv(S, phi, lambda Q: Q.gradW(), eps=2e-4)
    rel = np.max(np.abs(fd - L)) / np.max(np.abs(L))
    corr = float(np.corrcoef(fd.ravel(), L.ravel())[0, 1])
    print(f"    {name:<16s}  {np.max(np.abs(L)):>14.6f}  "
          f"{np.max(np.abs(fd - L)):>14.6f}  {rel:8.2e}  {corr:.9f}")
    if not rel < 1e-4:
        failures.append(f"Check B, {name}: relative error {rel:.2e}")

print()
print("  Dropping one coefficient at a time, for the perturbation 'mixed':")
phi = phis["mixed"]
L = S.jacobi(phi)
fd = deriv(S, phi, lambda Q: Q.gradW(), eps=2e-4)
parts = {
    "biharmonic": 0.5 * S.lap(S.lap(phi)),
    "a term": np.einsum("ijxy,ijxy->xy", (S.H**2 - 2 * S.K) * S.ginv + 2 * S.H * S.hup,
                        S.hess(phi)),
}
parts["b and c terms"] = L - parts["biharmonic"] - parts["a term"]
for name, term in parts.items():
    rel = np.max(np.abs(fd - (L - term))) / np.max(np.abs(L))
    print(f"    without the {name:<14s} relative error {rel:8.2e}")
    if not rel > 1e-2:
        failures.append(f"Check B: dropping the {name} left the residual at {rel:.2e}")

print()
print(rule)
print("Check C: the umbilic specialisation of Corollary 9.12")
print(rule)
from fractions import Fraction as F

print("    The sphere of radius r is umbilic with h = -g/r, H = -1/r and")
print("    K = r^-2. Since every derivative of its curvature vanishes, b = 0")
print("    term by term. The arithmetic below is exact in the rationals.")
print()
print("      r      sin^2 theta    a^11 - r^-2 g^11    a^22 - r^-2 g^22      c")
for r, s in ((F(1), F(1)), (F(3, 2), F(4, 9)), (F(7, 3), F(1, 25))):
    ginv = (1 / r**2, 1 / (r**2 * s))                    # diagonal entries
    hup = tuple(-gi / r for gi in ginv)                  # g^-1 h g^-1
    H, K = -1 / r, 1 / r**2
    a = tuple((H**2 - 2 * K) * gi + 2 * H * hi for gi, hi in zip(ginv, hup))
    resid = tuple(ai - gi / r**2 for ai, gi in zip(a, ginv))
    c = 12 * H**4 - 14 * H**2 * K + 2 * K**2
    print(f"      {str(r):<6s} {str(s):<13s} {str(resid[0]):>16s} "
          f"{str(resid[1]):>19s} {str(c):>6s}")
    if any(x != 0 for x in resid) or c != 0:
        failures.append(f"Check C: the umbilic specialisation at r = {r} left "
                        f"the remainder {resid}, {c}")
print()
print("      k   lam_k r^2    eigenvalue r^4 L_k    sign")
for k in range(6):
    lam = F(k * (k + 1))
    ev = F(1, 2) * lam * (lam - 2)
    sign = "zero" if ev == 0 else ("positive" if ev > 0 else "NEGATIVE")
    print(f"      {k}   {str(lam):>9}    {str(ev):>18}    {sign}")
    if k <= 1 and ev != 0:
        failures.append(f"Check C: eigenvalue at k = {k} is {ev}, expected zero")
    if k >= 2 and not ev > 0:
        failures.append(f"Check C: eigenvalue at k = {k} is not positive")

print()
print(rule)
print("Check D: the integral of the correction term, Proposition 9.3")
print(rule)
f_shape = 0.5 * (np.cos(U) * np.sin(V) + 0.4 * np.sin(2 * U + V))
T_end = 0.25


def speed(t):
    return f_shape * np.sin(np.pi * t / T_end)


def dspeed(t):
    return f_shape * (np.pi / T_end) * np.cos(np.pi * t / T_end)


print("    steps      left side            right side         rel err")
prev = float("inf")
for steps in (16, 32, 64):
    dt = T_end / steps
    X = S.X.copy()
    lhs_t, kv_t = [], []
    boundary = []
    for i in range(steps + 1):
        t = i * dt
        Si = Surface(X)
        v, vt = speed(t), dspeed(t)
        gv = grad2(v)
        lhs_t.append(Si.integrate(2 * Si.H * vt
                                  - np.einsum("ijxy,ixy,jxy->xy", Si.ginv, gv, gv)))
        kv_t.append(Si.integrate(Si.K * v**2))
        if i in (0, steps):
            boundary.append(Si.integrate(2 * Si.H * v))
        if i < steps:
            X = flow_step(X, speed, t, dt)
    lhs = simpson(lhs_t, dt)
    rhs = (boundary[1] - boundary[0]) + 2 * simpson(kv_t, dt)
    rel = abs(lhs - rhs) / max(abs(rhs), 1e-30)
    print(f"    {steps:>5d}  {lhs:>18.10f}  {rhs:>18.10f}  {rel:8.2e}")
    prev = rel
if not prev < 1e-5:
    failures.append(f"Check D: relative error {prev:.2e} at the finest step")

print()
print(rule)
print("Check E: the conjugate densities of Proposition 9.17")
print(rule)
area = lambda Q: Q.integrate(np.ones_like(Q.H))
tmc = lambda Q: Q.integrate(Q.H)
raw = S.gradW()
w = raw / np.max(np.abs(raw))
print("    quantity               measured derivative      predicted         rel err")
for name, fun, pred in (("volume", lambda Q: Q.volume(), S.integrate(w)),
                        ("area", area, -S.integrate(2 * S.H * w)),
                        ("total mean curvature", tmc, -S.integrate(S.K * w))):
    meas = deriv(S, w, fun)
    rel = abs(meas - pred) / abs(pred)
    print(f"    {name:<20s}  {meas:>18.10f}  {pred:>18.10f}  {rel:8.2e}")
    if not rel < 1e-6:
        failures.append(f"Check E, {name}: relative error {rel:.2e}")

print()
print(rule)
print("Check F: the constrained gradient flow of Definition 9.1")
print(rule)
basis = [np.ones_like(S.H), 2 * S.H, S.K]
gram = np.array([[S.integrate(p * q) for q in basis] for p in basis])
coeff = np.linalg.solve(gram, np.array([S.integrate(p * raw) for p in basis]))
v = -(raw - sum(ci * p for ci, p in zip(coeff, basis)))
scale = np.max(np.abs(v))
print(f"    ||grad W||              {np.sqrt(S.integrate(raw**2)):.10f}")
print(f"    ||v|| = ||P grad W||    {np.sqrt(S.integrate(v**2)):.10f}")
print(f"    Gram condition number   {np.linalg.cond(gram):.4f}")
print()
print("    conjugate density      pairing with v        pairing with grad W")
for name, p in zip(("1", "2H", "K"), basis):
    pv, pr = S.integrate(p * v), S.integrate(p * raw)
    print(f"    {name:<20s}  {pv:>18.3e}  {pr:>22.10f}")
    if not abs(pv) < 1e-9 * abs(pr):
        failures.append(f"Check F: the density {name} pairs with v at {pv:.2e}")

print()
print("    quantity               derivative along v       predicted         rel err")
for name, fun, pred in (("volume", lambda Q: Q.volume(), 0.0),
                        ("area", area, 0.0),
                        ("total mean curvature", tmc, 0.0),
                        ("Willmore energy", lambda Q: Q.willmore(),
                         -S.integrate(v**2) / scale)):
    meas = deriv(S, v / scale, fun)
    if pred == 0.0:
        print(f"    {name:<20s}  {meas:>18.3e}  {'0':>18s}")
        if not abs(meas) < 1e-8 * abs(fun(S)):
            failures.append(f"Check F: {name} moved at {meas:.2e}")
    else:
        rel = abs(meas - pred) / abs(pred)
        print(f"    {name:<20s}  {meas:>18.10f}  {pred:>18.10f}  {rel:8.2e}")
        if not rel < 1e-7:
            failures.append(f"Check F: dissipation mismatch {rel:.2e}")

print()
print(rule)
print("Check G: the area factor of the parallel surface, Lemma 9.6")
print(rule)
print("      s      measured area        1 - 2Hs + Ks^2        rel err")
for s in (0.02, 0.05, 0.1, -0.1):
    meas = area(Surface(S.X + s * S.N))
    pred = S.integrate(1 - 2 * S.H * s + S.K * s**2)
    rel = abs(meas - pred) / abs(pred)
    print(f"    {s:>+5.2f}  {meas:>18.10f}  {pred:>18.10f}  {rel:8.2e}")
    if not rel < 1e-8:
        failures.append(f"Check G, s = {s}: relative error {rel:.2e}")
ell = 0.1
nodes = np.linspace(-ell, ell, 201)
areas = np.array([area(Surface(S.X + s * S.N)) for s in nodes])
half = len(nodes) // 2
trap = lambda y, x: float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))
slab = trap(areas, nodes)
one_sided = trap(areas[half:], nodes[half:])
intK = S.integrate(S.K)
steiner = 2 * ell * area(S) + (2.0 / 3.0) * ell**3 * intK
one_pred = ell * area(S) - ell**2 * tmc(S) * 2 / 2 + (ell**3 / 3.0) * intK
adiff = area(Surface(S.X + ell * S.N)) - area(Surface(S.X - ell * S.N))
print()
print(f"    slab volume, half-thickness {ell}        {slab:.10f}")
print(f"    2 l |Sigma| + (2/3) l^3 int K           {steiner:.10f}")
print(f"    one-sided volume over [0, l]            {one_sided:.10f}")
print(f"    l |Sigma| - l^2 int H + (l^3/3) int K   {one_pred:.10f}")
print(f"    A_+ - A_-                               {adiff:.10f}")
print(f"    -4 l integral of H                      {-4 * ell * tmc(S):.10f}")
if not abs(slab - steiner) < 1e-7 * steiner:
    failures.append(f"Check G: Steiner volume off by {abs(slab - steiner):.2e}")
if not abs(one_sided - one_pred) < 1e-7 * one_pred:
    failures.append(f"Check G: one-sided volume off by {abs(one_sided - one_pred):.2e}")
if not abs(adiff + 4 * ell * tmc(S)) < 1e-8 * abs(adiff):
    failures.append("Check G: the area difference does not match Corollary 9.16")
print()
print("    Since every doubly periodic immersion has chi = 0, the term in chi")
print("    of Proposition 9.15 is tested here only through the Gauss-Bonnet")
print(f"    theorem reported above. The integral of K came to {intK:.3e}.")

print()
print(rule)
if failures:
    print(f"{len(failures)} failure(s)")
    for line in failures:
        print(f"  {line}")
    raise SystemExit(1)
print("all seven checks hold")
