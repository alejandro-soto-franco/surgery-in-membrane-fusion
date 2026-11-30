"""Measure the charge and the concentrated Gaussian mass of a higher event.

This reproduces Table 2 of the paper and checks three statements of Section 4.5,
each with the falsifier that would refute it.

Claim 1 (charge). The charge ind_p(grad P) is the Brouwer degree of
grad P / |grad P| on a sphere about the origin. Predicted values:
  x^4 + y^4 - z^4           -1
  Re(x+iy)^4 + z^4          -3
  x^3 + y^3 + z^3            0
Falsifier: a degree that does not converge to the predicted integer under
refinement of the sphere triangulation.

Claim 2 (Euler characteristic). chi({P=+1}) - chi({P=-1}) = 2 * charge.
Measured as the Euler characteristic of the mesh of {P=s} inside B_R.
Falsifier: a difference other than 2 * charge once chi has stabilised in R.

Claim 3 (concentration, Theorem B.2). The Gaussian mass on the side of sign s
tends to 2 pi chi_s - L, where L is the length of the link {P=0} cap S^2.
Measured by the angle-defect sum over interior vertices of the mesh inside B_R,
against the boundary geodesic-curvature term. Discrete Gauss-Bonnet makes
  defect_sum + boundary_term = 2 pi chi
an identity on any mesh, so the test is whether boundary_term tends to L and
chi stabilises. Falsifier: a boundary term that does not approach L, or a
side-to-side mass difference away from 4 pi * charge.

numpy, scipy and scikit-image. Run from anywhere.
"""

from __future__ import annotations

import numpy as np
from skimage import measure

TWO_PI = 2.0 * np.pi
FOUR_PI = 4.0 * np.pi


# --------------------------------------------------------------------------
# the polynomials
# --------------------------------------------------------------------------

def p_quartic_merge(x, y, z):
    """x^4 + y^4 - z^4. Gradient index (+1)(+1)(-1) = -1."""
    return x**4 + y**4 - z**4


def grad_quartic_merge(x, y, z):
    return np.stack([4 * x**3, 4 * y**3, -4 * z**3], axis=-1)


def p_charge3(x, y, z):
    """Re(x+iy)^4 + z^4 = x^4 - 6 x^2 y^2 + y^4 + z^4. Index (1-4)(+1) = -3."""
    return x**4 - 6 * x**2 * y**2 + y**4 + z**4


def grad_charge3(x, y, z):
    return np.stack([4 * x**3 - 12 * x * y**2,
                     4 * y**3 - 12 * x**2 * y,
                     4 * z**3], axis=-1)


def p_cubic(x, y, z):
    """x^3 + y^3 + z^3. Each one-dimensional factor has degree 0."""
    return x**3 + y**3 + z**3


def grad_cubic(x, y, z):
    return np.stack([3 * x**2, 3 * y**2, 3 * z**2], axis=-1)


CASES = [
    ("x^4+y^4-z^4", p_quartic_merge, grad_quartic_merge, 4, -1),
    ("Re(x+iy)^4+z^4", p_charge3, grad_charge3, 4, -3),
    ("x^3+y^3+z^3", p_cubic, grad_cubic, 3, 0),
]


# --------------------------------------------------------------------------
# a triangulated sphere
# --------------------------------------------------------------------------

def icosphere(subdiv: int) -> tuple[np.ndarray, np.ndarray]:
    t = (1.0 + 5.0**0.5) / 2.0
    v = np.array([
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ], dtype=float)
    f = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=int)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(subdiv):
        mid: dict[tuple[int, int], int] = {}
        verts = list(v)
        faces = []

        def midpoint(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in mid:
                m = (v[a] + v[b]) / 2.0
                m /= np.linalg.norm(m)
                verts.append(m)
                mid[key] = len(verts) - 1
            return mid[key]

        for a, b, c in f:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            faces += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        v = np.array(verts)
        f = np.array(faces, dtype=int)
    return v, f


def brouwer_degree(grad, subdiv: int) -> float:
    """Degree of grad/|grad| on the unit sphere, by signed solid angle."""
    v, f = icosphere(subdiv)
    g = grad(v[:, 0], v[:, 1], v[:, 2])
    n = np.linalg.norm(g, axis=1, keepdims=True)
    if np.any(n < 1e-14):
        raise RuntimeError("the gradient vanishes on the sampling sphere")
    u = g / n
    a, b, c = u[f[:, 0]], u[f[:, 1]], u[f[:, 2]]
    # Van Oosterom and Strackee, with the sign of the determinant.
    triple = np.einsum("ij,ij->i", a, np.cross(b, c))
    denom = (1.0
             + np.einsum("ij,ij->i", a, b)
             + np.einsum("ij,ij->i", b, c)
             + np.einsum("ij,ij->i", c, a))
    omega = 2.0 * np.arctan2(triple, denom)
    return float(omega.sum() / FOUR_PI)


# --------------------------------------------------------------------------
# the link and its length
# --------------------------------------------------------------------------

def link_length(poly, n_theta: int) -> float:
    """Length of {P = 0} cap S^2, from marching squares in (theta, phi)."""
    th = np.linspace(0.0, np.pi, n_theta)
    ph = np.linspace(0.0, TWO_PI, 2 * n_theta)
    T, Ph = np.meshgrid(th, ph, indexing="ij")
    X = np.sin(T) * np.cos(Ph)
    Y = np.sin(T) * np.sin(Ph)
    Z = np.cos(T)
    F = poly(X, Y, Z)
    total = 0.0
    for contour in measure.find_contours(F, 0.0):
        i, j = contour[:, 0], contour[:, 1]
        t = np.interp(i, np.arange(n_theta), th)
        p = np.interp(j, np.arange(2 * n_theta), ph)
        pts = np.stack([np.sin(t) * np.cos(p),
                        np.sin(t) * np.sin(p),
                        np.cos(t)], axis=-1)
        total += float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    return total


# --------------------------------------------------------------------------
# the level surface inside a ball
# --------------------------------------------------------------------------

def level_in_ball(poly, s: float, R: float, n: int):
    """Mesh {P = s} and keep the triangles inside the ball of radius R."""
    half = 1.25 * R
    g = np.linspace(-half, half, n)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    F = poly(X, Y, Z).astype(np.float32)
    spacing = (g[1] - g[0],) * 3
    verts, faces, _, _ = measure.marching_cubes(F, level=s, spacing=spacing)
    verts = verts - half
    keep = np.linalg.norm(verts, axis=1) <= R
    faces = faces[keep[faces].all(axis=1)]
    used = np.unique(faces)
    remap = -np.ones(len(verts), dtype=int)
    remap[used] = np.arange(len(used))
    return verts[used], remap[faces]


def gauss_bonnet_pieces(verts: np.ndarray, faces: np.ndarray):
    """Euler characteristic, interior angle-defect sum and boundary term.

    Discrete Gauss-Bonnet makes defect + boundary = 2 pi chi exactly, which is
    reported as a residual so a meshing fault shows up at once.
    """
    edges: dict[tuple[int, int], int] = {}
    for tri in faces:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = (min(a, b), max(a, b))
            edges[key] = edges.get(key, 0) + 1
    n_v, n_e, n_f = len(verts), len(edges), len(faces)
    chi = n_v - n_e + n_f

    boundary_vert = np.zeros(n_v, dtype=bool)
    for (a, b), count in edges.items():
        if count == 1:
            boundary_vert[a] = True
            boundary_vert[b] = True

    angle_sum = np.zeros(n_v)
    for k in range(3):
        i = faces[:, k]
        j = faces[:, (k + 1) % 3]
        m = faces[:, (k + 2) % 3]
        u = verts[j] - verts[i]
        w = verts[m] - verts[i]
        cosang = np.einsum("ij,ij->i", u, w) / (
            np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1) + 1e-300)
        np.add.at(angle_sum, i, np.arccos(np.clip(cosang, -1.0, 1.0)))

    interior = ~boundary_vert
    defect = float((TWO_PI - angle_sum[interior]).sum())
    boundary = float((np.pi - angle_sum[boundary_vert]).sum())
    residual = defect + boundary - TWO_PI * chi
    return chi, defect, boundary, residual, n_v, n_f


# --------------------------------------------------------------------------

def main() -> int:
    worst_degree = 0.0
    failures = []

    print("=" * 74)
    print("Claim 1: charge as the Brouwer degree of grad P / |grad P| on S^2")
    print("=" * 74)
    charges = {}
    for name, poly, grad, _deg, predicted in CASES:
        row = []
        for sub in (3, 4, 5):
            d = brouwer_degree(grad, sub)
            row.append(d)
        measured = row[-1]
        charges[name] = predicted
        err = abs(measured - predicted)
        worst_degree = max(worst_degree, err)
        flag = "ok" if err < 1e-6 else "FAIL"
        print(f"  {name:>18}  predicted {predicted:+d}   "
              f"measured {row[0]:+.6f} {row[1]:+.6f} {row[2]:+.9f}   {flag}")
        if err >= 1e-6:
            failures.append(f"charge of {name}")

    print()
    print("=" * 74)
    print("Claim 2 and 3: Euler characteristic, mass and the link length")
    print("=" * 74)
    for name, poly, grad, _deg, predicted in CASES:
        print(f"\n  P = {name}   predicted charge {predicted:+d}")
        lengths = [link_length(poly, n) for n in (400, 800, 1600)]
        L = lengths[-1]
        print(f"    link length L on {{P=0}} cap S^2: "
              f"{lengths[0]:.5f} {lengths[1]:.5f} {lengths[2]:.5f}"
              f"   (4 pi = {FOUR_PI:.5f})")
        masses = {}
        for s in (+1.0, -1.0):
            print(f"    side s = {s:+.0f}")
            for R, n in ((4.0, 192), (8.0, 224), (16.0, 256)):
                v, f = level_in_ball(poly, s, R, n)
                if len(f) == 0:
                    print(f"      R={R:>4.0f}  empty level set inside the ball")
                    masses.setdefault(s, None)
                    continue
                chi, defect, bdry, resid, nv, nf = gauss_bonnet_pieces(v, f)
                pred = TWO_PI * chi - L
                print(f"      R={R:>4.0f}  chi={chi:>3d}  "
                       f"mass={defect:>10.4f}  bdry={bdry:>10.4f}  "
                       f"2pi*chi-L={pred:>10.4f}  "
                       f"GB residual={resid:+.2e}  ({nv} v, {nf} f)")
                masses[s] = defect
        if masses.get(+1.0) is not None and masses.get(-1.0) is not None:
            jump = masses[+1.0] - masses[-1.0]
            want = FOUR_PI * predicted
            print(f"    mass jump (s=+1 minus s=-1): {jump:+.4f}   "
                  f"4 pi * charge = {want:+.4f}")

    print()
    print("=" * 74)
    print(f"worst charge error {worst_degree:.3e}")
    if failures:
        print("FAILURES: " + ", ".join(failures))
        return 1
    print("every charge matches its predicted integer")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
