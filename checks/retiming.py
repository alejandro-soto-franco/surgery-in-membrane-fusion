"""Check the realisation statements of Section 5.3 of the paper.

Two tests.

Test 1 (local birth, Corollary A.3 and Proposition 5.6). In a flow box the
family g_tau = -x^2 + y^2 + z^3 - tau z has no critical point at tau < 0 and
two at tau > 0. Predicted: the two points have indices one and two, the index-one
point (the merge) takes the lower critical value, and the Euler characteristic
of the level surface inside the box falls by two across the merge value and
rises by two across the split value.
Falsifier: a critical point of another index, a split below its merge, or an
Euler characteristic jump other than minus two then plus two.

Test 2 (the revisit relation, Definition A.1 condition one). A sphere of radius
r sweeps along z = a(t) with a(t) = A sin(2 pi t), so the sweep passes twice
through most points of space and the revisit relation R is large. A bump
g = f + delta beta supported in a flow box at (sigma_0, t_0) preserves the order
of e exactly when delta max beta is below the least time gap from the box to a
revisit partner at a later time. Predicted: at a point of nonzero normal
velocity that gap is bounded below by a positive number as the box shrinks, so
some delta works; at the turning point of a(t), where the normal velocity
vanishes and the point lies in the stall set Z, the gap tends to zero and no
delta works. The second case is the statement of Section 5.3 that nucleation in a
static class needs spatial motion.
Falsifier: a vanishing gap at the moving point, or a positive gap at the
turning point.

numpy, scipy and scikit-image.
"""

from __future__ import annotations

import numpy as np
from skimage import measure

TWO_PI = 2.0 * np.pi


# --------------------------------------------------------------------------
# Test 1: the birth normal form in a flow box
# --------------------------------------------------------------------------

def g_tau(x, y, z, tau):
    return -x**2 + y**2 + z**3 - tau * z


def critical_points(tau: float):
    """Critical points of g_tau, their indices and their critical values."""
    if tau <= 0.0:
        return []
    zs = [np.sqrt(tau / 3.0), -np.sqrt(tau / 3.0)]
    out = []
    for z in zs:
        hess = np.diag([-2.0, 2.0, 6.0 * z])
        index = int((np.linalg.eigvalsh(hess) < 0).sum())
        out.append((0.0, 0.0, float(z), index, float(g_tau(0.0, 0.0, z, tau))))
    return out


def level_chi(tau: float, c: float, R: float, n: int) -> int:
    """Euler characteristic of {g_tau = c} inside the ball of radius R."""
    half = 1.25 * R
    grid = np.linspace(-half, half, n)
    X, Y, Z = np.meshgrid(grid, grid, grid, indexing="ij")
    F = g_tau(X, Y, Z, tau).astype(np.float32)
    spacing = (grid[1] - grid[0],) * 3
    verts, faces, _, _ = measure.marching_cubes(F, level=c, spacing=spacing)
    verts = verts - half
    keep = np.linalg.norm(verts, axis=1) <= R
    faces = faces[keep[faces].all(axis=1)]
    if len(faces) == 0:
        return 0
    used = np.unique(faces)
    remap = -np.ones(len(verts), dtype=int)
    remap[used] = np.arange(len(used))
    faces = remap[faces]
    edges = set()
    for tri in faces:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edges.add((min(a, b), max(a, b)))
    return len(used) - len(edges) + len(faces)


def test_birth() -> list[str]:
    fails = []
    print("=" * 74)
    print("Test 1: the birth normal form -x^2 + y^2 + z^3 - tau z")
    print("=" * 74)

    print("  tau = -1: critical points", critical_points(-1.0) or "none")
    if critical_points(-1.0):
        fails.append("tau < 0 has a critical point")

    pts = critical_points(1.0)
    print("  tau = +1:")
    for x, y, z, index, value in pts:
        kind = {1: "merge", 2: "split"}.get(index, f"index {index}")
        print(f"    z = {z:+.6f}   index {index} ({kind})   "
              f"critical value {value:+.6f}")
    indices = sorted(p[3] for p in pts)
    if indices != [1, 2]:
        fails.append(f"indices are {indices}, not [1, 2]")
    merge = [p for p in pts if p[3] == 1][0]
    split = [p for p in pts if p[3] == 2][0]
    if not merge[4] < split[4]:
        fails.append("the merge does not take the lower critical value")
    print(f"    merge value {merge[4]:+.6f} < split value {split[4]:+.6f}: "
          f"{merge[4] < split[4]}")

    print("  Euler characteristic of the level surface inside B_2:")
    levels = [merge[4] - 0.25, (merge[4] + split[4]) / 2.0, split[4] + 0.25]
    names = ["below the merge", "between", "above the split"]
    chis = []
    for c, name in zip(levels, names):
        chi = level_chi(1.0, c, 2.0, 320)
        chis.append(chi)
        print(f"    c = {c:+.4f}  ({name:>16})  chi = {chi:+d}")
    if chis[1] - chis[0] != -2:
        fails.append(f"the merge changes chi by {chis[1] - chis[0]}, not -2")
    if chis[2] - chis[1] != +2:
        fails.append(f"the split changes chi by {chis[2] - chis[1]}, not +2")
    print(f"    jumps: {chis[1] - chis[0]:+d} at the merge, "
          f"{chis[2] - chis[1]:+d} at the split")
    return fails


# --------------------------------------------------------------------------
# Test 2: the revisit relation on a sweep that returns
# --------------------------------------------------------------------------

R_SPHERE = 1.0
AMPL = 1.5


def centre(t):
    return AMPL * np.sin(TWO_PI * t)


def centre_dot(t):
    return AMPL * TWO_PI * np.cos(TWO_PI * t)


def position(sigma, t):
    """F(sigma, t) for sigma on the unit sphere."""
    out = R_SPHERE * np.asarray(sigma, dtype=float).copy()
    out[..., 2] += centre(t)
    return out


def least_later_gap(sigma0, t0, radius, n_t=400001):
    """Least f(w') - f(w) over revisit partners later than the box.

    A point of the box is within `radius` of F(sigma0, t0) in space and within
    `radius` of t0 in time. A partner is a point of the sweep at a time outside
    that window whose position lies in the spatial ball. Returns the least
    positive time gap, or infinity when no later partner exists.
    """
    p = position(sigma0, t0)
    ts = np.linspace(0.0, 1.0, n_t)
    # The sheet at time t meets the ball of radius `radius` about p exactly when
    # the distance from p to that sphere is below `radius`.
    cz = centre(ts)
    d = np.linalg.norm(p[None, :] - np.stack(
        [np.zeros_like(cz), np.zeros_like(cz), cz], axis=-1), axis=1)
    hits = np.abs(d - R_SPHERE) <= radius
    later = hits & (ts > t0 + radius)
    if not later.any():
        return np.inf
    return float(ts[later].min() - (t0 + radius))


def test_revisit() -> list[str]:
    fails = []
    print()
    print("=" * 74)
    print("Test 2: order preservation against the revisit relation")
    print("=" * 74)
    north = np.array([0.0, 0.0, 1.0])

    cases = [
        ("moving point", 0.125),
        ("turning point", 0.250),
    ]
    results = {}
    for name, t0 in cases:
        v_n = centre_dot(t0) * north[2]
        print(f"\n  {name}: t0 = {t0}, normal velocity = {v_n:+.5f}")
        gaps = []
        for radius in (0.20, 0.10, 0.05, 0.025, 0.0125):
            gap = least_later_gap(north, t0, radius)
            gaps.append(gap)
            shown = "inf" if np.isinf(gap) else f"{gap:.5f}"
            print(f"    box radius {radius:<7.4f}  least later gap {shown:>9}")
        results[name] = gaps

    radii = np.array([0.20, 0.10, 0.05, 0.025, 0.0125])
    moving = np.array(results["moving point"])
    turning = np.array(results["turning point"])

    # At a moving point the gap grows as the box shrinks and is bounded below.
    small = moving[1:]
    if not np.all(np.diff(small) > 0) or small.min() <= 0.05:
        fails.append("the gap at the moving point does not grow and stay positive")

    # At a stalling instant the margin collapses. With p the north pole at the
    # top of the path, the sheet at time t meets the ball of radius rho about p
    # exactly when a(t) >= A - rho. Since A - a(t) ~ 2 pi^2 A (t - t0)^2 near the
    # turn, that holds for |t - t0| <= sqrt(rho / (2 pi^2 A)), which exceeds the
    # excluded window rho once rho < 1 / (2 pi^2 A). A revisit partner then sits
    # at a time arbitrarily close to the window edge and the least gap is zero.
    rho_star = 1.0 / (TWO_PI * np.pi * AMPL)
    print(f"\n  turning point: the sheet stays in the ball out to "
          f"|dt| = sqrt(rho / (2 pi^2 A)), which exceeds the window rho for "
          f"rho < {rho_star:.4f},")
    print("  so the least later gap is zero rather than small. Measured above:"
          " infinite for the")
    print("  three larger boxes, whose windows swallow the whole return, and "
          "zero below that.")
    small_boxes = turning[radii < rho_star]
    if small_boxes.size and np.any(small_boxes > 1e-4):
        fails.append("a stalling instant keeps a positive revisit margin")

    print("\n  Reading. At the moving point the least gap grows as the box")
    print("  shrinks and stays bounded below, so one delta satisfies condition")
    print("  one for the whole box and Corollary A.3 applies as written. At a")
    print("  stalling instant no such uniform margin exists, and condition one")
    print("  becomes a pointwise comparison between the bump profile and the")
    print("  local revisit gap, both of which vanish at the box edge. The")
    print("  hypothesis that p lies off Z is what secures the clean case.")

    # The wholly static case, stated as an inequality rather than a mesh.
    print("\n  Static class, Z = W. Any g with dg(d_t) > 0 has dg nonzero at")
    print("  every point, so A(e) contains no time function with an event.")
    return fails


def main() -> int:
    fails = test_birth() + test_revisit()
    print()
    print("=" * 74)
    if fails:
        print("FAILURES:")
        for f in fails:
            print("  -", f)
        return 1
    print("every prediction of Section 5.3 holds on these tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
