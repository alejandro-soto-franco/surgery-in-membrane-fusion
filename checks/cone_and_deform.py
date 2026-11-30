"""Gaussian mass at a pinch and the deformation invariants of a pathway.

Part one checks thm:cone. For a surface of revolution the Gaussian integral is
the end-tangent form

    int K dA = -2 pi [cos phi],

so the mass inside a ball about the vertex of the asymptotic cone follows from
the profile alone. Hyperboloids of one and of two sheets that share a circular
asymptotic cone of half-angle alpha about the axis realise the two sides of an
event, and the theorem predicts

    neck side        2 pi * 0 - 4 pi sin alpha = -4 pi sin alpha,
    two-sheet side   2 pi * 2 - 4 pi sin alpha =  4 pi (1 - sin alpha),

since the slice inside the ball is an annulus on one side and two discs on the
other, and the link of the cone has length L = 4 pi sin alpha. The catenoid is
the limiting case L = 4 pi.

Part two checks cor:deform and cor:barrier-deform on triangulated surfaces. A
simplicial 1-handle performs each event: a disc is excised from each sheet and a
triangulated annulus is glued between the two boundary loops, which drops the
Euler characteristic by two. Three pathways run from three apposed spheres to
one. The first uses the two merges the endpoints require. The second splits the
fused component and merges it again. The third attaches a handle to the single
component and removes it, which is the nucleated pair placed where the
saddle-splay energy is largest. The total angle defect of each slice is reported
against 2 pi chi.

Falsification: a measured mass that differs from the predicted one by more than
1e-5 at a waist of 1e-4, a measured angle defect that differs from 2 pi chi by
more than 1e-8, an event count whose parity differs from that of n, or a net
saddle-splay energy that differs between the three pathways.
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi
FOUR_PI = 4.0 * np.pi


# --------------------------------------------------------------------- part one
def gauss_of_profile(r: np.ndarray, z: np.ndarray) -> float:
    """-2 pi [cos phi] from the end tangents of the generator."""
    seg = np.unwrap(np.arctan2(np.diff(z), np.diff(r)))
    return float(-TWO_PI * (np.cos(seg[-1]) - np.cos(seg[0])))


def inside_unit_ball(r: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keep = np.hypot(r, z) <= 1.0
    return r[keep], z[keep]


def one_sheet(eps: float, a: float, c: float, n: int = 400001):
    u = np.arccosh(2.0 / (eps * max(a, c)) + 1.0)
    t = np.linspace(-u, u, n)
    return eps * a * np.cosh(t), eps * c * np.sinh(t)


def two_sheet_upper(eps: float, a: float, c: float, n: int = 400001):
    u = np.arccosh(2.0 / (eps * max(a, c)) + 1.0)
    t = np.linspace(0.0, u, n)
    return eps * a * np.sinh(t), eps * c * np.cosh(t)


def catenoid(waist: float, n: int = 400001):
    u = np.arccosh(4.0 / waist + 1.0)
    t = np.linspace(-u, u, n)
    return waist * np.cosh(t), waist * t


def part_one() -> float:
    print("== Gaussian mass at a pinch, hyperboloids in the unit ball ==")
    print(f"{'alpha':>7} {'eps':>8} {'neck':>13} {'predicted':>13} "
          f"{'two sheets':>13} {'predicted':>13}")
    worst = 0.0
    for alpha_deg in (75.0, 60.0, 45.0, 30.0, 15.0):
        alpha = np.radians(alpha_deg)
        a, c = np.sin(alpha), np.cos(alpha)
        pn, ps = -FOUR_PI * np.sin(alpha), FOUR_PI * (1.0 - np.sin(alpha))
        for eps in (1e-2, 1e-3, 1e-4):
            mn = gauss_of_profile(*inside_unit_ball(*one_sheet(eps, a, c)))
            ms = 2.0 * gauss_of_profile(*inside_unit_ball(*two_sheet_upper(eps, a, c)))
            print(f"{alpha_deg:7.1f} {eps:8.0e} {mn:13.6f} {pn:13.6f} "
                  f"{ms:13.6f} {ps:13.6f}")
            if eps <= 1e-4:
                worst = max(worst, abs(mn - pn), abs(ms - ps))
    print(f"worst error at a waist of 1e-4: {worst:.3e}")
    print("\n== catenoidal neck, the case L = 4 pi ==")
    for waist in (1e-2, 1e-3, 1e-4):
        m = gauss_of_profile(*inside_unit_ball(*catenoid(waist)))
        print(f"waist {waist:8.0e}  mass {m:13.6f}  error {abs(m + FOUR_PI):.3e}")
    return worst


# --------------------------------------------------------------------- part two
def icosphere(radius: float, subdiv: int):
    t = (1.0 + 5.0 ** 0.5) / 2.0
    x = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
                  [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], dtype=float)
    tri = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
                    [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                    [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for _ in range(subdiv):
        mid: dict[tuple[int, int], int] = {}
        pts = list(x)
        out = []
        for f in tri:
            m = []
            for i in range(3):
                a, b = int(f[i]), int(f[(i + 1) % 3])
                key = (min(a, b), max(a, b))
                if key not in mid:
                    mid[key] = len(pts)
                    pts.append(0.5 * (pts[a] + pts[b]))
                m.append(mid[key])
            out += [[f[0], m[0], m[2]], [f[1], m[1], m[0]],
                    [f[2], m[2], m[1]], [m[0], m[1], m[2]]]
        x, tri = np.array(pts), np.array(out)
    return radius * x / np.linalg.norm(x, axis=1, keepdims=True), tri


def compact(x, tri):
    used, inv = np.unique(tri.reshape(-1), return_inverse=True)
    return x[used], inv.reshape(-1, 3)


def join(xa, ta, xb, tb):
    return np.concatenate([xa, xb]), np.concatenate([ta, tb + len(xa)])


def euler(x, tri) -> int:
    e = {(min(int(a), int(b)), max(int(a), int(b)))
         for f in tri for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}
    return len(np.unique(tri.reshape(-1))) - len(e) + len(tri)


def boundary_loops(tri) -> list[list[int]]:
    """Ordered boundary loops, from the halfedges with no twin."""
    he = {}
    for f in tri:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            he[(int(a), int(b))] = he.get((int(a), int(b)), 0) + 1
    nxt = {a: b for (a, b) in he if (b, a) not in he}
    loops, seen = [], set()
    for start in list(nxt):
        if start in seen:
            continue
        v, loop = start, []
        while v not in seen:
            seen.add(v)
            loop.append(v)
            v = nxt[v]
        loops.append(loop)
    return loops


def angle_defect_total(x, tri) -> float:
    """Sum of 2 pi minus the corner angles at each vertex."""
    nv = len(x)
    total = np.full(nv, TWO_PI)
    p = x[tri]
    for i in range(3):
        u = p[:, (i + 1) % 3] - p[:, i]
        w = p[:, (i + 2) % 3] - p[:, i]
        cosang = np.einsum("ij,ij->i", u, w) / (
            np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1))
        ang = np.arccos(np.clip(cosang, -1.0, 1.0))
        np.add.at(total, tri[:, i], -ang)
    return float(total.sum())


def excise(x, tri, axis_sign: float, offset: float):
    cen = x[tri].mean(axis=1)
    keep = axis_sign * cen[:, 2] <= offset
    return compact(x, tri[keep])


def glue_annulus(x, tri):
    """Glue a triangulated annulus between the two boundary loops."""
    loops = boundary_loops(tri)
    assert len(loops) == 2, f"expected two boundary loops, found {len(loops)}"
    A, B = loops
    n = min(len(A), len(B))
    A = [A[i] for i in np.linspace(0, len(A), n, endpoint=False).astype(int)]
    B = [B[i] for i in np.linspace(0, len(B), n, endpoint=False).astype(int)]
    pa, pb = x[np.array(A)], x[np.array(B)]
    cost = [np.linalg.norm(pa - pb[np.remainder(k - np.arange(n), n)], axis=1).sum()
            for k in range(n)]
    k = int(np.argmin(cost))
    C = [B[(k - m) % n] for m in range(n)]
    new = []
    for m in range(n):
        a0, a1 = A[m], A[(m + 1) % n]
        c0, c1 = C[m], C[(m + 1) % n]
        new += [[a1, a0, c0], [a1, c0, c1]]
    return x, np.concatenate([tri, np.array(new, dtype=np.int64)])


def merge_pair(xa, ta, xb, tb, cut_a: float, cut_b: float):
    xa, ta = excise(xa, ta, +1.0, cut_a)
    xb, tb = excise(xb, tb, -1.0, -cut_b)
    return glue_annulus(*join(xa, ta, xb, tb))


def slice_report(name: str, x, tri) -> tuple[str, int, float]:
    chi = euler(x, tri)
    return name, chi, angle_defect_total(x, tri)


def part_two() -> float:
    sphere = icosphere(1.0, 3)
    A = (sphere[0].copy(), sphere[1])
    B = (sphere[0] + np.array([0.0, 0.0, 2.2]), sphere[1])
    C = (sphere[0] + np.array([0.0, 0.0, 4.4]), sphere[1])
    three = join(*join(*A, *B), *C)
    first = merge_pair(*A, *B, 0.80, 1.40)
    second = merge_pair(*first, *C, 3.00, 3.60)
    handled = glue_annulus(*excise(*excise(*second, +1.0, 5.15), -1.0, 0.75))

    pathways = {
        "two merges": [("three", three), ("one merge", join(*first, *C)),
                       ("two merges", second)],
        "split and merge": [("three", three), ("one merge", join(*first, *C)),
                            ("two merges", second), ("split", join(*first, *C)),
                            ("three merges", second)],
        "handle on and off": [("three", three), ("one merge", join(*first, *C)),
                              ("two merges", second), ("handle on", handled),
                              ("handle off", second)],
    }
    print("\n== three pathways from three spheres to one ==")
    worst = 0.0
    nets = []
    for label, states in pathways.items():
        print(f"{label}:")
        chis = []
        for name, (x, tri) in states:
            nm, chi, defect = slice_report(name, x, tri)
            err = abs(defect - TWO_PI * chi)
            worst = max(worst, err)
            chis.append(chi)
            print(f"    {nm:>13}  chi {chi:>3}  defect/pi {defect/np.pi:+9.6f}  "
                  f"2 chi {2*chi:+3d}  error {err:.2e}")
        steps = np.diff(chis)
        merges = int(np.sum(steps == -2))
        splits = int(np.sum(steps == +2))
        profile = np.concatenate([[0.0], np.cumsum(np.where(steps == -2, 1.0, -1.0))])
        nets.append(profile[-1])
        print(f"    events {merges+splits}  merges {merges}  splits {splits}  "
              f"n {merges-splits}  parity {(merges+splits-(merges-splits)) % 2}  "
              f"E(T)/4 pi k {profile[-1]:+.0f}  max E/4 pi k {profile.max():+.0f}")
    assert len(set(nets)) == 1, f"net energies differ: {nets}"
    print(f"worst Gauss-Bonnet error: {worst:.3e}")
    return worst


def main() -> int:
    w1 = part_one()
    w2 = part_two()
    print(f"\nworst error in part one {w1:.3e} and in part two {w2:.3e}")
    return 0 if (w1 < 1e-5 and w2 < 1e-8) else 1


if __name__ == "__main__":
    raise SystemExit(main())
