# Surgery in membrane fusion

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22063173.svg)](https://doi.org/10.5281/zenodo.22063173)

LaTeX source for the preprint *Surgery in membrane fusion*.

Since the Gaussian curvature term of the Helfrich energy is constant on each
topological type, a theory posed at fixed type discards it. Membrane fusion is a
sequence of topology changes along which this paper follows that term. Fusion is
modelled here as a family of leaflet surfaces whose topology changes at isolated
pinches sweeping a topological cobordism in space-time. At a pinch through a
neck whose area and Willmore energy vanish in shrinking balls the bending energy
is continuous and the saddle-splay term jumps by $-4\pi\bar\kappa$ per merge. Since
every immersion of one fixed surface has the same total Gaussian curvature, that
jump needs a slice at which the surface is replaced. On each side of a pinch the
concentrated Gaussian mass is $2\pi\chi - L$ for the Euler characteristic $\chi$
of the slice inside a shrinking ball and the length $L$ of the link of the
asymptotic cone. Whatever that cone the two sides differ by $-4\pi$. A
pore rim integrates the Gaussian curvature to $-4\pi$ whatever its profile and a
pore in a hemifusion diaphragm to $-8\pi$. Two aspect ratios of a half-torus rim
follow from the classical energy of a toroidal segment and depend on no modulus:
$\rho^\ast = 1.5985$ for a rim free to choose its tube radius and $(\pi +
\sqrt{\pi^2-8})/2$ for a rim stationary in both radii under tension. A
comparison with simulated line tensions was specified before it was run and
fails narrowly, since in the water-pore convention the model gives $31$ to $39$ pN against a simulated range of $40$ to $100$ pN. Along an evolution of finite bending energy and bounded area whose Willmore
energy does not increase, a pinch whose limiting varifold has density two
requires a Willmore energy of at least $8\pi$. The surgery number and the class imbalance
depend on the cobordism alone while the number of pinches stays free above $|n|$
at fixed parity. Under Cerf's stratification of a space of functions two time
functions on one cobordism differ by crossings of critical values and by
cancelling pairs of critical points. A pair inserted where the saddle-splay
energy is largest raises that maximum by $4\pi|\bar\kappa|$. The net
saddle-splay energy of a fusion is therefore read from its endpoints while its
barrier is not.

## Build

```
latexmk
```

pdfLaTeX and biber, both from TeX Live. No package outside TeX Live is needed.

## Layout

- `main.tex`: document root, front matter and abstract
- `preamble.tex`: packages, theorem environments, macros
- `sections/`: the ten sections, one file each
- `figures/`: the six figures
- `refs.bib`: bibliography, biblatex with the alphabetic style
- `checks/`: six measured comparisons. The line-tension comparison whose
  hypothesis was committed with its threshold before the comparison was run.
  The Gaussian mass at a pinch against the deformation invariants of a pathway.
  The charge and concentrated mass of a higher event. The realisation statements
  of Section 5.3. The logarithmic bending barrier together with the pore radius
  equation. The Willmore gradient, its linearisation and the dissipation
  identities of Section 9 on a spectrally differentiated immersion of the torus
  with no umbilic point. `cone_and_deform.py`, `rim_slope.py` and
  `willmore_gradient.py` need numpy alone. The four others need scipy and
  scikit-image as well. Each script prints its own falsification
  thresholds, exits non-zero on a failure and has its captured output beside it.

The figures are included as the PDFs their generators produce. Re-typesetting
them from their TikZ sources on every build exhausts TeX's main memory pool,
since the six meshes come to some thirty-two thousand paths with a colour mix
apiece.

## Archive

This repository is archived on Zenodo. The concept DOI
[`10.5281/zenodo.22063173`](https://doi.org/10.5281/zenodo.22063173) always
resolves to the latest version. Version 3 of the deposit, the tag `v3`, has the
DOI [`10.5281/zenodo.24677622`](https://doi.org/10.5281/zenodo.24677622).
Version 2 has [`10.5281/zenodo.24667584`](https://doi.org/10.5281/zenodo.24667584)
and version 1 has [`10.5281/zenodo.22063174`](https://doi.org/10.5281/zenodo.22063174).

## Licence

Creative Commons Attribution 4.0 International. See `LICENSE`.
