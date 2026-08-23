# Surgery in membrane fusion

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22063174.svg)](https://doi.org/10.5281/zenodo.22063174)

LaTeX source for the preprint *Surgery in membrane fusion*.

The Gaussian curvature term of the Helfrich energy is topological, so a theory
posed at fixed topological type discards it. Membrane fusion is a sequence of
topology changes, and the paper determines what that term records along one.
Two leaflet classes divide a pathway's surfaces, their class imbalance is
insensitive to lipid tilt of any magnitude, and it equals the difference of the
two classes' surgery numbers. A pore rim integrates the Gaussian curvature to
$-4\pi$ whatever its profile and its radii, one surgery is 91 to 119 $k_BT$ at
the measured saddle-splay modulus, and every topology change along a constrained
gradient flow requires a Willmore energy of at least $8\pi$.

## Build

```
latexmk
```

XeLaTeX and biber, both from TeX Live. No package outside TeX Live is needed.

## Layout

- `main.tex`: document root, front matter and abstract
- `preamble.tex`: packages, theorem environments, macros
- `sections/`: the eight sections, one file each
- `figures/`: the six figures
- `refs.bib`: bibliography, biblatex with the alphabetic style

Figures are included as PDFs rather than re-typeset from their TikZ sources on
every build. The six meshes come to some thirty-two thousand paths, each with
its own colour mix, which exhausts TeX's main memory pool.

## Archive

This repository is archived on Zenodo at
[`10.5281/zenodo.22063174`](https://doi.org/10.5281/zenodo.22063174). The concept
DOI [`10.5281/zenodo.22063173`](https://doi.org/10.5281/zenodo.22063173) always
resolves to the latest version.

## Licence

Creative Commons Attribution 4.0 International. See `LICENSE`.
