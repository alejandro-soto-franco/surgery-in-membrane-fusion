# latexmkrc -- canonical ASF build. Copy this to each project root.
# ENGINE: XeLaTeX. The whole corpus is fontspec + unicode-math + biber,
# which pdflatex cannot load; xelatex is what every existing Makefile invokes.
# BACKEND: biber (biblatex), never BibTeX/natbib.

# ASF convention: the document root is always main.tex.
@default_files = ('main.tex');

$pdf_mode   = 5;                       # 5 = xelatex (xdv -> pdf)
$xelatex    = 'xelatex -interaction=nonstopmode -halt-on-error -file-line-error -synctex=1 %O %S';
$bibtex_use = 2;                       # always run biber when a .bcf is present
$biber      = 'biber %O %S';

# Force enough passes for cleveref / lastpage / biblatex labels to settle.
$max_repeat = 5;

$clean_ext  = 'aux bbl bcf blg fdb_latexmk fls run.xml synctex.gz xdv toc out lof lot';

# Out-of-source build (uncomment per project if desired):
# $out_dir = 'build';
