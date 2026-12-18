# Plotting

The paper's learning curves, for comparing a run against them. The figures of the report are drawn by `analysis/figures.py`.

The paper:

> Danijar Hafner, Kuang-Huei Lee, Ian Fischer, Pieter Abbeel. Deep Hierarchical Planning from Pixels. Advances in Neural Information Processing Systems 35 (NeurIPS 2022). arXiv:2206.04114.

`paper/original-figures/` holds two of its figures as the vector PDFs of the arXiv TeX source (`arXiv-2206.04114v1.tar.gz`, folder `figures/`), with their captions: `standard/` is figure A.1 (standard benchmarks), `pinpads/` is figure 5 (Visual Pin Pad). `paper_curves.py` reads Director's mean line and band polygon exactly from their paths (PyMuPDF), calibrated on the panels' grid lines, and writes one csv per curve to `paper/` (`step,mean,low,high`, with steps in environment frames): DMLab Goals Small, Pong and Walker Walk from figure A.1, Pin Pad Three Director and Plan2Explore from figure 5. Panel and tick values per curve are the table at the top of the script.

```sh
uv run python plotting/paper_curves.py   # rewrites paper/*.csv
```
