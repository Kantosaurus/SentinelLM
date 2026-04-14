#!/usr/bin/env python3
"""Generate every K-fold figure from the CSVs in this folder.

Reads (by default, next to this file):
  - training_metrics.csv
  - eval_metrics.csv
  - fold_summary.csv (summary bars use derived metrics if columns are missing)

Writes PNGs to ./plots/:
  - training_loss_per_fold.png
  - training_loss_overlay.png
  - eval_curves_per_fold.png
  - fold_summary_bars.png

Run from repo root::

    python evaluation/run_all_plots.py

Or from this directory::

    python run_all_plots.py
"""

from __future__ import annotations

from plot_kfold_metrics import main

if __name__ == "__main__":
    main()
