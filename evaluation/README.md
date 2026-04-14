# K-fold evaluation plots

CSV exports live here:

- `training_metrics.csv` — per-step training logs by fold
- `eval_metrics.csv` — per-step validation metrics by fold
- `fold_summary.csv` — optional; if it does not include `best_eval_loss` / `best_eval_token_accuracy`, those values are **derived** from the eval and training CSVs

## Generate figures (all graphs)

From the repository root:

```bash
python evaluation/run_all_plots.py
```

Same plots, lower-level script:

```bash
python evaluation/plot_kfold_metrics.py
```

PNG outputs are written to `evaluation/plots/`:

- `training_loss_per_fold.png`
- `training_loss_overlay.png`
- `eval_curves_per_fold.png`
- `fold_summary_bars.png`

Requires `matplotlib` (`pip install matplotlib`).

## Fold split visualization (no training)

Loads datasets and plots stratification only (needs `datasets`, `scikit-learn`, `matplotlib`):

```bash
python evaluation/kfold_visualize.py --k 5 --seed 42
```

Default output directory: `evaluation/kfold_viz/`.
