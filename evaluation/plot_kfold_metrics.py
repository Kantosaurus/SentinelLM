"""Plot K-fold metrics from CSVs in this directory (or paths you pass).

Defaults (paths relative to this file):
  - training_metrics.csv
  - eval_metrics.csv
  - fold_summary.csv (optional; if it lacks best_eval_* columns, summary is derived)

Writes PNGs to ./plots/ by default.

Run from repo root::
    python evaluation/plot_kfold_metrics.py

Or from this directory::
    cd evaluation && python plot_kfold_metrics.py
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _float(row: dict[str, Any], key: str) -> float:
    v = row.get(key, "")
    if v is None or v == "":
        return float("nan")
    if isinstance(v, str) and v.endswith("%"):
        return float(v.strip().rstrip("%"))
    return float(v)


def _int(row: dict[str, Any], key: str) -> int:
    return int(float(row[key]))


def _derive_fold_summary(
    train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Per fold: min eval_loss (and acc at that row); final train acc from last train step."""
    eval_by: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in eval_rows:
        eval_by[_int(r, "fold")].append(r)
    train_by: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        train_by[_int(r, "fold")].append(r)
    for f in eval_by:
        eval_by[f].sort(key=lambda x: _int(x, "step"))
    for f in train_by:
        train_by[f].sort(key=lambda x: _int(x, "step"))

    out: list[dict[str, Any]] = []
    for fold in sorted(eval_by.keys()):
        erows = eval_by[fold]
        best_i = min(range(len(erows)), key=lambda i: _float(erows[i], "eval_loss"))
        best = erows[best_i]
        best_loss = _float(best, "eval_loss")
        best_tok = _float(best, "eval_mean_token_accuracy") * 100.0

        trows = train_by.get(fold, [])
        final_tr = (
            _float(trows[-1], "mean_token_accuracy") * 100.0 if trows else float("nan")
        )

        out.append({
            "fold": fold,
            "best_eval_loss": best_loss,
            "best_eval_token_accuracy": best_tok,
            "final_train_token_accuracy": final_tr,
        })
    return out


def _load_summary_rows(
    summary_path: Path,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not summary_path.is_file():
        return _derive_fold_summary(train_rows, eval_rows)
    rows = _read_csv(summary_path)
    if not rows:
        return _derive_fold_summary(train_rows, eval_rows)
    keys = set(rows[0].keys())
    if "best_eval_loss" in keys and "best_eval_token_accuracy" in keys:
        return rows
    return _derive_fold_summary(train_rows, eval_rows)


def main(argv: list[str] | None = None) -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Plot K-fold CSV metrics (training, eval, summary)"
    )
    parser.add_argument(
        "--training",
        type=Path,
        default=here / "training_metrics.csv",
        help="Path to training_metrics.csv",
    )
    parser.add_argument(
        "--eval",
        type=Path,
        default=here / "eval_metrics.csv",
        help="Path to eval_metrics.csv",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=here / "fold_summary.csv",
        help="Path to fold_summary CSV (optional if derivable)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=here / "plots",
        help="Directory for output PNGs",
    )
    args = parser.parse_args(argv)

    import matplotlib.pyplot as plt

    train_path = args.training
    eval_path = args.eval
    if not train_path.is_file():
        raise FileNotFoundError(f"Missing training CSV: {train_path}")
    if not eval_path.is_file():
        raise FileNotFoundError(f"Missing eval CSV: {eval_path}")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = _read_csv(train_path)
    eval_rows = _read_csv(eval_path)

    folds_train: dict[int, list[dict[str, Any]]] = {}
    for r in train_rows:
        f = _int(r, "fold")
        folds_train.setdefault(f, []).append(r)
    for f in folds_train:
        folds_train[f].sort(key=lambda x: _int(x, "step"))

    folds_eval: dict[int, list[dict[str, Any]]] = {}
    for r in eval_rows:
        f = _int(r, "fold")
        folds_eval.setdefault(f, []).append(r)
    for f in folds_eval:
        folds_eval[f].sort(key=lambda x: _int(x, "step"))

    colors = plt.cm.tab10.colors

    n_folds = max(folds_train.keys()) if folds_train else 0
    fig1, axes = plt.subplots(n_folds, 1, figsize=(10, 2.8 * n_folds), sharex=True)
    if n_folds == 1:
        axes = [axes]
    for i, fold in enumerate(sorted(folds_train.keys())):
        rows = folds_train[fold]
        steps = [_int(r, "step") for r in rows]
        loss = [_float(r, "loss") for r in rows]
        acc = [_float(r, "mean_token_accuracy") for r in rows]
        ax = axes[i]
        c = colors[(fold - 1) % len(colors)]
        ax.plot(steps, loss, color=c, lw=1.5, label="train loss")
        ax2 = ax.twinx()
        ax2.plot(steps, acc, color=c, ls="--", alpha=0.7, lw=1.2, label="mean_token_acc")
        ax.set_ylabel("loss")
        ax2.set_ylabel("mean_token_accuracy")
        ax.set_title(f"Fold {fold} — training")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("step")
    fig1.suptitle("Training metrics per fold (separate runs)", y=1.01)
    fig1.tight_layout()
    p1 = out_dir / "training_loss_per_fold.png"
    fig1.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig1)
    print(f"Wrote {p1}")

    fig2, ax = plt.subplots(figsize=(10, 5))
    for fold in sorted(folds_train.keys()):
        rows = folds_train[fold]
        steps = [_int(r, "step") for r in rows]
        loss = [_float(r, "loss") for r in rows]
        c = colors[(fold - 1) % len(colors)]
        ax.plot(steps, loss, color=c, lw=1.2, label=f"Fold {fold}")
    ax.set_xlabel("step (within fold)")
    ax.set_ylabel("train loss")
    ax.set_title("Training loss — all folds")
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    ax.grid(True, alpha=0.3)
    fig2.tight_layout()
    p2 = out_dir / "training_loss_overlay.png"
    fig2.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"Wrote {p2}")

    fig3, axes3 = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for fold in sorted(folds_eval.keys()):
        rows = folds_eval[fold]
        steps = [_int(r, "step") for r in rows]
        el = [_float(r, "eval_loss") for r in rows]
        ea = [_float(r, "eval_mean_token_accuracy") for r in rows]
        c = colors[(fold - 1) % len(colors)]
        axes3[0].plot(steps, el, color=c, lw=1.5, marker="o", ms=3, label=f"Fold {fold}")
        axes3[1].plot(steps, ea, color=c, lw=1.5, marker="o", ms=3, label=f"Fold {fold}")
    axes3[0].set_ylabel("eval_loss")
    axes3[0].set_title("Validation metrics per fold")
    axes3[0].legend(loc="upper right", ncol=2, fontsize=8)
    axes3[0].grid(True, alpha=0.3)
    axes3[1].set_ylabel("eval_mean_token_accuracy")
    axes3[1].set_xlabel("step")
    axes3[1].grid(True, alpha=0.3)
    fig3.tight_layout()
    p3 = out_dir / "eval_curves_per_fold.png"
    fig3.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig3)
    print(f"Wrote {p3}")

    summ = _load_summary_rows(args.summary, train_rows, eval_rows)
    folds_s = [_int(r, "fold") for r in summ]
    best_loss = [_float(r, "best_eval_loss") for r in summ]
    best_tok = [_float(r, "best_eval_token_accuracy") for r in summ]
    final_tr = [_float(r, "final_train_token_accuracy") for r in summ]

    fig4, axes4 = plt.subplots(1, 3, figsize=(12, 4))
    x = range(len(folds_s))
    w = 0.6
    axes4[0].bar(x, best_loss, width=w, color="steelblue")
    axes4[0].set_xticks(list(x))
    axes4[0].set_xticklabels([f"F{f}" for f in folds_s])
    axes4[0].set_ylabel("best_eval_loss")
    axes4[0].set_title("Best eval loss per fold")

    axes4[1].bar(x, best_tok, width=w, color="seagreen")
    axes4[1].set_xticks(list(x))
    axes4[1].set_xticklabels([f"F{f}" for f in folds_s])
    axes4[1].set_ylabel("best_eval_token_accuracy (%)")
    axes4[1].set_title("Best eval token acc. per fold")

    axes4[2].bar(x, final_tr, width=w, color="coral")
    axes4[2].set_xticks(list(x))
    axes4[2].set_xticklabels([f"F{f}" for f in folds_s])
    axes4[2].set_ylabel("final_train_token_accuracy (%)")
    axes4[2].set_title("Final train token acc. per fold")

    for ax in axes4:
        ax.grid(True, axis="y", alpha=0.3)
    fig4.suptitle("Fold summary (one bar per fold)", y=1.02)
    fig4.tight_layout()
    p4 = out_dir / "fold_summary_bars.png"
    fig4.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig4)
    print(f"Wrote {p4}")


if __name__ == "__main__":
    main()
