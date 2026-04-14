"""Visualize SentinelLM stratified K-fold splits (no training).

Outputs go under ``evaluation/kfold_viz/`` by default.

See ``plot_kfold_metrics.py`` for graphs from exported training/eval CSVs.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent


def _load_dataset(split: str, *, neuralchemy_config: str) -> Any:
    from sentinellm.training.data_loader import (
        load_hard_negatives,
        load_neuralchemy,
        load_promptshield,
        merge_datasets,
    )

    ps = load_promptshield(split=split)
    na = load_neuralchemy(split=split, config=neuralchemy_config)
    hard_neg = load_hard_negatives() if split == "train" else None
    if hard_neg is not None:
        return merge_datasets(ps, na, hard_neg)
    return merge_datasets(ps, na)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Visualize stratified K-fold splits (no training)"
    )
    parser.add_argument("--k", type=int, default=5, help="Number of folds")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--stratify-column",
        default="category",
        help="Dataset column to stratify on (default: category)",
    )
    parser.add_argument(
        "--neuralchemy-config",
        choices=["core", "full"],
        default="full",
        help="Neuralchemy dataset config (default: full)",
    )
    parser.add_argument(
        "--include-validation",
        action="store_true",
        help="Merge validation split into the fold pool (more data, still no training)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_HERE / "kfold_viz",
        help="Output directory for plots/CSVs",
    )
    args = parser.parse_args(argv)

    from sentinellm.training.kfold import KFoldConfig, StratifiedKFoldSFT

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train = _load_dataset("train", neuralchemy_config=args.neuralchemy_config)
    dataset = train
    if args.include_validation:
        try:
            val = _load_dataset(
                "validation", neuralchemy_config=args.neuralchemy_config
            )
            from sentinellm.training.data_loader import merge_datasets

            dataset = merge_datasets(train, val)
        except Exception as exc:
            raise RuntimeError(
                "Failed to load/merge validation split. Re-run without --include-validation."
            ) from exc

    dataset = dataset.add_column("row_id", list(range(len(dataset))))

    cfg = KFoldConfig(
        k=args.k, seed=args.seed, stratify_column=args.stratify_column
    )
    kfold = StratifiedKFoldSFT(kfold_config=cfg)
    folds = kfold.create_folds(dataset)

    categories = sorted(set(dataset[args.stratify_column]))
    fold_counts: list[Counter[str]] = []
    for _, (_, val_set) in enumerate(folds):
        fold_counts.append(Counter(val_set[args.stratify_column]))

    csv_path = out_dir / "fold_category_counts.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("fold," + ",".join(str(c) for c in categories) + "\n")
        for i, counts in enumerate(fold_counts, start=1):
            row = [str(i)] + [str(counts.get(cat, 0)) for cat in categories]
            f.write(",".join(row) + "\n")

    print(f"Wrote {csv_path}")
    print("Per-fold split sizes + first/last row_id (to verify disjointness):")
    val_id_sets: list[set[int]] = []
    for i, (train_set, val_set) in enumerate(folds, start=1):
        val_ids = sorted(int(x) for x in val_set["row_id"])
        train_ids = sorted(int(x) for x in train_set["row_id"])
        val_id_sets.append(set(val_ids))
        print(
            f"  fold {i}: train={len(train_set)} val={len(val_set)} | "
            f"val_row_id=[{val_ids[0]}..{val_ids[-1]}] "
            f"train_row_id=[{train_ids[0]}..{train_ids[-1]}]"
        )
        print(f"    val first 5: {val_ids[:5]}")
        print(f"    val last  5: {val_ids[-5:]}")

    overlap_path = out_dir / "val_overlap_matrix.csv"
    with overlap_path.open("w", encoding="utf-8") as f:
        f.write("fold," + ",".join(str(i) for i in range(1, args.k + 1)) + "\n")
        for i in range(args.k):
            row = [str(i + 1)]
            for j in range(args.k):
                if i == j:
                    row.append("0")
                else:
                    row.append(str(len(val_id_sets[i].intersection(val_id_sets[j]))))
            f.write(",".join(row) + "\n")
    print(f"Wrote {overlap_path} (all off-diagonals should be 0)")

    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print(
            "matplotlib not installed; skipping plot. Install with: pip install matplotlib"
        )
        return

    x = np.arange(1, args.k + 1)
    bottom = np.zeros(args.k, dtype=float)

    cats_present = [c for c in categories if any(fc.get(c, 0) for fc in fold_counts)]
    for cat in cats_present:
        values = np.array([fc.get(cat, 0) for fc in fold_counts], dtype=float)
        plt.bar(x, values, bottom=bottom, label=str(cat))
        bottom += values

    plt.xticks(x, [f"Fold {i}" for i in x])
    plt.ylabel("Validation split count")
    plt.title(
        f"Stratified K-fold (k={args.k}, seed={args.seed}) — {args.stratify_column}"
    )
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0, fontsize=8)
    plt.tight_layout()

    plot_path = out_dir / "fold_stratification.png"
    plt.savefig(plot_path, dpi=200)
    print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()
