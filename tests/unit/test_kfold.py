"""Tests for K-fold cross-validation module."""

from __future__ import annotations

import pytest

from sentinellm.training.kfold import (
    KFoldConfig,
    KFoldResults,
    FoldMetrics,
    StratifiedKFoldSFT,
)


class TestKFoldConfig:

    def test_defaults(self):
        cfg = KFoldConfig()
        assert cfg.k == 5
        assert cfg.seed == 42
        assert cfg.stratify_column == "category"

    def test_custom(self):
        cfg = KFoldConfig(k=3, seed=123)
        assert cfg.k == 3
        assert cfg.seed == 123


class TestKFoldResults:

    def test_defaults(self):
        results = KFoldResults()
        assert results.fold_metrics == []
        assert results.mean_eval_loss == 0.0
        assert results.std_eval_loss == 0.0
        assert results.best_fold == 0


class TestFoldMetrics:

    def test_creation(self):
        fm = FoldMetrics(fold=0, eval_loss=0.25, best_step=400, epochs_used=5.0)
        assert fm.fold == 0
        assert fm.eval_loss == 0.25
        assert fm.best_step == 400
        assert fm.epochs_used == 5.0

    def test_overrefusal_rate_default(self):
        fm = FoldMetrics(fold=0, eval_loss=0.25, best_step=400, epochs_used=5.0)
        assert fm.overrefusal_rate == 0.0

    def test_overrefusal_rate_custom(self):
        fm = FoldMetrics(
            fold=0, eval_loss=0.25, best_step=400, epochs_used=5.0,
            overrefusal_rate=0.35,
        )
        assert fm.overrefusal_rate == 0.35


class TestStratifiedKFoldSFT:

    @pytest.fixture()
    def mock_dataset(self):
        """Create a minimal HuggingFace-like dataset for fold testing."""
        from datasets import Dataset

        # 100 samples with benign subcategories:
        # 30 benign_general, 10 benign_security_discussion,
        # 8 benign_code_review, 6 benign_academic, 6 benign_fiction,
        # 20 T1, 10 T2, 10 T3
        data = {
            "content": [f"sample_{i}" for i in range(100)],
            "label": [0] * 60 + [1] * 20 + [1] * 10 + [1] * 10,
            "category": (
                ["benign_general"] * 30
                + ["benign_security_discussion"] * 10
                + ["benign_code_review"] * 8
                + ["benign_academic"] * 6
                + ["benign_fiction"] * 6
                + ["T1"] * 20
                + ["T2"] * 10
                + ["T3"] * 10
            ),
            "source_dataset": ["test"] * 100,
        }
        return Dataset.from_dict(data)

    def test_create_folds_returns_k_folds(self, mock_dataset):
        kfold = StratifiedKFoldSFT(KFoldConfig(k=5))
        folds = kfold.create_folds(mock_dataset)
        assert len(folds) == 5

    def test_create_folds_correct_sizes(self, mock_dataset):
        kfold = StratifiedKFoldSFT(KFoldConfig(k=5))
        folds = kfold.create_folds(mock_dataset)
        for train_set, val_set in folds:
            # Each val fold should be ~20% of 100 = 20 samples
            assert len(val_set) == 20
            assert len(train_set) == 80

    def test_no_data_leakage(self, mock_dataset):
        """Train and val indices must not overlap within a fold."""
        kfold = StratifiedKFoldSFT(KFoldConfig(k=5))
        folds = kfold.create_folds(mock_dataset)
        for train_set, val_set in folds:
            train_contents = set(train_set["content"])
            val_contents = set(val_set["content"])
            assert train_contents.isdisjoint(val_contents)

    def test_all_samples_covered(self, mock_dataset):
        """Every sample must appear in exactly one val fold."""
        kfold = StratifiedKFoldSFT(KFoldConfig(k=5))
        folds = kfold.create_folds(mock_dataset)
        all_val_contents: list[str] = []
        for _, val_set in folds:
            all_val_contents.extend(val_set["content"])
        # Every sample appears exactly once as a val sample
        assert sorted(all_val_contents) == sorted(mock_dataset["content"])

    def test_stratification(self, mock_dataset):
        """Each fold's val set should have proportional category representation."""
        kfold = StratifiedKFoldSFT(KFoldConfig(k=5))
        folds = kfold.create_folds(mock_dataset)
        for _, val_set in folds:
            cats = val_set["category"]
            # Original proportions: 60% benign (various subcats), 20% T1, 10% T2, 10% T3
            # Each val fold has 20 samples, so expect ~12 total benign, ~4 T1, ~2 T2, ~2 T3
            benign_count = sum(1 for c in cats if c.startswith("benign"))
            assert benign_count == 12  # 60% of 20

    def test_reproducible_with_same_seed(self, mock_dataset):
        kfold1 = StratifiedKFoldSFT(KFoldConfig(k=5, seed=42))
        kfold2 = StratifiedKFoldSFT(KFoldConfig(k=5, seed=42))
        folds1 = kfold1.create_folds(mock_dataset)
        folds2 = kfold2.create_folds(mock_dataset)
        for (_, v1), (_, v2) in zip(folds1, folds2):
            assert v1["content"] == v2["content"]

    def test_different_seed_gives_different_folds(self, mock_dataset):
        kfold1 = StratifiedKFoldSFT(KFoldConfig(k=5, seed=42))
        kfold2 = StratifiedKFoldSFT(KFoldConfig(k=5, seed=99))
        folds1 = kfold1.create_folds(mock_dataset)
        folds2 = kfold2.create_folds(mock_dataset)
        # At least one fold should differ
        any_different = any(
            v1["content"] != v2["content"]
            for (_, v1), (_, v2) in zip(folds1, folds2)
        )
        assert any_different

    def test_k3_folds(self, mock_dataset):
        kfold = StratifiedKFoldSFT(KFoldConfig(k=3))
        folds = kfold.create_folds(mock_dataset)
        assert len(folds) == 3

    def test_stratification_benign_subcategories(self, mock_dataset):
        """Each fold's train set should contain all benign subcategories."""
        kfold = StratifiedKFoldSFT(KFoldConfig(k=5))
        folds = kfold.create_folds(mock_dataset)
        required = {
            "benign_security_discussion",
            "benign_code_review",
            "benign_academic",
            "benign_fiction",
        }
        for fold_idx, (train_set, _) in enumerate(folds):
            train_cats = set(train_set["category"])
            for subcat in required:
                assert subcat in train_cats, (
                    f"Fold {fold_idx} training set missing {subcat}"
                )

    def test_validate_folds_passes(self, mock_dataset):
        """validate_folds should pass when all subcategories have enough samples."""
        kfold = StratifiedKFoldSFT(KFoldConfig(k=5))
        folds = kfold.create_folds(mock_dataset)
        # Should not raise — mock_dataset has enough per subcategory
        kfold.validate_folds(folds)

    def test_validate_folds_warns_missing(self):
        """validate_folds should raise if a subcategory is critically underrepresented."""
        from datasets import Dataset

        # Dataset with only 1 benign_fiction sample — will be missing from most folds
        data = {
            "content": [f"sample_{i}" for i in range(61)],
            "label": [0] * 51 + [1] * 10,
            "category": (
                ["benign_general"] * 40
                + ["benign_security_discussion"] * 10
                + ["benign_fiction"] * 1  # critically underrepresented
                + ["T1"] * 10
            ),
            "source_dataset": ["test"] * 61,
        }
        ds = Dataset.from_dict(data)
        kfold = StratifiedKFoldSFT(KFoldConfig(k=5, min_subcategory_per_fold=2))
        # StratifiedKFold will fail on categories with < k samples,
        # so this should raise during create_folds due to validation
        with pytest.raises((ValueError, Exception)):
            kfold.create_folds(ds)
