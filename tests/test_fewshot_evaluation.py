import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


HAS_TRAINING_DEPS = all(importlib.util.find_spec(package) for package in ("torch", "sklearn"))


@unittest.skipUnless(HAS_TRAINING_DEPS, "the evaluation tests require PyTorch and scikit-learn")
class FewShotEvaluationTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory)
        task_dir = self.root / "held_out"
        task_dir.mkdir()
        pd.DataFrame({"support_idx": [2, 0]}).to_csv(task_dir / "fixed_val_support_2shots.csv")
        self.task = SimpleNamespace(
            name="held_out",
            path=self.root,
            support_x=torch.tensor([[[0.0]], [[4.0]], [[8.0]]]),
            support_y=torch.tensor([[0.0], [100.0], [8.0]]),
            query_x=torch.tensor([[[0.0]], [[1.0]], [[4.0]], [[7.0]], [[8.0]]]),
            query_y=torch.tensor([[0.0], [1.0], [4.0], [7.0], [8.0]]),
            query_idx=[19, 13, 31, 16, 20],
        )

    def test_simclr_pr_uses_fixed_support_and_preserves_every_query(self):
        from train_simclr import evaluate, write_results

        torch = self.torch

        class Encoder(torch.nn.Module):
            def encode(self, spectra):
                return spectra.flatten(1)

        args = SimpleNamespace(method="pr", k_spt=2, eval_batch_size=2, dist_temp=0.4)
        metrics, predictions = evaluate(Encoder(), [self.task], args, torch.device("cpu"), seed=0, repeat=0)
        self.assertEqual(predictions["idx"].tolist(), self.task.query_idx)
        self.assertEqual(metrics["n_query"].tolist(), [5])
        self.assertTrue(predictions["y_pred"].between(0.0, 8.0).all())
        self.assertAlmostEqual(predictions["y_pred"].iloc[2], 4.0)

        write_results(self.root, metrics, predictions)
        exported = pd.read_csv(self.root / "PR" / "predictions_test_0.csv")
        self.assertEqual(exported.columns.tolist(), ["idx", "y_true", "y_pred", "name"])
        self.assertEqual(exported["idx"].tolist(), sorted(self.task.query_idx))
        summary = pd.read_csv(self.root / "PR" / "results.csv", index_col=0)
        self.assertEqual(summary.columns.tolist(), ["mse_test", "mae_test", "rmse_test", "r2_test"])
        self.assertAlmostEqual(summary.loc["mean", "mse_test"], metrics["mse"].iloc[0])

    def test_fixed_support_is_shared_with_legacy_trainers(self):
        from benchmark_support import fixed_support_indices
        from datasets_fewshot import MixedTask as StandardTask
        from datasets_snail import MixedTask as SnailTask

        torch = self.torch
        name = "fresh_task"
        task_dir = self.root / name
        task_dir.mkdir()
        support = (self.task.support_x, self.task.support_y, [0, 1, 2])
        query = (self.task.query_x, self.task.query_y, self.task.query_idx)

        # Older output used the support budget in the query filename.
        historical_queries = task_dir / "fixed_val_query_2shots.csv"
        pd.DataFrame({"query_idx": [3, 1, 0]}).to_csv(historical_queries)
        indices = fixed_support_indices(task_dir, 2, len(self.task.support_x))
        for task_class in (StandardTask, SnailTask):
            task = task_class(support, query, name, device="cpu", path=self.root)
            samples = task.sample_fixed(2, 3)
            torch.testing.assert_close(samples["support_features"], self.task.support_x[indices])
            torch.testing.assert_close(samples["query_features"], self.task.query_x[[3, 1, 0]])
            self.assertEqual(len(task.sample_fixed(2, 2)["query_features"]), 2)

        self.assertEqual(list(task_dir.iterdir()), [historical_queries])

    def test_snail_full_query_batches_do_not_expose_query_labels(self):
        from train_snail import test_full_query

        torch = self.torch
        seen_batch_sizes = []

        class Model(torch.nn.Linear):
            def forward(self, features, labels, shots):
                episodes = features.reshape(-1, shots + 1, 1)
                seen_batch_sizes.append(len(episodes))
                expected_support = torch.tensor([8.0, 0.0]).expand(len(episodes), 2)
                torch.testing.assert_close(labels.reshape(-1, shots + 1)[:, :-1], expected_support)
                self.assert_query_labels_hidden(labels, shots)
                return episodes

            @staticmethod
            def assert_query_labels_hidden(labels, shots):
                torch.testing.assert_close(labels[shots::shots + 1], torch.zeros_like(labels[shots::shots + 1]))

        args = SimpleNamespace(shots_test=2, eval_batch_size=2, exp=self.root)
        metrics = test_full_query(args, [self.task], Model(1, 1), "predictions.csv")
        predictions = pd.read_csv(self.root / "predictions.csv")
        self.assertEqual(seen_batch_sizes, [2, 2, 1])
        self.assertEqual(predictions["idx"].tolist(), self.task.query_idx)
        np.testing.assert_array_equal(predictions["y_pred"], predictions["y_true"])
        self.assertEqual(metrics["n_query_total"].tolist(), [5])
