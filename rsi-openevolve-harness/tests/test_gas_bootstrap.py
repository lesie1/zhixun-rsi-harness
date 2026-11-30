import unittest

import numpy as np

from harness.gate import gas_bootstrap_probabilities, probability_better


class GasBootstrapTest(unittest.TestCase):
    def check_equivalence(self, truth, pool, seed):
        expected = {}
        for name, pred in pool.items():
            if name != "parent":
                expected[name] = probability_better("classification", "macro_f1", truth, pred, pool["parent"],
                                                    6, resamples=39, seed=seed)
        actual = gas_bootstrap_probabilities(truth, pool, 39, seed)
        self.assertEqual(expected, actual)
        for probability in actual.values():
            self.assertIs(type(probability), float)

    def test_missing_classes_ties_and_seed_equivalence(self):
        generator = np.random.default_rng(101)
        for n in (1, 3, 16, 85):
            truth = generator.integers(0, 3, n)
            parent = generator.integers(0, 6, n)
            pool = {"parent": parent, "duplicate": parent.copy(), "truth": truth,
                    "challenger": generator.integers(0, 6, n), "always_absent": np.full(n, 5)}
            for seed in (42, 43, 73):
                with self.subTest(n=n, seed=seed):
                    self.check_equivalence(truth, pool, seed)

    def test_parent_only(self):
        row = np.array([0])
        self.assertEqual({}, gas_bootstrap_probabilities(row, {"parent": row}, 1000, 42))
