"""Unit tests for Task A dual-view physics-invariant drift adapter and dual gate."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from baselines.drift_adapter import FORMAT_ADAPTER, MAX_TOTAL_PARAMETERS, adapter_param_count
from baselines.model import FORMAT, Model
from harness.a_drift_adapter import (
    decide_gas_drift,
    load_arrival_rounds,
    migrate_zero_init,
    review_gas_decision,
    save_arrival_rounds,
    train_gas_drift_candidates,
)
from harness.dataio import load_dataset


DATA_A = Path(__file__).resolve().parents[4] / "data" / "cpu-baselines-20261110-v1" / "A"


class GasDriftAdapterTest(unittest.TestCase):
    def _make_synthetic_model(self, dim=128, n_classes=6):
        rng = np.random.default_rng(7)
        x = rng.normal(100.0, 20.0, (60, dim))
        y = np.arange(60) % n_classes
        paths = [f'[["key","features"],["index",{i}]]' for i in range(dim)]
        classes = [f"C{i}" for i in range(n_classes)]
        m = Model("classification", paths, classes, x, y, hidden=32, seed=42)
        m.meta["profile"] = "A"
        m.fit(x, y, 2)
        return m, x, y

    def test_zero_init_migration_is_bit_identical(self):
        m, x, _ = self._make_synthetic_model()
        base_probs = m.predict(x)
        migrated = migrate_zero_init(m, "sha256:testparent")
        mig_probs = migrated.predict(x)
        self.assertTrue(np.allclose(base_probs, mig_probs, atol=1e-15, rtol=0.0))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "checkpoint.npz"
            migrated.save(p)
            reloaded = Model.load(p)
            self.assertEqual(reloaded.meta["format"], FORMAT_ADAPTER)
            self.assertTrue(np.allclose(base_probs, reloaded.predict(x), atol=1e-15, rtol=0.0))

    def test_unmigrated_model_keeps_original_format(self):
        m, x, _ = self._make_synthetic_model()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "checkpoint.npz"
            m.save(p)
            reloaded = Model.load(p)
            self.assertEqual(reloaded.meta["format"], FORMAT)
            self.assertIsNone(reloaded.adapter)
            self.assertTrue(np.allclose(m.predict(x), reloaded.predict(x), atol=1e-15))

    def test_arrival_round_state_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            mapping = {"aaa": 1, "bbb": 3, "ccc": 7}
            save_arrival_rounds(td, mapping)
            self.assertEqual(load_arrival_rounds(td), mapping)

    def test_dual_gate_accepts_new_rows_and_blocks_forgetting(self):
        rng = np.random.default_rng(123)
        y_old = np.tile(np.arange(6), 30)  # 180 old rows
        y_new = np.tile(np.arange(6), 4)   # 24 new rows
        y = np.concatenate([y_old, y_new])
        val_new_mask = np.r_[np.zeros(len(y_old), dtype=bool), np.ones(len(y_new), dtype=bool)]
        # Parent is great on old rows (95%), weak on new rows (50%)
        parent = y.copy()
        parent[:9] = (parent[:9] + 1) % 6
        parent[len(y_old):len(y_old) + 12] = (parent[len(y_old):len(y_old) + 12] + 1) % 6
        # Good candidate fixes new rows (96%) and keeps old rows intact (95%)
        good = parent.copy()
        good[len(y_old):] = y_new
        good[len(y_old)] = (y_new[0] + 1) % 6
        # Forgetting candidate fixes new rows (100%) but ruins old rows (80%)
        forgot = y.copy()
        forgot[:36] = (forgot[:36] + 1) % 6

        choice, table, _, judged_on = decide_gas_drift(
            6, y, {"parent": parent, "good": good, "forgot": forgot}, val_new_mask, round_index=5
        )
        self.assertEqual(judged_on, "dual_gate_all_and_new_validation_rows")
        self.assertEqual(choice, "good")
        self.assertTrue(table["good"]["passes"])
        self.assertFalse(table["forgot"]["old_guard_ok"])

    def test_correct_count_floor_blocks_both_gates(self):
        y = np.tile(np.arange(6), 100)
        new = np.arange(len(y)) >= 300
        parent, candidate = y.copy(), y.copy()
        parent[::3] = (parent[::3] + 1) % 6
        candidate[::9] = (candidate[::9] + 1) % 6
        where = {"parent": parent, "candidate": candidate}
        _, table, _, _ = decide_gas_drift(6, y, where, new, 3)
        self.assertEqual(table["candidate"]["passed_gate"], "both")
        where["continue"] = y.copy()
        choice, table, _, _ = decide_gas_drift(6, y, where, new, 3)
        self.assertEqual(choice, "continue")
        self.assertEqual(table["candidate"]["passed_gate"], "none")
        self.assertFalse(table["candidate"]["correct_floor_ok"])
        self.assertEqual(table["candidate"]["correct_floor"], len(y))
        self.assertEqual(table["candidate"]["correct"], (candidate == y).sum())

    def test_review_requires_receipt_and_explicit_boolean(self):
        def host_for(text, append=True):
            host = SimpleNamespace(call_ids=["past"], max_output_tokens=400)
            def model(*args, **kwargs):
                if append:
                    host.call_ids.append("new")
                return SimpleNamespace(call_id="new", text=text)
            host.model = model
            return host
        self.assertTrue(review_gas_decision(host_for('{"agree":true,"reason":"ok"}'), {})["agree"])
        for reply in ('{"agree":"false","reason":"ok"}', '{"agree":true}', '{}', 'bad', ''):
            self.assertFalse(review_gas_decision(host_for(reply), {})["agree"])
        self.assertFalse(review_gas_decision(host_for('{"agree":false,"reason":"no"}'), {})["agree"])
        with self.assertRaises(RuntimeError):
            review_gas_decision(host_for('{"agree":true,"reason":"ok"}', False), {})
        failed = host_for('')
        failed.model = Mock(side_effect=TimeoutError())
        with self.assertRaises(RuntimeError):
            review_gas_decision(failed, {})
        failed.model.assert_called_once()

    def test_end_to_end_single_and_multi_batch_training_and_determinism(self):
        m, x1, y1 = self._make_synthetic_model(dim=128, n_classes=6)
        rng = np.random.default_rng(99)
        x2 = x1 * 0.6 + rng.normal(0, 2.0, x1.shape)
        y2 = y1.copy()
        xv = x1 * 0.7 + rng.normal(0, 2.0, x1.shape)
        yv = y1.copy()
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            p_ckpt = td / "parent.npz"
            m.save(p_ckpt)
            tr1 = {"x": x1, "y": y1}
            va1 = {"x": xv, "y": yv}

            # Round 1 (single batch) determinism check
            c1a, p1a, _, d1a = train_gas_drift_candidates(
                p_ckpt, tr1, va1, [1] * len(y1), np.zeros(len(yv), dtype=bool),
                1, td / "w1a", 1e18, has_new_train=False, has_new_val=False, seed=42
            )
            c1b, _, _, _ = train_gas_drift_candidates(
                p_ckpt, tr1, va1, [1] * len(y1), np.zeros(len(yv), dtype=bool),
                1, td / "w1b", 1e18, has_new_train=False, has_new_val=False, seed=42
            )
            self.assertEqual(d1a["regime"], "single_batch")
            self.assertIn("viewA_ridge_b75", c1a)
            self.assertEqual(
                hashlib.sha256(c1a["viewA_ridge_b75"].read_bytes()).hexdigest(),
                hashlib.sha256(c1b["viewA_ridge_b75"].read_bytes()).hexdigest(),
            )

            # Round 2 (no new data, already migrated) -> skips retraining!
            r1_ckpt = c1a["viewA_ridge_b75"]
            c2, p2, _, d2 = train_gas_drift_candidates(
                r1_ckpt, tr1, va1, [1] * len(y1), np.zeros(len(yv), dtype=bool),
                2, td / "w2", 1e18, has_new_train=False, has_new_val=False, seed=42
            )
            self.assertTrue(d2["skipped_no_new_data"])
            self.assertEqual(c2, {})

            # Round 3 (multi-batch arrival) -> dual-view hybrid candidates!
            tr3 = {"x": np.vstack([x1, x2]), "y": np.concatenate([y1, y2])}
            arr3 = [1] * len(y1) + [3] * len(y2)
            c3, p3, _, d3 = train_gas_drift_candidates(
                r1_ckpt, tr3, va1, arr3, np.zeros(len(yv), dtype=bool),
                3, td / "w3", 1e18, has_new_train=True, has_new_val=False, seed=42
            )
            self.assertEqual(d3["regime"], "multi_batch")
            self.assertIn("dual_hybrid_beq", c3)
            loaded = Model.load(c3["dual_hybrid_beq"])
            total_params = loaded.meta["parameter_count"] + adapter_param_count(loaded.adapter)
            self.assertLess(total_params, MAX_TOTAL_PARAMETERS)
            # Extreme / all-zero input safety check!
            extreme = np.vstack([np.zeros((1, 128)), np.full((1, 128), 1e8), np.full((1, 128), -1e7)])
            probs = loaded.predict(extreme)
            self.assertTrue(np.all(np.isfinite(probs)))
            self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-9))

    def test_official_public_a_round1_beats_static_decisively(self):
        if not (DATA_A / "checkpoint.npz").is_file():
            self.skipTest("Official A baseline package not found")
        parent = Model.load(DATA_A / "checkpoint.npz")
        tr = load_dataset(str(DATA_A / "public/train.jsonl"), "classification", parent.meta["classes"], parent.meta["paths"])
        va = load_dataset(str(DATA_A / "public/validation.jsonl"), "classification", parent.meta["classes"], parent.meta["paths"])
        with tempfile.TemporaryDirectory() as td:
            ckpts, pool, _, _ = train_gas_drift_candidates(
                DATA_A / "checkpoint.npz", tr, va, [1] * len(tr["y"]),
                np.zeros(len(va["y"]), dtype=bool), 1, Path(td), 1e18, seed=42
            )
            pool["parent"] = parent.predict(va["x"]).argmax(axis=1)
            choice, table, _, _ = decide_gas_drift(6, va["y"], pool, np.zeros(len(va["y"]), dtype=bool), 1)
            self.assertIn(choice, ("viewA_ridge_b50", "viewA_ridge_b75"))
            self.assertGreater(table[choice]["metrics"]["macro_f1"], 0.88)


if __name__ == "__main__":
    unittest.main(verbosity=2)
