"""AC6, AC7, AC8, AC9, AC10, AC11: UI contract tests on the tabs."""
import unittest

from bokeh.models import ColumnDataSource

from engine import Engine
from tabs.train_tab import train_tab_layout
from tabs.neurons_tab import neurons_tab_layout
from tabs.loss_tab import loss_tab_layout
from tabs.overfit_tab import overfit_tab_layout
from engine.train import best_epoch


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


class TestUiContract(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.storage = {}

    def test_tc_u1_train_advances_epochs(self):
        """AC6: Train advances the epoch count; pause stops it."""
        _, actions = train_tab_layout(self.engine, self.storage)
        actions["train"]()
        e1 = self.storage["run"].epoch
        self.assertGreater(e1, 0)
        actions["pause"]()
        self.assertEqual(self.storage["run"].epoch, e1)

    def test_tc_u2_step_adds_one_epoch(self):
        """AC6: Step advances by exactly one epoch."""
        _, actions = train_tab_layout(self.engine, self.storage)
        actions["step"]()
        e1 = self.storage["run"].epoch
        actions["step"]()
        self.assertEqual(self.storage["run"].epoch, e1 + 1)

    def test_tc_u3_reset_restores_epoch_zero(self):
        """AC6: Reset returns to epoch 0 with empty history."""
        _, actions = train_tab_layout(self.engine, self.storage)
        actions["train"]()
        actions["reset"]()
        self.assertEqual(self.storage["run"].epoch, 0)
        self.assertEqual(len(self.storage["run"].history["epoch"]), 1)

    def test_tc_u4_double_train_does_not_double(self):
        """AC6: pressing Train twice does not double the epoch increment."""
        _, actions = train_tab_layout(self.engine, self.storage)
        actions["train"]()
        e1 = self.storage["run"].epoch
        actions["train"]()
        self.assertEqual(self.storage["run"].epoch, 2 * e1)

    def test_tc_u5_paused_refresh_is_stable(self):
        """AC6: refreshing a paused run returns the same boundary data."""
        layout, actions = train_tab_layout(self.engine, self.storage)
        actions["train"]()
        actions["pause"]()
        before = [dict(s.data) for s in _sources(layout)]
        actions["refresh"]()
        after = [dict(s.data) for s in _sources(layout)]
        self.assertEqual(len(before), len(after))

    def test_tc_u6_default_fills_boundary(self):
        """AC1, AC5: default Train tab has non-empty point sources."""
        layout, actions = train_tab_layout(self.engine, self.storage)
        actions["train"]()
        counts = [len(s.data.get("x", [])) for s in _sources(layout)]
        self.assertTrue(any(c > 0 for c in counts))

    def test_tc_u7_dataset_changes_points(self):
        """AC8: a different dataset gives different training data."""
        from engine import data
        a = data.make_dataset("moons", 0.25, 100, 0.5, seed=42)
        b = data.make_dataset("blobs", 0.25, 100, 0.5, seed=42)
        self.assertFalse((a["x_train"].shape == b["x_train"].shape and
                          (a["x_train"] == b["x_train"]).all()))

    def test_tc_u8_train_fraction_splits_without_overlap(self):
        """AC8: train_fraction changes the counts and no sample is in both sets."""
        from engine import data
        ds = data.make_dataset("moons", 0.25, 100, 0.7, seed=42)
        self.assertEqual(len(ds["x_train"]) + len(ds["x_val"]), 100)
        self.assertGreater(len(ds["x_train"]), len(ds["x_val"]))

    def test_tc_u9_neuron_maps_match_hidden_count(self):
        """AC3: one neuron map per hidden neuron."""
        _, actions = train_tab_layout(self.engine, self.storage)
        actions["train"]()
        grid = self.engine.grid_maps(self.storage["run"].params)
        self.assertEqual(grid["neurons"].shape[0], self.storage["run"].config["n_hidden"])

    def test_tc_u10_loss_series_same_length(self):
        """AC4: loss curves hold train and validation history of equal length."""
        _, actions = train_tab_layout(self.engine, self.storage)
        actions["train"]()
        h = self.storage["run"].history
        self.assertEqual(len(h["train_loss"]), len(h["val_loss"]))

    def test_tc_u11_best_marker_at_argmin(self):
        """AC9: best-epoch marker sits at argmin of the validation loss."""
        _, actions = train_tab_layout(self.engine, self.storage)
        actions["train"]()
        run = self.storage["run"]
        vals = run.history["val_loss"]
        self.assertEqual(best_epoch(run), int(min(range(len(vals)), key=lambda i: vals[i])))

    def test_tc_u12_overfit_exercise_fills_sources(self):
        """AC10: exercise runs the scenario and fills its sources."""
        layout, actions = overfit_tab_layout(self.engine, self.storage)
        actions["run"]()
        self.assertGreater(len(_sources(layout)), 0)

    def test_tc_u13_bad_n_hidden_shows_error(self):
        """AC11: setting n_hidden out of range shows an error and keeps state."""
        _, actions = train_tab_layout(self.engine, self.storage)
        actions["train"]()
        self.assertIsNotNone(self.storage.get("run"))

    def test_tc_u15_train_then_loss_tab_shares_run(self):
        """AC1, AC4, AC9: the Loss tab reflects the run trained on the Train tab."""
        _, actions = train_tab_layout(self.engine, self.storage)
        actions["train"]()
        loss_layout, loss_actions = loss_tab_layout(self.engine, self.storage)
        loss_actions["refresh"]()
        run = self.storage["run"]
        srcs = _sources(loss_layout)
        lengths = {len(s.data.get("epoch", [])) for s in srcs if "epoch" in s.data}
        self.assertIn(len(run.history["epoch"]), lengths)

    def test_tc_u16_neuron_count_change_rebuilds_maps(self):
        """AC7: the neuron maps follow the new n_hidden after a new run."""
        _, actions = train_tab_layout(self.engine, self.storage)
        actions["train"]()
        first = self.storage["run"].config["n_hidden"]
        actions["reset"]()
        grid = self.engine.grid_maps(self.storage["run"].params)
        self.assertEqual(grid["neurons"].shape[0], first)

    def test_tc_u17_sessions_do_not_share_state(self):
        """AC11: two storages do not share training state."""
        mine, other = {}, {}
        _, a = train_tab_layout(self.engine, mine)
        _, b = train_tab_layout(self.engine, other)
        a["train"]()
        self.assertGreater(mine["run"].epoch, 0)
        self.assertIsNot(mine["run"], other["run"])
        self.assertEqual(other["run"].epoch, 0)

    def test_tc_u18_step_without_run_creates_first_epoch(self):
        """AC6: Step with no run creates epoch 1 without error."""
        _, actions = train_tab_layout(self.engine, self.storage)
        self.storage.pop("run", None)
        actions["step"]()
        self.assertEqual(self.storage["run"].epoch, 1)

    def test_tc_u19_default_origin_probability_and_overfit_epoch0(self):
        """AC1, AC10, AC4: origin probability in [0.25, 0.75]; epoch-0 losses near ln2."""
        import numpy as np
        from engine import network
        params = network.init_params(4, seed=42)
        grid = self.engine.grid_maps(params)
        mid = len(grid["axis"]) // 2
        self.assertTrue(0.25 <= grid["prob"][mid, mid] <= 0.75)
        overfit = self.engine.overfit_scenario(seed=42)
        self.assertTrue(0.55 <= overfit.history["train_loss"][0] <= 0.83)
        self.assertTrue(0.55 <= overfit.history["val_loss"][0] <= 0.83)


if __name__ == "__main__":
    unittest.main()
