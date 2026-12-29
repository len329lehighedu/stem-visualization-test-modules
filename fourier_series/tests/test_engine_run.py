"""Engine run outputs and session isolation."""
import unittest

import numpy as np

from engine.model import Engine


class TestEngineRun(unittest.TestCase):
    """AC2, AC4, AC6: compute_run returns finite outputs; sessions are isolated."""

    def test_tc_eng_12_compute_run_outputs_finite(self):
        """AC2,AC4,AC6: all arrays finite for each wave at N=1 and N=1000."""
        engine = Engine()
        for wave in ("square", "triangular", "sawtooth"):
            for n in (1, 1000):
                run = engine.compute_run(wave, n, n, 0.5)
                for key in ("x", "target", "approx", "approx_compare", "error", "amplitude"):
                    self.assertTrue(np.all(np.isfinite(run[key])), f"{wave} {n} {key}")
                self.assertTrue(np.isfinite(run["mse"]))

    def test_tc_eng_14_session_storage_isolation(self):
        """AC11: two engine instances do not share cached results."""
        a = Engine()
        b = Engine()
        a.compute_run("square", 10, 10, 0.5)
        self.assertEqual(len(b._cache), 0)


if __name__ == "__main__":
    unittest.main()
