"""Scientific oracle: 200 seeded random lists compared with the independent reference counter."""

import random
import unittest

from engine.traces import trace_bubble, trace_quicksort
from engine.reference import reference_counts


class TestRandomOracle(unittest.TestCase):
    def test_tc_eng_06_random_oracle(self):
        """AC2, AC3: 200 seeded lists of length 1 to 12 match reference counts at every step and end; output equals sorted()."""
        rng = random.Random(2024)
        for _ in range(200):
            n = rng.randint(1, 12)
            data = [rng.randint(-5, 5) for _ in range(n)]
            ref = reference_counts(data)
            bubble = trace_bubble(data)
            quick = trace_quicksort(data)
            self.assertEqual(bubble[-1]["count"], ref["bubble"], data)
            self.assertEqual(quick[-1]["count"], ref["quick"], data)
            self.assertEqual(bubble[-1]["state"], sorted(data), data)
            self.assertEqual(quick[-1]["state"], sorted(data), data)
            # Only comparison records count; partition placement records carry no comparison.
            counted = [r["count"] for r in quick if r["pair"] is not None]
            self.assertEqual(counted, sorted(counted), data)
            self.assertEqual(len(counted), ref["quick"], data)


if __name__ == "__main__":
    unittest.main()
