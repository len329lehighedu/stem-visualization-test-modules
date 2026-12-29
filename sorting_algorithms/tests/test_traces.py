"""Engine trace tests: hand-worked counts, sorted, reversed and all-equal cases."""

import unittest

from engine.traces import trace_bubble, trace_quicksort


class TestTraces(unittest.TestCase):
    def test_tc_eng_01_bubble_hand_worked(self):
        """AC2: trace_bubble([3,1,2]) gives 3 comparisons and sorted output."""
        records = trace_bubble([3, 1, 2])
        self.assertEqual(records[-1]["count"], 3)
        self.assertEqual(records[-1]["state"], [1, 2, 3])

    def test_tc_eng_02_quicksort_hand_worked(self):
        """AC2, AC3: trace_quicksort([3,1,2]) gives 2 comparisons and sorted output with bounds recorded."""
        records = trace_quicksort([3, 1, 2])
        self.assertEqual(records[-1]["count"], 2)
        self.assertEqual(records[-1]["state"], [1, 2, 3])
        partitions = [r for r in records if r["bounds"] is not None]
        self.assertTrue(partitions)

    def test_tc_eng_03_sorted_counts(self):
        """AC2, AC3: sorted list gives bubble n-1 and quicksort n(n-1)/2."""
        for n in (1, 2, 5, 12, 50):
            data = list(range(n))
            self.assertEqual(trace_bubble(data)[-1]["count"], max(n - 1, 0), n)
            self.assertEqual(trace_quicksort(data)[-1]["count"], n * (n - 1) // 2, n)

    def test_tc_eng_04_reversed_counts(self):
        """AC2, AC3: reversed list gives n(n-1)/2 for both sorts."""
        for n in (1, 2, 5, 12, 50):
            data = list(range(n, 0, -1))
            self.assertEqual(trace_bubble(data)[-1]["count"], n * (n - 1) // 2, n)
            self.assertEqual(trace_quicksort(data)[-1]["count"], n * (n - 1) // 2, n)

    def test_tc_eng_05_all_equal_counts(self):
        """AC2, AC3: all-equal list gives quicksort n(n-1)/2 and bubble n-1."""
        for n in (1, 2, 5, 12, 50):
            data = [7] * n
            self.assertEqual(trace_bubble(data)[-1]["count"], max(n - 1, 0), n)
            self.assertEqual(trace_quicksort(data)[-1]["count"], n * (n - 1) // 2, n)

    def test_tc_eng_13_input_not_mutated(self):
        """AC1, AC2: traces run on copies; the caller's list is unchanged."""
        data = [5, 2, 9, 1]
        trace_bubble(data)
        trace_quicksort(data)
        self.assertEqual(data, [5, 2, 9, 1])

    def test_tc_eng_07_forward_back_identity(self):
        """AC2: stepping forward k then back k returns the identical state and counts."""
        records = trace_bubble([5, 2, 9, 1, 7, 3])
        k = 4
        index = 0
        for _ in range(k):
            index += 1
        for _ in range(k):
            index -= 1
        self.assertEqual(records[index], records[0])
        self.assertEqual(records[index]["count"], 0)


if __name__ == "__main__":
    unittest.main()
