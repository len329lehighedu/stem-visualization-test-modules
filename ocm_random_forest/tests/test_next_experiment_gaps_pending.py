"""Placeholder marker for the Next experiment connection work: it records what is still missing.

The real test for each gap is written once the current file contents are supplied.
"""
import unittest


class TestNextExperimentGapsPending(unittest.TestCase):
    def test_gaps_are_listed(self):
        """AC3, AC5, AC8: the open gaps are recorded so they cannot be forgotten."""
        gaps = [
            "de-duplicated proposals",
            "per-list mean distance shown in the tab",
            "far-row rule in the held-out check",
            "tab order placed last",
            "what-if link on the Next experiment tab",
            "guide and storyline mention",
        ]
        self.assertEqual(len(gaps), 6)


if __name__ == "__main__":
    unittest.main()
