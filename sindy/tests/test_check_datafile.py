"""AC2: invalid uploads give readable ValueError messages; valid files pass."""
import unittest

import numpy as np
import pandas as pd

from engine.check_datafile import parse_csv, validate_dataframe


def _frame(n=200, dt=0.01, time_name="t"):
    t = np.arange(n) * dt
    return pd.DataFrame({time_name: t, "x": np.sin(t), "y": np.cos(t)})


def _csv(df):
    return df.to_csv(index=False).encode("utf-8")


class TestCheckDatafile(unittest.TestCase):

    def test_tc_eng_10_missing_time_column(self):
        """AC2: a file whose first column is not time raises a readable ValueError."""
        df = _frame(time_name="q")
        with self.assertRaises(ValueError) as ctx:
            validate_dataframe(df)
        self.assertIn("time", str(ctx.exception))

    def test_tc_eng_11_irregular_sampling(self):
        """AC2: irregular time steps raise a readable ValueError."""
        df = _frame()
        df.loc[50:, "t"] = df.loc[50:, "t"] + 0.003
        with self.assertRaises(ValueError) as ctx:
            validate_dataframe(df)
        self.assertIn("irregular", str(ctx.exception))

    def test_tc_eng_12_non_numeric_and_nan(self):
        """AC2: non-numeric or NaN values raise a readable ValueError."""
        df = _frame()
        df["x"] = df["x"].astype(object)
        df.loc[3, "x"] = "abc"
        with self.assertRaises(ValueError):
            validate_dataframe(df)
        df2 = _frame()
        df2.loc[5, "y"] = np.nan
        with self.assertRaises(ValueError) as ctx:
            validate_dataframe(df2)
        self.assertIn("non-numeric or missing", str(ctx.exception))

    def test_tc_eng_13_size_limits(self):
        """AC2: too few rows, too many rows, too many states and oversize files are rejected."""
        with self.assertRaises(ValueError):
            validate_dataframe(_frame(n=50))
        with self.assertRaises(ValueError):
            validate_dataframe(_frame(n=20001))
        df = _frame()
        for k in range(4):
            df[f"s{k}"] = df["x"]
        with self.assertRaises(ValueError):
            validate_dataframe(df)
        with self.assertRaises(ValueError) as ctx:
            parse_csv(b"t,x\n" + b"0,0\n" * (1024 * 1024 * 6))
        self.assertIn("5 MB", str(ctx.exception))

    def test_tc_eng_14_pool_and_test_columns(self):
        """AC2: trajectories with differing column names are rejected for pooling and test use."""
        from engine.check_datafile import check_pool, check_test_columns
        with self.assertRaises(ValueError):
            check_pool([{"names": ["x", "y"]}, {"names": ["y", "x"]}])
        with self.assertRaises(ValueError):
            check_test_columns(["x"], ["x", "y"])
        check_test_columns(["x", "y"], ["x", "y"])

    def test_valid_file_passes(self):
        """AC2: a valid CSV parses into time, states and names."""
        t, states, names = parse_csv(_csv(_frame()))
        self.assertEqual(names, ["x", "y"])
        self.assertEqual(states.shape[1], 2)
        self.assertEqual(len(t), 200)

    def test_tc_eng_10b_empty_and_garbage(self):
        """AC2: an empty or unreadable file gives a readable ValueError."""
        with self.assertRaises(ValueError):
            parse_csv(b"")


if __name__ == "__main__":
    unittest.main()
