"""AC1 and AC2 engine checks: CSV round trip, validation and upload size.

AC1: re-uploading the unedited file reproduces coefficients within 1e-6.
AC2: invalid input raises a readable ValueError.
"""

import io
import unittest

import numpy as np
import pandas as pd

from engine.data import COLUMNS, builtin_houses, to_csv_text
from engine.check_datafile import check_upload_size, validate_dataframe, parse_csv_bytes
from engine.model import Engine


def _config(penalty="ridge"):
    return {"penalty_type": penalty, "log10_lambda": 0.0, "poly_degree": 1,
            "selected_features": ["sqft", "bedrooms", "bathrooms", "age_years",
                                  "lot_sqft", "dist_center_miles", "noise1",
                                  "noise2", "noise3"],
            "standardize": True, "add_duplicate": False, "test_fraction": 0.3,
            "random_seed": 0}


class TestEngineData(unittest.TestCase):

    def test_tc_eng_01_download_columns_and_round_trip_coefficients(self):
        """AC1: download has data-contract columns; re-upload gives same coefficients."""
        df = builtin_houses()
        text = to_csv_text(df)
        header = text.splitlines()[0].split(",")
        self.assertEqual(header, COLUMNS)
        engine = Engine()
        run_a = engine.fit(_config("ridge"))
        reread = pd.read_csv(io.StringIO(text))
        engine.set_data(reread)
        run_b = engine.fit(_config("ridge"))
        np.testing.assert_allclose(run_a["coef_dollars"], run_b["coef_dollars"], atol=1e-6)
        run_c = Engine().fit(_config("lasso"))
        engine2 = Engine()
        engine2.set_data(pd.read_csv(io.StringIO(to_csv_text(builtin_houses()))))
        run_d = engine2.fit(_config("lasso"))
        np.testing.assert_allclose(run_c["coef_dollars"], run_d["coef_dollars"], atol=1e-6)

    def test_tc_eng_02_csv_round_trip_is_exact(self):
        """AC1: text written with full repr precision parses back to the same values."""
        df = builtin_houses()
        back = pd.read_csv(io.StringIO(to_csv_text(df)))
        for col in COLUMNS:
            np.testing.assert_array_equal(df[col].to_numpy(), back[col].to_numpy())

    def test_tc_eng_03_validation_rejects_bad_input(self):
        """AC2: non-numeric, NaN, missing column, order, price, row counts raise ValueError."""
        good = builtin_houses()
        bad_text = good.copy()
        bad_text["price_usd"] = bad_text["price_usd"].astype(object)
        bad_text.loc[0, "price_usd"] = "abc"
        with self.assertRaises(ValueError):
            validate_dataframe(bad_text)
        nan = good.copy()
        nan.loc[1, "sqft"] = np.nan
        with self.assertRaises(ValueError):
            validate_dataframe(nan)
        inf = good.copy()
        inf.loc[1, "sqft"] = np.inf
        with self.assertRaises(ValueError):
            validate_dataframe(inf)
        missing = good.drop(columns=["noise3"])
        with self.assertRaises(ValueError):
            validate_dataframe(missing)
        reordered = good[["bedrooms"] + [c for c in COLUMNS if c != "bedrooms"]]
        with self.assertRaises(ValueError):
            validate_dataframe(reordered)
        neg = good.copy()
        neg.loc[2, "price_usd"] = -5.0
        with self.assertRaises(ValueError):
            validate_dataframe(neg)
        with self.assertRaises(ValueError):
            validate_dataframe(good.iloc[:10])
        big = pd.concat([good] * 101, ignore_index=True)
        self.assertGreater(len(big), 5000)
        with self.assertRaises(ValueError):
            validate_dataframe(big)

    def test_tc_eng_04_upload_size_limit(self):
        """AC2: uploads over 5 MB are rejected with a readable message."""
        with self.assertRaises(ValueError) as ctx:
            check_upload_size(b"x" * (5 * 1024 * 1024 + 1))
        self.assertIn("5 MB", str(ctx.exception))
        check_upload_size(b"x" * 10)

    def test_tc_eng_05_parse_bytes_reports_text_error(self):
        """AC2: a CSV with a text price returns a readable ValueError from parse."""
        bad = builtin_houses().astype({"price_usd": object})
        bad.loc[0, "price_usd"] = "abc"
        with self.assertRaises(ValueError):
            parse_csv_bytes(bad.to_csv(index=False).encode("utf-8"))


if __name__ == "__main__":
    unittest.main()
