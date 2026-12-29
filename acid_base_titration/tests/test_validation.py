"""AC9: validation returns readable messages and never raises."""
import unittest

from engine import check_datafile


class TestValidation(unittest.TestCase):
    def _base(self, **over):
        p = {"analyte_kind": "acid", "acid_type": "weak", "pka": 4.75,
             "analyte_conc": 0.1, "titrant_conc": 0.1, "analyte_volume_ml": 25.0}
        p.update(over)
        return p

    def test_tc_val_negative_concentration(self):
        """AC9: negative concentration gives a message, no exception."""
        msgs = check_datafile.validate_params(self._base(analyte_conc=-0.1))
        self.assertTrue(msgs)
        self.assertIsInstance(msgs[0], str)

    def test_tc_val_zero_volume(self):
        """AC9: zero analyte volume gives a message."""
        self.assertTrue(check_datafile.validate_params(self._base(analyte_volume_ml=0)))

    def test_tc_val_pka_out_of_range(self):
        """AC9: pKa out of range gives a message."""
        self.assertTrue(check_datafile.validate_params(self._base(pka=20)))

    def test_tc_val_non_monotonic_and_short(self):
        """AC9: non-monotonic volume or fewer than 20 rows gives a message."""
        import pandas as pd
        df = pd.DataFrame({"volume_titrant_mL": [0, 2, 1], "pH": [3, 4, 5]})
        self.assertTrue(check_datafile.validate_volume_series(df["volume_titrant_mL"], df["pH"]))

    def test_tc_val_valid_is_empty(self):
        """AC9: valid parameters give an empty message list."""
        self.assertEqual(check_datafile.validate_params(self._base()), [])


if __name__ == "__main__":
    unittest.main()
