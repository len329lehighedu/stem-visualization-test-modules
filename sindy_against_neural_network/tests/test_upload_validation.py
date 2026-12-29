"""AC3 and AC4: malformed uploads return a message and never raise."""
import unittest

import numpy as np

from engine.check_datafile import validate_upload


def _good_csv(n=200):
    t = np.arange(n) * 0.1
    lines = ["t,x1,x2"] + ["%g,%g,%g" % (ti, np.sin(ti), np.cos(ti)) for ti in t]
    return ("\n".join(lines) + "\n").encode()


class TestUploadValidation(unittest.TestCase):
    def _assert_message(self, raw):
        df, msg = validate_upload(raw)
        self.assertIsNone(df)
        self.assertIsInstance(msg, str)
        self.assertTrue(len(msg) > 0)

    def test_ac3_missing_t_column(self):
        raw = _good_csv().decode().replace("t,x1,x2", "time,x1,x2").encode()
        df, msg = validate_upload(raw)
        self.assertIsNone(df)
        self.assertIn("'t'", msg)

    def test_ac4_empty_file(self):
        self._assert_message(b"")

    def test_ac4_single_column(self):
        lines = ["t"] + ["%g" % (i * 0.1) for i in range(200)]
        self._assert_message("\n".join(lines).encode())

    def test_ac4_ragged_rows(self):
        text = "t,x1,x2\n0,1,2\n0.1,1\n0.2,1,2\n"
        self._assert_message(text.encode())

    def test_ac4_non_numeric(self):
        text = _good_csv().decode().replace("0.5,", "abc,", 1)
        self._assert_message(text.encode())

    def test_ac4_nan_value(self):
        text = _good_csv().decode().replace("0.5,", "nan,", 1)
        self._assert_message(text.encode())

    def test_ac4_non_monotone_t(self):
        rows = ["t,x1"] + ["%g,%g" % (i * 0.1, i) for i in range(150)]
        rows[50], rows[51] = rows[51], rows[50]
        self._assert_message(("\n".join(rows) + "\n").encode())

    def test_ac4_non_uniform_t(self):
        ts = list(np.arange(150) * 0.1)
        ts[80] += 0.05
        rows = ["t,x1"] + ["%g,%g" % (ti, i) for i, ti in enumerate(ts)]
        self._assert_message(("\n".join(rows) + "\n").encode())

    def test_ac4_too_few_rows(self):
        self._assert_message(_good_csv(n=20))

    def test_good_file_accepted(self):
        df, msg = validate_upload(_good_csv())
        self.assertIsNone(msg)
        self.assertEqual(list(df.columns), ["t", "x1", "x2"])


if __name__ == "__main__":
    unittest.main()
