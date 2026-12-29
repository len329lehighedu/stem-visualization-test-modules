"""Input validation and robustness tests (AC9)."""

import os
import tempfile
import unittest

from engine.check_input import validate_csv, validate_slider


class InputTests(unittest.TestCase):
    """Slider and CSV validation."""

    def test_tc_inp_01_slider_rejects_bad_values(self):
        """AC9: NaN, inf and out-of-range values give ok=False with a message."""
        for value in (float("nan"), float("inf"), 99.0, -1.0, "abc"):
            ok, msg = validate_slider("amplitude", value)
            self.assertFalse(ok)
            self.assertTrue(msg)
        ok, msg = validate_slider("amplitude", 1.0)
        self.assertTrue(ok)
        self.assertEqual(msg, "")

    def test_tc_inp_02_csv_rejects_bad_files(self):
        """AC9: bad CSV files raise a readable ValueError."""
        cases = {
            "header": "a,b\n" + "\n".join(f"{i},{i}" for i in range(12)),
            "short": "t,y1\n0,0\n1,1\n",
            "decreasing": "t,y1\n" + "\n".join(f"{-i},{i}" for i in range(12)),
            "nan": "t,y1\n" + "\n".join(f"{i},nan" for i in range(12)),
        }
        for label, text in cases.items():
            with self.subTest(case=label):
                with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
                    fh.write(text)
                    path = fh.name
                try:
                    with self.assertRaises(ValueError) as ctx:
                        validate_csv(path)
                    self.assertTrue(str(ctx.exception))
                finally:
                    os.remove(path)


if __name__ == "__main__":
    unittest.main()
