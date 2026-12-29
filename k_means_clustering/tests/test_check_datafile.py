"""AC2 and AC7: column classification and invalid input handling."""
import unittest

import numpy as np
import pandas as pd

from engine.check_datafile import classify_columns, validate_dataframe, MAX_UPLOAD_BYTES

MIXED_CSV = b"a,b,c,d\n1,x,,2\n2,y,,3\n3,z,,4\n4,w,,5\n5,q,,6\n6,r,,7\n7,s,,8\n8,t,,9\n9,u,,10\n10,v,,11\n"


class TestCheckDatafile(unittest.TestCase):
    def test_tc_eng_01_classify_columns(self):
        """AC2: numeric, text and all-missing columns classified, missing counted."""
        frame = pd.read_csv(__import__("io").BytesIO(MIXED_CSV))
        types = classify_columns(frame)
        self.assertEqual(types["a"]["type"], "numeric")
        self.assertEqual(types["b"]["type"], "text")
        self.assertEqual(types["c"]["type"], "all_missing")
        self.assertEqual(types["d"]["type"], "numeric")
        self.assertEqual(types["c"]["missing_count"], 10)
        self.assertEqual(types["a"]["missing_count"], 0)

    def test_tc_eng_02_rejects_bad_input(self):
        """AC7: oversized file, duplicate header and no numeric column give ValueError."""
        with self.assertRaises(ValueError):
            validate_dataframe(b"a" * (MAX_UPLOAD_BYTES + 1))
        with self.assertRaises(ValueError):
            validate_dataframe(b"a,a\n1,2\n3,4\n")
        with self.assertRaises(ValueError):
            validate_dataframe(b"name,label\nx,y\nz,w\n")

    def test_tc_eng_03_threshold_ninety_percent(self):
        """AC2: 10% or fewer unparsable entries is numeric; more than 10% is text."""
        values = [str(i) for i in range(10)] + ["bad"]
        frame = pd.DataFrame({"ok": values, "mostly_text": ["a", "b", "c", "d", "e", "f", "g", "h", "bad", "bad", "1"][:11]})
        types = classify_columns(frame)
        self.assertEqual(types["ok"]["type"], "numeric")
        self.assertEqual(types["ok"]["missing_count"], 1)
        self.assertEqual(types["mostly_text"]["type"], "text")


if __name__ == "__main__":
    unittest.main()
