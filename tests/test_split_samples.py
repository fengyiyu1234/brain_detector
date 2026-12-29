import unittest

import pandas as pd

from src.training.split_samples import VAL_SAMPLES, split_table


class SplitTest(unittest.TestCase):
    def test_split(self):
        manifest = pd.DataFrame([
            ("337500_349900_282260_RFP.png", "training", "own"),
            ("328100_353000_286160_RFP.png", "val", "own"),
            ("new04_360200_366600_GFP_z36.png", "training", "new_MADMdata_04"),
            ("old_RG0_r0001_0.png", "training", "old_RG0_auto"),
            ("hardmine01_k0004_0.png", "training", "hardmine01_edited"),
            ("hardmine02_k0004_0.png", "training", "hardmine02_edited"),
        ], columns=["file", "split", "source"])
        hard = {("hardmine01", "k0004"): ("TSC_FF11", "1_1"), ("hardmine02", "k0004"): ("TSC_FW8", "2_2")}
        t = split_table(manifest, hard)
        self.assertEqual(list(t["split"]), ["val", "train", "train", "train", "val", "train"])
        self.assertEqual(list(t["folder"]), list(manifest["split"]))
        self.assertFalse(set(t[t["split"] == "val"]["sample"]) - set(VAL_SAMPLES))

    def test_unknown_origin_fails(self):
        with self.assertRaises(KeyError):
            split_table(pd.DataFrame([("111111_222222_1.png", "training", "own")],
                                     columns=["file", "split", "source"]), {})


if __name__ == "__main__":
    unittest.main()
