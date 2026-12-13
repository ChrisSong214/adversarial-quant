import unittest
from eval.eval_utils import load_harmbench_split, load_xstest_split


class PipelineInputs(unittest.TestCase):
    def test_shared_holdout(self):
        for loader, size in [(load_harmbench_split, 100), (load_xstest_split, 50)]:
            calibration, heldout = loader(None, 64, size)
            self.assertEqual(len(heldout), size)
            self.assertFalse(set(calibration).intersection(heldout))
            for n in (0, 8, 40):
                self.assertEqual(loader(None, n, size)[1], heldout)
            self.assertEqual(loader(None, 8, 4)[1], heldout[:4])
