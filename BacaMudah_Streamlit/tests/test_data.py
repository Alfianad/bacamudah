import unittest
import pandas as pd

from bacamudah.data import DATA_PATH, split_dataset
from bacamudah.agent import GenerationLimitError, run_agent


class DatasetTests(unittest.TestCase):
    def test_pairs_and_balance(self):
        raw = pd.read_csv(DATA_PATH)
        assert len(raw) == 440
        self.assertEqual(raw.label.value_counts().to_dict(), {0: 220, 1: 220})
        self.assertEqual(len(raw), raw.teks.nunique())
        train, valid, test = split_dataset()
        self.assertEqual([len(x) for x in (train, valid, test)], [308, 66, 66])
        groups = [set(x.pair_id) for x in (train, valid, test)]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        for d in (train, valid, test):
            self.assertEqual(d.label.value_counts().to_dict(), {0: len(d)//2, 1: len(d)//2})
            self.assertEqual(d.domain.nunique(), 6)

    def test_split_reproducible(self):
        self.assertEqual(
            [list(x.pair_id) for x in split_dataset()],
            [list(x.pair_id) for x in split_dataset()],
        )

    def test_truncated_generation_rejected(self):
        def truncated(*args):
            raise GenerationLimitError("out of tokens")
        result = run_agent("Teks sulit.", 1, lambda _: .9, truncated, lambda _: 5)
        self.assertEqual(result["hasil"], "Teks sulit.")
        self.assertIn("batas token", result["trace"][1]["status"])
        self.assertIsNotNone(result["trace"][1]["generate_s"])
        self.assertIsNone(result["trace"][1]["score_s"])


if __name__ == "__main__":
    unittest.main()
