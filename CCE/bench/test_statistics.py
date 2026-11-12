import unittest

from statistics import elo_from_score, paired_bootstrap_elo


class EloStatisticsTests(unittest.TestCase):
    def test_equal_score_is_zero_elo(self):
        self.assertAlmostEqual(elo_from_score(0.5), 0.0)

    def test_score_direction(self):
        self.assertGreater(elo_from_score(0.6), 0.0)
        self.assertLess(elo_from_score(0.4), 0.0)

    def test_balanced_pairs_have_zero_estimate(self):
        estimate, low, high = paired_bootstrap_elo([1.0] * 20, samples=1000)
        self.assertAlmostEqual(estimate, 0.0)
        self.assertAlmostEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.0)

    def test_bootstrap_is_reproducible(self):
        first = paired_bootstrap_elo([2.0, 1.0, 0.0, 1.5] * 5, samples=1000, seed=7)
        second = paired_bootstrap_elo([2.0, 1.0, 0.0, 1.5] * 5, samples=1000, seed=7)
        self.assertEqual(first, second)

    def test_invalid_pair_score_rejected(self):
        with self.assertRaises(ValueError):
            paired_bootstrap_elo([2.1])

    def test_empty_data_rejected(self):
        with self.assertRaises(ValueError):
            paired_bootstrap_elo([])


if __name__ == "__main__":
    unittest.main()
