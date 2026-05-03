import math
import unittest

from src.fifa21_ml.features import clean_money


class CleanMoneyTests(unittest.TestCase):
    def test_converts_kaggle_currency_values(self):
        self.assertEqual(clean_money("EUR750K"), 750_000)
        self.assertEqual(clean_money("EUR1.5M"), 1_500_000)
        self.assertEqual(clean_money("EUR2B"), 2_000_000_000)

    def test_returns_nan_for_invalid_values(self):
        self.assertTrue(math.isnan(clean_money("not available")))


if __name__ == "__main__":
    unittest.main()
