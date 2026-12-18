"""Checks for the train-only taste-similarity comparison."""

from __future__ import annotations

import unittest

from scripts.lph_taste_similarity import (
    _cosine_on_shared,
    _difference,
    _jaccard,
    _quartile_difference,
)


class TasteSimilarityTests(unittest.TestCase):
    def test_jaccard_is_zero_for_disjoint_sets(self) -> None:
        self.assertEqual(_jaccard({1}, {2}), 0.0)
        self.assertEqual(_jaccard({1, 2}, {2, 3}), 1 / 3)

    def test_cosine_needs_two_shared_items(self) -> None:
        self.assertIsNone(_cosine_on_shared({1: 5.0}, {1: 5.0, 2: 1.0}))
        self.assertAlmostEqual(
            _cosine_on_shared({1: 1.0, 2: 0.0}, {1: 1.0, 2: 0.0}), 1.0
        )

    def test_difference_is_positive_when_high_overlap_rates_alike(self) -> None:
        import numpy as np

        difference = _difference(
            np.array([1.0, 0.8, 0.0, 0.0]),
            np.array([1.0, 0.9, 0.1, 0.2]),
        )
        self.assertGreater(difference, 0.0)

    def test_similar_lph_beats_different_lph(self) -> None:
        import numpy as np

        effect = _quartile_difference(
            np.array([0.0, 0.1, 2.0, 3.0]),
            np.array([0.8, 0.7, 0.1, 0.0]),
            low_cut=0.1,
            high_cut=2.0,
        )
        self.assertGreater(effect, 0.0)


if __name__ == "__main__":
    unittest.main()
