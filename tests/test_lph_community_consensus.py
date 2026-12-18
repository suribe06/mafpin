"""Equal-weight community means, excluding the user's own train rating."""

from __future__ import annotations

import unittest

from scripts.lph_community_consensus import community_mean


class CommunityConsensusTests(unittest.TestCase):
    def test_each_community_has_the_same_weight(self) -> None:
        predicted = community_mean(
            {0, 1},
            {0: {7: (50.0, 10)}, 1: {7: (1.0, 1)}},
            7,
            None,
        )
        self.assertIsNotNone(predicted)
        self.assertAlmostEqual(predicted[0], 3.0)

    def test_own_train_rating_is_removed(self) -> None:
        predicted = community_mean(
            {0},
            {0: {7: (6.0, 2)}},
            7,
            5.0,
        )
        self.assertIsNotNone(predicted)
        self.assertAlmostEqual(predicted[0], 1.0)

    def test_missing_item_returns_none(self) -> None:
        self.assertIsNone(community_mean({0}, {0: {}}, 7, None))


if __name__ == "__main__":
    unittest.main()
