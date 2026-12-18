"""Helpers of the E1–E5 consensus follow-ups."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.lph_consensus_followups import holm, node_boot_index, partial_rank_corr, shrunk


class ConsensusFollowupTests(unittest.TestCase):
    def test_shrunk_splits_weight_over_all_communities(self) -> None:
        # One community with 2 raters (mean residual 1.0) out of 2 communities, k = 2.
        parts = [(2, 0.0, 2.0, 10)]
        self.assertAlmostEqual(shrunk(parts, 2, 20, 2.0), 0.25)
        self.assertAlmostEqual(shrunk(parts, 2, 20, 2.0, by_size=True), 0.25)

    def test_node_bootstrap_weights_edges_by_endpoint_counts(self) -> None:
        ia, ib = np.array([0, 1]), np.array([1, 2])
        idx = node_boot_index(ia, ib, 3, np.random.default_rng(0))
        self.assertTrue(set(idx.tolist()) <= {0, 1})

    def test_holm_is_monotone_and_capped(self) -> None:
        adjusted = holm([0.01, 0.04, 0.5])
        np.testing.assert_allclose(adjusted, [0.03, 0.08, 0.5])

    def test_partial_corr_removes_shared_driver(self) -> None:
        rng = np.random.default_rng(1)
        z = rng.normal(size=500)
        x = z + 0.1 * rng.normal(size=500)
        y = z + 0.1 * rng.normal(size=500)
        self.assertLess(abs(partial_rank_corr(x, y, [z])), 0.2)


if __name__ == "__main__":
    unittest.main()
