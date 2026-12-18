"""Guards for LPH insertion paths, budget parity and seed/holdout split."""

from __future__ import annotations

import unittest

import networkx as nx
import numpy as np
import pandas as pd

from scripts.lph_insertion.data import seed_and_holdout
from scripts.lph_insertion.insert import METHODS, NetworkView, select_neighbors
from scripts.lph_insertion.leave_out import artefact_state
from scripts.lph_insertion.paths import InsertionPaths


class InsertionPathTests(unittest.TestCase):
    def test_leave_out_root_is_not_pipeline_networks(self) -> None:
        paths = InsertionPaths("movielens")
        paths.assert_not_overwriting_pipeline()
        self.assertIn("lph_insertion", str(paths.leave_out))
        self.assertNotEqual(paths.leave_out.resolve(), paths.dp.NETWORKS.resolve())
        self.assertFalse(str(paths.leave_out.resolve()).startswith(str(paths.dp.NETWORKS.resolve())))

    def test_artefact_state_distinguishes_partial_leave_out(self) -> None:
        import tempfile
        from pathlib import Path

        paths = InsertionPaths("movielens")
        with tempfile.TemporaryDirectory() as tmp:
            paths.leave_out = Path(tmp)
            self.assertEqual(artefact_state(paths, 9), "needs_netinf")
            udir = paths.user_dir(9)
            udir.mkdir(parents=True)
            paths.network_file(9).write_text("x", encoding="utf-8")
            self.assertEqual(artefact_state(paths, 9), "needs_communities")
            paths.communities_file(9).write_text("UserId\n", encoding="utf-8")
            (udir / "meta.json").write_text("{}", encoding="utf-8")
            self.assertEqual(artefact_state(paths, 9), "ready")


class SeedHoldoutTests(unittest.TestCase):
    def test_seed_ratings_are_earliest_and_disjoint_from_holdout(self) -> None:
        train = pd.DataFrame(
            {
                "UserId": [7, 7, 7, 7],
                "ItemId": [1, 2, 3, 4],
                "Rating": [5.0, 4.0, 3.0, 2.0],
                "timestamp": [10, 20, 30, 40],
            }
        )
        test = pd.DataFrame(
            {"UserId": [7, 7], "ItemId": [5, 6], "Rating": [1.0, 1.0], "timestamp": [50, 60]}
        )
        seed, holdout = seed_and_holdout(train, test, 7, 2)
        self.assertEqual(seed, {1: 5.0, 2: 4.0})
        hold_items = {i for i, _ in holdout}
        self.assertEqual(hold_items, {3, 4, 5, 6})
        self.assertTrue(set(seed).isdisjoint(hold_items))


class BudgetParityTests(unittest.TestCase):
    def test_all_methods_respect_the_same_budget(self) -> None:
        g = nx.Graph()
        g.add_edges_from([(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)])
        membership = {0: {0}, 1: {0}, 2: {0, 1}, 3: {1}, 4: {1}}
        members = {0: [0, 1, 2], 1: [2, 3, 4]}
        hv = {i: float(i) for i in range(5)}
        view = NetworkView(
            directed=g.to_directed(),
            undirected=g,
            membership=membership,
            hv=hv,
            members=members,
            budget=2,
            hv_median=2.0,
        )
        ratings = {
            i: {10: 4.0, 11: 3.0, 12: 5.0} for i in range(5)
        }
        seed = {10: 4.0, 11: 2.0}
        rng = np.random.default_rng(0)
        for method in METHODS:
            chosen = select_neighbors(
                method, user=9, seed=seed, ratings=ratings, view=view, rng=rng
            )
            if method == "none":
                self.assertEqual(chosen, [])
            else:
                self.assertLessEqual(len(chosen), view.budget)
                self.assertNotIn(9, chosen)


if __name__ == "__main__":
    unittest.main()
