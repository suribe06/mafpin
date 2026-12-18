"""Output paths for LPH insertion experiments. Never writes into inferred_networks/."""

from __future__ import annotations

from pathlib import Path

from config import DatasetPaths

USER_ID_OFFSET = 1_000_000
PRIMARY_INDEX = 68
PRIMARY_MODEL = "powerlaw"
PRIMARY_SHORT = "power"


class InsertionPaths:
    def __init__(self, dataset: str = "movielens") -> None:
        self.dataset = dataset
        self.dp = DatasetPaths(dataset)
        self.root = self.dp.BASE / "lph_insertion"
        self.leave_out = self.root / "leave_out"
        self.results = self.root / "results"
        self.logs = self.root / "logs"
        self.manifest = self.root / "manifest.json"

    def ensure(self) -> None:
        for path in (self.root, self.leave_out, self.results, self.logs):
            path.mkdir(parents=True, exist_ok=True)

    def user_dir(self, user: int) -> Path:
        return self.leave_out / f"user_{user:04d}"

    def network_file(self, user: int) -> Path:
        return self.user_dir(user) / f"inferred-network-{PRIMARY_SHORT}-{PRIMARY_INDEX:03d}.txt"

    def communities_file(self, user: int) -> Path:
        return self.user_dir(user) / "communities.csv"

    def assert_not_overwriting_pipeline(self) -> None:
        """Hard guard: insertion outputs must stay under lph_insertion/."""
        forbidden = [self.dp.NETWORKS.resolve(), self.dp.COMMUNITIES.resolve()]
        root = self.root.resolve()
        if not str(root).startswith(str(self.dp.BASE.resolve())):
            raise RuntimeError(f"insertion root escaped dataset base: {root}")
        for path in forbidden:
            if root == path or path in root.parents:
                raise RuntimeError(f"refusing to use pipeline dir {path}")


def powerlaw_alpha(index: int = PRIMARY_INDEX) -> float:
    import numpy as np

    return float(np.linspace(1.1, 5.0, 100)[index])
