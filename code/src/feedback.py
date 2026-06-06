from __future__ import annotations

import numpy as np
from . import config


class FeedbackRanker:
    def __init__(self, lr: float = 0.25):
        self.features = list(config.DEFAULT_WEIGHTS)
        self.weights = np.array([config.DEFAULT_WEIGHTS[name] for name in self.features], dtype="float64")
        self.lr = lr
        self.updates = 0

    def update_pairwise(self, accepted_features: list[list[float]], rejected_features: list[list[float]]) -> bool:
        if not accepted_features or not rejected_features:
            return False
        pos = np.asarray(accepted_features, dtype="float64").mean(axis=0)
        neg = np.asarray(rejected_features, dtype="float64").mean(axis=0)
        self.weights += self.lr * (pos - neg)
        self.weights = np.clip(self.weights, 0.0, 4.0)
        self.updates += 1
        return True

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.features, self.weights.round(3).tolist()))
