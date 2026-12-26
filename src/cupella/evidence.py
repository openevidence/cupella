"""Is a row a right match or a chance one? The evidence of its columns, added up, then trees for what they say only together."""
from __future__ import annotations

import math

import numpy as np

from . import _cupella_ext as ext

# Trees: how many, step size, depth, share of the columns each may use, fewest rows of a leaf, penalty on its value.
_TREES, _STEP, _DEPTH, _SHARE, _LEAF, _SHRINK = 100, 0.3, 4, 0.2, 40, 10.0


class Judge:
    """Log odds that a row is a right match, learned from rows taken for right matches and from chance ones.

    `base` and `more` are two matrices side by side, `columns` the columns to use, `like` a judge of nearly the same rows to start from."""

    def __init__(self, base: np.ndarray, more: np.ndarray, right: np.ndarray, chance: np.ndarray, columns: np.ndarray, like: Judge | None, seed: int, n_threads: int) -> None:
        rows = np.ascontiguousarray(np.concatenate((right, chance)), dtype=np.int32)
        label = np.zeros(rows.size, dtype=np.float32)
        label[: right.size] = 1.0
        self._matrices = (base, more)
        self._threads = n_threads
        if right.size == 0 or chance.size == 0:
            raise ValueError("Judge requires at least one right and one chance row")
        self._odds = math.log(right.size / chance.size)
        self._evidence = ext.fit_evidence(base, more, rows, label, columns, None if like is None else like._evidence, n_threads)
        start = np.zeros(base.shape[0], dtype=np.float64)
        start[rows] = self._evidence.fitted
        self._trees = ext.fit_hgb_indexed_cpp(base, more, rows, label, columns, _TREES, _STEP, _SHRINK, _DEPTH, 2 ** _DEPTH - 1, _LEAF, seed, n_threads, start, _SHARE)

    @property
    def n_columns(self) -> int:
        return int(self._evidence.columns.size)

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        """Log likelihood ratio of right against chance: the odds of the training rows are taken off."""
        rows = np.ascontiguousarray(rows, dtype=np.int32)
        return self._evidence.score(*self._matrices, rows, self._threads) + ext.score_hgb_trees_indexed(*self._matrices, rows, *self._trees, self._threads) - self._odds
