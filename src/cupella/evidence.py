"""Is a row a right match or a chance one? The evidence of its columns, added up, then trees for what they say only together.

The evidence alone also says, while a run is extracted, which candidates are worth keeping (`learn_promise`)."""
from __future__ import annotations

import math

import numpy as np

from . import _cupella_ext as ext

# Trees: how many, step size, depth, share of the columns each may use, fewest rows of a leaf, penalty on its value.
_TREES, _STEP, _DEPTH, _SHARE, _LEAF, _SHRINK = 100, 0.3, 4, 0.2, 40, 10.0
_FAR, _ONE_IN = 0.03, 8     # of the chance rows with a likelihood ratio below this, one in so many teaches the trees and stands for all of them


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
        odds = np.asarray(self._evidence.fitted, dtype=np.float64)
        far = (label == 0.0) & (odds - self._odds < math.log(_FAR))
        kept_far_mask = far & (self._evidence.lot % _ONE_IN == 0)
        n_kept_far = int(kept_far_mask.sum())
        if n_kept_far > 0:
            kept = np.flatnonzero(~far | kept_far_mask)
            w_far = np.float32(float(far.sum()) / float(n_kept_far))
            weight = np.where(far[kept], w_far, np.float32(1.0))
        else:
            kept = np.arange(rows.size, dtype=np.intp)
            weight = np.ones(rows.size, dtype=np.float32)
        start_compact = np.ascontiguousarray(odds[kept], dtype=np.float64)
        if start_compact.size == base.shape[0]:
            full_s = np.zeros(base.shape[0], dtype=np.float64)
            full_s[rows[kept]] = start_compact
            start_compact = full_s
        self._evidence.drop_training_scratch()
        self._trees = ext.fit_hgb_indexed_cpp(
            base, more, rows[kept], label[kept], columns, _TREES, _STEP, _SHRINK, _DEPTH, 2 ** _DEPTH - 1, _LEAF, seed, n_threads,
            start_compact, _SHARE, weight,
        )
        del rows, label, odds, far, kept_far_mask, kept, weight, start_compact
        ext.give_back_memory()

    @property
    def n_columns(self) -> int:
        return int(self._evidence.columns.size)

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        """Log likelihood ratio of right against chance: the odds of the training rows are taken off."""
        rows = np.ascontiguousarray(rows, dtype=np.int32)
        return np.asarray(
            ext.score_judge_indexed(self._evidence, *self._matrices, rows, *self._trees, self._odds, self._threads),
            dtype=np.float64,
        )


def least_worth(by: np.ndarray, ratio: np.ndarray, n_right: int, given_up: float) -> float:
    """The value of `by` below which the candidates together hold less than a share `given_up` of the right ones, by their own odds.

    `ratio`: log likelihood ratio of every candidate, right against chance; `n_right`: about how many are right."""
    order = np.argsort(by, kind="stable")
    right = 1.0 / (1.0 + np.exp(-np.clip(ratio[order] + math.log(n_right / ratio.size), -700.0, 700.0)))
    return float(by[order[min(int(np.searchsorted(np.cumsum(right), given_up * right.sum())), order.size - 1)]])


def look_of(column: str) -> int:
    """The look at a candidate after which a column is known: 0 its spectrum, 1 the traces of its fragments, 2 the survey scans and
    further ions, 3 the other candidates of its window."""
    if column.startswith(("nnls_", "comp_", "sa_")):
        return 3
    if column.startswith(("ms1_", "xby_")) or column in ("abs_ms1_z", "log_ms1_area"):
        return 2
    return int(column.startswith("coel") or column in ("lib_cos_coel", "all_coel_p_wmean", "sec_coel_p", "frag_rt_disp"))


def learn_promise(
    base: np.ndarray, look: np.ndarray, right: np.ndarray, chance: np.ndarray, fold: np.ndarray,
    judge_of: np.ndarray, given_up: float, n_threads: int,
    per_fold: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> ext.Promise | None:
    """What tells a promising candidate from a hopeless one: for every fold the evidence of the columns known after the last look,
    taught strictly on the rows `right` and `chance` of the other folds (with zero label information from the held-out fold),
    and the least evidence to go on after every look (`least_worth`).

    `look`: of every column (`look_of`); `fold`: of every row; `judge_of`: of every library entry. None if a fold has nothing to learn from."""
    none = np.zeros((base.shape[0], 0), dtype=np.float32)
    looks, start, least = [], [], []
    n_folds = int(judge_of.max()) + 1
    for f in range(n_folds):
        held = np.flatnonzero(fold == f).astype(np.int32)
        if per_fold is not None and f < len(per_fold):
            r, c = per_fold[f]
            r, c = r[fold[r] != f], c[fold[c] != f]
        else:
            r, c = right[fold[right] != f], chance[fold[chance] != f]
        if min(r.size, c.size, held.size) < 25:
            return None
        rows = np.concatenate((r, c)).astype(np.int32)
        label = np.zeros(rows.size, dtype=np.float32)
        label[: r.size] = 1.0
        judge = ext.fit_evidence(base, none, rows, label, np.flatnonzero(look < 3).astype(np.int32), None, n_threads)
        looks.append([judge.part(np.flatnonzero(look == k).astype(np.int32)) for k in range(3)])
        start.append(judge.start - math.log(r.size / c.size))
        so_far = start[f] + np.cumsum([part.score(base, none, held, n_threads) for part in looks[f]], axis=0)
        n_other = max(1, int(fold.size) - int(held.size))
        n_right_est = max(1, round(int(r.size) * int(held.size) / n_other))
        least.append([least_worth(by, so_far[-1], n_right_est, given_up) for by in so_far])
    return ext.Promise(looks, start, least, judge_of)
