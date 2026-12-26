"""The judge of right and chance peaks: additive evidence of all columns, then trees that see a part of the columns each."""
from __future__ import annotations

import numpy as np
import pytest

from cupella import _cupella_ext as ext
from cupella import evidence, twin
from cupella.evidence import Judge


def _rows(seed: int, n1: int = 700, n0: int = 2100, d: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """Right and chance rows: columns of growing use, one that repeats another, one with few values, one with missing values, one constant."""
    rng = np.random.default_rng(seed)
    right = np.arange(n1 + n0) < n1
    x = rng.normal(0.0, 1.0, (right.size, d))
    x[right] += np.linspace(0.0, 1.2, d)
    x[:, 3] = x[:, d - 1] + rng.normal(0.0, 0.1, right.size)
    x[:, 4] = np.round(x[:, 4])
    x[rng.random(right.size) < np.where(right, 0.1, 0.3), 5] = np.nan
    x[:, 6] = 2.0
    return x.astype(np.float32), right


def _fit(x: np.ndarray, right: np.ndarray, n_threads: int = 1, like: ext.Evidence | None = None) -> ext.Evidence:
    return ext.fit_evidence(x, np.empty((len(x), 0), np.float32), np.arange(len(x), dtype=np.int32), right.astype(np.float32), np.arange(x.shape[1], dtype=np.int32), like, n_threads)


def _score(e: ext.Evidence, x: np.ndarray, n_threads: int = 1) -> np.ndarray:
    return e.score(x, np.empty((len(x), 0), np.float32), np.arange(len(x), dtype=np.int32), n_threads)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_evidence_equals_the_plain_reference(seed: int) -> None:
    x, right = _rows(seed, n1=300 + 200 * seed)
    e = _fit(x, right)
    want, penalty = twin.ref_evidence(x, right)
    np.testing.assert_allclose(_score(e, x), want, atol=0.03)
    assert np.array_equal(_score(e, x), e.fitted)
    assert abs(np.log(e.penalty / penalty)) < 0.05
    assert 6 not in e.columns.tolist()                      # the constant column says nothing


def test_evidence_does_not_depend_on_threads_or_on_the_start() -> None:
    x, right = _rows(5, n1=20000, n0=60000)
    one, four = _fit(x, right, 1), _fit(x, right, 4)
    assert np.array_equal(one.values, four.values) and np.array_equal(_score(one, x, 1), _score(four, x, 3))
    other = _fit(*_rows(6, n1=20000, n0=60000), 2)
    np.testing.assert_allclose(_score(_fit(x, right, 2, like=other), x), _score(one, x), atol=0.03)


def test_evidence_depends_on_the_order_of_values_alone() -> None:
    x, right = _rows(7)
    y = np.column_stack([np.exp(x[:, 0]), x[:, 1] * 1000.0 - 5.0, np.arctan(x[:, 2]), *x[:, 3:].T]).astype(np.float32)
    np.testing.assert_allclose(_score(_fit(y, right), y), _score(_fit(x, right), x), atol=1e-9)


def test_evidence_is_the_log_likelihood_ratio() -> None:
    """Two independent normal columns shifted by a and b: the ratio is a x + b y less a constant. A copy of a column adds nothing."""
    rng = np.random.default_rng(8)
    right = np.arange(120000) < 30000
    x = rng.normal(0.0, 1.0, (right.size, 2))
    x[right] += (1.5, 0.7)
    truth = x @ (1.5, 0.7) - 0.5 * (1.5 ** 2 + 0.7 ** 2) + np.log(30000 / 90000)
    for columns in (x, np.column_stack((x, x[:, 0]))):
        got = _score(_fit(columns.astype(np.float32), right, 2), columns.astype(np.float32), 2)
        usual = np.abs(truth) < 4.0
        assert np.sqrt(np.mean((got - truth)[usual] ** 2)) < 0.12


def test_few_right_rows_are_enough() -> None:
    """25 right rows with one telling column among 40, whose right values lie on both sides of the chance ones."""
    for seed in range(6):
        rng = np.random.default_rng(100 + seed)
        right = np.arange(2 * 1525) % 1525 < 25
        x = rng.normal(0.0, 1.0, (right.size, 40)).astype(np.float32)
        x[right, 7] = 3.0 * rng.choice([-1.0, 1.0], int(right.sum())) + rng.normal(0.0, 0.2, int(right.sum()))
        half = np.arange(right.size) < 1525
        e = _fit(x[half], right[half])
        assert e.columns[np.argmax(np.abs(e.weights))] == 7
        new = _score(e, x[~half])
        assert np.mean(new[right[~half]][:, None] > new[~right[~half]][None, :]) > 0.95


def test_evidence_refuses_what_it_cannot_learn_from() -> None:
    x, right = _rows(9)
    with pytest.raises(ValueError):
        _fit(x, np.ones(len(x), dtype=bool))
    e = _fit(x, right)
    with pytest.raises(ValueError):
        e.score(x[:, :4], np.empty((len(x), 0), np.float32), np.arange(3, dtype=np.int32), 1)
    with pytest.raises(ValueError):
        ext.fit_evidence(x, np.empty((len(x), 0), np.float32), np.arange(len(x), dtype=np.int32), right.astype(np.float32), np.array([99], dtype=np.int32), None, 1)


def test_trees_use_only_their_part_of_the_columns() -> None:
    x, right = _rows(10, d=20)
    none, rows, y, columns = np.empty((len(x), 0), np.float32), np.arange(len(x), dtype=np.int32), right.astype(np.float32), np.arange(20, dtype=np.int32)
    fit = lambda share, seed=1, n_threads=1: ext.fit_hgb_indexed_cpp(x, none, rows, y, columns, 30, 0.3, 10.0, 4, 15, 40, seed, n_threads, columns=share)
    offset, feature, *_, leaf, _, _ = fit(0.2)
    used = [set(feature[a:b][leaf[a:b] == 0].tolist()) for a, b in zip(offset[:-1], offset[1:])]
    assert max(len(u) for u in used) <= 4 and len(set.union(*used)) > 10
    same = lambda a, b: all(np.array_equal(p, q) for p, q in zip(a, b))
    assert same(fit(0.2), fit(0.2, n_threads=3)) and not same(fit(0.2), fit(0.2, seed=2))
    assert same(fit(1.0), fit(1.0, seed=2))
    for share in (0.0, 1.5):
        with pytest.raises(ValueError):
            fit(share)


def test_judge_finds_what_columns_say_only_together() -> None:
    rng = np.random.default_rng(11)
    n1, n0 = 6000, 18000
    right = np.arange(n1 + n0) < n1
    x = rng.normal(0.0, 1.0, (right.size, 6)).astype(np.float32)
    x[right, 0] = np.abs(x[right, 0]) * np.sign(x[right, 1])                    # each of the two alone looks like chance
    more = np.empty((right.size, 0), np.float32)
    even = np.arange(right.size) % 2 == 0
    judge = Judge(x, more, np.flatnonzero(right & even), np.flatnonzero(~right & even), np.arange(6, dtype=np.int32), None, 1, 2)
    score = judge(np.flatnonzero(~even))
    agree = (np.sign(x[~even, 0]) == np.sign(x[~even, 1]))
    assert np.median(score[agree]) > 0.4 and np.median(score[~agree]) < -1.5      # log 2 where the signs agree, nothing right elsewhere


def test_imbalanced_empirical_bayes_trace_matches_twin() -> None:
    """Fix #1: Empirical-Bayes trace includes intercept coupling col[A]^2 on strongly imbalanced DIA folds."""
    rng = np.random.default_rng(101)
    n1, n0, d = 30, 3000, 6
    x = rng.normal(0.0, 1.0, (n1 + n0, d)).astype(np.float32)
    x[:n1, 0] += 3.0
    x[:n1, 1] += 2.0
    y = np.zeros(n1 + n0, dtype=np.float32)
    y[:n1] = 1.0
    ev = ext.fit_evidence(x, np.empty((n1 + n0, 0), dtype=np.float32), np.arange(n1 + n0, dtype=np.int32), y, np.arange(d, dtype=np.int32), None, 2)
    want_fit, want_pen = twin.ref_evidence(x, y > 0.5)
    assert abs(float(ev.penalty) - float(want_pen)) / float(want_pen) < 0.08
    np.testing.assert_allclose(ev.fitted, want_fit, atol=0.15)


def test_warm_start_strided_single_class_never_bricks_penalty() -> None:
    """Fix #2: n >= 65536 where positives miss k % 8 == 0 must never freeze penalty or return zero weights."""
    rng = np.random.default_rng(202)
    n, d = 70000, 6
    x = rng.normal(0.0, 1.0, (n, d)).astype(np.float32)
    y = np.zeros(n, dtype=np.float32)
    pos_idx = np.array([1 + 8 * k for k in range(20)], dtype=np.int64)  # none at k % 8 == 0!
    y[pos_idx] = 1.0
    x[pos_idx, 0] += 5.0
    ev = ext.fit_evidence(x, np.empty((n, 0), dtype=np.float32), np.arange(n, dtype=np.int32), y, np.arange(d, dtype=np.int32), None, 2)
    assert np.isfinite(ev.penalty) and ev.penalty < 1e6
    assert float(ev.weights[0]) > 0.5
    assert float(ev.fitted[pos_idx].mean()) > float(ev.fitted[y == 0].mean()) + 2.0


def test_above_65536_row_order_and_period3_decoy_invariance() -> None:
    """Fix #3: Removing kSample=65536 striding guarantees exact 0.0 bit-identical edges and scores above 65,536 rows."""
    rng = np.random.default_rng(303)
    n_pos, n_neg, d = 4000, 140000, 4
    n = n_pos + n_neg
    x = rng.normal(0.0, 1.0, (n, d)).astype(np.float32)
    # Period-3 structured decoys (decoy_rank 1 shifted vs 2,3)
    x[n_pos::3, 0] -= 0.4
    x[:n_pos, 0] += 3.0
    y = np.zeros(n, dtype=np.float32)
    y[:n_pos] = 1.0
    cols = np.arange(d, dtype=np.int32)
    empty = np.empty((n, 0), dtype=np.float32)
    idx_a = np.arange(n, dtype=np.int32)
    perm = rng.permutation(n).astype(np.int32)
    ev_a = ext.fit_evidence(x, empty, idx_a, y, cols, None, 2)
    ev_b = ext.fit_evidence(x, empty, perm, y[perm], cols, None, 2)
    np.testing.assert_array_equal(ev_a.edges, ev_b.edges)
    np.testing.assert_allclose(ev_a.score(x, empty, idx_a, 2), ev_b.score(x, empty, idx_a, 2), atol=1e-6)


def test_fit_evidence_rejects_nan_labels_and_judge_rejects_empty_class() -> None:
    """Fix #4: Non-finite labels raise ValueError in fit_evidence, and empty right/chance raises ValueError in Judge."""
    x = np.zeros((10, 2), dtype=np.float32)
    empty = np.empty((10, 0), dtype=np.float32)
    y_nan = np.array([1.0, np.nan] + [0.0] * 8, dtype=np.float32)
    with pytest.raises(ValueError):
        ext.fit_evidence(x, empty, np.arange(10, dtype=np.int32), y_nan, np.arange(2, dtype=np.int32), None, 1)
    with pytest.raises(ValueError):
        from cupella.evidence import Judge
        Judge(x, empty, np.arange(5, dtype=np.int32), np.empty(0, dtype=np.int32), np.arange(2, dtype=np.int32), None, 0, 1)


def test_far_chance_rows_keep_their_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Trees that never see the chance rows far from the right ones judge them at random. A part of them stands for all, whatever the order."""
    x, right = _rows(12, n1=3000, n0=120_000)
    x[np.ix_(right, [0, 1, 2, 7])] += 0.5
    teach = np.arange(len(x)) % 2 == 0
    fit, taught = ext.fit_hgb_indexed_cpp, []

    class Kernel:
        def __getattr__(self, name: str):
            return getattr(ext, name)

        def fit_hgb_indexed_cpp(self, base, more, rows, label, *rest):
            taught.append((np.sort(np.nansum(np.asarray(base)[rows], axis=1)), np.asarray(label), np.asarray(rest[-1])))
            return fit(base, more, rows, label, *rest)

    monkeypatch.setattr(evidence, "ext", Kernel())

    def judge(m: np.ndarray, r: np.ndarray, t: np.ndarray) -> Judge:
        none, columns = np.empty((len(m), 0), np.float32), np.arange(m.shape[1], dtype=np.int32)
        return Judge(m, none, np.flatnonzero(r & t).astype(np.int32), np.flatnonzero(~r & t).astype(np.int32), columns, None, 1, 2)

    first = judge(x, right, teach)
    other = np.random.default_rng(3).permutation(len(x))
    judge(x[other], right[other], teach[other])
    (rows, label, weight), (rows2, _, weight2) = taught
    chance = weight[label == 0]
    assert label.sum() == 1500 and np.all(weight[label > 0] == 1.0)
    far_w = [w for w in set(chance.tolist()) if w != 1.0]
    assert len(far_w) == 1 and 6.0 < far_w[0] < 10.0 and chance.size < 0.8 * 60_000
    assert abs(float(chance.sum()) - 60_000.0) < 1e-1
    assert abs(chance.sum() - 60_000) < 4.0 * np.sqrt(evidence._ONE_IN * 60_000)
    assert np.array_equal(rows, rows2) and abs(float(weight.astype(np.float64).sum() - weight2.astype(np.float64).sum())) < 1e-6
    # On rows that it never saw the odds add up to the number of right ones.
    odds = first(np.flatnonzero(~teach)) + np.log(1500 / 60_000)
    assert abs((1.0 / (1.0 + np.exp(-odds))).sum() - 1500) < 150
