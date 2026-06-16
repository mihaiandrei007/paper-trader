"""Hermetic unit tests for validation.cpcv.cpcv_splits.

Covers (a) split count == C(n_groups, n_test_groups), (b) train/test disjoint,
(c) test coverage == all observations, (d) purge/embargo remove adjacent train
bars (embargo strictly increases removals), (e) test_idx == chosen contiguous
group(s).
"""

import itertools
import math

import numpy as np
import pytest

from validation.cpcv import cpcv_splits


def _contiguous_groups(n_obs, n_groups):
    """Reference partition matching np.array_split semantics."""
    return [np.array(g) for g in np.array_split(np.arange(n_obs), n_groups)]


def test_split_count_equals_n_choose_k():
    n_obs, n_groups, k = 50, 6, 2
    splits = cpcv_splits(n_obs, n_groups, k)
    assert len(splits) == math.comb(n_groups, k)


@pytest.mark.parametrize(
    "n_obs,n_groups,k,embargo,span",
    [
        (50, 6, 2, 0.0, 1),
        (50, 6, 2, 0.05, 3),
        (37, 5, 1, 0.1, 2),
        (100, 10, 3, 0.02, 1),
        (20, 4, 4, 0.0, 1),  # all groups in test -> empty train
    ],
)
def test_train_test_disjoint(n_obs, n_groups, k, embargo, span):
    for train_idx, test_idx in cpcv_splits(n_obs, n_groups, k, embargo, span):
        assert set(train_idx).isdisjoint(set(test_idx))
        # Indices are valid and sorted.
        assert np.all(train_idx == np.sort(train_idx))
        assert np.all(test_idx == np.sort(test_idx))
        if len(train_idx):
            assert train_idx.min() >= 0 and train_idx.max() < n_obs


def test_test_coverage_is_complete():
    """Union of all test_idx across splits covers every observation."""
    n_obs, n_groups, k = 50, 6, 2
    covered = set()
    for _, test_idx in cpcv_splits(n_obs, n_groups, k):
        covered |= set(test_idx.tolist())
    assert covered == set(range(n_obs))


def test_test_idx_equals_chosen_contiguous_groups():
    n_obs, n_groups, k = 50, 6, 2
    groups = _contiguous_groups(n_obs, n_groups)
    splits = cpcv_splits(n_obs, n_groups, k)
    combos = list(itertools.combinations(range(n_groups), k))
    assert len(splits) == len(combos)
    for (_, test_idx), combo in zip(splits, combos):
        expected = np.sort(
            np.concatenate([groups[g] for g in combo])
        )
        assert np.array_equal(test_idx, expected)


def test_purge_removes_train_adjacent_to_test_boundaries():
    """Train obs within label_span of a test boundary must be purged."""
    n_obs, n_groups, k, span = 60, 6, 1, 2
    groups = _contiguous_groups(n_obs, n_groups)
    for (train_idx, test_idx), combo in zip(
        cpcv_splits(n_obs, n_groups, k, 0.0, span),
        itertools.combinations(range(n_groups), k),
    ):
        train_set = set(train_idx.tolist())
        for g in combo:
            start, end = int(groups[g][0]), int(groups[g][-1])
            # The span bars on either side of the block must be absent.
            for b in range(max(0, start - span), start):
                assert b not in train_set
            for b in range(end + 1, min(n_obs, end + span + 1)):
                assert b not in train_set


def test_embargo_removes_more_than_no_embargo():
    """With embargo > 0, strictly more train obs are removed than without."""
    n_obs, n_groups, k, span = 100, 10, 1, 1
    no_emb = cpcv_splits(n_obs, n_groups, k, embargo_pct=0.0, label_span=span)
    with_emb = cpcv_splits(n_obs, n_groups, k, embargo_pct=0.05, label_span=span)

    total_no = sum(len(tr) for tr, _ in no_emb)
    total_with = sum(len(tr) for tr, _ in with_emb)
    assert total_with < total_no

    # Per-split: embargo never adds train obs, and for interior groups it
    # removes some (the last group has no bars after it to embargo).
    removed_somewhere = False
    for (tr0, te0), (tr1, te1) in zip(no_emb, with_emb):
        assert np.array_equal(te0, te1)  # test side untouched
        assert len(tr1) <= len(tr0)
        if len(tr1) < len(tr0):
            removed_somewhere = True
    assert removed_somewhere


def test_uneven_groups_differ_by_at_most_one():
    n_obs, n_groups = 37, 5
    groups = _contiguous_groups(n_obs, n_groups)
    sizes = [len(g) for g in groups]
    assert max(sizes) - min(sizes) <= 1
    assert sum(sizes) == n_obs


def test_input_validation():
    with pytest.raises(ValueError):
        cpcv_splits(0, 5, 1)
    with pytest.raises(ValueError):
        cpcv_splits(50, 6, 7)  # k > n_groups
    with pytest.raises(ValueError):
        cpcv_splits(50, 6, 0)  # k < 1
    with pytest.raises(ValueError):
        cpcv_splits(50, 60, 1)  # n_groups > n_obs
    with pytest.raises(ValueError):
        cpcv_splits(50, 6, 2, embargo_pct=1.5)
