"""Whole-unit folds on immutable identity keys; no structure/label inference."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np


def _labels(values):
    a = np.asarray(values, dtype=object)
    if a.ndim != 1 or not len(a) or not all(isinstance(k, str) and k.strip() for k in a):
        raise ValueError('one nonempty string identity key per row required')
    return a


def group_folds(keys, folds, namespace='group'):
    """Seeded, row-order-independent allocation by distinct group, not by cell."""
    a = _labels(keys)
    ordered = sorted(set(a), key=lambda k: (sha256(f'{namespace}|{k}'.encode()).digest(), k))
    if not isinstance(folds, int) or not 2 <= folds <= len(ordered):
        raise ValueError('need at least one independent group per fold')
    table = {k: i % folds for i, k in enumerate(ordered)}
    return np.array([table[k] for k in a], dtype=np.int64)


@dataclass(frozen=True)
class Partition:
    train: np.ndarray
    test: np.ndarray
    excluded: np.ndarray


def validate(split, *axes):
    """Fail on duplicate/omitted rows or any train/test overlap on a held axis."""
    if not axes:
        raise ValueError('specify held axes')
    axes = tuple(_labels(a) for a in axes)
    n = len(axes[0]); parts = tuple(np.asarray(p) for p in (split.train, split.test, split.excluded))
    if (not all(len(a) == n for a in axes) or not all(p.ndim == 1 and p.dtype.kind in 'iu' for p in parts)
            or not len(parts[0]) or not len(parts[1]) or not np.array_equal(np.sort(np.concatenate(parts)), np.arange(n))):
        raise ValueError('invalid partition coverage')
    for a in axes:
        if set(a[parts[0]]).intersection(a[parts[1]]):
            raise ValueError('held identity leaks into training')
    return split


def crossed_split(*holds):
    """Each argument is (identity vector, iterable of held keys). Mixed rows are excluded."""
    if not holds:
        raise ValueError('specify at least one axis')
    axes, flags = [], []
    for keys, held in holds:
        a = _labels(keys); held = set(_labels(list(held)))
        if not held <= set(a):
            raise ValueError('unknown held identity')
        axes.append(a); flags.append(np.isin(a, list(held)))
    test = np.logical_and.reduce(flags); train = ~np.logical_or.reduce(flags)
    return validate(Partition(*(np.flatnonzero(m) for m in (train, test, ~(train | test)))), *axes)


def donor_split(donor_ids, held):
    return crossed_split((donor_ids, held))


def clone_split(clone_ids, held):
    """Clone IDs must be globally scoped before splitting; identical keys are indivisible."""
    return crossed_split((clone_ids, held))


def murcko_split(frozen_murcko_keys, held):
    """Use frozen canonical Murcko keys, including the single shared '[ACYCLIC]' group."""
    return crossed_split((frozen_murcko_keys, held))
