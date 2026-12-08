"""FP64 empirical-distribution, independent-unit and anonymous tie-aware metrics."""
from math import comb

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def _points(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError('nonempty finite matrix required')
    return x


def distribution_metrics(x, y, weight=None):
    """Weighted V-statistic Energy and feasible entropic squared-cost transport root (not debiased)."""
    x, y = _points(x), _points(y); a = np.ones(len(x)) if weight is None else np.asarray(weight, dtype=np.float64)
    if a.shape != (len(x),) or not np.isfinite(a).all() or (a < 0).any() or not a.sum() > 0:
        raise ValueError('invalid relative masses')
    a = a / a.sum(); b = np.full(len(y), 1./len(y)); c = cdist(x, y, 'sqeuclidean')
    energy = max(0., float(2 * (a @ np.sqrt(c)).mean() - a @ cdist(x, x) @ a - cdist(y, y).mean()))
    k = np.exp(np.maximum(-c / (.1 * max(float(c.mean()), 1e-12)), -700.)); v = np.ones_like(b)
    for _ in range(64):
        u = a / np.maximum(k @ v, 1e-300); v = b / np.maximum(k.T @ u, 1e-300)
    plan = u[:, None] * k * v
    plan *= np.minimum(a / np.maximum(plan.sum(1), 1e-300), 1.)[:, None]
    plan *= np.minimum(b / np.maximum(plan.sum(0), 1e-300), 1.)
    ra = np.maximum(a - plan.sum(1), 0.); rb = np.maximum(b - plan.sum(0), 0.)
    if ra.sum() and rb.sum():
        plan += np.outer(ra, rb) / rb.sum()
    if max(abs(plan.sum(1)-a).max(), abs(plan.sum(0)-b).max()) > 1e-10:
        raise ArithmeticError('infeasible transport marginals')
    return {'Energy': energy, 'Sinkhorn-W2': float(np.sqrt((plan * c).sum()))}


def paired_inference(left, right, *, seed=20261207, draws=10000):
    """Paired differences (left minus right); mappings keyed by identical independent units.

    Collapse repeated observations within each arm and unit before calling. No
    implicit deletion or cell resampling; exact signs up to 13 units, else MC +1.
    """
    if not left or left.keys() != right.keys() or not isinstance(draws, int) or draws < 1:
        raise ValueError('one aligned score per unit in both arms and positive draws required')
    keys = sorted(left); n = len(keys)
    delta = np.asarray([float(left[k])-float(right[k]) for k in keys], dtype=np.float64)
    if not np.isfinite(delta).all():
        raise ValueError('nonfinite paired differences')
    rb = np.random.default_rng(seed); rs = np.random.default_rng(seed ^ 0x5A17)
    mu = float(delta.mean()); boot = np.empty(draws); exact = n <= 13; flips = 2**n if exact else draws
    for i in range(0, draws, 128):
        j = min(i + 128, draws); boot[i:j] = delta[rb.integers(n, size=(j-i, n))].mean(1)
    bound = abs(mu) - 32 * np.finfo(np.float64).eps * abs(delta).mean(); extreme = 0
    for i in range(0, flips, 128):
        j = min(i + 128, flips)
        bits = ((np.arange(i, j)[:, None] >> np.arange(n)) & 1) if exact else rs.integers(2, size=(j-i, n))
        extreme += int((np.abs((2*bits-1) @ delta / n) >= bound).sum())
    low, high = np.quantile(boot, [.025, .975])
    return dict(units=n, mean_difference=mu, ci_low=float(low), ci_high=float(high), draws=draws,
                sign_flips=flips, p_two_sided=extreme/flips if exact else (extreme+1)/(flips+1))


def _scores(scores):
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or len(s) < 2 or not np.isfinite(s).all():
        raise ValueError('at least two eligible finite scores required')
    return s


def identity_ties(scores, positive):
    """Anonymous DTR-style identity retrieval: exact expected metrics, no ordered hits."""
    s = _scores(scores)
    if not isinstance(positive, (int, np.integer)) or not 0 <= positive < len(s):
        raise ValueError('positive must index the eligible gallery')
    hi = int((s > s[positive]).sum()); eq = int((s == s[positive]).sum())
    out = {f'Recall@{k}': float(np.clip((k - hi) / eq, 0., 1.)) for k in (1, 5, 10)}
    out.update(MRR=float((1./np.arange(hi + 1, hi + eq + 1)).mean()),
               rank_percentile=1. - (hi + (eq - 1.) / 2) / (len(s) - 1))
    return out


def class_ties(scores, positive, *, k=5):
    """Anonymous MOA-style binary class retrieval conditional on eligible gallery (exclude self first)."""
    s = _scores(scores); y = np.asarray(positive); n = len(s)
    if y.shape != s.shape or y.dtype != bool or not 0 < y.sum() < n or not isinstance(k, int) or k < 1:
        raise ValueError('need positives, negatives, boolean gallery mask and positive k')
    p = int(y.sum()); order = np.argsort(-s, kind='stable'); s = s[order]
    starts = np.r_[0, np.flatnonzero(s[:-1] != s[1:]) + 1]; size = np.diff(np.r_[starts, n])
    count = np.add.reduceat(y[order].astype(int), starts); prior = np.cumsum(count) - count
    auc = 1. - np.dot(count, starts-prior + (size-count)/2) / (p*(n-p))
    H = np.r_[0., np.cumsum(1./np.arange(1, n + 1))]; hs = H[starts+size] - H[starts]
    slope = np.divide(count - 1., size - 1., out=np.zeros(len(size)), where=size > 1)
    ap = np.sum(count/size * ((prior+1.-(starts+1.)*slope)*hs + slope*size)) / p
    end = min(k, n); g = int(np.searchsorted(starts, end-1, side='right') - 1); need = int(end-starts[g])
    hit = 1. if prior[g] else 1. - comb(int(size[g]-count[g]), need) / comb(int(size[g]), need)
    return {'AUROC': float(auc), 'expected_AP': float(ap), f'Hit@{k}': float(hit)}


class Support:
    """Fit domain thresholds on reference PC coordinates only (no query in calibration).

    Implements marginal boxes on first min(10,d) and all d axes, ridge Mahalanobis
    distance and exact Euclidean distance to kth other reference neighbor. Equality
    at a reference threshold is *in* domain. No inferred transportability or efficacy.
    """
    def __init__(self, reference, k=10):
        r = _points(reference)
        if not isinstance(k, int) or not 1 <= k < len(r):
            raise ValueError('need k+1 reference observations for leave-self-out calibration')
        self.k = k; self.center = r.mean(0); self.low, self.high = np.quantile(r, [.01, .99], axis=0)
        z = r - self.center; cov = z.T @ z / (len(r)-1); ridge = 1e-4 * np.trace(cov)/len(cov)
        if ridge <= 0:
            raise ValueError('reference has zero total variance')
        cov.flat[::len(cov)+1] += ridge; self.chol = cholesky(cov, lower=True)
        self.mahal99 = float(np.quantile(self.mahal(r), .99))
        self.tree = cKDTree(r, copy_data=True)
        self.knn99 = float(np.quantile(self.tree.query(r, k=[k+1], eps=0.)[0][:, 0], .99))

    def mahal(self, q):
        return np.linalg.norm(solve_triangular(self.chol, (q-self.center).T, lower=True), axis=0)

    def flags(self, query):
        q = _points(query)
        if q.shape[1] != len(self.center):
            raise ValueError('query and reference must share identical PC axes')
        outside = (q < self.low) | (q > self.high)
        d = self.tree.query(q, k=[self.k], eps=0.)[0][:, 0]
        return {'box_first10': outside[:, :10].any(1), 'box_all': outside.any(1),
                'mahalanobis': self.mahal(q) > self.mahal99, 'knn': d > self.knn99}


def fit_pca(reference, rank=64):
    """Small-matrix FP64 reference SVD; columns signed by largest absolute loading."""
    r = _points(reference)
    if not isinstance(rank, int) or not 1 <= rank <= min(len(r)-1, r.shape[1]):
        raise ValueError('inadmissible PCA rank')
    center = r.mean(0); _, _, vt = np.linalg.svd(r-center, full_matrices=False); axes = vt[:rank].T.copy()
    pivot = axes[np.abs(axes).argmax(0), np.arange(rank)]; axes *= np.where(pivot < 0., -1., 1.)
    return center, axes
