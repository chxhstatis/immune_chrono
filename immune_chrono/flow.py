"""CPU reference forward fields, HK interpolation targets and midpoint rollouts.

Arguments are anonymous numerical states; no dataset reader, trained weights,
chemical featurizer, optimizer or screen. One leading batch entry = one unit.
"""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit, logsumexp

NAMES = ('Balanced-FM', 'WFR-FM-cell', 'WFR-FM-set', 'WFR-FM-set-auto',
         'Damped-WFR-FM-auto', 'Controlled-WFR-FM-set')


def attention(q, k, mask):
    """[unit, site, site] probabilities. Singletons and padded queries receive nothing."""
    q = np.asarray(q, dtype=np.float64); k = np.asarray(k, dtype=np.float64); m = np.asarray(mask)
    if q.ndim != 3 or q.shape != k.shape or m.shape != q.shape[:2] or m.dtype != bool:
        raise ValueError('invalid attention dimensions or mask')
    other = ~np.eye(q.shape[1], dtype=bool)
    allowed = m[:, :, None] & m[:, None, :] & other
    s = np.where(allowed, (q @ k.swapaxes(1, 2)) / np.sqrt(q.shape[-1]), -np.inf)
    mx = np.max(s, axis=-1, keepdims=True); p = np.exp(s - np.where(np.isfinite(mx), mx, 0.))
    return p / np.maximum(1., p.sum(-1, keepdims=True))


class _Linear:
    def __init__(self, rng, din, dout, *, zero=False, bias=True):
        bound = din**-.5
        self.w = np.zeros((din, dout)) if zero else rng.uniform(-bound, bound, (din, dout))
        self.b = (np.zeros(dout) if zero else rng.uniform(-bound, bound, dout)) if bias else None

    def __call__(self, x):
        h = x @ self.w
        return h if self.b is None else h + self.b


class Field:
    """Three residual SiLU/LayerNorm blocks; trainable parameters are writable FP64 arrays.

    Reference widths are 256 (hidden) / 32 (time). control_dim describes an
    arbitrary numerical covariate, one vector per unit; its residual starts zero.
    """
    def __init__(self, name, dim, *, hidden=256, control_dim=0, seed=0):
        if name not in NAMES or min(dim, hidden) < 1 or ((name == NAMES[-1]) != (control_dim > 0)) or control_dim < 0:
            raise ValueError('invalid field, widths or control dimension')
        self.name, self.dim, self.control_dim = name, dim, control_dim
        self.controlled = name == NAMES[-1]; self.damped = name == NAMES[-2]
        self.autonomous = self.damped or name == 'WFR-FM-set-auto'; self.is_set = name not in NAMES[:2]
        rng = np.random.default_rng(seed)
        self.enc = _Linear(rng, dim, hidden); self.center = np.zeros(dim); self.scale = 1.
        if self.controlled:
            self.ctrl1 = _Linear(rng, control_dim, dim); self.ctrl2 = _Linear(rng, dim, hidden, zero=True, bias=False)
        self.blocks = [(_Linear(rng, hidden, hidden), np.ones(hidden), np.zeros(hidden)) for _ in range(3)]
        self.v = _Linear(rng, hidden, dim, zero=True)
        self.g = None if name == 'Balanced-FM' else _Linear(rng, hidden, 1, zero=True)
        if self.is_set and not self.controlled:
            self.q, self.k, self.value = (_Linear(rng, hidden, hidden) for _ in range(3)); self.gate = np.zeros(hidden)
        if not self.autonomous:
            self.omega = 2 * np.pi * np.exp2(np.linspace(-2., 3., 16)); self.time = _Linear(rng, 32, hidden, bias=False)
        if self.damped:
            self.kappa = np.full(dim, np.log(np.expm1(.05))); self.attractor = np.zeros(dim); self.vmax = 1.

    def _states(self, x, mask):
        x = np.asarray(x, dtype=np.float64); mask = np.asarray(mask)
        if (x.ndim != 3 or x.shape[-1] != self.dim or x.shape[:2] != mask.shape or mask.dtype != bool
                or not len(x) or not mask.any(1).all() or not np.isfinite(x).all() or not self.scale > 0):
            raise ValueError('expected finite physical coordinates [unit,site,dim], valid boolean mask and positive scale')
        return x, mask

    def raw_heads(self, x, t, mask, control=None):
        x, m = self._states(x, mask); h = self.enc((x - self.center) / self.scale)
        if self.controlled:
            c = np.asarray(control, dtype=np.float64)
            if c.shape != (len(x), self.control_dim) or not np.isfinite(c).all():
                raise ValueError('one numerical covariate vector per unit required')
            c = self.ctrl1(c); h += self.ctrl2(c * expit(c))[:, None, :]
        elif control is not None:
            raise ValueError('unexpected control')
        if not self.autonomous:
            phase = float(t) * self.omega; h += self.time(np.r_[np.sin(phase), np.cos(phase)])
        if self.is_set:
            if self.controlled:
                h += attention(h, h, m) @ h
            else:
                h += expit(self.gate) * (attention(self.q(h), self.k(h), m) @ self.value(h))
        for linear, gain, bias in self.blocks:
            centered = h - h.mean(-1, keepdims=True)
            r = gain * centered / np.sqrt(np.mean(centered**2, axis=-1, keepdims=True) + 1e-5) + bias
            h += linear(r * expit(r))
        return self.v(h) * self.scale, np.zeros(x.shape[:2]) if self.g is None else self.g(h)[..., 0]

    def __call__(self, x, t, mask, control=None):
        x = np.asarray(x, dtype=np.float64); mask = np.asarray(mask)
        v, g = self.raw_heads(x, t, mask, control)
        if self.damped:
            if not np.isfinite(self.vmax) or self.vmax <= 0:
                raise ValueError('vmax must be a positive fit-only physical speed reference')
            v = self.vmax * np.tanh(v / self.vmax) - np.logaddexp(0., self.kappa) * (x - self.attractor)
        return np.where(mask[..., None], v, 0.), np.where(mask, g, 0.)


def rollout(field, x, mask, t1=1., *, t0=0., control=None, steps=None, observe=None):
    """Return packed endpoint states (zero padding) and log-relative mass (-inf padding)."""
    x, m = field._states(x, mask)
    steps = (16 if field.controlled else 32) if steps is None else steps
    if not isinstance(steps, int) or steps < 1 or not np.isfinite([t0, t1]).all() or t1 < t0:
        raise ValueError('invalid time interval or midpoint step count')
    dt = (t1 - t0) / steps; dz = np.zeros_like(x); logw = np.zeros(m.shape)
    for i in range(steps):
        t = t0 + i * dt; z = x + dz
        mid = z + .5 * dt * field(z, t, m, control)[0]; v, g = field(mid, t + .5 * dt, m, control)
        dz += dt * v; logw += dt * g
        if observe is not None:
            observe(mid); observe(x + dz)
    return np.where(m[..., None], x + dz, 0.), np.where(m, logw, -np.inf)


def relative_weights(logw):
    """Normalize within each unit only; never treat the result as absolute growth."""
    logw = np.asarray(logw, dtype=np.float64)
    if logw.ndim != 2 or not np.isfinite(logsumexp(logw, axis=1)).all():
        raise ValueError('invalid log-relative masses')
    return np.exp(logw - logsumexp(logw, axis=1, keepdims=True))


def matching_targets(x, y, *, balanced, fraction, draws, dt=1.):
    """Uniform-marginal single-unit OT/HK targets; pass fixed [0,1) draws per source site.

    Returns interpolated state, velocity, log-relative-mass rate and relative mass.
    The pair-local transport scale and 64 fixed log Sinkhorn updates match WP1.
    """
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64); u = np.asarray(draws, dtype=np.float64)
    if (x.ndim != 2 or y.ndim != 2 or not len(x) or not len(y) or x.shape[1] != y.shape[1] or not x.shape[1]
            or not all(np.isfinite(z).all() for z in (x, y, u, dt)) or dt <= 0 or not 0 <= fraction <= 1
            or u.shape != (len(x),) or np.any((u < 0) | (u >= 1))):
        raise ValueError('invalid local matching inputs')
    d = cdist(x, y); biggest = d.max(); theta = 1.1 * d / (biggest if biggest > 0 else 1.)
    cost = theta**2 if balanced else -2. * np.log(np.cos(theta))
    la, lb = -np.log(len(x)), -np.log(len(y)); k = la + lb - cost / .2
    damp = 1. if balanced else 1. / 1.2; v = np.zeros(len(y))
    for _ in range(64):
        a = damp * (la - logsumexp(k + v, axis=1)); v = damp * (lb - logsumexp(k + a[:, None], axis=0))
    lp = k + a[:, None] + v; lr = logsumexp(lp, axis=1); lc = logsumexp(lp, axis=0)
    dest = np.minimum((np.exp(lp - lr[:, None]).cumsum(1) <= u[:, None]).sum(1), len(y)-1)
    s = fraction; delta = y[dest] - x
    if balanced:
        return x + s*delta, delta/dt, np.zeros(len(x)), np.ones(len(x))
    theta = theta[np.arange(len(x)), dest]; r = np.exp(.5 * (lr - la + lb - lc[dest])); cs, sn = np.cos(theta), np.sin(theta)
    a = 1. - s + s*r*cs; b = s*r*sn; mass = a*a + b*b
    f = np.divide(np.arctan2(b, a), theta, out=s*r/a, where=theta != 0.)
    df = r * np.sinc(theta / np.pi) / mass; g = 2 * (a*(r*cs - 1.) + b*r*sn) / mass
    return x + f[:, None]*delta, (df/dt)[:, None]*delta, g/dt, mass
