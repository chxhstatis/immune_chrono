"""FP64 fold-visible shifts and row-affine ODE; inputs are equally weighted time means."""
import numpy as np
from scipy import linalg

NAMES = ('Zero-Drift', 'Train-Mean-Shift', 'Hold-Last-Shift', 'LogTime-Mean-Shift',
         'Quadratic-Shift', 'Linear-ODE', 'Damped-Stable-ODE')


def damped_schur(a):
    """Shift a real Schur 1x1 or 2x2 block as a unit; verify the reconstructed generator."""
    if not np.isrealobj(a):
        raise ValueError('real generator required')
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or not len(a) or a.shape[1] != len(a):
        raise ValueError('square state matrix required')
    t, q = linalg.schur(a, output='real'); i = 0
    while i < len(t):
        width = 2 if i + 1 < len(t) and t[i + 1, i] != 0 else 1
        ids = np.arange(i, i + width)
        t[ids, ids] -= max(0., float(t[ids, ids].mean()) + .001)
        i += width
    stable = q @ t @ q.T
    if np.max(linalg.eigvals(stable).real) > 0.:
        raise ArithmeticError('reconstructed state block is unstable; do not integrate')
    return stable


def _generator(m, t, damped):
    mid = .5 * (m[:-1] + m[1:]); vel = np.diff(m, axis=0) / np.diff(t)[:, None]
    xc = mid - mid.mean(0); cov = xc.T @ xc / len(mid)
    cov.flat[::len(cov) + 1] += max(np.trace(cov) / len(cov), 1e-8)
    a = linalg.solve(cov, xc.T @ (vel - vel.mean(0)) / len(mid), assume_a='pos')
    a *= min(1., 4. / max(linalg.norm(a, 2), 1e-12))
    gen = np.zeros((len(a) + 1, len(a) + 1)); gen[-1, :-1] = vel.mean(0) - mid.mean(0) @ a
    gen[:-1, :-1] = damped_schur(a) if damped else a
    return gen


def predict(name, baseline, visible_means, times, horizon, *, time_scale=1., log_scale=16., hold='plateau'):
    """time_scale is fixed by design, e.g. 25 PDL; log_scale is in original time units.

    hold='plateau' uses last visible state (WP2); 'interpolate' uses the WP1
    linear interpolation variant inside support, with the same flat right tail.
    """
    x = np.asarray(baseline, dtype=np.float64); m = np.asarray(visible_means, dtype=np.float64)
    t = np.asarray(times, dtype=np.float64)
    if (t.ndim != 1 or len(t) < 2 or m.ndim != 2 or m.shape[0] != len(t) or not m.shape[1]
            or x.ndim not in (1, 2) or x.shape[-1] != m.shape[-1] or not np.all(np.diff(t) > 0)
            or not all(np.isfinite(v).all() for v in (m, x, t, horizon, time_scale, log_scale))
            or horizon < t[0] or min(time_scale, log_scale) <= 0 or hold not in ('interpolate', 'plateau')):
        raise ValueError('invalid visible times, states, horizon or scale')
    if name not in NAMES:
        raise ValueError(name)
    if name == 'Zero-Drift' or horizon == t[0]:
        return x
    if name == 'Hold-Last-Shift' and (hold == 'plateau' or horizon >= t[-1]):
        return x + (m[np.searchsorted(t, horizon, side='right') - 1] - m[0])
    h = (horizon - t[0]) / time_scale; nt = (t - t[0]) / time_scale
    if name.endswith('ODE'):
        step = linalg.expm(h * _generator(m, nt, name == 'Damped-Stable-ODE'))
        return x @ step[:-1, :-1] + step[-1, :-1]
    if name == 'Quadratic-Shift':
        design = np.column_stack((np.ones_like(nt), nt, nt**2))
        poly = linalg.solve(design.T @ design + np.diag([0., .01, .01]), design.T @ m, assume_a='pos')
        return x + h * (poly[1] + h * poly[2])
    if name == 'LogTime-Mean-Shift':
        if t[0] <= -log_scale:
            raise ValueError('log time outside domain')
        t = np.log1p(t / log_scale); horizon = np.log1p(horizon / log_scale)
    j = np.clip(np.searchsorted(t, horizon), 1, len(t) - 1)
    return x + (m[j-1] - m[0]) + (horizon - t[j-1]) / (t[j] - t[j-1]) * (m[j] - m[j-1])
