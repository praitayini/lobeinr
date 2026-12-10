"""Group-difference statistics shared by 08_groupdiff.py and 11_full_cohort.py.
Model per outcome y (one value per subject): y ~ 1 + group (SCHZ = 1) [+ age (centred) + sex (M = 1)].
  beta / t / p       OLS group coefficient, two-sided parametric p
  d                  unadjusted: Cohen's d (pooled SD); adjusted: beta / sqrt(residual MSE) (covariate-adjusted d)
  p_perm             permutation p for the group term, K permutations (default 5000, rng seed 0, the same permutations
                     for every outcome): unadjusted = permute y; adjusted = Freedman-Lane (permute residuals of the
                     reduced model y ~ 1 + age + sex), statistic |t| of the group term; p = (1 + #{|t*| >= |t|}) / (1 + K)
BH-FDR (Benjamini-Hochberg) over a family of p values via bh()."""
import numpy as np
from scipy import stats

K_PERM = 5000


def _fit(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    dof = len(y) - X.shape[1]
    mse = float(r @ r) / dof
    xtx = np.linalg.inv(X.T @ X)
    return beta, mse, xtx, dof


def _t_group(Y, X, xtx_g, dof):
    """t of column 1 for each column of Y (n x m)."""
    B = np.linalg.lstsq(X, Y, rcond=None)[0]
    R = Y - X @ B
    mse = (R * R).sum(0) / dof
    return B[1] / np.sqrt(mse * xtx_g)


def perms(n, k=K_PERM, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(n) for _ in range(k)])


def group_test(y, g, age=None, sex=None, P=None):
    y, g = np.asarray(y, float), np.asarray(g, float)
    n = len(y)
    cols = [np.ones(n), g]
    adj = age is not None
    if adj:
        cols += [np.asarray(age, float) - np.mean(age), np.asarray(sex, float)]
    X = np.column_stack(cols)
    beta, mse, xtx, dof = _fit(y, X)
    t = beta[1] / np.sqrt(mse * xtx[1, 1])
    p = 2 * stats.t.sf(abs(t), dof)
    if adj:
        d = beta[1] / np.sqrt(mse)
        Z = X[:, [0, 2, 3]]
        bz = np.linalg.lstsq(Z, y, rcond=None)[0]
        fz, rz = Z @ bz, y - Z @ bz
        Ys = fz[:, None] + rz[P].T if P is not None else None
    else:
        a, b = y[g == 1], y[g == 0]
        sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        d = (a.mean() - b.mean()) / sp if sp > 0 else float("nan")
        Ys = y[P].T if P is not None else None
    out = {"beta": float(beta[1]), "t": float(t), "p": float(p), "d": float(d), "n": int(n)}
    if Ys is not None:
        ts = _t_group(Ys, X, xtx[1, 1], dof)
        out["p_perm"] = float((1 + np.sum(np.abs(ts) >= abs(t) - 1e-12)) / (1 + len(P)))
    return out


def bh(ps):
    ps = np.asarray(ps, float)
    m = len(ps)
    o = np.argsort(ps)
    q = ps[o] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(q, 1)
    return out.tolist()
