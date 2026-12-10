"""Group test with any set of nuisance covariates (generalizes groupstats.group_test, which fixes them to age + sex).
Model: y ~ 1 + group (patient = 1) [+ covariates]. Without covariates: Cohen's d and label permutation; with covariates:
d = beta / residual SD and Freedman-Lane permutation (residuals of y ~ 1 + covariates), statistic |t| of the group
term, the same permutations (groupstats.perms) and the same p formula as groupstats. A covariate that is constant in
the subset (e.g. scanner within one scanner) is dropped."""
import numpy as np
from scipy import stats


def group_test(y, g, covs=None, P=None):
    y, g = np.asarray(y, float), np.asarray(g, float)
    n = len(y)
    C = [] if covs is None else [np.asarray(c, float) for c in covs]
    C = [c - c.mean() if len(np.unique(c)) > 2 else c for c in C if np.ptp(c) > 0]
    X = np.column_stack([np.ones(n), g, *C])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    dof = n - X.shape[1]
    mse = float(r @ r) / dof
    xtx = np.linalg.inv(X.T @ X)
    t = beta[1] / np.sqrt(mse * xtx[1, 1])
    p = 2 * stats.t.sf(abs(t), dof)
    if C:
        d = beta[1] / np.sqrt(mse)
        Z = X[:, [0, *range(2, X.shape[1])]]
        bz = np.linalg.lstsq(Z, y, rcond=None)[0]
        fz, rz = Z @ bz, y - Z @ bz
        Ys = fz[:, None] + rz[P].T if P is not None else None
    else:
        a, b = y[g == 1], y[g == 0]
        sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        d = (a.mean() - b.mean()) / sp if sp > 0 else float("nan")
        Ys = y[P].T if P is not None else None
    out = {"beta": float(beta[1]), "t": float(t), "p": float(p), "d": float(d), "n": int(n), "n_cov": len(C)}
    if Ys is not None:
        B = np.linalg.lstsq(X, Ys, rcond=None)[0]
        R = Ys - X @ B
        ts = B[1] / np.sqrt((R * R).sum(0) / dof * xtx[1, 1])
        out["p_perm"] = float((1 + np.sum(np.abs(ts) >= abs(t) - 1e-12)) / (1 + len(P)))
    return out
