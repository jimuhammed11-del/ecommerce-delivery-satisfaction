"""Small statistics helpers (no statsmodels needed): weighted logistic regression
with cluster-robust standard errors, and OLS with HC1 / cluster-robust errors."""
import numpy as np
import pandas as pd
from scipy import stats


def drop_degenerate(X, names):
    """Remove constant (non-intercept) columns and exactly collinear columns; returns kept indices."""
    X = np.asarray(X, float); keep = []
    for j in range(X.shape[1]):
        col = X[:, j]
        if names is not None and names[j] == "const":
            keep.append(j); continue
        if np.nanstd(col) == 0:
            continue
        trial = keep + [j]
        if np.linalg.matrix_rank(X[:, trial]) == len(trial):
            keep.append(j)
    return keep


def _cluster_meat(scores, clusters):
    if clusters is None:
        return scores.T @ scores, scores.shape[0]
    df = pd.DataFrame(scores)
    g = df.groupby(np.asarray(clusters)).sum().values
    return g.T @ g, g.shape[0]


def logit(X, y, w=None, clusters=None, names=None, max_iter=100, tol=1e-8):
    """Weighted logistic regression by Newton-Raphson. X should include a constant.
    Returns a table of coefficients, robust SEs, z, p, and odds ratios."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, k = X.shape
    w = np.ones(n) if w is None else np.asarray(w, float)
    w = w * n / w.sum()
    b = np.zeros(k)
    sig = lambda e: 1 / (1 + np.exp(-np.clip(e, -30, 30)))
    for _ in range(max_iter):
        p = sig(X @ b)
        W = w * p * (1 - p)
        H = X.T @ (X * W[:, None])
        g = X.T @ (w * (y - p))
        step = np.linalg.solve(H + 1e-9 * np.eye(k), g)
        step = np.clip(step, -5, 5)
        b += step
        if np.max(np.abs(step)) < tol:
            break
    p = sig(X @ b)
    Hinv = np.linalg.pinv(X.T @ (X * (w * p * (1 - p))[:, None]))
    meat, G = _cluster_meat(X * (w * (y - p))[:, None], clusters)
    adj = G / (G - 1) * (n - 1) / (n - k) if clusters is not None else n / (n - k)
    V = adj * Hinv @ meat @ Hinv
    se = np.sqrt(np.diag(V))
    z = b / se
    out = pd.DataFrame({"coef": b, "se": se, "z": z, "p": 2 * stats.norm.sf(np.abs(z)),
                        "odds_ratio": np.exp(b)}, index=names)
    out.attrs["V"] = V
    return out


def ame(X, b, cols, w=None, binary=None):
    """Average marginal effects for a logit. For binary columns use discrete change."""
    X = np.asarray(X, float); n = X.shape[0]
    w = np.ones(n) if w is None else np.asarray(w, float)
    res = {}
    for j in cols:
        if binary is not None and j in binary:
            X1, X0 = X.copy(), X.copy(); X1[:, j] = 1; X0[:, j] = 0
            d = 1 / (1 + np.exp(-(X1 @ b))) - 1 / (1 + np.exp(-(X0 @ b)))
        else:
            p = 1 / (1 + np.exp(-(X @ b))); d = b[j] * p * (1 - p)
        res[j] = np.average(d, weights=w)
    return res


def ols(X, y, clusters=None, names=None):
    """OLS with HC1 (or cluster-robust) standard errors. X should include a constant."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, k = X.shape
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    meat, G = _cluster_meat(X * e[:, None], clusters)
    adj = G / (G - 1) * (n - 1) / (n - k) if clusters is not None else n / (n - k)
    V = adj * XtXi @ meat @ XtXi
    se = np.sqrt(np.diag(V)); t = b / se
    out = pd.DataFrame({"coef": b, "se": se, "t": t, "p": 2 * stats.norm.sf(np.abs(t))}, index=names)
    out.attrs["r2"] = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return out
