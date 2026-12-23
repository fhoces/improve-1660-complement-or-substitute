"""Helpers: read tables, build sparse designs, estimate logit and least squares."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

BANNER = "MADE UP, FOR EXECUTION ONLY"
COMP = ["Analytical Thinking", "Digital Literacy", "Resilience", "Technical Proficiency", "Ethics", "Working with Others",
        "Self-Efficiency"]
SUBS = ["Summary and Reporting", "Language and Text Review", "Customer Service", "Office and Financial Administration"]
ANY = {"complementary": "Any Complementary Skill", "substitutable": "Any Substitutable Skill"}
NONE_LISTED = "None listed"
AI_EXCLUDED = ("machine learning", "artificial intelligence")


def read(paths, columns, text=()):
    """Read and stack CSV or parquet files. Stops when a column is missing."""
    out = []
    for path in [paths] if isinstance(paths, str) else paths:
        if path.endswith(".parquet"):
            d = pd.read_parquet(path)
        else:
            with open(path, encoding="utf-8") as f:
                skip = 1 if f.readline().strip().strip('"').startswith(BANNER) else 0
            d = pd.read_csv(path, skiprows=skip, dtype={c: "string" for c in text})
        missing = [c for c in columns if c not in d.columns]
        if missing:
            raise SystemExit(f"{path}: missing column(s) {', '.join(missing)}")
        for c in text:
            if c in d:
                d[c] = d[c].astype("string")
        out.append(d)
    return pd.concat(out, ignore_index=True)


def norm(s):
    return s.astype("string").str.strip().str.lower()


def dummies(s, reference=None):
    """0/1 columns for every level but the reference (default: the first level in sorted order)."""
    c = pd.Categorical(s)
    ref = reference if reference in c.categories else c.categories[0]
    keep = [k for k in c.categories if k != ref]
    pos = np.array([keep.index(k) if k != ref else -1 for k in c.categories])[c.codes]
    rows = np.flatnonzero(pos >= 0)
    m = sp.csr_matrix((np.ones(len(rows)), (rows, pos[rows])), shape=(len(pos), len(keep)))
    return m, [f"{s.name}={k}" for k in keep]


def design(d, numeric, effects, references):
    """Intercept, numeric columns, then one block of dummies per effect."""
    blocks, names = [sp.csr_matrix(np.ones((len(d), 1)))], ["Intercept"]
    for c in numeric:
        blocks.append(sp.csr_matrix(d[c].to_numpy(float)[:, None]))
        names.append(c)
    for c in effects:
        m, n = dummies(d[c], references.get(c))
        blocks.append(m)
        names += n
    return sp.hstack(blocks, format="csr"), names


def solve(a, b, names):
    if np.linalg.matrix_rank(a) < len(a):
        raise SystemExit("The regressors are collinear: " + ", ".join(names))
    return np.linalg.solve(a, b)


def logit(X, y, n, names, robust=False, tol=1e-10):
    """Maximum likelihood by Newton's method. y successes out of n (n = 1 and y a share: fractional logit).
    robust: False, "postings" (each row is n postings with a 0/1 outcome) or "rows" (each row is one observation)."""
    scale = np.sqrt(np.asarray(X.multiply(X).mean(0)).ravel())
    X = X @ sp.diags(1 / scale)
    b = np.zeros(X.shape[1])
    b[0] = np.log(y.sum() / (n.sum() - y.sum())) * scale[0]

    def ll(b):
        e = X @ b
        return float(y @ e - n @ np.logaddexp(0, e))
    now = ll(b)
    for _ in range(100):
        p = 1 / (1 + np.exp(-(X @ b)))
        g = X.T @ (y - n * p)
        H = (X.T @ X.multiply((n * p * (1 - p))[:, None])).toarray()
        step = solve(H, g, names)
        t = 1.0
        while ll(b + t * step) < now - 1e-9 * abs(now) and t > 1e-8:
            t /= 2
        b = b + t * step
        now = ll(b)
        if np.max(np.abs(t * step)) < tol:
            break
    else:
        raise SystemExit("The logit did not converge")
    p = 1 / (1 + np.exp(-(X @ b)))
    H = (X.T @ X.multiply((n * p * (1 - p))[:, None])).toarray()
    V = np.linalg.inv(H)
    if robust:
        e2 = y * (1 - p) ** 2 + (n - y) * p ** 2 if robust == "postings" else (y - n * p) ** 2
        V = V @ (X.T @ X.multiply(e2[:, None])).toarray() @ V
    q = y.sum() / n.sum()
    null = float(n.sum() * (q * np.log(q) + (1 - q) * np.log(1 - q)))
    return {"b": pd.Series(b / scale, names), "se": pd.Series(np.sqrt(np.diag(V)) / scale, names), "p": p,
            "pseudo_r2": 1 - now / null, "n": int(n.sum())}


def least_squares(X, y, names):
    XX = (X.T @ X).toarray()
    b = solve(XX, X.T @ y, names)
    e = y - X @ b
    df = len(y) - len(b)
    se = np.sqrt(np.diag(np.linalg.inv(XX)) * (e @ e) / df)
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return {"b": pd.Series(b, names), "se": pd.Series(se, names), "r2": r2, "r2_adj": 1 - (1 - r2) * (len(y) - 1) / df,
            "n": len(y)}


def drop_constant_levels(d, y, n, effects):
    """Rows of a level where the outcome never varies carry no information in a logit. Returns the rows to keep."""
    keep = np.ones(len(d), bool)
    while True:
        before = keep.sum()
        for c in effects:
            g = pd.DataFrame({"c": d[c].to_numpy(), "y": y, "n": n})[keep].groupby("c").sum()
            bad = g.index[(g["y"] <= 0) | (g["y"] >= g["n"])]
            keep &= ~d[c].isin(bad).to_numpy()
        if keep.sum() == before:
            return keep
