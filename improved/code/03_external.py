"""External effects. Table S13: fractional logit of the share of non-AI postings that ask for any complementary (substitutable)
skill on the share of AI roles, by company, industry or region and year, for entities with at least one AI role. Table S14: the
same at the company level with a 0/1 indicator of at least one AI role, for all companies. Marginal effects are averages of
b * p * (1 - p). In Table S13 the paper prints percentage points per percentage point of AI roles, which is the same number. In Table
S14 it prints percentage points, so multiply by 100 to compare."""
import argparse
import numpy as np
import pandas as pd
import common


def cells(d, level):
    """One row per entity and year."""
    d = d[d[level].notna() & (d[level].astype("string").str.strip() != "").fillna(False)]
    non = d["AI"] == 0
    t = pd.DataFrame({level: d[level], "year": d["year"], "n": 1, "ai": d["AI"], "non": non.astype(int),
                      **{k: (d[v] * non).astype(int) for k, v in common.ANY.items()}})
    c = t.groupby([level, "year"], observed=True).sum().reset_index()
    if level == "company" and "industry" in d:     # a company's industry: the most common one over all its postings
        m = d[d["industry"].notna()].groupby([level, "industry"], observed=True).size().reset_index(name="k")
        m = m.sort_values([level, "k", "industry"], ascending=[True, False, True]).drop_duplicates(level)
        c = c.merge(m[[level, "industry"]], on=level, how="left")
        c = c[c["industry"].notna()]
    c = c[c["non"] > 0].copy()
    c["ai_share"], c["any_ai"] = c["ai"] / c["n"], (c["ai"] > 0).astype(float)
    for k in common.ANY:
        c[k] = c[k] / c["non"]
    return c


def estimate(c, level, x="ai_share", total="count", industry_effects=True, robust=True, min_ai=1):
    if x == "ai_share":
        c = c[c["ai"] >= min_ai]
    fe = ["year"] + (["industry"] if industry_effects and level in ("company", "industry") else [])
    num = [x]
    if total != "none":
        c = c.assign(total=np.log(c["n"]) if total == "log" else c["n"].astype(float))
        num.append("total")
    out = []
    for k in common.ANY:
        y = c[k].to_numpy(float)
        X, names = common.design(c, num, fe, {})
        m = common.logit(X, y, np.ones(len(y)), names, robust="rows" if robust else False)
        if x == "ai_share":
            effect = float(np.mean(m["b"][x] * m["p"] * (1 - m["p"])))
        else:   # 0/1 indicator: average change of the predicted share from 0 to 1
            e = X @ m["b"].to_numpy() - m["b"][x] * c[x].to_numpy(float)
            effect = float(np.mean(1 / (1 + np.exp(-e - m["b"][x])) - 1 / (1 + np.exp(-e))))
        out.append({"level": level, "outcome": k, "coefficient": m["b"][x], "se": m["se"][x], "intercept": m["b"]["Intercept"],
                    "intercept_se": m["se"]["Intercept"], "marginal_effect": effect, "N": len(y)})
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flags", required=True)
    ap.add_argument("--start-year", type=int, default=2018)
    ap.add_argument("--end-year", type=int, default=2024)
    ap.add_argument("--total", choices=["count", "log", "none"], default="count", help="the control for total postings")
    ap.add_argument("--no-industry-effects", action="store_true")
    ap.add_argument("--se", choices=["robust", "classical"], default="robust")
    ap.add_argument("--min-ai", type=int, default=1, help="least number of AI roles of an entity in a year (Table S13)")
    ap.add_argument("--out", required=True, help="folder")
    a = ap.parse_args()
    d = common.read(a.flags, ["AI", "year", "region", "industry", "company"], text=["country", "region", "industry", "company"])
    d = d[d["year"].between(a.start_year, a.end_year)]
    d["country"] = d["country"].fillna("US") if "country" in d else "US"
    s13, s14 = [], []
    kw = dict(total=a.total, industry_effects=not a.no_industry_effects, robust=a.se == "robust")
    for country, p in d.groupby("country"):
        for level in ("company", "industry", "region"):
            c = cells(p, level)
            s13.append(estimate(c, level, min_ai=a.min_ai, **kw).assign(country=country))
            if level == "company":
                s14.append(estimate(c, level, x="any_ai", **kw).assign(country=country))
    pd.concat(s13).to_csv(f"{a.out}/table_s13.csv", index=False)
    pd.concat(s14).to_csv(f"{a.out}/table_s14.csv", index=False)
