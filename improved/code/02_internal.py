"""Internal effects, United States. Tables S9 and S10: logit of each skill flag on the AI-role flag, minimum years of
experience and fixed effects. Tables S11 and S12: least squares of log salary on each skill flag within AI roles.
The main number is Table S9, All Occupations, Any Complementary Skill, row AI: 0.18."""
import argparse
import numpy as np
import pandas as pd
import common

EDU_ORDER = [common.NONE_LISTED, "High School or GED", "Associate's Degree", "Bachelor's Degree", "Master's Degree",
             "PhD or professional degree"]
PANELS = {"All Occupations": None, "Management": "11", "Business & Financial Operations": "13", "Sales & Related": "41",
          "Office & Administration Support": "43"}
FE = ["min_education", "year", "region", "industry", "occupation"]


def sample(d, start=2018, end=2024, missing_experience="drop", occupation_digits=2):
    """The regression sample. Returns it with a count of the rows lost at each step."""
    lost = {}
    if "country" in d:
        d = d[d["country"].fillna("US") == "US"]
    n = len(d)
    d = d[d["year"].between(start, end)].copy()
    lost["outside the years"] = n - len(d)
    e = d["min_education"].astype("string").str.strip()
    d["min_education"] = e.mask(e.isna() | (e == ""), common.NONE_LISTED)
    if missing_experience == "zero":
        d["min_years_experience"] = d["min_years_experience"].fillna(0)
    for c in ["min_years_experience", "region", "industry", "occupation"]:
        bad = d[c].isna() | (d[c].astype("string").str.strip() == "").fillna(True)
        lost[f"no {c}"] = int(bad.sum())
        d = d[~bad]
    code = d["occupation"].astype("string").str.replace("-", "", regex=False)
    d["occupation"] = code.str[:occupation_digits]
    if (d["occupation"].str.len() < occupation_digits).any():
        raise SystemExit(f"Some occupation codes have fewer than {occupation_digits} digits")
    return d, lost


def ordinal(d):
    unknown = set(d["min_education"]) - set(EDU_ORDER)
    if unknown:
        raise SystemExit("Education levels not in Table S8: " + ", ".join(sorted(unknown)))
    return d["min_education"].map({k: i for i, k in enumerate(EDU_ORDER)}).astype(float)


def setup(education, occupation_effects):
    fe = [c for c in FE if (c != "min_education" or education == "dummies") and (c != "occupation" or occupation_effects)]
    num = ["min_years_experience"] + (["education_rank"] if education == "ordinal" else [])
    return num, fe, {"min_education": common.NONE_LISTED}


def demand(d, outcomes, education="dummies", robust=False, panels=PANELS):
    """One logit per outcome and panel, on cells of identical regressors (same estimates as on single postings)."""
    d = d.assign(education_rank=ordinal(d)) if education == "ordinal" else d
    out = []
    for panel, soc in panels.items():
        p = d if soc is None else d[d["occupation"].str[:2] == soc]
        if p.empty:
            print(f"{panel}: no postings, skipped")
            continue
        num, fe, ref = setup(education, soc is None)
        keys = ["AI"] + num + fe
        g = p.groupby(keys, observed=True, sort=False)
        cells = g[outcomes].sum()
        cells["_n"] = g.size()
        cells = cells.reset_index()
        for o in outcomes:
            y, n = cells[o].to_numpy(float), cells["_n"].to_numpy(float)
            keep = common.drop_constant_levels(cells, y, n, fe)
            if not keep.any():
                print(f"{panel}, {o}: the outcome never varies, skipped")
                continue
            X, names = common.design(cells[keep], ["AI"] + num, fe, ref)
            m = common.logit(X, y[keep], n[keep], names, robust="postings" if robust else False)
            out.append({"panel": panel, "outcome": o, "AI": m["b"]["AI"], "AI_se": m["se"]["AI"],
                        "experience": m["b"]["min_years_experience"], "experience_se": m["se"]["min_years_experience"],
                        "intercept": m["b"]["Intercept"], "intercept_se": m["se"]["Intercept"], "N": m["n"],
                        "pseudo_R2": m["pseudo_r2"], "N_left_out_constant_level": int(n[~keep].sum())})
    return pd.DataFrame(out)


def wages(d, skills, education="dummies"):
    d = d[(d["AI"] == 1) & (d["salary"] > 0)]
    d = d.assign(education_rank=ordinal(d)) if education == "ordinal" else d
    num, fe, ref = setup(education, True)
    out = []
    for s in skills:
        if d[s].nunique() < 2:
            print(f"wages, {s}: the skill never varies, skipped")
            continue
        X, names = common.design(d, [s] + num, fe, ref)
        m = common.least_squares(X, np.log(d["salary"].to_numpy(float)), names)
        out.append({"skill": s, "premium": m["b"][s], "premium_se": m["se"][s], "experience": m["b"]["min_years_experience"],
                    "experience_se": m["se"]["min_years_experience"], "intercept": m["b"]["Intercept"],
                    "intercept_se": m["se"]["Intercept"], "R2": m["r2"], "R2_adj": m["r2_adj"], "N": m["n"]})
    return pd.DataFrame(out)


def verdict(b):
    """The match rule fixed in advance: within 4 percent of 0.18, so 0.1728 to 0.1872."""
    return abs(b / 0.18 - 1) <= 0.04 + 1e-12


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flags", required=True)
    ap.add_argument("--start-year", type=int, default=2018)
    ap.add_argument("--end-year", type=int, default=2024)
    ap.add_argument("--missing-experience", choices=["drop", "zero"], default="drop")
    ap.add_argument("--occupation-digits", type=int, default=2, help="digits of the O*NET-SOC code in the occupation effects")
    ap.add_argument("--education", choices=["dummies", "ordinal"], default="dummies")
    ap.add_argument("--se", choices=["classical", "robust"], default="classical")
    ap.add_argument("--no-wages", action="store_true")
    ap.add_argument("--out", required=True, help="folder")
    a = ap.parse_args()
    d = common.read(a.flags, ["AI", "year", "region", "industry", "occupation", "min_years_experience", "min_education"],
                    text=["region", "industry", "occupation", "min_education"])
    d, lost = sample(d, a.start_year, a.end_year, a.missing_experience, a.occupation_digits)
    for k, v in lost.items():
        print(f"left out, {k}: {v}")
    print(f"regression sample: {len(d)} (paper: 4,520,774)")
    comp, subs = common.COMP + [common.ANY["complementary"]], common.SUBS + [common.ANY["substitutable"]]
    s9 = demand(d, comp, a.education, a.se == "robust")
    s9.to_csv(f"{a.out}/table_s9.csv", index=False)
    demand(d, subs, a.education, a.se == "robust", {"All Occupations": None}).to_csv(f"{a.out}/table_s10.csv", index=False)
    if not a.no_wages:
        wages(d, comp, a.education).to_csv(f"{a.out}/table_s11.csv", index=False)
        wages(d, subs, a.education).to_csv(f"{a.out}/table_s12.csv", index=False)
    b = s9.query("panel == 'All Occupations' and outcome == 'Any Complementary Skill'")["AI"].iloc[0]
    print(f"AI role, any complementary skill: {b:.4f} against 0.18 printed: {'match' if verdict(b) else 'no match'}")
