"""Made-up files with planted effects, written to a temporary folder and deleted. Only "passed" or "failed" is kept."""
import importlib.util
import os
import subprocess
import sys
import tempfile
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import common


def load(name):
    s = importlib.util.spec_from_file_location("m" + name[:2], os.path.join(ROOT, "code", name + ".py"))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m00, m01, m02, m03, m04 = (load(n) for n in ("00_match_skills", "01_flags", "02_internal", "03_external", "04_odds"))
R = []


def check(name, ok):
    R.append(("passed" if ok else "failed") + "\t" + name)
    print(R[-1])


def close(a, b, t=1e-6):
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=t, atol=t))


rng = np.random.default_rng(1)
lists = pd.read_csv(os.path.join(ROOT, "inputs", "skill_lists.csv"))
EDU = m02.EDU_ORDER
PLANTED = 0.6


def make(n):
    """Postings and skills. The planted log-odds effect of an AI role is on Problem Solving, the only complementary skill used
    apart from decoys that must not count."""
    d = pd.DataFrame({"posting_id": [f"p{i}" for i in range(n)], "country": rng.choice(["US", "UK"], n, p=[.8, .2]),
                      "year": rng.integers(2018, 2025, n), "region": rng.choice(list("ABCDE"), n),
                      "industry": rng.choice(["11", "23", "51", "62"], n), "occupation": rng.choice(["11", "13", "15", "41", "43"], n),
                      "min_years_experience": rng.choice([np.nan, 0, 1, 2, 5, 8], n),
                      "min_education": rng.choice(EDU[1:] + [""], n), "company": rng.choice([f"c{i}" for i in range(150)], n)})
    ai = rng.random(n) < 0.08 + 0.1 * (d["industry"] == "51")
    e = -0.8 + PLANTED * ai + 0.05 * d["min_years_experience"].fillna(0) + 0.3 * (d["industry"] == "51") + 0.1 * (d["year"] - 2018)
    y = rng.random(n) < 1 / (1 + np.exp(-e))
    d["salary"] = np.where(rng.random(n) < .7, np.exp(10.7 + 0.2 * y + 0.1 * d["min_years_experience"].fillna(0) + rng.normal(0, .2, n)), np.nan)
    s = []
    for mask, skill in [(ai, "Deep Learning"), (ai & (rng.random(n) < .3), "deep learning "), (y, "Problem Solving"),
                        (rng.random(n) < .2, "Machine Learning"), (rng.random(n) < .2, "Confidentiality"),
                        (rng.random(n) < .1, "Rare Vendor AI Skill"), (rng.random(n) < .3, "Bookkeeping"), (rng.random(n) < .1, "Foreign Language"),
                        (rng.random(n) < .1, "Report Analysis"), (rng.random(n) < .2, "Customer Service")]:
        s.append(pd.DataFrame({"posting_id": d["posting_id"][mask], "skill": skill}))
    return d, pd.concat(s, ignore_index=True), ai, y


P, S, AI, Y = make(40000)
tax = pd.DataFrame({"skill": ["Deep Learning", "Machine Learning", "Artificial Intelligence", "Rare Vendor AI Skill", "Bookkeeping"],
                    "subcategory": ["Artificial Intelligence and Machine Learning (AI/ML)"] * 4 + ["Other"]})
F, absent = m01.build(P, S, lists)
check("01 AI roles come from printed AI skills, and Machine Learning alone does not count", (F["AI"] == AI.astype(int)).all())
check("01 an excluded skill (Confidentiality) does not count, an included one does", F["Ethics"].sum() == 0 and (F["Analytical Thinking"] == Y.astype(int)).all())
check("01 the any flags are the union of the clusters", (F["Any Complementary Skill"] == F[common.COMP].any(axis=1).astype(int)).all()
      and (F["Any Substitutable Skill"] == F[common.SUBS].any(axis=1).astype(int)).all() and F["Resilience"].sum() == 0)
G, _ = m01.build(P, S, lists, tax)
rare = P["posting_id"].isin(S.loc[S["skill"] == "Rare Vendor AI Skill", "posting_id"])
check("01 the vendor's subcategory adds the AI skills that Table S7 does not print", (G["AI"] == (AI | rare).astype(int)).all())
check("01 printed skills not found are listed", "critical thinking" in absent and "problem solving" not in absent)

D, lost = m02.sample(F)
check("02 the sample: United States, 2018 to 2024, experience stated", len(D) == ((P["country"] == "US") & P["min_years_experience"].notna()).sum()
      and lost["no min_years_experience"] > 0 and (D["min_education"] == common.NONE_LISTED).any())

try:
    m02.sample(F.assign(occupation="11"), occupation_digits=3)
    short = False
except SystemExit:
    short = True
Q = F.assign(occupation=F["occupation"] + "-" + np.where(np.arange(len(F)) % 2, "1021", "2031"))
check("02 occupation codes: two digits by default, three on request, and too short a code stops", short and m02.sample(Q)[0]["occupation"].equals(D["occupation"])
      and m02.sample(Q, occupation_digits=3)[0]["occupation"].nunique() == 2 * D["occupation"].nunique())


def full(d, first, fe=("min_education", "year", "region", "industry", "occupation")):
    x = [d[[first, "min_years_experience"]].astype(float)]
    for c in fe:
        z = pd.get_dummies(d[c].astype(str), prefix=c, dtype=float)
        x.append(z.drop(columns=f"{c}_{common.NONE_LISTED}" if c == "min_education" else z.columns[0]))
    return sm.add_constant(pd.concat(x, axis=1))


any_c = "Any Complementary Skill"
t9 = m02.demand(D, [any_c]).set_index("panel")
ref = sm.Logit(D[any_c].astype(float), full(D, "AI")).fit(disp=0)
r = t9.loc["All Occupations"]
check("02 logit on cells equals statsmodels on single postings (coefficients, errors, pseudo R2, N)",
      close([r["AI"], r["AI_se"], r["experience"], r["intercept"], r["intercept_se"], r["pseudo_R2"], r["N"]],
            [ref.params["AI"], ref.bse["AI"], ref.params["min_years_experience"], ref.params["const"], ref.bse["const"], ref.prsquared, ref.nobs]))
check("02 the planted effect is inside its interval", abs(r["AI"] - PLANTED) < 3 * r["AI_se"])
sub = D[D["occupation"] == "41"]
ref = sm.Logit(sub[any_c].astype(float), full(sub, "AI", ("min_education", "year", "region", "industry"))).fit(disp=0)
check("02 an occupation panel has no occupation effects and equals statsmodels", close([t9.loc["Sales & Related", "AI"], t9.loc["Sales & Related", "AI_se"]], [ref.params["AI"], ref.bse["AI"]]))
Q3 = m02.sample(Q, occupation_digits=3)[0]
ref = sm.Logit(Q3[any_c].astype(float), full(Q3, "AI")).fit(disp=0)
r3 = m02.demand(Q3, [any_c]).set_index("panel")
check("02 three-digit occupation effects equal statsmodels, and the panels keep their postings", close([r3.loc["All Occupations", "AI"], r3.loc["All Occupations", "AI_se"]], [ref.params["AI"], ref.bse["AI"]])
      and r3["N"].equals(t9["N"]) and close(r3.loc["Sales & Related", "AI"], t9.loc["Sales & Related", "AI"]))
ref = sm.Logit(D[any_c].astype(float), full(D, "AI")).fit(disp=0, cov_type="HC0")
rob = m02.demand(D, [any_c], robust=True, panels={"All Occupations": None}).iloc[0]
check("02 robust errors equal statsmodels", close([rob["AI"], rob["AI_se"]], [ref.params["AI"], ref.bse["AI"]]))
d2 = D.assign(education_rank=m02.ordinal(D))
x = full(D, "AI", ("year", "region", "industry", "occupation")).assign(education_rank=d2["education_rank"])
ref = sm.Logit(D[any_c].astype(float), x).fit(disp=0)
check("02 education as one ordered number equals statsmodels", close(m02.demand(D, [any_c], "ordinal", panels={"All Occupations": None})["AI"], ref.params["AI"]))
w = D[(D["AI"] == 1) & (D["salary"] > 0)]
ref = sm.OLS(np.log(w["salary"]), full(w, any_c)).fit()
r = m02.wages(D, [any_c]).iloc[0]
check("02 wage regression equals statsmodels", close([r["premium"], r["premium_se"], r["R2"], r["R2_adj"], r["N"]], [ref.params[any_c], ref.bse[any_c], ref.rsquared, ref.rsquared_adj, ref.nobs]))
D3 = pd.concat([D, D.iloc[:30].assign(region="Z", **{any_c: 1})])
check("02 a region where the outcome never varies is left out and counted", m02.demand(D3, [any_c], panels={"All Occupations": None}).iloc[0][["N_left_out_constant_level", "N"]].tolist() == [30, len(D)])
check("02 the match rule takes 0.1730 and 0.1870, refuses 0.1725, 0.1880 and 0.195", all(map(m02.verdict, (.173, .187))) and not any(map(m02.verdict, (.1725, .188, .195))))

U = F[F["country"] == "US"]
for level in ("company", "industry", "region"):
    c = m03.cells(U, level)
    g = U.groupby([level, "year"])
    hand = g.apply(lambda q: pd.Series({"a": q["AI"].mean(), "b": q.loc[q["AI"] == 0, any_c].mean()}), include_groups=False).reset_index()
    j = c.merge(hand, on=[level, "year"])
    check(f"03 {level} cells: AI share and skill share in other postings equal a second count", len(j) == len(c) and close(j["ai_share"], j["a"]) and close(j["complementary"], j["b"]))
    u = c[c["ai"] >= 1]
    x = pd.DataFrame({"ai_share": u["ai_share"], "total": u["n"].astype(float)})
    for k in ["year"] + (["industry"] if level != "region" else []):
        x = pd.concat([x, pd.get_dummies(u[k].astype(str), prefix=k, dtype=float).iloc[:, 1:]], axis=1)
    ref = sm.GLM(u["complementary"], sm.add_constant(x), family=sm.families.Binomial()).fit(cov_type="HC0")
    r = m03.estimate(c, level).iloc[0]
    ame = (ref.params["ai_share"] * ref.mu * (1 - ref.mu)).mean()
    check(f"03 {level} level: fractional logit, robust errors and marginal effect equal statsmodels", close([r["coefficient"], r["se"], r["marginal_effect"]], [ref.params["ai_share"], ref.bse["ai_share"], ame], 1e-5))
one = pd.DataFrame({"company": ["a"] * 5 + ["b"], "year": [2018] * 3 + [2019] * 2 + [2018], "industry": ["11", "51", "51", "51", "11", pd.NA],
                    "AI": 0, **{v: 0 for v in common.ANY.values()}})
got = m03.cells(one, "company")
check("03 a company has its most common industry, and one with no industry is left out", got["company"].tolist() == ["a", "a"] and got["industry"].tolist() == ["51", "51"])
few = m03.cells(F.iloc[:6000], "company")
u = m03.estimate(few, "company", x="any_ai").iloc[0]
v = few.assign(total=few["n"].astype(float))
x = sm.add_constant(pd.concat([v[["any_ai", "total"]]] + [pd.get_dummies(v[k].astype(str), prefix=k, dtype=float).iloc[:, 1:] for k in ("year", "industry")], axis=1))
ref = sm.GLM(v["complementary"], x, family=sm.families.Binomial()).fit(cov_type="HC0")
gap = (ref.predict(x.assign(any_ai=1.0)) - ref.predict(x.assign(any_ai=0.0))).mean()
check("03 extensive margin equals statsmodels, companies with no AI role included", (few["ai"] == 0).any() and u["N"] == len(few) and close([u["coefficient"], u["marginal_effect"]], [ref.params["any_ai"], gap], 1e-5))

q = m04.ratios(F).set_index("year").loc[2020, "Analytical Thinking"]
z = F[F["year"] == 2020]
a, b = (z.loc[z["AI"] == k, "Analytical Thinking"].mean() for k in (1, 0))
check("04 both forms of the ratio equal a second calculation", close([q, m04.ratios(F, "odds").set_index("year").loc[2020, "Analytical Thinking"]], [a / b, a / (1 - a) / (b / (1 - b))]))
vec = {"t": [1, 0], "a": [2, .1], "b": [0, 1], "c": [1, 1]}
check("00 closest skills come in the order of their cosine", [s for _, s, _ in m00.nearest(["t"], ["a", "b", "c"], lambda l: [vec[i] for i in l], 2)] == ["a", "c"])

with tempfile.TemporaryDirectory() as t:
    def put(d, name):
        with open(f"{t}/{name}", "w") as f:
            f.write(common.BANNER + "\n")
            d.to_csv(f, index=False)
    for k, part in enumerate((P.iloc[:20000], P.iloc[20000:])):
        put(part, f"p{k}.csv")
        put(S[S["posting_id"].isin(part["posting_id"])], f"s{k}.csv")
    put(tax, "tax.csv")

    def run(*c):
        z = subprocess.run([sys.executable, *c], cwd=ROOT, capture_output=True, text=True)
        if z.returncode:
            print(z.stderr[-1500:])
        return z.returncode == 0
    base = ["code/01_flags.py", "--postings", f"{t}/p0.csv", f"{t}/p1.csv", "--skills", f"{t}/s0.csv", f"{t}/s1.csv"]
    ok = run(*base, "--ai-skills", "printed", "--out", f"{t}/f.csv") and run(*base, "--taxonomy", f"{t}/tax.csv", "--out", f"{t}/f.parquet")
    ok = ok and run("code/02_internal.py", "--flags", f"{t}/f.csv", "--out", t)
    check("the whole chain from two pairs of files gives the same estimate", ok and close(pd.read_csv(f"{t}/table_s9.csv").query("panel == 'All Occupations' and outcome == @any_c")["AI"], t9.loc["All Occupations", "AI"]))
    check("every switch runs", all(run(*c) for c in [
        ("code/02_internal.py", "--flags", f"{t}/f.parquet", "--end-year", "2023", "--missing-experience", "zero", "--education", "ordinal", "--se", "robust", "--no-wages", "--out", t),
        ("code/03_external.py", "--flags", f"{t}/f.csv", "--out", t),
        ("code/03_external.py", "--flags", f"{t}/f.parquet", "--total", "log", "--no-industry-effects", "--se", "classical", "--min-ai", "2", "--out", t),
        ("code/04_odds.py", "--flags", f"{t}/f.csv", "--form", "odds", "--out", f"{t}/o.csv")]))
    ok = run("code/04_odds.py", "--flags", f"{t}/f.csv", "--out", f"{t}/o.csv")
    check("04 the script uses the United States only", ok and close(pd.read_csv(f"{t}/o.csv")["Analytical Thinking"], m04.ratios(U)["Analytical Thinking"]))

with open(os.path.join(ROOT, "test", "RESULT.txt"), "w") as f:
    f.write("\n".join(R) + "\n")
sys.exit(any(x.startswith("failed") for x in R))
