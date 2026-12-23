"""Figure 1 (upper panel) and Figure S2: how much more often AI roles ask for each skill cluster than other roles, by year.
The paper calls it an odds ratio and describes it as the probability in AI roles relative to non-AI roles."""
import argparse
import pandas as pd
import common


def ratios(d, form="probability"):
    s = d.groupby(["year", "AI"])[common.COMP + common.SUBS].mean()
    if form == "odds":
        s = s / (1 - s)
    return (s.xs(1, level="AI") / s.xs(0, level="AI")).reset_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flags", required=True)
    ap.add_argument("--form", choices=["probability", "odds"], default="probability")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = common.read(a.flags, ["AI", "year"], text=["country"])
    if "country" in d:
        d = d[d["country"].fillna("US") == "US"]
    ratios(d, a.form).to_csv(a.out, index=False)
