"""Optional. The matching step of section S2.A: for each cluster title, the ten skills of the vendor's taxonomy with the
highest cosine similarity, among skills with more than 1,000 postings. The paper prints the result (Tables S5 and S6) and the
authors' decision to include each skill, and 01_flags.py uses the printed lists. The decision itself was made by hand."""
import argparse
import numpy as np
import pandas as pd
import common


def nearest(titles, skills, encode, k=10):
    a, b = (np.asarray(encode(list(x)), float) for x in (titles, skills))
    a, b = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in (a, b))
    s = a @ b.T
    for i, t in enumerate(titles):
        for j in np.argsort(-s[i], kind="stable")[:k]:
            yield t, skills[j], s[i, j]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--taxonomy", required=True)
    ap.add_argument("--lists", default="inputs/skill_lists.csv")
    ap.add_argument("--min-count", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    t = common.read(a.taxonomy, ["skill", "count"], text=["skill"])
    t = t[t["count"] > a.min_count]
    d = pd.DataFrame(nearest(common.COMP + common.SUBS, t["skill"].tolist(), SentenceTransformer("all-mpnet-base-v2").encode),
                     columns=["cluster", "skill", "similarity"])
    p = pd.read_csv(a.lists)
    p["key"] = common.norm(p["skill"])
    d["key"] = common.norm(d["skill"])
    d = d.merge(p[["cluster", "key", "included"]], on=["cluster", "key"], how="left")
    d["in_paper"] = d["included"].notna()
    d.drop(columns="key").to_csv(a.out, index=False)
    print(f"{int(d['in_paper'].sum())} of {len(d)} skills are in Tables S5 and S6")
