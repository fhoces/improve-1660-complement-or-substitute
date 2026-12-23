"""Postings and their skills to one row per posting with 0/1 flags: AI role, 7 complementary and 4 substitutable clusters, and
any of each. A posting has a cluster when it lists at least one included skill of it (section S2.A). An AI role lists at least
one AI skill other than "Artificial Intelligence" and "Machine Learning" (section S2.B)."""
import argparse
import pandas as pd
import common


def build(postings, skills, lists, taxonomy=None, subcategory="Artificial Intelligence and Machine Learning (AI/ML)"):
    """Returns the flags and the printed skills not found in the data."""
    if postings["posting_id"].duplicated().any():
        raise SystemExit("A posting_id appears twice")
    lists = lists[lists["included"]].assign(key=lambda d: common.norm(d["skill"]))
    if taxonomy is None:
        ai = set(lists.loc[lists["type"] == "ai", "key"])
    else:
        ai = set(common.norm(taxonomy.loc[common.norm(taxonomy["subcategory"]) == subcategory.lower(), "skill"]))
        if not ai:
            raise SystemExit(f"No skill has the subcategory {subcategory}")
        ai -= set(common.AI_EXCLUDED)
    key = common.norm(skills["skill"])
    if not skills["posting_id"].isin(postings["posting_id"]).all():
        raise SystemExit("A skill row has no posting")
    out = postings.reset_index(drop=True)
    for name, wanted in [("AI", ai)] + [(c, set(lists.loc[(lists["cluster"] == c) & (lists["type"] != "ai"), "key"]))
                                        for c in common.COMP + common.SUBS]:
        out[name] = out["posting_id"].isin(skills.loc[key.isin(wanted), "posting_id"]).astype("int8")
    out[common.ANY["complementary"]] = out[common.COMP].max(axis=1)
    out[common.ANY["substitutable"]] = out[common.SUBS].max(axis=1)
    expected = set(lists.loc[lists["type"] != "ai", "key"]) | (ai if taxonomy is None else set())
    return out, sorted(expected - set(key))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--postings", nargs="+", required=True)
    ap.add_argument("--skills", nargs="+", required=True, help="same order as --postings")
    ap.add_argument("--lists", default="inputs/skill_lists.csv")
    ap.add_argument("--ai-skills", choices=["subcategory", "printed"], default="subcategory",
                    help="the vendor's whole AI/ML subcategory (needs --taxonomy), or the 85 skills printed in Table S7")
    ap.add_argument("--taxonomy")
    ap.add_argument("--out", required=True, help=".parquet or .csv")
    a = ap.parse_args()
    if len(a.postings) != len(a.skills):
        raise SystemExit("Give one skills file per postings file")
    if a.ai_skills == "subcategory" and not a.taxonomy:
        raise SystemExit("--ai-skills subcategory needs --taxonomy")
    lists = pd.read_csv(a.lists)
    tax = common.read(a.taxonomy, ["skill", "subcategory"], text=["skill", "subcategory"]) if a.ai_skills == "subcategory" else None
    parts, absent = [], None
    for p, s in zip(a.postings, a.skills):
        f, m = build(common.read(p, ["posting_id", "year"], text=["posting_id", "country", "region", "industry", "occupation",
                                                                 "min_education", "company"]),
                     common.read(s, ["posting_id", "skill"], text=["posting_id", "skill"]), lists, tax)
        parts.append(f)
        absent = set(m) if absent is None else absent & set(m)
    d = pd.concat(parts, ignore_index=True)
    if d["posting_id"].duplicated().any():
        raise SystemExit("A posting_id appears in two files")
    d.to_parquet(a.out, index=False) if a.out.endswith(".parquet") else d.to_csv(a.out, index=False)
    print(f"{len(d)} postings (paper: 9,998,342 for the United States), {int(d['AI'].sum())} AI roles")
    print("Printed skills not found in the data:", ", ".join(sorted(absent)) or "none")
