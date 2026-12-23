"""Checks that need only the paper's PDF: the points drawn in Figure 2 against Table S9, and printed numbers against each
other. Nothing here is estimated from postings."""
import argparse
import hashlib
import fitz
import numpy as np
import pandas as pd

SHA = "5080bec6c4aa1cf7f66f2f40051e4e84155a6cf274ef873574bf7638b5b45173"
DOWN = ["Any Complementary Skill", "Self-Efficiency", "Working with Others", "Ethics", "Technical Proficiency", "Resilience",
        "Digital Literacy", "Analytical Thinking"]        # order in Figure 2, top to bottom
LINES = []


def say(ok, text):
    LINES.append(f"{ok}\t{text}")


def image(doc, page, size):
    for i in doc[page - 1].get_images():
        x = fitz.Pixmap(doc, i[0])
        if (x.width, x.height) == size:
            return np.frombuffer(x.samples, np.uint8).reshape(x.height, x.width, x.n)[..., :3].astype(int)
    raise SystemExit(f"No image of size {size} on page {page}")


def runs(mask, gap=3):
    i = np.flatnonzero(mask)
    return np.split(i, np.flatnonzero(np.diff(i) > gap) + 1) if len(i) else []


def panel(im, left, right, top, bottom, step):
    """Markers of one panel in data units, with the half-width of the drawn interval and the size of a pixel."""
    p = im[top:bottom, left:right]
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    marks = ((r > 200) & (g < 60) & (b < 60)) | ((g > 90) & (r < 60) & (b < 60))
    # vertical grid lines: columns that are not white on nearly every row
    pos = np.array([x.mean() for x in runs((p.min(2) < 251).mean(0) > 0.9, 1)])
    if len(pos) != 5 or np.ptp(np.diff(pos)) > 2:
        raise SystemExit("Expected five evenly spaced grid lines")
    zero, unit = pos[2], (pos[4] - pos[0]) / 4 / step              # two lines on each side of zero
    out = []
    for y in runs(marks.any(1)):
        if len(y) < 4:
            continue
        c = np.argwhere(marks[y[0]:y[-1] + 1])
        x, mid = c[:, 1].mean(), int(round(y.mean()))
        dark = np.flatnonzero((p[mid - 1:mid + 2].max(2) < 110).any(0))
        half = (dark.max() - dark.min()) / 2 / unit if len(dark) else np.nan
        out.append((y.mean() + top, (x - zero) / unit, half))
    return out, 1 / unit


def names_for(points, first, last):
    """Row names from height: 9 equally spaced rows, the second of which is the dashed line."""
    rows = [DOWN[0], None] + DOWN[1:]
    return [rows[int(round((y - first) / (last - first) * 8))] for y, _, _ in points]


ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--pdf", required=True)
ap.add_argument("--printed", default="inputs/printed_tables.csv")
ap.add_argument("--out", required=True)
ap.add_argument("--out-points", required=True)
a = ap.parse_args()
if hashlib.sha256(open(a.pdf, "rb").read()).hexdigest() != SHA:
    raise SystemExit("This is not version 4 of the paper as read here")
doc = fitz.open(a.pdf)
T = pd.read_csv(a.printed)
s9 = T[T["table"] == "S9"].set_index(["panel", "column"])

# Figure 2 against Table S9
big, small = image(doc, 11, (2048, 1775)), image(doc, 11, (1080, 1080))
found = []
for name, (im, box, step, first, last) in {
        "All Occupations": (big, (450, 1908, 225, 1620), 0.1, 302, 1545),
        "Management": (small, (123, 513, 66, 445), 0.5, 89, 422),
        "Business & Financial Operations": (small, (663, 1053, 66, 445), 0.5, 89, 422),
        "Sales & Related": (small, (123, 513, 546, 925), 0.5, 569.5, 902.5),
        "Office & Administration Support": (small, (663, 1053, 546, 925), 0.5, 569.5, 902.5)}.items():
    pts, pixel = panel(im, *box, step)
    for col, (y, v, half) in zip(names_for(pts, first, last), pts):
        t = s9.loc[(name, col)]
        found.append({"panel": name, "column": col, "drawn": v, "drawn_half_interval": half, "pixel": pixel,
                      "printed": t["coefficient"], "printed_se": t["se"]})
F = pd.DataFrame(found)
F.round(4).to_csv(a.out_points, index=False)
F["ok"] = (F["drawn"] - F["printed"]).abs() <= 0.005 + F["pixel"]
say("agrees" if F["ok"].all() else "DIFFERS", f"Figure 2 against Table S9: {int(F['ok'].sum())} of {len(F)} drawn points within rounding plus one pixel"
    + "".join(f"; {r.panel}, {r.column}: {r.drawn:.3f} drawn, {r.printed:.2f} printed" for r in F[~F["ok"]].itertuples()))
m = F[(F["panel"] == "All Occupations") & (F["column"] == DOWN[0])].iloc[0]
say("agrees" if round(m["drawn"], 2) == 0.18 else "DIFFERS", f"The main number: {m['drawn']:.4f} drawn (one pixel is {m['pixel']:.4f}), 0.18 printed")
h = F[F["drawn_half_interval"].notna() & (F["panel"] == "All Occupations") & (F["column"] != "Technical Proficiency")]
se = h["drawn_half_interval"] / 1.96
say("agrees" if ((se - h["printed_se"]).abs() <= 0.005 + h["pixel"]).all() else "DIFFERS",
    "First panel of Figure 2: the drawn intervals are 1.96 times the printed standard errors, within rounding "
    f"(main number: {m['drawn_half_interval'] / 1.96:.4f} drawn, {m['printed_se']:.2f} printed)")

# Stars of Table S9: can they follow from coefficient and standard error, given rounding?
bad = []
for r in T[T["table"].isin(["S9", "S10", "S11", "S12", "S13"])].itertuples():
    lo, hi = max(abs(r.coefficient) - 0.005, 0) / (r.se + 0.005), (abs(r.coefficient) + 0.005) / max(r.se - 0.005, 1e-9)
    cut = [0, 1.645, 1.96, 2.576, np.inf]
    if hi < cut[r.stars] or lo >= cut[r.stars + 1]:
        bad.append(f"{r.table}, {r.panel}, {r.column}: {r.coefficient} ({r.se}), {r.stars} stars")
n = int(T["table"].isin(["S9", "S10", "S11", "S12", "S13"]).sum())
say("agrees" if not bad else "DIFFERS", f"Stars against coefficient and standard error: {n - len(bad)} of {n} possible given rounding" + "".join("; " + b for b in bad))

# Sample sizes
N = s9.xs(DOWN[0], level="column")["N"]
rest = N.drop("All Occupations").sum()
say("agrees" if rest <= N["All Occupations"] else "DIFFERS", f"Table S9: the four occupation groups add up to {rest:,.0f} postings, below the {N['All Occupations']:,.0f} of all occupations")
L = pd.read_csv(a.printed.replace("printed_tables", "skill_lists"))
top = L[(L["type"] == "ai") & L["included"]]["count"].sum()
say("note", f"Table S7: the included AI skills with 200 postings or more are listed {top:,} times, so they mark at most that many AI roles")
say("note", f"N of Table S9 over the postings of the sample: {N['All Occupations'] / 9998342:.3f}. The paper does not say why the rest leave. Our default: they state no minimum experience")

# Table S13
E = T[T["table"] == "S13"].copy()
E["ratio"] = E["marginal"] / E["coefficient"]
say("agrees" if E["ratio"].between(0, 0.25).all() else "DIFFERS",
    f"Table S13: marginal effect over coefficient is the average of p(1 - p), which cannot exceed 0.25: {E['ratio'].min():.3f} to {E['ratio'].max():.3f} in {len(E)} columns")
u = E[E["panel"].str.startswith("US") & (E["column"] == "complementary")].set_index("panel")["N"]
say("agrees" if 6 * 51 < u["US region"] <= 7 * 51 else "DIFFERS",
    f"Table S13: {u['US region']:.0f} US region-years. If the regions are the 51 of Table S1, six years give at most 306 and seven at most 357, so the years are 2018 to 2024")
say("agrees" if u["US industry"] <= 7 * 20 else "DIFFERS",
    f"Table S13: {u['US industry']:.0f} US industry-years. The 20 NAICS sectors give 140 in seven years")

with open(a.out, "w") as f:
    f.write("\n".join(LINES) + "\n")
print("\n".join(LINES))
