# Code for "Complement or substitute? How AI increases the demand for human skills"

The study is arXiv 2412.19754, version 4 (8 June 2026). We found no code or data published for it. This code was written from
the paper by an Opus 5.6 agent of the census project. It cannot reproduce the paper here: it needs Lightcast's job postings,
which are commercial. See [the report](../IMPROVEMENT-REPORT.md).

## Scripts (code/)

- `01_flags.py`: from postings and skills to 0/1 flags (AI role, 7 complementary and 4 substitutable clusters, any of each).
- `02_internal.py`: Tables S9 to S12. The main number is in Table S9.
- `03_external.py`: Tables S13 and S14.
- `04_odds.py`: Figure 1, upper panel, and Figure S2.
- `05_printed_checks.py`: reads the points of Figure 2 and checks printed numbers against each other. No postings needed.
- `00_match_skills.py`: optional, the matching of skills to clusters. The paper prints its result, which `01_flags.py` uses. Never run with the language model it names.
- `common.py`: helpers.

## How to run

Without the postings, from this folder (the second command needs the PDF of `inputs/SOURCES.tsv`):

    python3 test/run_test.py
    python3 code/05_printed_checks.py --pdf 2412.19754v4.pdf --out out/checks.txt --out-points out/figure2_points.csv

With the postings, in the layout of `out/layout.md`:

    mkdir -p results
    python3 code/01_flags.py --postings p1.parquet p2.parquet --skills s1.parquet s2.parquet --taxonomy taxonomy.csv --out flags.parquet
    python3 code/02_internal.py --flags flags.parquet --out results
    python3 code/03_external.py --flags flags.parquet --out results
    python3 code/04_odds.py --flags flags.parquet --out results/figure1.csv

Run with Python 3.11.11, pandas 2.2.3, numpy 1.26.4, scipy 1.13.1. The test also needs statsmodels 0.14.6, the checks PyMuPDF,
parquet files pyarrow, `00_match_skills.py` sentence-transformers. One logit on 4.5 million rows takes about 3 GB of memory.

## Switches

- 01: `--ai-skills subcategory|printed`.
- 02: `--start-year`, `--end-year`, `--missing-experience drop|zero`, `--occupation-digits`, `--education dummies|ordinal`, `--se classical|robust`, `--no-wages`.
- 03: `--start-year`, `--end-year`, `--total count|log|none`, `--no-industry-effects`, `--se robust|classical`, `--min-ai`.
- 04: `--form probability|odds`.

Every choice the paper does not settle is in `out/choices.tsv`.

## Data

- The postings: Lightcast, supplied to the authors by the Burning Glass Institute.
- The paper: https://arxiv.org/abs/2412.19754v4
- `inputs/skill_lists.csv` and `inputs/printed_tables.csv`: transcribed from the paper's Tables S5 to S7 and S9 to S13.

## Test

`test/run_test.py` makes made-up files, runs the scripts, writes only "passed" or "failed" to `test/RESULT.txt`, and deletes the
files. No number from them is a result.
