# Improvement of "Complement or Substitute? How AI Increases the Demand for Human Skills" (Mäkelä, Bone, Nanji, Sehrer and Stephany)

arXiv 2412.19754, version 4, 8 June 2026.

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper
by the census project, that goes from job postings and their skills to the paper's regression tables, with tests on made-up files. The code has
never run on the real postings, which are commercial, so no number of the paper is reproduced. Everything is in `improved/`. It holds none of the
authors' files and no postings. The skill lists and printed results in `improved/inputs/` were typed from the paper's tables.

## Where to get the original materials

- **The paper**, with its appendix: https://arxiv.org/abs/2412.19754v4. We found no code or data published for it. Section 2 of the report lists
  the places searched.
- **Job postings with skills**: Lightcast, https://lightcast.io, commercial. The authors had them from the Burning Glass Institute.

## Running

Python 3 with pandas, numpy, scipy and statsmodels. From `improved/`:

    python3 test/run_test.py       # made-up files, under a minute

With the PDF of the paper (this one also needs PyMuPDF):

    python3 code/05_printed_checks.py --pdf 2412.19754v4.pdf --out out/checks.txt --out-points out/figure2_points.csv

The commands for a holder of the postings are in `improved/README.md`, and the files they need in `improved/out/layout.md`.
