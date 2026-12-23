# Improvement report: Complement or substitute? How AI increases the demand for human skills

| | |
|---|---|
| Study | Complement or substitute? How AI increases the demand for human skills |
| Authors | Elina Mäkelä, Matthew Bone, Farah Nanji, Mareike Sehrer and Fabian Stephany, 2026 (first version 2024) |
| Version used | arXiv 2412.19754, version 4, 8 June 2026, https://arxiv.org/abs/2412.19754v4. Page numbers below are those of the PDF file |
| Census score before | 3 of 7: method described in detail; no code or data published |
| Census score after | 4 of 7: code written by the census project for the main number and most other regressions, not run on the vendor's postings; mark "our code" |
| Date | 2026-12-23 |
| Done by | Claude Opus 5.6 (searches, plan, code and checks) and a second Opus 5.6 agent (second check), under the census project's improvement protocol |
| Cost | 5.23 dollars at API list prices: 3.30 for the searches, the code and its checks and 1.93 for the second check and this repository |

## 1. Summary

The paper measures whether job postings for AI roles ask for complementary human skills more often, and we found no code or data published for it. We wrote the code from the paper, from the postings and their skills to its regression tables. The new score means that code exists and has been tested on made-up files; it has never run on the real postings.

## 2. What the authors published

The paper with its appendix (arXiv and Research Square), and nothing else for it. Places searched on 23 December 2026 unless another date is given:

- DataCite, which covers Harvard Dataverse, openICPSR, Zenodo and Dryad: nothing. Zenodo and Hugging Face, by title words: nothing.
- GitHub: nothing for the title or the method. The accounts of Matthew Bone, Fabian Stephany and Elina Mäkelä hold data files of two other papers and nothing of this one. No account was found for the other two authors.
- The Oxford Internet Institute's page of Fabian Stephany: the paper is listed, with no code or data. His own site did not answer.
- The Institute for New Economic Thinking's pages of the paper and of two authors (22 December): no code or data.
- Web search: the paper's own pages.
- OSF refuses automated requests and was not searched.

## 3. What was improved

- The flags (`code/01_flags.py`). An AI role lists at least one AI skill. A posting asks for a complementary skill when it lists at least one skill that the authors include (54 entries in seven clusters, 53 different skills). `inputs/skill_lists.csv` holds the lists of Tables S5 to S7, which the paper gives only as images.
- The main number (`code/02_internal.py`). The logit of Table S9, for all occupations and four groups, and those of Table S10. The same script has the wage regressions of Tables S11 and S12.
- The spillover regressions (`code/03_external.py`). Tables S13 and S14: skills asked for in other postings of companies, industries and regions with more AI roles.
- Figure 1, upper panel (`code/04_odds.py`), and the matching of skills to clusters (`code/00_match_skills.py`), which is optional because the paper prints its result.
- Targets (`inputs/printed_tables.csv`, `out/figure2_points.csv`). The printed coefficients of Tables S9 to S13 and the 39 points drawn in Figure 2.

## 4. How it was checked

- The test on made-up files: 29 checks pass (`test/RESULT.txt`). They compare each step with a second calculation or with the statsmodels package, and recover a planted effect. The first run of the test found an error in the optional robust standard errors, now fixed. We also put 12 errors into the code on purpose. The test caught 10. One of the two others cannot change a result, and a check was added for the other. The second check planted 24 more. The test caught 21, and checks were added that catch the other three.
- Speed: one logit on a made-up file of 4.5 million rows takes under ten seconds and 3 GB of memory.
- The skill lists: every name, count and inclusion flag was compared with a machine reading of the page images.
- Figure 2 against Table S9 (`out/checks.txt`): all 39 drawn points agree within rounding and one pixel. The main number is drawn at 0.175 and printed as 0.18.
- Other printed numbers against each other: 5 checks, no disagreement.
- A second agent wrote the main regression again from the paper alone, with its own copy of the skill list. On made-up files the flags are identical, and the coefficient, standard error, sample size and pseudo R2 agree under three sets of settings.
- The second check read the lists and tables again against the page images and found no difference. It also added a setting for the digits of the occupation code.

## 5. What it does not do

- It does not reproduce any number of the paper. A holder of the postings can compare the sample size first (4,520,774), then the coefficient on AI roles for any complementary skill (0.18). A match is a result within 4 percent of 0.18.
- It does not cover the salary histograms, the slopes of Figure 3, the robustness checks on random sets of skills, or section S5, where the paper adds the number of skills per posting as a control.
- The script that matches skills to clusters was tested with made-up vectors only, not with the language model the paper names.

## 6. Choices the paper does not state

The full list is in `out/choices.tsv`. The ones that matter most:

- The paper starts from 9,998,342 postings, and the regression has 4,520,774 (pages 3 and 30). It does not say why. We leave out postings that state no minimum experience, and the printed count is the test of that.
- The sample ends in 2024 in the main text (page 3) and in part of the appendix (page 26), and in 2023 in two other places of the appendix (pages 14 and 25). The default is 2024.
- The AI skills are the vendor's whole subcategory without the two generic ones (pages 4 and 21). The paper prints only those with 200 postings or more, and a switch uses these alone.
- Regions are states, industries are two-digit sectors and occupations are two-digit groups. The paper does not say so for the regression. The numbers of regions and industries in Table S13 (page 34) fit. The code takes the region and industry as given in the file, and `--occupation-digits` changes the occupation groups.
- Table S13 ticks industry effects for all three levels, and Table S8 (page 25) names the company level only. A switch leaves them out.
- The standard errors are not described.

The axis of Figure 2 (page 11) labels the coefficient a percent change. It is a change in log odds: 0.18 means odds about 20 percent higher.

## 7. How to get the data

- Job postings with skills: Lightcast, https://lightcast.io, commercial. The authors had them from the Burning Glass Institute. Not obtained.

This repository holds no data of the vendor. `out/layout.md` gives the files and columns the code expects.

## 8. How to run it

Python 3 with pandas, numpy, scipy, statsmodels and PyMuPDF. Run with Python 3.11.11, pandas 2.2.3, numpy 1.26.4, scipy 1.13.1 and statsmodels 0.14.6.

From the folder `improved/`:

```
python3 test/run_test.py
python3 code/05_printed_checks.py --pdf 2412.19754v4.pdf --out out/checks.txt --out-points out/figure2_points.csv
```

The first needs no data and takes under a minute. The second needs the PDF of the paper, which is public (address in `inputs/SOURCES.tsv`). The commands for the postings are in `improved/README.md`.

## 9. Files

- The authors published no code or data that we found, so the original material is the paper.
- improved/ (the files of this work): `README.md`; `code/`, the scripts; `test/`, the test and its result; `inputs/`, the lists and tables transcribed from the paper, with addresses and checksums; `out/`, the choices, the input layout, the points of Figure 2 and the checks.
