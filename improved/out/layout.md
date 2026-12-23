# Files the code expects

CSV or parquet. Several files can be given where the postings are split.

## postings (one row per posting)

| column | content |
|---|---|
| posting_id | unique |
| country | US, UK or ANZ (Australia and New Zealand); a missing column means US |
| year | year posted |
| region | US state; region of the other countries |
| industry | NAICS 2-digit sector |
| occupation | O*NET-SOC code, two digits or more, such as 11 or 11-1021 (groups 11, 13, 41, 43 are used by name) |
| min_years_experience | number, empty when the posting states none |
| min_education | text; empty or "None listed" when the posting states none |
| salary | yearly, empty when not posted (wage regressions only) |
| company | name or id, empty when unknown (company level only) |

## skills (one row per posting and skill)

`posting_id`, `skill` (the vendor's skill name).

## taxonomy (one row per skill, optional)

`skill`, `subcategory` (the vendor's name; the AI skills are those of "Artificial Intelligence and Machine Learning (AI/ML)").
For `00_match_skills.py` also `count`, the number of postings that list the skill.
