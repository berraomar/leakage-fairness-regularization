# Analytical cohort

`cohort.csv` contains 15,755 students, one per row. It is derived from the [HSLS:09 Base Year to Second Follow-up Public-Use Data File](https://nces.ed.gov/use-work/dataset/hsls09-base-year-second-follow-public-use-data-file) of the National Center for Education Statistics (NCES). The script that extracted the cohort from the NCES file is not part of this repository.

| Column | Meaning | Missing |
|---|---|---:|
| `STU_ID` | Student identifier in the public-use file | 0 |
| `X1TXMTSCOR` | Mathematics achievement | 0 |
| `X1MTHEFF` | Mathematics self-efficacy | 1,845 |
| `X1MTHINT` | Interest in mathematics | 2,085 |
| `X1SCHOOLBEL` | Sense of school belonging | 520 |
| `X1SEX` | Sex | 0 |
| `X1RACE` | Race and ethnicity | 0 |
| `X1SES` | Socioeconomic status, the sensitive attribute | 0 |
| `Y` | 1 if enrolled in postsecondary education by February 2016, otherwise 0 | 0 |
| `weight` | Survey weight `W4W1STU` | 0 |
| `split` | `train` (9,453), `validation` (3,151) or `test` (3,151) | 0 |

Category codes are listed in Section 2.2 of the [notebook](../hsls_eqodds.ipynb) and in the [NCES codebook](https://nces.ed.gov/surveys/hsls09/pdf/2011328_2.pdf). The [NCES data file documentation](https://nces.ed.gov/pubs2018/2018140.pdf) describes the survey weights.

NCES public-use data are intended for statistical purposes. Do not attempt to identify students or schools.
