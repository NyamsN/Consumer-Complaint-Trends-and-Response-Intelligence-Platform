# Data-quality summary

Source: `Consumer_Complaints.xlsx` (worksheet `Data`) and `ConsumerComplaints_DataDictionary.csv`, supplied by AnalystLab Africa. The original file is never modified (asserted in the notebook).

## Brief's ten preparation requirements
| # | Requirement | Result | Where |
|---|---|---|---|
| 1 | Inspect structure and types | 62,516 rows × 12 columns; one integer ID, two datetime, nine text columns; all 12 columns match the dictionary | T01, T02 |
| 2 | Uniqueness of Complaint ID | Unique, no missing values: valid primary key | T03 |
| 3 | Duplicate records | 0 full duplicates. 2,784 rows (1,290 groups, 1,494 "extra") are identical except for the ID; kept as separate complaints, robustness-tested | T03, T26 |
| 4 | Missing values | Sub-product 7; Sub-issue 10,858 (structural); Public response 2,175 (optional field); Timely response 1,494 (all In progress) | T04 |
| 5 | Validate dates | No missing or unparseable dates; range 1 May 2017 – 28 Aug 2023; no Date received before Date submitted | T03 |
| 6 | Standardise categories | No whitespace or case variants found; no recoding needed; short product labels added for charts only | T03, T06 |
| 7 | Unusual or inconsistent values | 435 forwarding intervals > 30 days (max 275) flagged; Aug 2023 partial; Jul 2023 spike (1,749); In-progress complaints all from May–Aug 2023 | T03, T05, T18 |
| 8 | Document cleaning decisions | Preparation log | T06 |
| 9 | Validate calculations after cleaning | Row count, key, timely/In-progress rule asserted; 12 figures reconciled with SQL | T28 |
| 10 | Preserve the original dataset | All changes on a copy; original re-read and compared | Notebook Section 4 |

## Interpretation rules applied
- `Date submitted` = CFPB receipt date; `Date received` = date the CFPB sent the complaint to the company. The difference is the **CFPB forwarding interval**, not company response time.
- Blank `Timely response?` = complaint In progress; excluded from the timely-rate denominator, never treated as No. (Treating blanks as No would give 93.77% instead of 96.06%.)
- Missing Sub-issue is structural (some issues have no sub-issues), not an error; labelled, not imputed.
- Missing Company public response means the company did not select an optional public statement.
- Response indicators (monetary relief, any relief) are blank for In-progress complaints so open complaints are not counted as "no relief".
