# Consumer Complaint Patterns and Response Trends: A Statistical Investigation

**AnalystLab Africa Experience Lab · Week 4 · Track B (Data Science)** · Intern: Nelson Nyamweya

## Purpose
A statistical investigation of 62,516 CFPB consumer complaint records about Bank of America (1 May 2017 – 28 Aug 2023), part of the team project *Consumer Complaint Trends and Response Intelligence Platform*. Primary question:

> **How have complaint volumes, products, issues, CFPB forwarding intervals and recorded company responses changed between 2017 and 2023, and which of those patterns hold up once partial periods, open complaints and product mix are taken into account?**

Intended user: complaint-management, customer-experience and regulatory-relations analysts. Decision supported: which products, issues and response indicators to monitor, and which changes deserve a root-cause review.

## Deliverables (Data Science track)
| Required | Where |
|---|---|
| Reproducible analysis notebook | `notebooks/Consumer_Complaint_Investigation.ipynb` (executed; HTML copy alongside). Same code as a script: `src/Consumer_Complaint_Investigation.py` |
| Data preparation documentation | `docs/data_quality_summary.md`, notebook Sections 2–4, report Section 2 (tables T01–T06) |
| Research questions and hypotheses | Report Section 4 (H1–H4) |
| Exploratory analysis and visualisations | `outputs/figures/` (10 figures, F01–F10), report Section 3 |
| Statistical analysis and interpretation | Report Section 5, tables T21–T26 |
| At least three supported findings | Report executive summary (5 findings) |
| Analytical report and limitations | `report/Consumer_Complaint_Statistical_Analysis_Report.pdf` (Word copy alongside), Sections 8–9 |
| Integration with other tracks | `outputs/kpi_summary.json`, table T29 (shared KPI definitions), report Section 10 |
| Revisions after feedback | `docs/feedback_and_improvements_log.md` |
| Presentation | `docs/presentation_script.md` (about 8 minutes) |

## Folder structure
```
notebooks/        executed notebook + HTML export
src/              the notebook as a plain Python script (jupytext percent format)
sql/              independent SQLite validation queries (written by the notebook)
data/raw/         Consumer_Complaints.xlsx + data dictionary, as supplied (never modified)
data/processed/   complaints_clean.parquet / .csv (original 12 columns + documented derived fields)
outputs/figures/  10 PNG charts      outputs/tables/  48 CSV result tables
outputs/kpi_summary.json            validated KPI values for the dashboard and AI assistant tracks
report/           statistical analysis report (PDF and Word)
docs/             data-quality summary, presentation script, social posts, feedback log
```

## How to reproduce
1. `pip install -r requirements.txt` (Python 3.10+; tested with Python 3.12, pandas 3.0, SciPy 1.18, statsmodels 0.15).
2. Make sure `data/raw/Consumer_Complaints.xlsx` and `data/raw/ConsumerComplaints_DataDictionary.csv` are present (included).
3. Run `jupyter notebook notebooks/Consumer_Complaint_Investigation.ipynb`, then **Kernel → Restart & Run All**, or headless:
   `jupyter nbconvert --to notebook --execute --inplace notebooks/Consumer_Complaint_Investigation.ipynb`. It takes about one minute.
4. Built-in `assert` checks stop the run if the row count, Complaint ID uniqueness, the timely/In-progress rule, the original data, or any of the 12 SQL reconciliation figures fails.
5. Random seed 42. Results are identical on every run.

## Method
- **Inspection:** structure and types, dictionary check, key uniqueness, full and near-duplicates, missing values and their meaning, date validation (no negative intervals), category consistency, partial and unusual months, In-progress censoring.
- **Preparation (additive, no rows removed, no imputation):** labelled blanks (`Not recorded`, `No sub-issue (not applicable)`, `No public response recorded`, `Pending (in progress)`), year/month/quarter, forwarding interval and bands, timely and relief indicators that are blank for open complaints, flags for near-duplicates, the partial month and the July 2023 spike.
- **EDA:** annual (per day) and monthly volume, products, sub-products, issues, sub-issues, product-issue mix, responses, public responses, timeliness, forwarding interval by product and channel, changes over time.
- **Hypotheses:** H1 χ² goodness-of-fit on per-day rates + negative binomial trend model + Mann–Kendall; H2 Kruskal–Wallis + Dunn (Holm) + logistic regression adjusting for channel and year; H3 χ² + Cramér's V + adjusted residuals + Wilson CIs; H4 χ² + logistic trend adjusted for product and channel, 2017–2022 sensitivity. Effect sizes for all; Holm across primary tests.
- **Robustness:** without near-duplicates, without Jul/Aug 2023, web-only, trend without the spike.
- **Forecasting readiness:** STL decomposition and naive-benchmark hold-out for the ML track.
- **Validation:** 12 key figures recomputed with independent SQL (all match).

## Key definitions (shared with the other tracks)
- **Complaint volume:** count of unique Complaint ID by `Date submitted` (the date the CFPB received the complaint).
- **CFPB forwarding interval:** `Date received − Date submitted` in days (the date the CFPB sent the complaint to the company). **Not** the company's response or resolution time.
- **Timely-response rate:** Yes / (Yes + No). Blank values (all 1,494 In-progress complaints) are excluded and reported separately, never counted as No.
- **Monetary-relief rate:** Closed with monetary relief / closed complaints (In progress excluded).

## Headline results
- 62,516 complaints. Per-day rate 22.0 (2017) → 35.5 (2022) → 38.0 (2023 to date); trend +12.8% a year; no meaningful seasonality.
- Checking/savings 39.7% and credit/prepaid cards 25.9% of complaints; "Managing an account" is 24.2% of all complaints.
- Responses: 65.7% closed with explanation, 23.5% monetary relief, 8.4% non-monetary relief, 2.4% in progress. Timely rate 96.06% (61,022 valid records).
- Forwarding: 79.4% same day, mean 1.22 days; referrals drive delay (OR 35 vs web), product effect small (ε² = 0.02).
- **H1** volumes differ and rise (w = 0.24). **H2** forwarding differs by product, but small and mostly a channel effect. **H3** response associated with product (V = 0.21) and issue (V = 0.35); monetary relief 33% for checking/savings vs 4% for credit reporting. **H4** response mix barely changed (V = 0.05) but timeliness fell sharply in 2021 (89.0%; 19% untimely in 2021 Q3).

## Assumptions and limitations
Complaints are consumer reports, not proof of misconduct; there is no customer base to compute rates; 2017 and 2023 are partial years and all open complaints are from 2023; the forwarding interval is CFPB processing time; response categories are company classifications, not proof of satisfactory resolution; CFPB category lists change over time; all findings are associations. Full list in report Section 8.

## Responsible use
The data contains no consumer names or narratives. This is an independent training analysis, not an official CFPB or Bank of America product, and makes no legal conclusions or allegations.

## Attribution
Dataset: Consumer Complaints on Financial Products and Services — Bank of America (2017–2023). Data provider: Consumer Financial Protection Bureau (CFPB). Supplied by AnalystLab Africa. Libraries: pandas, NumPy, SciPy, statsmodels, scikit-posthocs, Matplotlib, Seaborn. AI assistance (Claude) was used to help draft code and documentation.
