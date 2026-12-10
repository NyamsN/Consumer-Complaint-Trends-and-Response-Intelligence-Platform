# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Consumer Complaint Patterns and Response Trends: A Statistical Investigation
# **AnalystLab Africa Experience Lab · Week 4 · Track B (Data Science)** · Intern: Nelson Nyamweya
#
# **Project.** Consumer Complaint Trends and Response Intelligence Platform. CFPB complaint records about
# Bank of America, 1 May 2017 to 28 August 2023 (62,516 records, 12 columns).
#
# **Primary research question.** How have complaint volumes, the products and issues complained about, the
# CFPB forwarding interval and the recorded company responses changed between 2017 and 2023, and which of
# those patterns are statistically supported rather than artefacts of partial periods, open complaints or
# product mix?
#
# **Why it matters.** Complaint and regulatory-relations teams use complaint data to decide where to look
# first. If a rising count is really a partial-year artefact, or a falling relief rate is really a shift in
# product mix, they will look in the wrong place.
#
# **Intended user.** The bank's complaint-management, customer-experience and regulatory-relations analysts.
#
# **Decision supported.** Which products, issues and response indicators to monitor, and which
# changes over time deserve a root-cause review.
#
# **Interpretation rules (from the brief).** A complaint is an issue *reported* by a consumer, not proof of
# misconduct. `Date submitted` is when the CFPB received the complaint; `Date received` is when the CFPB sent
# it to the company. Their difference is the **CFPB forwarding interval**, not the company's response or
# resolution time. Blank `Timely response?` values belong to complaints still *In progress* and are never
# treated as "No". A recorded response such as "Closed with monetary relief" is a classification, not proof
# that the consumer's problem was resolved satisfactorily.
#
# **Notebook map.** 1 Setup · 2 Load and inspect · 3 Data quality · 4 Preparation · 5 EDA · 6 Hypothesis tests ·
# 7 Robustness · 8 Forecasting readiness · 9 Independent SQL reconciliation · 10 Shared KPI definitions ·
# 11 Business questions answered · 12 Limitations · 13 Summary

# %% [markdown]
# ## 1. Setup

# %%
from pathlib import Path
import sqlite3, json, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from statsmodels.tsa.seasonal import STL
import scikit_posthocs as sp

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 170, "display.max_columns", 30, "display.max_colwidth", 70)

ROOT = Path.cwd().parent if Path.cwd().name in ("notebooks", "src") else Path.cwd()
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
FIG, TAB = ROOT / "outputs" / "figures", ROOT / "outputs" / "tables"
SQL = ROOT / "sql"
for d in (PROC, FIG, TAB, SQL):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
rng = np.random.default_rng(SEED)

# Chart style: one categorical order used everywhere (validated reference palette), recessive grid
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY, INK, INK2 = "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": INK2, "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.7, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "lines.linewidth": 2,
})

def save_table(df, name, index=False):
    df.to_csv(TAB / f"{name}.csv", index=index)
    return df

def save_fig(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.show()

def cramers_v(ct):
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.to_numpy().sum()
    r, k = ct.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))

def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return lo, hi

# Short labels for the nine products (used in charts only; full names are kept in the data)
PROD_SHORT = {
    "Checking or savings account": "Checking/savings",
    "Credit card or prepaid card": "Credit/prepaid card",
    "Credit reporting, credit repair services, or other personal consumer reports": "Credit reporting",
    "Mortgage": "Mortgage",
    "Money transfer, virtual currency, or money service": "Money transfer",
    "Debt collection": "Debt collection",
    "Vehicle loan or lease": "Vehicle loan/lease",
    "Payday loan, title loan, or personal loan": "Payday/personal loan",
    "Student loan": "Student loan",
}
print("Python setup complete. Root:", ROOT)

# %% [markdown]
# ## 2. Load and inspect
# The original workbook is read and never modified; every change below is made on a copy (`df`).

# %%
XLSX = RAW / "Consumer_Complaints.xlsx"
DICT = RAW / "ConsumerComplaints_DataDictionary.csv"
xl = pd.ExcelFile(XLSX)
print("Worksheets:", xl.sheet_names)
raw = pd.read_excel(XLSX, sheet_name="Data")
dictionary = pd.read_csv(DICT, encoding="utf-8-sig")
df = raw.copy()
print(raw.shape)
raw.head()

# %%
t01 = pd.DataFrame({
    "column": raw.columns,
    "dtype_as_loaded": [str(t) for t in raw.dtypes],
    "non_null": raw.notna().sum().values,
    "missing": raw.isna().sum().values,
    "missing_pct": (raw.isna().mean() * 100).round(2).values,
    "unique_values": raw.nunique().values,
    "example": [raw[c].dropna().iloc[0] for c in raw.columns],
})
save_table(t01, "T01_structure_and_types")

# %%
# Dictionary vs workbook columns
t02 = pd.DataFrame({"dictionary_field": dictionary["Field"]})
t02["present_in_workbook"] = t02["dictionary_field"].isin(raw.columns)
t02["description"] = dictionary["Description"]
extra = sorted(set(raw.columns) - set(dictionary["Field"]))
print("Workbook columns not in dictionary:", extra)
save_table(t02, "T02_dictionary_check")

# %% [markdown]
# ## 3. Data quality checks

# %%
key_cols = raw.columns.drop("Complaint ID").tolist()
n = len(raw)
dt_sub, dt_rec = raw["Date submitted"], raw["Date received"]
fwd = (dt_rec - dt_sub).dt.days

# Near-duplicates: rows identical in every field except Complaint ID
near_dup_mask = raw.duplicated(key_cols, keep=False)
near_dup_extra = raw.duplicated(key_cols).sum()

# Whitespace / case variants in text columns
txt_cols = [c for c in raw.columns if raw[c].dtype == object or str(raw[c].dtype) in ("str", "string")]
ws_issues = int(sum((raw[c].dropna() != raw[c].dropna().str.strip()).sum() for c in txt_cols))
case_variants = int(sum(raw[c].dropna().nunique() - raw[c].dropna().str.strip().str.lower().nunique() for c in txt_cols))

checks = [
    ("Rows / columns", f"{n:,} / {raw.shape[1]}", "Matches brief (62,516 x 12)"),
    ("Complaint ID unique", str(raw["Complaint ID"].is_unique), "Valid primary key"),
    ("Complaint ID missing", str(raw["Complaint ID"].isna().sum()), ""),
    ("Fully duplicated rows", str(raw.duplicated().sum()), ""),
    ("Rows identical except Complaint ID", f"{near_dup_mask.sum():,} rows in {near_dup_mask.sum()-near_dup_extra:,} groups ({near_dup_extra:,} 'extra')",
     "Kept: separate IDs; plausible separate complaints with common attributes; robustness check in Section 7"),
    ("Date submitted range", f"{dt_sub.min():%d %b %Y} to {dt_sub.max():%d %b %Y}", "Matches brief"),
    ("Date received range", f"{dt_rec.min():%d %b %Y} to {dt_rec.max():%d %b %Y}", ""),
    ("Unparseable / missing dates", str(int(dt_sub.isna().sum() + dt_rec.isna().sum())), ""),
    ("Date received before Date submitted", str(int((fwd < 0).sum())), "No negative forwarding intervals"),
    ("Forwarding interval = 0 days", f"{(fwd == 0).sum():,} ({(fwd == 0).mean():.1%})", "Most complaints forwarded same day"),
    ("Forwarding interval > 30 days", f"{(fwd > 30).sum():,}", "Long tail kept; flagged"),
    ("Maximum forwarding interval", f"{fwd.max()} days", "Plausible (e.g. referrals); kept and flagged"),
    ("Leading/trailing whitespace values", str(ws_issues), "None to fix"),
    ("Case-only category variants", str(case_variants), "None to fix"),
    ("State codes", f"{raw['State'].nunique()} (50 states + DC)", "All valid two-letter codes"),
    ("Timely response? blank", f"{raw['Timely response?'].isna().sum():,}", "All are 'In progress' (cross-tab below)"),
]
t03 = save_table(pd.DataFrame(checks, columns=["check", "result", "decision"]), "T03_quality_checks")
t03

# %%
# Missing values and what they mean
miss = raw.isna().sum()
miss = miss[miss > 0]
meaning = {
    "Sub-product": "Seven records, all Checking or savings account complaints whose Issue is a credit-report issue. Labelled 'Not recorded'.",
    "Sub-issue": "Structural: some Issues have no sub-issues (data dictionary). 100% missing for Money transfer, 96% for Mortgage. Labelled 'No sub-issue (not applicable)', not imputed.",
    "Company public response": "Optional field; companies may not select a public response. Labelled 'No public response recorded'.",
    "Timely response?": "All 1,494 blanks are complaints marked In progress. Labelled 'Pending (in progress)' and excluded from timely-rate denominators.",
}
t04 = pd.DataFrame({"column": miss.index, "missing": miss.values, "missing_pct": (miss / n * 100).round(2).values,
                    "meaning_and_treatment": [meaning[c] for c in miss.index]})
save_table(t04, "T04_missing_values_meaning")
t04

# %%
print(pd.crosstab(raw["Company response to consumer"], raw["Timely response?"].fillna("BLANK"), margins=True))
print()
print("Sub-issue missing share by product:")
print(raw.groupby("Product")["Sub-issue"].apply(lambda s: s.isna().mean()).round(3).sort_values())
print()
print("In-progress complaints by submission date:")
print(raw.loc[raw["Company response to consumer"] == "In progress", "Date submitted"].describe())

# %% [markdown]
# **Partial and unusual periods.** The file starts on 1 May 2017 (all 31 days present) and ends on 28 August 2023.
# August 2023 is a partial month, and its last week is thin (few records after 21 August), which is typical of an
# extract taken while complaints were still arriving. July 2023 is the busiest month in the file (1,749 complaints);
# the spike is concentrated on 10 to 15 July and spread across products. The dataset has no field that explains
# it, so it is flagged rather than removed. All 1,494 *In progress* complaints were submitted between May and
# August 2023: recent response outcomes are therefore incomplete (right-censored).

# %%
daily = raw.groupby("Date submitted").size()
monthly_raw = raw.set_index("Date submitted").resample("MS").size()
days_in_file = raw.groupby(raw["Date submitted"].dt.to_period("M"))["Date submitted"].agg(["min", "max", "nunique"])
t05 = pd.DataFrame({
    "month": ["2017-05", "2023-07", "2023-08"],
    "complaints": [monthly_raw["2017-05"].iloc[0], monthly_raw["2023-07"].iloc[0], monthly_raw["2023-08"].iloc[0]],
    "first_day": [days_in_file.loc[p, "min"].strftime("%d %b") for p in ["2017-05", "2023-07", "2023-08"]],
    "last_day": [days_in_file.loc[p, "max"].strftime("%d %b") for p in ["2017-05", "2023-07", "2023-08"]],
    "treatment": ["First month; complete calendar coverage, kept",
                  "Unusual spike (10-15 Jul); kept, flagged, robustness check",
                  "Partial month (ends 28 Aug, thin last week); excluded from monthly trend tests"],
})
save_table(t05, "T05_partial_and_unusual_months")
t05

# %% [markdown]
# ## 4. Preparation
# Additive only: no rows removed, no values imputed, original columns untouched. New columns carry the
# documented meaning of blanks so that counts never silently drop records.

# %%
df["sub_product_clean"] = df["Sub-product"].fillna("Not recorded")
df["sub_issue_clean"] = df["Sub-issue"].fillna("No sub-issue (not applicable)")
df["public_response_clean"] = df["Company public response"].fillna("No public response recorded")
df["timely_clean"] = df["Timely response?"].fillna("Pending (in progress)")
df["timely_valid"] = df["Timely response?"].isin(["Yes", "No"])
df["timely_yes"] = np.where(df["timely_valid"], (df["Timely response?"] == "Yes").astype(float), np.nan)
df["product_short"] = df["Product"].map(PROD_SHORT)
assert df["product_short"].notna().all()
df["year"] = df["Date submitted"].dt.year
df["month"] = df["Date submitted"].dt.month
df["quarter"] = df["Date submitted"].dt.quarter
df["year_month"] = df["Date submitted"].dt.to_period("M").astype(str)
df["year_quarter"] = df["Date submitted"].dt.to_period("Q").astype(str)
df["forwarding_days"] = (df["Date received"] - df["Date submitted"]).dt.days
df["forwarded_same_day"] = df["forwarding_days"] == 0
df["forwarding_band"] = pd.cut(df["forwarding_days"], [-1, 0, 1, 7, 14, 30, 10_000],
                               labels=["Same day", "1 day", "2-7 days", "8-14 days", "15-30 days", ">30 days"])
q1, q3 = df["forwarding_days"].quantile([0.25, 0.75])
P99 = df["forwarding_days"].quantile(0.99)
df["forwarding_long_flag"] = df["forwarding_days"] > 30
df["is_closed"] = df["Company response to consumer"] != "In progress"
df["monetary_relief"] = np.where(df["is_closed"], (df["Company response to consumer"] == "Closed with monetary relief").astype(float), np.nan)
df["any_relief"] = np.where(df["is_closed"], df["Company response to consumer"].str.contains("relief").astype(float), np.nan)
df["near_duplicate_flag"] = near_dup_mask.values
df["partial_month_flag"] = df["year_month"] == "2023-08"
df["spike_month_flag"] = df["year_month"] == "2023-07"

prep = [
    ("sub_product_clean", "Sub-product blanks (7) -> 'Not recorded'", 7),
    ("sub_issue_clean", "Sub-issue blanks -> 'No sub-issue (not applicable)' (structural, per dictionary)", int(raw["Sub-issue"].isna().sum())),
    ("public_response_clean", "Public response blanks -> 'No public response recorded'", int(raw["Company public response"].isna().sum())),
    ("timely_clean / timely_valid", "Blank timely -> 'Pending (in progress)'; excluded from timely denominator, never 'No'", int(raw["Timely response?"].isna().sum())),
    ("product_short", "Short display label for the nine products (charts only)", 0),
    ("year, month, quarter, year_month, year_quarter", "Calendar fields from Date submitted (CFPB receipt date)", 0),
    ("forwarding_days", "Date received - Date submitted, in days (CFPB forwarding interval, NOT company response time)", 0),
    ("forwarded_same_day, forwarding_band", "Same-day flag and interval bands", 0),
    ("forwarding_long_flag", "Interval > 30 days (flag only; the 99th percentile is %d days)" % P99, int((df["forwarding_days"] > 30).sum())),
    ("is_closed, monetary_relief, any_relief", "Response indicators; NaN for In progress so open complaints are not counted as 'no relief'", int((~df["is_closed"]).sum())),
    ("near_duplicate_flag", "Rows identical except Complaint ID (kept)", int(near_dup_mask.sum())),
    ("partial_month_flag, spike_month_flag", "Aug 2023 partial month; Jul 2023 spike", int(df["partial_month_flag"].sum() + df["spike_month_flag"].sum())),
    ("(none)", "Category standardisation: no whitespace or case variants found, so no recoding was needed", 0),
]
t06 = save_table(pd.DataFrame(prep, columns=["new_field", "rule", "records_affected"]), "T06_preparation_log")

# Validate after cleaning
assert len(df) == len(raw) == 62_516
assert df["Complaint ID"].is_unique
assert (df["forwarding_days"] >= 0).all()
assert df["timely_valid"].sum() + (~df["timely_valid"]).sum() == len(df)
assert ((~df["timely_valid"]) == (df["Company response to consumer"] == "In progress")).all()
assert raw.equals(pd.read_excel(XLSX, sheet_name="Data")), "Original data changed"

out_cols = list(raw.columns) + [c for c in df.columns if c not in raw.columns]
df[out_cols].to_parquet(PROC / "complaints_clean.parquet", index=False)
df[out_cols].to_csv(PROC / "complaints_clean.csv", index=False)
print("Saved cleaned dataset:", df.shape)
t06

# %% [markdown]
# ## 5. Exploratory data analysis
# ### 5.1 Annual and monthly complaint volumes
# 2017 (May to December, 245 days) and 2023 (1 January to 28 August, 240 days) are partial years, so annual
# comparisons use **complaints per day**, and the 2023 vs 2022 comparison is also made like-for-like (1 Jan to 28 Aug).

# %%
year_days = {y: (pd.Timestamp(min(pd.Timestamp(f"{y}-12-31"), dt_sub.max())) -
                 pd.Timestamp(max(pd.Timestamp(f"{y}-01-01"), dt_sub.min()))).days + 1 for y in range(2017, 2024)}
annual = df.groupby("year").size().rename("complaints").to_frame()
annual["days_observed"] = pd.Series(year_days)
annual["per_day"] = annual["complaints"] / annual["days_observed"]
annual["share_pct"] = annual["complaints"] / n * 100
annual["yoy_change_count_pct"] = annual["complaints"].pct_change() * 100
annual["yoy_change_per_day_pct"] = annual["per_day"].pct_change() * 100
annual["partial_year"] = annual["days_observed"] < 365
t07 = save_table(annual.round(2).reset_index(), "T07_annual_volume")

ytd = {y: ((df["year"] == y) & (df["Date submitted"].dt.strftime("%m-%d") <= "08-28")).sum() for y in range(2018, 2024)}
t07b = pd.DataFrame({"year": list(ytd), "complaints_1Jan_28Aug": list(ytd.values())})
t07b["change_vs_prior_pct"] = t07b["complaints_1Jan_28Aug"].pct_change().mul(100).round(1)
save_table(t07b, "T07b_like_for_like_ytd")
display(t07, t07b)

# %%
monthly = df.groupby("year_month").size().rename("complaints").to_frame()
monthly.index = pd.PeriodIndex(monthly.index, freq="M")
monthly["days_in_month"] = monthly.index.days_in_month
monthly.loc[pd.Period("2023-08", "M"), "days_in_month"] = 28
monthly["per_day"] = monthly["complaints"] / monthly["days_in_month"]
monthly["rolling_3m"] = monthly["complaints"].rolling(3).mean()
monthly["partial"] = monthly.index == pd.Period("2023-08", "M")
save_table(monthly.round(2).reset_index().rename(columns={"index": "month"}), "T08_monthly_volume")
print(monthly["complaints"].describe().round(1))
print("Busiest months:\n", monthly["complaints"].nlargest(3))
print("Quietest months:\n", monthly["complaints"].nsmallest(3))

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1, 2.1]})
ax = axes[0]
bars = ax.bar(annual.index.astype(str), annual["per_day"], color=[PAL[0] if not p else "#a8c8f0" for p in annual["partial_year"]], width=0.7)
for b, (y, r) in zip(bars, annual.iterrows()):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{r.per_day:.1f}\n({r.complaints:,.0f})", ha="center", va="bottom", fontsize=8, color=INK)
ax.set_ylim(0, annual["per_day"].max() * 1.3)
ax.set_title("Complaints per day, by year")
ax.set_ylabel("Complaints per day")
ax.text(0, -0.2, "Light bars: partial years (2017 from 1 May; 2023 to 28 Aug). Labels: per day (total).", transform=ax.transAxes, fontsize=7.5, color=INK2)
ax = axes[1]
x = monthly.index.to_timestamp()
ax.plot(x[:-1], monthly["complaints"].iloc[:-1], color=PAL[0], lw=1.5, label="Monthly complaints")
ax.plot(x, monthly["rolling_3m"], color=INK2, lw=1.5, ls="--", label="3-month rolling mean")
ax.scatter(x[-1:], monthly["complaints"].iloc[-1:], color="white", edgecolor=PAL[0], s=40, zorder=3, label="Aug 2023 (partial)")
ax.annotate("Jul 2023 spike\n(1,749)", (x[-2], monthly["complaints"].iloc[-2]), xytext=(-85, -5), textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="-", color=GREY))
ax.annotate("Nov 2018 - Feb 2019 dip", (pd.Timestamp("2019-01-01"), 430), xytext=(10, -28), textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="-", color=GREY))
ax.set_title("Monthly complaints, May 2017 - Aug 2023")
ax.set_ylabel("Complaints")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
save_fig(fig, "F01_complaint_volume_over_time")

# %% [markdown]
# ### 5.2 Products and sub-products

# %%
prod = df["Product"].value_counts().rename("complaints").to_frame()
prod["share_pct"] = prod["complaints"] / n * 100
prod["cumulative_pct"] = prod["share_pct"].cumsum()
prod["short"] = prod.index.map(PROD_SHORT)
t09 = save_table(prod.round(2).reset_index().rename(columns={"index": "Product"}), "T09_complaints_by_product")
subp = df.groupby(["Product", "sub_product_clean"]).size().rename("complaints").reset_index().sort_values("complaints", ascending=False)
subp["share_of_total_pct"] = (subp["complaints"] / n * 100).round(2)
subp["share_within_product_pct"] = (subp["complaints"] / subp.groupby("Product")["complaints"].transform("sum") * 100).round(1)
t10 = save_table(subp, "T10_complaints_by_subproduct")
display(t09, t10.head(15))

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axes[0]
p = prod.iloc[::-1]
ax.barh(p["short"], p["complaints"], color=PAL[0], height=0.65)
for i, (c, s) in enumerate(zip(p["complaints"], p["share_pct"])):
    ax.text(c + 300, i, f"{c:,} ({s:.1f}%)", va="center", fontsize=8)
ax.set_xlim(0, prod["complaints"].max() * 1.32)
ax.set_title("Complaints by product")
ax.set_xlabel("Complaints"); ax.grid(axis="y", visible=False)
ax = axes[1]
s = t10.head(12).iloc[::-1]
lab = [f"{a[:38]}" for a in s["sub_product_clean"]]
ax.barh(lab, s["complaints"], color=PAL[0], height=0.65)
for i, (c, pr) in enumerate(zip(s["complaints"], s["Product"])):
    ax.text(c + 200, i, f"{c:,}  · {PROD_SHORT[pr]}", va="center", fontsize=7.5, color=INK2)
ax.set_xlim(0, s["complaints"].max() * 1.45)
ax.set_title("Top 12 sub-products (parent product in grey)")
ax.set_xlabel("Complaints"); ax.grid(axis="y", visible=False)
fig.tight_layout()
save_fig(fig, "F02_products_and_subproducts")

# %% [markdown]
# ### 5.3 Most frequently reported issues

# %%
iss = df.groupby(["Issue"]).agg(complaints=("Complaint ID", "size"), products=("Product", "nunique"),
                                main_product=("product_short", lambda s: s.value_counts().index[0])).sort_values("complaints", ascending=False)
iss["share_pct"] = (iss["complaints"] / n * 100).round(2)
t11 = save_table(iss.reset_index(), "T11_top_issues")
sub_iss = df.loc[df["Sub-issue"].notna()].groupby(["Issue", "Sub-issue"]).size().rename("complaints").reset_index().sort_values("complaints", ascending=False)
sub_iss["share_of_total_pct"] = (sub_iss["complaints"] / n * 100).round(2)
t12 = save_table(sub_iss, "T12_top_subissues")
print(f"{df['Issue'].nunique()} distinct issues; top 5 = {iss['share_pct'].head(5).sum():.1f}% of complaints; top 10 = {iss['share_pct'].head(10).sum():.1f}%")
display(t11.head(10), t12.head(10))

# %%
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
for ax, tab, col, title in [(axes[0], t11.head(10), "Issue", "Top 10 reported issues"),
                            (axes[1], t12.head(10), "Sub-issue", "Top 10 reported sub-issues")]:
    s = tab.iloc[::-1]
    lab = [x if len(x) <= 48 else x[:46] + "…" for x in s[col]]
    ax.barh(lab, s["complaints"], color=PAL[0], height=0.65)
    for i, c in enumerate(s["complaints"]):
        ax.text(c + 150, i, f"{c:,} ({c / n:.1%})", va="center", fontsize=8)
    ax.set_xlim(0, s["complaints"].max() * 1.3)
    ax.set_title(title); ax.set_xlabel("Complaints"); ax.grid(axis="y", visible=False)
fig.tight_layout()
save_fig(fig, "F03_top_issues_and_subissues")

# %% [markdown]
# ### 5.4 How issues differ across products
# Issues are product-specific by design (the dictionary says possible Issue values depend on Product), so a
# chi-square test of product vs issue would be trivially significant and is not reported as a finding. Instead
# the table shows each product's top three issues and how concentrated each product's issues are.

# %%
pi = df.groupby(["Product", "Issue"]).size().rename("complaints").reset_index()
pi["share_within_product_pct"] = pi["complaints"] / pi.groupby("Product")["complaints"].transform("sum") * 100
top3 = pi.sort_values(["Product", "complaints"], ascending=[True, False]).groupby("Product").head(3)
top3["rank"] = top3.groupby("Product").cumcount() + 1
top3["product_total"] = top3["Product"].map(prod["complaints"])
top3 = top3.sort_values(["product_total", "rank"], ascending=[False, True])
t13 = save_table(top3.round(1).drop(columns="product_total"), "T13_top3_issues_by_product")
conc = pi.groupby("Product").apply(lambda g: pd.Series({
    "distinct_issues": len(g), "top_issue_share_pct": g["share_within_product_pct"].max(),
    "hhi": ((g["share_within_product_pct"] / 100) ** 2).sum()}), include_groups=False).round(3)
save_table(conc.reset_index(), "T13b_issue_concentration_by_product")
display(t13, conc)

# %%
top_iss = t11.head(12)["Issue"].tolist()
mat = pd.crosstab(df["product_short"], df["Issue"].where(df["Issue"].isin(top_iss), "All other issues"), normalize="index") * 100
mat = mat.loc[prod["short"], top_iss + ["All other issues"]]
fig, ax = plt.subplots(figsize=(12, 5.2))
sns.heatmap(mat, cmap="Blues", annot=True, fmt=".0f", annot_kws={"size": 7.5}, linewidths=1, linecolor="white",
            cbar_kws={"label": "% of the product's complaints", "shrink": 0.8}, ax=ax)
ax.set_xticklabels([t.get_text() if len(t.get_text()) < 46 else t.get_text()[:44] + "…" for t in ax.get_xticklabels()], rotation=35, ha="right", fontsize=7.5)
ax.set_xlabel(""); ax.set_ylabel("")
ax.set_title("Issue mix within each product (row %, top 12 issues overall)")
save_fig(fig, "F04_product_issue_heatmap")

# %% [markdown]
# ### 5.5 Company responses, public responses and timeliness
# **Timely-response rate** = complaints marked Yes / complaints marked Yes or No. The 1,494 In-progress
# complaints have no value and are reported separately, never counted as No.

# %%
resp = df["Company response to consumer"].value_counts().rename("complaints").to_frame()
resp["share_pct"] = (resp["complaints"] / n * 100).round(2)
closed_n = df["is_closed"].sum()
resp["share_of_closed_pct"] = np.where(resp.index != "In progress", (resp["complaints"] / closed_n * 100).round(2), np.nan)
t14 = save_table(resp.reset_index(), "T14_company_response_distribution")
pub = df["public_response_clean"].value_counts().rename("complaints").to_frame()
pub["share_pct"] = (pub["complaints"] / n * 100).round(3)
t14b = save_table(pub.reset_index(), "T14b_public_response_distribution")

ty, tn_ = (df["Timely response?"] == "Yes").sum(), (df["Timely response?"] == "No").sum()
lo, hi = wilson(ty, ty + tn_)
t15 = save_table(pd.DataFrame([
    ("Timely = Yes", ty), ("Timely = No", tn_), ("Valid denominator (Yes + No)", ty + tn_),
    ("Excluded: blank (all In progress)", (~df["timely_valid"]).sum()),
    ("Timely-response rate (%)", round(ty / (ty + tn_) * 100, 2)),
    ("95% Wilson CI (%)", f"{lo*100:.2f} to {hi*100:.2f}"),
    ("Rate if blanks were wrongly counted as No (%) - NOT used", round(ty / n * 100, 2)),
], columns=["measure", "value"]), "T15_timely_response_kpi")
display(t14, t14b, t15)

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.4, 1, 1.3]})
ax = axes[0]
r = resp.iloc[::-1]
ax.barh(r.index, r["complaints"], color=[PAL[1] if i == "In progress" else PAL[0] for i in r.index], height=0.6)
for i, (c, s_) in enumerate(zip(r["complaints"], r["share_pct"])):
    ax.text(c + 400, i, f"{c:,} ({s_:.1f}%)", va="center", fontsize=8)
ax.set_xlim(0, resp["complaints"].max() * 1.35); ax.grid(axis="y", visible=False)
ax.set_title("Company response to consumer")
ax = axes[1]
vals = [ty, tn_, (~df["timely_valid"]).sum()]
labs = ["Yes", "No", "Pending\n(in progress)"]
ax.bar(labs, vals, color=[PAL[0], PAL[7], GREY], width=0.6)
for i, v in enumerate(vals):
    ax.text(i, v + 600, f"{v:,}", ha="center", fontsize=8)
ax.set_ylim(0, ty * 1.15)
ax.set_title(f"Timely response? ({ty/(ty+tn_):.1%} Yes)")
ax = axes[2]
pb = pub.copy(); pb.index = [x if len(x) < 40 else x[:38] + "…" for x in pb.index]
pb = pb.iloc[::-1]
ax.barh(pb.index, pb["complaints"], color=PAL[0], height=0.6)
ax.set_xscale("log"); ax.grid(axis="y", visible=False)
for i, c in enumerate(pb["complaints"]):
    ax.text(c * 1.15, i, f"{c:,}", va="center", fontsize=7.5)
ax.set_xlim(1, 4e5)
ax.tick_params(axis="y", labelsize=7)
ax.set_title("Public response (log scale)")
fig.tight_layout()
save_fig(fig, "F05_responses_and_timeliness")

# %% [markdown]
# ### 5.6 CFPB complaint-forwarding interval
# Measured in whole days from CFPB receipt to the CFPB sending the complaint to the company. It says nothing
# about how fast the company answered.

# %%
fd = df["forwarding_days"]
def describe_fwd(g):
    return pd.Series({"complaints": len(g), "mean_days": g.mean(), "median_days": g.median(), "p75": g.quantile(0.75),
                      "p90": g.quantile(0.9), "p99": g.quantile(0.99), "max": g.max(),
                      "same_day_pct": (g == 0).mean() * 100, "over_30d_pct": (g > 30).mean() * 100})
fwd_all = describe_fwd(fd).to_frame("All complaints").T
fwd_prod = df.groupby("Product")["forwarding_days"].apply(describe_fwd).unstack().sort_values("mean_days", ascending=False)
fwd_chan = df.groupby("Submitted via")["forwarding_days"].apply(describe_fwd).unstack().sort_values("complaints", ascending=False)
fwd_year = df.groupby("year")["forwarding_days"].apply(describe_fwd).unstack()
t16 = save_table(pd.concat([fwd_all, fwd_prod]).round(2).reset_index().rename(columns={"index": "group"}), "T16_forwarding_by_product")
t17 = save_table(fwd_chan.round(2).reset_index(), "T17_forwarding_by_channel")
t17b = save_table(fwd_year.round(2).reset_index(), "T17b_forwarding_by_year")
bands = df["forwarding_band"].value_counts().reindex(df["forwarding_band"].cat.categories).rename("complaints").to_frame()
bands["share_pct"] = (bands["complaints"] / n * 100).round(2)
save_table(bands.reset_index(), "T17c_forwarding_bands")
longest = df.nlargest(15, "forwarding_days")[["Complaint ID", "Date submitted", "Date received", "forwarding_days", "Submitted via", "Product", "Issue", "Company response to consumer"]]
t18 = save_table(longest, "T18_longest_forwarding_intervals")
print(f"Mean {fd.mean():.2f} days, median {fd.median():.0f}, same day {(fd==0).mean():.1%}, >30 days {(fd>30).sum():,} ({(fd>30).mean():.2%}), IQR rule upper fence = {q3 + 1.5*(q3-q1):.0f} days, P99 = {P99:.0f}")
print("Long intervals (>30 days) by channel:\n", df.loc[df["forwarding_long_flag"], "Submitted via"].value_counts())
display(fwd_all.round(2), fwd_prod.round(2), fwd_chan.round(2), bands)

# %%
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), gridspec_kw={"width_ratios": [1, 1.25, 1.1]})
ax = axes[0]
ax.bar(bands.index.astype(str), bands["share_pct"], color=PAL[0], width=0.65)
for i, v in enumerate(bands["share_pct"]):
    ax.text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8)
ax.set_ylim(0, 92); ax.set_ylabel("% of complaints"); ax.tick_params(axis="x", labelsize=8, rotation=25)
ax.set_title("Forwarding interval bands")
ax = axes[1]
fp = fwd_prod.sort_values("mean_days")
y = np.arange(len(fp))
ax.barh(y, fp["mean_days"], color=PAL[0], height=0.6, label="Mean")
ax.scatter(fp["p90"], y, color=PAL[1], marker="D", s=26, zorder=3, label="90th percentile")
ax.set_yticks(y, [PROD_SHORT[i] for i in fp.index])
for yi, (m, sd) in enumerate(zip(fp["mean_days"], fp["same_day_pct"])):
    ax.text(max(m, fp["p90"].iloc[yi]) + 0.25, yi, f"{m:.1f}d · {sd:.0f}% same day", va="center", fontsize=7.5)
ax.set_xlim(0, fp[["mean_days", "p90"]].to_numpy().max() * 1.75); ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", fontsize=7.5); ax.set_xlabel("Days")
ax.set_title("Forwarding interval by product")
ax = axes[2]
fc = fwd_chan.sort_values("mean_days")
y = np.arange(len(fc))
ax.barh(y, fc["mean_days"], color=PAL[0], height=0.6)
ax.set_yticks(y, [f"{i} (n={int(c):,})" for i, c in zip(fc.index, fc["complaints"])], fontsize=8)
for yi, (m, sd) in enumerate(zip(fc["mean_days"], fc["same_day_pct"])):
    ax.text(m + 0.15, yi, f"{m:.1f}d · {sd:.0f}% same day", va="center", fontsize=7.5)
ax.set_xlim(0, fc["mean_days"].max() * 1.9); ax.grid(axis="y", visible=False); ax.set_xlabel("Mean days")
ax.set_title("Forwarding interval by channel")
fig.tight_layout()
save_fig(fig, "F06_forwarding_interval")

# %% [markdown]
# ### 5.7 How complaint patterns changed over time

# %%
prod_year = pd.crosstab(df["year"], df["product_short"])
prod_year_share = pd.crosstab(df["year"], df["product_short"], normalize="index") * 100
save_table(prod_year.reset_index(), "T19_product_by_year_counts")
save_table(prod_year_share.round(2).reset_index(), "T19b_product_by_year_share")
resp_year = pd.crosstab(df["year"], df["Company response to consumer"])
resp_year_closed_share = pd.crosstab(df.loc[df["is_closed"], "year"], df.loc[df["is_closed"], "Company response to consumer"], normalize="index") * 100
timely_year = df.loc[df["timely_valid"]].groupby("year").agg(valid=("timely_yes", "size"), yes=("timely_yes", "sum"))
timely_year["timely_pct"] = timely_year["yes"] / timely_year["valid"] * 100
timely_year["untimely"] = timely_year["valid"] - timely_year["yes"]
timely_year["in_progress"] = df.groupby("year")["timely_valid"].apply(lambda s: (~s).sum())
save_table(resp_year.reset_index(), "T20_response_by_year_counts")
save_table(resp_year_closed_share.round(2).reset_index(), "T20b_response_by_year_share_closed")
save_table(timely_year.round(2).reset_index(), "T20c_timely_by_year")
chan_year = pd.crosstab(df["year"], df["Submitted via"], normalize="index") * 100
save_table(chan_year.round(2).reset_index(), "T20d_channel_by_year_share")
display(prod_year_share.round(1), resp_year_closed_share.round(1), timely_year.round(2), chan_year.round(1))

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4.1))
ax = axes[0]
top5 = prod["short"].head(5).tolist()
py = prod_year_share[top5].copy(); py["Other (4 products)"] = 100 - py.sum(axis=1)
bottom = np.zeros(len(py))
cols = PAL[:5] + [GREY]
for c, col in zip(py.columns, cols):
    ax.bar(py.index.astype(str), py[c], bottom=bottom, color=col, width=0.7, label=c, edgecolor="white", linewidth=1)
    bottom += py[c].values
ax.set_ylim(0, 100); ax.yaxis.set_major_formatter(mtick.PercentFormatter()); ax.grid(axis="x", visible=False)
ax.set_title("Product mix by year"); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
ax = axes[1]
rcols = {"Closed with explanation": PAL[0], "Closed with monetary relief": PAL[1], "Closed with non-monetary relief": PAL[2]}
for c, col in rcols.items():
    ax.plot(resp_year_closed_share.index, resp_year_closed_share[c], marker="o", ms=5, color=col, label=c.replace("Closed with ", ""))
    ax.text(2023.15, resp_year_closed_share[c].iloc[-1], f"{resp_year_closed_share[c].iloc[-1]:.0f}%", va="center", fontsize=8)
ax.set_xlim(2016.7, 2023.6); ax.set_ylim(0, 80); ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.set_title("Response mix by year (closed complaints)"); ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
ax = axes[2]
ax.plot(timely_year.index, timely_year["timely_pct"], marker="o", ms=5, color=PAL[0])
for yv, v in timely_year["timely_pct"].items():
    ax.text(yv, v - 1.3, f"{v:.1f}%", ha="center", va="top", fontsize=7.5)
ax.set_ylim(80, 101); ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.set_title("Timely-response rate by year (valid Yes/No only)")
fig.tight_layout()
save_fig(fig, "F07_patterns_over_time")

# %% [markdown]
# ## 6. Research questions, hypotheses and statistical tests
#
# | ID | Research question | H0 | Method |
# |---|---|---|---|
# | H1 | Did complaint volumes differ across years, and is there a trend? | Complaint *rate per day* is the same in every year; no monthly trend | χ² goodness-of-fit with expected counts proportional to days observed; negative binomial regression of monthly counts on time with month-of-year effects; Mann-Kendall (Kendall τ) |
# | H2 | Do CFPB forwarding intervals vary across product categories? | Forwarding-interval distributions are the same across products | Kruskal-Wallis + ε², Dunn post-hoc (Holm); χ² on same-day forwarding + Cramér's V; logistic regression adjusting for channel and year |
# | H3 | Are recorded company responses associated with product and issue? | Response category is independent of product (and of issue) | χ² test of independence on closed complaints, Cramér's V, standardised residuals; monetary-relief rates with Wilson CIs |
# | H4 | Have recorded response patterns changed over time? | Response mix and timely-response rate are the same in every year | χ² tests, Cramér's V; logistic regression with year adjusted for product; sensitivity excluding 2023 |
#
# **Why these methods.** Counts and categories dominate the data, so χ² tests and count models are the natural
# fit. Forwarding intervals are heavily zero-inflated and skewed (79% are zero), so rank-based tests are used
# instead of ANOVA. With 62,516 records almost any difference is "significant", so every test reports an
# effect size and the interpretation rests on the effect size, not the p-value. The four primary p-values are
# Holm-adjusted together. α = 0.05.

# %% [markdown]
# ### H1. Complaint volume across years and over time

# %%
obs = annual["complaints"].to_numpy()
exp = annual["days_observed"].to_numpy() / annual["days_observed"].sum() * obs.sum()
h1_chi2, h1_p = stats.chisquare(obs, exp)
h1_w = np.sqrt(h1_chi2 / obs.sum())  # Cohen's w
rate_ratio_22_17 = annual.loc[2022, "per_day"] / annual.loc[2017, "per_day"]

mm = monthly.loc[~monthly["partial"]].copy()
mm["t_years"] = np.arange(len(mm)) / 12
mm["moy"] = mm.index.month
mm["log_days"] = np.log(mm["days_in_month"])
pois = smf.glm("complaints ~ t_years + C(moy)", data=mm, family=sm.families.Poisson(), offset=mm["log_days"]).fit()
dispersion = pois.pearson_chi2 / pois.df_resid
# Negative binomial with alpha estimated from the Poisson fit (method of moments)
mu = pois.mu
alpha = max(((mm["complaints"] - mu) ** 2 - mu).sum() / (mu ** 2).sum(), 1e-6)
nb = smf.glm("complaints ~ t_years + C(moy)", data=mm, family=sm.families.NegativeBinomial(alpha=alpha), offset=mm["log_days"]).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
irr = np.exp(nb.params["t_years"]); irr_ci = np.exp(nb.conf_int().loc["t_years"])
tau, tau_p = stats.kendalltau(np.arange(len(mm)), mm["per_day"])
# Wald test on month-of-year effects (seasonality)
moy_terms = [c for c in nb.params.index if c.startswith("C(moy)")]
R = np.zeros((len(moy_terms), len(nb.params)))
for i, c in enumerate(moy_terms):
    R[i, list(nb.params.index).index(c)] = 1
season_w = nb.wald_test(R, scalar=True)

h1 = pd.DataFrame([
    ("Annual counts vs days observed", "χ² goodness-of-fit", f"χ²({len(obs)-1}) = {h1_chi2:,.0f}", h1_p, f"Cohen's w = {h1_w:.2f}"),
    ("Per-day rate 2022 vs 2017", "Rate ratio", f"{annual.loc[2022,'per_day']:.1f} vs {annual.loc[2017,'per_day']:.1f} per day", np.nan, f"RR = {rate_ratio_22_17:.2f}"),
    ("Monthly trend (May 2017 - Jul 2023)", "Negative binomial GLM, month effects, HAC SE", f"IRR/year = {irr:.3f} (95% CI {irr_ci[0]:.3f}-{irr_ci[1]:.3f})", nb.pvalues["t_years"], f"{(irr-1)*100:+.1f}% per year"),
    ("Monthly trend (non-parametric)", "Mann-Kendall (Kendall τ on per-day rate)", f"τ = {tau:.3f}", tau_p, f"τ = {tau:.2f}"),
    ("Seasonality (month-of-year)", "Wald test on 11 month terms in NB model", f"χ²(11) = {float(season_w.statistic):.1f}", float(season_w.pvalue), "see coefficients"),
    ("Overdispersion check", "Pearson χ²/df of Poisson fit", f"{dispersion:.1f}", np.nan, "NB used because > 1"),
], columns=["test", "method", "statistic", "p_value", "effect_size"])
save_table(h1, "T21_H1_volume_tests")
h1

# %% [markdown]
# ### H2. Forwarding interval by product

# %%
groups = [g["forwarding_days"].to_numpy() for _, g in df.groupby("Product")]
h2_H, h2_p = stats.kruskal(*groups)
k = len(groups)
h2_eps2 = (h2_H - k + 1) / (n - k)
dunn = sp.posthoc_dunn(df, val_col="forwarding_days", group_col="product_short", p_adjust="holm")
save_table(dunn.round(4).reset_index().rename(columns={"index": "product"}), "T22b_H2_dunn_posthoc")
ct_sd = pd.crosstab(df["Product"], df["forwarded_same_day"])
h2_chi2, h2_chi_p, h2_dof, _ = stats.chi2_contingency(ct_sd)
h2_v = cramers_v(ct_sd)

# Does product still matter once channel and year are controlled? (Referral complaints are slower)
df["not_same_day"] = (~df["forwarded_same_day"]).astype(int)
lg = smf.logit("not_same_day ~ C(product_short, Treatment('Checking/savings')) + C(Q('Submitted via'), Treatment('Web')) + C(year)", data=df).fit(disp=0)
or_tab = pd.DataFrame({"odds_ratio": np.exp(lg.params), "ci_low": np.exp(lg.conf_int()[0]), "ci_high": np.exp(lg.conf_int()[1]), "p_value": lg.pvalues})
or_tab = or_tab.drop(index="Intercept")
or_tab.index = (or_tab.index.str.replace(r"C\(product_short, Treatment\('Checking/savings'\)\)\[T\.", "Product: ", regex=True)
                .str.replace(r"C\(Q\('Submitted via'\), Treatment\('Web'\)\)\[T\.", "Channel: ", regex=True)
                .str.replace(r"C\(year\)\[T\.", "Year: ", regex=True).str.replace("]", "", regex=False))
save_table(or_tab.round(4).reset_index().rename(columns={"index": "term"}), "T22c_H2_logit_not_same_day")
lr_prod = lg.llf - smf.logit("not_same_day ~ C(Q('Submitted via'), Treatment('Web')) + C(year)", data=df).fit(disp=0).llf
lr_chan = lg.llf - smf.logit("not_same_day ~ C(product_short, Treatment('Checking/savings')) + C(year)", data=df).fit(disp=0).llf
lr_p_prod = stats.chi2.sf(2 * lr_prod, k - 1)
lr_p_chan = stats.chi2.sf(2 * lr_chan, df["Submitted via"].nunique() - 1)
h2 = pd.DataFrame([
    ("Forwarding days across 9 products", "Kruskal-Wallis", f"H({k-1}) = {h2_H:,.1f}", h2_p, f"ε² = {h2_eps2:.3f}"),
    ("Same-day forwarding x product", "χ² independence", f"χ²({h2_dof}) = {h2_chi2:,.1f}", h2_chi_p, f"Cramér's V = {h2_v:.3f}"),
    ("Product effect, adjusted for channel + year", "Logistic LR test", f"LR χ²({k-1}) = {2*lr_prod:,.1f}", lr_p_prod, f"pseudo-R² full model = {lg.prsquared:.3f}"),
    ("Channel effect, adjusted for product + year", "Logistic LR test", f"LR χ²({df['Submitted via'].nunique()-1}) = {2*lr_chan:,.1f}", lr_p_chan, "OR Referral vs Web = %.1f" % or_tab.loc["Channel: Referral", "odds_ratio"]),
], columns=["test", "method", "statistic", "p_value", "effect_size"])
save_table(h2, "T22_H2_forwarding_tests")
display(h2, or_tab.round(3))

# %% [markdown]
# ### H3. Company response vs product and issue (closed complaints)
# In-progress complaints have no final response and are excluded. The 8 records marked plain "Closed" are too
# few for a χ² cell and are also excluded from the test (kept everywhere else). Payday/personal loan and student
# loan complaints are merged ("Payday, personal or student loan") so no expected count falls below 5.

# %%
cl = df.loc[df["is_closed"] & (df["Company response to consumer"] != "Closed")].copy()
cl["product_test"] = cl["product_short"].replace({"Payday/personal loan": "Payday/personal/student loan", "Student loan": "Payday/personal/student loan"})
ct3 = pd.crosstab(cl["product_test"], cl["Company response to consumer"])
h3_chi2, h3_p, h3_dof, h3_exp = stats.chi2_contingency(ct3)
assert (h3_exp >= 5).all(), "Sparse cells remain"
h3_v = cramers_v(ct3)
std_resid = (ct3 - h3_exp) / np.sqrt(h3_exp * np.outer(1 - ct3.sum(1) / ct3.to_numpy().sum(), 1 - ct3.sum(0) / ct3.to_numpy().sum()))
save_table(std_resid.round(2).reset_index(), "T23b_H3_adjusted_residuals")

relief = cl.groupby("product_test").agg(closed=("monetary_relief", "size"), monetary=("monetary_relief", "sum"), any_relief=("any_relief", "sum"))
relief["monetary_pct"] = relief["monetary"] / relief["closed"] * 100
ci = [wilson(a, b) for a, b in zip(relief["monetary"], relief["closed"])]
relief["ci_low"] = [c[0] * 100 for c in ci]; relief["ci_high"] = [c[1] * 100 for c in ci]
relief["any_relief_pct"] = relief["any_relief"] / relief["closed"] * 100
relief = relief.sort_values("monetary_pct", ascending=False)
save_table(relief.round(2).reset_index(), "T23c_H3_relief_rate_by_product")

# Issue level: top 15 issues x monetary relief (yes/no)
top15 = cl["Issue"].value_counts().head(15).index
ci_ = cl.loc[cl["Issue"].isin(top15)]
ct3i = pd.crosstab(ci_["Issue"], ci_["monetary_relief"])
h3i_chi2, h3i_p, h3i_dof, _ = stats.chi2_contingency(ct3i)
h3i_v = cramers_v(ct3i)
iss_rel = ci_.groupby("Issue").agg(closed=("monetary_relief", "size"), monetary_pct=("monetary_relief", "mean"), product=("product_short", lambda s: s.value_counts().index[0]))
iss_rel["monetary_pct"] *= 100
iss_rel = iss_rel.sort_values("monetary_pct", ascending=False)
save_table(iss_rel.round(2).reset_index(), "T23d_H3_relief_rate_by_issue_top15")

# Within one product (checking/savings) so issue effect is not just product
cs = cl.loc[cl["product_short"] == "Checking/savings"]
top_cs = cs["Issue"].value_counts().head(6).index
ct_cs = pd.crosstab(cs.loc[cs["Issue"].isin(top_cs), "Issue"], cs.loc[cs["Issue"].isin(top_cs), "Company response to consumer"])
cs_chi2, cs_p, cs_dof, _ = stats.chi2_contingency(ct_cs)
cs_v = cramers_v(ct_cs)

h3 = pd.DataFrame([
    ("Response category x product (8 groups x 3 responses)", "χ² independence", f"χ²({h3_dof}) = {h3_chi2:,.1f}", h3_p, f"Cramér's V = {h3_v:.3f}"),
    ("Monetary relief x issue (top 15 issues)", "χ² independence", f"χ²({h3i_dof}) = {h3i_chi2:,.1f}", h3i_p, f"Cramér's V = {h3i_v:.3f}"),
    ("Response x issue within Checking/savings (top 6 issues)", "χ² independence", f"χ²({cs_dof}) = {cs_chi2:,.1f}", cs_p, f"Cramér's V = {cs_v:.3f}"),
], columns=["test", "method", "statistic", "p_value", "effect_size"])
save_table(h3, "T23_H3_response_tests")
display(h3, relief.round(1), iss_rel.round(1))

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1.05, 1]})
ax = axes[0]
order = relief.index.tolist()
sr = std_resid.loc[order, ["Closed with explanation", "Closed with monetary relief", "Closed with non-monetary relief"]]
lim = np.ceil(np.abs(sr.to_numpy()).max() / 10) * 10
sns.heatmap(sr, cmap="RdBu_r", center=0, vmin=-lim, vmax=lim, annot=True, fmt=".0f", annot_kws={"size": 8}, linewidths=1,
            linecolor="white", cbar_kws={"label": "Adjusted residual (|z| > 2 = notable)", "shrink": 0.8}, ax=ax)
ax.set_xticklabels(["Explanation", "Monetary relief", "Non-monetary relief"], rotation=0)
ax.set_xlabel(""); ax.set_ylabel("")
ax.set_title("H3: response vs product (red = more than expected)")
ax = axes[1]
r = relief.iloc[::-1]
yy = np.arange(len(r))
ax.errorbar(r["monetary_pct"], yy, xerr=[r["monetary_pct"] - r["ci_low"], r["ci_high"] - r["monetary_pct"]], fmt="o", color=PAL[0], ms=6, capsize=3, lw=1.5)
overall = cl["monetary_relief"].mean() * 100
ax.axvline(overall, color=GREY, ls="--", lw=1); ax.text(overall + 0.5, -0.6, f"All closed: {overall:.1f}%", fontsize=8, color=INK2)
ax.set_yticks(yy, [f"{i} (n={int(c):,})" for i, c in zip(r.index, r["closed"])], fontsize=8)
for yi, v in enumerate(r["monetary_pct"]):
    ax.text(r["ci_high"].iloc[yi] + 0.8, yi, f"{v:.1f}%", va="center", fontsize=7.5)
ax.xaxis.set_major_formatter(mtick.PercentFormatter()); ax.set_xlim(0, r["ci_high"].max() + 9)
ax.set_title("Monetary-relief rate by product (95% Wilson CI)")
fig.tight_layout()
save_fig(fig, "F08_H3_response_by_product")

# %% [markdown]
# ### H4. Have recorded response patterns changed over time?
# 2023 contains all the In-progress complaints, so its closed-complaint mix may shift as they close. Every H4
# result is therefore repeated on 2017-2022 only.

# %%
def year_tests(data, label):
    c = data.loc[data["is_closed"] & (data["Company response to consumer"] != "Closed")]
    ct = pd.crosstab(c["year"], c["Company response to consumer"])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    t = data.loc[data["timely_valid"]]
    ctt = pd.crosstab(t["year"], t["Timely response?"])
    chi2t, pt, doft, _ = stats.chi2_contingency(ctt)
    return [(f"Response mix x year ({label})", "χ² independence", f"χ²({dof}) = {chi2:,.1f}", p, f"Cramér's V = {cramers_v(ct):.3f}"),
            (f"Timely response x year ({label})", "χ² independence", f"χ²({doft}) = {chi2t:,.1f}", pt, f"Cramér's V = {cramers_v(ctt):.3f}")]

rows = year_tests(df, "2017-2023") + year_tests(df.loc[df["year"] <= 2022], "2017-2022")
ctp = pd.crosstab(df["year"], df["product_short"].replace({"Student loan": "Payday/personal loan"}))
_c, _p, _d, _ = stats.chi2_contingency(ctp)
rows.append(("Product mix x year (2017-2023)", "χ² independence", f"χ²({_d}) = {_c:,.1f}", _p, f"Cramér's V = {cramers_v(ctp):.3f}"))

# Monetary relief trend, adjusted for product mix
cl2 = df.loc[df["is_closed"]].copy()
cl2["yr_c"] = cl2["year"] - 2017
m_un = smf.logit("monetary_relief ~ yr_c", data=cl2).fit(disp=0)
m_adj = smf.logit("monetary_relief ~ yr_c + C(product_short) + C(Q('Submitted via'))", data=cl2).fit(disp=0)
m_adj22 = smf.logit("monetary_relief ~ yr_c + C(product_short) + C(Q('Submitted via'))", data=cl2.loc[cl2["year"] <= 2022]).fit(disp=0)
for lab, m in [("unadjusted, 2017-2023", m_un), ("adjusted for product + channel, 2017-2023", m_adj), ("adjusted, 2017-2022", m_adj22)]:
    o = np.exp(m.params["yr_c"]); lo_, hi_ = np.exp(m.conf_int().loc["yr_c"])
    rows.append((f"Monetary relief trend ({lab})", "Logistic regression, year as linear term", f"OR/year = {o:.3f} ({lo_:.3f}-{hi_:.3f})", m.pvalues["yr_c"], f"{(o-1)*100:+.1f}% odds per year"))

# Timely response by year, adjusted for product: compare 2021 with all other years
tv = df.loc[df["timely_valid"]].copy()
tv["untimely"] = 1 - tv["timely_yes"]
t_adj = smf.logit("untimely ~ C(year, Treatment(2019)) + C(product_short)", data=tv).fit(disp=0)
o21 = np.exp(t_adj.params["C(year, Treatment(2019))[T.2021]"])
o21ci = np.exp(t_adj.conf_int().loc["C(year, Treatment(2019))[T.2021]"])
rows.append(("Untimely odds 2021 vs 2019, adjusted for product", "Logistic regression", f"OR = {o21:.1f} ({o21ci[0]:.1f}-{o21ci[1]:.1f})", t_adj.pvalues["C(year, Treatment(2019))[T.2021]"], "large"))
h4 = pd.DataFrame(rows, columns=["test", "method", "statistic", "p_value", "effect_size"])
save_table(h4, "T24_H4_time_tests")

untimely_q = df.loc[df["timely_valid"]].groupby("year_quarter").agg(valid=("timely_yes", "size"), untimely_pct=("timely_yes", lambda s: (1 - s.mean()) * 100))
untimely_prod_year = df.loc[df["timely_valid"]].pivot_table(index="product_short", columns="year", values="timely_yes", aggfunc=lambda s: (1 - s.mean()) * 100)
save_table(untimely_q.round(2).reset_index(), "T24b_untimely_by_quarter")
save_table(untimely_prod_year.round(2).reset_index(), "T24c_untimely_pct_by_product_year")
display(h4, untimely_prod_year.round(1))

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 3.9))
ax = axes[0]
uq = untimely_q.copy(); uq.index = pd.PeriodIndex(uq.index, freq="Q").to_timestamp()
ax.bar(uq.index, uq["untimely_pct"], width=70, color=PAL[7])
ax.set_ylabel("% untimely (of valid Yes/No)"); ax.yaxis.set_major_formatter(mtick.PercentFormatter())
pk = uq["untimely_pct"].idxmax()
ax.annotate(f"Peak {uq['untimely_pct'].max():.1f}%\n({pk:%Y} Q{(pk.month-1)//3+1})", (pk, uq["untimely_pct"].max()), xytext=(25, -10), textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="-", color=GREY))
ax.set_title("Untimely responses by quarter")
ax = axes[1]
mr = cl2.groupby("year")["monetary_relief"].agg(["mean", "sum", "size"])
cis = np.array([wilson(a, b) for a, b in zip(mr["sum"], mr["size"])]) * 100
ax.errorbar(mr.index, mr["mean"] * 100, yerr=[mr["mean"] * 100 - cis[:, 0], cis[:, 1] - mr["mean"] * 100], fmt="o-", color=PAL[1], capsize=3, ms=5)
for yv, v in (mr["mean"] * 100).items():
    ax.text(yv + 0.12, v + 0.4, f"{v:.1f}%", fontsize=7.5)
ax.yaxis.set_major_formatter(mtick.PercentFormatter()); ax.set_ylim(15, 32)
ax.set_title("Monetary-relief share of closed complaints by year (95% CI)")
fig.tight_layout()
save_fig(fig, "F09_H4_response_change_over_time")

# %% [markdown]
# ### Hypothesis summary with Holm adjustment

# %%
primary = pd.DataFrame([
    ("H1", "Complaint rate per day differs across years", h1_p, f"Cohen's w = {h1_w:.2f}; trend {(irr-1)*100:+.1f}%/yr"),
    ("H2", "Forwarding interval differs across products", h2_p, f"ε² = {h2_eps2:.3f}; same-day V = {h2_v:.3f}"),
    ("H3", "Response category associated with product", h3_p, f"Cramér's V = {h3_v:.3f}"),
    ("H4", "Response mix changed over time (2017-2022)", h4.loc[2, "p_value"], h4.loc[2, "effect_size"] + "; timely x year " + h4.loc[3, "effect_size"]),
], columns=["id", "alternative_hypothesis", "p_raw", "effect_size"])
primary["p_holm"] = multipletests(primary["p_raw"], method="holm")[1]
primary["decision"] = np.where(primary["p_holm"] < 0.05, "Reject H0", "Do not reject H0")
primary["practical_size"] = [f"Medium (per-day rate {(rate_ratio_22_17-1)*100:.0f}% higher in 2022 than 2017)", "Small; channel matters far more than product",
                             "Small-to-moderate (monetary relief 4% to 33% by product)", "Negligible for response mix (V = 0.05); moderate for timeliness (V = %.2f, 2021 dip)" % cramers_v(pd.crosstab(tv.loc[tv['year'] <= 2022, 'year'], tv.loc[tv['year'] <= 2022, 'Timely response?']))]
t25 = save_table(primary, "T25_hypothesis_summary")
t25

# %% [markdown]
# ## 7. Robustness checks

# %%
rob = []
base = df
d_nd = df.loc[~df.duplicated(key_cols)]
d_nospk = df.loc[~df["spike_month_flag"] & ~df["partial_month_flag"]]
d_web = df.loc[df["Submitted via"] == "Web"]
for lab, d in [("Baseline (all records)", base), ("Drop near-duplicate extras", d_nd), ("Drop Jul+Aug 2023", d_nospk), ("Web submissions only", d_web)]:
    g = [x["forwarding_days"].to_numpy() for _, x in d.groupby("Product") if len(x) > 5]
    H, _ = stats.kruskal(*g); e2 = (H - len(g) + 1) / (len(d) - len(g))
    c = d.loc[d["is_closed"] & (d["Company response to consumer"] != "Closed")].copy()
    c["pt"] = c["product_short"].replace({"Payday/personal loan": "Other loan", "Student loan": "Other loan"})
    v3 = cramers_v(pd.crosstab(c["pt"], c["Company response to consumer"]))
    v4 = cramers_v(pd.crosstab(c.loc[c["year"] <= 2022, "year"], c.loc[c["year"] <= 2022, "Company response to consumer"]))
    tvv = d.loc[d["timely_valid"]]
    rob.append((lab, len(d), round(e2, 4), round(v3, 3), round(v4, 3), round(tvv["timely_yes"].mean() * 100, 2),
                round(c["monetary_relief"].mean() * 100, 2), round(d["forwarding_days"].mean(), 2)))
t26 = save_table(pd.DataFrame(rob, columns=["scenario", "records", "H2_epsilon2", "H3_cramers_v", "H4_cramers_v_2017_22", "timely_pct", "monetary_relief_pct", "mean_forwarding_days"]), "T26_robustness_checks")

# Trend robustness: NB model without Jul 2023 and with a 2018-19 dip indicator
mm2 = mm.loc[mm.index != pd.Period("2023-07", "M")]
nb2 = smf.glm("complaints ~ t_years + C(moy)", data=mm2, family=sm.families.NegativeBinomial(alpha=alpha), offset=mm2["log_days"]).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
print(f"Trend IRR without Jul 2023: {np.exp(nb2.params['t_years']):.3f}  (baseline {irr:.3f})")
t26

# %% [markdown]
# ## 8. Forecasting readiness (business question 9)
# Full forecasting belongs to the Machine Learning track; here the question is whether the history has
# structure a forecaster can use. STL decomposition of the per-day monthly rate (May 2017 - Jul 2023), plus a
# simple 12-month hold-out comparing naive benchmarks the ML track can beat.

# %%
ser = mm["per_day"].copy(); ser.index = ser.index.to_timestamp()
stl = STL(ser, period=12, robust=True).fit()
var_r = np.var(stl.resid)
f_trend = max(0, 1 - var_r / np.var(stl.trend + stl.resid))
f_seas = max(0, 1 - var_r / np.var(stl.seasonal + stl.resid))
acf1 = ser.autocorr(1); acf12 = ser.autocorr(12)

# Hold-out: last 12 complete months (Aug 2022 - Jul 2023), counts
y = mm["complaints"]
train, test = y.iloc[:-12], y.iloc[-12:]
fc = {
    "Naive (last month repeated)": np.repeat(train.iloc[-1], 12),
    "Seasonal naive (same month last year)": y.iloc[-24:-12].to_numpy(),
    "Mean of last 12 months": np.repeat(train.iloc[-12:].mean(), 12),
    "Drift (last 12m mean + trend)": train.iloc[-12:].mean() + (train.iloc[-12:].mean() - train.iloc[-24:-12].mean()) / 12 * (np.arange(1, 13) + 5.5),
}
bt = []
for k_, f in fc.items():
    e = test.to_numpy() - f
    bt.append((k_, np.abs(e).mean(), np.sqrt((e ** 2).mean()), np.abs(e).sum() / test.sum() * 100))
t27 = save_table(pd.DataFrame(bt, columns=["benchmark", "MAE", "RMSE", "WAPE_pct"]).round(1), "T27_forecasting_benchmarks")
t27b = save_table(pd.DataFrame([("Trend strength (STL)", round(f_trend, 2)), ("Seasonal strength (STL)", round(f_seas, 2)),
                                ("Autocorrelation lag 1", round(acf1, 2)), ("Autocorrelation lag 12", round(acf12, 2)),
                                ("Complete months available", len(mm))], columns=["measure", "value"]), "T27b_forecastability")
display(t27b, t27)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
ax = axes[0]
ax.plot(ser.index, ser, color=PAL[0], lw=1.3, label="Observed per-day rate")
ax.plot(ser.index, stl.trend, color=INK, lw=2, label="STL trend")
ax.set_ylabel("Complaints per day"); ax.legend(fontsize=8, loc="upper left")
ax.set_title(f"Trend (strength {f_trend:.2f}) dominates; seasonality weak ({f_seas:.2f})")
ax = axes[1]
tx = test.index.to_timestamp()
ax.plot(tx, test, color=INK, lw=2, marker="o", ms=4, label="Actual")
for (k_, f), col in zip(fc.items(), PAL[:4]):
    ax.plot(tx, f, color=col, lw=1.5, ls="--", label=k_.split(" (")[0])
ax.legend(fontsize=7, loc="upper left"); ax.set_ylabel("Complaints")
ax.tick_params(axis="x", rotation=30, labelsize=8)
ax.set_title("12-month hold-out: naive benchmarks vs actual")
fig.tight_layout()
save_fig(fig, "F10_forecasting_readiness")

# %% [markdown]
# ## 9. Independent SQL reconciliation
# The cleaned table is loaded into an in-memory SQLite database and key figures are recomputed in SQL.
# The run stops if any figure disagrees with pandas.

# %%
con = sqlite3.connect(":memory:")
sql_df = df[["Complaint ID", "Submitted via", "Date submitted", "Date received", "State", "Product", "Issue",
             "Company response to consumer", "Timely response?"]].copy()
sql_df.columns = ["complaint_id", "submitted_via", "date_submitted", "date_received", "state", "product", "issue", "company_response", "timely"]
sql_df["date_submitted"] = sql_df["date_submitted"].dt.strftime("%Y-%m-%d")
sql_df["date_received"] = sql_df["date_received"].dt.strftime("%Y-%m-%d")
sql_df.to_sql("complaints", con, index=False)
queries = {
    "total_complaints": ("SELECT COUNT(*) FROM complaints", n),
    "distinct_complaint_ids": ("SELECT COUNT(DISTINCT complaint_id) FROM complaints", df["Complaint ID"].nunique()),
    "complaints_2022": ("SELECT COUNT(*) FROM complaints WHERE substr(date_submitted,1,4)='2022'", int(annual.loc[2022, "complaints"])),
    "top_product_count": ("SELECT COUNT(*) c FROM complaints GROUP BY product ORDER BY c DESC LIMIT 1", int(prod["complaints"].iloc[0])),
    "top_issue_count": ("SELECT COUNT(*) c FROM complaints GROUP BY issue ORDER BY c DESC LIMIT 1", int(iss["complaints"].iloc[0])),
    "timely_rate_pct": ("SELECT ROUND(100.0*SUM(timely='Yes')/SUM(timely IN ('Yes','No')),2) FROM complaints", round(ty / (ty + tn_) * 100, 2)),
    "in_progress": ("SELECT COUNT(*) FROM complaints WHERE company_response='In progress'", int((~df['is_closed']).sum())),
    "monetary_relief": ("SELECT COUNT(*) FROM complaints WHERE company_response='Closed with monetary relief'", int((df['Company response to consumer'] == 'Closed with monetary relief').sum())),
    "mean_forwarding_days": ("SELECT ROUND(AVG(julianday(date_received)-julianday(date_submitted)),4) FROM complaints", round(fd.mean(), 4)),
    "same_day_forwarded": ("SELECT COUNT(*) FROM complaints WHERE date_received=date_submitted", int((fd == 0).sum())),
    "median_forwarding_days": ("SELECT julianday(date_received)-julianday(date_submitted) d FROM complaints ORDER BY d LIMIT 1 OFFSET (SELECT COUNT(*)/2 FROM complaints)", float(fd.median())),
    "negative_intervals": ("SELECT COUNT(*) FROM complaints WHERE date_received<date_submitted", 0),
}
rec = []
for name, (q, expected) in queries.items():
    got = con.execute(q).fetchone()[0]
    rec.append((name, expected, got, bool(np.isclose(float(got), float(expected)))))
t28 = save_table(pd.DataFrame(rec, columns=["metric", "pandas", "sql", "match"]), "T28_sql_reconciliation")
assert t28["match"].all(), t28
with open(SQL / "validation_queries_sqlite.sql", "w") as fh:
    fh.write("-- Independent validation queries (SQLite). Table: complaints (one row per complaint)\n")
    fh.write("-- Columns: complaint_id, submitted_via, date_submitted, date_received, state, product, issue, company_response, timely\n\n")
    for name, (q, _) in queries.items():
        fh.write(f"-- {name}\n{q};\n\n")
con.close()
print(f"SQL reconciliation: {t28['match'].sum()}/{len(t28)} match")
t28

# %% [markdown]
# ## 10. Shared KPI definitions (integration with the other tracks)
# The brief asks every track to use the same definitions. These definitions and values are exported for the
# Data Analytics dashboard, the ML forecasting prototype and the GenAI assistant (`outputs/kpi_summary.json`).

# %%
kpis = [
    ("Total complaints", "Count of unique Complaint ID", f"{n:,}"),
    ("Annual complaint volume", "Count by year of Date submitted (CFPB receipt); partial years 2017, 2023 compared per day", "; ".join(f"{y}: {c:,}" for y, c in annual["complaints"].items())),
    ("Monthly complaint volume", "Count by calendar month of Date submitted; Aug 2023 partial", f"mean {monthly['complaints'].iloc[:-1].mean():.0f}/month (complete months)"),
    ("Complaints by product (% of total)", "Count and share by Product", f"{prod.index[0]}: {prod['share_pct'].iloc[0]:.1f}%"),
    ("Top issue", "Most frequent Issue", f"{iss.index[0]}: {iss['complaints'].iloc[0]:,} ({iss['share_pct'].iloc[0]:.1f}%)"),
    ("Company response distribution", "Share of each Company response to consumer value (all records)", "; ".join(f"{i}: {s:.1f}%" for i, s in resp["share_pct"].items())),
    ("Timely-response rate", "Yes / (Yes + No); blanks (In progress) excluded and reported separately", f"{ty/(ty+tn_)*100:.2f}% ({ty:,}/{ty+tn_:,}); excluded {(~df['timely_valid']).sum():,}"),
    ("In-progress complaints", "Company response to consumer = 'In progress'", f"{(~df['is_closed']).sum():,}"),
    ("CFPB forwarding interval", "Date received - Date submitted, days (NOT company response time)", f"mean {fd.mean():.2f}, median {fd.median():.0f}, {(fd==0).mean():.1%} same day"),
    ("Monetary-relief rate", "Closed with monetary relief / closed complaints (In progress excluded)", f"{cl2['monetary_relief'].mean()*100:.1f}%"),
    ("YoY change", "Change in per-day complaint rate vs prior year", "; ".join(f"{y}: {v:+.1f}%" for y, v in annual["yoy_change_per_day_pct"].dropna().items())),
]
t29 = save_table(pd.DataFrame(kpis, columns=["kpi", "definition", "value"]), "T29_shared_kpi_definitions")
summary = {
    "dataset": "CFPB consumer complaints about Bank of America, 1 May 2017 - 28 Aug 2023",
    "records": n, "period_start": str(dt_sub.min().date()), "period_end": str(dt_sub.max().date()),
    "annual_volume": {int(k): int(v) for k, v in annual["complaints"].items()},
    "annual_per_day": {int(k): round(float(v), 2) for k, v in annual["per_day"].items()},
    "product_counts": {k: int(v) for k, v in prod["complaints"].items()},
    "top10_issues": {k: int(v) for k, v in iss["complaints"].head(10).items()},
    "company_response_counts": {k: int(v) for k, v in resp["complaints"].items()},
    "timely": {"yes": int(ty), "no": int(tn_), "excluded_in_progress": int((~df['timely_valid']).sum()), "rate_pct": round(ty / (ty + tn_) * 100, 2)},
    "forwarding_days": {"mean": round(float(fd.mean()), 2), "median": float(fd.median()), "same_day_pct": round(float((fd == 0).mean() * 100), 2), "max": int(fd.max())},
    "monetary_relief_rate_closed_pct": round(float(cl2["monetary_relief"].mean() * 100), 2),
    "notes": ["Forwarding interval is CFPB processing time, not company response time.",
              "Blank timely values are In progress and excluded from the timely rate.",
              "Complaints are consumer reports, not proof of misconduct."],
}
(ROOT / "outputs" / "kpi_summary.json").write_text(json.dumps(summary, indent=2))
t29

# %% [markdown]
# ## 11. Business questions answered

# %%
answers = [
    (1, "How have complaint volumes changed 2017-2023?", f"Per-day rate rose from {annual.loc[2017,'per_day']:.1f} (2017) to {annual.loc[2022,'per_day']:.1f} (2022), +{(rate_ratio_22_17-1)*100:.0f}%; 2023 to 28 Aug is {annual.loc[2023,'per_day']:.1f}/day ({t07b.iloc[-1,2]:+.1f}% vs same period 2022). Trend {(irr-1)*100:+.1f}%/yr (H1).", "Answered"),
    (2, "Which products have the highest volumes?", f"Checking/savings {prod['share_pct'].iloc[0]:.1f}%, credit/prepaid card {prod['share_pct'].iloc[1]:.1f}%, credit reporting {prod['share_pct'].iloc[2]:.1f}%; top 3 = {prod['cumulative_pct'].iloc[2]:.1f}%.", "Answered"),
    (3, "Most frequently reported issues?", f"'{iss.index[0]}' ({iss['share_pct'].iloc[0]:.1f}%), then '{iss.index[1]}' and '{iss.index[2]}'.", "Answered"),
    (4, "How do issues differ across products?", "Issues are product-specific by design; concentration varies (table T13). Account management dominates checking/savings; purchase disputes dominate cards.", "Answered (descriptive)"),
    (5, "Time between CFPB receipt and forwarding?", f"Mean {fd.mean():.2f} days, median 0; {(fd==0).mean():.1%} same day; {(fd>30).sum():,} over 30 days. Channel, especially referrals, drives delay more than product (H2).", "Answered"),
    (6, "Most frequent company response categories?", f"Closed with explanation {resp.loc['Closed with explanation','share_pct']:.1f}%, monetary relief {resp.loc['Closed with monetary relief','share_pct']:.1f}%, non-monetary relief {resp.loc['Closed with non-monetary relief','share_pct']:.1f}%.", "Answered"),
    (7, "Percentage with a recorded timely response?", f"{ty/(ty+tn_)*100:.2f}% of {ty+tn_:,} valid records; {(~df['timely_valid']).sum():,} in progress excluded.", "Answered"),
    (8, "Have patterns and responses changed over time?", f"Yes, partly: product mix shifted from mortgage ({prod_year_share.loc[2017,'Mortgage']:.0f}% to {prod_year_share.loc[2023,'Mortgage']:.0f}%) toward checking/savings, credit reporting and money transfer; the closed-response mix barely moved (V = 0.05); timely rate fell to {timely_year.loc[2021,'timely_pct']:.1f}% in 2021 and has not fully recovered (H4).", "Answered"),
    (9, "Can history support forecasting?", f"Partly: strong trend (STL {f_trend:.2f}), weak seasonality ({f_seas:.2f}), structural breaks (late-2018 dip, Jul 2023 spike). Benchmarks in table T27 for the ML track.", "Partly answered"),
    (10, "Dashboard / AI assistant access?", "Outside the Data Science scope; shared KPI definitions and kpi_summary.json supplied to the Analytics and GenAI tracks.", "Supported via integration"),
    ("-", "Why complaints happened, or whether they were resolved satisfactorily", "Not answerable: no narratives, no resolution outcome or consumer satisfaction field, no company response dates.", "Cannot be answered"),
    ("-", "Company response time", "Not answerable: only the CFPB forwarding date exists; no company response date.", "Cannot be answered"),
    ("-", "Complaint rates per customer or per account", "Not answerable: no customer or account base (denominator).", "Cannot be answered"),
]
t30 = save_table(pd.DataFrame(answers, columns=["no", "question", "answer", "status"]), "T30_business_questions_answered")
t30

# %% [markdown]
# ## 12. Limitations and alternative explanations
# * **Reports, not verified facts.** Complaints are consumer allegations; counts measure reporting, not misconduct.
# * **No denominator.** Rising volume may reflect customer-base growth, digital adoption, CFPB outreach or
#   public awareness, not worse service. Rates per customer cannot be computed.
# * **Partial periods and censoring.** 2017 and 2023 are partial years; August 2023 is partial and thin; all
#   1,494 In-progress complaints are from May–Aug 2023, so 2023 response mixes are provisional.
# * **Forwarding interval ≠ response time.** It is CFPB processing time, mostly 0 days; referrals from other
#   agencies add delay outside the bank's control.
# * **Response categories are self-classified.** "Closed with explanation" is the company's classification
#   and does not show whether the consumer was satisfied. The public-response field is almost always "chooses
#   not to provide a public response" (96.5%), so it carries little information.
# * **Category changes.** CFPB product and issue lists are revised from time to time, so some mix shifts may be
#   relabelling rather than real change.
# * **Unexplained anomalies.** The July 2023 spike and the late-2018 dip have no explanatory field in the data.
# * **Large-sample significance.** Every test is significant; effect sizes show several associations are small.
# * **Association only.** No result is causal.

# %% [markdown]
# ## 13. Summary

# %%
success = pd.DataFrame([
    ("All ten data-preparation requirements covered", "Sections 2-4, Tables T01-T06", "Met"),
    ("At least three research questions / hypotheses", "Four (H1-H4), methods matched to data, effect sizes, Holm", "Met"),
    ("Statistical tests only where assumptions hold", "Rank tests for skewed intervals; sparse χ² cells merged; NB for overdispersion", "Met"),
    ("At least three supported findings", "Five key findings (report)", "Met"),
    ("Key figures reconcile with independent SQL", f"{t28['match'].sum()}/{len(t28)} match", "Met"),
    ("Original dataset preserved", "Asserted unchanged after run", "Met"),
    ("Notebook reproduces end to end", "Restart & Run All; seed 42", "Met"),
], columns=["criterion", "evidence", "status"])
save_table(success, "T31_success_criteria")
print("Figures:", len(list(FIG.glob('*.png'))), "| Tables:", len(list(TAB.glob('*.csv'))))
success
