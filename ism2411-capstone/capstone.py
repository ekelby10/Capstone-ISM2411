"""
ISM2411 Capstone — Accounts Payable Ledger Analysis
Dataset: data/capstone_accounting.csv (5,000 raw rows -> 4,869 clean rows)
Purpose: Clean the accounting CSV, answer four business questions, save charts in charts/,
         and save the cleaned table to data/clean_data.csv.

Intro:
"I started with 5,000 rows in capstone_accounting.csv, cleaned up bad dates,
duplicates, and weird values, and ended up with 4,869 clean rows."

AI Disclosure: Used AI to help with pandas and matplotlib syntax, cleaning steps,
and writing/editing parts of the project text.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
# First I load the CSV file and print the shape, top rows, info, and missing values so I can see what I'm working with.
DATA_FILE = "data/capstone_accounting.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Next I clean up the data so all the numbers, dates, and categories line up right.

# Make column names lowercase and swap spaces for underscores so they're easier to type
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Strip extra spaces on text columns so words with spaces don't count as separate groups
for col in ["vendor", "expense_category", "department", "payment_terms"]:
    df[col] = df[col].str.strip()

# Turn invoice_date into real dates and turn broken dates into NaT
df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")

# Drop rows missing a valid invoice_date since I need dates for monthly and quarterly stuff
df = df.dropna(subset=["invoice_date"])

# Take off $ and commas and convert amount to float so I can do math on it
df["amount"] = (
    df["amount"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

# Drop 9999 in days_to_pay because that looks like a placeholder code instead of real days
df = df[df["days_to_pay"] != 9999]

# Fill blank departments with "Unknown" so I don't lose those dollar amounts
df["department"] = df["department"].fillna("Unknown")

# Fill missing days_to_pay with the median so one huge number doesn't throw it off
df["days_to_pay"] = df["days_to_pay"].fillna(df["days_to_pay"].median())

# Fix capitalization and spellcheck typos in expense_category
df["expense_category"] = df["expense_category"].str.title()
df["expense_category"] = df["expense_category"].replace({
    "Sofware": "Software",
    "Office Suplies": "Office Supplies",
})

# Remove duplicate rows so the same row isn't counted twice
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# Here I make new columns for month, quarter, credits, allowed days, and late invoices,
# and save positive amounts in invoices_pos for the first three questions.
df["month"] = df["invoice_date"].dt.month
df["quarter"] = df["invoice_date"].dt.quarter
df["is_credit"] = df["amount"] < 0
df["allowed_days"] = df["payment_terms"].str.extract(r"(\d+)").astype(float)
df["is_late"] = df["days_to_pay"] > df["allowed_days"]

# Keep rows with amount >= 0 in invoices_pos; negative credit rows get checked in Q4.
invoices_pos = df[df["amount"] >= 0].copy()

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())

os.makedirs("charts", exist_ok=True)
sns.set_theme(style="whitegrid")

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Software drove the highest positive-invoice spend at $5,951,716.12, which was not consistent across all departments.
cat_spend = (
    invoices_pos.groupby("expense_category")["amount"]
    .sum()
    .sort_values(ascending=False)
)
cat_pct = (cat_spend / cat_spend.sum()) * 100
print("\n--- Q1: Total Spend by Expense Category (Positive Invoices) ---")
for cat, val in cat_spend.items():
    print(f"{cat}: ${val:,.2f} ({cat_pct[cat]:.1f}%)")

dept_top_cat = (
    invoices_pos.groupby(["department", "expense_category"])["amount"]
    .sum()
    .reset_index()
    .sort_values(["department", "amount"], ascending=[True, False])
    .groupby("department")
    .first()
)
print("\nTop Expense Category by Department:")
print(dept_top_cat)

plt.figure(figsize=(9, 5))
sns.barplot(x=cat_spend.index, y=cat_spend.values, palette="Blues_d", hue=cat_spend.index, legend=False)
plt.title("Total Accounts Payable Spend by Expense Category")
plt.xlabel("Expense Category")
plt.ylabel("Total Spend ($ USD)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("charts/q1_spend_by_category.png", dpi=150, bbox_inches="tight")
plt.close()
# Finding: Software drove the highest positive-invoice spend at $5,951,716.12, which was not consistent across all departments.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# The positive invoice spend averaged $1,652,683.41 per month and spiked at year-end and start of year, while dipping lowest in July and May.
monthly_spend = invoices_pos.groupby("month")["amount"].sum().reindex(range(1, 13), fill_value=0)
monthly_avg = monthly_spend.mean()
monthly_diff_pct = ((monthly_spend - monthly_avg) / monthly_avg) * 100

print("\n--- Q2: Monthly Spend vs. Annual Monthly Average ---")
print(f"Monthly Average Spend: ${monthly_avg:,.2f}")
for m, val in monthly_spend.items():
    print(f"Month {m:02d}: ${val:,.2f} ({monthly_diff_pct[m]:+.1f}% vs. avg)")

plt.figure(figsize=(9, 5))
plt.plot(monthly_spend.index, monthly_spend.values, marker="o", linewidth=2, color="#1f77b4", label="Monthly Spend")
plt.axhline(monthly_avg, color="#d62728", linestyle="--", linewidth=1.5, label=f"Monthly Avg (${monthly_avg:,.0f})")
plt.title("Monthly Accounts Payable Spend vs. Annual Average")
plt.xlabel("Month (1 = Jan, 12 = Dec)")
plt.ylabel("Total Spend ($ USD)")
plt.xticks(range(1, 13))
plt.legend()
plt.tight_layout()
plt.savefig("charts/q2_monthly_seasonality.png", dpi=150, bbox_inches="tight")
plt.close()
# Finding: The positive invoice spend averaged $1,652,683.41 per month and spiked at year-end and start of year, while dipping lowest in July and May.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Late payment rates were highest on Net 15 positive invoices at 51.8% across 1,491 invoices, whereas Net 30 was 27.7% over 2,253 invoices, and Net 60 was 25.0% over 993 invoices.
terms_summary = (
    invoices_pos.groupby("payment_terms")
    .agg(
        invoice_count=("amount", "count"),
        avg_amount=("amount", "mean"),
        median_amount=("amount", "median"),
        avg_days_to_pay=("days_to_pay", "mean"),
        late_rate_pct=("is_late", lambda s: s.mean() * 100),
    )
    .reindex(["Net 15", "Net 30", "Net 60"])
)
print("\n--- Q3: Invoice Size & Payment Speed by Payment Terms ---")
print(terms_summary)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
sns.barplot(x=terms_summary.index, y=terms_summary["avg_amount"], ax=axes[0], palette="Greens_d", hue=terms_summary.index, legend=False)
axes[0].set_title("Average Invoice Amount by Payment Terms")
axes[0].set_xlabel("Payment Terms")
axes[0].set_ylabel("Average Amount ($ USD)")

sns.barplot(x=terms_summary.index, y=terms_summary["avg_days_to_pay"], ax=axes[1], palette="Oranges_d", hue=terms_summary.index, legend=False)
axes[1].set_title("Average Days to Pay by Payment Terms")
axes[1].set_xlabel("Payment Terms")
axes[1].set_ylabel("Average Days to Pay")

plt.tight_layout()
plt.savefig("charts/q3_payment_terms_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
# Finding: Late payment rates were highest on Net 15 positive invoices at 51.8% across 1,491 invoices, whereas Net 30 was 27.7% over 2,253 invoices, and Net 60 was 25.0% over 993 invoices.

# ── 8. BUSINESS QUESTION 4 ────────────────────────────────────
# Equipment had the largest negative-invoice total at -$92,486.47 over 591 total rows.
credit_by_cat = (
    df.groupby("expense_category")
    .agg(
        total_rows=("amount", "count"),
        credit_rows=("is_credit", "sum"),
        credit_rate_pct=("is_credit", lambda s: s.mean() * 100),
        credit_dollar_total=("amount", lambda s: s[s < 0].sum()),
    )
    .sort_values("credit_rate_pct", ascending=False)
)
print("\n--- Q4: Negative Amount (Credit Memo) Share by Expense Category ---")
print(credit_by_cat)

plt.figure(figsize=(9, 5))
sns.barplot(x=credit_by_cat.index, y=credit_by_cat["credit_rate_pct"], palette="Reds_d", hue=credit_by_cat.index, legend=False)
plt.title("Share of Negative Invoices (Credits) by Expense Category")
plt.xlabel("Expense Category")
plt.ylabel("Credit Invoice Share (%)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("charts/q4_credit_share_by_category.png", dpi=150, bbox_inches="tight")
plt.close()
# Finding: Equipment had the largest negative-invoice total at -$92,486.47 over 591 total rows.

# ── 9. SAVE CLEAN DATA ────────────────────────────────────────
# Last, I save clean_data.csv and the four chart images, and if I had more time I'd check
# specific vendors for late payments and look closer at why Equipment has so many credits.
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv and 4 charts saved to charts/")