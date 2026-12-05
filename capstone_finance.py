# ISM2411 Capstone - Small Business Loan Portfolio Analysis
# Author: Kaitlyn Carey
# Date: 12/6/26

import pandas as pd
import matplotlib.pyplot as plt

# 1. LOAD DATA
df = pd.read_csv("data/capstone_finance.csv")

# Display the first five rows
print(df.head())

# Inspect the dataset
print(df.shape)

print(df.info())

print(df.isnull().sum())

print(df.describe())

# DATA INSPECTION NOTES
# The dataset contains 5,000 rows and 11 columns.
# Application Date has 30 missing values.
# Region has 128 missing values.
# Credit Score has 91 missing values.
# Loan Amount and Profit are stored as text.
# Application Date needs to be converted into a date format.
# Employees contains an unusually high maximum value of 9999.

print(df.loc[df["Employees"] == 9999, [
    "Loan ID", "Industry", "Region", "Employees", "Loan Amount", "Loan Status"
]].to_string(index=False))

# Flag unusually high employee counts
df["Employee Count Flag"] = df["Employees"] == 9999
print(df["Employee Count Flag"].value_counts())

# Standardize industry names
df["Industry"] = df["Industry"].str.strip().str.title()

# Correct spelling mistakes
df["Industry"] = df["Industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})

# Check industry categories
print(df["Industry"].value_counts())

# Clean missing region values
df["Region"] = df["Region"].fillna("Unknown")

# Check region categories
print(df["Region"].value_counts())

# Check credit score range
print(df["Credit Score"].describe())

# Keep missing credit scores as NaN
# This preserves the original data instead of guessing scores
print("Missing credit scores:", df["Credit Score"].isnull().sum())

# Convert Loan Amount from text to numbers
df["Loan Amount"] = (
    df["Loan Amount"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

# Check the conversion
print(df["Loan Amount"].describe())

# Convert Profit from text to numbers
df["Profit"] = (
    df["Profit"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

# Check the conversion
print(df["Profit"].describe())

# Convert Application Date to datetime
df["Application Date"] = pd.to_datetime(
    df["Application Date"],
    errors="coerce"
)

# Check missing dates
print("Missing application dates:", df["Application Date"].isnull().sum())

# Inspect dates that could not be converted
print(df[df["Application Date"].isnull()][["Loan ID", "Application Date"]].head(15))

# Check for duplicate loan records
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate Loan IDs:", df["Loan ID"].duplicated().sum())

# Inspect duplicate loan records
duplicates = df[df.duplicated(keep=False)]
print(duplicates.sort_values("Loan ID").head(20))

print("Are all repeated Loan IDs exact duplicates:", df.duplicated(subset=["Loan ID"], keep=False).sum() == df.duplicated().sum())

# Compare records with repeated Loan IDs
duplicate_ids = df[df.duplicated(subset=["Loan ID"], keep=False)]
print(duplicate_ids.sort_values("Loan ID").to_string(index=False))

# Remove exact duplicate records
df = df.drop_duplicates()

# Confirm duplicates were removed
print("Rows after removing duplicates:", len(df))
print("Remaining duplicate rows:", df.duplicated().sum())
print("Remaining duplicate Loan IDs:", df["Loan ID"].duplicated().sum())

# Check loan status categories
print(df["Loan Status"].value_counts())

# Check interest rate range
print(df["Interest Rate"].describe())

# Check loan term values
print(df["Term Months"].value_counts().sort_index())

# Check credit score values
print(df["Credit Score"].describe())

# Check for credit scores outside the expected range
print("Scores below 300:", (df["Credit Score"] < 300).sum())
print("Scores above 850:", (df["Credit Score"] > 850).sum())

# Create a loan amount category
df["Loan Size"] = pd.cut(
    df["Loan Amount"],
    bins=[0, 50000, 100000, 250000, float("inf")],
    labels=["Small", "Medium", "Large", "Very Large"]
)

# Check loan size categories
print(df["Loan Size"].value_counts())

# Categorize loans by profit or loss
df["Profit Category"] = df["Profit"].apply(
    lambda x: "Profit" if x > 0 else "Loss" if x < 0 else "Break Even"
)

# Check profit categories
print(df["Profit Category"].value_counts())

# DESCRIPTIVE SUMMARY

print("\n--- DESCRIPTIVE SUMMARY ---")

print("Total loans:", len(df))
print("Average loan amount:", df["Loan Amount"].mean())
print("Average interest rate:", df["Interest Rate"].mean())
print("Average credit score:", df["Credit Score"].mean())
print("Average profit:", df["Profit"].mean())
print("\nLoan status breakdown:")
print(df["Loan Status"].value_counts())

# BUSINESS QUESTION 1:
# Which industries generate the highest average profit?

industry_profit = df.groupby("Industry")["Profit"].mean().sort_values(ascending=False)

print("\n--- AVERAGE PROFIT BY INDUSTRY ---")
print(industry_profit)

# BUSINESS QUESTION 2:
# How does loan status relate to average profit?

status_profit = df.groupby("Loan Status")["Profit"].mean().sort_values(ascending=False)

print("\n--- AVERAGE PROFIT BY LOAN STATUS ---")
print(status_profit)

# BUSINESS QUESTION 3:
# How does loan size relate to average profit?

loan_size_profit = df.groupby("Loan Size", observed=True)["Profit"].mean()

print("\n--- AVERAGE PROFIT BY LOAN SIZE ---")
print(loan_size_profit)

# CHART 1: AVERAGE PROFIT BY INDUSTRY

industry_profit.plot(kind="bar", figsize=(10, 6))

plt.title("Average Profit by Industry")
plt.xlabel("Industry")
plt.ylabel("Average Profit ($)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig("charts/profit_by_industry.png")
plt.show()

# CHART 2: AVERAGE PROFIT BY LOAN STATUS

status_profit.plot(kind="bar", figsize=(8, 6))

plt.title("Average Profit by Loan Status")
plt.xlabel("Loan Status")
plt.ylabel("Average Profit ($)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("charts/profit_by_status.png")
plt.show()

# CHART 3: AVERAGE PROFIT BY LOAN SIZE

loan_size_profit.plot(kind="bar", figsize=(8, 6))

plt.title("Average Profit by Loan Size")
plt.xlabel("Loan Size")
plt.ylabel("Average Profit ($)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("charts/profit_by_loan_size.png")
plt.show()

# SAVE CLEAN DATA

df.to_csv("data/cleaned_loan_portfolio.csv", index=False)

print("\nCleaned dataset saved successfully!")