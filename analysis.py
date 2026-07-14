"""
Trader Performance vs Market Sentiment - Analysis Script
Primetrade.ai Data Science Intern Assignment

This script performs the full analysis and saves all charts/tables to disk.
It mirrors exactly what is in the Jupyter notebook, cell by cell.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.titleweight"] = "bold"

CHART_DIR = "charts"
import os
os.makedirs(CHART_DIR, exist_ok=True)

def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{CHART_DIR}/{name}.png", bbox_inches="tight")
    plt.close(fig)

# ============================================================
# PART A: DATA PREPARATION
# ============================================================

print("="*70)
print("PART A: DATA PREPARATION")
print("="*70)

# ---- Load ----
fg = pd.read_csv("data/fear_greed_index.csv")
th = pd.read_csv("data/historical_data.csv")

print(f"\nFear/Greed dataset: {fg.shape[0]} rows, {fg.shape[1]} columns")
print(f"Columns: {fg.columns.tolist()}")
print(f"Missing values:\n{fg.isna().sum()}")
print(f"Duplicate rows: {fg.duplicated().sum()}")

print(f"\nHistorical trades dataset: {th.shape[0]} rows, {th.shape[1]} columns")
print(f"Columns: {th.columns.tolist()}")
print(f"Missing values:\n{th.isna().sum()}")
print(f"Duplicate rows: {th.duplicated().sum()}")

# ---- Clean / typecast ----
fg["date"] = pd.to_datetime(fg["date"]).dt.date
fg = fg[["date", "value", "classification"]].rename(
    columns={"value": "fg_value", "classification": "sentiment"}
)

# Simplify to two-way Fear/Greed bucket (keep 5-way too)
def bucket_sentiment(x):
    if "Fear" in x:
        return "Fear"
    elif "Greed" in x:
        return "Greed"
    return "Neutral"

fg["sentiment_bucket"] = fg["sentiment"].apply(bucket_sentiment)

th["timestamp_ist"] = pd.to_datetime(th["Timestamp IST"], format="%d-%m-%Y %H:%M")
th["date"] = th["timestamp_ist"].dt.date

print(f"\nTrade data date range: {th['date'].min()} to {th['date'].max()}")
print(f"Sentiment data date range: {fg['date'].min()} to {fg['date'].max()}")
print(f"Unique trader accounts: {th['Account'].nunique()}")
print(f"Unique coins traded: {th['Coin'].nunique()}")

# ---- Merge (align by date) ----
merged = th.merge(fg, on="date", how="inner")
print(f"\nRows after merging trades with sentiment on date: {merged.shape[0]}")
print(f"Rows dropped (no sentiment match): {th.shape[0] - merged.shape[0]}")

# is_win flag at trade level (only meaningful for closing trades with nonzero PnL entries)
merged["is_closing_trade"] = merged["Closed PnL"] != 0
merged["is_win"] = merged["Closed PnL"] > 0
merged["is_long"] = merged["Direction"].isin(["Buy", "Open Long", "Close Short", "Short > Long"])
merged["is_short"] = merged["Direction"].isin(["Sell", "Open Short", "Close Long", "Long > Short"])

merged.to_csv("outputs/merged_trades.csv", index=False)

# ============================================================
# Daily / per-account metrics
# ============================================================
print("\n" + "="*70)
print("Building daily per-account metrics")
print("="*70)

daily_acct = (
    merged.groupby(["Account", "date"])
    .agg(
        daily_pnl=("Closed PnL", "sum"),
        n_trades=("Closed PnL", "count"),
        n_closing_trades=("is_closing_trade", "sum"),
        n_wins=("is_win", "sum"),
        avg_trade_size_usd=("Size USD", "mean"),
        total_volume_usd=("Size USD", "sum"),
        n_long=("is_long", "sum"),
        n_short=("is_short", "sum"),
        avg_fee=("Fee", "mean"),
        sentiment=("sentiment", "first"),
        sentiment_bucket=("sentiment_bucket", "first"),
        fg_value=("fg_value", "first"),
    )
    .reset_index()
)

daily_acct["win_rate"] = np.where(
    daily_acct["n_closing_trades"] > 0,
    daily_acct["n_wins"] / daily_acct["n_closing_trades"],
    np.nan,
)
daily_acct["long_short_ratio"] = np.where(
    daily_acct["n_short"] > 0,
    daily_acct["n_long"] / daily_acct["n_short"],
    np.nan,
)

# Leverage proxy: trade notional relative to trader's own typical position size
# (true margin/leverage not in the data, so we build a proxy using Size USD / Start Position value)
merged["start_position_usd_abs"] = merged["Start Position"].abs() * merged["Execution Price"]
merged["leverage_proxy"] = np.where(
    merged["start_position_usd_abs"] > 1,
    merged["Size USD"] / merged["start_position_usd_abs"].clip(lower=1),
    np.nan,
)
lev_by_acct_day = (
    merged.groupby(["Account", "date"])["leverage_proxy"].median().reset_index()
)
daily_acct = daily_acct.merge(lev_by_acct_day, on=["Account", "date"], how="left")

daily_acct.to_csv("outputs/daily_account_metrics.csv", index=False)
print(f"Daily account-level metric rows: {daily_acct.shape}")

# ============================================================
# Daily aggregate (all accounts combined) - for sentiment-level comparison
# ============================================================
daily_all = (
    merged.groupby("date")
    .agg(
        total_pnl=("Closed PnL", "sum"),
        n_trades=("Closed PnL", "count"),
        n_wins=("is_win", "sum"),
        n_closing=("is_closing_trade", "sum"),
        total_volume=("Size USD", "sum"),
        avg_trade_size=("Size USD", "mean"),
        n_long=("is_long", "sum"),
        n_short=("is_short", "sum"),
        active_accounts=("Account", "nunique"),
        sentiment=("sentiment", "first"),
        sentiment_bucket=("sentiment_bucket", "first"),
        fg_value=("fg_value", "first"),
    )
    .reset_index()
)
daily_all["win_rate"] = daily_all["n_wins"] / daily_all["n_closing"].replace(0, np.nan)
daily_all["pnl_per_trade"] = daily_all["total_pnl"] / daily_all["n_trades"]
daily_all["long_short_ratio"] = daily_all["n_long"] / daily_all["n_short"].replace(0, np.nan)
daily_all.to_csv("outputs/daily_aggregate_metrics.csv", index=False)

print("\nSaved: outputs/merged_trades.csv, outputs/daily_account_metrics.csv, outputs/daily_aggregate_metrics.csv")
print(f"\nSentiment day counts in trading window:\n{daily_all['sentiment_bucket'].value_counts()}")
