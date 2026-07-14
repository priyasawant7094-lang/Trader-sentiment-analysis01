"""
Part B: Analysis - sentiment vs performance, behavior, segmentation
Run after analysis.py (uses saved outputs)
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 110
CHART_DIR = "charts"

def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{CHART_DIR}/{name}.png", bbox_inches="tight")
    plt.close(fig)

daily_acct = pd.read_csv("outputs/daily_account_metrics.csv")
daily_all = pd.read_csv("outputs/daily_aggregate_metrics.csv")
merged = pd.read_csv("outputs/merged_trades.csv")

# recompute leverage proxy (trade notional relative to trader's existing position size)
merged["start_position_usd_abs"] = merged["Start Position"].abs() * merged["Execution Price"]
merged["leverage_proxy"] = np.where(
    merged["start_position_usd_abs"] > 1,
    merged["Size USD"] / merged["start_position_usd_abs"].clip(lower=1),
    np.nan,
)


order = ["Fear", "Neutral", "Greed"]
colors = {"Fear": "#d64550", "Neutral": "#9a9a9a", "Greed": "#2f9e44"}

# ============================================================
# Q1: Does performance differ between Fear vs Greed days?
# ============================================================
print("="*70)
print("Q1: PERFORMANCE BY SENTIMENT")
print("="*70)

perf_by_sent = daily_acct.groupby("sentiment_bucket").agg(
    mean_daily_pnl=("daily_pnl", "mean"),
    median_daily_pnl=("daily_pnl", "median"),
    mean_win_rate=("win_rate", "mean"),
    std_daily_pnl=("daily_pnl", "std"),
    n_trader_days=("daily_pnl", "count"),
).reindex(order)
print(perf_by_sent)
perf_by_sent.to_csv("outputs/table_performance_by_sentiment.csv")

# drawdown proxy: worst single-day pnl per trader, compared by sentiment
dd = daily_acct.groupby("sentiment_bucket")["daily_pnl"].quantile(0.05).reindex(order)
dd.name = "p5_daily_pnl_drawdown_proxy"
dd.to_csv("outputs/table_drawdown_proxy.csv")
print("\nDrawdown proxy (5th percentile of daily PnL) by sentiment:")
print(dd)

# Statistical test: Fear vs Greed daily PnL (Mann-Whitney, robust to skew)
fear_pnl = daily_acct.loc[daily_acct.sentiment_bucket == "Fear", "daily_pnl"].dropna()
greed_pnl = daily_acct.loc[daily_acct.sentiment_bucket == "Greed", "daily_pnl"].dropna()
u_stat, p_val = stats.mannwhitneyu(fear_pnl, greed_pnl, alternative="two-sided")
print(f"\nMann-Whitney U test, Fear vs Greed daily PnL: U={u_stat:.0f}, p={p_val:.4f}")

fear_wr = daily_acct.loc[daily_acct.sentiment_bucket == "Fear", "win_rate"].dropna()
greed_wr = daily_acct.loc[daily_acct.sentiment_bucket == "Greed", "win_rate"].dropna()
u2, p2 = stats.mannwhitneyu(fear_wr, greed_wr, alternative="two-sided")
print(f"Mann-Whitney U test, Fear vs Greed win rate: U={u2:.0f}, p={p2:.4f}")

with open("outputs/stat_tests.txt", "w") as f:
    f.write(f"Mann-Whitney U (daily PnL, Fear vs Greed): U={u_stat:.0f}, p={p_val:.4f}\n")
    f.write(f"Mann-Whitney U (win rate, Fear vs Greed): U={u2:.0f}, p={p2:.4f}\n")

# Chart 1: Distribution of daily PnL per trader-day by sentiment (boxplot, clipped)
fig, ax = plt.subplots(figsize=(7,5))
plot_df = daily_acct[daily_acct.sentiment_bucket.isin(order)].copy()
clip_val = plot_df["daily_pnl"].quantile(0.98)
plot_df["daily_pnl_clip"] = plot_df["daily_pnl"].clip(-clip_val, clip_val)
sns.boxplot(data=plot_df, x="sentiment_bucket", y="daily_pnl_clip", order=order,
            palette=colors, showfliers=False, ax=ax)
ax.axhline(0, color="black", lw=0.8, ls="--")
ax.set_title("Daily PnL per Trader by Market Sentiment")
ax.set_xlabel("Sentiment"); ax.set_ylabel("Daily Closed PnL (USD, clipped at 98th pct)")
save(fig, "01_daily_pnl_by_sentiment")

# Chart 2: Mean win rate by sentiment (bar)
fig, ax = plt.subplots(figsize=(6,5))
wr = daily_acct.groupby("sentiment_bucket")["win_rate"].mean().reindex(order)
bars = ax.bar(order, wr.values, color=[colors[o] for o in order])
for b, v in zip(bars, wr.values):
    ax.text(b.get_x()+b.get_width()/2, v+0.005, f"{v:.1%}", ha="center", fontweight="bold")
ax.set_title("Average Trader Win Rate by Market Sentiment")
ax.set_ylabel("Win Rate")
save(fig, "02_winrate_by_sentiment")

# ============================================================
# Q2: Behavior change by sentiment (frequency, leverage, long/short, size)
# ============================================================
print("\n" + "="*70)
print("Q2: BEHAVIOR BY SENTIMENT")
print("="*70)

behavior = daily_acct.groupby("sentiment_bucket").agg(
    avg_trades_per_day=("n_trades", "mean"),
    avg_trade_size_usd=("avg_trade_size_usd", "mean"),
    avg_leverage_proxy=("leverage_proxy", "median"),
    avg_long_short_ratio=("long_short_ratio", "median"),
).reindex(order)
print(behavior)
behavior.to_csv("outputs/table_behavior_by_sentiment.csv")

# Chart 3: trades per day & avg size by sentiment
fig, axes = plt.subplots(1, 2, figsize=(12,5))
b1 = behavior["avg_trades_per_day"]
axes[0].bar(order, b1.values, color=[colors[o] for o in order])
axes[0].set_title("Avg Trades / Trader / Day")
for i,v in enumerate(b1.values):
    axes[0].text(i, v+0.1, f"{v:.1f}", ha="center", fontweight="bold")

b2 = behavior["avg_trade_size_usd"]
axes[1].bar(order, b2.values, color=[colors[o] for o in order])
axes[1].set_title("Avg Trade Size (USD)")
for i,v in enumerate(b2.values):
    axes[1].text(i, v+20, f"${v:,.0f}", ha="center", fontweight="bold")
save(fig, "03_frequency_size_by_sentiment")

# Chart 4: long/short ratio by sentiment
fig, ax = plt.subplots(figsize=(6,5))
b3 = behavior["avg_long_short_ratio"]
ax.bar(order, b3.values, color=[colors[o] for o in order])
ax.axhline(1, color="black", ls="--", lw=0.8, label="Neutral (1:1)")
for i,v in enumerate(b3.values):
    ax.text(i, v+0.02, f"{v:.2f}", ha="center", fontweight="bold")
ax.set_title("Median Long/Short Ratio by Sentiment\n(>1 = long-biased, <1 = short-biased)")
ax.legend()
save(fig, "04_longshort_by_sentiment")

# Fear/Greed index value vs daily aggregate PnL scatter (trend)
fig, ax = plt.subplots(figsize=(7,5))
sc_df = daily_all.dropna(subset=["fg_value","total_pnl"])
ax.scatter(sc_df["fg_value"], sc_df["total_pnl"].clip(sc_df["total_pnl"].quantile(0.02), sc_df["total_pnl"].quantile(0.98)),
           alpha=0.5, c=sc_df["fg_value"], cmap="RdYlGn", s=25)
ax.set_xlabel("Fear & Greed Index Value (0=Extreme Fear, 100=Extreme Greed)")
ax.set_ylabel("Total Daily Closed PnL, all traders (USD, clipped)")
ax.set_title("Market-wide Daily PnL vs Sentiment Index Value")
z = np.polyfit(sc_df["fg_value"], sc_df["total_pnl"], 1)
xs = np.linspace(sc_df["fg_value"].min(), sc_df["fg_value"].max(), 50)
ax.plot(xs, np.poly1d(z)(xs), color="black", lw=2, ls="--", label="trend")
ax.legend()
save(fig, "05_pnl_vs_fgindex_scatter")
corr = sc_df["fg_value"].corr(sc_df["total_pnl"])
print(f"\nCorrelation (FG index value vs total daily PnL): {corr:.3f}")

# ============================================================
# Q3: SEGMENTATION
# ============================================================
print("\n" + "="*70)
print("Q3: TRADER SEGMENTATION")
print("="*70)

# Overall per-account stats (across full period) to define segments
acct_stats = merged.groupby("Account").agg(
    total_pnl=("Closed PnL", "sum"),
    n_trades=("Closed PnL", "count"),
    total_volume=("Size USD", "sum"),
    avg_trade_size=("Size USD", "mean"),
).reset_index()
acct_stats["win_rate"] = merged[merged.is_closing_trade].groupby("Account")["is_win"].mean().reindex(acct_stats.Account).values
lev_med = merged.groupby("Account")["leverage_proxy"].median()
acct_stats["leverage_proxy"] = acct_stats["Account"].map(lev_med)

# Segment 1: High vs Low leverage (median split)
lev_median = acct_stats["leverage_proxy"].median()
acct_stats["leverage_segment"] = np.where(acct_stats["leverage_proxy"] >= lev_median, "High Leverage", "Low Leverage")

# Segment 2: Frequent vs Infrequent traders (median split on n_trades)
freq_median = acct_stats["n_trades"].median()
acct_stats["frequency_segment"] = np.where(acct_stats["n_trades"] >= freq_median, "Frequent Trader", "Infrequent Trader")

# Segment 3: Consistent winners vs inconsistent (based on win_rate and pnl std across days)
pnl_std = daily_acct.groupby("Account")["daily_pnl"].std().rename("daily_pnl_std")
acct_stats = acct_stats.merge(pnl_std, on="Account", how="left")
win_median = acct_stats["win_rate"].median()
acct_stats["consistency_segment"] = np.where(acct_stats["win_rate"] >= win_median, "Consistent Winner", "Inconsistent")

acct_stats.to_csv("outputs/table_trader_segments.csv", index=False)
print(acct_stats[["Account","total_pnl","n_trades","win_rate","leverage_segment","frequency_segment","consistency_segment"]].to_string(index=False))

# Merge segments back into daily_acct for sentiment cross-tab
daily_acct_seg = daily_acct.merge(
    acct_stats[["Account","leverage_segment","frequency_segment","consistency_segment"]],
    on="Account", how="left"
)
daily_acct_seg.to_csv("outputs/daily_account_metrics_segmented.csv", index=False)

# Chart 5: Leverage segment performance by sentiment
fig, ax = plt.subplots(figsize=(8,5))
seg_perf = daily_acct_seg.groupby(["sentiment_bucket","leverage_segment"])["daily_pnl"].mean().reset_index()
seg_perf = seg_perf[seg_perf.sentiment_bucket.isin(order)]
sns.barplot(data=seg_perf, x="sentiment_bucket", y="daily_pnl", hue="leverage_segment",
            order=order, ax=ax, palette=["#e8590c","#1971c2"])
ax.axhline(0, color="black", lw=0.8)
ax.set_title("Avg Daily PnL: High vs Low Leverage Traders, by Sentiment")
ax.set_xlabel("Sentiment"); ax.set_ylabel("Avg Daily PnL (USD)")
save(fig, "06_leverage_segment_by_sentiment")

# Chart 6: Frequency segment performance
fig, ax = plt.subplots(figsize=(8,5))
seg_perf2 = daily_acct_seg.groupby(["sentiment_bucket","frequency_segment"])["win_rate"].mean().reset_index()
seg_perf2 = seg_perf2[seg_perf2.sentiment_bucket.isin(order)]
sns.barplot(data=seg_perf2, x="sentiment_bucket", y="win_rate", hue="frequency_segment",
            order=order, ax=ax, palette=["#5f3dc4","#f08c00"])
ax.set_title("Avg Win Rate: Frequent vs Infrequent Traders, by Sentiment")
ax.set_xlabel("Sentiment"); ax.set_ylabel("Win Rate")
save(fig, "07_frequency_segment_by_sentiment")

# Chart 7: Segment overview scatter - win rate vs total pnl, sized by n_trades, colored by leverage segment
fig, ax = plt.subplots(figsize=(8,6))
for seg, c in zip(["High Leverage","Low Leverage"], ["#e8590c","#1971c2"]):
    sub = acct_stats[acct_stats.leverage_segment == seg]
    ax.scatter(sub["win_rate"], sub["total_pnl"], s=sub["n_trades"]/20+30, alpha=0.6, c=c, label=seg)
ax.axhline(0, color="black", lw=0.6, ls="--")
ax.set_xlabel("Win Rate"); ax.set_ylabel("Total PnL over full period (USD)")
ax.set_title("Trader Segments: Win Rate vs Total PnL\n(bubble size = number of trades)")
ax.legend()
save(fig, "08_segment_scatter")

print("\nAll Part B charts and tables saved.")
