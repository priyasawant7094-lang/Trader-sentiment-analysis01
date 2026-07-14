# Write-up: Trader Performance vs Market Sentiment

## Methodology

Two datasets were combined: the daily **Bitcoin Fear & Greed Index** (2,644 days, 2018–2025)
and **211,224 Hyperliquid trade executions** across 32 accounts and 246 coins (May 2023 –
May 2025). Both were clean — zero missing values, zero duplicates. Trades were timestamped
in IST and aggregated to a daily grain, then merged with same-day sentiment (99.997% match
rate; sentiment was collapsed from 5 categories to Fear / Neutral / Greed).

Metrics were built at two grains: **account-day** (for behavior/segmentation analysis) and
**market-day** (for aggregate sentiment trend comparisons): daily PnL, win rate (share of
closing trades with positive PnL), average trade size, trade frequency, long/short ratio,
and a **leverage proxy** — trade notional ÷ the trader's existing absolute position value,
since the raw data has no explicit margin/leverage column. Fear vs Greed differences were
tested with Mann-Whitney U tests (chosen over a t-test because daily PnL is heavily
right-skewed). Traders were segmented via median splits into three independent dimensions:
High/Low Leverage, Frequent/Infrequent, Consistent Winner/Inconsistent (by win rate).

## Key Insights

**1. Fear days have higher average PnL but dramatically worse tail risk.** Mean daily PnL
per trader is highest on Fear days (~$5,185) vs Greed (~$4,144) and Neutral (~$3,439), but
this gap is only marginally significant (Mann-Whitney p≈0.06), and win rate is
statistically indistinguishable across regimes (p≈0.26). The 5th-percentile "drawdown
proxy" tells the real story: **-$3,485 on Fear days vs. just -$174 on Greed days** — roughly
20x worse downside. Fear-regime volatility cuts both ways; average returns look fine, but
the downside scenarios are far more severe.

**2. Traders scale back activity as sentiment turns greedy, and lean more short.** Average
trades/trader/day falls steadily from Fear (~105) → Neutral (~100) → Greed (~77) —
traders are markedly more active in fearful markets. The cohort's long/short ratio is
below 1 in every regime (net short-biased overall) but dips furthest during Greed (0.61
vs. 0.67 in Fear/Neutral) — a mild contrarian tilt that intensifies exactly when the crowd
is most euphoric. The market-wide correlation between the raw sentiment index value and
total daily PnL is weak and slightly negative (r ≈ -0.08): sentiment direction alone is a
poor standalone predictor of aggregate profitability.

**3. Leverage amplifies sentiment sensitivity; volume beats accuracy for total profit.**
High-leverage traders' average daily PnL swings far more across Fear/Neutral/Greed
regimes than low-leverage traders' — leverage is amplifying sentiment-driven volatility,
not just adding directional edge. Frequent traders hold a more stable win rate across
regimes than infrequent traders. Looking across all 32 accounts, the largest total-PnL
performers are not necessarily those with the highest win rates — several strong-PnL
accounts sit at a 70–85% win rate but with far higher trade counts, suggesting **trading
volume, more than per-trade accuracy, drives total profitability** in this cohort.

**Bonus finding (predictive model):** a Random Forest predicting next-day profitability
from sentiment + same-day behavior features scored ~63% test accuracy — *below* the
naive majority-class baseline of ~70%. Reported honestly rather than hidden: it indicates
next-day profitability in this dataset is dominated by persistence/autocorrelation, and
that sentiment/behavior alone don't add predictive signal beyond that baseline without
richer features (multi-day momentum, coin-level volatility). K-Means clustering (k=3) on
full-period trader stats separated accounts into "Steady Performers," "High-Frequency
Grinders," and "Occasional/Volatile Traders," differentiated mainly by volume and PnL
variability rather than sentiment sensitivity directly.

## Strategy Recommendations

**Rule 1 — Cut leverage on Fear days, especially for high-leverage traders.** Given the
~20x worse tail-risk on Fear days and the outsized PnL swings high-leverage accounts show
across regimes, traders in the "High Leverage" segment should scale position size down
materially (e.g., 30–50%) whenever the index reads Fear/Extreme Fear — same signals,
tighter risk — to prevent regime-driven variance from becoming account-threatening
drawdowns.

**Rule 2 — Increase frequency on Fear days for consistent-winner traders; fade the crowd
more on Greed days.** Since trade frequency naturally rises in Fear regimes and frequent
traders show more stable win rates, "Consistent Winner" traders are well-positioned to
deliberately increase activity during Fear to capture more opportunities while their edge
holds. Conversely, because the cohort's short bias intensifies during Greed, lower-leverage
or infrequent traders may get better risk-adjusted entries by being more selectively
contrarian — trimming new long exposure and demanding better entries — when the index
reads Greed/Extreme Greed, rather than chasing momentum.
