# Trader Performance vs Market Sentiment

Data Science / Analytics Intern — Round-0 Assignment (Primetrade.ai)

Analysis of how Bitcoin market sentiment (Fear & Greed Index) relates to trader
behavior and performance on Hyperliquid, using historical trade-level data.

## Repository Structure

```
.
├── README.md                              <- this file
├── WRITEUP.md                             <- 1-page methodology / insights / strategy summary
├── notebook/
│   └── trader_sentiment_analysis.ipynb    <- main analysis notebook (fully executed, with outputs)
├── data/
│   ├── fear_greed_index.csv               <- Bitcoin Fear/Greed Index (input)
│   └── historical_data.csv                <- Hyperliquid historical trades (input)
├── outputs/                                <- generated tables (CSV) from the analysis
│   ├── daily_account_metrics.csv
│   ├── daily_account_metrics_segmented.csv
│   ├── daily_aggregate_metrics.csv
│   ├── table_performance_by_sentiment.csv
│   ├── table_behavior_by_sentiment.csv
│   ├── table_drawdown_proxy.csv
│   ├── table_trader_segments.csv
│   ├── table_trader_clusters.csv
│   ├── table_cluster_summary.csv
│   ├── stat_tests.txt
│   └── bonus_model_report.txt
├── charts/                                 <- all generated chart PNGs (also embedded in the notebook)
├── analysis.py                             <- Part A script (data prep) — same logic as notebook
├── analysis_partB.py                       <- Part B script (analysis + segmentation)
├── analysis_bonus.py                       <- Bonus script (predictive model + clustering)
└── build_notebook.py                       <- script that assembles the .ipynb from the above
```

## How to Run

### Option 1 — Open the notebook (recommended)
The notebook `notebook/trader_sentiment_analysis.ipynb` is already fully executed with all
outputs/charts embedded, so you can just open and read it — no setup required to view it.
To re-run it from scratch:

```bash
cp -r data notebook/data      # notebook reads data/fear_greed_index.csv and data/historical_data.csv
cd notebook
pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter
jupyter nbconvert --to notebook --execute --inplace trader_sentiment_analysis.ipynb
```

### Option 2 — Run the standalone scripts
From the repository root:

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn
python3 analysis.py          # Part A: data prep, saves outputs/*.csv
python3 analysis_partB.py    # Part B: analysis, segmentation, saves charts/*.png
python3 analysis_bonus.py    # Bonus: predictive model + clustering
```

All three scripts read from `data/` and write to `outputs/` and `charts/`.

## Datasets

1. **Bitcoin Fear & Greed Index** — daily sentiment classification (`Fear`, `Extreme Fear`,
   `Neutral`, `Greed`, `Extreme Greed`) with a 0-100 index value. 2,644 rows, no missing
   values or duplicates.
2. **Hyperliquid Historical Trader Data** — 211,224 individual trade executions across 32
   accounts and 246 coins (1 May 2023 – 1 May 2025), including execution price, size,
   side/direction, closed PnL, fees, and timestamps. No missing values or duplicates.

Datasets are merged on trade date (daily alignment); 211,218 of 211,224 trades (99.997%)
had a matching sentiment date.

## Methodology Summary

- **Cleaning:** timestamp parsing (`Timestamp IST` → date), sentiment bucketed into
  Fear / Neutral / Greed (collapsing "Extreme Fear"→Fear, "Extreme Greed"→Greed).
- **Metric construction:** daily PnL, win rate, avg trade size, trade frequency,
  long/short ratio, and a leverage proxy (trade notional ÷ trader's existing position
  value, since no explicit margin/leverage field exists in the raw data) — built at both
  account-day and market-day grain.
- **Statistical testing:** Mann-Whitney U tests (non-parametric, robust to the heavy skew
  in PnL) comparing Fear vs Greed days.
- **Segmentation:** median splits on full-period account stats — High vs Low Leverage,
  Frequent vs Infrequent Trader, Consistent Winner vs Inconsistent.
- **Bonus:** Random Forest classifier predicting next-day trader profitability
  (Profit/Loss) from sentiment + same-day behavior features; K-Means clustering (k=3)
  into behavioral archetypes.

See `WRITEUP.md` for the full insights and strategy recommendations, and the notebook for
all charts, tables, and code.

## Key Insights (see WRITEUP.md for full detail)

1. Fear days show higher average PnL but ~20x worse tail-risk (5th percentile drawdown) than Greed days.
2. Trade frequency declines steadily from Fear → Neutral → Greed days; short bias intensifies during Greed.
3. High-leverage traders show much wider PnL swings across sentiment regimes than low-leverage traders.

## Notes on the Bonus Predictive Model

The Random Forest model for next-day profitability (~63% test accuracy) underperforms a
naive majority-class baseline (~70%), reported transparently rather than hidden — this
tells us next-day profitability in this dataset is dominated by persistence/autocorrelation
rather than sentiment or same-day behavior signal, which is itself a useful finding.
