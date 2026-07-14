"""
Bonus: Simple predictive model (next-day profitability bucket) + trader clustering
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", palette="muted")
CHART_DIR = "charts"

def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{CHART_DIR}/{name}.png", bbox_inches="tight")
    plt.close(fig)

daily_acct = pd.read_csv("outputs/daily_account_metrics_segmented.csv")
daily_acct["date"] = pd.to_datetime(daily_acct["date"])

# ============================================================
# BONUS 1: Predict next-day profitability bucket (Profit / Loss)
# using today's sentiment + today's behavior features
# ============================================================
print("="*70)
print("BONUS 1: NEXT-DAY PROFITABILITY PREDICTION")
print("="*70)

df = daily_acct.sort_values(["Account", "date"]).copy()
df["next_day_pnl"] = df.groupby("Account")["daily_pnl"].shift(-1)
df["next_day_profitable"] = (df["next_day_pnl"] > 0).astype(int)

df["sentiment_num"] = df["sentiment_bucket"].map({"Fear": 0, "Neutral": 1, "Greed": 2})

features = [
    "fg_value", "sentiment_num", "daily_pnl", "n_trades", "win_rate",
    "avg_trade_size_usd", "total_volume_usd", "long_short_ratio", "leverage_proxy"
]
model_df = df.dropna(subset=features + ["next_day_profitable"]).copy()
print(f"Rows available for modeling: {model_df.shape[0]}")

X = model_df[features]
y = model_df["next_day_profitable"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

clf = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=10, random_state=42, class_weight="balanced")
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"\nTest accuracy: {acc:.3f}")
print(f"Baseline (majority class): {max(y_test.mean(), 1-y_test.mean()):.3f}")
report = classification_report(y_test, y_pred)
print(report)

with open("outputs/bonus_model_report.txt", "w") as f:
    f.write(f"Random Forest: Predict Next-Day Trader Profitability (Profit vs Loss)\n")
    f.write(f"Rows used: {model_df.shape[0]}\n")
    f.write(f"Test accuracy: {acc:.3f}\n")
    f.write(f"Baseline (majority class): {max(y_test.mean(), 1-y_test.mean()):.3f}\n\n")
    f.write(report)

# Feature importance chart
fig, ax = plt.subplots(figsize=(7,5))
imp = pd.Series(clf.feature_importances_, index=features).sort_values()
imp.plot(kind="barh", ax=ax, color="#1971c2")
ax.set_title("Feature Importance: Predicting Next-Day Profitability")
ax.set_xlabel("Importance")
save(fig, "09_feature_importance")

# Confusion matrix
fig, ax = plt.subplots(figsize=(5,4))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Loss","Profit"], yticklabels=["Loss","Profit"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix: Next-Day Profitability")
save(fig, "10_confusion_matrix")

# ============================================================
# BONUS 2: Cluster traders into behavioral archetypes
# ============================================================
print("\n" + "="*70)
print("BONUS 2: TRADER CLUSTERING")
print("="*70)

acct_stats = pd.read_csv("outputs/table_trader_segments.csv")
cluster_features = ["total_pnl", "n_trades", "avg_trade_size", "win_rate", "leverage_proxy", "daily_pnl_std"]
cdf = acct_stats.dropna(subset=cluster_features).copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(cdf[cluster_features])

km = KMeans(n_clusters=3, random_state=42, n_init=10)
cdf["cluster"] = km.fit_predict(X_scaled)

cluster_summary = cdf.groupby("cluster")[cluster_features].mean()
print(cluster_summary)
cluster_summary.to_csv("outputs/table_cluster_summary.csv")
cdf.to_csv("outputs/table_trader_clusters.csv", index=False)

# Name clusters heuristically based on win_rate & n_trades & pnl
names = {}
for c in cluster_summary.index:
    row = cluster_summary.loc[c]
    if row["win_rate"] > cluster_summary["win_rate"].median() and row["total_pnl"] > 0:
        names[c] = "Steady Performers"
    elif row["n_trades"] > cluster_summary["n_trades"].median():
        names[c] = "High-Frequency Grinders"
    else:
        names[c] = "Occasional / Volatile Traders"
cdf["archetype"] = cdf["cluster"].map(names)
cdf.to_csv("outputs/table_trader_clusters.csv", index=False)
print("\nArchetype counts:")
print(cdf["archetype"].value_counts())

fig, ax = plt.subplots(figsize=(8,6))
palette = {"Steady Performers":"#2f9e44","High-Frequency Grinders":"#1971c2","Occasional / Volatile Traders":"#e8590c"}
for arch, c in palette.items():
    sub = cdf[cdf.archetype == arch]
    if len(sub)==0: continue
    ax.scatter(sub["n_trades"], sub["total_pnl"], s=80, alpha=0.7, c=c, label=arch)
ax.set_xlabel("Number of Trades (full period)"); ax.set_ylabel("Total PnL (USD)")
ax.set_title("Trader Behavioral Archetypes (K-Means Clustering)")
ax.axhline(0, color="black", lw=0.6, ls="--")
ax.legend()
save(fig, "11_trader_archetypes")

print("\nBonus analysis complete.")
