###############################################################################################################
# BUILDING STATISTICS FOR REAL VS INFERRED HEIGHTS
###############################################################################################################

import pandas as pd
from pathlib import Path

# Config
csv_path = Path("outputs/h_trainset_inferred.csv")
pred_col = "pred_height_m"
act_col = "actual_height_m"
error_col = "abs_error_m"

# How many buildings above each of these heights
thresholds = [20, 30, 50, 100]

df = pd.read_csv(csv_path)

# Sanity checks (this will never come up)
for c in [pred_col, act_col, error_col]:
    if c not in df.columns:
        raise ValueError(f"Missing column: {c}")

# Given a series (column), give some basic stats
def print_stats(name, s: pd.Series):

    # This ensure only numbers (excel caused problems with formatting)
    s = pd.to_numeric(s, errors="coerce").dropna()

    # Basic stats
    print(f"\n{name}:")
    print(f"count = {len(s)}")
    print(f"mean = {s.mean():.3f}")
    print(f"variance = {s.var():.3f}")
    print(f"std dev = {s.std():.3f}")
    print(f"min/max = {s.min():.3f} / {s.max():.3f}")


# To investigate the range of distributions
def print_thresholds(name, s: pd.Series, thresholds):
    s = pd.to_numeric(s, errors="coerce").dropna()
    n = len(s)
    print(f"\n{name}:")
    for t in thresholds:
        cnt = int((s > t).sum())
        pct = (cnt / n * 100) if n else 0.0
        print(f">{t}m: {cnt} ({pct:.3f}%)")

# summaries
print_stats("Predicted Heights", df[pred_col])
print_stats("Actual Heights", df[act_col])
print_stats("Absolute Error", df[error_col])

# thresholds
print_thresholds("Predicted Heights", df[pred_col], thresholds)
print_thresholds("Actual Heights", df[act_col], thresholds)

