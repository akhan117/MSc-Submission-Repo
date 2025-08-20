###############################################################################################################
# Script to process survey results from a CSV file, I used generative AI to help with this.
###############################################################################################################

import pandas as pd
from pathlib import Path

# ======= CONFIG ======================================================
CSV_PATH    = Path("outputs/results.csv")            # <-- set to your input CSV
OUT_LONG    = Path("outputs/results_long.csv")
OUT_SUMMARY = Path("outputs/results_summary.csv")

# Pair mapping: which image is REAL/FAKE per pair (1..5)
PAIR_MAP = {
    1: {"Image 1": "Real", "Image 2": "Fake"},
    2: {"Image 1": "Real", "Image 2": "Fake"},
    3: {"Image 1": "Fake", "Image 2": "Real"},
    4: {"Image 1": "Real", "Image 2": "Fake"},
    5: {"Image 1": "Fake", "Image 2": "Real"},
}
NO_DIFF = "No Difference"

# The 4-column pattern repeats for each pair in this exact order
QUEST_REAL = "Which layout looks more realistic?"
QUEST_INT  = "Which layout would be more interesting in a virtual environment, like a game or movie?"
CONF       = "How confident are you in your choice?"

# ======= LOAD (allow duplicate column names) =========================
# Pandas allows duplicate column names; we’ll address by POSITION
df_wide = pd.read_csv(CSV_PATH, keep_default_na=False)

# Detect where the repeated 4-col blocks start.
# Many forms have an initial "Timestamp" column; we’ll search for the first
# occurrence of the expected question header to get the start index.
cols = list(df_wide.columns)

def find_first_index(name: str, cols: list[str]) -> int:
    for i, c in enumerate(cols):
        if c.strip() == name:
            return i
    raise RuntimeError(f"Could not find column header: {name!r}")

start_idx = find_first_index(QUEST_REAL, cols)

# We expect exactly 5 pairs → 5 blocks of 4 columns = 20 columns
# If you ever change #pairs, set NUM_PAIRS accordingly.
NUM_PAIRS = 5
BLOCK_SIZE = 4

# Sanity check: do we have enough columns?
if start_idx + NUM_PAIRS * BLOCK_SIZE > len(cols):
    raise RuntimeError("Not enough columns after start to form 5 (x4) blocks. "
                       "Check the CSV layout and headers.")

# ======= WIDE → LONG =================================================
long_rows = []
for respondent_id, row in df_wide.iterrows():
    for pair_id in range(1, NUM_PAIRS + 1):
        # Column positions for this pair (by index, not by name)
        base = start_idx + (pair_id - 1) * BLOCK_SIZE
        c_real_q, c_real_conf, c_int_q, c_int_conf = base, base+1, base+2, base+3

        # Raw choices
        real_choice_raw = str(row.iloc[c_real_q]).strip()
        int_choice_raw  = str(row.iloc[c_int_q]).strip()

        # Confidences (may be empty strings)
        def to_conf(v):
            try:
                x = float(v)
                return x
            except Exception:
                return None

        real_conf = to_conf(row.iloc[c_real_conf])
        int_conf  = to_conf(row.iloc[c_int_conf])

        # Map Image 1/2 → Real/Fake per pair; keep No Difference
        def map_choice(raw: str, pid: int):
            if raw == NO_DIFF:
                return NO_DIFF
            if raw in ("Image 1", "Image 2"):
                return PAIR_MAP[pid][raw]
            # unexpected inputs stay as-is so you can spot issues
            return raw

        real_choice_mapped = map_choice(real_choice_raw, pair_id)
        int_choice_mapped  = map_choice(int_choice_raw,  pair_id)

        long_rows.append({
            "respondent_id": respondent_id,
            "pair": pair_id,
            "question": "realistic",
            "choice_raw": real_choice_raw,          # "Image 1"/"Image 2"/"No Difference"
            "choice": real_choice_mapped,           # "Real"/"Fake"/"No Difference"
            "confidence": real_conf,                # numeric or None
        })
        long_rows.append({
            "respondent_id": respondent_id,
            "pair": pair_id,
            "question": "interesting",
            "choice_raw": int_choice_raw,
            "choice": int_choice_mapped,
            "confidence": int_conf,
        })

df_long = pd.DataFrame(long_rows)
df_long.to_csv(OUT_LONG, index=False)
print(f"✓ Saved long-form data → {OUT_LONG}")

# ======= SUMMARY TABLES ==============================================
def summarize(df: pd.DataFrame, scope_label: str):
    counts = df["choice"].value_counts(dropna=False).rename("count")
    total  = counts.sum()
    pct    = (counts / total * 100.0).rename("percent")
    mean_conf = df.groupby("choice", dropna=False)["confidence"].mean().rename("mean_confidence")
    out = pd.concat([counts, pct, mean_conf], axis=1).reset_index().rename(columns={"index":"choice"})
    out.insert(0, "scope", scope_label)
    return out

# Overall (across all pairs)
overall_real = summarize(df_long[df_long["question"]=="realistic"], "overall_realistic")
overall_int  = summarize(df_long[df_long["question"]=="interesting"], "overall_interesting")

# Per-pair summaries
per_pair = []
for q in ("realistic", "interesting"):
    for pid, g in df_long[df_long["question"]==q].groupby("pair"):
        s = summarize(g, f"pair_{pid}_{q}")
        s.insert(1, "pair", pid)
        per_pair.append(s)
per_pair = pd.concat(per_pair, ignore_index=True)

summary = pd.concat([overall_real, overall_int, per_pair], ignore_index=True)
summary.to_csv(OUT_SUMMARY, index=False)
print(f"✓ Saved summary → {OUT_SUMMARY}")

# ======= OPTIONAL: quick console print ===============================
print("\n--- Overall (realistic) ---")
print(overall_real.to_string(index=False))
print("\n--- Overall (interesting) ---")
print(overall_int.to_string(index=False))
