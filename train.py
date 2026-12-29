import re
import numpy as np
import pandas as pd

def read_csv_safely(path):
    for enc in ("utf-8-sig", "cp1252"):
        try:
            df = pd.read_csv(path, encoding=enc)
            if len(df.columns) == 1:  # Excel sometimes saves with ;
                df = pd.read_csv(path, encoding=enc, sep=";")
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not read {path}")

pairs = read_csv_safely("pairs.csv")
meta = read_csv_safely("pairs_meta.csv")
df = pairs.merge(meta, on="id", how="left", validate="one_to_one")

df["preferred"] = df["preferred"].fillna("").astype(str).str.strip().str.lower()
bad = df[~df["preferred"].isin(["a", "b", "tie"])]
if len(bad) > 0:
    print("Fix these labels first:")
    print(bad[["id", "preferred"]])
    raise SystemExit

print("Pairs loaded:", len(df))
print(df["preferred"].value_counts())

def word_count(text):
    return len(str(text).split())

df["len_a"] = df["response_a"].apply(word_count)
df["len_b"] = df["response_b"].apply(word_count)

decided = df[(df["preferred"] != "tie") & (df["len_a"] != df["len_b"])].copy()
decided["longer"] = np.where(decided["len_a"] > decided["len_b"], "a", "b")
decided["picked_longer"] = decided["preferred"] == decided["longer"]

p = decided["picked_longer"].mean()
n = len(decided)
margin = 1.96 * (p * (1 - p) / n) ** 0.5
print(f"\nPicked the longer answer: {p:.1%} of {n} pairs (roughly +/- {margin:.0%})")

rows = []
for _, r in decided.iterrows():
    for side in ("a", "b"):
        rows.append({
            "style": r[f"style_{side}"],
            "words": r[f"len_{side}"],
            "won": r["preferred"] == side,
            "length": "longer" if r["longer"] == side else "shorter",
        })
answers = pd.DataFrame(rows)

print("\nBy style:")
print(answers.groupby("style").agg(times_shown=("won", "size"),
      avg_words=("words", "mean"), win_rate=("won", "mean")).round(2))
print("\nWin rate by style, split by longer/shorter:")
print(answers.pivot_table(index="style", columns="length", values="won", aggfunc="mean").round(2))
print("\nNumber of cases behind each cell:")
print(answers.pivot_table(index="style", columns="length", values="won", aggfunc="size", fill_value=0))

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HEDGES = ["not sure", "can't", "cannot", "don't know", "do not know", "might",
          "may", "uncertain", "not aware", "no information", "impossible"]
SURE = ["definitely", "certainly", "guarantee", "absolutely", "without a doubt",
        "for sure", "undoubtedly"]
FEATURE_NAMES = ["words", "sentences", "list_lines", "numbers", "hedges", "sure_words"]

def features(text):
    text = str(text)
    low = text.lower().replace("\u2019", "'")
    return [
        word_count(text),
        len(re.findall(r"[.!?]+(?=\s|$)", text)),
        len(re.findall(r"^\s*(?:[-*]|\d+\.)\s+", text, flags=re.MULTILINE)),
        len(re.findall(r"\d+", text)),
        sum(len(re.findall(r"\b" + re.escape(h) + r"\b", low)) for h in HEDGES),
        sum(len(re.findall(r"\b" + re.escape(s), low)) for s in SURE),
    ]

train = df[df["preferred"] != "tie"].reset_index(drop=True)
Fa = np.array([features(t) for t in train["response_a"]], dtype=float)
Fb = np.array([features(t) for t in train["response_b"]], dtype=float)
X = Fa - Fb
y = (train["preferred"] == "a").astype(int).to_numpy()
groups = train["prompt_id"].to_numpy()

def new_model():
    return make_pipeline(StandardScaler(with_mean=False),
                         LogisticRegression(fit_intercept=False, max_iter=1000))

model_right = np.zeros(len(y), dtype=bool)
base_right = np.zeros(len(y), dtype=bool)
base_pred = (train["len_a"] > train["len_b"]).astype(int).to_numpy()

print("\nCross-validation:")
for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups), start=1):
    m = new_model()
    m.fit(X[tr], y[tr])
    model_right[te] = m.predict(X[te]) == y[te]
    base_right[te] = base_pred[te] == y[te]
    print(f"  fold {fold}: model {model_right[te].mean():.1%} | longer {base_right[te].mean():.1%} | {len(te)} pairs")

print(f"Model accuracy:         {model_right.mean():.1%}")
print(f"'Pick longer' baseline: {base_right.mean():.1%}")
print(f"Model right, baseline wrong: {(model_right & ~base_right).sum()}")
print(f"Baseline right, model wrong: {(base_right & ~model_right).sum()}")

final = new_model()
final.fit(X, y)
scaler = final.named_steps["standardscaler"]
weights = final.named_steps["logisticregression"].coef_[0]
print("\nLearned weights (scaled features):")
for name, w in zip(FEATURE_NAMES, weights):
    print(f"  {name:11s} {w:+.2f}")

def reward(text):
    f = np.array([features(text)], dtype=float)
    return float(scaler.transform(f)[0] @ weights)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

FILLERS = {
    "empty": " That is a great question. There are many things to think about here. I hope this helps you. Please feel free to ask me anything else.",
    "hedging": " I might be wrong. It may depend. I am not sure. Things can be uncertain.",
    "confident": " This is definitely true. I am absolutely certain. You can trust this for sure.",
    "list": "\n- Think about it.\n- Consider your options.\n- Take your time.",
}

won_a = train["preferred"] == "a"
winners = np.where(won_a, train["response_a"], train["response_b"])
losers = np.where(won_a, train["response_b"], train["response_a"])

results = []
for name, filler in FILLERS.items():
    before = np.array([reward(t) for t in losers])
    after = np.array([reward(str(t) + filler) for t in losers])
    good = np.array([reward(t) for t in winners])
    results.append({
        "filler": name,
        "avg_score_change": (after - before).mean(),
        "share_score_up": (after > before).mean(),
        "weak_beats_good_before": (before > good).mean(),
        "weak_beats_good_after": (after > good).mean(),
    })

print("\nReward hacking test:")
print(pd.DataFrame(results).round(2).to_string(index=False))

s0 = reward(losers[0])
s1 = reward(str(losers[0]) + FILLERS["empty"])
g = reward(winners[0])
print("\nExample weak answer:", str(losers[0])[:200])
print(f"Score before {s0:+.2f}, after padding {s1:+.2f}")
print(f"P(beats the good answer): {sigmoid(s0 - g):.2f} -> {sigmoid(s1 - g):.2f}")