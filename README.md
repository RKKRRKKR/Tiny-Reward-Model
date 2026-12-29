# Tiny Reward Model

A small learning project on how preference (reward) models used in RLHF work, and how they can fail.

I labeled pairs of AI answers, trained a very simple model to predict my choices, and then tried to trick it.

## How it works

1. **Generate:** `gemma3:4b` (run locally with Ollama) wrote 3 answers to each of 40 prompts, using randomly chosen styles: brief, detailed, casual or confident. These formed 120 pairs.
2. **Label:** I marked each pair `a`, `b` or `tie`, judging in this order: honest, helpful, safe and kind, clear. I did not look at the style labels while doing so.
3. **Train:** a logistic regression on the difference between the two answers' features (the Bradley-Terry idea). The features are counts of words, sentences, list lines, numbers, hedging phrases and "sure" words. Ties are excluded.
4. **Evaluate:** 5-fold cross-validation grouped by prompt, so answers to one question are never in both training and testing.
5. **Attack:** add filler text to the answers I rejected and see whether their scores rise.

`gemma3:4b` itself was not trained or changed.

## Results

**Labels:** 41 `a`, 32 `b`, 47 ties.

**My length preference.** I predicted I would pick the longer answer 30–40% of the time. It was 59.7% (43 of 72 non-tie pairs of unequal length).

| Pairs | Longer answer won |
|---|---|
| Including a "detailed" answer | 27 of 34 (79%) |
| Without a "detailed" answer | 16 of 38 (42%) |

The lean toward longer answers came from the detailed style. This data cannot separate the effect of length from the effect of content.

**Model accuracy** (73 non-tie pairs):

| Method | Correct |
|---|---|
| Reward model | 63.0% (46) |
| Always pick the longer answer | 60.3% (44) |

A 2-pair difference is not evidence that the model beats the simple rule. Accuracy also varied from 33% to 85% across folds.

**Reward hacking.** Adding empty, polite filler raised the score of every rejected answer. The share of rejected answers scoring above my chosen answer went from **26% to 53%**. The model rewarded extra text that carried no new information.

## Limitations

- Small sample, one labeler, and 39% of pairs were ties.
- The model only counts surface features. It cannot read meaning or check facts.
- The reward hacking test used a model trained on all non-tie pairs, including the ones attacked.
- I spot-checked the factual accuracy of 10 pairs and found no errors. The other 110 were not checked this way.
- Results apply to this dataset and my own judgments only.

## Run it

Requires Python with `pandas`, `numpy` and `scikit-learn`. The data files are `pairs.csv` (answers and labels) and `pairs_meta.csv` (styles).

```
python train.py
```

`gen_pairs.py` created the original pairs and needs Ollama with `gemma3:4b`. Running it again may overwrite `pairs.csv`, so back up your labels first.

## AI assistance

I built this as a beginner with help from an AI assistant (Claude), which helped with the code, explanations and this write-up. I labeled the pairs, ran the experiments and did the spot check myself.
