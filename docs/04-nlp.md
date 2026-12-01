# Step 4: NLP on hotel reviews

**NLP (natural language processing)** = getting computers to work with text.
Step 2 found that review *text* is the strongest signal about a guest's score
(the length of the negative text alone: rho = −0.47). This step uses the
**words** themselves.

Two parts:
1. **Bad-review classifier:** predict "score below 5" from text only.
2. **Aspect extraction:** what do guests praise and complain about (cleanliness, staff, noise...)?

Run it:
```
python -m eurostay.nlp.aspects                        # ~3 min, saves table hotel_aspects
python -m eurostay.nlp.classifier --skip-transformer  # ~3 min
python -m eurostay.nlp.classifier                     # + pretrained transformer comparison (~6 min)
```

Reports: [`reports/nlp/bad_review_report.md`](../reports/nlp/bad_review_report.md),
[`reports/nlp/aspects_report.md`](../reports/nlp/aspects_report.md).

---

## 1. Files

| File | Job |
|---|---|
| `eurostay/nlp/text.py` | Loads review text, defines the label, splits by time |
| `eurostay/nlp/classifier.py` | Baseline, TF-IDF model, transformer comparison, evaluation, saving, `predict_bad_review()` |
| `eurostay/nlp/aspects.py` | Keyword patterns per aspect, statistics, per-hotel table, manual-check samples |
| `eurostay/schema.py` | New table `hotel_aspects` (one row per hotel and aspect) |
| `tests/test_nlp.py` | 10 tests: split, label, patterns, both pipelines end to end |
| `requirements-nlp.txt` | Optional heavy libraries (PyTorch, transformers) |

---

## Part A: Bad-review classifier

### A1. The label and class imbalance
**Bad = reviewer score below 5.** Only **4.2–4.6%** of reviews are bad.

With imbalanced classes, **accuracy is useless**: a model that always says
"not bad" is 95% accurate and finds zero bad reviews. So we use:

| Metric | Question it answers |
|---|---|
| **Precision** | Of the reviews we flagged, how many were really bad? |
| **Recall** | Of all bad reviews, how many did we find? |
| **F1** | One number balancing both (their harmonic mean) |
| **PR-AUC** | Precision-recall over *all* thresholds. A random guess scores the bad rate (~0.05) |
| **ROC-AUC** | Chance a random bad review gets a higher score than a random good one. Random = 0.5. Looks flattering when classes are imbalanced, so read it together with PR-AUC |

`class_weight="balanced"` makes mistakes on the rare class count more in
training, so the model doesn't learn to ignore bad reviews.

### A2. Split by time
- **Train:** reviews before Nov 2016 (319k)
- **Validation:** Nov 2016 to Jan 2017 (62k), used only to choose the decision threshold
- **Test:** Feb 2017 to Aug 2017 (134k), the newest reviews

A deployed model always predicts the future from the past, so the test should
look the same. A random split would let the model learn from reviews written after
the ones it's tested on. (Step 3 split by *listing*; here the risk is *time*.
Choosing the right split for the data is a core skill.)

### A3. Turning text into numbers: TF-IDF
A model needs numbers, not words. **TF-IDF** gives each word (or word pair) a score per review:
- **TF** (term frequency): how often the word appears in this review
- **IDF** (inverse document frequency): lowers the weight of words that appear
  everywhere ("the", "hotel") and raises rare, telling ones ("filthy")

Settings and why:

| Setting | Meaning |
|---|---|
| `ngram_range=(1, 2)` | Single words **and word pairs**, so "not clean" is its own feature |
| `min_df=5` | Ignore words seen in fewer than 5 reviews (typos, names) |
| `max_features=100,000` | Keep the 100k most frequent terms per box |
| `sublinear_tf=True` | Use log(count), so a word repeated 10 times doesn't count 10× |
| **Separate vocabularies for positive and negative text** | "clean" in the negative box ("wasn't clean") means the opposite of "clean" in the positive box |

Then **logistic regression** learns one weight per term: positive weights push
towards "bad", negative weights towards "fine". It's fast, works very well
on sparse text features, and every weight can be read.

### A4. Threshold choice
The model outputs a probability. Where do we draw the line? We picked the
threshold with the **best F1 on the validation set** (0.81), never on the test
set. In a real product the threshold depends on cost: a hotel that wants to catch
*every* unhappy guest would choose higher recall and accept more false alarms.
The precision-recall curve shows that whole trade-off.

### A5. Results on the newest reviews (test set, 134k reviews)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Baseline: word counts only | 0.22 | 0.83 | 0.22 | 0.47 | 0.30 |
| **TF-IDF + logistic regression** | **0.57** | **0.94** | **0.52** | **0.56** | **0.54** |

- TF-IDF is **2.6× better than the baseline on PR-AUC** (0.57 vs 0.22), and about
  12× better than random guessing (0.05).
- At the chosen threshold it finds **56% of bad reviews**, and about **half of
  its flags are correct**.
- Note how ROC-AUC (0.83 / 0.94) makes both look good, while PR-AUC shows the real gap.

### A6. Pretrained transformer vs TF-IDF
**DistilBERT** is a small transformer (a modern deep-learning text model)
already trained to detect sentiment in movie reviews. We used it **as-is, with no
training on our data**, on a sample of 2,000 test reviews (25% bad):

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| **TF-IDF + logistic regression (trained on our data)** | **0.86** | **0.95** |
| DistilBERT sentiment (pretrained only) | 0.65 | 0.88 |

The simpler model wins clearly. Why?
1. **Different task:** DistilBERT detects *negative feelings*. But almost every
   review has some complaints ("breakfast a bit pricey") without being a *bad
   review*. TF-IDF learned what separates a score below 5 from mild criticism.
2. **Domain:** movie reviews ≠ hotel reviews.
3. **Training data:** TF-IDF learned from 319k labelled hotel reviews.

**Lesson:** a bigger, "smarter" model isn't automatically better. A
**fine-tuned** transformer (trained further on our labels) would likely beat
TF-IDF, but it needs a GPU and much more time. TF-IDF is fast, cheap and easy to
explain, so it's a strong first choice. (These sample numbers are higher than the full
test results because the sample has 25% bad reviews instead of 4.6%. Compare models only
**within the same sample**.)

### A7. What the model learned (top weights)

| Pushes towards "bad" | Pushes towards "fine" |
|---|---|
| dirty, worst, bad, filthy, awful, management, never (negative box) | amazing, great, excellent, lovely, wonderful, fantastic (positive box) |
| **poor, dirty, terrible, rude, not, charged (positive box!)** | **but, little, slightly (negative box)** |

Two interesting patterns:
- **Complaint words in the *positive* box** are strong signs of a bad review. Unhappy
  guests vent in both boxes. This only works because the boxes have separate vocabularies.
- **"but", "little", "slightly" in the *negative* box mean a fine review:** they're
  *mild* complaints ("room a little small, but..."). The model learned the difference
  between criticism and anger.

### A8. Error analysis: look at the mistakes
- **Most confident "misses"** (score below 5, model said fine) all have score **2.5**
  and glowing text: "Excellent", "Great location, room very clean, breakfast
  superb". These are almost certainly **guests misusing the rating scale** (2.5 is
  the lowest possible score). **The model is right; the label is wrong.** This is
  **label noise**, and it caps any model's accuracy.
- **Most confident "false alarms"** are really angry reviews with scores of
  5.0–5.4, just above our cut-off of 5. Partly the cut-off is arbitrary; partly
  guests score inconsistently.

**Lesson:** always read the errors. They often reveal data problems, not model problems.

---

## Part B: Aspect extraction

### B1. Method
A **keyword pattern (regular expression) per aspect**, e.g. noise =
`nois*, loud, quiet, sound*, thin walls, traffic, construction`. Searched
separately in the positive box (praise) and the negative box (complaint).

Why keywords instead of a model? They're transparent (every match can be explained),
fast (515k reviews in about 3 minutes) and need no labels. The limitations are that
they miss synonyms and can't understand context.

### B2. Validating it (and finding a bug)
The report includes **random matches per aspect for a human to read**. The
first run showed that 2 of 3 "cleanliness complaints" were actually praise written in
the complaints box: *"the interior is old, yet everything is clean"*.

**Fix:** a stricter complaint pattern for cleanliness, where "clean" only counts when
negated ("not clean", "wasn't clean"), plus clear problem words (dirty, stains,
smell, mould, dust, grubby). Effect:

| | Before | After |
|---|---|---|
| Reviews with a cleanliness complaint | 5.9% | **3.9%** |
| Score drop when complained about | −1.82 | **−2.16** |

Fewer matches and a *stronger* score effect is what you expect when false matches
are removed. Still imperfect: "dirty neighbourhood" counts as a cleanliness complaint
although it's about the area.

**Lesson:** rule-based NLP must be checked by reading real examples. Numbers alone
would never have shown this bug.

### B3. Findings (515,212 reviews)

| Aspect | Complaint % | Praise % | Score drop when complained about |
|---|---|---|---|
| staff | 11.9 | 42.4 | −1.53 |
| room size | 11.5 | 7.5 | −1.07 |
| price/value | 10.1 | 5.3 | −0.92 |
| breakfast | 9.7 | 15.8 | −0.57 |
| bathroom | 9.2 | 6.0 | −1.10 |
| bed/sleep | 8.0 | 12.8 | −1.22 |
| noise | 6.3 | 5.1 | −1.00 |
| location | 5.2 | 44.7 | −0.71 |
| **cleanliness** | 3.9 | 14.6 | **−2.16** |
| temperature | 3.8 | 0.9 | −1.10 |
| wifi | 2.9 | 1.7 | −0.69 |

- **Staff and location are mostly praised** (42% and 45% of reviews).
- **Cleanliness is rarely mentioned as a complaint, but it hurts most** (−2.16 points).
  For hotel managers: fix cleanliness first.
- **Breakfast complaints are common but mild** (−0.57).
- **City differences:** room size complaints are highest in **Paris (15%)** and **London (13%)**,
  where rooms are famously small, vs about 7–8% elsewhere. Price/value complaints are
  highest in **Amsterdam (13%)**, and wifi complaints in **Vienna (5.4%)**.

Careful: these are **associations, not causes**. Unhappy guests also write longer
complaints, so they mention more aspects.

### B4. Saved for the chatbot
Table **`hotel_aspects`**: for each of 1,494 hotels × 11 aspects, the share of reviews
complaining about or praising that aspect. In Step 5 the chatbot can answer
"*Which Vienna hotels have the fewest noise complaints?*" with a SQL query.

---

## 2. Engineering notes

| Topic | What we did |
|---|---|
| **Privacy** | The transformer runs **offline** from the local cache (`HF_HUB_OFFLINE=1`), so no review text leaves the machine |
| **Broken dependency** | `transformers.pipeline()` crashed because the installed `torchvision` doesn't match `torch`. Instead of changing the user's packages, we loaded the model directly (`AutoTokenizer` + `AutoModelForSequenceClassification`), which doesn't need torchvision |
| **Optional heavy libraries** | PyTorch/transformers are in `requirements-nlp.txt`; `--skip-transformer` runs everything else without them |
| **Database dependency** | `hotel_aspects` references `hotels`, so the data loader now drops it before rebuilding hotels (PostgreSQL would refuse otherwise) |
| **Tests** | Small fake reviews with a known pattern; checks the time split, the label, the cleanliness bug fix, and both pipelines end to end |

---

## 3. What you can say in an interview

> "I built a bad-review classifier on 515k hotel reviews with a time-based split
> and 4.6% positives, so I evaluated with PR-AUC instead of accuracy. TF-IDF with
> separate vocabularies for the positive and negative text, plus logistic regression,
> reached PR-AUC 0.57 vs 0.22 for a length baseline, and beat a pretrained
> DistilBERT sentiment model (0.86 vs 0.65 on the same sample), because sentiment
> isn't the same as a bad score. Error analysis showed the most confident 'misses'
> were label noise: glowing reviews scored 2.5. I also built rule-based aspect
> extraction, validated it by reading samples, and fixed a bug where praise in the
> complaints box was counted as a complaint. Cleanliness complaints turned out to
> cost the most: 2.2 points."

---

## 4. Next step

**Step 5: embeddings + RAG chatbot.** Turn reviews into **embeddings** (vectors
that capture meaning) with the `all-MiniLM-L6-v2` model already on this machine,
store them in **ChromaDB**, and build a chatbot that answers questions like
*"quiet hotel in Vienna with a good breakfast"* using real reviews, with citations.
