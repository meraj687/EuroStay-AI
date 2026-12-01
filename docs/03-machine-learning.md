# Step 3: Machine learning (Airbnb price prediction)

**Goal:** given a listing's features (city, room type, size, location, ratings...),
predict its price. This is **regression** (predicting a number), and it is
**supervised learning** (we learn from examples where the answer is known).

Run it:
```
python -m eurostay.ml.train            # full run, about 10 minutes
python -m eurostay.ml.train --quick    # about 2 minutes, skips the leakage demo
python -m eurostay.ml.predict          # price an example listing
```

Output: `models/price_model.joblib` (the model), `models/price_model.json`
(its metadata), [`reports/ml/price_model_report.md`](../reports/ml/price_model_report.md)
(results and charts) and `reports/ml/experiments.jsonl` (a log of every run).

---

## 1. Files

| File | Job |
|---|---|
| `eurostay/ml/features.py` | Chooses the inputs (X), the target (y = log price) and the listing groups |
| `eurostay/ml/models.py` | The three models and the error metrics |
| `eurostay/ml/train.py` | The full workflow: split, leakage check, compare, tune, test, explain, save |
| `eurostay/ml/predict.py` | Loads the saved model and prices new listings, with input checks |
| `tests/test_ml.py` | Trains on a small made-up dataset with a known price rule and checks everything |

---

## 2. The workflow, step by step

### Step A: split off a test set FIRST
20% of listings go into a **test set** that is not touched until the very end.
Everything else (comparing models, tuning) happens on the other 80%.

*Why:* if you check the test set while making decisions, you slowly fit your
decisions to it, and the final score is too optimistic. The test set plays
the role of **future, unseen data**.

### Step B: avoid data leakage (the biggest lesson of this step)
The dataset has no listing ID. By matching city, coordinates, room type, capacity and
bedrooms we found that **76% of rows are the same flat listed twice**: once in
the weekday file and once in the weekend file, usually at almost the same price.

With a **random split**, one copy goes to training and the other to testing.
The model has effectively seen the answer. So we use a **grouped split**: every
flat gets a group number, and both copies always stay on the same side
(`GroupShuffleSplit`, `GroupKFold`).

Measured on our data:

| Model | Error with random split (looks like) | Error with grouped split (real) | Fake improvement |
|---|---|---|---|
| Cautious (≥ 20 listings per tree leaf) | €68.5 | €70.3 | 2.5% |
| Memorising (1 listing per leaf) | **€48.3** | €71.2 | **32%** |

With the wrong split, the memorising model looks like the clear winner (€48), so you
would pick it and report a score 32% better than reality. With the correct split
it's actually *worse* than the cautious model. **Leakage doesn't just inflate the
score; it makes you pick the wrong model.**

### Step C: always start with a baseline
**Baseline** = the simplest sensible prediction, with no machine learning:
*the median price of listings with the same city, room type and day type.*
If a complex model can't clearly beat this, it isn't worth the complexity.

### Step D: compare models with cross-validation
**Cross-validation (5-fold):** split the training data into 5 parts, train on 4
and measure on the 5th, rotate 5 times, then average. This gives a more
reliable score than a single split, plus a **standard deviation** (± how much it
varies).

| Model | How it works | CV error (MAE) |
|---|---|---|
| Baseline | Median of similar listings | €95.1 ± 2.4 |
| Ridge regression | Weighted sum of features (a straight-line model) | €79.5 ± 3.1 |
| Gradient boosting (default) | Hundreds of small decision trees, each correcting the last ones' mistakes | €70.3 ± 2.4 |
| Gradient boosting (tuned) | Same, with the best settings found | **€69.5 ± 2.4** |

*Why is gradient boosting better than Ridge?* Ridge assumes each feature adds a
fixed amount. Real prices have **interactions**: an extra bedroom adds more in
Amsterdam than in Athens, and coordinates only matter in combination
(lat + lng = a neighbourhood). Trees capture these automatically.

**Preprocessing differs by model:**
- Ridge needs **one-hot encoding** (city → columns city_Paris = 0/1, ...) and
  **scaling** (all numbers to mean 0, std 1), because it penalises big
  coefficients and compares them.
- Trees need neither: they split on thresholds ("bedrooms > 2?"), handle
  missing values and read categories directly.

### Step E: hyperparameter tuning
**Parameters** are learned from data (the trees' splits). **Hyperparameters**
are settings you choose before training:

| Hyperparameter | Meaning | Chosen |
|---|---|---|
| `learning_rate` | How much each new tree corrects the previous ones (small = slower but more careful) | 0.03 |
| `max_iter` | Number of trees | 800 |
| `max_leaf_nodes` | Max size (complexity) of each tree | 63 |
| `min_samples_leaf` | Min listings in a leaf; prevents memorising single listings | 20 |
| `l2_regularization` | Penalty that keeps predictions from becoming extreme | 0.1 |

**RandomizedSearchCV** tried 12 random combinations, each scored with 5-fold
grouped CV (60 models). The first run picked values at the edge of the grid,
so the grid was widened to check whether bigger or smaller values would do even
better. The second run chose `min_samples_leaf = 20` again, even though 5 and 10
were allowed. More flexibility didn't help, which matches the leakage
finding: memorising single flats doesn't generalise.

Tuning improved the CV error by only €0.8 (70.3 → 69.5). **That's normal:** good
features and a sound setup matter far more than tuning.

### Step F: final evaluation on the test set (only once)

| | MAE | Median % error | Within 20% of real price | R² (log price) |
|---|---|---|---|---|
| **Tuned model** | **€71.0** | **17.3%** | **56.2%** | **0.728** |
| Baseline | €96.6 | 24.1% | 42.4% | 0.494 |

**27% lower error than the baseline.** The test error (€71.0) is close to the CV
error (€69.5), a good sign that the model **generalises** and we didn't
overfit our choices.

**Metrics explained:**
- **MAE** (mean absolute error): on average we're off by €71. Easy to explain,
  but dominated by expensive listings (being 20% off on €1,000 is €200).
- **Median % error:** a typical listing is off by 17%. Fairer across cheap and expensive cities.
- **Within 20%:** share of listings priced within ±20%: 56%.
- **R²:** share of the variation in (log) price the model explains: 0 = useless, 1 = perfect.
  0.73 means 73%.

### Step G: per-city evaluation
One overall number can hide a city where the model is poor. The model beats the
baseline in **all 10 cities**. Typical % errors are similar everywhere
(14–20%), but R² is lowest in **Vienna (0.32)** and **Budapest (0.41)**: prices there
vary in ways our features don't capture. A good next step would be adding data
(neighbourhood, photos, amenities) for those cities.

### Step H: explain the model (permutation importance)
**Method:** shuffle one feature's column randomly (destroying its information)
and measure how much the error grows. A big increase means the model relies on that feature.

| Feature | Error increase when shuffled |
|---|---|
| city | €57.5 |
| room_type | €24.6 |
| attr_index_norm (attractions nearby) | €14.7 |
| person_capacity | €12.7 |
| bedrooms | €10.8 |
| lng / lat (coordinates) | €7.7 / €3.6 |
| dist_centre_km | €2.7 |
| day_type (weekday/weekend) | €0.6 |
| host_is_superhost | €0.5 |

**Careful interpretation:**
- **Distance looks unimportant (€2.7)**, but Step 2 showed it clearly matters.
  The reason is that **correlated features share credit**: coordinates and the
  attraction index already say "this flat is central". Shuffle distance alone
  and the model still knows the location from the others.
- **Importance is not causation.** It tells you what the *model* uses, not
  what *causes* prices.
- **Weekday/weekend barely matters (€0.6)**, consistent with Step 2's small
  premiums (except Amsterdam).

---

## 3. Bugs and traps found in this step (good interview stories)

1. **Leakage from duplicate listings.** Found by checking for duplicates before
   modelling; fixed with grouped splits; measured as up to 32% fake improvement.
2. **Early stopping leaks too.** `HistGradientBoosting` can stop training early
   using a *random* slice of training data, which would mix the two copies of a flat
   again. We turned it off and control the number of trees through tuning instead.
3. **Unrealistic "what-if" inputs.** The first prediction demo moved a Berlin
   flat 9 km out by changing only `dist_centre_km`, and the price went *up*. The
   coordinates and attraction score still said "city centre". Location features move
   together, so a what-if must change all of them. With a realistic input the
   price drops 36% (€389 → €248), matching Step 2.
4. **Expensive listings are under-predicted.** In the predicted-vs-actual chart,
   listings above ~€800 sit below the diagonal. Models pull extreme values
   towards the middle, and luxury depends on things we don't have (views, design).

---

## 4. Engineering choices

| Choice | Why |
|---|---|
| Target = log(price), report in euros | Training isn't dominated by a few luxury flats; people still get euros |
| Save metadata JSON next to the model | Records features, allowed categories, settings, metrics, date and library version: you can always tell what a model is |
| `predict.py` rejects unknown cities or missing fields | Better a clear error than a confident nonsense price |
| `experiments.jsonl` log | Every run's settings and results are kept, so you can compare runs (MLflow will replace this in Step 6) |
| Model file not in Git | It's binary and can be re-created with one command |
| Never load a pickle/joblib file from users | Loading one can run arbitrary code (a security risk) |
| scikit-learn's HistGradientBoosting instead of LightGBM/XGBoost | Same algorithm family, no extra installs; easy to swap later |

---

## 5. What you can say in an interview

> "I built an Airbnb price model for 10 European cities. Before modelling I found
> that 76% of rows were the same flat listed in both the weekday and weekend
> file, so I used grouped cross-validation. A random split would have overstated
> performance by up to 32% and led me to pick a model that memorised listings.
> A tuned gradient-boosting model cut error by 27% against a strong median
> baseline (MAE €71, median error 17%, R² 0.73 on log price), beat the baseline
> in every city, and I explained it with permutation importance, including why
> correlated location features split importance."

---

## 6. Next step

**Step 4: NLP on the hotel reviews.** Step 2 showed review text is the strongest
signal for hotel scores (rho = −0.47 for negative-text length). We'll build a
bad-review classifier from text, extract what guests talk about (cleanliness,
staff, location, noise), and create the **embeddings** the RAG chatbot will use in Step 5.
