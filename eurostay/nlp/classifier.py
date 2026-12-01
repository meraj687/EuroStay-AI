"""Bad-review classifier: predict "score below 5" from the review TEXT only.

    python -m eurostay.nlp.classifier                   # full run
    python -m eurostay.nlp.classifier --skip-transformer  # without the pretrained-model comparison

Models compared:
  1. Baseline: only HOW MUCH was written (word counts). Step 2 showed long
     negative text goes with low scores (rho = -0.47).
  2. TF-IDF + logistic regression: WHICH words were written.
  3. Pretrained transformer (DistilBERT fine-tuned on movie-review sentiment),
     used as-is with no training on our data ("zero-shot transfer").

Business use: flag likely bad reviews early so a hotel can respond, or find
reviews whose text and score disagree.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from eurostay.analysis import charts
from eurostay.analysis.run_eda import md_table
from eurostay.config import PROJECT_ROOT, settings
from eurostay.nlp.text import TEST_START, VALID_START, load_review_text, time_split
from eurostay.tracking import log_run

log = logging.getLogger("eurostay.nlp")
TEXT_COLUMNS = ["positive_review", "negative_review"]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def _word_counts(X: pd.DataFrame) -> np.ndarray:
    """log(1 + number of words) in each text box."""
    return np.column_stack([np.log1p(X[c].str.split().str.len().fillna(0)) for c in TEXT_COLUMNS])


def make_length_baseline() -> Pipeline:
    return make_pipeline(FunctionTransformer(_word_counts), StandardScaler(),
                         LogisticRegression(class_weight="balanced"))


def make_tfidf_model(max_features: int = 100_000, min_df: int = 5) -> Pipeline:
    """TF-IDF turns text into numbers:
    - TF (term frequency): how often a word appears in this review
    - IDF (inverse document frequency): words that appear in almost every
      review ("the", "hotel") get a low weight; rare, telling words a high one
    ngram_range=(1, 2) also keeps word pairs, so "not clean" is a feature, not
    just "not" and "clean" separately.

    Positive and negative boxes get SEPARATE vocabularies: "clean" in the
    negative box ("room wasn't clean") means the opposite of "clean" in the
    positive box.

    class_weight="balanced": bad reviews are only ~4%, so mistakes on them are
    weighted ~24x more; otherwise the model learns to ignore them.
    """
    def vectorizer():
        return TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, max_features=max_features,
                               sublinear_tf=True, strip_accents="unicode")

    features = ColumnTransformer([("pos", vectorizer(), "positive_review"),
                                  ("neg", vectorizer(), "negative_review")])
    return Pipeline([("tfidf", features),
                     ("model", LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000))])


def transformer_scores(df: pd.DataFrame, batch_size: int = 32) -> np.ndarray:
    """P(negative sentiment) from a pretrained DistilBERT model, no training on our data.

    Runs offline from the local Hugging Face cache, so no review text is sent anywhere.
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    # Load the tokenizer and model directly rather than via transformers.pipeline():
    # pipeline() also imports image-processing code (torchvision), which we don't need.
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    name = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    # Pin the exact model version (a commit hash): if the model on the Hub were
    # ever changed or tampered with, we keep loading the version we evaluated.
    revision = "714eb0fa89d2f80546fda750413ed43d93601a13"
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(name, revision=revision).eval()
    negative_index = model.config.label2id["NEGATIVE"]

    texts = ("Negative: " + df["negative_review"] + ". Positive: " + df["positive_review"]).tolist()
    scores = []
    with torch.no_grad():  # inference only: no gradients needed, faster and less memory
        for i in range(0, len(texts), batch_size):
            batch = tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                              max_length=256, return_tensors="pt")
            probs = torch.softmax(model(**batch).logits, dim=-1)
            scores.extend(probs[:, negative_index].tolist())
    return np.array(scores)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def best_f1_threshold(y_true, scores) -> float:
    """The probability cut-off with the best F1 (chosen on VALIDATION data, never on test)."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def classification_metrics(y_true, scores, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": round(float(average_precision_score(y_true, scores)), 3),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 3),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 3),
        "true_pos": int(tp), "false_pos": int(fp), "false_neg": int(fn), "true_neg": int(tn),
    }


def top_words(model: Pipeline, n: int = 15) -> pd.DataFrame:
    """Words with the biggest weights. Positive weight -> pushes towards 'bad review'."""
    names = model.named_steps["tfidf"].get_feature_names_out()
    coefs = model.named_steps["model"].coef_[0]
    order = np.argsort(coefs)
    rows = [(names[i], coefs[i]) for i in np.concatenate([order[-n:][::-1], order[:n]])]
    df = pd.DataFrame(rows, columns=["feature", "weight"]).round(2)
    df["box"] = df["feature"].str.split("__").str[0].map({"pos": "positive text", "neg": "negative text"})
    df["phrase"] = df["feature"].str.split("__").str[1]
    return df[["phrase", "box", "weight"]]


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------

def run(reviews: pd.DataFrame, model_dir: Path, report_dir: Path, transformer_sample: int = 2000,
        max_features: int = 100_000, min_df: int = 5) -> dict:
    started = time.time()
    train, valid, test = time_split(reviews)
    sizes = {name: {"reviews": len(d), "bad_pct": round(100 * d["is_bad"].mean(), 2)}
             for name, d in [("train", train), ("valid", valid), ("test", test)]}
    log.info("Split: %s", sizes)

    results, curves, scores_test = [], {}, {}
    for name, model in [("Baseline: word counts only", make_length_baseline()),
                        ("TF-IDF + logistic regression", make_tfidf_model(max_features, min_df))]:
        log.info("Training %s...", name)
        model.fit(train[TEXT_COLUMNS], train["is_bad"])
        threshold = best_f1_threshold(valid["is_bad"], model.predict_proba(valid[TEXT_COLUMNS])[:, 1])
        scores = model.predict_proba(test[TEXT_COLUMNS])[:, 1]
        metrics = classification_metrics(test["is_bad"], scores, threshold)
        results.append({"model": name, "threshold": round(threshold, 3), **metrics})
        p, r, _ = precision_recall_curve(test["is_bad"], scores)
        curves[name] = (r, p)
        scores_test[name] = scores
        log.info("  %s", metrics)
    tfidf_model = model

    # Pretrained transformer vs TF-IDF on the SAME sample (transformers are slow on a CPU).
    transformer_result = None
    if transformer_sample:
        log.info("Pretrained transformer on %d test reviews...", transformer_sample)
        bad = test[test["is_bad"] == 1].sample(min(transformer_sample // 4, test["is_bad"].sum()), random_state=42)
        good = test[test["is_bad"] == 0].sample(transformer_sample - len(bad), random_state=42)
        sample = pd.concat([bad, good])
        t_scores = transformer_scores(sample)
        tfidf_scores = tfidf_model.predict_proba(sample[TEXT_COLUMNS])[:, 1]
        transformer_result = pd.DataFrame([
            {"model": "TF-IDF + logistic regression (trained on our data)",
             "pr_auc": round(average_precision_score(sample["is_bad"], tfidf_scores), 3),
             "roc_auc": round(roc_auc_score(sample["is_bad"], tfidf_scores), 3)},
            {"model": "DistilBERT sentiment (pretrained, not trained on our data)",
             "pr_auc": round(average_precision_score(sample["is_bad"], t_scores), 3),
             "roc_auc": round(roc_auc_score(sample["is_bad"], t_scores), 3)},
        ])
        log.info("\n%s", transformer_result)

    # Error analysis: the most confident mistakes of the TF-IDF model.
    t = results[-1]["threshold"]
    errors = test.assign(p_bad=scores_test["TF-IDF + logistic regression"])
    false_pos = errors[(errors["is_bad"] == 0) & (errors["p_bad"] >= t)].nlargest(5, "p_bad")
    false_neg = errors[(errors["is_bad"] == 1) & (errors["p_bad"] < t)].nsmallest(5, "p_bad")

    # Save model + metadata.
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(tfidf_model, model_dir / "bad_review_classifier.joblib")
    metadata = {
        "model": "TF-IDF (1-2 grams, separate positive/negative vocabularies) + LogisticRegression",
        "label": "reviewer_score < 5", "threshold": results[-1]["threshold"],
        "split": {"valid_start": VALID_START, "test_start": TEST_START, **sizes},
        "test_metrics": {k: v for k, v in results[-1].items() if k != "model"},
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
    }
    (model_dir / "bad_review_classifier.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Report.
    fig_dir = report_dir / "figures"
    words = top_words(tfidf_model)
    words_chart = words.assign(label=words["phrase"] + " (" + words["box"].str.replace(" text", "") + ")")
    figs = [
        charts.curves(curves, fig_dir / "01_precision_recall.png",
                      "Precision-recall on the newest reviews (test set)", "Recall (share of bad reviews found)",
                      "Precision (share of flagged reviews that are bad)", baseline=test["is_bad"].mean()),
        charts.diverging_bar_h(words_chart, "label", "weight", fig_dir / "02_top_words.png",
                               "Words that push towards (+) or away from (-) a bad review",
                               "Logistic regression weight", fmt="{:+.1f}"),
    ]
    write_report(report_dir / "bad_review_report.md", sizes, pd.DataFrame(results), transformer_result,
                 words, false_pos, false_neg, figs)
    log_run("bad-review-classifier", f"tfidf-{metadata['trained_at']}",
            params={"max_features": max_features, "min_df": min_df, "ngram_range": "1-2",
                    "valid_start": VALID_START, "test_start": TEST_START},
            metrics={"test": metadata["test_metrics"],
                     "baseline": {k: v for k, v in results[0].items() if k != "model"}},
            artifacts=[model_dir / "bad_review_classifier.json", report_dir / "bad_review_report.md", *figs],
            tags={"label": "reviewer_score < 5", "split": "time"})
    log.info("Done in %ds", time.time() - started)
    return {"results": results, "transformer": transformer_result, "metadata": metadata}


def _snippet(df: pd.DataFrame) -> pd.DataFrame:
    cut = lambda s: (s[:140] + "...") if len(s) > 140 else s  # noqa: E731
    return pd.DataFrame({"score": df["reviewer_score"], "p_bad": df["p_bad"].round(2),
                         "negative text": df["negative_review"].map(cut).str.replace("|", "/"),
                         "positive text": df["positive_review"].map(cut).str.replace("|", "/")})


def write_report(path, sizes, results, transformer, words, false_pos, false_neg, figs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = lambda p: f"![{p.stem}](figures/{p.name})"  # noqa: E731
    transformer_md = md_table(transformer) if transformer is not None else "_Skipped._"
    text = f"""# Bad-review classifier

_Generated by `python -m eurostay.nlp.classifier`. Do not edit by hand._

Label: **bad = reviewer score below 5**. Split by time: train before {VALID_START},
validation (to choose the threshold) until {TEST_START}, test = newest reviews.

{md_table(pd.DataFrame(sizes).T.reset_index(names="set"))}

## 1. Results on the test set

{md_table(results)}

{fig(figs[0])}

## 2. Pretrained transformer vs TF-IDF (same sample: 25% bad, 75% not bad)

{transformer_md}

## 3. Which words matter?

{md_table(words)}

{fig(figs[1])}

## 4. Error analysis

### Most confident false alarms (predicted bad, score was 5+)

{md_table(_snippet(false_pos))}

### Most confident misses (predicted fine, score was below 5)

{md_table(_snippet(false_neg))}
"""
    path.write_text(text, encoding="utf-8")


@lru_cache(maxsize=2)
def load_classifier(model_path: Path) -> tuple[Pipeline, float]:
    """(model, threshold), loaded once. Only ever load model files you created yourself."""
    model = joblib.load(model_path)
    threshold = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))["threshold"]
    return model, threshold


def predict_bad_review(positive: str, negative: str, model_path: Path | None = None) -> dict:
    """Probability that a review is bad, plus the yes/no decision at the saved threshold."""
    model_path = model_path or PROJECT_ROOT / "models" / "bad_review_classifier.joblib"
    model, threshold = load_classifier(model_path)
    p = float(model.predict_proba(pd.DataFrame({"positive_review": [positive],
                                                 "negative_review": [negative]}))[0, 1])
    return {"p_bad": round(p, 3), "is_bad": p >= threshold}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the bad-review classifier.")
    parser.add_argument("--skip-transformer", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    from sqlalchemy import create_engine
    reviews = load_review_text(create_engine(settings.database_url.get_secret_value()))
    run(reviews, PROJECT_ROOT / "models", PROJECT_ROOT / "reports" / "nlp",
        transformer_sample=0 if args.skip_transformer else 2000)


if __name__ == "__main__":
    main()
