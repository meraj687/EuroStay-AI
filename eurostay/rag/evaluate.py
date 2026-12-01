"""Evaluate retrieval honestly: would later guests agree with our recommendations?

    python -m eurostay.rag.evaluate

THE TRAP: the re-ranker uses complaint rates. Scoring it with the same
complaint rates would be circular ("marking your own exam").

THE FIX, a time split:
  - the re-ranker only sees complaint statistics from reviews BEFORE 2017-02-01
  - recommendations are scored on what guests said AFTERWARDS
    (Feb-Aug 2017: complaint rate for the asked aspect, and average score)

Methods compared, for 30 questions (5 aspects x 6 cities):
  random      - any hotel in the city (the expected value = city average)
  vector only - semantic search over praise snippets, no statistics
  hybrid      - semantic search + re-ranking by past complaint rates

Metric: complaint rate of the top-5 hotels relative to the city average,
e.g. -30% = later guests complained 30% less often than at a typical hotel.
"""
from __future__ import annotations

import logging
import time

import pandas as pd
from sqlalchemy import create_engine

from eurostay.analysis import charts
from eurostay.analysis.run_eda import md_table
from eurostay.config import PROJECT_ROOT, settings
from eurostay.nlp.aspects import ASPECTS, mention_flags
from eurostay.nlp.text import TEST_START, load_review_text
from eurostay.rag.answer import extractive_answer
from eurostay.rag.retrieve import Context, load_context, retrieve

log = logging.getLogger("eurostay.rag")

QUESTIONS = {
    "noise": "a quiet hotel in {city}",
    "cleanliness": "a very clean hotel in {city}",
    "breakfast": "a hotel in {city} with an excellent breakfast",
    "staff": "a hotel in {city} with friendly and helpful staff",
    "bed_sleep": "a hotel in {city} with really comfortable beds",
}
MIN_FUTURE_REVIEWS = 20  # hotels with fewer later reviews are too noisy to score


def period_rates(reviews: pd.DataFrame, flags: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    """Long table (hotel_id, aspect, complaint_pct) from the reviews selected by mask."""
    cols = [f"{a}_neg" for a in ASPECTS]
    rates = flags.loc[mask, cols].groupby(reviews.loc[mask, "hotel_id"]).mean().mul(100)
    rates.columns = list(ASPECTS)
    return rates.stack().rename("complaint_pct").reset_index().rename(columns={"level_1": "aspect"})


def run(engine, k: int = 5) -> dict:
    started = time.time()
    reviews = load_review_text(engine)
    log.info("Finding aspect mentions in %d reviews...", len(reviews))
    flags = mention_flags(reviews)
    past = reviews["review_date"] < TEST_START
    future = ~past

    full_ctx = load_context(engine)
    past_ctx = Context(full_ctx.hotels, period_rates(reviews, flags, past))

    fut = period_rates(reviews, flags, future).pivot(index="hotel_id", columns="aspect", values="complaint_pct")
    fut_counts = reviews[future].groupby("hotel_id").size()
    fut_score = reviews[future].groupby("hotel_id")["reviewer_score"].mean()
    eligible = fut_counts[fut_counts >= MIN_FUTURE_REVIEWS].index

    rows, examples = [], []
    for city in full_ctx.cities:
        city_hotels = full_ctx.hotels.loc[full_ctx.hotels["city"] == city, "hotel_id"]
        city_hotels = city_hotels[city_hotels.isin(eligible)]
        for aspect, template in QUESTIONS.items():
            question = template.format(city=city)
            city_rate = fut.loc[city_hotels, aspect].mean()
            city_score = fut_score.loc[city_hotels].mean()
            row = {"city": city, "aspect": aspect, "question": question}
            for method, use_aspects in [("vector only", False), ("hybrid", True)]:
                t0 = time.time()
                r = retrieve(question, past_ctx, k=k, use_aspects=use_aspects)
                row[f"{method} ms"] = round(1000 * (time.time() - t0))
                ids = [h.hotel_id for h in r.hotels if h.hotel_id in eligible]
                row["parsed_ok"] = aspect in r.aspects
                row[f"{method} complaint vs city %"] = round(100 * (fut.loc[ids, aspect].mean() / city_rate - 1), 1)
                row[f"{method} score vs city"] = round(fut_score.loc[ids].mean() - city_score, 2)
                if method == "hybrid" and aspect in ("noise", "breakfast") and city in ("Vienna", "London"):
                    examples.append(extractive_answer(retrieve(question, full_ctx, k=3)))
            rows.append(row)
        log.info("  %s done", city)

    detail = pd.DataFrame(rows)
    metric_cols = ["vector only complaint vs city %", "hybrid complaint vs city %",
                   "vector only score vs city", "hybrid score vs city"]
    by_aspect = detail.groupby("aspect")[metric_cols].mean().round(1).reset_index()
    overall = detail[metric_cols].mean().round(2)
    report = write_report(detail, by_aspect, overall, examples)
    log.info("Overall: %s", overall.to_dict())
    log.info("Done in %ds, report: %s", time.time() - started, report)
    return {"detail": detail, "by_aspect": by_aspect, "overall": overall}


def write_report(detail, by_aspect, overall, examples):
    out_dir = PROJECT_ROOT / "reports" / "rag"
    chart_df = pd.DataFrame({
        "method": ["Random hotel in the city", "Vector search only", "Hybrid (vector + complaint stats)"],
        "value": [0.0, overall["vector only complaint vs city %"], overall["hybrid complaint vs city %"]],
    })
    fig = charts.diverging_bar_h(chart_df, "method", "value", out_dir / "figures" / "01_retrieval_eval.png",
                                 "Later guests' complaint rate for the asked aspect, top-5 hotels",
                                 "% vs city average (negative = fewer complaints = better)", fmt="{:+.1f}%")
    text = f"""# RAG retrieval evaluation

_Generated by `python -m eurostay.rag.evaluate`. Do not edit by hand._

Time split: the re-ranker only used complaint statistics from reviews before
{TEST_START}; recommendations are scored on reviews written after it.
30 questions = 5 aspects x 6 cities, top-5 hotels each. Hotels with fewer
than {MIN_FUTURE_REVIEWS} later reviews are not scored.

## Overall (average of 30 questions)

| method | complaint rate vs city average | average later score vs city average |
|---|---|---|
| random hotel in the city | 0% | 0.00 |
| vector search only | {overall['vector only complaint vs city %']:+.1f}% | {overall['vector only score vs city']:+.2f} |
| hybrid (vector + past complaint stats) | {overall['hybrid complaint vs city %']:+.1f}% | {overall['hybrid score vs city']:+.2f} |

![{fig.stem}](figures/{fig.name})

## By aspect

{md_table(by_aspect)}

## All questions

{md_table(detail)}

## Example answers (extractive mode, top 3)

""" + "\n\n".join(f"```\n{e}\n```" for e in examples)
    path = out_dir / "retrieval_eval.md"
    path.write_text(text, encoding="utf-8")
    return path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    run(create_engine(settings.database_url.get_secret_value()))


if __name__ == "__main__":
    main()
