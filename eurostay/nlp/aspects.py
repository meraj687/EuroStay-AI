"""Aspect extraction: WHAT do guests praise and complain about?

    python -m eurostay.nlp.aspects

Method: a keyword list (regular expression) per aspect, searched separately in
the positive and the negative text box. Because the dataset already splits
each review into "liked" and "disliked", a keyword in the negative box is a
complaint and in the positive box is praise. No sentiment model needed.

Why keywords instead of a big model?
  + transparent: every match can be explained and checked
  + fast: 515k reviews in about a minute on a laptop
  + no training labels needed
  - misses synonyms not in the list, and can't understand negation
    ("not noisy at all" in the negative box would count as a noise complaint)
The report includes random matches per aspect so a human can check accuracy.

Output:
  reports/nlp/aspects_report.md     overall and per-city results
  table hotel_aspects               per-hotel complaint/praise rates (used by the chatbot)
"""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

from eurostay.analysis import charts
from eurostay.analysis.run_eda import md_table
from eurostay.config import PROJECT_ROOT, settings
from eurostay.load_data import insert_dataframe
from eurostay.nlp.text import load_review_text
from eurostay.schema import hotel_aspects, metadata

log = logging.getLogger("eurostay.nlp")

ASPECTS: dict[str, str] = {
    "cleanliness": r"\b(?:clean\w*|dirt\w*|dust\w*|stain\w*|smell\w*|smelly|mou?ld\w*|hygien\w*|filth\w*)\b",
    "staff": r"\b(?:staff|reception\w*|service|friendly|unfriendly|rude|helpful|unhelpful|concierge|manager)\b",
    "location": r"\b(?:location|located|central|centre|center|walking distance|close to|near|nearby|metro|tube|station)\b",
    "noise": r"\b(?:nois\w*|loud|quiet|sound\w*|thin walls?|traffic|construction)\b",
    "room_size": r"\b(?:small|tiny|cramped|spacious|size|space)\b",
    "breakfast": r"\b(?:breakfast|buffet)\b",
    "bed_sleep": r"\b(?:beds?|mattress\w*|pillows?|sleep\w*)\b",
    "bathroom": r"\b(?:bathroom|shower|toilet|bath|towels?|water pressure)\b",
    "price_value": r"\b(?:price\w*|expensive|overpriced|value|cost\w*|charged?|money|pricey)\b",
    "wifi": r"\b(?:wi-?fi|internet)\b",
    "temperature": r"\b(?:air ?con\w*|aircon|heating|heater|too hot|too cold|temperature|ventilation)\b",
}
# Stricter patterns for the NEGATIVE box, where the general pattern misfires.
# The manual check (section 3 of the report) showed guests often write praise
# inside the complaints box: "the interior is old, yet everything is clean".
# So for cleanliness complaints, plain "clean" only counts when negated.
# (The dataset removed apostrophes: "wasn't" is stored as "wasn t".)
COMPLAINT_PATTERNS: dict[str, str] = {
    **ASPECTS,
    "cleanliness": (
        r"\b(?:dirt\w*|dust\w*|stain\w*|smell\w*|smelly|mou?ld\w*|unhygien\w*|filth\w*|unclean"
        r"|grubby|disgusting|cockroach\w*|bed ?bugs?"
        r"|(?:not|n t|nt|never|wasn t|weren t|isn t) (?:very |so |that |really |properly |fully )?clean\w*)\b"
    ),
}
_PRAISE_RX = {name: re.compile(p, re.IGNORECASE) for name, p in ASPECTS.items()}
_COMPLAINT_RX = {name: re.compile(p, re.IGNORECASE) for name, p in COMPLAINT_PATTERNS.items()}


def find_aspects(text: str, box: str = "pos") -> list[str]:
    """Aspects mentioned in one text. box='neg' uses the stricter complaint patterns."""
    patterns = _COMPLAINT_RX if box == "neg" else _PRAISE_RX
    return [name for name, rx in patterns.items() if rx.search(text or "")]


def mention_flags(reviews: pd.DataFrame) -> pd.DataFrame:
    """One True/False column per (aspect, box), e.g. 'noise_neg', 'noise_pos'."""
    flags = {}
    for name in ASPECTS:
        flags[f"{name}_neg"] = reviews["negative_review"].str.contains(
            COMPLAINT_PATTERNS[name], case=False, regex=True, na=False)
        flags[f"{name}_pos"] = reviews["positive_review"].str.contains(
            ASPECTS[name], case=False, regex=True, na=False)
    return pd.DataFrame(flags, index=reviews.index)


def overall_table(reviews: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Per aspect: how often it's a complaint / praise, and the score impact of a complaint."""
    rows = []
    for name in ASPECTS:
        complained = flags[f"{name}_neg"]
        rows.append({
            "aspect": name,
            "complaint_pct": round(100 * complained.mean(), 1),
            "praise_pct": round(100 * flags[f"{name}_pos"].mean(), 1),
            "avg_score_if_complained": round(reviews.loc[complained, "reviewer_score"].mean(), 2),
            "avg_score_otherwise": round(reviews.loc[~complained, "reviewer_score"].mean(), 2),
        })
    df = pd.DataFrame(rows)
    df["score_drop"] = (df["avg_score_if_complained"] - df["avg_score_otherwise"]).round(2)
    return df.sort_values("complaint_pct", ascending=False, ignore_index=True)


def per_group_rates(reviews: pd.DataFrame, flags: pd.DataFrame, group: str, box: str) -> pd.DataFrame:
    """% of reviews per group (city or hotel) mentioning each aspect in one box."""
    cols = [f"{name}_{box}" for name in ASPECTS]
    rates = flags[cols].groupby(reviews[group]).mean().mul(100).round(1)
    rates.columns = list(ASPECTS)
    return rates


def hotel_aspect_rows(reviews: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Long table for the database: one row per (hotel, aspect)."""
    counts = reviews.groupby("hotel_id").size().rename("reviews")
    neg = per_group_rates(reviews, flags, "hotel_id", "neg").stack().rename("complaint_pct")
    pos = per_group_rates(reviews, flags, "hotel_id", "pos").stack().rename("praise_pct")
    out = pd.concat([neg, pos], axis=1).reset_index()
    out.columns = ["hotel_id", "aspect", "complaint_pct", "praise_pct"]
    return out.merge(counts, on="hotel_id")[["hotel_id", "aspect", "reviews", "complaint_pct", "praise_pct"]]


def sample_matches(reviews: pd.DataFrame, flags: pd.DataFrame, per_aspect: int = 5) -> pd.DataFrame:
    """Random complaint matches per aspect, with the matched words shown, for a manual check."""
    rows = []
    for name in ASPECTS:
        hits = reviews.loc[flags[f"{name}_neg"], "negative_review"]
        for text in hits.sample(min(per_aspect, len(hits)), random_state=1):
            words = sorted({m.group(0).lower() for m in _COMPLAINT_RX[name].finditer(text)})
            snippet = (text[:120] + "...") if len(text) > 120 else text
            rows.append({"aspect": name, "matched": ", ".join(words), "negative text": snippet.replace("|", "/")})
    return pd.DataFrame(rows)


def run(reviews: pd.DataFrame, engine, report_dir: Path) -> dict:
    started = time.time()
    log.info("Searching %d reviews for %d aspects...", len(reviews), len(ASPECTS))
    flags = mention_flags(reviews)
    overall = overall_table(reviews, flags)
    city_complaints = per_group_rates(reviews, flags, "city", "neg").T.reset_index(names="aspect")

    rows = hotel_aspect_rows(reviews, flags)
    with engine.begin() as conn:
        metadata.drop_all(conn, tables=[hotel_aspects])
        metadata.create_all(conn, tables=[hotel_aspects])
        insert_dataframe(rows, "hotel_aspects", conn)
    log.info("Saved %d rows to hotel_aspects", len(rows))

    fig_dir = report_dir / "figures"
    figs = [
        charts.bar_h(overall, "aspect", "complaint_pct", fig_dir / "03_aspect_complaints.png",
                     "What guests complain about", "% of reviews mentioning it in the negative text",
                     fmt="{:.1f}%"),
        charts.diverging_bar_h(overall, "aspect", "score_drop", fig_dir / "04_aspect_score_drop.png",
                               "Average score change when guests complain about an aspect",
                               "Score points vs reviews without that complaint", fmt="{:+.2f}"),
    ]
    fig = lambda p: f"![{p.stem}](figures/{p.name})"  # noqa: E731
    text = f"""# Aspects: what guests praise and complain about

_Generated by `python -m eurostay.nlp.aspects`. Do not edit by hand._

Keyword search in the positive and negative text of {len(reviews):,} reviews.

## 1. Overall

{md_table(overall)}

{fig(figs[0])}

{fig(figs[1])}

## 2. Complaint rate by city (% of reviews)

{md_table(city_complaints)}

## 3. Manual check: random complaint matches

Read these to judge whether the keyword lists catch the right things.

{md_table(sample_matches(reviews, flags))}
"""
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "aspects_report.md").write_text(text, encoding="utf-8")
    log.info("Done in %ds", time.time() - started)
    return {"overall": overall, "hotel_rows": rows}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    engine = create_engine(settings.database_url.get_secret_value())
    run(load_review_text(engine), engine, PROJECT_ROOT / "reports" / "nlp")


if __name__ == "__main__":
    main()
