"""Retrieval: question -> ranked hotels with supporting review snippets.

Pipeline (the R in RAG):
  1. Understand the question: which city? which aspects (quiet, clean, breakfast...)?
     Aspect detection reuses the Step 4 keyword patterns.
  2. Vector search: embed the question, find the most similar LIKED snippets
     (filtered to the city with a metadata filter).
  3. Group snippets by hotel: semantic score = mean similarity of its 3 best snippets.
  4. Re-rank ("hybrid"): if the question names aspects, combine
        50% semantic match  +  50% how RARELY the hotel gets complaints about them
     The complaint rates come from ALL reviews (Step 4 table hotel_aspects),
     not just the sampled snippets, so they are much more reliable.
  5. Evidence: the best matching praise, plus the most related COMPLAINT
     for each hotel, so the answer is honest about downsides.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from eurostay.nlp.aspects import find_aspects
from eurostay.rag.index import embed, get_collection


@dataclass
class HotelResult:
    hotel_id: int
    name: str
    city: str
    average_score: float
    total_reviews: int
    semantic: float                      # 0-1, how well guests' praise matches the question
    final: float                         # ranking score
    complaint_pct: dict[str, float] = field(default_factory=dict)       # this hotel
    city_complaint_pct: dict[str, float] = field(default_factory=dict)  # city average
    praise: list[dict] = field(default_factory=list)                    # snippets
    warnings: list[dict] = field(default_factory=list)


@dataclass
class Retrieval:
    query: str
    city: str | None
    aspects: list[str]
    hotels: list[HotelResult]
    note: str | None = None


@dataclass
class Context:
    """Hotel facts and per-hotel aspect statistics, loaded once from the database."""
    hotels: pd.DataFrame          # hotel_id, hotel_name, city, average_score, total_reviews
    aspect_stats: pd.DataFrame    # hotel_id, aspect, complaint_pct

    @property
    def cities(self) -> list[str]:
        return sorted(self.hotels["city"].unique())


def load_context(engine) -> Context:
    from sqlalchemy import text

    with engine.connect() as conn:
        hotels = pd.read_sql(text("SELECT hotel_id, hotel_name, city, average_score, total_reviews FROM hotels"),
                             conn)
        stats = pd.read_sql(text("SELECT hotel_id, aspect, complaint_pct FROM hotel_aspects"), conn)
    return Context(hotels, stats)


def parse_query(query: str, cities: list[str]) -> tuple[str | None, list[str]]:
    lowered = query.lower()
    city = next((c for c in cities if c.lower() in lowered), None)
    return city, find_aspects(query, box="pos")


def _pct_rank(values: pd.Series) -> pd.Series:
    """0 = worst, 1 = best, by rank. Puts different units on one common scale."""
    return values.rank(pct=True) if len(values) > 1 else pd.Series(1.0, index=values.index)


def retrieve(query: str, ctx: Context, k: int = 5, n_snippets: int = 300, collection=None,
             use_aspects: bool = True) -> Retrieval:
    collection = collection or get_collection()
    city, aspects = parse_query(query, ctx.cities)

    known = ("Amsterdam", "Athens", "Barcelona", "Berlin", "Budapest", "Lisbon", "London", "Milan",
             "Paris", "Rome", "Vienna")
    mentioned_other = [c for c in known if c.lower() in query.lower() and c not in ctx.cities]
    if city is None and mentioned_other:
        return Retrieval(query, None, aspects, [], note=(
            f"Hotel reviews are only available for {', '.join(ctx.cities)}; "
            f"not for {', '.join(mentioned_other)}."))

    q_vec = embed([query])[0].tolist()
    where = {"box": "liked"} if city is None else {"$and": [{"box": "liked"}, {"city": city}]}
    res = collection.query(query_embeddings=[q_vec], n_results=n_snippets, where=where,
                           include=["documents", "metadatas", "distances"])
    if not res["ids"][0]:
        return Retrieval(query, city, aspects, [], note="No matching reviews found.")

    hits = pd.DataFrame(res["metadatas"][0])
    hits["text"] = res["documents"][0]
    hits["similarity"] = 1 - np.array(res["distances"][0])  # cosine distance -> similarity

    per_hotel = (hits.sort_values("similarity", ascending=False).groupby("hotel_id")["similarity"]
                 .apply(lambda s: s.head(3).mean()).rename("semantic").to_frame())

    stats = ctx.aspect_stats[ctx.aspect_stats["aspect"].isin(aspects)]
    if use_aspects and aspects:
        complaint = stats.groupby("hotel_id")["complaint_pct"].mean()
        per_hotel["complaint"] = complaint.reindex(per_hotel.index)
        per_hotel["complaint"] = per_hotel["complaint"].fillna(per_hotel["complaint"].median())
        per_hotel["final"] = 0.5 * _pct_rank(per_hotel["semantic"]) + 0.5 * _pct_rank(-per_hotel["complaint"])
    else:
        per_hotel["final"] = per_hotel["semantic"]

    top = per_hotel.sort_values("final", ascending=False).head(k)
    info = ctx.hotels.set_index("hotel_id")
    city_hotels = info.index[info["city"] == city] if city else info.index
    city_avg = (stats[stats["hotel_id"].isin(city_hotels)].groupby("aspect")["complaint_pct"].mean().round(1)
                .to_dict())

    results = []
    for hotel_id, row in top.iterrows():
        h = info.loc[hotel_id]
        mine = stats[stats["hotel_id"] == hotel_id].set_index("aspect")["complaint_pct"].round(1).to_dict()
        praise = hits[hits["hotel_id"] == hotel_id].nlargest(2, "similarity")
        results.append(HotelResult(
            hotel_id=int(hotel_id), name=h["hotel_name"], city=h["city"],
            average_score=float(h["average_score"]), total_reviews=int(h["total_reviews"]),
            semantic=round(float(row["semantic"]), 3), final=round(float(row["final"]), 3),
            complaint_pct=mine, city_complaint_pct=city_avg,
            praise=_snippets(praise),
            warnings=_related_complaint(collection, q_vec, int(hotel_id)),
        ))
    return Retrieval(query, city, aspects, results)


def _snippets(df: pd.DataFrame) -> list[dict]:
    return [{"review_id": int(r.review_id), "text": r.text, "score": float(r.score), "date": r.date}
            for r in df.itertuples()]


# Guests often write "nothing, all was perfect" in the DISLIKED box. That's not a warning.
NO_COMPLAINT = re.compile(r"^\s*(?:nothing|none|no complaints?|n/?a|all (?:was |were )?(?:good|great|fine|perfect))\b",
                          re.IGNORECASE)


def _related_complaint(collection, q_vec: list[float], hotel_id: int) -> list[dict]:
    """The DISLIKED snippet of this hotel most related to the question (skipping non-complaints)."""
    res = collection.query(query_embeddings=[q_vec], n_results=5,
                           where={"$and": [{"hotel_id": hotel_id}, {"box": "disliked"}]},
                           include=["documents", "metadatas"])
    for text, meta in zip(res["documents"][0], res["metadatas"][0], strict=False):
        if not NO_COMPLAINT.match(text):
            return [{"review_id": int(meta["review_id"]), "text": text,
                     "score": float(meta["score"]), "date": meta["date"]}]
    return []
