"""Run the whole exploratory analysis and write a report.

    python -m eurostay.analysis.run_eda

Output:
    reports/eda_report.md      all numbers and tables (generated, so always current)
    reports/figures/*.png      the charts used in the report
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

from eurostay.analysis import charts, queries
from eurostay.analysis import stats as st
from eurostay.config import PROJECT_ROOT, settings

log = logging.getLogger("eurostay.eda")

REPORT_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"


def md_table(df: pd.DataFrame) -> str:
    """DataFrame -> Markdown table (renders nicely on GitHub)."""
    def cell(v):
        if isinstance(v, float):
            return f"{v:.2e}" if 0 < abs(v) < 0.001 else f"{v:,.2f}".rstrip("0").rstrip(".")
        return f"{v:,}" if isinstance(v, int) else str(v)
    header = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def fmt_p(p: float) -> str:
    """p-values below ~1e-300 can't be stored as floats and become exactly 0."""
    return "< 1e-300" if p == 0 else f"{p:.2g}"


def yes_no(series: pd.Series) -> pd.Series:
    return series.astype(bool).map({True: "yes", False: "no"})


def fig_link(path: Path) -> str:
    return f"![{path.stem}](figures/{path.name})"


def analyse_hotels(engine, out: list[str]) -> None:
    log.info("Loading hotel reviews...")
    reviews = queries.hotel_reviews_frame(engine)
    hotels = queries.hotels_frame(engine)

    out.append("## 1. Hotel reviews\n")

    # 1a. Overview per city (aggregated in SQL)
    out.append("### 1a. Cities at a glance\n")
    out.append(md_table(queries.city_review_summary(engine)) + "\n")
    out.append(f"Hotels without coordinates: **{hotels['lat'].isna().sum()}** of {len(hotels)}.\n")

    # 1b. Score distribution
    score = reviews["reviewer_score"]
    out.append("### 1b. How are scores distributed?\n")
    out.append(
        f"Mean **{score.mean():.2f}**, median **{score.median():g}**, "
        f"skewness **{score.skew():.2f}** (negative = long tail towards low scores). "
        f"{(score >= 9).mean():.0%} of reviews score 9 or more; {(score < 5).mean():.1%} score below 5.\n"
    )
    out.append(fig_link(charts.histogram(score, FIG_DIR / "01_score_distribution.png",
                                         f"{(score >= 9).mean():.0%} of reviews score 9 or higher; "
                                         "a long tail of unhappy guests",
                                         "Reviewer score (0-10)", bins=[x / 2 for x in range(5, 21)])) + "\n")

    # 1c. Nationality
    out.append("### 1c. Do reviewers from some countries score differently?\n")
    top = reviews["reviewer_nationality"].value_counts().head(15).index
    top_reviews = reviews[reviews["reviewer_nationality"].isin(top)]
    gaps = st.group_score_gaps(top_reviews, "reviewer_nationality", "reviewer_score", min_n=1000)
    kw = st.kruskal_test(top_reviews, "reviewer_nationality", "reviewer_score")
    out.append(md_table(gaps.rename(columns={"reviewer_nationality": "nationality"})) + "\n")
    out.append(
        f"Kruskal-Wallis across the 15 largest nationalities: p = {fmt_p(kw['p_value'])}, "
        f"effect size epsilon² = **{kw['epsilon_squared']}**.\n"
    )
    out.append(fig_link(charts.diverging_bar_h(
        gaps, "reviewer_nationality", "gap", FIG_DIR / "02_nationality_gap.png",
        "Score difference from the overall average, by reviewer nationality",
        "Points above (+) or below (-) the average of the 15 largest groups")) + "\n")

    # 1d. Traveller type and trip type
    out.append("### 1d. Who gives the best scores?\n")
    trav = st.group_score_gaps(reviews, "traveler_type", "reviewer_score", min_n=1000)
    trip = st.group_score_gaps(reviews.dropna(subset=["trip_type"]), "trip_type", "reviewer_score", min_n=1000)
    out.append(md_table(trav) + "\n\n" + md_table(trip) + "\n")
    out.append(fig_link(charts.bar_h(trav, "traveler_type", "mean", FIG_DIR / "03_traveler_type.png",
                                     "Average score by type of traveller", "Average reviewer score",
                                     fmt="{:.2f}")) + "\n")

    # 1e. Review length vs score
    out.append("### 1e. Do unhappy guests write more?\n")
    neg = st.spearman(reviews, "negative_word_count", "reviewer_score")
    pos = st.spearman(reviews, "positive_word_count", "reviewer_score")
    out.append(
        f"Spearman correlation with score: negative-text length rho = **{neg['rho']}**, "
        f"positive-text length rho = **{pos['rho']}** (n = {neg['n']:,}).\n"
    )

    # 1f. Trend over time
    out.append("### 1f. Do scores change over time?\n")
    quarterly = (reviews.set_index("review_date")["reviewer_score"].resample("QE")
                 .agg(["mean", "count"]).round(3).reset_index())
    quarterly["review_date"] = quarterly["review_date"].dt.to_period("Q").astype(str)
    out.append(md_table(quarterly.rename(columns={"review_date": "quarter"})) + "\n")


def analyse_airbnb(engine, out: list[str]) -> None:
    log.info("Loading Airbnb listings...")
    airbnb = queries.airbnb_frame(engine)
    out.append("## 2. Airbnb listings\n")

    # 2a. Price distribution and outliers
    price = airbnb["price_eur"]
    o = st.iqr_outliers(price)
    out.append("### 2a. Price distribution and outliers\n")
    out.append(
        f"Median **€{o['median']:,.0f}**, mean **€{price.mean():,.0f}**, max **€{o['max']:,.0f}**. "
        f"Skewness **{price.skew():.1f}**. Using the 1.5×IQR rule, **{o['outliers']:,}** listings "
        f"({o['outlier_pct']}%) are above €{o['upper_fence']:,.0f}. They are kept in the data "
        f"(they are real listings) but medians are used below so they don't distort comparisons.\n"
    )

    # 2b. Median price by city
    out.append("### 2b. Typical price by city\n")
    by_city = (airbnb.groupby("city")
               .agg(listings=("price_eur", "size"), median_price=("price_eur", "median"),
                    guest_satisfaction=("guest_satisfaction", "mean"))
               .round(1).reset_index().sort_values("median_price", ascending=False))
    out.append(md_table(by_city) + "\n")
    out.append(fig_link(charts.bar_h(by_city, "city", "median_price", FIG_DIR / "04_price_by_city.png",
                                     "Median Airbnb price by city", "Median price (EUR)",
                                     fmt="€{:,.0f}")) + "\n")

    # 2c. Weekend premium
    out.append("### 2c. Are weekends more expensive?\n")
    wp = st.weekend_premium(airbnb)
    out.append(md_table(wp.assign(p_value=wp["p_value"].map(fmt_p), significant=yes_no(wp["significant"]))) + "\n")
    out.append(
        f"Mann-Whitney U test per city; *significant* uses the Bonferroni-corrected "
        f"threshold 0.05 / {len(wp)} = {0.05 / len(wp):.3f}.\n"
    )
    out.append(fig_link(charts.diverging_bar_h(
        wp, "city", "premium_pct", FIG_DIR / "05_weekend_premium.png",
        "Weekend vs weekday median price", "Difference (%)", fmt="{:+.1f}%",
        mark_col="significant",
        note="* statistically significant (Mann-Whitney U, Bonferroni-corrected p < 0.005)")) + "\n")

    # 2d. Distance to centre
    out.append("### 2d. Does distance to the centre matter?\n")
    dist = st.spearman(airbnb, "dist_centre_km", "price_eur")
    per_city = pd.DataFrame(
        [{"city": c, **st.spearman(g, "dist_centre_km", "price_eur")} for c, g in airbnb.groupby("city")]
    )[["city", "rho", "n"]].sort_values("rho", ignore_index=True)
    out.append(f"All cities pooled: rho = **{dist['rho']}**. Within each city:\n\n{md_table(per_city)}\n")
    out.append(
        "Pooling hides the effect because cities differ in both price level and size "
        "(Simpson's paradox). To compare fairly, each price is expressed as a % of its "
        "own city's median price before grouping by distance:\n"
    )
    airbnb["price_index"] = 100 * airbnb["price_eur"] / airbnb.groupby("city")["price_eur"].transform("median")
    bands = st.binned_median(airbnb, "dist_centre_km", "price_index", [0, 1, 2, 3, 4, 5, 7, 10, 30])
    out.append(md_table(bands.rename(columns={"median": "median_price_index"})) + "\n")
    out.append(fig_link(charts.line(bands, "bin", "median", FIG_DIR / "06_price_vs_distance.png",
                                    "Within a city, listings far from the centre are cheaper",
                                    "Distance to centre (km)",
                                    "Median price (% of city median)")) + "\n")

    # 2e. Room type and host type
    out.append("### 2e. Room type and superhosts\n")
    room = airbnb.groupby("room_type")["price_eur"].agg(listings="size", median_price="median").reset_index()
    host = (airbnb.groupby("host_is_superhost")
            .agg(listings=("price_eur", "size"), median_price=("price_eur", "median"),
                 guest_satisfaction=("guest_satisfaction", "mean"), cleanliness=("cleanliness_rating", "mean"))
            .round(2).reset_index())
    host["host_is_superhost"] = yes_no(host["host_is_superhost"])
    out.append(md_table(room) + "\n\n" + md_table(host) + "\n")
    sat = st.spearman(airbnb, "price_eur", "guest_satisfaction")
    out.append(f"Price vs guest satisfaction: rho = **{sat['rho']}** (does paying more make guests happier?).\n")


def main() -> Path:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)  # hide noisy chart messages
    engine = create_engine(settings.database_url.get_secret_value())
    out = ["# EuroStay AI: Exploratory Data Analysis\n",
           "_Generated by `python -m eurostay.analysis.run_eda`. Do not edit by hand._\n"]
    analyse_hotels(engine, out)
    analyse_airbnb(engine, out)
    REPORT_DIR.mkdir(exist_ok=True)
    report = REPORT_DIR / "eda_report.md"
    report.write_text("\n".join(out), encoding="utf-8")
    log.info("Report written to %s", report)
    return report


if __name__ == "__main__":
    main()
