"""EuroStay web app (Streamlit).

    streamlit run frontend/app.py            # opens http://localhost:8501

The app never loads models itself: it only calls the API (API_URL). That's
how real products are split: the frontend can be redeployed, scaled or
replaced without touching the models, and the API can serve other clients too.

In-process mode (EUROSTAY_IN_PROCESS=1), for single-process hosts such as
Streamlit Community Cloud: the SAME FastAPI app runs inside this process and is
called through FastAPI's TestClient, so every request still goes through the
API's validation, error handling and security checks.
"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY")  # sent only if the API requires one
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}
IN_PROCESS = os.getenv("EUROSTAY_IN_PROCESS") == "1"

st.set_page_config(page_title="EuroStay AI", page_icon="🏨", layout="centered")


@st.cache_resource(show_spinner="Loading the models (first visit only, about a minute)...")
def in_process_api():
    """Create the FastAPI app once per server, shared by all visitors."""
    from fastapi.testclient import TestClient

    from eurostay.api.main import create_app

    # All visitors share one in-process client, so the per-client limit is set higher.
    return TestClient(create_app(api_key=API_KEY, rate_limit=600))


def call(method: str, path: str, **kwargs):
    """Call the API; show a friendly message instead of a crash when something fails."""
    try:
        if IN_PROCESS:
            r = in_process_api().request(method, path, headers=HEADERS, **kwargs)
        else:
            r = requests.request(method, f"{API_URL}{path}", headers=HEADERS, timeout=60, **kwargs)
    except requests.ConnectionError:
        st.error(f"Can't reach the API at {API_URL}. Is it running?")
        return None
    if r.status_code == 422:
        detail = r.json().get("detail")
        st.warning(detail if isinstance(detail, str) else "Please check the input values.")
        return None
    if r.status_code == 429:
        st.warning("Too many requests. Please wait a minute.")
        return None
    if r.status_code >= 400:  # works for both requests and TestClient (httpx) responses
        st.error(f"The API returned an error ({r.status_code}).")
        return None
    return r.json()


st.title("EuroStay AI")
st.caption("Hotel recommendations from 515k real reviews, Airbnb price estimates, "
           "and a review checker, for European cities.")

health = call("GET", "/health")
if health:
    missing = [name for name, ok in health["features"].items() if not ok]
    if missing:
        st.info(f"Not available on this server: {', '.join(missing)}")

ask_tab, price_tab, review_tab = st.tabs(["Ask about hotels", "Airbnb price estimate", "Review checker"])

# --- Hotel chatbot -----------------------------------------------------------
with ask_tab:
    cities = (call("GET", "/cities") or {}).get("hotel_review_cities", [])
    if cities:
        st.write(f"Hotel reviews available for: {', '.join(cities)}")
    question = st.text_input("What are you looking for?", "a quiet hotel in Vienna with a good breakfast",
                             max_chars=500)
    n = st.slider("Number of hotels", 1, 10, 3)
    if st.button("Find hotels", type="primary") and question.strip():
        with st.spinner("Searching reviews..."):
            result = call("POST", "/ask", json={"question": question, "max_hotels": n})
        if result:
            if not result["hotels"]:
                st.info(result["answer"])
            if result["aspects"]:
                st.caption(f"Understood: city = {result['city'] or 'any'}, "
                           f"looking at: {', '.join(result['aspects'])}")
            for i, h in enumerate(result["hotels"], 1):
                with st.container(border=True):
                    st.subheader(f"{i}. {h['name']}")
                    st.write(f"**{h['average_score']:.1f}/10** average from {h['total_reviews']:,} reviews, {h['city']}")
                    for aspect in result["aspects"]:
                        if aspect in h["complaint_pct"]:
                            st.write(f"{aspect.replace('_', ' ').title()} complaints: "
                                     f"**{h['complaint_pct'][aspect]:.1f}%** of reviews "
                                     f"(city average {h['city_complaint_pct'].get(aspect, 0):.1f}%)")
                    for s in h["praise"]:
                        st.success(f"“{s['text']}”  \n— guest score {s['score']}, review R{s['review_id']}")
                    for s in h["warnings"]:
                        st.warning(f"Watch out: “{s['text']}”  \n— guest score {s['score']}, review R{s['review_id']}")

# --- Price estimate ----------------------------------------------------------
with price_tab:
    st.write("Estimate a fair Airbnb price from the listing's features.")
    c1, c2 = st.columns(2)
    city = c1.selectbox("City", ["Amsterdam", "Athens", "Barcelona", "Berlin", "Budapest", "Lisbon",
                                 "London", "Paris", "Rome", "Vienna"], index=3)
    day_type = c2.radio("Stay", ["weekday", "weekend"], horizontal=True)
    room_type = c1.selectbox("Room type", ["Entire home/apt", "Private room", "Shared room"])
    capacity = c2.number_input("Guests", 1, 16, 2)
    bedrooms = c1.number_input("Bedrooms", 0, 10, 1)
    dist = c2.slider("Distance to centre (km)", 0.0, 20.0, 2.0, 0.5)
    metro = c1.slider("Distance to metro (km)", 0.0, 5.0, 0.5, 0.1)
    attractions = c2.slider("Attractions nearby (0-100)", 0, 100, 15)
    restaurants = c1.slider("Restaurants nearby (0-100)", 0, 100, 25)
    cleanliness = c2.slider("Cleanliness rating", 0, 10, 9)
    satisfaction = c1.slider("Guest satisfaction", 0, 100, 92)
    superhost = c2.checkbox("Superhost")
    st.caption("Coordinates are set to the city centre; the model also uses the distance and "
               "attraction sliders, which move together with location in the real data.")
    centres = {"Amsterdam": (52.37, 4.90), "Athens": (37.98, 23.73), "Barcelona": (41.39, 2.17),
               "Berlin": (52.52, 13.40), "Budapest": (47.50, 19.04), "Lisbon": (38.72, -9.14),
               "London": (51.51, -0.13), "Paris": (48.86, 2.35), "Rome": (41.90, 12.50), "Vienna": (48.21, 16.37)}
    if st.button("Estimate price", type="primary"):
        lat, lng = centres[city]
        result = call("POST", "/price", json={
            "city": city, "day_type": day_type, "room_type": room_type, "person_capacity": capacity,
            "bedrooms": bedrooms, "dist_centre_km": dist, "metro_dist_km": metro,
            "attr_index_norm": attractions, "rest_index_norm": restaurants,
            "cleanliness_rating": cleanliness, "guest_satisfaction": satisfaction,
            "lat": lat, "lng": lng, "host_is_superhost": superhost, "multi": False, "biz": False})
        if result:
            st.metric("Estimated price", f"€{result['price_eur']:,.0f}")
            st.caption("Typical error is about 17% (see reports/ml/price_model_report.md).")

# --- Review checker ----------------------------------------------------------
with review_tab:
    st.write("Will this review score below 5? Useful for spotting unhappy guests early.")
    liked = st.text_area("What the guest liked", "Good location", max_chars=5000)
    disliked = st.text_area("What the guest disliked", "Room was dirty and the staff were rude", max_chars=5000)
    if st.button("Check review", type="primary"):
        result = call("POST", "/review/classify", json={"positive": liked, "negative": disliked})
        if result:
            label = "Likely a bad review (score below 5)" if result["is_bad"] else "Likely fine"
            # One decimal: rounding 0.997 to "100%" would claim a certainty no model has.
            st.metric(label, f"{result['p_bad']:.1%} probability of a bad score")
