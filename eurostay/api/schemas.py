"""Request and response shapes.

Pydantic checks every request BEFORE our code runs: types, required fields and
sensible ranges. A request with bedrooms=-3 or a 1 MB "question" is rejected
with a clear 422 error, and never reaches the model.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Listing(BaseModel):
    city: str = Field(examples=["Berlin"], max_length=50)
    day_type: Literal["weekday", "weekend"]
    room_type: Literal["Entire home/apt", "Private room", "Shared room"]
    person_capacity: int = Field(ge=1, le=16)
    bedrooms: int = Field(ge=0, le=10)
    dist_centre_km: float = Field(ge=0, le=50)
    metro_dist_km: float = Field(ge=0, le=20)
    attr_index_norm: float = Field(ge=0, le=100, description="Attractions nearby, 0-100 within the city")
    rest_index_norm: float = Field(ge=0, le=100, description="Restaurants nearby, 0-100 within the city")
    cleanliness_rating: float = Field(ge=0, le=10)
    guest_satisfaction: float = Field(ge=0, le=100)
    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)
    host_is_superhost: bool = False
    multi: bool = Field(False, description="Host has 2-4 listings")
    biz: bool = Field(False, description="Host has more than 4 listings")


class PriceResponse(BaseModel):
    price_eur: float
    model: str


class ReviewRequest(BaseModel):
    positive: str = Field("", max_length=5000, description="What the guest liked")
    negative: str = Field("", max_length=5000, description="What the guest disliked")


class ReviewResponse(BaseModel):
    p_bad: float = Field(description="Probability the review scores below 5")
    is_bad: bool


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["a quiet hotel in Vienna with a good breakfast"])
    max_hotels: int = Field(5, ge=1, le=10)


class AskResponse(BaseModel):
    answer: str
    city: str | None
    aspects: list[str]
    hotels: list[dict]
    invalid_citations: list[int]
