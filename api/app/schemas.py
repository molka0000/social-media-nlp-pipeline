"""Schémas Pydantic (validation des entrées / sorties de l'API)."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class TextsIn(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=256,
                             examples=[["I feel so alone lately 😔 #Depression https://t.co/x @friend"]])


class CleanedText(BaseModel):
    original_text: str
    clean_text: str
    normalized_text: str
    hashtags: list[str]


class Sentiment(BaseModel):
    label: str
    score: float


class Themes(BaseModel):
    dominant: Optional[str]
    detected: list[str]
    scores: dict[str, float]


class AnalyzedText(CleanedText):
    sentiment: Sentiment
    themes: Themes


class RawPost(BaseModel):
    post_id: str
    source: str = Field(..., examples=["twitter"])
    text: str
    created_at: Optional[datetime] = None
    author_hash: Optional[str] = None
    lang: Optional[str] = None
    url: Optional[str] = None
    likes: Optional[int] = None
    shares: Optional[int] = None
    query: Optional[str] = None


class PostsIn(BaseModel):
    posts: list[RawPost] = Field(..., min_length=1, max_length=256)


class ProcessResult(BaseModel):
    received: int
    stored: int
    posts: list[dict]
