"""Tests unitaires : nettoyage + endpoints (modèles NLP et MongoDB simulés)."""
import mongomock
import pytest
from fastapi.testclient import TestClient

from app.cleaning import clean_text, normalize_text, preprocess
from app.db import PostRepository
from app.main import create_app


# ---------- Nettoyage ----------
def test_removes_urls_mentions_emojis():
    raw = "RT @john: I feel sooo alone 😔😔 https://t.co/abc #Depression &amp; tired!!!"
    out = clean_text(raw)
    assert "http" not in out and "@" not in out and "😔" not in out
    assert out == "I feel sooo alone Depression tired!"


def test_hashtag_camel_case_split():
    assert clean_text("#MentalHealthAwareness matters") == "Mental Health Awareness matters"


def test_normalize():
    assert normalize_text("Je suis ÉPUISÉE, soooo tired!!") == "je suis epuisee soo tired"


def test_preprocess_empty_after_cleaning():
    res = preprocess("😭😭 https://t.co/x @someone")
    assert res["clean_text"] == "" and res["normalized_text"] == ""


# ---------- API ----------
class FakeAnalyzer:
    ready = True

    def analyze(self, texts):
        out = []
        for t in texts:
            neg = any(w in t.lower() for w in ("alone", "sad", "tired"))
            out.append({"sentiment": {"label": "negative" if neg else "positive", "score": 0.9},
                        "themes": {"dominant": "solitude" if "alone" in t.lower() else "espoir_retablissement",
                                   "detected": ["solitude"] if "alone" in t.lower() else [],
                                   "scores": {"solitude": 0.8}}})
        return out


class MockRepository(PostRepository):
    """mongomock ne gère pas bulk_write avec les dernières versions de pymongo."""

    def upsert_many(self, docs):
        for d in docs:
            self.collection.update_one({"post_id": d["post_id"]}, {"$set": d}, upsert=True)
        return len(docs)


@pytest.fixture
def client():
    coll = mongomock.MongoClient()["test"]["analyzed_posts"]
    app = create_app(analyzer=FakeAnalyzer(), repository=MockRepository(coll))
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["models_loaded"] is True


def test_clean_endpoint(client):
    r = client.post("/clean", json={"texts": ["Hello @bob https://x.co 😀 #Depression"]})
    assert r.status_code == 200
    assert r.json()[0]["clean_text"] == "Hello Depression"
    assert r.json()[0]["hashtags"] == ["depression"]


def test_process_store_and_stats(client):
    posts = [
        {"post_id": "1", "source": "twitter", "text": "I feel so alone #Depression"},
        {"post_id": "2", "source": "twitter", "text": "Therapy helps, getting better #Depression"},
        {"post_id": "1", "source": "twitter", "text": "I feel so alone #Depression"},  # doublon
    ]
    r = client.post("/posts/process", json={"posts": posts})
    assert r.status_code == 200
    assert client.get("/stats").json()["total_posts"] == 2  # doublon dédupliqué
    neg = client.get("/posts", params={"sentiment": "negative"}).json()
    assert len(neg) == 1 and neg[0]["post_id"] == "1"
    assert client.get("/posts", params={"theme": "solitude"}).json()[0]["post_id"] == "1"


def test_validation_error(client):
    assert client.post("/clean", json={"texts": []}).status_code == 422
