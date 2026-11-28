"""Accès MongoDB : stockage des posts analysés."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pymongo import ASCENDING, DESCENDING, MongoClient, UpdateOne
from pymongo.collection import Collection


class PostRepository:
    def __init__(self, collection: Collection, client: Optional[MongoClient] = None):
        self.collection = collection
        self._client = client
        # post_id unique -> pas de doublons si un post est collecté plusieurs fois
        self.collection.create_index([("post_id", ASCENDING)], unique=True)
        self.collection.create_index([("sentiment.label", ASCENDING)])
        self.collection.create_index([("themes.dominant", ASCENDING)])
        self.collection.create_index([("created_at", DESCENDING)])

    @classmethod
    def from_uri(cls, uri: str, db_name: str, collection: str = "analyzed_posts"):
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        return cls(client[db_name][collection], client)

    def ping(self) -> bool:
        try:
            self.collection.database.client.admin.command("ping")
            return True
        except Exception:
            return False

    def upsert_many(self, docs: list[dict]) -> int:
        if not docs:
            return 0
        now = datetime.now(timezone.utc)
        ops = [UpdateOne({"post_id": d["post_id"]},
                         {"$set": {**d, "analyzed_at": now}},
                         upsert=True) for d in docs]
        res = self.collection.bulk_write(ops, ordered=False)
        return res.upserted_count + res.modified_count

    def find(self, sentiment: Optional[str] = None, theme: Optional[str] = None,
             source: Optional[str] = None, limit: int = 50, skip: int = 0) -> list[dict]:
        query: dict = {}
        if sentiment:
            query["sentiment.label"] = sentiment
        if theme:
            query["themes.detected"] = theme
        if source:
            query["source"] = source
        cursor = (self.collection.find(query, {"_id": 0})
                  .sort("created_at", DESCENDING).skip(skip).limit(limit))
        return list(cursor)

    def stats(self) -> dict:
        def group(field: str, unwind: bool = False) -> dict:
            pipeline: list[dict] = []
            if unwind:
                pipeline.append({"$unwind": f"${field}"})
            pipeline += [{"$group": {"_id": f"${field}", "count": {"$sum": 1}}},
                         {"$sort": {"count": -1}}]
            return {str(r["_id"]): r["count"] for r in self.collection.aggregate(pipeline)}

        return {
            "total_posts": self.collection.count_documents({}),
            "by_source": group("source"),
            "by_sentiment": group("sentiment.label"),
            "by_dominant_theme": group("themes.dominant"),
            "by_detected_theme": group("themes.detected", unwind=True),
        }

    def close(self) -> None:
        if self._client:
            self._client.close()
