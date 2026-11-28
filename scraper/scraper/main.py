"""Script de collecte : récupère les posts, stocke le brut dans MongoDB,
puis les envoie à l'API pour nettoyage + analyse NLP + stockage des résultats.

Flux : sources (Twitter / Facebook / sample) -> raw_posts (MongoDB)
       -> POST /posts/process (API) -> analyzed_posts (MongoDB)
"""
from __future__ import annotations

import logging
import os
import time

import requests
from pymongo import MongoClient, UpdateOne

from .sources import build_sources

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
logger = logging.getLogger("scraper")

API_URL = os.getenv("API_URL", "http://localhost:8000")
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "depression_analysis")
QUERY = os.getenv("SCRAPE_QUERY", "#Depression")
LIMIT = int(os.getenv("SCRAPE_LIMIT", "100"))
SOURCES = os.getenv("SCRAPER_SOURCES", "twitter,facebook,sample").split(",")
BATCH_SIZE = int(os.getenv("API_BATCH_SIZE", "16"))
INTERVAL = int(os.getenv("SCRAPE_INTERVAL_SECONDS", "0"))  # 0 = une seule exécution


def wait_for_api(timeout: int = 900) -> None:
    """Attend que l'API ait chargé les modèles (premier démarrage = téléchargement)."""
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = requests.get(f"{API_URL}/health", timeout=5)
            if r.ok and r.json().get("models_loaded"):
                logger.info("API prête")
                return
        except requests.RequestException:
            pass
        logger.info("En attente de l'API...")
        time.sleep(10)
    raise RuntimeError("API indisponible")


def collect_all() -> list[dict]:
    posts: dict[str, dict] = {}
    for source in build_sources(SOURCES):
        try:
            collected = source.collect(QUERY, LIMIT)
            logger.info("%s : %d posts collectés", source.__class__.__name__, len(collected))
            for p in collected:
                posts[p["post_id"]] = p  # déduplication
        except Exception as exc:  # une source en échec ne bloque pas les autres
            logger.error("Échec de la source %s : %s", source.__class__.__name__, exc)
    return list(posts.values())


def save_raw(posts: list[dict]) -> None:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    coll = client[MONGO_DB]["raw_posts"]
    coll.create_index("post_id", unique=True)
    if posts:
        coll.bulk_write([UpdateOne({"post_id": p["post_id"]}, {"$set": p}, upsert=True)
                         for p in posts], ordered=False)
    client.close()


def send_to_api(posts: list[dict]) -> int:
    stored = 0
    for i in range(0, len(posts), BATCH_SIZE):
        batch = posts[i:i + BATCH_SIZE]
        for attempt in range(1, 4):  # 3 tentatives
            try:
                r = requests.post(f"{API_URL}/posts/process", json={"posts": batch}, timeout=600)
                r.raise_for_status()
                stored += r.json()["stored"]
                logger.info("Lot %d : %d posts analysés", i // BATCH_SIZE + 1, len(batch))
                break
            except requests.RequestException as exc:
                logger.warning("Lot %d, tentative %d échouée : %s", i // BATCH_SIZE + 1, attempt, exc)
                time.sleep(5 * attempt)
    return stored


def run_once() -> None:
    posts = collect_all()
    logger.info("Total : %d posts uniques", len(posts))
    if not posts:
        return
    save_raw(posts)
    stored = send_to_api(posts)
    logger.info("Pipeline terminé : %d posts analysés et enregistrés", stored)


def main() -> None:
    wait_for_api()
    while True:
        run_once()
        if INTERVAL <= 0:
            break
        logger.info("Prochaine collecte dans %d s", INTERVAL)
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
