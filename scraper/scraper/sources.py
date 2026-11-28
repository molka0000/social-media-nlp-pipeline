"""Sources de collecte des posts #Depression.

Chaque source implémente collect(query, limit) -> list[dict] au format commun :
  post_id, source, text, created_at (ISO), author_hash, lang, url, likes, shares, query

Contraintes réelles (à connaître pour l'entretien) :
- Twitter/X : l'API officielle v2 (recherche récente) demande un Bearer Token et un
  abonnement payant (Basic ou plus). Le scraping "sans API" est bloqué par X
  (connexion obligatoire, anti-bot) et contraire à ses conditions d'utilisation.
  -> TwitterAPISource (officielle, recommandée) + TwikitSource (librairie non
     officielle qui utilise un compte X, utile pour une démo, instable).
- Facebook : la recherche par hashtag a été retirée de la Graph API (2018).
  On ne peut lire que les posts des Pages que l'on administre (ou publiques avec la
  permission "Page Public Content Access", soumise à validation de Meta).
  -> FacebookPageSource : filtre #depression dans les posts de Pages données.
- FileSource : jeu de données d'exemple (posts fictifs) pour tester tout le pipeline
  sans clés d'API.

Confidentialité : l'identifiant de l'auteur n'est jamais stocké en clair, il est
remplacé par un hash salé (pseudonymisation, RGPD), le sujet étant sensible
(santé mentale).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

HASH_SALT = os.getenv("AUTHOR_HASH_SALT", "change-me")


def hash_author(author_id) -> str | None:
    if author_id in (None, ""):
        return None
    return hashlib.sha256(f"{HASH_SALT}:{author_id}".encode()).hexdigest()[:16]


def _iso(dt) -> str | None:
    if dt is None:
        return None
    if isinstance(dt, str):
        return dt
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


class TwitterAPISource:
    """API officielle X/Twitter v2 (endpoint recent search, 7 derniers jours)."""
    name = "twitter"

    def __init__(self, bearer_token: str):
        if not bearer_token:
            raise ValueError("TWITTER_BEARER_TOKEN manquant")
        import tweepy
        self.client = tweepy.Client(bearer_token=bearer_token, wait_on_rate_limit=True)

    def collect(self, query: str, limit: int) -> list[dict]:
        import tweepy
        # Exclut les retweets (doublons) ; la langue est configurable
        lang = os.getenv("TWITTER_LANG", "en")
        full_query = f"{query} -is:retweet" + (f" lang:{lang}" if lang else "")
        posts: list[dict] = []
        paginator = tweepy.Paginator(
            self.client.search_recent_tweets, query=full_query,
            tweet_fields=["created_at", "lang", "public_metrics", "author_id"],
            max_results=min(max(limit, 10), 100),
        )
        for tweet in paginator.flatten(limit=limit):
            m = tweet.public_metrics or {}
            posts.append({
                "post_id": f"tw_{tweet.id}", "source": self.name, "text": tweet.text,
                "created_at": _iso(tweet.created_at), "author_hash": hash_author(tweet.author_id),
                "lang": tweet.lang, "url": f"https://x.com/i/web/status/{tweet.id}",
                "likes": m.get("like_count"), "shares": m.get("retweet_count"), "query": query,
            })
        return posts


class TwikitSource:
    """Librairie non officielle twikit (se connecte avec un compte X).
    À utiliser uniquement pour une démo : fragile et contraire aux CGU de X."""
    name = "twitter"

    def __init__(self, username: str, email: str, password: str,
                 cookies_file: str = "/app/data/twikit_cookies.json"):
        if not (username and password):
            raise ValueError("Identifiants X manquants (X_USERNAME / X_PASSWORD)")
        self.username, self.email, self.password = username, email, password
        self.cookies_file = cookies_file

    async def _collect(self, query: str, limit: int) -> list[dict]:
        from twikit import Client
        client = Client("en-US")
        await client.login(auth_info_1=self.username, auth_info_2=self.email,
                           password=self.password, cookies_file=self.cookies_file)
        posts: list[dict] = []
        tweets = await client.search_tweet(query, "Latest", count=20)
        while tweets and len(posts) < limit:
            for t in tweets:
                if len(posts) >= limit:
                    break
                posts.append({
                    "post_id": f"tw_{t.id}", "source": self.name, "text": t.full_text or t.text,
                    "created_at": _iso(getattr(t, "created_at_datetime", None)),
                    "author_hash": hash_author(t.user.id if t.user else None),
                    "lang": t.lang, "url": f"https://x.com/i/web/status/{t.id}",
                    "likes": t.favorite_count, "shares": t.retweet_count, "query": query,
                })
            tweets = await tweets.next()
        return posts

    def collect(self, query: str, limit: int) -> list[dict]:
        return asyncio.run(self._collect(query, limit))


class FacebookPageSource:
    """Graph API Meta : lit les posts de Pages et garde ceux qui contiennent le hashtag."""
    name = "facebook"
    GRAPH_URL = "https://graph.facebook.com/v19.0"

    def __init__(self, access_token: str, page_ids: list[str]):
        if not access_token or not page_ids:
            raise ValueError("FACEBOOK_ACCESS_TOKEN ou FACEBOOK_PAGE_IDS manquant")
        self.token, self.page_ids = access_token, page_ids

    def collect(self, query: str, limit: int) -> list[dict]:
        tag = query.lstrip("#").lower()
        pattern = re.compile(rf"#{re.escape(tag)}\b", re.IGNORECASE)
        posts: list[dict] = []
        for page_id in self.page_ids:
            url = f"{self.GRAPH_URL}/{page_id}/posts"
            params = {"fields": "id,message,created_time,permalink_url,from",
                      "limit": 100, "access_token": self.token}
            while url and len(posts) < limit:
                r = requests.get(url, params=params, timeout=30)
                r.raise_for_status()
                payload = r.json()
                for p in payload.get("data", []):
                    msg = p.get("message") or ""
                    if pattern.search(msg):
                        posts.append({
                            "post_id": f"fb_{p['id']}", "source": self.name, "text": msg,
                            "created_at": p.get("created_time"),
                            "author_hash": hash_author((p.get("from") or {}).get("id") or page_id),
                            "lang": None, "url": p.get("permalink_url"),
                            "likes": None, "shares": None, "query": query,
                        })
                url = payload.get("paging", {}).get("next")
                params = None  # l'URL "next" contient déjà les paramètres
        return posts[:limit]


class FileSource:
    """Jeu de données local (JSON) : posts fictifs pour démonstration / tests."""
    name = "sample"

    def __init__(self, path: str):
        self.path = Path(path)
        if not self.path.exists():
            raise ValueError(f"Fichier introuvable : {path}")

    def collect(self, query: str, limit: int) -> list[dict]:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        tag = query.lstrip("#").lower()
        now = datetime.now(timezone.utc).isoformat()
        posts = []
        for item in data:
            if tag not in item["text"].lower():
                continue
            posts.append({
                "post_id": f"sample_{item['id']}",
                "source": f"sample_{item.get('source', 'post')}",
                "text": item["text"], "created_at": item.get("created_at", now),
                "author_hash": hash_author(item.get("author")), "lang": item.get("lang", "en"),
                "url": None, "likes": item.get("likes"), "shares": item.get("shares"),
                "query": query,
            })
        return posts[:limit]


def build_sources(names: list[str]) -> list:
    """Instancie les sources demandées ; une source mal configurée est ignorée (log)."""
    factories = {
        "twitter": lambda: TwitterAPISource(os.getenv("TWITTER_BEARER_TOKEN", "")),
        "twikit": lambda: TwikitSource(os.getenv("X_USERNAME", ""), os.getenv("X_EMAIL", ""),
                                       os.getenv("X_PASSWORD", "")),
        "facebook": lambda: FacebookPageSource(
            os.getenv("FACEBOOK_ACCESS_TOKEN", ""),
            [p.strip() for p in os.getenv("FACEBOOK_PAGE_IDS", "").split(",") if p.strip()]),
        "sample": lambda: FileSource(os.getenv("SAMPLE_FILE", "/app/data/sample_posts.json")),
    }
    sources = []
    for name in names:
        name = name.strip().lower()
        if name not in factories:
            logger.warning("Source inconnue : %s", name)
            continue
        try:
            sources.append(factories[name]())
            logger.info("Source activée : %s", name)
        except Exception as exc:
            logger.warning("Source %s désactivée : %s", name, exc)
    return sources
