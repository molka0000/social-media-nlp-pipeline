"""API FastAPI : nettoyage, analyse NLP et stockage des posts.

Endpoints :
  GET  /health          état de l'API, des modèles et de MongoDB
  POST /clean           nettoyage + normalisation de textes
  POST /analyze         nettoyage + sentiment + thèmes (sans stockage)
  POST /posts/process   pipeline complet sur des posts collectés + stockage MongoDB
  GET  /posts           consultation des résultats (filtres sentiment / thème / source)
  GET  /stats           statistiques agrégées (répartition des sentiments, thèmes...)
Documentation interactive : /docs (Swagger)
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query, Request

from .cleaning import preprocess
from .config import get_settings
from .schemas import AnalyzedText, CleanedText, PostsIn, ProcessResult, TextsIn

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
logger = logging.getLogger("api")


def create_app(analyzer=None, repository=None) -> FastAPI:
    """Fabrique d'application : permet d'injecter des dépendances (tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = get_settings()
        if repository is None:
            from .db import PostRepository
            app.state.repo = PostRepository.from_uri(settings.mongo_uri, settings.mongo_db)
        else:
            app.state.repo = repository
        if analyzer is None:
            from .nlp import HuggingFaceAnalyzer
            hf = HuggingFaceAnalyzer(settings.sentiment_model, settings.theme_model,
                                     settings.themes, settings.theme_threshold,
                                     settings.batch_size)
            hf.load()
            app.state.analyzer = hf
        else:
            app.state.analyzer = analyzer
        yield
        if repository is None:
            app.state.repo.close()

    app = FastAPI(title="Depression Posts NLP API",
                  description="Nettoyage, analyse de sentiments et détection de thèmes "
                              "de posts #Depression",
                  version="1.0.0", lifespan=lifespan)

    def _analyze(texts: list[str]) -> list[dict]:
        pre = [preprocess(t) for t in texts]
        nlp = app.state.analyzer.analyze([p["clean_text"] for p in pre])
        return [{**p, **n} for p, n in zip(pre, nlp)]

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok",
                "models_loaded": bool(request.app.state.analyzer.ready),
                "mongo_connected": request.app.state.repo.ping()}

    @app.post("/clean", response_model=list[CleanedText])
    def clean(body: TextsIn):
        return [preprocess(t) for t in body.texts]

    @app.post("/analyze", response_model=list[AnalyzedText])
    def analyze(body: TextsIn):
        return _analyze(body.texts)

    @app.post("/posts/process", response_model=ProcessResult)
    def process_posts(body: PostsIn, request: Request):
        posts = [p.model_dump() for p in body.posts]
        analyzed = _analyze([p["text"] for p in posts])
        docs = []
        for post, res in zip(posts, analyzed):
            post.pop("text")  # le texte original est conservé dans original_text
            docs.append({**post, **res})
        try:
            stored = request.app.state.repo.upsert_many(docs)
        except Exception as exc:  # MongoDB indisponible
            logger.exception("Erreur MongoDB")
            raise HTTPException(status_code=503, detail=f"Stockage impossible : {exc}")
        logger.info("%d posts traités, %d écrits en base", len(docs), stored)
        return {"received": len(posts), "stored": stored,
                "posts": [{k: v for k, v in d.items() if k != "_id"} for d in docs]}

    @app.get("/posts")
    def list_posts(request: Request,
                   sentiment: Optional[str] = Query(None, pattern="^(positive|negative|neutral)$"),
                   theme: Optional[str] = None, source: Optional[str] = None,
                   limit: int = Query(50, ge=1, le=500), skip: int = Query(0, ge=0)):
        return request.app.state.repo.find(sentiment, theme, source, limit, skip)

    @app.get("/stats")
    def stats(request: Request):
        return request.app.state.repo.stats()

    return app


app = create_app()
