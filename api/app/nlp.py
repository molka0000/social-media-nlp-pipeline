"""Analyse NLP avec Hugging Face Transformers.

1. Sentiment : modèle RoBERTa entraîné sur ~124M de tweets puis affiné en
   sentiment (cardiffnlp/twitter-roberta-base-sentiment-latest) ->
   negative / neutral / positive. Choisi car adapté au langage des réseaux sociaux.
2. Thèmes : classification "zero-shot" (facebook/bart-large-mnli). Pas besoin de
   données annotées : on donne une liste de thèmes candidats et le modèle NLI
   estime pour chacun la probabilité que "This text is about <thème>" soit vrai.
   En mode multi_label, un post peut appartenir à plusieurs thèmes.
"""
from __future__ import annotations

import logging
from typing import Protocol

logger = logging.getLogger(__name__)

LABEL_MAP = {
    "negative": "negative", "neutral": "neutral", "positive": "positive",
    "label_0": "negative", "label_1": "neutral", "label_2": "positive",
}


class Analyzer(Protocol):
    def analyze(self, texts: list[str]) -> list[dict]: ...
    @property
    def ready(self) -> bool: ...


class HuggingFaceAnalyzer:
    def __init__(self, sentiment_model: str, theme_model: str, themes: dict[str, str],
                 theme_threshold: float = 0.5, batch_size: int = 8):
        self.sentiment_model_name = sentiment_model
        self.theme_model_name = theme_model
        self.themes = themes
        self.theme_threshold = theme_threshold
        self.batch_size = batch_size
        # description (anglais) -> clé du thème
        self._desc_to_key = {desc: key for key, desc in themes.items()}
        self._sentiment = None
        self._zero_shot = None

    @property
    def ready(self) -> bool:
        return self._sentiment is not None and self._zero_shot is not None

    def load(self) -> None:
        from transformers import pipeline  # import tardif : chargement lourd

        logger.info("Chargement du modèle de sentiment : %s", self.sentiment_model_name)
        self._sentiment = pipeline("text-classification", model=self.sentiment_model_name,
                                   tokenizer=self.sentiment_model_name, device=-1)
        logger.info("Chargement du modèle zero-shot : %s", self.theme_model_name)
        self._zero_shot = pipeline("zero-shot-classification", model=self.theme_model_name,
                                   device=-1)
        logger.info("Modèles chargés")

    def _sentiments(self, texts: list[str]) -> list[dict]:
        outputs = self._sentiment(texts, truncation=True, max_length=512,
                                  batch_size=self.batch_size)
        return [{"label": LABEL_MAP.get(o["label"].lower(), o["label"].lower()),
                 "score": round(float(o["score"]), 4)} for o in outputs]

    def _themes(self, texts: list[str]) -> list[dict]:
        outputs = self._zero_shot(
            texts,
            candidate_labels=list(self.themes.values()),
            hypothesis_template="This text is about {}.",
            multi_label=True,
            batch_size=self.batch_size,
        )
        if isinstance(outputs, dict):
            outputs = [outputs]
        results = []
        for out in outputs:
            scores = {self._desc_to_key[lbl]: round(float(s), 4)
                      for lbl, s in zip(out["labels"], out["scores"])}
            detected = [k for k, s in sorted(scores.items(), key=lambda x: -x[1])
                        if s >= self.theme_threshold]
            dominant = max(scores, key=scores.get) if scores else None
            results.append({"dominant": dominant, "detected": detected, "scores": scores})
        return results

    def analyze(self, texts: list[str]) -> list[dict]:
        if not self.ready:
            raise RuntimeError("Les modèles NLP ne sont pas chargés")
        results: list[dict] = [
            {"sentiment": {"label": "neutral", "score": 0.0},
             "themes": {"dominant": None, "detected": [], "scores": {}}}
            for _ in texts
        ]
        # Les textes vides (ex : post composé uniquement d'emojis/liens) ne sont pas analysés
        idx = [i for i, t in enumerate(texts) if t and t.strip()]
        if not idx:
            return results
        non_empty = [texts[i] for i in idx]
        for i, sent, theme in zip(idx, self._sentiments(non_empty), self._themes(non_empty)):
            results[i] = {"sentiment": sent, "themes": theme}
        return results
