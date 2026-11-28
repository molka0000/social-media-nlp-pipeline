"""Configuration de l'API, lue depuis les variables d'environnement."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

# Thèmes détectés par classification "zero-shot" : clé technique -> description
# en anglais (le modèle NLI est entraîné en anglais, les descriptions servent
# d'hypothèses : "This text is about {description}.").
DEFAULT_THEMES: dict[str, str] = {
    "solitude": "loneliness and social isolation",
    "soutien_psychologique": "seeking or offering emotional support, therapy or help",
    "symptomes": "depression symptoms such as sadness, fatigue, insomnia or loss of interest",
    "anxiete": "anxiety, panic and stress",
    "traitement_medical": "medication, doctors and medical treatment",
    "travail_etudes": "pressure from work, school or studies",
    "relations_famille": "family, friendship or relationship problems",
    "pensees_suicidaires": "suicidal thoughts or self-harm",
    "espoir_retablissement": "hope, recovery and feeling better",
    "sensibilisation": "mental health awareness and fighting stigma",
}


@dataclass
class Settings:
    mongo_uri: str = field(default_factory=lambda: os.getenv("MONGO_URI", "mongodb://localhost:27017"))
    mongo_db: str = field(default_factory=lambda: os.getenv("MONGO_DB", "depression_analysis"))
    sentiment_model: str = field(default_factory=lambda: os.getenv(
        "SENTIMENT_MODEL", "cardiffnlp/twitter-roberta-base-sentiment-latest"))
    theme_model: str = field(default_factory=lambda: os.getenv(
        "THEME_MODEL", "facebook/bart-large-mnli"))
    theme_threshold: float = field(default_factory=lambda: float(os.getenv("THEME_THRESHOLD", "0.5")))
    batch_size: int = field(default_factory=lambda: int(os.getenv("NLP_BATCH_SIZE", "8")))
    themes: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_THEMES))


def get_settings() -> Settings:
    return Settings()
