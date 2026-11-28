"""Nettoyage et normalisation des textes issus des réseaux sociaux.

Deux niveaux de sortie :
- clean_text      : texte débarrassé du "bruit" (URL, mentions, emojis...) mais qui garde
                    la casse et la ponctuation -> utilisé par les modèles NLP (les modèles
                    Transformers sont entraînés sur du texte "naturel").
- normalized_text : version normalisée (minuscules, sans accents, sans ponctuation,
                    lettres répétées réduites) -> utile pour les recherches, statistiques,
                    déduplication ou modèles classiques (TF-IDF...).
"""
from __future__ import annotations

import html
import re
import unicodedata

import emoji

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
RETWEET_RE = re.compile(r"^\s*RT\s+(@\w+\s*)?:?\s*", re.IGNORECASE)
CAMEL_CASE_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")
# Caractères conservés dans clean_text : lettres/chiffres (toutes langues), espaces,
# et ponctuation utile au sens de la phrase.
UNWANTED_CHARS_RE = re.compile(r"[^\w\s.,;:!?'\-]")
REPEATED_CHARS_RE = re.compile(r"(\w)\1{2,}")  # "soooo" -> "soo"
REPEATED_PUNCT_RE = re.compile(r"([.,;:!?])\1+")  # "!!!" -> "!"
MULTI_SPACE_RE = re.compile(r"\s+")


def _split_hashtag(match: re.Match) -> str:
    """#MentalHealthAwareness -> 'Mental Health Awareness'."""
    word = match.group(1).replace("_", " ")
    return CAMEL_CASE_RE.sub(" ", word)


def clean_text(text: str, keep_hashtag_words: bool = True) -> str:
    """Supprime le bruit propre aux réseaux sociaux."""
    if not text:
        return ""
    text = html.unescape(text)                      # &amp; -> &
    text = unicodedata.normalize("NFKC", text)      # unifie les caractères unicode
    text = text.replace("’", "'").replace("‘", "'")
    text = RETWEET_RE.sub("", text)                 # "RT @user:" en début de tweet
    text = URL_RE.sub(" ", text)                    # liens
    text = MENTION_RE.sub(" ", text)                # @mentions
    text = emoji.replace_emoji(text, replace=" ")   # emojis
    if keep_hashtag_words:
        text = HASHTAG_RE.sub(_split_hashtag, text) # garde le mot du hashtag
    else:
        text = HASHTAG_RE.sub(" ", text)
    text = UNWANTED_CHARS_RE.sub(" ", text)         # symboles restants
    text = REPEATED_PUNCT_RE.sub(r"\1", text)
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def normalize_text(text: str) -> str:
    """Normalisation forte d'un texte déjà nettoyé."""
    if not text:
        return ""
    text = text.lower()
    text = _strip_accents(text)
    text = REPEATED_CHARS_RE.sub(r"\1\1", text)
    text = re.sub(r"[^\w\s']", " ", text)           # retire la ponctuation
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)   # apostrophes isolées
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def extract_hashtags(text: str) -> list[str]:
    return sorted({h.lower() for h in HASHTAG_RE.findall(text or "")})


def preprocess(text: str) -> dict:
    cleaned = clean_text(text)
    return {
        "original_text": text,
        "clean_text": cleaned,
        "normalized_text": normalize_text(cleaned),
        "hashtags": extract_hashtags(text),
    }
