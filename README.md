# Pipeline d'analyse des posts #Depression

Collecte de posts (Twitter/X, Facebook), nettoyage, analyse NLP (sentiment + thèmes)
avec Hugging Face, et stockage dans MongoDB. Le tout est conteneurisé avec Docker.

## Architecture

```
 ┌────────────┐   posts bruts   ┌──────────────┐
 │  scraper   │───────────────► │   MongoDB    │  raw_posts
 │ (Python)   │                 │              │
 └─────┬──────┘                 │              │
       │ POST /posts/process    │              │
       ▼                        │              │
 ┌────────────────────────┐     │              │
 │ API FastAPI            │────►│              │  analyzed_posts
 │ 1. nettoyage           │     └──────────────┘
 │ 2. normalisation       │            ▲
 │ 3. sentiment (HF)      │            │ visualisation
 │ 4. thèmes (HF)         │     ┌──────────────┐
 └────────────────────────┘     │ mongo-express│ :8081
                                └──────────────┘
```

| Service        | Rôle                                                         | Port  |
|----------------|--------------------------------------------------------------|-------|
| `scraper`      | Collecte les posts #Depression, stocke le brut, appelle l'API | -     |
| `api`          | FastAPI : nettoyage, normalisation, NLP, stockage            | 8000  |
| `mongo`        | Base MongoDB                                                 | 27017 |
| `mongo-express`| Interface web pour consulter la base                         | 8081  |

## Structure

```
api/
  app/cleaning.py   nettoyage (URL, @mentions, emojis, hashtags...) + normalisation
  app/nlp.py        sentiment (RoBERTa Twitter) + thèmes (zero-shot BART-MNLI)
  app/db.py         accès MongoDB (upsert, filtres, statistiques)
  app/main.py       endpoints FastAPI
  tests/            tests unitaires (pytest)
scraper/
  scraper/sources.py  sources : API X v2, twikit, Facebook Graph API, fichier d'exemple
  scraper/main.py     orchestration : collecte -> MongoDB -> API
  data/sample_posts.json  30 posts FICTIFS pour la démo (aucune donnée réelle)
docker-compose.yml
.env.example
```

## Lancement

```bash
cp .env.example .env        # puis renseigner les tokens si disponibles
docker compose up --build
```

Au premier démarrage, l'API télécharge les modèles Hugging Face (~2 Go, mis en cache
dans le volume `hf_models`). Le scraper attend que l'API soit prête, collecte les posts,
puis les envoie à l'analyse.

- Swagger de l'API : http://localhost:8000/docs
- Résultats : http://localhost:8000/posts?sentiment=negative , http://localhost:8000/stats
- Base de données : http://localhost:8081 (mongo-express)

Relancer uniquement une collecte : `docker compose run --rm scraper`

### Sans clés d'API
Avec `SCRAPER_SOURCES=sample`, le pipeline tourne sur le jeu de posts fictifs, ce qui permet
de démontrer l'ensemble de la chaîne (nettoyage, NLP, stockage).

## Endpoints de l'API

| Méthode | Route            | Description                                              |
|---------|------------------|----------------------------------------------------------|
| GET     | `/health`        | État de l'API, des modèles et de MongoDB                 |
| POST    | `/clean`         | Nettoyage + normalisation d'une liste de textes          |
| POST    | `/analyze`       | Nettoyage + sentiment + thèmes (sans stockage)           |
| POST    | `/posts/process` | Pipeline complet sur des posts + enregistrement MongoDB  |
| GET     | `/posts`         | Résultats filtrables : `sentiment`, `theme`, `source`    |
| GET     | `/stats`         | Répartition par source, sentiment et thème               |

Exemple :
```bash
curl -X POST http://localhost:8000/analyze -H "Content-Type: application/json" \
  -d '{"texts": ["I feel so alone lately 😔 #Depression https://t.co/x @friend"]}'
```

## Choix techniques

- **Nettoyage en deux niveaux** : `clean_text` (sans bruit, casse et ponctuation conservées)
  est envoyé aux modèles Transformers, qui fonctionnent mieux sur du texte naturel ;
  `normalized_text` (minuscules, sans accents ni ponctuation) sert aux recherches et
  statistiques. Les hashtags sont gardés comme mots (`#MentalHealth` -> `Mental Health`)
  car ils portent du sens.
- **Sentiment** : `cardiffnlp/twitter-roberta-base-sentiment-latest`, entraîné sur des
  tweets -> adapté au langage des réseaux sociaux, sortie positive / neutral / negative.
- **Thèmes** : classification zero-shot `facebook/bart-large-mnli` en multi-label : pas
  besoin de données annotées, les thèmes sont configurables dans `api/app/config.py`.
  Seuil de détection : 0,5 (variable `THEME_THRESHOLD`).
- **MongoDB** : documents JSON flexibles, index unique sur `post_id` (pas de doublons,
  collecte relançable), index sur sentiment / thème / date pour les requêtes.
- **Données sensibles** : l'identifiant de l'auteur est remplacé par un hash salé
  (pseudonymisation), le texte n'est utilisé qu'à des fins d'analyse agrégée.

## Limites de la collecte

- **X/Twitter** : l'API v2 de recherche nécessite un abonnement payant ; le scraping sans
  API est bloqué (connexion obligatoire) et interdit par les CGU. `twikit` (compte X) est
  fourni pour la démo mais reste instable.
- **Facebook** : la recherche par hashtag n'existe plus dans la Graph API ; seuls les posts
  de Pages autorisées sont accessibles.

## Améliorations possibles

- Planification (Airflow / cron) et file de messages (RabbitMQ / Kafka) entre scraper et API
- Traitement asynchrone de l'analyse (Celery) et GPU pour de gros volumes
- Modèle multilingue (`cardiffnlp/twitter-xlm-roberta-base-sentiment`) pour le français/arabe
- Fine-tuning des thèmes sur des données annotées, ou topic modeling (BERTopic)
- Dashboard (Streamlit / Power BI) et alertes sur les posts à risque
- CI/CD (tests + build des images), authentification sur l'API

## Tests

```bash
cd api
pip install -r requirements-dev.txt
pytest -q
```
