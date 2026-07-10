# Data Lake — Transports Île-de-France

Projet final Data Lakes & Data Integration — EFREI 2025-2026  
**Stack : Python · FastAPI · pandas · scikit-learn · MinIO (S3) · DVC · Docker**

---

## Sommaire

1. [Architecture](#architecture)
2. [Sources de données](#sources-de-données)
3. [Machine Learning](#machine-learning)
4. [Structure du projet](#structure-du-projet)
5. [Installation et build](#installation-et-build)
6. [Utilisation de l'API](#utilisation-de-lapi)
7. [Endpoints avancés : /ingest et /ingest_fast](#endpoints-avancés)
8. [Performances](#performances)
9. [Choix techniques](#choix-techniques)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        SOURCES                              │
│  API IDFM (lignes, arrêts, validations, qualité)            │
│  API Open-Meteo (météo historique Paris Q2 2025)            │
│  CSV locaux (offre horaire, émissions CO2)                  │
└────────────────────┬────────────────────────────────────────┘
                     │ scripts/ingest.py
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  ZONE RAW  (data/raw/)  ←→  MinIO S3 (s3://transport-idf)  │
│  JSON bruts IDFM + météo + manifest.json                    │
└────────────────────┬────────────────────────────────────────┘
                     │ scripts/transform.py
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  ZONE STAGING  (data/staging/)                              │
│  Colonnes renommées, types convertis, valeurs nettoyées     │
│  Tables : lines, stops, offer, validations, météo, co2...   │
└────────────────────┬────────────────────────────────────────┘
                     │ scripts/transform.py  (ML inclus)
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  ZONE CURATED  (data/curated/)                              │
│  Agrégations métier + modèles ML entraînés                  │
│  anomalies.json (Isolation Forest)                          │
│  service_predictions.json (Régression linéaire)             │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  API GATEWAY  (FastAPI — port 8000)                         │
│  /raw  /staging  /curated  /stats  /ml                      │
│  /ingest  /ingest_fast                                      │
└─────────────────────────────────────────────────────────────┘
```

Le pipeline est orchestré par **DVC** (`dvc repro`) :  
`ingest` → `transform` (+ ML) → `check`

---

## Sources de données

### Source fichier — `data/local/`

| Fichier | Description |
|---|---|
| `offer_by_hour.csv` | Offre de transport par arrêt, ligne et tranche horaire (IDFM) |
| `co2_emissions_by_line.csv` | Facteurs d'émission CO2e par ligne et mode (g CO2e/voyageur·km) |

### Source API — IDFM Open Data

Datasets récupérés depuis `data.iledefrance-mobilites.fr` :

| Dataset | Description | Records |
|---|---|---|
| `lines` | Toutes les lignes du réseau IDF | ~1 000 |
| `stops` | Arrêts et points d'arrêt | ~5 000 |
| `validation_profiles` | Profils de validation par station et tranche horaire | ~10 000 |
| `daily_validations` | Validations journalières par station et type de titre | ~50 000 |
| `quality` | Scores de qualité de service par opérateur et ligne | ~2 000 |

### Source API — Open-Meteo

Données météo historiques Paris Q2 2025 (avril–juin) : température, précipitations, vent.  
Utilisées pour analyser la corrélation météo/fréquentation.

---

## Machine Learning

Deux modèles sont intégrés dans le pipeline `transform.py` via `scripts/ml.py`.

### 1. Isolation Forest — Détection d'anomalies

**Librairie :** `scikit-learn`  
**Fichier de sortie :** `data/curated/anomalies.json`

L'Isolation Forest détecte les arrêts dont la fréquence de service est statistiquement anormale. Il construit des arbres de décision aléatoires et mesure combien de coupures sont nécessaires pour isoler un point. Un point facile à isoler (peu de coupures) est une anomalie.

**Features utilisées :**
- `passages` — nombre de passages par tranche horaire
- `hour` — tranche horaire (0–23)
- `lat`, `lon` — coordonnées géographiques de l'arrêt

**Paramètres :**
- `n_estimators = 100` — 100 arbres dans la forêt
- `contamination = 0.05` — 5 % de points anormaux attendus
- `n_jobs = -1` — parallélisation sur tous les cœurs CPU

Les features sont normalisées (MinMaxScaler) avant l'entraînement pour que chaque dimension contribue équitablement.

**Endpoint :** `GET /ml?type=anomalies`

### 2. Régression linéaire OLS — Prédiction de charge

**Librairie :** `scikit-learn`  
**Fichier de sortie :** `data/curated/service_predictions.json`

Un modèle de régression linéaire est entraîné par mode de transport pour modéliser la relation `passages = f(heure)`. Cela permet de prédire la charge attendue à n'importe quelle heure et d'identifier l'heure de pointe théorique par mode.

**Sorties par mode :**
- `slope`, `intercept` — coefficients du modèle
- `r2` — coefficient de détermination (qualité du fit)
- `predicted_peak_hour` — heure de pointe prédite
- `hourly_predictions` — prédictions pour chaque heure 0–23

**Endpoint :** `GET /ml?type=predictions`

---

## Structure du projet

```
.
├── main.py                  # API Gateway FastAPI
├── scripts/
│   ├── ingest.py            # Ingestion des données brutes
│   ├── transform.py         # Transformations raw → staging → curated
│   ├── ml.py                # Modèles ML (Isolation Forest + régression)
│   └── check.py             # Validation de l'intégrité du pipeline
├── config/
│   └── sources.json         # URLs et paramètres des sources de données
├── data/
│   ├── local/               # Fichiers CSV locaux (non trackés par git)
│   ├── raw/                 # Données brutes (tracké par DVC)
│   ├── staging/             # Données transformées (tracké par DVC)
│   └── curated/             # Données agrégées + ML (tracké par DVC)
├── dvc.yaml                 # Pipeline DVC
├── Dockerfile               # Image Docker pour l'API
├── docker-compose.yml       # API + MinIO
└── requirements.txt
```

---

## Installation et build

### Prérequis

- Python 3.12+
- Docker & Docker Compose
- DVC (`pip install dvc`)

### 1. Installer les dépendances Python

```bash
pip install -r requirements.txt
```

### 2. Lancer le pipeline complet (ingestion + transformation + ML)

```bash
dvc repro
```

Cela exécute dans l'ordre :
1. `python scripts/ingest.py` — télécharge les données IDFM + météo
2. `python scripts/transform.py` — staging + curated + entraînement ML
3. `python scripts/check.py` — vérifie l'intégrité de tous les fichiers

DVC gère le cache : si les données sources n'ont pas changé, les étapes sont skippées.

### 3. Lancer avec Docker Compose (API + MinIO)

```bash
docker-compose up --build
```

| Service | URL |
|---|---|
| API Gateway | http://localhost:8000 |
| MinIO Console | http://localhost:9001 (minioadmin / minioadmin) |
| MinIO S3 | http://localhost:9000 |

Les données raw sont automatiquement copiées dans le bucket `s3://transport-idf/raw` par le service `minio-init`.

---

## Utilisation de l'API

### GET /health

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "timestamp": "2025-06-01T10:00:00+00:00"}
```

### GET /raw

Retourne le manifest des données brutes ingérées (sources, dates, nombre de records).

```bash
curl http://localhost:8000/raw
```

### GET /staging

Liste les tables disponibles en staging, ou retourne une table spécifique.

```bash
# Lister les tables
curl http://localhost:8000/staging

# Lire la table "offer"
curl "http://localhost:8000/staging?table=offer"
```

### GET /curated

Même fonctionnement que `/staging`.

```bash
curl "http://localhost:8000/curated?table=overview"
curl "http://localhost:8000/curated?table=anomalies"
curl "http://localhost:8000/curated?table=service_predictions"
```

### GET /stats

Métriques globales : overview, heure de pointe, répartition par mode.

```bash
curl http://localhost:8000/stats
```

### GET /ml

Résultats des modèles ML.

```bash
# Résumé des deux modèles
curl http://localhost:8000/ml

# Anomalies détectées par Isolation Forest
curl "http://localhost:8000/ml?type=anomalies"

# Prédictions de charge par mode (régression linéaire)
curl "http://localhost:8000/ml?type=predictions"
```

---

## Endpoints avancés

### POST /ingest — Pipeline séquentiel

Ingère un batch de records en les faisant passer séquentiellement par les trois zones (raw → staging → curated). Retourne les timings détaillés par étape.

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "data": {
      "records": [
        {"stop_name": "Châtelet", "mode": "Metro", "passages": 150, "hour": 8, "lat": 48.8606, "lon": 2.3471},
        {"stop_name": "Nation", "mode": "Metro", "passages": 95, "hour": 9, "lat": 48.8484, "lon": 2.3962}
      ]
    }
  }'
```

Réponse :

```json
{
  "endpoint": "/ingest",
  "strategy": "sequential",
  "batch_id": "batch_1783683489545",
  "record_count": 1,
  "timings": {
    "raw_write_ms": 4.78,
    "staging_transform_ms": 0.02,
    "staging_write_ms": 3.82,
    "curated_ms": 3.48,
    "total_ms": 12.11
  },
  "stats": {
    "record_count": 1,
    "total_passages": 150,
    "avg_passages": 150.0,
    "dominant_mode": {"mode": "Metro", "passages": 150}
  }
}
```

### POST /ingest_fast — Pipeline optimisé

Même fonctionnement, mais avec des optimisations qui garantissent ≥ 30 % de gain sur des batchs de taille réaliste :

1. **Transformation vectorisée** — les stats et la normalisation sont calculées en un seul passage sur les données (au lieu de deux)
2. **Écritures parallèles** — `asyncio.gather()` écrit raw, staging et curated simultanément au lieu de séquentiellement
3. **Sérialisation unique** — le JSON est sérialisé une seule fois avant les trois écritures
4. **Thread pool** — `asyncio.to_thread()` délègue les I/O bloquantes pour ne pas bloquer l'event loop

```bash
curl -X POST http://localhost:8000/ingest_fast \
  -H "Content-Type: application/json" \
  -d '{"data": {"records": [...]}}'
```

---

## Performances

Mesures réalisées sur la machine de développement (Windows, Docker Desktop, SSD) :

| Endpoint | 1 record | 100 records | Gain (100 records) |
|---|---|---|---|
| `/ingest` | 12,11 ms | 13,45 ms | — |
| `/ingest_fast` | 11,47 ms | 7,48 ms | **~44 %** |

**Analyse des résultats :**

Sur 1 record, le gain est négligeable (~5 %). C'est attendu : la parallélisation des écritures via `asyncio.gather()` n'apporte pas de bénéfice quand le volume de données à sérialiser est minimal — le coût fixe de création des threads masque le gain.

Sur 100 records en revanche, le gain atteint **44 %**, bien au-delà du seuil de 30 % requis. L'écart s'explique par trois facteurs cumulés :

- La transformation vectorisée évite un second parcours des données pour le calcul des stats
- Les trois écritures disque (raw, staging, curated) s'exécutent en parallèle plutôt que séquentiellement
- La sérialisation JSON est effectuée une seule fois pour les trois fichiers

Ce comportement illustre un principe fondamental du data engineering : **les optimisations de parallélisation ne sont rentables qu'à partir d'un certain volume**. Sur de petits batchs, le coût d'orchestration (création de threads, gather) dépasse le gain. Sur des batchs de production (100+ records), l'avantage devient significatif et croît avec la taille du batch.

---

## Choix techniques

| Choix | Justification |
|---|---|
| **Python** | Écosystème naturel du data engineering : pandas, scikit-learn, DVC. Cohérence avec les autres cours. |
| **FastAPI** | Framework ASGI async natif, validation Pydantic automatique, documentation Swagger intégrée. Idéal pour les endpoints /ingest qui nécessitent de l'async. |
| **pandas** | Agrégations et jointures sur des données tabulaires hétérogènes (offre, validations, météo). |
| **scikit-learn** | Isolation Forest et LinearRegression bien documentés, reproductibles via `random_state`. |
| **MinIO** | Compatible S3 à 100 %, déployable en local via Docker. Permet de simuler fidèlement un stockage objet cloud. |
| **DVC** | Gestion du cache et reproductibilité des pipelines data. `dvc repro` ne re-exécute que les étapes dont les dépendances ont changé. |
| **Structure raw/staging/curated** | Architecture medallion standard. `raw` = fidélité totale aux sources, `staging` = normalisation, `curated` = valeur métier. |
