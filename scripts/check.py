"""
check.py — Vérifie que tous les fichiers attendus sont présents et non vides.
Utilisé par DVC après le stage transform pour valider l'intégrité du pipeline.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

REQUIRED_FILES = [
    "raw/manifest.json",
    "raw/idfm/lines.json",
    "raw/idfm/stops.json",
    "raw/api/weather_paris_2025_q2.json",
    "local/offer_by_hour.csv",
    "local/co2_emissions_by_line.csv",
    "staging/offer.json",
    "staging/daily_validations.json",
    "curated/overview.json",
    "curated/top_stops_by_service.json",
    "curated/service_by_mode.json",
    "curated/weather_ridership.json",
    "curated/anomalies.json",
    "curated/service_predictions.json",
]

errors = []

for rel_path in REQUIRED_FILES:
    full_path = DATA_DIR / rel_path
    if not full_path.exists():
        errors.append(f"Fichier manquant : {rel_path}")
    elif full_path.stat().st_size == 0:
        errors.append(f"Fichier vide : {rel_path}")

if errors:
    for e in errors:
        print(f"ERREUR : {e}", file=sys.stderr)
    sys.exit(1)

# Vérification du contenu de l'overview.
with open(DATA_DIR / "curated" / "overview.json", encoding="utf-8") as f:
    overview = json.load(f)

rows = overview.get("rows", {})
if not rows.get("offer"):
    print("ERREUR : table offer vide.", file=sys.stderr)
    sys.exit(1)
if not rows.get("daily_validations"):
    print("ERREUR : table daily_validations vide.", file=sys.stderr)
    sys.exit(1)

# Vérification ML.
ml = overview.get("ml", {})
anomaly_count = ml.get("anomaly_detection", {}).get("anomalies_found", 0)
model_count = ml.get("service_prediction", {}).get("models_trained", 0)

print("Check OK")
print(f"  Lignes offre          : {rows['offer']}")
print(f"  Validations           : {rows['daily_validations']}")
print(f"  Arrêt le plus desservi: {overview.get('busiest_stop', {}).get('stop_name', 'n/a')}")
print(f"  Anomalies détectées   : {anomaly_count}")
print(f"  Modèles ML entraînés  : {model_count}")
