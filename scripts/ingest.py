"""
ingest.py — Ingestion des données brutes depuis l'API IDFM et Open-Meteo.

Deux sources :
  1. API IDFM (paginée) : lignes, arrêts, validations, qualité de service
  2. API Open-Meteo : météo historique Paris Q2 2025

Les données sont stockées dans data/raw/ (JSON + CSV),
puis mirrorées dans MinIO (S3) par docker-compose.
"""

import csv
import json
import os
import ssl
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# Chemins
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
IDFM_DIR = RAW_DIR / "idfm"
API_DIR = RAW_DIR / "api"
CONFIG_PATH = ROOT / "config" / "sources.json"

# Helpers

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def write_csv(path: Path, rows: list[dict]) -> None:
    """Écrit une liste de dicts en CSV avec séparateur point-virgule."""
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    ensure_dir(path.parent)
    # On aplatit les valeurs dict/list imbriquées en chaînes.
    flat_rows = []
    for row in rows:
        flat_rows.append({
            k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
            for k, v in row.items()
        })
    fieldnames = list(flat_rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flat_rows)


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


# Désactive la vérification TLS sur certains postes école/proxy (comme le JS original).
def make_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


SSL_CTX = make_ssl_context()


def fetch_json(url: str) -> object:
    """Télécharge et parse du JSON depuis une URL."""
    req = urllib.request.Request(url, headers={"User-Agent": "student-data-lake-project"})
    with urllib.request.urlopen(req, context=SSL_CTX, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


# Ingestion IDFM 
def download_idfm_dataset(config: dict, dataset: dict) -> dict:
    """
    Télécharge un dataset paginé depuis l'API IDFM.
    Gère la pagination automatiquement (page_size=100).
    """
    rows = []
    page_size = 100
    offset = 0
    total = float("inf")
    base_url = config["idfm_base_url"]
    max_records = dataset["max_records"]

    while len(rows) < max_records and offset < total:
        limit = min(page_size, max_records - len(rows))
        url = f"{base_url}/{dataset['id']}/records?limit={limit}&offset={offset}"
        page = fetch_json(url)

        total = page.get("total_count", total)
        results = page.get("results", [])
        rows.extend(results)

        if not results:
            break
        offset += len(results)

    payload = {
        "source": "Ile-de-France Mobilites Open Data",
        "dataset_id": dataset["id"],
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "total_available": int(total) if total != float("inf") else len(rows),
        "stored_records": len(rows),
        "description": dataset.get("description", ""),
        "records": rows,
    }

    write_json(IDFM_DIR / f"{dataset['name']}.json", payload)
    write_csv(IDFM_DIR / f"{dataset['name']}.csv", rows)

    print(f"  OK {dataset['name']}: {len(rows)} lignes")
    return payload


# Ingestion météo 

def download_weather(config: dict) -> None:
    """Télécharge les données météo historiques Paris Q2 2025 depuis Open-Meteo."""
    weather = fetch_json(config["weather_url"])
    write_json(API_DIR / "weather_paris_2025_q2.json", {
        "source": "Open-Meteo Historical Weather API",
        "url": config["weather_url"],
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "data": weather,
    })
    print("  OK weather_paris_2025_q2")


# Manifest 

def write_manifest(config: dict, downloaded_datasets: list[dict]) -> None:
    """Écrit un fichier manifest décrivant toutes les sources ingérées."""
    dataset_index = {d["id"]: d["name"] for d in config["datasets"]}

    write_json(RAW_DIR / "manifest.json", {
        "raw_storage": "Local files mirrored to S3/MinIO by docker-compose",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "file_datasets": [
            {
                "name": "offer_by_hour",
                "type": "local_csv",
                "file": "data/local/offer_by_hour.csv",
                "description": "Dataset fichier local : offre de transport par arrêt, ligne et tranche horaire.",
            },
            {
                "name": "co2_emissions_by_line",
                "type": "local_csv",
                "file": "data/local/co2_emissions_by_line.csv",
                "description": "Dataset fichier local : facteurs d'émission CO2e par ligne et par mode.",
            },
        ],
        "idfm_datasets": [
            {
                "name": dataset_index.get(d["dataset_id"]),
                "dataset_id": d["dataset_id"],
                "total_available": d["total_available"],
                "stored_records": d["stored_records"],
            }
            for d in downloaded_datasets
        ],
        "api_sources": [
            {
                "name": "weather_paris_2025_q2",
                "provider": "Open-Meteo",
                "file": "data/raw/api/weather_paris_2025_q2.json",
            }
        ],
    })


# Main

def main() -> None:
    ensure_dir(IDFM_DIR)
    ensure_dir(API_DIR)

    config = load_config()
    downloaded: list[dict] = []

    print("Ingestion IDFM...")
    for dataset in config["datasets"]:
        try:
            downloaded.append(download_idfm_dataset(config, dataset))
        except Exception as exc:
            print(f"  ERREUR {dataset['name']}: {exc}", file=sys.stderr)
            sys.exit(1)

    print("Ingestion météo...")
    try:
        download_weather(config)
    except Exception as exc:
        print(f"  ERREUR météo: {exc}", file=sys.stderr)
        sys.exit(1)

    write_manifest(config, downloaded)
    print("Manifest écrit.")
    print("Ingestion terminée.")


if __name__ == "__main__":
    main()
