"""
transform.py — Pipeline de transformation raw → staging → curated.

Étapes :
  1. build_staging() : renommage des colonnes, typage, nettoyage de base
  2. build_curated() : agrégations métier + modèles ML (Isolation Forest,
     régression linéaire)

Les tables produites sont écrites en JSON dans data/staging/ et data/curated/.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# Import du module ML maison (même dossier).
from ml import detect_anomalies, ml_summary, predict_service

#  Chemins 

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
LOCAL_DIR = DATA_DIR / "local"
STAGING_DIR = DATA_DIR / "staging"
CURATED_DIR = DATA_DIR / "curated"

# Helpers 

def read_json(path: Path) -> object:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def raw_records(name: str) -> list[dict]:
    """Charge les records d'un dataset IDFM depuis raw/idfm/<name>.json."""
    return read_json(RAW_DIR / "idfm" / f"{name}.json")["records"]


def to_number(value) -> float | None:
    """Convertit une valeur en float, renvoie None si invalide."""
    if value is None or value == "":
        return None
    try:
        return float(str(value).replace(",", "."))
    except (ValueError, TypeError):
        return None


def safe_int(value) -> int | None:
    n = to_number(value)
    return int(n) if n is not None else None


# Staging 

def build_staging() -> dict[str, list[dict]]:
    """
    Transforme les données brutes en tables staging normalisées.
    Renommage des colonnes, typage strict, valeurs manquantes à None.
    """
    print("Staging : lignes...")
    lines = [
        {
            "line_id": row.get("id_line"),
            "name": row.get("name_line"),
            "short_name": row.get("shortname_line"),
            "mode": row.get("transportmode"),
            "submode": row.get("transportsubmode"),
            "operator": row.get("operatorname"),
            "network": row.get("networkname"),
        }
        for row in raw_records("lines")
    ]

    print("Staging : arrêts...")
    stops = [
        {
            "stop_id": row.get("arrid"),
            "name": row.get("arrname"),
            "type": row.get("arrtype"),
            "city": row.get("arrtown"),
            "fare_zone": row.get("arrfarezone"),
            "accessible": row.get("arraccessibility") == "true",
            "lat": row["arrgeopoint"]["lat"] if isinstance(row.get("arrgeopoint"), dict) else None,
            "lon": row["arrgeopoint"]["lon"] if isinstance(row.get("arrgeopoint"), dict) else None,
        }
        for row in raw_records("stops")
    ]

    print("Staging : offre horaire...")
    df_offer = pd.read_csv(
        LOCAL_DIR / "offer_by_hour.csv",
        sep=";",
        dtype=str,
        encoding="utf-8",
    )
    offer = [
        {
            "line_id": row.get("id_ligne_commerciale", ""),
            "line_name": row.get("nom_ligne_commerciale", ""),
            "mode": row.get("libelle_mode_ligne", ""),
            "stop_id": str(row.get("id_arret", "")),
            "stop_name": row.get("nom_arret", ""),
            "city": row.get("nom_commune", ""),
            "hour": safe_int(row.get("tranche_horaire")),
            "passages": safe_int(row.get("nb_passages")) or 0,
            "lat": to_number(row.get("latitude_arret")),
            "lon": to_number(row.get("longitude_arret")),
        }
        for row in df_offer.to_dict("records")
    ]

    print("Staging : profils de validation...")
    validation_profiles = [
        {
            "station": row.get("libelle_arret"),
            "station_code": row.get("code_stif_arret"),
            "network_code": row.get("code_stif_res"),
            "day_type": row.get("cat_jour"),
            "hour_slot": row.get("trnc_horr_60"),
            "validation_percent": to_number(row.get("pourcentage_validations")),
        }
        for row in raw_records("validation_profiles")
    ]

    print("Staging : validations journalières...")
    daily_validations = [
        {
            "date": str(row.get("jour", ""))[:10],
            "station": row.get("libelle_arret"),
            "station_code": row.get("code_stif_arret"),
            "ticket_category": row.get("categorie_titre"),
            "validations": safe_int(row.get("nb_vald")) or 0,
        }
        for row in raw_records("daily_validations")
    ]

    print("Staging : CO2...")
    df_co2 = pd.read_csv(
        LOCAL_DIR / "co2_emissions_by_line.csv",
        sep=";",
        dtype=str,
        encoding="utf-8",
    )
    co2 = [
        {
            "mode": row.get("transportmode"),
            "line_id": row.get("id_line"),
            "line_name": row.get("name_line"),
            "co2e_g_per_passenger_km": to_number(row.get("co2e_voy_km")),
        }
        for row in df_co2.to_dict("records")
    ]

    print("Staging : qualité de service...")
    quality = [
        {
            "operator": row.get("operateur"),
            "mode": row.get("mode"),
            "line_id": row.get("id_line"),
            "line_name": row.get("ligne"),
            "year": str(row.get("annee", ""))[:4],
            "score": to_number(row.get("resultat")),
        }
        for row in raw_records("quality")
    ]

    print("Staging : météo...")
    weather_raw = read_json(RAW_DIR / "api" / "weather_paris_2025_q2.json")["data"]["daily"]
    weather = [
        {
            "date": date,
            "temperature_mean": weather_raw["temperature_2m_mean"][i],
            "precipitation_sum": weather_raw["precipitation_sum"][i],
            "wind_speed_max": weather_raw["wind_speed_10m_max"][i],
            "weather_type": "rainy" if (weather_raw["precipitation_sum"][i] or 0) > 1 else "dry",
        }
        for i, date in enumerate(weather_raw["time"])
    ]

    tables = {
        "lines": lines,
        "stops": stops,
        "offer": offer,
        "validation_profiles": validation_profiles,
        "daily_validations": daily_validations,
        "weather_daily": weather,
        "co2": co2,
        "quality": quality,
    }

    for name, rows in tables.items():
        write_json(STAGING_DIR / f"{name}.json", rows)

    print(f"  Staging OK — {sum(len(v) for v in tables.values())} lignes au total")
    return tables


# Curated 

def build_curated(stg: dict[str, list[dict]]) -> None:
    """
    Produit les tables curées : agrégations métier + modèles ML.
    """
    offer = stg["offer"]
    daily_validations = stg["daily_validations"]
    weather = stg["weather_daily"]
    quality = stg["quality"]
    co2 = stg["co2"]

    df_offer = pd.DataFrame(offer)
    df_valid = pd.DataFrame(daily_validations)
    df_weather = pd.DataFrame(weather)
    df_quality = pd.DataFrame(quality)
    df_co2 = pd.DataFrame(co2)

    # Top arrêts par nombre de passages 
    top_stops = (
        df_offer.groupby(["stop_name", "city"])
        .agg(passages=("passages", "sum"), lat=("lat", "first"), lon=("lon", "first"))
        .reset_index()
        .sort_values("passages", ascending=False)
        .head(20)
        .to_dict("records")
    )

    # Offre par mode de transport
    service_by_mode = (
        df_offer.groupby("mode")
        .agg(
            passages=("passages", "sum"),
            stop_count=("stop_id", "nunique"),
            line_count=("line_id", "nunique"),
        )
        .reset_index()
        .sort_values("passages", ascending=False)
        .to_dict("records")
    )

    # Passages par tranche horaire 
    peak_hours = (
        df_offer.groupby("hour")["passages"]
        .sum()
        .reset_index()
        .rename(columns={"passages": "passages"})
        .sort_values("hour")
        .to_dict("records")
    )

    # Top stations par validations 
    ridership_by_station = (
        df_valid.groupby("station")["validations"]
        .sum()
        .reset_index()
        .sort_values("validations", ascending=False)
        .head(20)
        .to_dict("records")
    )

    # Corrélation météo / validations
    validations_by_date = (
        df_valid.groupby("date")["validations"].sum().reset_index()
    )
    weather_ridership = (
        validations_by_date.merge(df_weather, on="date", how="inner")
        .to_dict("records")
    )

    # Qualité de service par mode 
    quality_by_mode = (
        df_quality.dropna(subset=["score"])
        .groupby("mode")
        .agg(average_score=("score", "mean"), measures=("score", "count"))
        .reset_index()
        .assign(average_score=lambda x: x["average_score"].round(2))
        .to_dict("records")
    )

    # CO2 par mode 
    co2_by_mode = (
        df_co2.dropna(subset=["co2e_g_per_passenger_km"])
        .groupby("mode")
        .agg(
            avg_co2e_g_per_passenger_km=("co2e_g_per_passenger_km", "mean"),
            lines=("line_id", "count"),
        )
        .reset_index()
        .assign(avg_co2e_g_per_passenger_km=lambda x: x["avg_co2e_g_per_passenger_km"].round(2))
        .to_dict("records")
    )

    # ML : détection d'anomalies (Isolation Forest)
    print("ML : Isolation Forest...")
    anomalies = detect_anomalies(offer, contamination=0.05, n_estimators=100)

    # ML : prédiction de charge (régression linéaire)
    print("ML : régression linéaire par mode...")
    service_predictions = predict_service(offer)

    # Overview 
    overview = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rows": {
            "lines": len(stg["lines"]),
            "stops": len(stg["stops"]),
            "offer": len(offer),
            "validation_profiles": len(stg["validation_profiles"]),
            "daily_validations": len(daily_validations),
            "weather_days": len(weather),
        },
        "ml": ml_summary(anomalies, service_predictions),
        "busiest_stop": top_stops[0] if top_stops else None,
        "busiest_station": ridership_by_station[0] if ridership_by_station else None,
        "strongest_mode_by_offer": service_by_mode[0] if service_by_mode else None,
    }

    # Écriture des tables curées 
    tables = {
        "overview": overview,
        "top_stops_by_service": top_stops,
        "service_by_mode": service_by_mode,
        "peak_hours": peak_hours,
        "ridership_by_station": ridership_by_station,
        "weather_ridership": weather_ridership,
        "quality_by_mode": quality_by_mode,
        "co2_by_mode": co2_by_mode,
        "anomalies": anomalies,
        "service_predictions": service_predictions,
    }

    for name, rows in tables.items():
        write_json(CURATED_DIR / f"{name}.json", rows)

    print(f"  Curated OK — {len(tables)} tables écrites")


# Main 

def main() -> None:
    try:
        print("=== Transform : staging ===")
        staging = build_staging()
        print("=== Transform : curated + ML ===")
        build_curated(staging)
        print("=== Transform terminé ===")
    except Exception as exc:
        print(f"ERREUR transform : {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
