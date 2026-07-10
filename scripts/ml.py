"""
ml.py — Modèles Machine Learning pour le data lake Transports IDF.

Deux modèles :

1. IsolationForest (scikit-learn)
   Détection d'anomalies sur l'offre de transport.
   Features : [passages, hour, lat, lon]
   Un score proche de 1 = point statistiquement isolé = anomalie de service.

2. LinearRegression (scikit-learn)
   Prédiction du nombre de passages par heure pour chaque mode de transport.
   Sortie : slope, intercept, R², prédictions heure par heure.

Référence Isolation Forest :
  Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008).
  Isolation forest. ICDM 2008.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore", category=UserWarning)


# Détection d'anomalies 

@dataclass
class AnomalyResult:
    type: str
    anomaly_score: float
    is_anomaly: bool
    line: str
    stop: str
    city: str
    hour: int | None
    passages: int

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "anomaly_score": round(self.anomaly_score, 4),
            "is_anomaly": self.is_anomaly,
            "line": self.line,
            "stop": self.stop,
            "city": self.city,
            "hour": self.hour,
            "passages": self.passages,
        }


def detect_anomalies(
    offer: list[dict],
    contamination: float = 0.05,
    n_estimators: int = 100,
    random_state: int = 42,
) -> list[dict]:
    """
    Applique un Isolation Forest sur l'offre de transport.

    Features retenues : passages, hour, lat, lon.
    On ne garde que les lignes avec toutes les features valides.

    Paramètres
    ----------
    offer : liste de dicts issus du staging
    contamination : fraction attendue d'anomalies (0.05 = 5 %)
    n_estimators : nombre d'arbres dans la forêt
    random_state : graine aléatoire pour la reproductibilité

    Retourne
    --------
    Liste de dicts triés par score décroissant (les plus anormaux en premier).
    """
    df = pd.DataFrame(offer)

    # Sélection et filtrage des features.
    features = ["passages", "hour", "lat", "lon"]
    df_valid = df.dropna(subset=features).copy()

    if len(df_valid) < 10:
        print("  ML anomalies : pas assez de données valides (< 10 lignes).")
        return []

    X = df_valid[features].values

    # Normalisation min-max : chaque feature contribue équitablement.
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Entraînement du modèle.
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1, 
    )
    model.fit(X_scaled)


    raw_scores = model.score_samples(X_scaled)
    scores_normalized = 1 - (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-9)

    predictions = model.predict(X_scaled)  # -1 = anomalie, 1 = normal

    results = []
    for i, (idx, row) in enumerate(df_valid.iterrows()):
        is_anomaly = predictions[i] == -1
        results.append(AnomalyResult(
            type="isolation_forest",
            anomaly_score=float(scores_normalized[i]),
            is_anomaly=is_anomaly,
            line=str(row.get("line_name", "")),
            stop=str(row.get("stop_name", "")),
            city=str(row.get("city", "")),
            hour=int(row["hour"]) if pd.notna(row.get("hour")) else None,
            passages=int(row["passages"]),
        ))

    # On ne retourne que les anomalies, triées par score décroissant.
    anomalies = [r.to_dict() for r in results if r.is_anomaly]
    anomalies.sort(key=lambda r: r["anomaly_score"], reverse=True)

    print(f"  ML anomalies : {len(anomalies)} anomalies détectées sur {len(df_valid)} points")
    return anomalies[:50]


# Prédiction de charge 

@dataclass
class PredictionModel:
    mode: str
    algorithm: str
    slope: float
    intercept: float
    r2: float
    training_points: int
    predicted_peak_hour: int
    predicted_peak_passages: int
    hourly_predictions: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "algorithm": self.algorithm,
            "slope": round(self.slope, 4),
            "intercept": round(self.intercept, 4),
            "r2": round(self.r2, 4),
            "training_points": self.training_points,
            "predicted_peak_hour": self.predicted_peak_hour,
            "predicted_peak_passages": self.predicted_peak_passages,
            "hourly_predictions": self.hourly_predictions,
        }


def predict_service(offer: list[dict]) -> list[dict]:
    """
    Régression linéaire OLS par mode de transport.

    Modèle : passages = slope × hour + intercept
    Entraîné sur les données d'offre horaire de chaque mode.

    Retourne les modèles triés par R² décroissant (meilleurs fits en premier).
    """
    df = pd.DataFrame(offer)
    df = df.dropna(subset=["hour", "passages"])

    predictions = []

    for mode, group in df.groupby("mode"):
        if len(group) < 3:
            continue

        X = group[["hour"]].values
        y = group["passages"].values

        model = LinearRegression()
        model.fit(X, y)

        slope = float(model.coef_[0])
        intercept = float(model.intercept_)

        y_pred = model.predict(X)
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

        # Prédictions pour toutes les heures de la journée.
        hours = np.arange(24).reshape(-1, 1)
        hourly = model.predict(hours)
        hourly_predictions = [
            {"hour": int(h), "predicted_passages": max(0, int(round(p)))}
            for h, p in zip(range(24), hourly)
        ]

        peak = max(hourly_predictions, key=lambda x: x["predicted_passages"])

        predictions.append(PredictionModel(
            mode=str(mode),
            algorithm="Linear Regression (OLS)",
            slope=slope,
            intercept=intercept,
            r2=r2,
            training_points=len(group),
            predicted_peak_hour=peak["hour"],
            predicted_peak_passages=peak["predicted_passages"],
            hourly_predictions=hourly_predictions,
        ).to_dict())

    predictions.sort(key=lambda m: m["r2"], reverse=True)
    print(f"  ML service : {len(predictions)} modèles entraînés")
    return predictions


#  Export du résumé ML pour overview.json 

def ml_summary(anomalies: list[dict], predictions: list[dict]) -> dict:
    return {
        "anomaly_detection": {
            "algorithm": "Isolation Forest (scikit-learn)",
            "contamination": 0.05,
            "n_estimators": 100,
            "anomalies_found": len(anomalies),
        },
        "service_prediction": {
            "algorithm": "Linear Regression OLS (scikit-learn)",
            "models_trained": len(predictions),
            "best_r2": round(predictions[0]["r2"], 4) if predictions else None,
        },
    }
