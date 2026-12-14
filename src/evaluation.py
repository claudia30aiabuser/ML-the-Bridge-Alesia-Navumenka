# -*- coding: utf-8 -*-
"""Evaluación del modelo sobre el test que no ha visto.

Es la parte de medición del notebook 04, sin las gráficas.

Entra:   data/test/test.csv              (1.535 moléculas, 70 Active)
         models/trained_model_rf.pkl     el entrenado SOLO con train
Sale:    las métricas por pantalla y, con --csv, en data/processed/

Uso:
    python src/evaluation.py
    python src/evaluation.py --modelo final_model.pkl   # OJO: ese vio el test
    python src/evaluation.py --csv

Las tres métricas del proyecto:
    ROC-AUC         ordena bien? (no depende del umbral, el azar es 0,5)
    PR-AUC Active   ordena bien la clase rara? (el azar es la prevalencia, 0,046)
    recall Active   de las activas que hay, cuántas encuentro con el umbral elegido

`accuracy` no aparece a propósito: con un 4,6 % de activas, decir "no" a todas da 0,954.

Archivo hecho por Claude (tutor) a partir del notebook 04. Sin commit.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)

RAIZ = Path(__file__).resolve().parent.parent
TEST = RAIZ / "data" / "test" / "test.csv"
MODELOS = RAIZ / "models"
SALIDA_CSV = RAIZ / "data" / "processed" / "06_evaluacion_test.csv"

NO_FEATURES = ["CID", "Activity", "canon_smiles", "tags_3d"]
TARGET_MAPPER = {"Inactive": 0, "Inconclusive": 0, "Active": 1}
ACTIVE = 1
TOP_RANKING = (50, 100, 200)      # cuántas moléculas se ensayarían de verdad


def matriz(y, pred, etiqueta: str, umbral: float) -> dict:
    """Una fila de la tabla de decisión: qué pasa si la raya se pone aquí."""
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "regla":               etiqueta,
        "umbral":              round(umbral, 4),
        "señaladas (TP+FP)":   int(tp + fp),
        "aciertos (TP)":       int(tp),
        "falsas alarmas (FP)": int(fp),
        "activas perdidas (FN)": int(fn),
        "recall Active":       round(float(tp / (tp + fn)), 4) if tp + fn else np.nan,
        "precision Active":    round(float(tp / (tp + fp)), 4) if tp + fp else np.nan,
        "ensayos por acierto": round(float((tp + fp) / tp), 2) if tp else np.nan,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--modelo", default="trained_model_rf.pkl",
                   help="qué .pkl de models/ se evalúa")
    p.add_argument("--csv", action="store_true",
                   help="guardar también el ranking en data/processed/")
    args = p.parse_args()

    ruta = MODELOS / args.modelo
    if not (ruta.exists() and TEST.exists()):
        raise SystemExit(f"falta {ruta if not ruta.exists() else TEST}\n"
                         "Ejecuta antes: python src/training.py")

    paquete = joblib.load(ruta)
    pipeline, columnas = paquete["pipeline"], paquete["columnas"]
    umbral = paquete["umbral"]

    print(f"modelo      {args.modelo}")
    print(f"entrenado   {paquete.get('entrenado_con', '?')}")
    if "train + test" in str(paquete.get("entrenado_con", "")):
        print("  !! este modelo vio el test al entrenarse: lo que salga NO es una medición")

    test = pd.read_csv(TEST)
    faltan = [c for c in columnas if c not in test.columns]
    assert not faltan, f"el test no trae {len(faltan)} columnas que el modelo espera: {faltan[:5]}"

    X = test[columnas]                       # reindex por nombre: el orden importa
    y = test["Activity"].map(TARGET_MAPPER)
    assert y.notna().all(), "alguna etiqueta no está en TARGET_MAPPER"

    azar = float(y.mean())
    print(f"\ntest        {len(y):,} moléculas, {int(y.sum())} activas ({azar * 100:.2f} %)")
    print(f"            reparto original: {dict(test['Activity'].value_counts())}")

    proba = pipeline.predict_proba(X)[:, ACTIVE]

    # ── 1 · métricas de ORDEN: no dependen de dónde se ponga la raya ──
    roc = roc_auc_score(y, proba)
    pr = average_precision_score(y, proba)
    print("\n--- sobre predict_proba (el orden) ---")
    print(f"  ROC-AUC .......... {roc:.4f}   (el azar es 0,5)")
    print(f"  PR-AUC Active .... {pr:.4f}   (el azar es {azar:.4f} -> x{pr / azar:.1f})")

    # ── 2 · métricas de DECISIÓN: aquí sí importa el umbral ──
    print("\n--- sobre predict (dónde se pone la raya) ---")
    filas = [matriz(y, pipeline.predict(X), "argmax de predict()", 0.5),
             matriz(y, (proba >= umbral).astype(int), "umbral elegido", umbral)]
    print(pd.DataFrame(filas).set_index("regla").to_string())

    # ── 3 · lo que de verdad se hace en el laboratorio: ensayar las N primeras ──
    print("\n--- cribado: ensayar solo las primeras del ranking ---")
    orden = np.argsort(-proba)
    filas = []
    for n in TOP_RANKING:
        encontradas = int(y.iloc[orden[:n]].sum())
        filas.append({"se ensayan": n, "activas encontradas": encontradas,
                      "de las": int(y.sum()),
                      "tasa de acierto": round(encontradas / n, 4),
                      "veces el azar": round(encontradas / n / azar, 1)})
    print(pd.DataFrame(filas).set_index("se ensayan").to_string())

    # ── 4 · ¿coincide con lo que el .pkl dice de sí mismo? ──
    guardadas = paquete.get("metricas_test")
    if guardadas:
        print("\n--- lo guardado en el .pkl frente a lo recalculado ahora ---")
        ahora = {
            "ROC-AUC": round(float(roc), 4),
            "PR-AUC Active": round(float(pr), 4),
            "PR-AUC al azar": round(azar, 4),
            "recall Active (umbral)": round(float(recall_score(
                y, (proba >= umbral).astype(int))), 4),
            "precision Active (umbral)": round(float(precision_score(
                y, (proba >= umbral).astype(int), zero_division=0)), 4),
        }
        comp = pd.DataFrame({"en el .pkl": pd.Series(guardadas),
                             "recalculado": pd.Series(ahora)}).dropna()
        comp["igual"] = np.isclose(comp["en el .pkl"].astype(float),
                                   comp["recalculado"].astype(float), atol=1e-4)
        print(comp.to_string())
        if not comp["igual"].all():
            print("  !! no cuadra: el .pkl y el test que hay en disco no son del mismo entreno")

    if args.csv:
        ranking = pd.DataFrame({
            "CID": test["CID"], "canon_smiles": test["canon_smiles"],
            "Activity": test["Activity"], "proba_Active": proba.round(6),
            "señalada": (proba >= umbral).astype(int),
        }).sort_values("proba_Active", ascending=False, ignore_index=True)
        ranking.insert(0, "puesto", np.arange(1, len(ranking) + 1))
        SALIDA_CSV.parent.mkdir(parents=True, exist_ok=True)
        ranking.to_csv(SALIDA_CSV, index=False)
        print(f"\n  -> {os.path.relpath(SALIDA_CSV, RAIZ)}")


if __name__ == "__main__":
    main()
