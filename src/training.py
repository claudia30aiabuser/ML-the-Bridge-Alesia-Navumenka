# -*- coding: utf-8 -*-
"""Del dataset procesado a los modelos entrenados.

Es el código de los notebooks 03 y 04, sin las celdas de exploración ni las gráficas:

  notebook 03 (03_explore_before_train) -> split estratificado y descarte de columnas
  notebook 04 (04_with_supervised_models) -> GridSearch, umbral y modelos guardados

Entra:   data/processed/02_moleculas_descript_2D3D.csv   (7.671 x 224 descriptores)
Sale:    data/train/train.csv  y  data/test/test.csv      (con las 163 columnas que quedan)
         models/trained_model_rf.pkl    entrenado SOLO con train  -> da las métricas honestas
         models/final_model.pkl         entrenado con train + test -> es el que usa la app

Uso:
    python src/training.py                # con GridSearch (lento: 108 combinaciones x 5 folds)
    python src/training.py --sin-grid     # con los hiperparámetros que ya ganaron
    python src/training.py --solo-split   # solo el notebook 03: rehace train.csv y test.csv

Por qué dos .pkl: un modelo entrenado con train+test no se puede medir sobre test (lo ha
visto), así que sus métricas se copian del que sí se midió. Es lo correcto, pero conviene
saberlo al abrir el .pkl.

Archivo hecho por Claude (tutor) a partir de los notebooks 03 y 04. Sin commit.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler

RAIZ = Path(__file__).resolve().parent.parent
PROCESADO = RAIZ / "data" / "processed" / "02_moleculas_descript_2D3D.csv"
TRAIN = RAIZ / "data" / "train" / "train.csv"
TEST = RAIZ / "data" / "test" / "test.csv"
MODELOS = RAIZ / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CORR_MAXIMA = 0.8                 # a partir de |r| >= 0.8 una de las dos columnas sobra

# Metadatos: identifican la molécula pero el modelo NO los ve.
#   CID          -> número de catálogo de PubChem (si lo viera, memorizaría)
#   canon_smiles -> la estructura en texto (de aquí salieron los descriptores)
#   tags_3d      -> cómo se generó el confórmero (metadato del cálculo)
NO_FEATURES = ["CID", "Activity", "canon_smiles", "tags_3d"]

# El target es binario. Las 384 Inconclusive van con las Inactive: en el ensayo
# significan "no se ha podido demostrar que active", que a efectos de cribado es un no.
TARGET_MAPPER = {"Inactive": 0, "Inconclusive": 0, "Active": 1}
CLASES = ["Inactive", "Active"]   # índice -> nombre; la 0 incluye las Inconclusive
ACTIVE = 1                        # la columna de predict_proba que interesa

# La regla del umbral, escrita antes de mirar los resultados: el recall más alto
# que todavía multiplica por 3 la tasa de acierto del azar.
MINIMO_VECES_AZAR = 3
RECALLS_OBJETIVO = (0.20, 0.30, 0.50, 0.70, 0.90, 1.00)

GRID = {
    "modelo__max_features":     ["sqrt", 0.1, 0.3],
    "modelo__min_samples_leaf": [1, 2, 5, 8],
    "modelo__class_weight":     ["balanced", "balanced_subsample", None],
}
# Los que ganaron la búsqueda el 29/11/2026, para --sin-grid.
GANADORES = {"modelo__max_features": "sqrt",
             "modelo__min_samples_leaf": 1,
             "modelo__class_weight": "balanced"}


def con_prep(modelo):
    """El mismo preprocesado para todos: solo cambia el último paso.

    El imputador va PRIMERO porque es el único paso que no tolera NaN de entrada
    y porque arcsinh y MaxAbs los propagarían sin quejarse.
    """
    return Pipeline([
        ("imputar",     KNNImputer(n_neighbors=3)),
        ("transformar", FunctionTransformer(np.arcsinh)),
        ("escalar",     MaxAbsScaler()),
        ("modelo",      modelo),
    ])


# --------------------------------------------------------------------------- #
#  Notebook 03 · split y descarte de columnas
# --------------------------------------------------------------------------- #
def partir_y_guardar() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split estratificado + descarte de columnas calculado SOLO con train."""
    if not PROCESADO.exists():
        raise SystemExit(f"no está {PROCESADO}\nEjecuta antes: python src/raw_to_processed.py")

    df = pd.read_csv(PROCESADO)
    X = df.drop(columns=NO_FEATURES)
    y = df["Activity"]
    print(f"  dataset        {df.shape[0]:,} moléculas x {X.shape[1]} descriptores")

    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    print(f"  split 80/20    train {len(X_train):,}   test {len(X_test):,}   (stratify=Activity)")

    # 1) constantes: su desviación es 0, así que su correlación sale NaN
    constantes = X_train.columns[X_train.std() == 0].tolist()

    # 2) correlacionadas: triángulo superior, para mirar cada pareja una sola vez.
    #    Se queda la primera de cada pareja y se va la segunda.
    corr = X_train.drop(columns=constantes).corr().abs()
    triangulo = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    correladas = [c for c in triangulo.columns if (triangulo[c] >= CORR_MAXIMA).any()]

    fuera = constantes + correladas
    print(f"  constantes     -{len(constantes)}")
    print(f"  |r| >= {CORR_MAXIMA}     -{len(correladas)}")
    print(f"  quedan         {X_train.shape[1] - len(fuera)} columnas")

    # la MISMA lista en los dos conjuntos: test no opina sobre qué se descarta
    X_train = X_train.drop(columns=fuera)
    X_test = X_test.drop(columns=fuera)

    train = pd.concat([df.loc[X_train.index, NO_FEATURES], X_train], axis=1)
    test = pd.concat([df.loc[X_test.index, NO_FEATURES], X_test], axis=1)

    for ruta, tabla in ((TRAIN, train), (TEST, test)):
        ruta.parent.mkdir(parents=True, exist_ok=True)
        tabla.to_csv(ruta, index=False)
        print(f"  -> {os.path.relpath(ruta, RAIZ)}   {ruta.stat().st_size / 1048576:>5.1f} MB")
    return train, test


def leer_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not (TRAIN.exists() and TEST.exists()):
        raise SystemExit("faltan data/train/train.csv o data/test/test.csv")
    return pd.read_csv(TRAIN), pd.read_csv(TEST)


# --------------------------------------------------------------------------- #
#  Notebook 04 · umbral
# --------------------------------------------------------------------------- #
def elegir_umbral(estimador, X_train, y_train, cv) -> float:
    """El umbral se busca con validación cruzada sobre TRAIN, sin tocar el test.

    `cross_val_predict` da una probabilidad por molécula de train (la del fold en
    el que estaba de validación), así que se puede barrer el umbral sin filtrar nada.
    """
    t0 = time.time()
    proba = cross_val_predict(clone(estimador), X_train, y_train,
                              cv=cv, method="predict_proba", n_jobs=-2)[:, ACTIVE]
    print(f"  cross_val_predict   {time.time() - t0:.0f} s")

    prec, rec, umb = precision_recall_curve(y_train, proba)
    prevalencia = y_train.mean()

    filas = []
    for objetivo in RECALLS_OBJETIVO:
        cumplen = np.where(rec[:-1] >= objetivo)[0]   # rec tiene un elemento más que umb
        if not len(cumplen):
            continue
        i = cumplen[-1]                               # el último que cumple = el umbral más alto
        filas.append({"recall objetivo": objetivo, "umbral": float(umb[i]),
                      "recall real": float(rec[i]), "precision": float(prec[i]),
                      "señaladas": int((proba >= umb[i]).sum()),
                      "veces el azar": float(prec[i] / prevalencia)})
    tabla = pd.DataFrame(filas).set_index("recall objetivo")
    print(tabla.round(3).to_string())

    sirven = tabla[tabla["veces el azar"] >= MINIMO_VECES_AZAR]
    assert len(sirven), "ningún umbral multiplica por 3 el azar: hay que bajar el mínimo"
    elegida = sirven["recall real"].idxmax()
    umbral = float(tabla.loc[elegida, "umbral"])
    print(f"  regla: el recall más alto con precision >= {MINIMO_VECES_AZAR} x "
          f"la prevalencia ({MINIMO_VECES_AZAR * prevalencia:.3f})")
    print(f"  umbral elegido: {umbral:.4f}   (recall objetivo {elegida})")
    return umbral


# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sin-grid", action="store_true",
                   help="saltarse la búsqueda y usar los hiperparámetros que ya ganaron")
    p.add_argument("--solo-split", action="store_true",
                   help="parar después del notebook 03")
    args = p.parse_args()

    print("1 · split y descarte de columnas (notebook 03)")
    train, test = partir_y_guardar()
    if args.solo_split:
        return

    X_train, y_train = train.drop(columns=NO_FEATURES), train["Activity"].map(TARGET_MAPPER)
    X_test, y_test = test.drop(columns=NO_FEATURES), test["Activity"].map(TARGET_MAPPER)
    assert y_train.notna().all() and y_test.notna().all(), "alguna etiqueta sin mapear"
    assert list(X_train.columns) == list(X_test.columns)
    assert not set(train["CID"]) & set(test["CID"]), "hay moléculas repetidas entre train y test"

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    base = con_prep(RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                           random_state=RANDOM_STATE))

    print("\n2 · hiperparámetros (notebook 04)")
    if args.sin_grid:
        modelo_elegido = clone(base).set_params(**GANADORES).fit(X_train, y_train)
        mejores, pr_cv = GANADORES, float("nan")
        print(f"  --sin-grid: {GANADORES}")
    else:
        n = int(np.prod([len(v) for v in GRID.values()]))
        print(f"  GridSearchCV: {n} combinaciones x 5 folds, criterio PR-AUC de Active")
        t0 = time.time()
        busqueda = GridSearchCV(base, GRID, cv=cv, scoring="average_precision",
                                n_jobs=-2, refit=True).fit(X_train, y_train)
        modelo_elegido = busqueda.best_estimator_
        mejores, pr_cv = busqueda.best_params_, float(busqueda.best_score_)
        print(f"  {time.time() - t0:.0f} s   mejor PR-AUC en CV: {pr_cv:.4f}")
        print(f"  ganadores: {mejores}")

    print("\n3 · umbral (notebook 04, paso 11.3)")
    umbral = elegir_umbral(modelo_elegido, X_train, y_train, cv)

    print("\n4 · métricas sobre test (el modelo NO lo ha visto)")
    proba = modelo_elegido.predict_proba(X_test)[:, ACTIVE]
    pred_umbral = (proba >= umbral).astype(int)
    pred_argmax = modelo_elegido.predict(X_test)
    metricas = {
        "ROC-AUC":                   round(float(roc_auc_score(y_test, proba)), 4),
        "PR-AUC Active":             round(float(average_precision_score(y_test, proba)), 4),
        "PR-AUC al azar":            round(float(y_test.mean()), 4),
        "PR-AUC en CV sobre train":  round(pr_cv, 4) if pr_cv == pr_cv else None,
        "recall Active (umbral)":    round(float(recall_score(y_test, pred_umbral)), 4),
        "precision Active (umbral)": round(float(precision_score(y_test, pred_umbral,
                                                                 zero_division=0)), 4),
        "recall Active (argmax)":    round(float(recall_score(y_test, pred_argmax)), 4),
        "precision Active (argmax)": round(float(precision_score(y_test, pred_argmax,
                                                                 zero_division=0)), 4),
    }
    for k, v in metricas.items():
        print(f"  {k:28s} {v}")

    print("\n5 · modelo final: el mismo, reentrenado con train + test")
    X_todo = pd.concat([X_train, X_test], ignore_index=True)
    y_todo = pd.concat([y_train, y_test], ignore_index=True)
    modelo_final = clone(modelo_elegido).fit(X_todo, y_todo)
    print(f"  {X_todo.shape[0]:,} moléculas x {X_todo.shape[1]} descriptores")

    MODELOS.mkdir(parents=True, exist_ok=True)
    comun = {"columnas": list(X_train.columns), "clases": CLASES, "umbral": umbral,
             "metricas_test": metricas,
             # las métricas son SIEMPRE las del modelo que no vio el test
             "metricas_medidas_con": "trained_model_rf.pkl",
             "criterio": "average_precision"}

    joblib.dump({**comun, "pipeline": modelo_elegido,
                 "entrenado_con": f"solo train ({X_train.shape[0]} moléculas)"},
                MODELOS / "trained_model_rf.pkl", compress=3)
    joblib.dump({**comun, "pipeline": modelo_final,
                 "hiperparametros": mejores,
                 "entrenado_con": f"train + test ({X_todo.shape[0]} moléculas)",
                 "fecha": time.strftime("%Y-%m-%d")},
                MODELOS / "final_model.pkl", compress=3)

    for f in ("trained_model_rf.pkl", "final_model.pkl"):
        print(f"  -> models/{f:22s} {(MODELOS / f).stat().st_size / 1048576:>5.1f} MB")


if __name__ == "__main__":
    main()
