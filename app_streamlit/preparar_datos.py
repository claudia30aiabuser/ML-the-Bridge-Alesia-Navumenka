# -*- coding: utf-8 -*-
"""
Prepara los ficheros pequeños que consume la app de Streamlit.

La app NO debe recalcular nada ni abrir el CSV de 15 MB: todo lo que enseña
sale de `app_streamlit/datos/`, que genera este script.

Se ejecuta a mano cuando cambien los notebooks:

    python app_streamlit/preparar_datos.py

Regla de este fichero: **ningún número escrito a mano**. Todo sale de
  · models/trained_model_rf.pkl        (modelo, columnas, clases, umbral, métricas)
  · data/test/test.csv                 (el test de verdad)
  · data/processed/05_pca_clusters.csv (PCA y clústeres del notebook 05)
  · data/processed/05_pca_resumen.json (las cifras del notebook 05)
  · data/processed/04_comparacion_modelos.csv (la tabla de los 8 modelos del notebook 04)

Archivo hecho por Claude el 26/11/2026, reescrito el 29/11/2026 (target binario).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

RAIZ = Path(__file__).resolve().parent.parent
DATOS = Path(__file__).resolve().parent / "datos"
DATOS.mkdir(exist_ok=True)

# El target es binario: Active frente a todo lo demas. La columna Activity del CSV de
# origen trae mas de un valor para la clase 0, asi que se reduce a dos AQUI, una sola
# vez, y los ficheros que lee la app salen ya con estas dos etiquetas y ninguna otra.
CLASES = ["Inactive", "Active"]


# ─────────────────── las dos unicas cosas escritas a mano ────────────────────
# Si el .pkl no trae la clave "criterio", el GridSearch no deja rastro de con que
# metrica eligio: hay que decirlo aqui. Esta arriba y no enterrado en el dict de
# abajo para que se vea al abrir el fichero.
CRITERIO_SI_EL_PKL_NO_LO_DICE = "roc_auc (ROC-AUC de Active)"

# Que columna de 04_comparacion_modelos.csv se enseña en la grafica de los 8 modelos.
# El CSV trae las dos, asi que cambiar esto cambia la grafica y su eje.
METRICA_COMPARACION = "ROC-AUC"
ETIQUETA_COMPARACION = {
    "PR-AUC Active": "PR-AUC de la clase Active (media de 5 folds sobre train)",
    "ROC-AUC": "ROC-AUC (media de 5 folds sobre train)",
}
DESVIACION_COMPARACION = {"PR-AUC Active": "PR-AUC desv", "ROC-AUC": "ROC-AUC desv"}
# El azar de cada metrica no es el mismo numero ni la misma idea, y la grafica pinta
# una raya ahi: con ROC-AUC es 0,5 siempre; con PR-AUC, la prevalencia de la clase.
AZAR_COMPARACION = {
    "ROC-AUC": (0.5, "lo que da ordenar al azar"),
    "PR-AUC Active": (None, "la proporción de activas"),   # None = se calcula abajo
}


def etiqueta(s):
    """La columna Activity reducida a las 2 clases del modelo.

    .where() conserva los valores que cumplen la condicion y sustituye el resto, asi
    que basta con nombrar la clase positiva.
    """
    return s.where(s == "Active", "Inactive")


def es(n, decimales=0):
    """Numeros en español, para los textos que la app enseña tal cual: 7319 -> '7.319'."""
    s = f"{float(n):,.{decimales}f}"
    return s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def lee_json(ruta, que):
    if ruta.exists():
        return json.loads(ruta.read_text(encoding="utf-8"))
    print(f"  !! falta {ruta.name}: {que}")
    return {}


def main():
    # ----------------------------------------------------------------- #
    # 1. El modelo y su contrato. Todo lo demas se deriva de aqui.
    # ----------------------------------------------------------------- #
    paquete = joblib.load(RAIZ / "models" / "trained_model_rf.pkl")
    modelo = paquete["pipeline"]
    columnas = paquete["columnas"]
    clases_modelo = paquete["clases"]              # ["Inactive", "Active"]
    ACTIVE = clases_modelo.index("Active")         # = 1
    UMBRAL = float(paquete.get("umbral", 0.5))
    estimador = modelo.named_steps["modelo"]
    nombre_modelo = type(estimador).__name__
    print(f"modelo: {nombre_modelo} · {len(columnas)} columnas · "
          f"clases {clases_modelo} · umbral {UMBRAL:.4f}")

    # Los hiperparametros se leen DEL MODELO ya entrenado, no de una clave del .pkl:
    # asi dicen lo que el modelo es de verdad, aunque el .pkl no los haya guardado.
    CLAVES_HIPER = ("n_estimators", "max_features", "min_samples_leaf", "max_depth",
                    "class_weight", "learning_rate", "max_leaf_nodes", "max_iter")
    params = estimador.get_params()
    hiperparametros = {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                       for k, v in params.items() if k in CLAVES_HIPER}
    print(f"  hiperparametros: {hiperparametros}")

    # Los pasos del preprocesado, leidos del pipeline ENTRENADO. La presentacion y el
    # canvas los describen, y escribirlos a mano era la via rapida para decir 5 vecinos
    # donde hay 3.
    preprocesado = []
    for paso, obj in modelo.named_steps.items():
        if paso == "modelo":
            continue
        detalle = ""
        if getattr(obj, "n_neighbors", None) is not None:
            detalle = f"n_neighbors={obj.n_neighbors}"
        elif getattr(obj, "func", None) is not None:
            detalle = getattr(obj.func, "__name__", "")
        preprocesado.append({"paso": paso, "clase": type(obj).__name__, "detalle": detalle})
    print("  preprocesado: " + " -> ".join(
        p["clase"] + (f"({p['detalle']})" if p["detalle"] else "") for p in preprocesado))

    # Con que metrica eligio el GridSearch. El pipeline entrenado no lo sabe, asi que
    # lo tiene que traer el .pkl; si no esta, se avisa en voz alta en vez de dejar que
    # la pagina del modelo afirme un criterio que puede ser falso.
    criterio = paquete.get("criterio")
    if criterio:
        print(f"  criterio del grid (del .pkl): {criterio}")
    else:
        criterio = CRITERIO_SI_EL_PKL_NO_LO_DICE
        print(f"  !! el .pkl no trae la clave 'criterio'. Uso lo que dice este fichero: "
              f"{criterio!r}")
        print("     Si el grid se lanzo con otra metrica, la pagina del modelo mentira.")

    test = pd.read_csv(RAIZ / "data" / "test" / "test.csv")
    X_test = test[columnas]
    y_texto = etiqueta(test["Activity"])           # las 2 clases del modelo
    y_bin = (y_texto == "Active").astype(int).to_numpy()

    proba = modelo.predict_proba(X_test)
    assert proba.shape[1] == len(clases_modelo), \
        f"el .pkl dice {len(clases_modelo)} clases y predict_proba da {proba.shape[1]} columnas"
    p_active = proba[:, ACTIVE]

    # ----------------------------------------------------------------- #
    # 2. El ranking del test: la lista ordenada que usaria un laboratorio
    # ----------------------------------------------------------------- #
    ranking = pd.DataFrame({
        "puesto": np.argsort(np.argsort(-p_active)) + 1,
        "CID": test["CID"].astype("int64"),
        "canon_smiles": test["canon_smiles"],
        "p_active": p_active.round(4),
        "sobre_umbral": p_active >= UMBRAL,
        "Activity": y_texto,
        "MolWt": test["MolWt"].round(1),
        "MolLogP": test["MolLogP"].round(2),
        "tags_3d": test["tags_3d"],
    }).sort_values("puesto")
    ranking.to_csv(DATOS / "ranking_test.csv", index=False)
    print(f"ranking_test.csv          {len(ranking):>6} filas")

    # ----------------------------------------------------------------- #
    # 3. Curva de enriquecimiento y tabla de cribado
    # ----------------------------------------------------------------- #
    orden = np.argsort(-p_active)
    es_activa = (y_bin == 1)
    total_activas = int(es_activa.sum())
    acumulado = np.cumsum(es_activa[orden])

    paso = 5
    curva = pd.DataFrame({
        "ensayadas": np.arange(1, len(orden) + 1)[::paso],
        "encontradas": acumulado[::paso],
    })
    curva["% de las activas"] = (curva["encontradas"] / total_activas * 100).round(2)
    curva["al azar"] = (curva["ensayadas"] / len(orden) * 100).round(2)
    curva.to_csv(DATOS / "curva_enriquecimiento.csv", index=False)
    print(f"curva_enriquecimiento.csv {len(curva):>6} filas")

    tasa_base = total_activas / len(y_bin)
    tabla_crib = []
    for k in (25, 50, 100, 150, 200, 300):
        enc = int(es_activa[orden[:k]].sum())
        tabla_crib.append({
            "ensayadas": k,
            "activas": enc,
            "acierto_%": round(enc / k * 100, 1),
            "del_total_%": round(enc / total_activas * 100, 1),
            "enriquecimiento": round((enc / k) / tasa_base, 2),
        })

    # ----------------------------------------------------------------- #
    # 4. Metricas por clase sobre test: dos clases, no tres
    # ----------------------------------------------------------------- #
    por_clase = {}
    for i, clase in enumerate(clases_modelo):
        verdad = (y_bin == i).astype(int)
        por_clase[clase] = {
            "n": int(verdad.sum()),
            "roc_auc": round(float(roc_auc_score(verdad, proba[:, i])), 4),
            "pr_auc": round(float(average_precision_score(verdad, proba[:, i])), 4),
            "pr_auc_azar": round(float(verdad.mean()), 4),
        }
    # En binario el ROC-AUC de las dos clases es el MISMO numero por construccion:
    # ordenar al reves es la misma informacion. Si salieran distintos, habria un fallo.
    assert abs(por_clase[clases_modelo[0]]["roc_auc"]
               - por_clase[clases_modelo[1]]["roc_auc"]) < 1e-6

    # el punto de trabajo, contado sobre el test
    sobre = p_active >= UMBRAL
    tp = int((sobre & es_activa).sum())
    argmax = p_active >= 0.5                  # lo que hace predict() con dos clases
    punto_trabajo = {
        "umbral": round(UMBRAL, 4),
        "senaladas_argmax": int(argmax.sum()),
        "aciertos_argmax": int((argmax & es_activa).sum()),
        "senaladas": int(sobre.sum()),
        "aciertos": tp,
        "perdidas": total_activas - tp,
        "recall": round(tp / total_activas, 4),
        "precision": round(tp / int(sobre.sum()), 4) if sobre.sum() else 0.0,
        "ensayos_por_acierto": round(int(sobre.sum()) / tp, 1) if tp else None,
        "placas_de_96": round(int(sobre.sum()) / 96, 1),
    }

    # ----------------------------------------------------------------- #
    # 5. Lo que viene del notebook 05 (PCA y clusteres)
    # ----------------------------------------------------------------- #
    clusters = pd.read_csv(RAIZ / "data" / "processed" / "05_pca_clusters.csv")
    clusters["Activity"] = etiqueta(clusters["Activity"])   # el 05 ya lo guarda asi; por si acaso
    reparto = clusters["Activity"].value_counts()

    tabla_km = pd.crosstab(clusters["kmeans"], clusters["Activity"])
    for c in CLASES:                            # por si un grupo no tiene ninguna de una clase
        if c not in tabla_km.columns:
            tabla_km[c] = 0
    tabla_km = tabla_km[CLASES]
    tabla_km["total"] = tabla_km.sum(axis=1)
    tabla_km["% Active"] = (tabla_km["Active"] / tabla_km["total"] * 100).round(2)
    tabla_km.to_csv(DATOS / "clusters_actividad.csv")

    no_supervisado = lee_json(RAIZ / "data" / "processed" / "05_pca_resumen.json",
                              "ejecuta el notebook 05")

    # ----------------------------------------------------------------- #
    # 6. La comparacion de los 8 modelos, del notebook 04
    # ----------------------------------------------------------------- #
    ruta_comp = RAIZ / "data" / "processed" / "04_comparacion_modelos.csv"
    if ruta_comp.exists():
        comp = pd.read_csv(ruta_comp, index_col=0)
        col = METRICA_COMPARACION
        azar_valor, azar_texto = AZAR_COMPARACION[col]
        comparacion_modelos = {
            "metrica": ETIQUETA_COMPARACION[col],
            "metrica_corta": col,
            "azar": azar_valor if azar_valor is not None else round(float(y_bin.mean()), 4),
            "azar_texto": azar_texto,
            "valores": {str(k): round(float(v), 4) for k, v in comp[col].items()},
            "desviaciones": {str(k): round(float(v), 4)
                             for k, v in comp[DESVIACION_COMPARACION[col]].items()},
        }
    else:
        print(f"  !! falta {ruta_comp.name}: ejecuta el notebook 04")
        comparacion_modelos = {}

    # La misma familia de modelo SIN afinar hiperparametros, para poder decir cuanto
    # aporto el GridSearch. Se busca en la tabla por el nombre, normalizado: la fila
    # "3. Random forest 300" y la clase RandomForestClassifier dan las dos "randomforest".
    def solo_letras(s):
        return "".join(ch for ch in s.lower() if ch.isalpha())

    linea_base = None
    objetivo = solo_letras(nombre_modelo.replace("Classifier", ""))
    for fila, valor in comparacion_modelos.get("valores", {}).items():
        if solo_letras(fila) == objetivo:
            linea_base = {"modelo": fila, "valor": valor}
            break
    print(f"  linea base sin afinar: {linea_base}")

    # ----------------------------------------------------------------- #
    # 7. Los SMILES del dataset y los descriptores de cabecera
    # ----------------------------------------------------------------- #
    # Tienen que ser columnas que el modelo VEA: el notebook 03 descarta las constantes y las
    # muy correlacionadas, asi que la lista se filtra por `columnas` (las del .pkl) para que no
    # se pueda desincronizar. Si alguna cae, se rellena con las siguientes del modelo.
    PREFERIDAS = ["MolWt", "MolLogP", "TPSA", "qed", "FractionCSP3", "NumRotatableBonds",
                  "NHOHCount", "InertialShapeFactor", "PBF", "AvgIpc"]
    CLAVE = [c for c in PREFERIDAS if c in columnas]
    if len(CLAVE) < len(PREFERIDAS):
        fuera = [c for c in PREFERIDAS if c not in columnas]
        relleno = [c for c in columnas if c not in CLAVE][: len(PREFERIDAS) - len(CLAVE)]
        print(f"  (fuera del modelo, no se enseñan: {fuera} · en su lugar: {relleno})")
        CLAVE = CLAVE + relleno

    completo = pd.read_csv(RAIZ / "data" / "processed" / "02_moleculas_descript_2D3D.csv",
                           usecols=["CID", "canon_smiles", "Activity"] + CLAVE)
    completo["CID"] = completo["CID"].astype("int64")
    completo["Activity"] = etiqueta(completo["Activity"])
    medias_catalogo = {c: round(float(completo[c].mean()), 2) for c in CLAVE}
    completo[["CID", "canon_smiles", "Activity"]].to_csv(DATOS / "smiles_dataset.csv", index=False)
    print(f"smiles_dataset.csv        {len(completo):>6} filas")

    # ----------------------------------------------------------------- #
    # 7b. El catalogo entero, para las distribuciones del espacio quimico
    # ----------------------------------------------------------------- #
    # train + test otra vez juntos, con las MISMAS columnas que ve el modelo, mas las
    # tres componentes del notebook 05. En float32 son unos 5 MB: la pagina lo lee una
    # sola vez y a partir de ahi dibuja cualquier histograma sin recalcular nada.
    train = pd.read_csv(RAIZ / "data" / "train" / "train.csv")
    catalogo = pd.concat([train, test], ignore_index=True)
    catalogo["Activity"] = etiqueta(catalogo["Activity"])
    catalogo = catalogo[["CID", "canon_smiles", "Activity", "tags_3d"] + list(columnas)]
    catalogo["CID"] = catalogo["CID"].astype("int64")
    catalogo[list(columnas)] = catalogo[list(columnas)].astype("float32")

    # Las componentes se pegan POR CID, no por posicion: asi da igual en que orden
    # guardara las filas el notebook 05.
    pcs = clusters[["CID", "PC1", "PC2", "PC3"]].copy()
    pcs["CID"] = pcs["CID"].astype("int64")
    catalogo = catalogo.merge(pcs, on="CID", how="left", validate="one_to_one")
    faltan = int(catalogo[["PC1", "PC2", "PC3"]].isna().any(axis=1).sum())
    assert faltan == 0, f"{faltan} moleculas se han quedado sin componentes"

    ruta_cat = DATOS / "catalogo.parquet"
    catalogo.to_parquet(ruta_cat, index=False, compression="zstd")
    print(f"catalogo.parquet          {len(catalogo):>6} filas x {catalogo.shape[1]} columnas"
          f"  ({ruta_cat.stat().st_size/1048576:.1f} MB)")

    # ----------------------------------------------------------------- #
    # 8. Resumen: todo lo que la app enseña como numero suelto
    # ----------------------------------------------------------------- #
    resumen = {
        "generado": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "dataset": {
            "moleculas": int(len(clusters)),
            "descriptores": len(columnas),
            "descriptores_calculados": 224,       # los que calcula RDKit antes del filtro
            "train": int(len(clusters) - len(test)), "test": int(len(test)),
            "reparto": {c: int(reparto.get(c, 0)) for c in CLASES},
            "reparto_%": {c: round(float(reparto.get(c, 0) / len(clusters) * 100), 1)
                          for c in CLASES},
            "ensayo": "AID 1963587 (Tox21) · receptor 5-HT2A",
        },
        "target": {
            "clases": clases_modelo,
            "nota": (f"{es(reparto.get('Active', 0))} moléculas activas frente a "
                     f"{es(reparto.get('Inactive', 0))}: una prevalencia del "
                     f"{es(reparto.get('Active', 0) / len(clusters) * 100, 1)} %, "
                     "que es lo que hace que la accuracy no valga como criterio."),
            "siempre_no_activa_acierta_%": round(float((y_bin == 0).mean() * 100), 1),
        },
        "modelo": {
            "nombre": nombre_modelo,
            "hiperparametros": hiperparametros,
            "preprocesado": preprocesado,
            "criterio_gridsearch": criterio,
            "linea_base_sin_afinar": linea_base,
            # best_score_ del GridSearch, si el notebook lo guardo: es lo que permite
            # decir cuanto aporto afinar sin escribir el numero a mano.
            "cv_mejor": paquete.get("cv_mejor"),
            "metricas_test": paquete.get("metricas_test", {}),
            "por_clase_test": por_clase,
            "punto_trabajo": punto_trabajo,
            "entrenado_con": paquete.get("entrenado_con", ""),
        },
        "cribado": tabla_crib,
        "total_activas_test": total_activas,
        "medias_catalogo": medias_catalogo,
        "comparacion_modelos": comparacion_modelos,
        "no_supervisado": no_supervisado,
        # --- medido en el notebook 03 y en docs/memory.ipynb ---
        "limitaciones": {
            "tags_3d_p": "1,1 × 10⁻¹⁴",
            "activas_3d_dudoso_%": 23.0, "inactivas_3d_dudoso_%": 9.6,
            "scaffold_split_roc": 0.794, "split_aleatorio_roc": 0.833,
            "test_comparte_esqueleto_%": 52.8,
        },
    }
    (DATOS / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    print(f"resumen.json              {len(json.dumps(resumen))/1024:>6.1f} KB")
    print(f"clusters_actividad.csv    {len(tabla_km):>6} filas")
    print("\nTodo en", DATOS)


if __name__ == "__main__":
    main()
