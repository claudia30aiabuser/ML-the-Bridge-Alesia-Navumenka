# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from comun import COLOR, cabecera, ent, grafico, num, pct, pie_de_pagina, ranking, resumen

r = resumen()
m = r["modelo"]
mt = m["metricas_test"]
pt = m["punto_trabajo"]
hp = m["hiperparametros"]
azar_pr = m["por_clase_test"]["Active"]["pr_auc_azar"]

cabecera("El modelo",
         "8 modelos supervisados comparados con validación cruzada, y por qué gana el que gana")

st.caption(f"El target es **binario**: `Active` frente a todo lo demás. "
           f"{r['target']['nota']}")

# --------------------------------------------------------------------------- #
st.subheader("Comparación: validación cruzada de 5 folds sobre train")

comp = r.get("comparacion_modelos", {})

# Cuanto aporto afinar los hiperparametros: la misma familia sin afinar esta en la tabla
# de los 8. Si preparar_datos.py no la encontro, esta frase no se enseña en vez de
# enseñar un numero inventado.
base = m.get("linea_base_sin_afinar")
metrica = comp.get("metrica_corta", "la métrica del criterio")
azar_comp = comp.get("azar", m["por_clase_test"]["Active"]["pr_auc_azar"])
cv_mejor = m.get("cv_mejor")

if base and cv_mejor is not None:
    delta = cv_mejor - base["valor"]
    veredicto = ("**y no mejoró nada**: la búsqueda se quedó donde ya estaba"
                 if abs(delta) < 0.002 else
                 f"y lo movió **{num(delta, 4)}**")
    base_txt = (f"En la misma validación cruzada el grid llegó a **{num(cv_mejor, 4)}** de "
                f"{metrica}, {veredicto}. `{base['modelo']}`, sin tocar ni un "
                f"hiperparámetro, ya daba **{num(base['valor'], 4)}**.")
elif base:
    base_txt = (f"En validación cruzada, `{base['modelo']}` sin tocar ningún "
                f"hiperparámetro daba **{num(base['valor'], 4)}** de {metrica}.")
else:
    base_txt = ""

if comp:
    valores = pd.Series(comp["valores"]).sort_values()
    desv = pd.Series(comp.get("desviaciones", {})).reindex(valores.index).fillna(0)
    colores = ["#5ec8f0"] * len(valores)
    colores[-1] = "#44BB99"          # el mejor

    fig = go.Figure(go.Bar(
        x=valores.values, y=valores.index, orientation="h", marker_color=colores,
        error_x=dict(type="data", array=desv.values, color="#cfd4dd", thickness=1.3, width=4),
        text=[num(v, 3) for v in valores.values], textposition="outside",
    ))
    fig.add_vline(x=azar_comp, line=dict(color="#f2a65a", dash="dash"),
                  annotation_text=f"azar ({num(azar_comp, 3)})", annotation_position="top")
    fig.update_layout(
        height=380,
        xaxis=dict(range=[0, (valores + desv).max() * 1.22], title=comp["metrica"]),
        margin=dict(l=10, r=60, t=40, b=10), showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cfd4dd"),
    )
    grafico(fig)

    mejor, peor = valores.index[-1], valores.index[0]
    dentro = valores[valores >= valores.max() - desv.loc[mejor]]
    activas_train = r["dataset"]["reparto"]["Active"] - r["total_activas_test"]

    # Un cociente entre dos ROC-AUC no dice nada, porque su suelo es 0,5 y no 0. Lo que
    # se puede comparar en las dos metricas es cuanto se separa cada modelo del azar.
    sobre_azar = (valores.iloc[-1] - azar_comp) / max(valores.iloc[0] - azar_comp, 1e-9)

    if len(dentro) > 1:
        empate = (f"Pero las barras de error son anchas: **{len(dentro)} modelos** caben "
                  f"dentro de una desviación del mejor. Con {ent(activas_train)} moléculas "
                  f"activas repartidas en 5 folds, la diferencia entre los de arriba "
                  f"**no es medible** con estos datos.")
    else:
        empate = (f"Y aquí el mejor **se separa de verdad**: ningún otro entra en una "
                  f"desviación de `{mejor}` ({num(valores.iloc[-1], 3)} ± "
                  f"{num(desv.loc[mejor], 3)}). Con esta métrica la elección no es un empate.")

    c1, c2 = st.columns(2)
    c1.markdown(f"""
    **Lo que se ve**

    Del peor (`{peor}`, {num(valores.iloc[0], 3)}) al mejor (`{mejor}`,
    {num(valores.iloc[-1], 3)}). Todos por encima del azar, que para esta métrica es
    {comp.get('azar_texto', 'su valor de referencia')} (**{num(azar_comp, 3)}**), y medido
    como distancia a ese azar el mejor saca **{num(sobre_azar, 1)} veces** lo que saca el peor.

    {empate}

    La decisión que importa es **qué familia de modelo**, no el ajuste fino.
    """)
    c2.markdown(f"""
    **El elegido**

    `{m['nombre']}` con `max_features={hp.get('max_features')}`,
    `min_samples_leaf={hp.get('min_samples_leaf')}` y
    `class_weight={hp.get('class_weight')}`, buscados con `GridSearchCV` sobre la misma
    validación cruzada de 5 folds.

    Criterio de la búsqueda: **{m['criterio_gridsearch']}**. No la accuracy: con un
    {pct(r['dataset']['reparto_%']['Active'])} de activas, la accuracy la gana un modelo que
    no mira la molécula. Las dos métricas que sí sirven están comparadas al final de la página.

    {base_txt}
    """)
else:
    st.warning("Falta `data/processed/04_comparacion_modelos.csv`: ejecuta el notebook 04.")

st.info(f"""
**Ni KNN ni SVM.** Con {r['dataset']['descriptores']} dimensiones, la distancia entre dos
moléculas cualesquiera se parece demasiado a la distancia entre otras dos, y los dos algoritmos
se basan en distancias. Además el SVM escala con el cubo del número de filas.
""")

st.divider()
# --------------------------------------------------------------------------- #
st.subheader(f"Resultado sobre el test: {ent(r['dataset']['test'])} moléculas que el modelo "
             "no había visto")

c1, c2, c3 = st.columns(3)
c1.metric("ROC-AUC", num(mt["ROC-AUC"], 4), "azar 0,5", delta_color="off")
c2.metric("PR-AUC de Active", num(mt["PR-AUC Active"], 4),
          f"azar {num(azar_pr, 3)} · ×{num(mt['PR-AUC Active'] / azar_pr, 1)}",
          delta_color="off")
c3.metric("Lo que prometía la CV", num(mt["PR-AUC en CV sobre train"], 4),
          f"{mt['PR-AUC Active'] - mt['PR-AUC en CV sobre train']:+.4f} en test".replace(".", ","),
          delta_color="off")

tabla = pd.DataFrame(m["por_clase_test"]).T
tabla.index.name = "clase"
tabla = tabla.rename(columns={"n": "moléculas", "roc_auc": "ROC-AUC",
                              "pr_auc": "PR-AUC", "pr_auc_azar": "PR-AUC al azar"})
tabla["veces mejor que el azar"] = (tabla["PR-AUC"] / tabla["PR-AUC al azar"]).round(2)
st.dataframe(tabla.style.format({"moléculas": "{:.0f}",
                                 "ROC-AUC": lambda v: num(v, 3),
                                 "PR-AUC": lambda v: num(v, 3),
                                 "PR-AUC al azar": lambda v: num(v, 3),
                                 "veces mejor que el azar": lambda v: num(v, 2) + "×"}),
             use_container_width=True)
st.caption("Las dos clases tienen **el mismo ROC-AUC**, y no es un error: con dos clases, "
           "ordenar las activas de más a menos probable es exactamente la misma información "
           "que ordenar las no activas de menos a más. Lo que sí cambia entre las dos filas "
           "es el PR-AUC, porque esa métrica solo mira la clase que se le pide.")

rk = ranking()
verdad = (rk["Activity"] == "Active").astype(int).to_numpy()
p = rk["p_active"].to_numpy()

izq, der = st.columns(2)
with izq:
    fpr, tpr, _ = roc_curve(verdad, p)
    f = go.Figure()
    f.add_trace(go.Scatter(x=fpr, y=tpr, line=dict(color=COLOR["Active"], width=2.5),
                           name=f"modelo (AUC {num(mt['ROC-AUC'], 3)})"))
    f.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color="#6b7280", dash="dash"),
                           name="azar"))
    f.update_layout(height=380, title="ROC de la clase Active",
                    xaxis_title="falsos positivos", yaxis_title="verdaderos positivos",
                    legend=dict(x=0.4, y=0.08), margin=dict(l=10, r=10, t=50, b=10),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#cfd4dd"))
    f.update_xaxes(gridcolor="#3c424e"); f.update_yaxes(gridcolor="#3c424e")
    grafico(f)

with der:
    prec, rec, _ = precision_recall_curve(verdad, p)
    f = go.Figure()
    f.add_trace(go.Scatter(x=rec, y=prec, line=dict(color=COLOR["Active"], width=2.5),
                           name=f"modelo (PR-AUC {num(mt['PR-AUC Active'], 3)})"))
    f.add_hline(y=azar_pr, line=dict(color="#6b7280", dash="dot"),
                annotation_text=f"azar ({num(azar_pr, 3)})")
    f.update_layout(height=380, title="Precision-recall de la clase Active",
                    xaxis_title="recall", yaxis_title="precision",
                    legend=dict(x=0.3, y=0.95), margin=dict(l=10, r=10, t=50, b=10),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#cfd4dd"))
    f.update_xaxes(gridcolor="#3c424e"); f.update_yaxes(gridcolor="#3c424e")
    grafico(f)

st.caption("Las dos curvas son del mismo modelo y de las mismas probabilidades. La ROC parece "
           "mucho mejor que la PR porque **cuenta los verdaderos negativos**, y aquí hay 20 "
           "moléculas no activas por cada activa: ordenarlas bien entre sí infla la ROC y no "
           "cambia nada para el laboratorio.")

st.divider()
# --------------------------------------------------------------------------- #
st.subheader("De probabilidades a decisiones: el umbral")

st.markdown(f"""
Las métricas de arriba miden **el orden**. Pero un laboratorio no quiere un orden, quiere una
lista: *«estas sí, estas no»*. Ahí entra el umbral, y la regla de serie de `predict()` —quedarse
con la clase más probable— **es una mala elección** cuando solo el {pct(azar_pr * 100)} de las
moléculas son activas: casi nunca hay nada más probable que «no activa».
""")

izq, der = st.columns(2)
with izq:
    st.markdown(f"""
    | | con `predict()` | con el umbral elegido |
    |---|---|---|
    | umbral | 0,5 | **{num(pt['umbral'], 4)}** |
    | moléculas señaladas | {ent(pt['senaladas_argmax'])} | **{ent(pt['senaladas'])}** |
    | activas encontradas | {pt['aciertos_argmax']} de {r['total_activas_test']} | **{pt['aciertos']} de {r['total_activas_test']}** |
    | recall de `Active` | {num(mt['recall Active (argmax)'], 3)} | **{num(pt['recall'], 3)}** |
    | precision de `Active` | {num(mt['precision Active (argmax)'], 3)} | **{num(pt['precision'], 3)}** |
    | ensayos por acierto | {num(pt['senaladas_argmax'] / pt['aciertos_argmax'], 1) if pt['aciertos_argmax'] else '—'} | **{num(pt['ensayos_por_acierto'], 1)}** |
    """)
with der:
    st.markdown(f"""
    **Es el mismo modelo y las mismas probabilidades.** Lo único que cambia es dónde se pone
    la raya.

    El umbral **no se eligió mirando el test**, que sería hacer trampa: se eligió con la
    validación cruzada sobre train, con una regla escrita antes de ver la tabla —*el recall
    más alto que todavía multiplica por 3 la tasa de acierto del azar*— y después se aplicó
    una sola vez aquí.

    En lenguaje de laboratorio: **{ent(pt['senaladas'])} moléculas son
    {num(pt['placas_de_96'], 1)} placas de 96 pocillos**, y dentro hay {pt['aciertos']} de las
    {r['total_activas_test']} activas del lote.
    """)

st.warning(f"""
**Lo que esto cuesta, dicho claro.** Con este umbral se escapan **{pt['perdidas']} activas** de
{r['total_activas_test']}. Subir el recall más exige señalar muchas más moléculas, y la
precision cae hacia el {pct(azar_pr * 100)} del azar: a partir de cierto punto el modelo deja
de aportar y se está ensayando el catálogo entero. La tabla completa de ese intercambio está en
el paso 11.3 del notebook.
""")

st.divider()
# --------------------------------------------------------------------------- #
st.subheader("Por qué no se mira la accuracy")

c1, c2, c3 = st.columns(3)
c1.metric("Accuracy de un modelo que dice «no activa» a todo",
          pct(r["target"]["siempre_no_activa_acierta_%"]))
c2.metric("Su balanced accuracy", "50,0 %", "no distingue nada", delta_color="off")
c3.metric("Su ROC-AUC", "0,500", "azar", delta_color="off")

st.markdown(f"""
Con el {pct(r['target']['siempre_no_activa_acierta_%'])} de una sola clase, la accuracy mide lo
desequilibrado que está el dataset, no lo bueno que es el modelo. Aquí se usan dos métricas que
no se dejan engañar:

| Métrica | Qué mide | Su referencia |
|---|---|---|
| **ROC-AUC** | si el modelo pone las activas por encima de las no activas | 0,5 = azar |
| **PR-AUC** | lo mismo, pero mirando solo **la cabeza del ranking** | la proporción de la clase ({num(azar_pr, 3)} aquí) |

Las dos se calculan sobre `predict_proba`, no sobre `predict`: lo que interesa no es la
etiqueta que pone el modelo, sino **el orden** en el que deja las moléculas. La etiqueta llega
después, con el umbral.
""")

pie_de_pagina("04_with_supervised_models.ipynb")
