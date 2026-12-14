# -*- coding: utf-8 -*-
import plotly.graph_objects as go
import streamlit as st

from comun import COLOR, cabecera, curva, ent, grafico, num, pct, pie_de_pagina, ranking, resumen

r = resumen()
rk = ranking()
cv = curva()

TOTAL = len(rk)
ACTIVAS = r["total_activas_test"]
BASE = ACTIVAS / TOTAL

cabecera("¿Cuántos ensayos me ahorro?",
         f"Un lote de {ent(TOTAL)} moléculas con {ACTIVAS} activas dentro. "
         "El modelo no sabe cuáles son.")

st.markdown("""
El modelo ordena las moléculas de más a menos prometedora. La pregunta del laboratorio es
sencilla: **si solo puedo ensayar unas cuantas, ¿cuántas activas encuentro?**
""")

n = st.slider("Moléculas que se ensayan (las mejor puntuadas por el modelo)",
              min_value=10, max_value=600, value=100, step=10)

top = rk.head(n)
encontradas = int((top["Activity"] == "Active").sum())
acierto = encontradas / n * 100
azar = n * BASE

c1, c2, c3, c4 = st.columns(4)
c1.metric("Activas encontradas", encontradas, f"al azar: {azar:.0f}")
c2.metric("Acierto", pct(acierto, 0), f"azar: {pct(BASE*100)}")
c3.metric("Enriquecimiento", f"×{num(acierto / (BASE*100))}")
c4.metric("De todas las activas", pct(encontradas/ACTIVAS*100, 0), f"{encontradas} de {ACTIVAS}")

# --------------------------------------------------------------------------- #
fig = go.Figure()
fig.add_trace(go.Scatter(x=cv["ensayadas"], y=cv["% de las activas"],
                         line=dict(color=COLOR["Active"], width=2.5),
                         name="ordenando por el modelo"))
fig.add_trace(go.Scatter(x=cv["ensayadas"], y=cv["al azar"],
                         line=dict(color="#6b7280", dash="dash"),
                         name="ensayando al azar"))
fig.add_trace(go.Scatter(x=[0, ACTIVAS, TOTAL], y=[0, 100, 100],
                         line=dict(color="#4b5563", width=1),
                         name="modelo perfecto"))
fig.add_vline(x=n, line=dict(color="#f2a65a", width=2),
              annotation_text=f"{n} ensayos", annotation_position="top")
fig.update_layout(
    height=430,
    xaxis_title="moléculas ensayadas (ordenadas por el modelo)",
    yaxis_title="% de las activas encontrado",
    legend=dict(x=0.55, y=0.12),
    margin=dict(l=10, r=10, t=20, b=10),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#cfd4dd"),
)
fig.update_xaxes(gridcolor="#3c424e"); fig.update_yaxes(gridcolor="#3c424e")
grafico(fig)

st.caption("La distancia entre la línea azul y la gris discontinua es lo que aporta el modelo.")

st.divider()
# --------------------------------------------------------------------------- #
st.subheader("El presupuesto típico: 100 ensayos")

k100 = [c for c in r["cribado"] if c["ensayadas"] == 100][0]
k25 = [c for c in r["cribado"] if c["ensayadas"] == 25][0]

c1, c2 = st.columns([2, 3])
with c1:
    st.markdown(f"""
    | | Al azar | Con el modelo |
    |---|---|---|
    | Ensayos | 100 | 100 |
    | Activas encontradas | ~{round(BASE*100)} | **{k100['activas']}** |
    | Acierto | {pct(BASE*100)} | **{pct(k100['acierto_%'])}** |
    | De las {ACTIVAS} que hay | {pct(100 / TOTAL * 100)} | **{pct(k100['del_total_%'])}** |

    Y si el presupuesto fuera de solo **25 ensayos**, salen **{k25['activas']} activas**:
    {pct(k25['acierto_%'])} de acierto (**×{num(k25['enriquecimiento'], 2)}** el azar).
    """)
with c2:
    st.success(f"""
    **La frase para la presentación**

    Con el mismo presupuesto de laboratorio, el modelo encuentra **{k100['activas']} de las {ACTIVAS}
    moléculas activas** en vez de {round(BASE*100)}.

    Dicho al revés: para encontrar esas {k100['activas']} activas sin modelo habría que
    ensayar unas **{ent(k100['activas']/BASE)} moléculas** en vez de 100.
    """)

st.divider()
# --------------------------------------------------------------------------- #
st.subheader("Y si no hay un presupuesto fijo: el punto de trabajo del modelo")

pt = r["modelo"]["punto_trabajo"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Umbral elegido", num(pt["umbral"], 3))
c2.metric("Moléculas que señala", ent(pt["senaladas"]),
          f"{num(pt['placas_de_96'], 1)} placas de 96", delta_color="off")
c3.metric("Activas que encuentra", f"{pt['aciertos']} de {ACTIVAS}",
          f"recall {num(pt['recall'], 3)}", delta_color="off")
c4.metric("Ensayos por acierto", num(pt["ensayos_por_acierto"], 1),
          f"al azar: {num(1/BASE, 0)}", delta_color="off")

st.caption(f"Este umbral se eligió con la validación cruzada sobre train, no mirando el test. "
           f"Es la respuesta del modelo cuando nadie le dice cuántos ensayos hay: señala "
           f"{ent(pt['senaladas'])} moléculas y se le escapan {pt['perdidas']} activas. "
           f"Con `predict()` y su umbral de serie de 0,5 señalaría "
           f"{ent(pt['senaladas_argmax'])}.")

st.divider()
# --------------------------------------------------------------------------- #
st.subheader(f"Las {min(n, 50)} primeras de la lista")

mostrar = top.head(50).copy()
mostrar["Activity"] = mostrar["Activity"].map(
    {"Active": "✅ Active", "Inactive": "— Inactive"})
st.dataframe(
    mostrar.rename(columns={"p_active": "probabilidad", "Activity": "resultado real",
                            "canon_smiles": "SMILES", "tags_3d": "3D"}),
    use_container_width=True, hide_index=True,
    column_config={"probabilidad": st.column_config.ProgressColumn(
        "probabilidad", min_value=0.0, max_value=1.0, format="%.3f")},
)
st.caption(f"La columna «resultado real» es la respuesta del laboratorio, y el modelo no la vio: "
           f"estas {ent(TOTAL)} moléculas son el conjunto de test. La lista está ordenada por "
           f"probabilidad, que es lo único que el modelo decide: dónde cortar es la decisión "
           f"de arriba.")

pie_de_pagina("04_with_supervised_models.ipynb")
