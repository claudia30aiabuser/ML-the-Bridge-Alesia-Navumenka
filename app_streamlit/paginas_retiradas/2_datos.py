# -*- coding: utf-8 -*-
import plotly.graph_objects as go
import streamlit as st

from comun import CLASES, COLOR, cabecera, ent, grafico, pct, pie_de_pagina, resumen

r = resumen()
d = r["dataset"]

cabecera("De una estructura química a 224 números",
         f"RDKit calcula 224; el modelo acaba mirando {d['descriptores']}. "
         "Lo que ve no es una molécula: es una fila de una tabla")

izq, der = st.columns([2, 3])

with izq:
    st.subheader("De dónde salen")
    st.markdown(f"""
    | | |
    |---|---|
    | **Ensayo** | {d['ensayo']} |
    | **Fuente** | PubChem (programa Tox21, NIH) |
    | **Qué es cada fila** | una molécula medida en el laboratorio |
    | **Target** | `Activity`, con **2 clases**: `Active` frente a `Inactive` |
    | **Lo que devuelve el modelo** | no una clase, sino la **probabilidad** de que la molécula sea `Active` |
    | **Moléculas** | {ent(d['moleculas'])} |
    | **Train / test** | {ent(d['train'])} / {ent(d['test'])}, con el reparto de clases mantenido |
    """)

with der:
    st.subheader("Y el problema que traen")
    fig = go.Figure()
    for c in CLASES:
        fig.add_trace(go.Bar(
            x=[d["reparto"][c]], y=[c], orientation="h", name=c,
            marker_color=COLOR[c],
            text=[f"{ent(d['reparto'][c])} · {pct(d['reparto_%'][c])}"],
            textposition="outside",
        ))
    fig.update_layout(
        height=260, showlegend=False, barmode="stack",
        xaxis=dict(range=[0, d["reparto"]["Inactive"] * 1.25], title="moléculas"),
        yaxis=dict(categoryorder="array", categoryarray=CLASES),
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cfd4dd"),
    )
    grafico(fig)
    st.warning(f"""
    **Solo el {pct(d['reparto_%']['Active'])} de las moléculas son activas.**
    Un modelo que dijera «no activa» a todas acertaría el
    **{pct(r['target']['siempre_no_activa_acierta_%'])}** de las veces y no serviría para nada.
    Por eso aquí **la accuracy no se usa**.
    """)

st.divider()
st.subheader("Los 224 descriptores que calcula RDKit")

st.markdown("""
Un SMILES (`CN1C(=S)CN=C(c2ccccc2)c2cc(Cl)ccc21`) es texto, y un modelo no lee texto.
**RDKit** convierte cada estructura en números que describen la molécula:
""")

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("""
    **Tamaño y forma** · ~40
    - `MolWt` — peso molecular
    - `HeavyAtomCount` — átomos sin contar hidrógenos
    - `RingCount`, `NumAromaticRings`
    - `LabuteASA` — superficie accesible
    """)
with c2:
    st.markdown("""
    **Propiedades físicas** · ~90
    - `MolLogP` — grasa frente a agua
    - `TPSA` — superficie polar
    - `NumHDonors` / `NumHAcceptors`
    - `qed` — parecido a un fármaco (0 a 1)
    """)
with c3:
    st.markdown("""
    **Grupos funcionales** · 85
    - `fr_benzene`, `fr_phenol`, `fr_ketone`…
    - cuentan cuántas veces aparece
      cada grupo químico concreto
    """)

st.info("""
**Y 11 descriptores en 3D**, que son los caros: para calcularlos hay que generar la
geometría de la molécula en el espacio. Se probaron **8 confórmeros** por molécula y se
guardó el de menor energía, junto con una etiqueta (`tags_3d`) de cómo había salido el
cálculo. Esa etiqueta resultó ser importante — está en la página de límites.
""")

st.divider()
st.subheader("Qué NO ve el modelo")

st.markdown(f"""
De los 224, el modelo acaba mirando **{d['descriptores']}**. Se quedan fuera dos cosas distintas.

**1 · Lo que no es química de la molécula:**

| Columna | Por qué se deja fuera |
|---|---|
| `CID` | es el número de catálogo de PubChem. Si entrara, el modelo podría memorizar identificadores en vez de aprender química |
| `canon_smiles` | la estructura en texto: de ahí salieron los descriptores, el texto en sí no es un número |
| `tags_3d` | dice **cómo se calculó** el 3D, no cómo es la molécula. Es información del proceso, no del compuesto |

**2 · Lo que sobra por redundante**, decidido mirando **solo el train**:

| Criterio | Cuántas | Ejemplos |
|---|---|---|
| columnas constantes (el mismo valor en las 7.671 moléculas) | 2 | `SMR_VSA8`, `SlogP_VSA9` |
| columnas que correlacionan **≥ 0,8** con otra anterior | 59 | toda la familia `Chi`, `ExactMolWt`, `HeavyAtomMolWt`, `LabuteASA`, `BertzCT`, `NumAromaticRings` |

Hay muchas formas de medir el tamaño de una molécula —`MolWt`, `HeavyAtomCount`, `LabuteASA`,
`Chi0`, `NumValenceElectrons`— y todas dicen casi lo mismo: correlacionan por encima de 0,99.
El filtro se queda con **una de cada grupo**. Después del descarte, la pareja de descriptores más
parecida que queda está en **0,797**.
""")

pie_de_pagina("02_chem_data_with_RDKit.ipynb")
