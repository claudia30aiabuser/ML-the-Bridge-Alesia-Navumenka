# -*- coding: utf-8 -*-
"""Predicción en vivo sobre un SMILES que escriba el usuario."""
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from comun import COLOR, DATOS, RAIZ, cabecera, ent, grafico, modelo, num, pct, ranking, resumen, umbral

sys.path.insert(0, str(RAIZ / "src"))

cabecera("Probar una molécula",
         "Escribe un SMILES y el modelo lo puntúa. Calcula los descriptores de RDKit en el momento "
         "y se queda con los que el modelo mira.")

EJEMPLOS = {
    "— escribe tú —": "",
    "🔬 Análogo inventado de la clozapina — NO está en el dataset":
        "CCN1CCN(CC1)C1=Nc2cc(Cl)ccc2Nc2ccccc21",
    "✅ Activa real, la nº 1 del ranking (CID 27020)":
        "O=C1OC2(c3ccccc31)c1cc(Br)c(O)c(Br)c1Oc1c2cc(Br)c(O)c1Br",
    "✅ Activa real, la nº 2 del ranking (CID 166589)":
        "CCCN[C@H]1CCc2nc(N)sc2C1.Cl.Cl.O",
    "Risperidona — antipsicótico (el ensayo la dio Inactive)":
        "CC1=C(C(=O)N2CCCCC2=N1)CCN1CCC(CC1)c1noc2cc(F)ccc12",
    "Clozapina — antipsicótico (Inactive)":
        "CN1CCN(CC1)C1=Nc2cc(Cl)ccc2Nc2ccccc21",
    "Quetiapina — antipsicótico (Inactive)":
        "OCCOCCN1CCN(CC1)C1=Nc2ccccc2Sc2ccccc12",
    "Cafeína — control (Inactive)": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "Aspirina — control (Inactive)": "CC(=O)Oc1ccccc1C(=O)O",
}


@st.cache_data
def smiles_dataset():
    return pd.read_csv(DATOS / "smiles_dataset.csv")


@st.cache_data(show_spinner=False)
def calcular(smiles, columnas):
    from descriptores import fila_para_modelo
    return fila_para_modelo(smiles, list(columnas))


def dibujo(smiles):
    """SVG de la molécula, hecho elástico para que se adapte al ancho de la columna."""
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    mol = Chem.MolFromSmiles(smiles)
    d = rdMolDraw2D.MolDraw2DSVG(420, 280)
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()
    svg = d.GetDrawingText()
    # RDKit escribe el tamaño en píxeles fijos; con el viewBox ya puesto basta con
    # quitarlo para que el SVG se estire hasta el ancho disponible y no se desborde.
    return (svg.replace("width='420px'", "width='100%'")
               .replace("height='280px'", "height='auto'"))


# --------------------------------------------------------------------------- #
elegido = st.selectbox("Ejemplos", list(EJEMPLOS))
smiles = st.text_input("SMILES", value=EJEMPLOS[elegido],
                       placeholder="CC(=O)Oc1ccccc1C(=O)O")

if not smiles.strip():
    st.info("Elige un ejemplo de la lista o pega un SMILES para empezar.")
    st.stop()

paquete = modelo("final_model.pkl")
with st.spinner("Calculando descriptores (incluye generar 8 confórmeros en 3D)…"):
    fila, info = calcular(smiles.strip(), tuple(paquete["columnas"]))

if fila is None:
    st.error(info["error"])
    st.stop()

# Las clases y el umbral salen del propio .pkl, no de una lista escrita a mano:
# asi la pagina no puede desincronizarse del modelo que esta cargando.
clases_modelo = paquete["clases"]            # ["Inactive", "Active"]
UMBRAL = umbral(paquete)

proba = paquete["pipeline"].predict_proba(fila)[0]
p_active = float(proba[clases_modelo.index("Active")])
senalada = p_active >= UMBRAL

# ¿está en el dataset? -> el modelo final se entrenó con train + test
conocidas = smiles_dataset()
coincide = conocidas[conocidas["canon_smiles"] == info["canon_smiles"]]

# posición que ocuparía en el lote de test
rk = ranking()
mejores = int((rk["p_active"] >= p_active).sum())
percentil = mejores / len(rk) * 100

# --------------------------------------------------------------------------- #
izq, der = st.columns([2, 3])

with izq:
    st.markdown(f'<div style="background:#ffffff;border-radius:8px;padding:6px">{dibujo(info["canon_smiles"])}</div>',
                unsafe_allow_html=True)
    st.caption(f"`{info['canon_smiles']}`")

with der:
    st.metric("Probabilidad de ser activa", pct(p_active * 100),
              f"la media del catálogo es {pct(resumen()['dataset']['reparto_%']['Active'])}",
              delta_color="off")

    # La decisión, que es lo que un laboratorio necesita: por encima del umbral
    # elegido en el paso 11.3 del notebook 04, la molécula entra en la placa.
    if senalada:
        st.success(f"**Entra en la placa.** Está por encima del umbral de trabajo "
                   f"({num(UMBRAL, 3)}), que es donde el modelo decide a quién señalar.")
    else:
        st.info(f"**No entra en la placa.** El umbral de trabajo es {num(UMBRAL, 3)} "
                f"y esta molécula se queda en {num(p_active, 3)}.")

    fig = go.Figure()
    for i, c in enumerate(clases_modelo):
        fig.add_trace(go.Bar(x=[proba[i]], y=[c], orientation="h", marker_color=COLOR[c],
                             text=[pct(proba[i] * 100)], textposition="outside",
                             showlegend=False))
    fig.update_layout(height=190, xaxis=dict(range=[0, 1.15], showticklabels=False),
                      yaxis=dict(categoryorder="array", categoryarray=clases_modelo),
                      margin=dict(l=10, r=10, t=5, b=5),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#cfd4dd"))
    grafico(fig)

    if percentil <= 2:
        st.success(f"**Entraría en el {pct(percentil)} mejor** del lote de test "
                   f"(puesto {mejores} de {ent(len(rk))}). Es de las que se ensayarían.")
    elif percentil <= 20:
        st.info(f"Quedaría en el **{pct(percentil, 0)} mejor** del lote "
                f"(puesto {mejores} de {ent(len(rk))}).")
    else:
        st.warning(f"Quedaría en el puesto **{mejores} de {ent(len(rk))}**: "
                   f"el modelo no la pondría en la lista de ensayos.")

# --------------------------------------------------------------------------- #
if len(coincide):
    fila_conocida = coincide.iloc[0]
    st.error(f"""
    ⚠️ **Esta molécula está en el dataset** (CID {int(fila_conocida['CID'])}), y el modelo final
    se entrenó con todas las {ent(resumen()['dataset']['moleculas'])}. Así que no es una
    predicción sobre algo nuevo: es un recuerdo.

    **Lo que midió el laboratorio: `{fila_conocida['Activity']}`.**
    """)
else:
    st.caption("Esta molécula no está en el dataset: el modelo no la había visto nunca.")

st.divider()
# --------------------------------------------------------------------------- #
c1, c2 = st.columns([3, 2])

with c1:
    st.subheader("Los descriptores que más pesan en el modelo")
    medias = resumen()["medias_catalogo"]
    v = fila.iloc[0]
    # solo los que el modelo ve de verdad: si resumen.json y el .pkl se desincronizan,
    # la tabla sale mas corta en vez de reventar con un KeyError
    cols = [c for c in medias if c in fila.columns]
    tabla = pd.DataFrame({
        "descriptor": cols,
        "esta molécula": [round(float(v[c]), 2) for c in cols],
        "media del catálogo": [medias[c] for c in cols],
    })
    st.dataframe(tabla, use_container_width=True, hide_index=True)

with c2:
    st.subheader("Cómo se calculó")
    st.markdown(f"""
    | | |
    |---|---|
    | Descriptores que mira el modelo | **{len(paquete['columnas'])}** |
    | Sin calcular | {len(info['columnas_sin_calcular'])} |
    | Huecos (NaN, los rellena el `KNNImputer` con las {paquete['pipeline'].named_steps['imputar'].n_neighbors} moléculas más parecidas) | {info['nan']} |
    | Átomos pesados | {info['n_atomos']} |
    | Geometría 3D | `{info['tags_3d']}` |
    """)
    if info["tags_3d"] != "mmff":
        st.warning(f"""
        El 3D de esta molécula salió como `{info['tags_3d']}`, no `mmff`.
        En el dataset, las moléculas con ese problema dan positivo más a menudo — pero por
        ser químicamente raras, no por unirse al receptor. **Mira la predicción con
        desconfianza.** El sesgo está medido en la página del espacio químico.
        """)

st.divider()
st.caption("""
⚠️ Esto no es un diagnóstico. El modelo **ordena** moléculas: su «0,7» significa «más
prometedora que casi todas las demás», no «70 % de probabilidad de ser activa» — las
probabilidades no están calibradas. Lo que vale es la posición en la lista.
""")
