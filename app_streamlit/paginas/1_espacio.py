# -*- coding: utf-8 -*-
"""El mapa del catalogo: la nube 3D de la PCA y la distribucion de cada descriptor.

Las cinco nubes son figuras ya dibujadas por el notebook 05 y guardadas en
docs/figuras/*.json. Esta pagina las carga y SOLO les ajusta como se ven (la forma de
la caja, el tamano de los puntos y el alto): no quita ni un dato. Las 7.671 moleculas
estan siempre dibujadas, extremos incluidos.
"""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from comun import (COLOR, cabecera, catalogo, clusters_actividad, ent, figura, grafico,
                   num, pct, pie_de_pagina, resumen)

r = resumen()
ns = r["no_supervisado"]
d = r["dataset"]

cabecera("El mapa del catálogo",
         f"{ent(d['moleculas'])} moléculas, {ns['descriptores']} descriptores, "
         f"reducidos a {ns['componentes_usadas']} ejes con PCA")

st.markdown(f"""
No se pueden dibujar {ns['descriptores']} dimensiones. El **análisis de componentes principales
(PCA)** busca las direcciones en las que las moléculas más se diferencian entre sí y las ordena:
la primera recoge el **{pct(ns['var_pc1'])}** de toda la variación, y las tres primeras
juntas el **{pct(ns['var_pc1a3'])}**.

Importante: la PCA **no mira el target**. Los ejes de este mapa se calcularon sin saber
qué moléculas son activas.
""")

st.caption(f"""
Y hay que decir la otra mitad de la frase: en 3 ejes se ve el {pct(ns['var_pc1a3'])} de la
variación, no toda. Para recoger el 50 % harían falta {ns['pcs_para_50']} componentes, y para el
95 % unas {ns['pcs_para_95']} de las {ns['componentes_totales']} posibles. Estos 3 ejes sirven
para **mirar**, no para resumir el catálogo.
""")

# --------------------------------------------------------------------------- #
#  Las cinco nubes
# --------------------------------------------------------------------------- #
VISTAS = {
    "Por resultado del ensayo": (
        "05_pca3d_actividad",
        "Las **activas (azul)** están repartidas por dentro de la nube. No forman isla: "
        "están algo desplazadas hacia el lado de las moléculas grandes, y poco más. "
        f"**Haz clic en `Inactive` en la leyenda** para apagar las {ent(d['reparto']['Inactive'])} "
        "grises y verlas solas.",
    ),
    "Por tamaño de la molécula": (
        "05_pca3d_molwt",
        f"El primer eje **es** el tamaño: su correlación con el peso molecular es de "
        f"**{num(ns['corr_pc1_molwt'], 2)}**. Por eso el color va de oscuro a claro siguiendo "
        "el eje PC1.",
    ),
    "Por calidad del cálculo 3D": (
        "05_pca3d_tags3d",
        "Las moléculas a las que el campo de fuerzas MMFF no supo poner coordenadas "
        "**ocupan su propia zona**. No es un fallo informático al azar: son moléculas "
        "químicamente raras, y en este ensayo la rareza química predice dar positivo.",
    ),
    "Grupos de K-Means": (
        "05_kmeans3d",
        f"K-Means con k={ns['k_elegido']} parte el catálogo **por tamaño**: ese es el eje que "
        "más variación tiene, así que es por donde corta. Los rombos blancos son los centros "
        "de cada grupo, y la tabla de abajo dice qué química hay en cada uno.",
    ),
    "Grupos de DBSCAN": (
        "05_dbscan3d",
        f"DBSCAN busca zonas densas en vez de centros. Encuentra **{ns['dbscan_grupos']} "
        f"grupos** y un **{pct(ns['dbscan_ruido_%'])} de moléculas de periferia** (gris) que no "
        "encajan en ninguna parte. Esas son las interesantes.",
    ),
}


SUPER = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def cifra(x, decimales=3):
    """Como num(), pero en notacion cientifica cuando el valor se desmadra.

    `Ipc` llega a 3,6 x 10^25: escrito entero son 26 digitos que revientan la tabla.
    """
    x = float(x)
    if x != 0 and (abs(x) >= 1e7 or abs(x) < 1e-4):
        mantisa, exponente = f"{x:.3e}".split("e")
        return f"{num(float(mantisa), 3)} × 10{str(int(exponente)).translate(SUPER)}"
    return num(x, decimales)


@st.cache_data
def extremas(p=0.005):
    """Las moleculas que se salen de la banda central en alguna de las 3 componentes."""
    cat = catalogo()
    pcs = cat[["PC1", "PC2", "PC3"]]
    fuera = ((pcs < pcs.quantile(p)) | (pcs > pcs.quantile(1 - p))).any(axis=1)
    return cat.loc[fuera, ["CID", "Activity", "PC1", "PC2", "PC3"]]


N_EXTREMAS = len(extremas())

vista = st.radio("Qué se colorea", list(VISTAS), horizontal=True, label_visibility="collapsed")
nombre, explicacion = VISTAS[vista]

c1, c2, c3, c4 = st.columns([1.2, 1.1, 1.9, 1.3])
proporcional = c1.toggle(
    "Ejes proporcionales", value=True,
    help="Cada eje mide en pantalla lo que mide en los datos. Apagado, los tres ejes salen "
         "igual de largos (una caja cúbica) y PC2 queda estirado ×1,9 respecto a PC1: las "
         "distancias del dibujo dejan de ser reales.")
resaltar = c2.toggle(
    "Resaltar extremos", value=True,
    help="Las trazas de fondo se dibujan con puntos de 2 px al 25-30 % de opacidad, así que "
         "una molécula sola en su rincón casi no se ve. Esto les sube el tamaño y la opacidad.")
marcar = c3.toggle(
    f"Marcar las {ent(N_EXTREMAS)} más extremas", value=False,
    help="Rombos naranjas sobre las moléculas que se salen del 99 % central en algún eje. "
         "Pasa el ratón por encima para ver su CID.")
alto = c4.slider("Alto del gráfico", 600, 1100, 780, 50, format="%d px",
                 help="Lo alto que se dibuja la nube, en píxeles. No cambia los datos: "
                      "con más alto se separan los puntos y se distinguen mejor los extremos.")

# go.Figure(...) hace una copia: la original vive en la cache de figura() y no se toca.
fig = go.Figure(figura(nombre))

if proporcional:
    fig.update_layout(scene_aspectmode="data")

if resaltar:
    for traza in fig.data:
        m = getattr(traza, "marker", None)
        if m is None:
            continue
        if isinstance(m.size, (int, float)) and m.size < 3:
            m.size = m.size * 2.2
        if isinstance(m.opacity, (int, float)) and m.opacity < 0.5:
            m.opacity = min(m.opacity * 2.5, 0.9)

if marcar:
    ext = extremas()
    fig.add_trace(go.Scatter3d(
        x=ext["PC1"], y=ext["PC2"], z=ext["PC3"], mode="markers",
        name=f"fuera del 99 % ({len(ext):,})",
        marker=dict(color="#eb6834", size=5, symbol="diamond-open", line=dict(width=0)),
        customdata=np.stack([ext["CID"].to_numpy(), ext["Activity"].to_numpy()], axis=1),
        hovertemplate="<b>CID %{customdata[0]}</b> · %{customdata[1]}"
                      "<br>PC1 %{x:.1f} · PC2 %{y:.1f} · PC3 %{z:.1f}"
                      "<extra>extremo</extra>",
    ))

fig.update_layout(height=alto)
grafico(fig)
st.caption("Arrastra para girar · rueda para acercar · clic en la leyenda para encender y apagar "
           "grupos. **Aquí no se recorta nada**: las "
           f"{ent(d['moleculas'])} moléculas están siempre dibujadas, por lejos que se vayan.")
st.info(explicacion)

# --------------------------------------------------------------------------- #
#  Lo que contesta el mapa
# --------------------------------------------------------------------------- #
st.divider()
st.subheader("Lo que contesta este mapa")

c1, c2 = st.columns(2)
with c1:
    st.markdown(f"""
    **¿Se agrupan solas las moléculas?**

    **No.** Ni la inercia tiene codo ni la silueta pasa de
    **{num(ns['silueta_k_elegido'], 3)}** (con k={ns['k_elegido']}, el mejor de los que se
    probaron). Por debajo de 0,5 los grupos son cortes de una nube continua, no familias
    separadas.

    El espacio químico de este catálogo es **un continuo**.
    """)
with c2:
    st.markdown(f"""
    **¿Coinciden esos grupos con la actividad?**

    **Tampoco.** El índice ARI entre los grupos y las clases vale
    **{num(ns['ari_kmeans_activity'], 3)}**, y un reparto al azar da
    **{num(ns['ari_azar'], 3)}**: los dos caben dentro del ±0,01 que es el ruido de esta
    medida, así que el primero no es «un poco de relación», es ninguna.

    Agrupar no sustituye al modelo: hace falta aprendizaje **supervisado**.
    """)

st.dataframe(
    clusters_actividad().rename(columns={"% Active": "% de activas"}),
    use_container_width=True,
)
st.caption("Las dos primeras columnas son el resultado del ensayo, y el clustering no lo vio: "
           "los grupos salen solo de la geometría de los descriptores. Por eso la columna "
           "«% de activas» es una comprobación, no algo que el algoritmo haya buscado.")

st.success(f"""
**Pero hay un detalle que sí dice algo.** Las moléculas que DBSCAN deja fuera de todo grupo
—las raras, las que están solas en su rincón— tienen un **{pct(ns['dbscan_ruido_activas_%'])} de
activas**, **{num(ns['dbscan_ruido_enriquecimiento'], 2)} veces** la media del catálogo.

En este ensayo, **ser una molécula rara predice dar positivo** — y no por unirse al receptor,
sino por agregación, interferencia con la lectura del ensayo o toxicidad general. Es el sesgo
más importante del proyecto, y aparece por tres caminos independientes: la etiqueta `tags_3d`,
la posición en estas componentes y este ruido de DBSCAN.
""")

# --------------------------------------------------------------------------- #
#  Las distribuciones, descriptor a descriptor
# --------------------------------------------------------------------------- #
st.divider()
st.subheader("La distribución de cada descriptor")

cat = catalogo()
NO_NUMERICAS = ("CID", "canon_smiles", "Activity", "tags_3d")
COLUMNAS = [c for c in cat.columns if c not in NO_NUMERICAS]
N_DESCRIPTORES = len([c for c in COLUMNAS if not c.startswith("PC")])

st.markdown(f"""
Las **{ent(len(cat))} moléculas** con los **{N_DESCRIPTORES} descriptores que ve el modelo**,
más las 3 componentes. Elige una columna y mira cómo se reparte el catálogo entero.
**Ningún eje va recortado**: lo que se ve es el rango completo.
""")

c1, c2, c3, c4 = st.columns([2.4, 1, 1, 1.4])
desc = c1.selectbox("Descriptor", COLUMNAS,
                    index=COLUMNAS.index("MolWt") if "MolWt" in COLUMNAS else 0,
                    label_visibility="collapsed")
log_y = c2.toggle("Log en Y", value=True,
                  help="Casi todas las columnas `fr_*` valen 0 en más del 95 % de las "
                       "moléculas: sin escala logarítmica solo se ve la primera barra.")
log_x = c3.toggle("Log en X", value=False,
                  help="Para las de cola muy larga, como `Ipc`. Los valores ≤ 0 no se pueden "
                       "dibujar en escala logarítmica y se quedan fuera; abajo se dice cuántos.")
por_clase = c4.toggle("Separar por clase", value=False)

v = cat[desc].astype("float64")

fig_h = go.Figure()
if por_clase:
    for clase in ("Inactive", "Active"):
        fig_h.add_trace(go.Histogram(x=v[cat["Activity"] == clase], name=clase, nbinsx=70,
                                     marker_color=COLOR[clase], opacity=0.75))
    fig_h.update_layout(barmode="overlay")
else:
    fig_h.add_trace(go.Histogram(x=v, nbinsx=70, marker_color=COLOR["Active"],
                                 showlegend=False))
fig_h.update_layout(
    height=380, bargap=0.02,
    xaxis=dict(title=desc, type="log" if log_x else "linear"),
    yaxis=dict(title="moléculas", type="log" if log_y else "linear"),
    margin=dict(l=10, r=10, t=30, b=10),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#cfd4dd"),
    legend=dict(x=0.99, y=0.99, xanchor="right"),
)
grafico(fig_h)

no_positivos = int((v <= 0).sum())
if log_x and no_positivos:
    st.warning(f"Con el eje X en logarítmica se quedan fuera **{ent(no_positivos)} moléculas** "
               f"({pct(no_positivos / len(v) * 100)}) con `{desc}` ≤ 0, porque el logaritmo no "
               "existe ahí. Apaga el log para verlas.")

ceros = int((v == 0).sum())
c1, c2 = st.columns([3, 2])
with c1:
    st.markdown(f"""
    | | |
    |---|---|
    | **mínimo** | {cifra(v.min())} |
    | **máximo** | {cifra(v.max())} |
    | **media** | {cifra(v.mean())} |
    | **mediana** | {cifra(v.median())} |
    | **asimetría** | {num(v.skew(), 2)} |
    | **a cero** | {ent(ceros)} moléculas ({pct(ceros / len(v) * 100)}) |
    """)
with c2:
    extremo = st.radio("Qué punta", ["Las 10 más altas", "Las 10 más bajas"],
                       label_visibility="collapsed")
    tabla = cat.nlargest(10, desc) if extremo.endswith("altas") else cat.nsmallest(10, desc)
    st.dataframe(
        tabla[["CID", "Activity", desc]].rename(columns={"Activity": "ensayo"}),
        use_container_width=True, hide_index=True,
    )

st.caption(f"La tabla es la punta de la distribución de `{desc}`: esas son, literalmente, las "
           "moléculas que estiran el eje. El `CID` es su número de catálogo en PubChem, "
           "por si quieres ir a mirarlas.")

pie_de_pagina("05_with_nonsupervised.ipynb")
