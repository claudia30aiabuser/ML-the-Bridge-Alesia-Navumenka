# -*- coding: utf-8 -*-
"""Cosas que usan todas las páginas: rutas, carga de datos con caché y colores."""
import json
from pathlib import Path

import pandas as pd
import plotly.io as pio
import streamlit as st

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
DATOS = AQUI / "datos"
FIGURAS = RAIZ / "docs" / "figuras"

# El target es binario en todo el proyecto: Active (1) frente a todo lo demas (0).
# Las paginas que necesitan las clases del modelo ENTRENADO las leen del .pkl
# (paquete["clases"]) y no de aqui, para que no se puedan desincronizar.
CLASES = ["Inactive", "Active"]        # hoy solo lo usa una pagina de paginas_retiradas/
COLOR = {"Inactive": "#8f98ab", "Active": "#5ec8f0"}


# --------------------------------------------------------------------------- #
#  Carga de datos. @st.cache_data hace que el fichero se lea UNA vez por sesión
#  y no en cada clic: si no, Streamlit vuelve a ejecutar el script entero.
# --------------------------------------------------------------------------- #
@st.cache_data
def resumen():
    return json.loads((DATOS / "resumen.json").read_text(encoding="utf-8"))


@st.cache_data
def ranking():
    return pd.read_csv(DATOS / "ranking_test.csv")


@st.cache_data
def curva():
    # solo la usa 5_cribado.py, que esta en paginas_retiradas/. Se queda para que
    # volver a enchufar esa pagina sea mover el fichero y nada mas.
    return pd.read_csv(DATOS / "curva_enriquecimiento.csv")


@st.cache_data
def catalogo():
    """Las 7.671 moleculas con sus 163 descriptores y las 3 componentes de la PCA.

    Parquet de 2 MB con zstd: se lee una vez por sesion y de ahi salen todos los
    histogramas de la pagina del espacio quimico, sin recalcular nada.
    """
    return pd.read_parquet(DATOS / "catalogo.parquet")


@st.cache_data
def clusters_actividad():
    return pd.read_csv(DATOS / "clusters_actividad.csv", index_col=0)


@st.cache_data
def figura(nombre):
    """Una figura 3D guardada por el notebook 05. Trae su tema dentro."""
    return pio.read_json(FIGURAS / f"{nombre}.json")


@st.cache_resource
def modelo(fichero="final_model.pkl"):
    """@st.cache_resource y no cache_data: un modelo no se serializa, se comparte.

    El .pkl trae su propio contrato: 'columnas' (163, en orden), 'clases' (las 2 del
    modelo) y 'umbral' (el punto de trabajo elegido en el paso 11.3 del notebook 04).
    Se lee de ahi y no de una lista escrita a mano, para que no se desincronice.
    """
    import joblib
    return joblib.load(RAIZ / "models" / fichero)


def umbral(paquete, por_defecto=0.5):
    """El punto de trabajo del modelo. Sin el, predict() usaria 0,5, que con un 4,6 %
    de activas señala 4 moleculas de 1.535."""
    return float(paquete.get("umbral", por_defecto))


# --------------------------------------------------------------------------- #
#  Números en español: 7.671 y 4,6 — no 7,671 ni 4.6
# --------------------------------------------------------------------------- #
def ent(n):
    """1535 -> '1.535'"""
    return f"{int(n):,}".replace(",", ".")


def num(x, decimales=1):
    """1535.27 -> '1.535,3'"""
    s = f"{float(x):,.{decimales}f}"
    return s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def pct(x, decimales=1):
    """4.56 -> '4,6 %'"""
    return num(x, decimales) + " %"


# --------------------------------------------------------------------------- #
#  Trocitos de interfaz que se repiten
# --------------------------------------------------------------------------- #
def cabecera(titulo, subtitulo=None):
    st.title(titulo)
    if subtitulo:
        st.caption(subtitulo)


def pie_de_pagina(notebook):
    st.divider()
    st.caption(f"Las cifras de esta página salen de `notebooks/{notebook}`, "
               f"ejecutado sobre el dataset completo.")


def grafico(fig, **kwargs):
    """Todas las figuras con el mismo ancho y sin la barra de plotly de serie."""
    st.plotly_chart(fig, use_container_width=True,
                    config={"displaylogo": False}, **kwargs)
