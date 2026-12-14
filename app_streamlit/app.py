# -*- coding: utf-8 -*-
"""
Proyecto final de Machine Learning · The Bridge
Cribado virtual de moléculas sobre el receptor 5-HT2A.

Arrancar desde la raíz del repositorio:

    streamlit run app_streamlit/app.py

Esqueleto hecho por Claude el 26/11/2026. Los datos que enseña salen de
`app_streamlit/datos/`, que genera `preparar_datos.py`.
"""
import streamlit as st

st.set_page_config(
    page_title="Cribado virtual · 5-HT2A",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Las paginas se declaran UNA A UNA: la carpeta se llama `paginas/` y no `pages/`, asi
# que Streamlit no descubre nada solo. Lo que no este en esta lista no existe para la app.
#
# `url_path` se pasa a proposito: sin el, la direccion sale del nombre del fichero, y al
# renumerarlos (3_espacio -> 1_espacio) se habrian roto los enlaces /espacio y /predictor.
#
# Las otras cinco paginas del proyecto estan en `paginas_retiradas/`, con su README.
PAGINAS = [
    st.Page("paginas/1_espacio.py",   title="El espacio químico",  icon=":material/scatter_plot:",
            url_path="espacio",   default=True),
    st.Page("paginas/2_predictor.py", title="Probar una molécula", icon=":material/science:",
            url_path="predictor"),
]

with st.sidebar:
    st.markdown("### 🧪 Cribado virtual")
    st.caption("Receptor **5-HT2A** · ensayo AID 1963587 de Tox21")

st.navigation(PAGINAS).run()

with st.sidebar:
    st.divider()
    st.caption("Alesia Navumenka · The Bridge · Proyecto final de ML · noviembre 2026")
