# -*- coding: utf-8 -*-
import streamlit as st

from comun import cabecera, ent, num, pct, resumen

r = resumen()
d = r["dataset"]
k100 = [c for c in r["cribado"] if c["ensayadas"] == 100][0]

cabecera("¿Qué molécula merece la pena llevar al laboratorio?",
         "Proyecto final de Machine Learning · Alesia Navumenka")

st.markdown("""
Probar si una molécula se une a una diana biológica **cuesta dinero y tiempo**: hay que
tener el compuesto, montar el ensayo y medirlo. Un catálogo de química comercial tiene
cientos de miles de compuestos, y **casi ninguno funciona**.

Este proyecto responde a una pregunta concreta:

> ### ¿Se puede saber, solo a partir de la estructura de una molécula, si va a dar positivo en el ensayo?
""")

st.divider()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Moléculas analizadas", ent(d["moleculas"]))
c2.metric("Descriptores por molécula", d["descriptores"])
c3.metric("Activas", ent(d["reparto"]["Active"]), f"{pct(d['reparto_%']['Active'])} del total")
c4.metric("Si se ensaya al azar", pct(d["reparto_%"]["Active"]), "de acierto", delta_color="off")

st.divider()

izq, der = st.columns([3, 2])

with izq:
    st.subheader("La diana: el receptor 5-HT2A")
    st.markdown("""
    El **5-HT2A** es uno de los receptores de la serotonina. Está en el cerebro y participa
    en la percepción, el estado de ánimo y el sueño.

    | Por qué importa | |
    |---|---|
    | **Fármacos que actúan sobre él** | antipsicóticos (risperidona, quetiapina), antidepresivos |
    | **Efecto no deseado** | muchos compuestos se unen a él **sin que se busque**, y eso produce efectos secundarios |
    | **Por eso está en Tox21** | el programa mide miles de compuestos contra decenas de dianas para detectar justo eso |

    Los datos son **medidas reales de laboratorio**, no simulaciones: el ensayo
    **AID 1963587** del programa Tox21, descargado de PubChem.
    """)

with der:
    st.subheader("Lo que hace el modelo")
    st.markdown("""
    No inventa química. Hace una cosa muy concreta:

    **ordena el catálogo** de la molécula más prometedora a la menos prometedora.

    Con eso, el laboratorio ensaya primero las de arriba.
    """)
    st.success(f"""
    **El resultado, en una frase**

    Ensayando las **100 mejores** de un lote de {ent(d['test'])} moléculas se encuentran
    **{k100['activas']} activas** en vez de las {round(100 * d['reparto_%']['Active'] / 100)} que saldrían al azar.

    Es **{num(k100['enriquecimiento'])} veces** más eficiente.
    """)

st.divider()
st.subheader("Cómo está montado el proyecto")

st.markdown("""
| Paso | Qué se hizo | Dónde |
|---|---|---|
| **1. Datos** | descargar el ensayo de PubChem y limpiarlo | `01_load_clean.ipynb` |
| **2. Features** | convertir cada estructura en 224 números con RDKit | `02_chem_data_with_RDKit.ipynb` |
| **2b. Selección** | split, fuera las constantes y las muy correlacionadas: quedan 163 | `03_explore_before_train.ipynb` |
| **3. Modelos** | 8 modelos supervisados, pipeline, gridsearch y elección del umbral | `04_with_supervised_models.ipynb` |
| **4. No supervisado** | PCA y clustering: ¿tiene forma el espacio químico? | `05_with_nonsupervised.ipynb` |
""")
