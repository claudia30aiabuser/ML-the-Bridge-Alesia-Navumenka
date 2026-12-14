# -*- coding: utf-8 -*-
import streamlit as st

from comun import cabecera, num, pct, resumen

r = resumen()
lim = r["limitaciones"]
ns = r["no_supervisado"]

cabecera("Lo que el modelo no hace", "Las dos limitaciones que hay que decir en voz alta")

st.markdown(f"""
Un modelo con ROC-AUC de **{num(r['modelo']['metricas_test']['ROC-AUC'], 2)}** parece una buena
noticia. Antes de creérselo hay dos cosas que este proyecto encontró **midiendo**, no suponiendo.
""")

# --------------------------------------------------------------------------- #
st.subheader("1 · Parte de lo que aprende es «molécula rara», no «se une al receptor»")

st.error(f"""
Es la limitación más importante, y aparece por **tres caminos independientes**:

| Dónde salió | Qué dice |
|---|---|
| Notebook 03 | la etiqueta `tags_3d` está asociada a la clase: χ² con **p = {lim['tags_3d_p']}**. El **{pct(lim['activas_3d_dudoso_%'])}** de las activas tiene un 3D problemático, frente al **{pct(lim['inactivas_3d_dudoso_%'])}** de las inactivas |
| Notebook 05, PCA | las moléculas de 3D dudoso están **desplazadas** en el espacio de componentes (*d* = {num(ns['mejor_d_3d_componente'], 3)}), más que las propias activas (*d* = {num(ns['mejor_d_componente'], 3)}) |
| Notebook 05, DBSCAN | las moléculas que no encajan en ninguna zona densa tienen un **{pct(ns['dbscan_ruido_activas_%'])} de activas**, {num(ns['dbscan_ruido_enriquecimiento'], 1)} veces la media |
""")

st.info("""
**Se ve en la propia lista de candidatas.** La molécula que el modelo pone en el puesto 4
del test es **acetato de trifenilplomo** (CID 16682953), un compuesto organometálico de
plomo — y el ensayo efectivamente la dio activa. No es un ligando del receptor: es un
compuesto tóxico que altera la célula entera.
""")

st.markdown(f"""
**Qué significa.** El campo de fuerzas MMFF falla con metales de transición y valencias
poco comunes. Esos compuestos son químicamente raros — y en los ensayos de cribado masivo
los compuestos raros dan positivo más a menudo **por mecanismos que no son unirse a la
diana**: agregan, interfieren con la lectura del ensayo, o son tóxicos en general.

| Lo que **no** es | Lo que **sí** es |
|---|---|
| no es fuga de datos: `tags_3d` nunca entra como feature | es un **sesgo del dataset**, y el modelo lo aprende |
| no invalida el ROC-AUC de {num(r['modelo']['metricas_test']['ROC-AUC'], 2)} | sí cambia lo que se puede afirmar: el modelo encuentra **candidatas que merece la pena ensayar**, no necesariamente ligandos del 5-HT2A |

**La comprobación que falta:** reentrenar usando solo las 6.859 moléculas cuyo 3D salió
bien, y ver cuánto cae. Está anotada en el notebook 04.
""")

st.divider()
# --------------------------------------------------------------------------- #
st.subheader("2 · El split aleatorio es optimista para química")

c1, c2 = st.columns([3, 2])
with c1:
    st.markdown(f"""
    El reparto en train y test es **aleatorio**, que es lo estándar. En química tiene un
    problema: moléculas de la misma familia (mismo esqueleto, distinto sustituyente) caen
    unas en train y otras en test. El modelo reconoce el esqueleto y acierta sin haber
    aprendido nada general.

    El **{pct(lim['test_comparte_esqueleto_%'])}** de las moléculas de test comparte esqueleto de
    Murcko con alguna de train.

    Repartiendo por esqueleto (**scaffold split**), de forma que una familia entera caiga
    siempre del mismo lado, el ROC-AUC baja de **{num(lim['split_aleatorio_roc'], 3)}** a
    **{num(lim['scaffold_split_roc'], 3)}**.
    """)
with c2:
    st.metric("Split aleatorio", num(lim["split_aleatorio_roc"], 3))
    st.metric("Scaffold split", num(lim["scaffold_split_roc"], 3),
              "−" + num(lim["split_aleatorio_roc"] - lim["scaffold_split_roc"], 3))
    st.caption("El segundo es el número honesto si el modelo tiene que valer para "
               "química que no se parece a la del entrenamiento.")

st.divider()
# --------------------------------------------------------------------------- #
st.subheader("Qué haría después")

st.markdown("""
| Línea | Por qué |
|---|---|
| **Fingerprints de Morgan (ECFP4)** | describen la molécula por sus **subestructuras**, no por propiedades promedio. Es lo que se usa de verdad en cribado virtual, y suele ganar a los descriptores globales |
| **Validar con scaffold split desde el principio** | para que el número que se reporta sea el honesto, no el optimista |
| **Reentrenar solo con los 3D limpios** | para medir cuánto del rendimiento viene del sesgo de las moléculas raras |
| **Calibrar las probabilidades** | el umbral de trabajo ya está elegido con validación cruzada, y para ordenar y cortar eso basta. Lo que el modelo **no** puede decir es «esta molécula tiene un 70 % de probabilidad de ser activa»: para que ese número signifique eso haría falta `CalibratedClassifierCV` |
""")

st.divider()
st.subheader("En una frase")
k100 = [c for c in r["cribado"] if c["ensayadas"] == 100][0]
st.success(f"""
**Sí se puede predecir la actividad a partir de la estructura**, lo bastante bien como para
multiplicar por {num(k100['enriquecimiento'], 1)} la eficiencia de un cribado — pero parte de
esa capacidad viene de reconocer química rara, y el número honesto para moléculas nuevas de
verdad está más cerca de {num(lim['scaffold_split_roc'], 2)} que de
{num(r['modelo']['metricas_test']['ROC-AUC'], 2)}.
""")
