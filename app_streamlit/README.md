# App de Streamlit — Cribado virtual 5-HT2A

Herramienta de dos apartados:

1. **El espacio químico** — el catálogo entero en 3 ejes, con cinco maneras de colorearlo, y
   la distribución de cualquiera de los 163 descriptores.
2. **Probar una molécula** — pegas un SMILES y el modelo lo puntúa, calculando los
   descriptores de RDKit en el momento.

> Esqueleto hecho por **Claude el 26/11/2026**, puesto al dia el **29/11/2026** (target
> binario y RandomForest) y reducido a dos apartados el **30/11/2026**, cuando la
> presentación del proyecto dejó de hacerse con la app. Las otras cinco páginas están
> enteras en `paginas_retiradas/`, con su README. El contenido sale de los notebooks.

## Arrancarla

Desde la **raíz del repositorio** (no desde esta carpeta, para que encuentre
`.streamlit/config.toml` y las rutas a `docs/` y `models/`):

```
streamlit run app_streamlit/app.py
```

## Qué hay aquí

| Fichero | Qué es |
|---|---|
| `app.py` | el menú: declara las páginas una a una con `st.navigation`. Lo que no esté en su lista `PAGINAS` no existe para la app |
| `paginas/` | una página por archivo, en orden |
| `paginas_retiradas/` | las cinco páginas que se sacaron del menú el 30/11. Siguen funcionando; su README dice cómo volver a enchufarlas |
| `comun.py` | rutas, carga de datos con caché y formato de números en español |
| `preparar_datos.py` | genera `datos/` a partir de los notebooks y los modelos |
| `datos/` | lo único que lee la app: nada se recalcula al arrancar |
| `requirements.txt` | versiones con las que funciona |

## De dónde sale cada cosa

| Lo que se ve | De dónde |
|---|---|
| Los gráficos 3D | `docs/figuras/05_*.json`, guardados por el notebook 05 con `fig.write_json()`. La página solo les ajusta **cómo se ven** (forma de la caja, tamaño de los puntos, alto); no quita ni un dato |
| Los histogramas de descriptores | `datos/catalogo.parquet`: 7.671 × 170 en float32 con zstd, 2 MB. Lo escribe `preparar_datos.py` juntando `data/train`, `data/test` y las componentes del notebook 05 |
| El ranking y la curva de cribado | `datos/`, generados por `preparar_datos.py` con `models/trained_model_rf.pkl` (entrenado **solo con train**) |
| El predictor | `models/final_model.pkl` (entrenado con todo) + `src/descriptores.py` |
| Las cifras sueltas | `datos/resumen.json` |

Si se rehace algún notebook, hay que volver a ejecutar:

```
python app_streamlit/preparar_datos.py
```

## El contrato del `.pkl`

La app **no tiene ni una cifra escrita a mano**: todo sale de los ficheros. En particular, del
`.pkl` lee cuatro claves y no supone nada:

| clave | para qué |
|---|---|
| `pipeline` | predecir |
| `columnas` | `reindex` de la molécula nueva, por nombre y en el orden guardado |
| `clases` | saber qué columna de `predict_proba` es `Active`. Son **dos**: `Active` y todo lo demás |
| `umbral` | el punto de trabajo elegido en el paso 11.3 del notebook 04 |

El **umbral** es lo que convierte el ranking en una decisión. Sin él la app usaría el 0,5 de
`predict()`, que con un 4,6 % de activas señala 4 moléculas de 1.535: precision perfecta y
recall casi cero. El umbral se eligió con validación cruzada sobre train, nunca con el test.

El target es **binario en toda la app**: `Active` frente a `Inactive`, y nada más. La columna
`Activity` del CSV de origen trae más de un valor para la clase 0, así que `preparar_datos.py`
la reduce a dos **una sola vez, al escribir** los ficheros de `datos/`. Por eso ninguna página
tiene que acordarse de mapear nada: lo que leen ya viene con dos etiquetas.

## Nota sobre el predictor

La página «Probar una molécula» calcula los 224 descriptores de RDKit en el momento,
incluidos los 3D (genera 8 confórmeros), y se queda con los que el modelo mira: la lista está
en la clave `columnas` del `.pkl`, y hoy son **163** (el notebook 03 descarta las constantes y
las muy correlacionadas). Tarda entre medio segundo y dos segundos por molécula; el
`KNNImputer` del pipeline añade unas décimas más cuando algún descriptor sale vacío. Es el
mismo cálculo del notebook 02: `src/descriptores.py` reproduce los valores del dataset con
diferencias de 10⁻¹³.

Si una molécula está en el dataset, la app lo avisa: el modelo final se entrenó con las
7.671, así que en ese caso no predice, recuerda.

## Tema

Los colores están en `.streamlit/config.toml`, en la raíz del repositorio, y coinciden con
los de las figuras de plotly para que el fondo del gráfico no haga recuadro sobre la página.
