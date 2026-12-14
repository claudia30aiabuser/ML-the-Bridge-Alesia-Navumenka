# Cribado virtual de agonistas del receptor 5-HT2A

Proyecto de Machine Learning del bootcamp de Data Science de **The Bridge**.

Dado el SMILES de una molécula, el modelo estima si **activa el receptor de serotonina 5-HT2A**
(HTR2A) y la coloca en un ranking. El objetivo no es acertar molécula a molécula, sino **ordenar
un catálogo** para decidir cuáles merece la pena llevar al laboratorio: ensayar es caro, y mirar
las 100 primeras de la lista en vez de 100 al azar cambia mucho la cuenta.

| | |
|---|---|
| datos | Tox21 vía PubChem, ensayo **AID 1963587** |
| moléculas | **7.671**, de las cuales **352 activas (4,59 %)** |
| features | **224 descriptores de RDKit** (213 en 2D + 11 en 3D), 163 tras filtrar |
| modelo | RandomForest con umbral de trabajo en **0,187** |
| ROC-AUC en test | **0,862** |
| recall de `Active` | **0,729** (con el 0,5 por defecto sería 0,129) |
| las 100 primeras del ranking | **38 activas**: 8,3 veces mejor que ensayar al azar |

## Instalar

```
pip install -r requirements.txt
```

Para los notebooks y los scripts de `src/`. La app de Streamlit tiene una lista más corta en
`app_streamlit/requirements.txt`, por si solo se quiere desplegar ella.

## Arrancar la app

```
pip install -r app_streamlit/requirements.txt
streamlit run app_streamlit/app.py
```

Desde la **raíz del repositorio**, no desde `app_streamlit/`. Tiene dos apartados: el espacio
químico, para ver el catálogo entero en 3D y la distribución de cualquier descriptor, y un
predictor en vivo donde pegas un SMILES y calcula los descriptores en el momento.

## Rehacer el proyecto desde cero

Los notebooks son el desarrollo, con sus gráficas y sus decisiones explicadas. Lo mismo, sin
gráficas y en tres órdenes, está en `src/`:

```
python src/raw_to_processed.py    # notebooks 01 y 02: limpieza y 224 descriptores de RDKit
python src/training.py            # notebooks 03 y 04: split, GridSearch, umbral y los dos .pkl
python src/evaluation.py          # notebook 04: las métricas sobre el test
```

Hay que lanzarlos desde la **raíz del repositorio**, y en ese orden: cada uno lee lo que escribe
el anterior.

| opción | para qué |
|---|---|
| `raw_to_processed.py --limite 200` | probar con 200 moléculas en vez de esperar ~45 min |
| `raw_to_processed.py --solo-limpieza` | solo el notebook 01, es instantáneo |
| `training.py --solo-split` | solo rehacer `train.csv` y `test.csv` |
| `training.py --sin-grid` | usar los hiperparámetros que ya ganaron la búsqueda (~2 min) |
| `evaluation.py --csv` | guardar además el ranking del test |

El paso lento es el primero: 8 confórmeros 3D por molécula, unos 33 minutos para las 7.671.

## Qué hay aquí

| carpeta | qué contiene |
|---|---|
| `notebooks/` | 01 carga y limpieza · 02 descriptores con RDKit · 03 exploración · 04 modelos supervisados · 05 no supervisado (PCA y clustering) |
| `docs/memory.ipynb` | **la memoria del proyecto**: de dónde salen los datos, qué decisión se tomó en cada paso y por qué, y las conclusiones |
| `src/` | el proyecto en tres órdenes: `raw_to_processed.py`, `training.py` y `evaluation.py`, más `descriptores.py`, que calcula los 224 descriptores de un SMILES suelto y lo usa también el predictor de la app |
| `models/` | `final_model.pkl` (entrenado con todo, lo usa el predictor) y `trained_model_rf.pkl` (solo con train, para las métricas honestas) |
| `app_streamlit/` | la app, con su propio README |
| `data/` | `train/`, `test/` y los intermedios ligeros |

## Los datos crudos no están en el repositorio

`data/raw_data/` son 39,5 MB de tablas de PubChem y está en el `.gitignore`. Para regenerarlo:
descarga la tabla de datos del ensayo **AID 1963587** desde PubChem a `data/raw_data/` y ejecuta
los notebooks 01 y 02 en orden. El 02 tarda unos 33 minutos, porque genera 8 confórmeros 3D por
molécula.

Tampoco sube `data/processed/02_moleculas_descript_2D3D.csv` (14 MB), que es la salida del
notebook 02. De él salen `train.csv` y `test.csv`, **que sí están**, así que los notebooks 03, 04
y 05 y la app funcionan sin él; solo la memoria y el propio 02 lo necesitan.

## Lo que el modelo NO dice

La etiqueta del ensayo significa **«subió la señal de luz del reportero»**, no «se une al
receptor». Medido sobre este dataset:

- las **10** moléculas con esqueleto de fluoresceína son `Active` **las 10**: son colorantes
  fluorescentes en un ensayo que mide fluorescencia;
- algunos compuestos marcados como *Inhibitor* —bloquean el receptor— están etiquetados
  `Inactive`;
- los compuestos con enlace carbono–metal son activos en un **45,5 %** frente al 4,59 % general.

Está todo medido y desarrollado en la [memoria](docs/memory.ipynb). Rehacer el target cruzándolo
con la columna `Phenotype` del ensayo es ***la primera mejora pendiente***.

Y las probabilidades **no están calibradas**: un 0,7 significa «más prometedora que casi todas las
demás», no «70 % de probabilidad». Lo que vale es la posición en la lista.

---

*Alesia Navumenka — The Bridge, Data Science. README redactado por Claude a partir de los
notebooks del proyecto.*
