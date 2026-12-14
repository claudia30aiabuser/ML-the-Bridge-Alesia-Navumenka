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

## Arrancar la app

```
pip install -r app_streamlit/requirements.txt
streamlit run app_streamlit/app.py
```

Desde la **raíz del repositorio**, no desde `app_streamlit/`. Tiene dos apartados: el espacio
químico, para ver el catálogo entero en 3D y la distribución de cualquier descriptor, y un
predictor en vivo donde pegas un SMILES y calcula los descriptores en el momento.

## Qué hay aquí

| carpeta | qué contiene |
|---|---|
| `notebooks/` | 01 carga y limpieza · 02 descriptores con RDKit · 03 exploración · 04 modelos supervisados · 05 no supervisado (PCA y clustering) |
| `docs/memory.ipynb` | **la memoria del proyecto**: de dónde salen los datos, qué decisión se tomó en cada paso y por qué, y las conclusiones |
| `src/descriptores.py` | calcula los 224 descriptores de un SMILES nuevo, igual que el notebook 02 |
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
- **48** compuestos que el ensayo marcó como *Inhibitor* —bloquean el receptor— están etiquetados
  `Inactive`, uno de ellos activo a 1 nM;
- los compuestos con enlace carbono–metal son activos en un **45,5 %** frente al 4,59 % general.

Está todo medido y desarrollado en la [memoria](docs/memory.ipynb). Rehacer el target cruzándolo
con la columna `Phenotype` del ensayo es la primera mejora pendiente.

Y las probabilidades **no están calibradas**: un 0,7 significa «más prometedora que casi todas las
demás», no «70 % de probabilidad». Lo que vale es la posición en la lista.

---

*Alesia Navumenka — The Bridge, Data Science. README redactado por Claude a partir de los
notebooks del proyecto.*
