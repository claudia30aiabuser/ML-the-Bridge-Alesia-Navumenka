# Páginas retiradas de la app

El **30/11/2026** la app se redujo a dos apartados —el espacio químico y el predictor— porque
la presentación del proyecto dejó de hacerse con ella. Estas cinco páginas no se borraron:
siguen aquí, enteras y funcionando.

| fichero | qué contaba |
|---|---|
| `1_problema.py` | el problema de negocio, el receptor 5-HT2A y el resultado en una frase. Era la portada |
| `2_datos.py` | de dónde salen los datos, los 224 descriptores de RDKit y qué no ve el modelo |
| `4_modelo.py` | los 8 modelos comparados, el elegido, el examen sobre test y el umbral |
| `5_cribado.py` | cuántos ensayos se ahorran: curva de enriquecimiento y las 50 primeras del ranking |
| `7_limitaciones.py` | las dos limitaciones medidas (sesgo de «molécula rara» y scaffold split) y qué haría después |

## Cómo volver a enchufar una

Dos pasos, nada más:

1. Mover el fichero de vuelta a `../paginas/`.
2. Añadir su línea a la lista `PAGINAS` de `../app.py`:

```python
st.Page("paginas/4_modelo.py", title="El modelo", icon=":material/model_training:"),
```

Los **datos que necesitan se siguen generando**: `preparar_datos.py` no se tocó al retirarlas,
así que `resumen.json`, `ranking_test.csv` y `curva_enriquecimiento.csv` siguen trayendo todo lo
suyo. Y los ayudantes que solo usan ellas (`curva()` y `CLASES` en `comun.py`) también se
quedaron, por eso mismo.

## Lo que sí habría que repasar antes de volver a enseñarlas

Sus textos son del **30/11/2026 por la madrugada**, con el modelo elegido por `average_precision`.
El modelo cambió a continuación (criterio `roc_auc`, `class_weight='balanced'`, umbral 0,1867),
así que las cifras que no salgan de `resumen.json` —las que estén escritas a mano en la prosa—
pueden haberse quedado viejas.

*Carpeta hecha por Claude el 30/11/2026.*
