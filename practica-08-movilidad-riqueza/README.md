# Práctica 8: Movilidad social intergeneracional de riqueza

**Pregunta:** ¿Existe movilidad de riqueza en México? ¿Qué pesa más en la escolaridad: la de los padres o la riqueza del hogar de origen? ¿Los hogares con más escolaridad son los más ricos?

**Método:** Índices de riqueza del hogar a los 14 años (21 bienes) y del hogar actual (25 bienes) con PCA ponderado; MCA y conteo de bienes como robustez. Percentiles dentro de cohortes de 5 años. Regresión rango-rango (MCO ponderado, errores agrupados por UPM), matriz de quintiles e índice de Shorrocks. Modelo de movilidad educativa con escolaridad de los padres, riqueza de origen y edad.

**Datos:** `datos/MMSI_2016.csv` (hay que descargarlo).

**Cómo correrlo** (desde esta carpeta):

```
python analisis.py
python figuras.py
```

**Resultados** (en `resultados/`): movilidad de riqueza, heterogeneidad, robustez, modelo educativo, escolaridad contra riqueza y la base `base_p8.csv` que usa el Ensayo 2.
