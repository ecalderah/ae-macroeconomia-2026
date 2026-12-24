# Práctica 7: Movilidad social intergeneracional en educación

**Pregunta:** ¿Cuánto de la escolaridad de las personas se explica por la de su padre y su madre? ¿Cambia entre estados y se relaciona con la desigualdad (curva del Gran Gatsby)?

**Método:** Años de escolaridad a partir de nivel y grado. Matrices de transición ponderadas e índice de Shorrocks. β por MCO ponderado (errores HC1) y ρ = β·σ_padres/σ_hijos, nacional y por entidad. Bootstrap (999 repeticiones) de β_madre − β_padre. Regresión de β contra el Gini estatal.

**Datos:** `datos/MMSI_2016.csv` (hay que descargarlo) y `datos/gini_entidades_2016.csv`.

**Cómo correrlo** (desde esta carpeta):

```
python analisis.py
python figuras.py
```

**Resultados** (en `resultados/`): resultados por entidad, heterogeneidad por sexo y cohorte, matrices, curva del Gran Gatsby y gráficas.
