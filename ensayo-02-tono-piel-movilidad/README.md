# Ensayo 2: Tono de piel y movilidad social intergeneracional en México

**Pregunta:** Con la misma riqueza de origen, ¿las personas de piel más oscura llegan menos lejos?

**Método:** Dos encuestas con las mismas estimaciones (MMSI 2016 y ESRU-EMOVI 2017). Tono de piel en la escala PERLA en tres grupos (A-E, F-H, I-K). Regresión rango-rango por grupo; modelos con todos juntos para medir la brecha de destino con el mismo origen; control por origen indígena; mediación por escolaridad; probabilidad de subir del 40 % más pobre al 40 % más rico; robustez.

**Datos:** `datos/MMSI_2016.csv`, `datos/emovi/` (hay que descargarlos) y `practica-08-movilidad-riqueza/resultados/base_p8.csv`.

**Cómo correrlo** (desde esta carpeta):

```
python analisis.py
python figuras.py
```

**Resultados** (en `resultados/`): descriptivos por tono, modelos M1 a M4, ascenso, robustez y gráficas.
