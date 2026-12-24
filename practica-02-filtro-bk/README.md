# Práctica 2: Ciclos económicos de México con el filtro de Baxter-King

**Pregunta:** ¿Cambian los hechos estilizados del ciclo mexicano si se usa un filtro de banda en lugar del HP?

**Método:** Filtro Baxter-King con banda de 2 a 8 años y K = 3 (se pierden 3 años en cada extremo). Mismas medidas que la Práctica 1, comparación con el HP y robustez con K = 2 y K = 4.

**Datos:** `datos/mexico_1960_2025.csv`.

**Cómo correrlo** (desde esta carpeta):

```
python practica02.py
```

**Resultados** (en `resultados/`): tabla resumen BK, persistencia, tabla cualitativa, comparación HP contra BK, robustez a K y gráficas.
