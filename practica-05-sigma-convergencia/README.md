# Práctica 5: σ convergencia en Europa, 1960-2025

**Pregunta:** ¿La dispersión del PIB per cápita entre países europeos baja con el tiempo? ¿En qué periodos se acercaron o se alejaron?

**Método:** σ = desviación estándar de ln(PIB per cápita) en dos grupos fijos de países (18 desde 1960 y 30 desde 1990). Tendencia por MCO con errores Newey-West, AR(1) de σ², ventanas por década y por episodio, y robustez (ponderar por población, sin Hungría, PIB en PPA).

**Datos:** `datos/europa_pib_pc_usd2015.csv`, `datos/europa_poblacion.csv`, `datos/europa_pib_pc_ppa.csv`.

**Cómo correrlo** (desde esta carpeta):

```
python practica05.py
```

**Resultados** (en `resultados/`): σ por año, tabla de tendencias y AR(1), cambios por periodo, robustez y gráficas.
