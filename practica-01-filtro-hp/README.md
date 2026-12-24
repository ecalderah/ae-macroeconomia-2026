# Práctica 1: Ciclos económicos de México con el filtro de Hodrick-Prescott

**Pregunta:** ¿Cómo se comportan el consumo, la inversión, el gobierno, el comercio exterior, los sectores y el desempleo a lo largo del ciclo del PIB de México (1960-2025)?

**Método:** Logaritmo de cada serie y filtro HP con λ = 100 (datos anuales). Para cada ciclo: desviación estándar, variabilidad relativa al PIB, correlación cruzada con el PIB de x(t-5) a x(t+5) (calculada como en gretl) y autocorrelación de orden 1 a 5.

**Datos:** `datos/mexico_1960_2025.csv`.

**Cómo correrlo** (desde esta carpeta):

```
python practica01.py
```

**Resultados** (en `resultados/`): tabla resumen, persistencia, tabla cualitativa (procíclica o contracíclica, líder o rezagada) y gráficas del PIB contra cada variable.
