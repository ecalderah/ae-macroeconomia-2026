# Práctica 1: Ciclos económicos de México con el filtro de Hodrick-Prescott
# AE Macroeconomía 2026 - Universidad de Guanajuato
#
# Qué hace este código:
#   1. Lee las series anuales de México (1960-2025)
#   2. Saca el ciclo de cada serie con el filtro HP (lambda = 100)
#   3. Calcula la tabla resumen: desviación estándar, correlación cruzada con el PIB
#      de x(t-5) a x(t+5) y variabilidad relativa
#   4. Calcula la persistencia (autocorrelación) de cada ciclo
#   5. Hace las gráficas del PIB contra cada variable
#
# Para correrlo: abre una terminal en esta carpeta y escribe  python practica01.py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.filters.hp_filter import hpfilter
from statsmodels.tsa.stattools import acf

os.makedirs("resultados", exist_ok=True)

# ---------------------------------------------------------------
# 1. Datos
# ---------------------------------------------------------------
datos = pd.read_csv("../datos/mexico_1960_2025.csv", index_col="anio")

# nombre de la columna en la base : nombre corto para las tablas
variables = {
    "PIB": "PIB",
    "Consumo": "C",
    "InversionBruta": "I (bruta)",
    "Gobierno": "G",
    "Exportaciones": "X",
    "Importaciones": "M",
    "PrimarioVA": "VA Primario",
    "SecundarioVA": "VA Secundario",
    "TerciarioVA": "VA Terciario",
    "DesempleoNum": "Desempleo",
}

# ---------------------------------------------------------------
# 2. Filtro de Hodrick-Prescott
# ---------------------------------------------------------------
# Primero saco logaritmo natural y luego filtro. Como los datos son anuales uso lambda = 100.
# El ciclo queda en logaritmos: ciclo * 100 es la desviación en % respecto a la tendencia.
ciclos = pd.DataFrame(index=datos.index)
tendencias = pd.DataFrame(index=datos.index)

for columna in variables:
    serie = np.log(datos[columna].dropna())   # quito los años sin dato
    ciclo, tendencia = hpfilter(serie, lamb=100)
    ciclos[columna] = ciclo
    tendencias[columna] = tendencia


# ---------------------------------------------------------------
# 3. Correlación cruzada (igual que gretl)
# ---------------------------------------------------------------
# x(t-k) = corr(x_t, PIB_{t-k}). Uso las medias de todo el periodo y divido entre T,
# que es como lo calcula gretl, por eso da exactamente lo mismo que la plantilla.
def correlacion_cruzada(x, pib, k):
    juntos = pd.concat([x, pib], axis=1).dropna()   # solo los años donde hay datos de los dos
    x = juntos.iloc[:, 0]
    pib = juntos.iloc[:, 1]
    T = len(juntos)
    x_centrada = x - x.mean()
    pib_centrada = pib - pib.mean()
    suma = (x_centrada * pib_centrada.shift(k)).sum()   # shift(k) mueve el PIB k años
    return suma / T / (x.std(ddof=0) * pib.std(ddof=0))


rezagos = [5, 4, 3, 2, 1, 0, -1, -2, -3, -4, -5]
nombres_columnas = ["x(t-5)", "x(t-4)", "x(t-3)", "x(t-2)", "x(t-1)", "x(t)",
                    "x(t+1)", "x(t+2)", "x(t+3)", "x(t+4)", "x(t+5)"]

sd_pib = ciclos["PIB"].std()   # desviación estándar del ciclo del PIB

filas = []
for columna, nombre in variables.items():
    ciclo = ciclos[columna].dropna()
    fila = {"Variable": nombre,
            "Muestra": str(ciclo.index.min()) + "-" + str(ciclo.index.max()),
            "SD": ciclo.std()}
    for k, nombre_col in zip(rezagos, nombres_columnas):
        fila[nombre_col] = correlacion_cruzada(ciclo, ciclos["PIB"], k)
    fila["Variabilidad relativa"] = ciclo.std() / sd_pib
    filas.append(fila)

tabla = pd.DataFrame(filas).set_index("Variable")

print("\nTABLA RESUMEN - HODRICK-PRESCOTT (lambda = 100)")
print(tabla.round(4).to_string())
tabla.round(4).to_csv("resultados/tabla_resumen_hp.csv")

# ---------------------------------------------------------------
# 4. Persistencia: autocorrelación de cada ciclo (como corrgm en gretl)
# ---------------------------------------------------------------
persistencia = pd.DataFrame()
for columna, nombre in variables.items():
    rho = acf(ciclos[columna].dropna(), nlags=5)
    persistencia[nombre] = rho[1:]   # rho_1 a rho_5
persistencia.index = ["rho_1", "rho_2", "rho_3", "rho_4", "rho_5"]
persistencia = persistencia.T

print("\nPERSISTENCIA (autocorrelación de cada ciclo)")
print(persistencia.round(4).to_string())
persistencia.round(4).to_csv("resultados/persistencia_hp.csv")

# ---------------------------------------------------------------
# 5. Tabla cualitativa: tipo de ciclo, fase y comparación con el PIB
# ---------------------------------------------------------------
cualitativa = []
for nombre in tabla.index[1:]:   # todas menos el PIB
    corr_t = tabla.loc[nombre, "x(t)"]
    if corr_t > 0:
        tipo = "Procíclica"
    else:
        tipo = "Contracíclica"

    # la columna donde la correlación es máxima en valor absoluto
    correlaciones = tabla.loc[nombre, nombres_columnas].astype(float)
    maximo = correlaciones.abs().idxmax()
    if maximo == "x(t)":
        fase = "Coincidente"
    elif "t-" in maximo:
        fase = "Rezagada"
    else:
        fase = "Líder"

    cualitativa.append({"Variable": nombre,
                        "x(t)": round(corr_t, 2),
                        "Tipo": tipo,
                        "Máximo en": maximo,
                        "Valor": round(correlaciones[maximo], 2),
                        "Fase": fase,
                        "SD rel.": round(tabla.loc[nombre, "Variabilidad relativa"], 2),
                        "rho_1": round(persistencia.loc[nombre, "rho_1"], 2)})

cualitativa = pd.DataFrame(cualitativa).set_index("Variable")
print("\nTABLA CUALITATIVA")
print(cualitativa.to_string())
cualitativa.to_csv("resultados/tabla_cualitativa_hp.csv")

# ---------------------------------------------------------------
# 6. Gráficas
# ---------------------------------------------------------------
# PIB: logaritmo, tendencia y ciclo
fig, ejes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
ejes[0].plot(datos.index, np.log(datos["PIB"]), label="log(PIB)")
ejes[0].plot(tendencias.index, tendencias["PIB"], label="Tendencia HP")
ejes[0].legend()
ejes[1].plot(ciclos.index, ciclos["PIB"] * 100, color="black")
ejes[1].axhline(0, color="gray", linewidth=0.8)
ejes[1].set_ylabel("Ciclo (% de la tendencia)")
plt.tight_layout()
plt.savefig("resultados/ciclo_pib_hp.png", dpi=150)
plt.close()

# PIB contra cada variable
for columna, nombre in variables.items():
    if columna == "PIB":
        continue
    plt.figure(figsize=(8, 4))
    plt.plot(ciclos.index, ciclos["PIB"] * 100, label="PIB", color="black")
    plt.plot(ciclos.index, ciclos[columna] * 100, label=nombre)
    plt.axhline(0, color="gray", linewidth=0.8)
    plt.title("Ciclo HP: PIB y " + nombre + "  (r = " + str(round(tabla.loc[nombre, "x(t)"], 2)) + ")")
    plt.ylabel("% de la tendencia")
    plt.legend()
    plt.tight_layout()
    plt.savefig("resultados/pib_vs_" + columna + "_hp.png", dpi=150)
    plt.close()

print("\nListo. Tablas y gráficas en la carpeta resultados/")
