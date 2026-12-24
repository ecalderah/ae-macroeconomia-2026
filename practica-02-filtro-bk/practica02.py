# Práctica 2: Ciclos económicos de México con el filtro de Baxter-King
# AE Macroeconomía 2026 - Universidad de Guanajuato
#
# Qué hace este código:
#   1. Lee las series anuales de México (1960-2025)
#   2. Saca el ciclo con el filtro Baxter-King: banda de 2 a 8 años y K = 3
#      (con K = 3 se pierden 3 años al inicio y 3 al final)
#   3. Calcula la tabla resumen, la persistencia y la tabla cualitativa
#   4. Compara con el filtro HP de la Práctica 1
#   5. Revisa qué tanto cambian los resultados con K = 2 y K = 4
#
# Para correrlo: abre una terminal en esta carpeta y escribe  python practica02.py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.filters.bk_filter import bkfilter
from statsmodels.tsa.filters.hp_filter import hpfilter
from statsmodels.tsa.stattools import acf

os.makedirs("resultados", exist_ok=True)

# ---------------------------------------------------------------
# 1. Datos
# ---------------------------------------------------------------
datos = pd.read_csv("../datos/mexico_1960_2025.csv", index_col="anio")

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
# 2. Filtros
# ---------------------------------------------------------------
def ciclo_bk(serie, K):
    serie = np.log(serie.dropna())
    ciclo = bkfilter(serie, low=2, high=8, K=K)
    ciclo = np.asarray(ciclo).flatten()
    # el filtro regresa la serie sin los primeros y últimos K años
    return pd.Series(ciclo, index=serie.index[K:-K])


def ciclo_hp(serie):
    serie = np.log(serie.dropna())
    ciclo, tendencia = hpfilter(serie, lamb=100)
    return ciclo


ciclos_bk = pd.DataFrame(index=datos.index)
ciclos_hp = pd.DataFrame(index=datos.index)
for columna in variables:
    ciclos_bk[columna] = ciclo_bk(datos[columna], K=3)
    ciclos_hp[columna] = ciclo_hp(datos[columna])


# ---------------------------------------------------------------
# 3. Correlación cruzada (igual que gretl, ver Práctica 1)
# ---------------------------------------------------------------
def correlacion_cruzada(x, pib, k):
    juntos = pd.concat([x, pib], axis=1).dropna()
    x = juntos.iloc[:, 0]
    pib = juntos.iloc[:, 1]
    T = len(juntos)
    x_centrada = x - x.mean()
    pib_centrada = pib - pib.mean()
    suma = (x_centrada * pib_centrada.shift(k)).sum()
    return suma / T / (x.std(ddof=0) * pib.std(ddof=0))


rezagos = [5, 4, 3, 2, 1, 0, -1, -2, -3, -4, -5]
nombres_columnas = ["x(t-5)", "x(t-4)", "x(t-3)", "x(t-2)", "x(t-1)", "x(t)",
                    "x(t+1)", "x(t+2)", "x(t+3)", "x(t+4)", "x(t+5)"]


def tabla_resumen(ciclos):
    sd_pib = ciclos["PIB"].std()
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
    return pd.DataFrame(filas).set_index("Variable")


tabla = tabla_resumen(ciclos_bk)
print("\nTABLA RESUMEN - BAXTER-KING (2 a 8 años, K = 3)")
print(tabla.round(4).to_string())
tabla.round(4).to_csv("resultados/tabla_resumen_bk.csv")

# ---------------------------------------------------------------
# 4. Persistencia
# ---------------------------------------------------------------
persistencia = pd.DataFrame()
for columna, nombre in variables.items():
    rho = acf(ciclos_bk[columna].dropna(), nlags=5)
    persistencia[nombre] = rho[1:]
persistencia.index = ["rho_1", "rho_2", "rho_3", "rho_4", "rho_5"]
persistencia = persistencia.T
print("\nPERSISTENCIA BK")
print(persistencia.round(4).to_string())
persistencia.round(4).to_csv("resultados/persistencia_bk.csv")

# ---------------------------------------------------------------
# 5. Tabla cualitativa
# ---------------------------------------------------------------
cualitativa = []
for nombre in tabla.index[1:]:
    corr_t = tabla.loc[nombre, "x(t)"]
    if corr_t > 0:
        tipo = "Procíclica"
    else:
        tipo = "Contracíclica"
    if abs(corr_t) < 0.30:
        tipo = tipo + " (débil)"

    correlaciones = tabla.loc[nombre, nombres_columnas].astype(float)
    maximo = correlaciones.abs().idxmax()
    if maximo == "x(t)":
        fase = "Coincidente"
    elif "t-" in maximo:
        fase = "Rezagada"
    else:
        fase = "Líder"

    cualitativa.append({"Variable": nombre, "x(t)": round(corr_t, 2), "Tipo": tipo,
                        "Máximo en": maximo, "Valor": round(correlaciones[maximo], 2), "Fase": fase,
                        "SD rel.": round(tabla.loc[nombre, "Variabilidad relativa"], 2),
                        "rho_1": round(persistencia.loc[nombre, "rho_1"], 2)})
cualitativa = pd.DataFrame(cualitativa).set_index("Variable")
print("\nTABLA CUALITATIVA BK")
print(cualitativa.to_string())
cualitativa.to_csv("resultados/tabla_cualitativa_bk.csv")

# ---------------------------------------------------------------
# 6. Comparación HP contra BK
# ---------------------------------------------------------------
tabla_hp = tabla_resumen(ciclos_hp)
comparacion = pd.DataFrame({
    "r HP": tabla_hp["x(t)"],
    "r BK": tabla["x(t)"],
    "SD rel. HP": tabla_hp["Variabilidad relativa"],
    "SD rel. BK": tabla["Variabilidad relativa"],
})
print("\nCOMPARACIÓN HP vs BK")
print(comparacion.round(3).to_string())
comparacion.round(3).to_csv("resultados/comparacion_hp_bk.csv")

# ---------------------------------------------------------------
# 7. Robustez: K = 2, 3 y 4
# ---------------------------------------------------------------
robustez = pd.DataFrame()
for K in [2, 3, 4]:
    ciclos_k = pd.DataFrame(index=datos.index)
    for columna in variables:
        ciclos_k[columna] = ciclo_bk(datos[columna], K=K)
    tabla_k = tabla_resumen(ciclos_k)
    robustez["r K=" + str(K)] = tabla_k["x(t)"]
    robustez["SD rel. K=" + str(K)] = tabla_k["Variabilidad relativa"]
print("\nROBUSTEZ A K")
print(robustez.round(3).to_string())
robustez.round(3).to_csv("resultados/robustez_k.csv")

# ---------------------------------------------------------------
# 8. Gráficas
# ---------------------------------------------------------------
plt.figure(figsize=(8, 4))
plt.plot(ciclos_hp.index, ciclos_hp["PIB"] * 100, label="HP (lambda = 100)", color="gray")
plt.plot(ciclos_bk.index, ciclos_bk["PIB"] * 100, label="BK (2-8 años, K = 3)", color="black")
plt.axhline(0, color="gray", linewidth=0.8)
plt.ylabel("% de la tendencia")
plt.title("Ciclo del PIB de México: HP y Baxter-King")
plt.legend()
plt.tight_layout()
plt.savefig("resultados/ciclo_pib_hp_bk.png", dpi=150)
plt.close()

for columna, nombre in variables.items():
    if columna == "PIB":
        continue
    plt.figure(figsize=(8, 4))
    plt.plot(ciclos_bk.index, ciclos_bk["PIB"] * 100, label="PIB", color="black")
    plt.plot(ciclos_bk.index, ciclos_bk[columna] * 100, label=nombre)
    plt.axhline(0, color="gray", linewidth=0.8)
    plt.title("Ciclo BK: PIB y " + nombre + "  (r = " + str(round(tabla.loc[nombre, "x(t)"], 2)) + ")")
    plt.ylabel("% de la tendencia")
    plt.legend()
    plt.tight_layout()
    plt.savefig("resultados/pib_vs_" + columna + "_bk.png", dpi=150)
    plt.close()

print("\nListo. Tablas y gráficas en la carpeta resultados/")
