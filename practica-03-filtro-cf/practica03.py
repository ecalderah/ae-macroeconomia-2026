# Práctica 3: Ciclos económicos de México con el filtro de Christiano-Fitzgerald
# AE Macroeconomía 2026 - Universidad de Guanajuato
#
# Qué hace este código:
#   1. Lee las series anuales de México (1960-2025)
#   2. Saca el ciclo con el filtro Christiano-Fitzgerald (banda de 2 a 8 años).
#      Supone caminata aleatoria con deriva y quita la deriva antes de filtrar.
#      A diferencia del BK, no se pierde ningún año.
#   3. Calcula la tabla resumen, la persistencia y la tabla cualitativa
#   4. Revisa qué ondas deja pasar cada filtro (HP y CF) con series artificiales
#   5. Compara con el filtro HP de la Práctica 1
#
# Para correrlo: abre una terminal en esta carpeta y escribe  python practica03.py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.filters.cf_filter import cffilter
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
ciclos_cf = pd.DataFrame(index=datos.index)
ciclos_hp = pd.DataFrame(index=datos.index)
no_ciclico = pd.DataFrame(index=datos.index)

for columna in variables:
    serie = np.log(datos[columna].dropna())
    ciclo, tendencia = cffilter(serie, low=2, high=8, drift=True)
    ciclos_cf[columna] = ciclo
    no_ciclico[columna] = tendencia
    ciclo_hp, tendencia_hp = hpfilter(serie, lamb=100)
    ciclos_hp[columna] = ciclo_hp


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


tabla = tabla_resumen(ciclos_cf)
print("\nTABLA RESUMEN - CHRISTIANO-FITZGERALD (2 a 8 años)")
print(tabla.round(4).to_string())
tabla.round(4).to_csv("resultados/tabla_resumen_cf.csv")

# ---------------------------------------------------------------
# 4. Persistencia
# ---------------------------------------------------------------
persistencia = pd.DataFrame()
for columna, nombre in variables.items():
    rho = acf(ciclos_cf[columna].dropna(), nlags=5)
    persistencia[nombre] = rho[1:]
persistencia.index = ["rho_1", "rho_2", "rho_3", "rho_4", "rho_5"]
persistencia = persistencia.T
print("\nPERSISTENCIA CF")
print(persistencia.round(4).to_string())
persistencia.round(4).to_csv("resultados/persistencia_cf.csv")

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
print("\nTABLA CUALITATIVA CF")
print(cualitativa.to_string())
cualitativa.to_csv("resultados/tabla_cualitativa_cf.csv")

# ---------------------------------------------------------------
# 6. Verificación: ¿qué ondas deja pasar cada filtro?
# ---------------------------------------------------------------
# Creo una onda seno con un periodo conocido, la filtro y veo qué fracción de su
# amplitud sobrevive. Lo ideal para CF: 1 entre 2 y 8 años y 0 fuera de la banda.
t = np.arange(66)
verificacion = []
for periodo in [3, 5, 8, 12, 25]:
    onda = np.sin(2 * np.pi * t / periodo)
    ciclo_cf, tend = cffilter(onda, low=2, high=8, drift=False)
    ciclo_hp, tend = hpfilter(onda, lamb=100)
    # comparo solo el centro de la muestra para que no influyan los extremos
    centro = slice(10, 56)
    verificacion.append({"Periodo (años)": periodo,
                         "Conserva CF": np.std(ciclo_cf[centro]) / np.std(onda[centro]),
                         "Conserva HP": np.std(ciclo_hp[centro]) / np.std(onda[centro])})
verificacion = pd.DataFrame(verificacion)
print("\nFRACCIÓN DE LA AMPLITUD QUE CONSERVA CADA FILTRO")
print(verificacion.round(2).to_string(index=False))
verificacion.round(3).to_csv("resultados/verificacion_filtros.csv", index=False)

# ---------------------------------------------------------------
# 7. Comparación HP contra CF
# ---------------------------------------------------------------
tabla_hp = tabla_resumen(ciclos_hp)
comparacion = pd.DataFrame({
    "r HP": tabla_hp["x(t)"],
    "r CF": tabla["x(t)"],
    "SD rel. HP": tabla_hp["Variabilidad relativa"],
    "SD rel. CF": tabla["Variabilidad relativa"],
})
print("\nCOMPARACIÓN HP vs CF")
print(comparacion.round(3).to_string())
comparacion.round(3).to_csv("resultados/comparacion_hp_cf.csv")

# ---------------------------------------------------------------
# 8. Gráficas
# ---------------------------------------------------------------
fig, ejes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
ejes[0].plot(datos.index, np.log(datos["PIB"]), label="log(PIB)")
ejes[0].plot(no_ciclico.index, no_ciclico["PIB"], label="Componente no cíclico (CF)")
ejes[0].legend()
ejes[1].plot(ciclos_hp.index, ciclos_hp["PIB"] * 100, label="HP", color="gray")
ejes[1].plot(ciclos_cf.index, ciclos_cf["PIB"] * 100, label="CF (2-8 años)", color="black")
ejes[1].axhline(0, color="gray", linewidth=0.8)
ejes[1].set_ylabel("% de la tendencia")
ejes[1].legend()
plt.tight_layout()
plt.savefig("resultados/ciclo_pib_cf.png", dpi=150)
plt.close()

for columna, nombre in variables.items():
    if columna == "PIB":
        continue
    plt.figure(figsize=(8, 4))
    plt.plot(ciclos_cf.index, ciclos_cf["PIB"] * 100, label="PIB", color="black")
    plt.plot(ciclos_cf.index, ciclos_cf[columna] * 100, label=nombre)
    plt.axhline(0, color="gray", linewidth=0.8)
    plt.title("Ciclo CF: PIB y " + nombre + "  (r = " + str(round(tabla.loc[nombre, "x(t)"], 2)) + ")")
    plt.ylabel("% de la tendencia")
    plt.legend()
    plt.tight_layout()
    plt.savefig("resultados/pib_vs_" + columna + "_cf.png", dpi=150)
    plt.close()

print("\nListo. Tablas y gráficas en la carpeta resultados/")
