# Práctica 4: Beta convergencia en Europa, 1960-2025
# AE Macroeconomía 2026 - Universidad de Guanajuato
#
# Pregunta: ¿los países europeos que empezaron más pobres crecieron más rápido?
#
# Modelo (MCO), como en la hoja de clase con logaritmos base 10:
#     TC_i = (1/T) * log10(y_2025 / y_t0) = a + b * log10(y_t0) + u_i
# Si b < 0 y es significativa, hay beta convergencia.
#
# Se estiman cuatro ventanas que terminan en 2025: desde 1960, 1990, 2000 y 2010.
#
# Para correrlo: abre una terminal en esta carpeta y escribe  python practica04.py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

os.makedirs("resultados", exist_ok=True)

# ---------------------------------------------------------------
# 1. Datos: PIB per cápita en dólares constantes de 2015 (Banco Mundial)
# ---------------------------------------------------------------
pib_pc = pd.read_csv("../datos/europa_pib_pc_usd2015.csv")
pib_pc = pib_pc.set_index("pais")
pib_pc = pib_pc.drop(columns=["codigo"])
pib_pc.columns = pib_pc.columns.astype(int)   # los años como números

print("Países en la base:", len(pib_pc))
print("Países con dato en 1960:", pib_pc[1960].notna().sum())
print("Países con dato en 1990:", pib_pc[1990].notna().sum())

# ---------------------------------------------------------------
# 2. Estimación de los cuatro modelos
# ---------------------------------------------------------------
anio_final = 2025
modelos = {}
filas = []
residuos = pd.DataFrame()

for anio_inicial in [1960, 1990, 2000, 2010]:
    T = anio_final - anio_inicial

    base = pd.DataFrame()
    base["log_y0"] = np.log10(pib_pc[anio_inicial])
    base["tc"] = np.log10(pib_pc[anio_final] / pib_pc[anio_inicial]) / T
    base = base.dropna()   # solo los países con dato en los dos años

    modelo = smf.ols("tc ~ log_y0", data=base).fit()
    modelos[anio_inicial] = (modelo, base)

    b = modelo.params["log_y0"]
    p = modelo.pvalues["log_y0"]
    if b < 0 and p < 0.05:
        converge = "Sí"
    else:
        converge = "No"

    filas.append({"Periodo": str(anio_inicial) + "-" + str(anio_final),
                  "n": int(modelo.nobs),
                  "a": modelo.params["Intercept"],
                  "b": b,
                  "e.e.": modelo.bse["log_y0"],
                  "t": modelo.tvalues["log_y0"],
                  "p": p,
                  "R2": modelo.rsquared,
                  "¿Beta convergencia?": converge})

    residuos[str(anio_inicial)] = modelo.resid

tabla = pd.DataFrame(filas)
print("\nESTIMACIÓN DE LA BETA CONVERGENCIA")
print(tabla.round(5).to_string(index=False))
tabla.to_csv("resultados/beta_convergencia.csv", index=False)

# La tasa TC está en log10: para pasarla a % anual se multiplica por 100 * ln(10) = 230.3
print("\nCrecimiento medio anual (%) por ventana:")
for anio_inicial, (modelo, base) in modelos.items():
    print(anio_inicial, round(base["tc"].mean() * 100 * np.log(10), 2))

# Residuos: + creció más de lo que predice su nivel inicial, - creció menos
residuos = residuos * 100
residuos["promedio"] = residuos.mean(axis=1)
residuos = residuos.sort_values("promedio")
print("\nRESIDUOS (x 100)")
print(residuos.round(3).to_string())
residuos.round(4).to_csv("resultados/residuos.csv")

# ---------------------------------------------------------------
# 3. Gráficas
# ---------------------------------------------------------------
# Diagramas de dispersión de los cuatro modelos
fig, ejes = plt.subplots(2, 2, figsize=(10, 8))
ejes = ejes.flatten()
for i, (anio_inicial, (modelo, base)) in enumerate(modelos.items()):
    eje = ejes[i]
    eje.scatter(base["log_y0"], base["tc"] * 100, color="steelblue")
    x = np.linspace(base["log_y0"].min(), base["log_y0"].max(), 50)
    y = modelo.params["Intercept"] + modelo.params["log_y0"] * x
    eje.plot(x, y * 100, color="black")
    # etiqueto los 3 países con mayor y menor residuo
    extremos = list(modelo.resid.sort_values().index[:3]) + list(modelo.resid.sort_values().index[-3:])
    for pais in extremos:
        eje.annotate(pais, (base.loc[pais, "log_y0"], base.loc[pais, "tc"] * 100), fontsize=7)
    eje.set_title(str(anio_inicial) + "-2025:  b = " + str(round(modelo.params["log_y0"], 5))
                  + ",  R2 = " + str(round(modelo.rsquared, 2)))
    eje.set_xlabel("log10 PIB per cápita inicial")
    eje.set_ylabel("TC x 100")
plt.tight_layout()
plt.savefig("resultados/modelos_beta.png", dpi=150)
plt.close()

# Pendiente b con intervalo de confianza al 95%
plt.figure(figsize=(6, 4))
for i, (anio_inicial, (modelo, base)) in enumerate(modelos.items()):
    b = modelo.params["log_y0"]
    li, ls = modelo.conf_int().loc["log_y0"]
    plt.errorbar(i, b, yerr=[[b - li], [ls - b]], fmt="o", color="black", capsize=4)
plt.axhline(0, color="gray", linewidth=0.8)
plt.xticks(range(4), ["1960-2025", "1990-2025", "2000-2025", "2010-2025"])
plt.ylabel("Pendiente b (IC 95%)")
plt.tight_layout()
plt.savefig("resultados/pendientes_beta.png", dpi=150)
plt.close()

print("\nListo. Tablas y gráficas en la carpeta resultados/")
