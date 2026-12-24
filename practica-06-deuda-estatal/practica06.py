# Práctica 6: Deuda pública estatal y crecimiento económico en México, 1989-2024
# AE Macroeconomía 2026 - Universidad de Guanajuato
#
# Pregunta: ¿hay beta convergencia en la deuda de los estados?
#
# Variables (deuda y PIBE en millones de pesos de 2018, población en habitantes):
#     d      = deuda / PIBE                (deuda como proporción del PIB estatal)
#     Dpc    = 10^6 * deuda / población    (deuda por habitante, pesos de 2018)
#     PIBEpc = 10^6 * PIBE / población     (PIB estatal por habitante, pesos de 2018)
#
# Modelo de beta convergencia absoluta (MCO, logaritmo natural):
#     (1/T) * ln(x_t1 / x_t0) = a + b * ln(x_t0) + u
# Si b < 0 y es significativa, las entidades que partían más bajo crecieron más rápido.
#
# Para correrlo: abre una terminal en esta carpeta y escribe  python practica06.py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

os.makedirs("resultados", exist_ok=True)

# ---------------------------------------------------------------
# 1. Datos
# ---------------------------------------------------------------
datos = pd.read_csv("../datos/deuda_estatal_1989_2024.csv")

datos["d"] = datos["deuda"] / datos["pibe"]
datos["Dpc"] = 1e6 * datos["deuda"] / datos["poblacion"]
datos["PIBEpc"] = 1e6 * datos["pibe"] / datos["poblacion"]

print("Entidades:", datos["entidad"].nunique())
print("Años:", datos["anio"].min(), "a", datos["anio"].max())
print("Años sin dato de deuda por entidad:")
print(datos[datos["deuda"].isna()].groupby("entidad")["anio"].apply(list))

regiones = datos[["entidad", "region"]].drop_duplicates().set_index("entidad")["region"]


# ---------------------------------------------------------------
# 2. Modelo de beta convergencia
# ---------------------------------------------------------------
def beta_convergencia(variable, inicio, fin, quitar=None):
    tabla = datos.pivot_table(index="entidad", columns="anio", values=variable)
    base = pd.DataFrame({"x0": tabla[inicio], "x1": tabla[fin]}).dropna()
    base = base[(base["x0"] > 0) & (base["x1"] > 0)]   # solo valores positivos
    if quitar is not None:
        base = base.drop(quitar)
    T = fin - inicio
    base["crecimiento"] = np.log(base["x1"] / base["x0"]) / T
    base["log_x0"] = np.log(base["x0"])
    modelo = smf.ols("crecimiento ~ log_x0", data=base).fit()
    return modelo, base


def estrellas(p):
    if p < 0.01:
        return "***"
    elif p < 0.05:
        return "**"
    elif p < 0.10:
        return "*"
    return ""


periodos = [(1989, 2024), (1989, 2000), (2000, 2010), (2010, 2024)]
filas = []
for variable in ["d", "Dpc", "PIBEpc"]:
    for inicio, fin in periodos:
        modelo, base = beta_convergencia(variable, inicio, fin)
        T = fin - inicio
        b = modelo.params["log_x0"]
        p = modelo.pvalues["log_x0"]
        # velocidad de convergencia implícita (Barro y Sala-i-Martin)
        if 1 + b * T > 0:
            lam = -np.log(1 + b * T) / T * 100
        else:
            lam = np.nan
        if b < 0 and p < 0.05:
            converge = "Sí"
        else:
            converge = "No"
        filas.append({"Variable": variable,
                      "Periodo": str(inicio) + "-" + str(fin),
                      "n": int(modelo.nobs),
                      "a": modelo.params["Intercept"],
                      "b": b,
                      "e.e.": modelo.bse["log_x0"],
                      "t": modelo.tvalues["log_x0"],
                      "p": p,
                      "sig.": estrellas(p),
                      "R2": modelo.rsquared,
                      "lambda (%)": lam,
                      "¿Beta convergencia?": converge})

tabla = pd.DataFrame(filas)
print("\nBETA CONVERGENCIA DE d, Dpc y PIBEpc")
print(tabla.round(4).to_string(index=False))
tabla.round(5).to_csv("resultados/beta_convergencia.csv", index=False)

# ---------------------------------------------------------------
# 3. Robustez para 1989-2024: quitar entidades
# ---------------------------------------------------------------
variantes = [("Base", None),
             ("Sin Ciudad de México", ["Ciudad de México"]),
             ("Sin Chiapas e Hidalgo", ["Chiapas", "Hidalgo"]),
             ("Sin Campeche y Tabasco", ["Campeche", "Tabasco"])]
filas = []
for nombre, quitar in variantes:
    fila = {"Variante": nombre}
    for variable in ["d", "Dpc", "PIBEpc"]:
        modelo, base = beta_convergencia(variable, 1989, 2024, quitar)
        fila["b " + variable] = round(modelo.params["log_x0"], 4)
        fila["p " + variable] = round(modelo.pvalues["log_x0"], 3)
    fila["n (d)"] = int(beta_convergencia("d", 1989, 2024, quitar)[0].nobs)
    filas.append(fila)
robustez = pd.DataFrame(filas)
print("\nROBUSTEZ 1989-2024")
print(robustez.to_string(index=False))
robustez.to_csv("resultados/robustez.csv", index=False)

# ---------------------------------------------------------------
# 4. Crecimiento medio anual por región
# ---------------------------------------------------------------
modelo_d, base_d = beta_convergencia("d", 1989, 2024)
modelo_y, base_y = beta_convergencia("PIBEpc", 1989, 2024)
crecimiento = pd.DataFrame({"d": base_d["crecimiento"] * 100,
                            "PIBEpc": base_y["crecimiento"] * 100})
crecimiento["region"] = regiones
por_region = crecimiento.groupby("region")[["d", "PIBEpc"]].mean()
print("\nCRECIMIENTO MEDIO ANUAL (%) POR REGIÓN, 1989-2024")
print(por_region.round(2).to_string())
por_region.round(3).to_csv("resultados/crecimiento_por_region.csv")

# ---------------------------------------------------------------
# 5. Dispersión entre entidades (desviación estándar del logaritmo)
# ---------------------------------------------------------------
dispersion = pd.DataFrame()
for variable in ["d", "PIBEpc"]:
    tabla_var = datos.pivot_table(index="entidad", columns="anio", values=variable)
    dispersion[variable] = np.log(tabla_var).std()
dispersion.round(4).to_csv("resultados/dispersion.csv")

# ---------------------------------------------------------------
# 6. Gráficas
# ---------------------------------------------------------------
fig, ejes = plt.subplots(1, 3, figsize=(14, 4.5))
for i, variable in enumerate(["d", "Dpc", "PIBEpc"]):
    modelo, base = beta_convergencia(variable, 1989, 2024)
    eje = ejes[i]
    eje.scatter(base["log_x0"], base["crecimiento"] * 100, color="steelblue")
    x = np.linspace(base["log_x0"].min(), base["log_x0"].max(), 50)
    eje.plot(x, (modelo.params["Intercept"] + modelo.params["log_x0"] * x) * 100, color="black")
    extremos = list(modelo.resid.sort_values().index[:2]) + list(modelo.resid.sort_values().index[-2:])
    for entidad in extremos:
        eje.annotate(entidad, (base.loc[entidad, "log_x0"], base.loc[entidad, "crecimiento"] * 100), fontsize=7)
    eje.set_title(variable + ":  b = " + str(round(modelo.params["log_x0"], 4))
                  + ",  R2 = " + str(round(modelo.rsquared, 2)))
    eje.set_xlabel("ln " + variable + " en 1989")
    eje.set_ylabel("Crecimiento medio anual (%)")
plt.tight_layout()
plt.savefig("resultados/modelos_beta_1989_2024.png", dpi=150)
plt.close()

fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
ejes[0].plot(dispersion.index, dispersion["d"], color="black")
ejes[0].set_title("Dispersión de ln(d)")
ejes[1].plot(dispersion.index, dispersion["PIBEpc"], color="steelblue")
ejes[1].set_title("Dispersión de ln(PIBEpc)")
plt.tight_layout()
plt.savefig("resultados/dispersion.png", dpi=150)
plt.close()

print("\nListo. Tablas y gráficas en la carpeta resultados/")
