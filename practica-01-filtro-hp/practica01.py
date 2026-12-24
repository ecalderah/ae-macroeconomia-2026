import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.filters.hp_filter import hpfilter
from statsmodels.tsa.stattools import acf

os.makedirs("resultados", exist_ok=True)
datos = pd.read_csv("../datos/mexico_1960_2025.csv", index_col="anio")
VARIABLES = {"PIB": "PIB", "Consumo": "C", "InversionBruta": "I (bruta)", "Gobierno": "G",
             "Exportaciones": "X", "Importaciones": "M", "PrimarioVA": "VA Primario",
             "SecundarioVA": "VA Secundario", "TerciarioVA": "VA Terciario", "DesempleoNum": "Desempleo"}
REZAGOS = range(5, -6, -1)
COLUMNAS = [f"x(t{-k:+d})" if k else "x(t)" for k in REZAGOS]

filtrado = {v: hpfilter(np.log(datos[v].dropna()), lamb=100) for v in VARIABLES}
ciclos = pd.DataFrame({v: c for v, (c, t) in filtrado.items()})
tendencias = pd.DataFrame({v: t for v, (c, t) in filtrado.items()})


def correlacion_cruzada(x, y, k):
    x, y = (s - s.mean() for s in pd.concat([x, y], axis=1).dropna().T.values)
    producto = x[k:] * y[:len(y) - k] if k >= 0 else x[:k] * y[-k:]
    return producto.sum() / np.sqrt((x ** 2).sum() * (y ** 2).sum())


filas = {}
for v, nombre in VARIABLES.items():
    c = ciclos[v].dropna()
    filas[nombre] = {"Muestra": f"{c.index.min()}-{c.index.max()}", "SD": c.std(),
                     **{col: correlacion_cruzada(c, ciclos["PIB"], k) for k, col in zip(REZAGOS, COLUMNAS)},
                     "Variabilidad relativa": c.std() / ciclos["PIB"].std()}
tabla = pd.DataFrame.from_dict(filas, orient="index")

persistencia = pd.DataFrame({VARIABLES[v]: acf(ciclos[v].dropna(), nlags=5)[1:] for v in VARIABLES},
                            index=[f"rho_{i}" for i in range(1, 6)]).T

cualitativa = {}
for nombre in tabla.index[1:]:
    r = tabla.loc[nombre, COLUMNAS].astype(float)
    maximo = r.abs().idxmax()
    cualitativa[nombre] = {"x(t)": r["x(t)"], "Tipo": "Procíclica" if r["x(t)"] > 0 else "Contracíclica",
                           "Máximo en": maximo, "Valor": r[maximo],
                           "Fase": "Coincidente" if maximo == "x(t)" else "Rezagada" if "t-" in maximo else "Líder",
                           "SD rel.": tabla.loc[nombre, "Variabilidad relativa"],
                           "rho_1": persistencia.loc[nombre, "rho_1"]}
cualitativa = pd.DataFrame.from_dict(cualitativa, orient="index").round(2)

tabla.round(4).to_csv("resultados/tabla_resumen_hp.csv")
persistencia.round(4).to_csv("resultados/persistencia_hp.csv")
cualitativa.to_csv("resultados/tabla_cualitativa_hp.csv")

fig, ejes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
ejes[0].plot(np.log(datos["PIB"]), label="log(PIB)")
ejes[0].plot(tendencias["PIB"], label="Tendencia HP")
ejes[0].legend()
ejes[1].plot(ciclos["PIB"] * 100, color="black")
ejes[1].axhline(0, color="gray", linewidth=0.8)
ejes[1].set_ylabel("Ciclo (% de la tendencia)")
fig.tight_layout()
fig.savefig("resultados/ciclo_pib_hp.png", dpi=150)
plt.close(fig)

for v, nombre in list(VARIABLES.items())[1:]:
    fig, eje = plt.subplots(figsize=(8, 4))
    eje.plot(ciclos["PIB"] * 100, label="PIB", color="black")
    eje.plot(ciclos[v] * 100, label=nombre)
    eje.axhline(0, color="gray", linewidth=0.8)
    eje.set(title=f"Ciclo HP: PIB y {nombre}  (r = {tabla.loc[nombre, 'x(t)']:.2f})", ylabel="% de la tendencia")
    eje.legend()
    fig.tight_layout()
    fig.savefig(f"resultados/pib_vs_{v}_hp.png", dpi=150)
    plt.close(fig)

print(cualitativa.to_string())
