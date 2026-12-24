import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.filters.bk_filter import bkfilter
from statsmodels.tsa.filters.hp_filter import hpfilter
from statsmodels.tsa.stattools import acf

os.makedirs("resultados", exist_ok=True)
datos = pd.read_csv("../datos/mexico_1960_2025.csv", index_col="anio")
VARIABLES = {"PIB": "PIB", "Consumo": "C", "InversionBruta": "I (bruta)", "Gobierno": "G",
             "Exportaciones": "X", "Importaciones": "M", "PrimarioVA": "VA Primario",
             "SecundarioVA": "VA Secundario", "TerciarioVA": "VA Terciario", "DesempleoNum": "Desempleo"}
REZAGOS = range(5, -6, -1)
COLUMNAS = [f"x(t{-k:+d})" if k else "x(t)" for k in REZAGOS]


def ciclo_bk(serie, K=3):
    s = np.log(serie.dropna())
    return pd.Series(np.ravel(bkfilter(s, 2, 8, K)), index=s.index[K:-K])


def ciclos_bk(K=3):
    return pd.DataFrame({v: ciclo_bk(datos[v], K) for v in VARIABLES})


def correlacion_cruzada(x, y, k):
    x, y = (s - s.mean() for s in pd.concat([x, y], axis=1).dropna().T.values)
    producto = x[k:] * y[:len(y) - k] if k >= 0 else x[:k] * y[-k:]
    return producto.sum() / np.sqrt((x ** 2).sum() * (y ** 2).sum())


def tabla_resumen(ciclos):
    filas = {}
    for v, nombre in VARIABLES.items():
        c = ciclos[v].dropna()
        filas[nombre] = {"Muestra": f"{c.index.min()}-{c.index.max()}", "SD": c.std(),
                         **{col: correlacion_cruzada(c, ciclos["PIB"], k) for k, col in zip(REZAGOS, COLUMNAS)},
                         "Variabilidad relativa": c.std() / ciclos["PIB"].std()}
    return pd.DataFrame.from_dict(filas, orient="index")


ciclos = ciclos_bk()
ciclos_hp = pd.DataFrame({v: hpfilter(np.log(datos[v].dropna()), lamb=100)[0] for v in VARIABLES})
tabla = tabla_resumen(ciclos)
tabla_hp = tabla_resumen(ciclos_hp)
persistencia = pd.DataFrame({VARIABLES[v]: acf(ciclos[v].dropna(), nlags=5)[1:] for v in VARIABLES},
                            index=[f"rho_{i}" for i in range(1, 6)]).T

cualitativa = {}
for nombre in tabla.index[1:]:
    r = tabla.loc[nombre, COLUMNAS].astype(float)
    maximo = r.abs().idxmax()
    tipo = "Procíclica" if r["x(t)"] > 0 else "Contracíclica"
    cualitativa[nombre] = {"x(t)": r["x(t)"], "Tipo": tipo + (" (débil)" if abs(r["x(t)"]) < 0.3 else ""),
                           "Máximo en": maximo, "Valor": r[maximo],
                           "Fase": "Coincidente" if maximo == "x(t)" else "Rezagada" if "t-" in maximo else "Líder",
                           "SD rel.": tabla.loc[nombre, "Variabilidad relativa"],
                           "rho_1": persistencia.loc[nombre, "rho_1"]}
cualitativa = pd.DataFrame.from_dict(cualitativa, orient="index").round(2)

comparacion = pd.DataFrame({"r HP": tabla_hp["x(t)"], "r BK": tabla["x(t)"],
                            "SD rel. HP": tabla_hp["Variabilidad relativa"],
                            "SD rel. BK": tabla["Variabilidad relativa"]})
robustez = pd.concat({f"K={K}": tabla_resumen(ciclos_bk(K))[["x(t)", "Variabilidad relativa"]] for K in (2, 3, 4)},
                     axis=1)

tabla.round(4).to_csv("resultados/tabla_resumen_bk.csv")
persistencia.round(4).to_csv("resultados/persistencia_bk.csv")
cualitativa.to_csv("resultados/tabla_cualitativa_bk.csv")
comparacion.round(3).to_csv("resultados/comparacion_hp_bk.csv")
robustez.round(3).to_csv("resultados/robustez_k.csv")

fig, eje = plt.subplots(figsize=(8, 4))
eje.plot(ciclos_hp["PIB"] * 100, label="HP (lambda = 100)", color="gray")
eje.plot(ciclos["PIB"] * 100, label="BK (2-8 años, K = 3)", color="black")
eje.axhline(0, color="gray", linewidth=0.8)
eje.set(title="Ciclo del PIB de México: HP y Baxter-King", ylabel="% de la tendencia")
eje.legend()
fig.tight_layout()
fig.savefig("resultados/ciclo_pib_hp_bk.png", dpi=150)
plt.close(fig)

for v, nombre in list(VARIABLES.items())[1:]:
    fig, eje = plt.subplots(figsize=(8, 4))
    eje.plot(ciclos["PIB"] * 100, label="PIB", color="black")
    eje.plot(ciclos[v] * 100, label=nombre)
    eje.axhline(0, color="gray", linewidth=0.8)
    eje.set(title=f"Ciclo BK: PIB y {nombre}  (r = {tabla.loc[nombre, 'x(t)']:.2f})", ylabel="% de la tendencia")
    eje.legend()
    fig.tight_layout()
    fig.savefig(f"resultados/pib_vs_{v}_bk.png", dpi=150)
    plt.close(fig)

print(comparacion.round(3).to_string())
