# Práctica 8: gráficas
# Primero hay que correr analisis.py, porque aquí se leen sus resultados.
# Para correrlo: python figuras.py

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

with open("resultados/resultados.json") as archivo:
    res = json.load(archivo)
veintiles = pd.read_csv("resultados/rangorango_veintiles.csv")
heterogeneidad = pd.read_csv("resultados/heterogeneidad.csv")
efectos = pd.read_csv("resultados/efectos_por_edad.csv")
esc_riq = pd.read_csv("resultados/escolaridad_riqueza.csv")

AZUL = "#257de0"
NARANJA = "#f47230"
VERDE = "#00b894"

# ---------------------------------------------------------------
# Figura 1: pesos de cada bien en el índice PCA
# ---------------------------------------------------------------
fig, ejes = plt.subplots(1, 2, figsize=(11, 6))
for eje, clave, titulo in [(ejes[0], "p_joven", "Hogar a los 14 años (25-34 años)"),
                           (ejes[1], "h_todos", "Hogar actual")]:
    c = res["cargas"][clave]
    orden = np.argsort(c["pesos"])
    eje.barh(np.array(c["bienes"])[orden], np.array(c["pesos"])[orden], color=AZUL)
    eje.set_title(titulo + "\nvarianza explicada = " + str(round(c["varianza_pca"] * 100, 1)) + "%")
    eje.tick_params(axis="y", labelsize=7)
    eje.set_xlabel("Peso en el primer componente")
plt.tight_layout()
plt.savefig("resultados/fig1_pesos.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# Figura 2: matriz de quintiles y curva rango-rango
# ---------------------------------------------------------------
fig, ejes = plt.subplots(1, 2, figsize=(11, 4.5))
P = np.array(res["movilidad"]["matriz"]["P"]) * 100
ejes[0].imshow(P, cmap="Blues", vmin=0, vmax=60)
for i in range(5):
    for j in range(5):
        ejes[0].text(j, i, str(round(P[i, j], 1)), ha="center", va="center", fontsize=8)
ejes[0].set_xticks(range(5))
ejes[0].set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"])
ejes[0].set_yticks(range(5))
ejes[0].set_yticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"])
ejes[0].set_xlabel("Quintil de riqueza actual")
ejes[0].set_ylabel("Quintil de riqueza de origen")
ejes[0].set_title("A. Matriz de transición (%)")

base = res["movilidad"]["base"]
ejes[1].scatter(veintiles["x"], veintiles["y"], color=AZUL)
xs = np.linspace(0, 100, 50)
ejes[1].plot(xs, base["alfa"] + base["beta"] * xs, color="black",
             label="Pendiente = " + str(round(base["beta"], 3)))
ejes[1].plot(xs, xs, color="gray", linestyle=":", label="Inmovilidad total (pendiente 1)")
ejes[1].axhline(50, color="gray", linewidth=0.6, linestyle="--", label="Movilidad total (pendiente 0)")
ejes[1].set_xlabel("Percentil de riqueza de origen")
ejes[1].set_ylabel("Percentil de riqueza actual (promedio)")
ejes[1].set_title("B. Curva rango-rango")
ejes[1].legend(fontsize=7)
plt.tight_layout()
plt.savefig("resultados/fig2_movilidad.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# Figura 3: heterogeneidad de la pendiente rango-rango
# ---------------------------------------------------------------
plt.figure(figsize=(7, 4.5))
y = np.arange(len(heterogeneidad))
plt.errorbar(heterogeneidad["beta"], y, xerr=1.96 * heterogeneidad["se"], fmt="o", color="black", ecolor="gray")
plt.axvline(base["beta"], color=AZUL, linestyle="--", label="Nacional")
plt.yticks(y, heterogeneidad["categoria"], fontsize=8)
plt.xlabel("Pendiente rango-rango (IC 95%)")
plt.legend()
plt.tight_layout()
plt.savefig("resultados/fig3_heterogeneidad.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# Figura 4: efecto de cada variable según la edad (modelo 4)
# ---------------------------------------------------------------
plt.figure(figsize=(7, 4.5))
for variable, color in [("Padre", AZUL), ("Madre", NARANJA), ("Riqueza", VERDE)]:
    s = efectos[efectos["variable"] == variable]
    plt.plot(s["edad"], s["efecto"], color=color, label=variable)
    plt.fill_between(s["edad"], s["efecto"] - 1.96 * s["se"], s["efecto"] + 1.96 * s["se"], color=color, alpha=0.2)
plt.axhline(0, color="gray", linewidth=0.8)
plt.xlabel("Edad del informante")
plt.ylabel("Efecto sobre los años de escolaridad")
plt.title("Efecto de cada variable por edad (modelo 4)")
plt.legend()
plt.tight_layout()
plt.savefig("resultados/fig4_educacion.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# Figura 5: escolaridad y riqueza
# ---------------------------------------------------------------
fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
niveles = esc_riq["nivel"].unique()
x = np.arange(len(niveles))
for i, (generacion, color) in enumerate([("Origen", AZUL), ("Actual", VERDE)]):
    s = esc_riq[esc_riq["generacion"] == generacion]
    ejes[0].bar(x + (i - 0.5) * 0.4, s["percentil_medio"], width=0.4, color=color, label=generacion)
    ejes[1].bar(x + (i - 0.5) * 0.4, s["pct_en_Q5"], width=0.4, color=color, label=generacion)
for eje in ejes:
    eje.set_xticks(x)
    eje.set_xticklabels(niveles, fontsize=7)
    eje.legend()
ejes[0].set_ylabel("Percentil medio de riqueza")
ejes[0].set_title("A. Riqueza media por escolaridad")
ejes[1].set_ylabel("% en el quintil más rico")
ejes[1].set_title("B. Proporción en el quintil más rico")
plt.tight_layout()
plt.savefig("resultados/fig5_escolaridad_riqueza.png", dpi=150)
plt.close()

print("Listo. Gráficas en la carpeta resultados/")
