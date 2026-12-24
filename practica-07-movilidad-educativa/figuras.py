# Práctica 7: gráficas
# Primero hay que correr analisis.py, porque aquí se leen sus resultados.
# Para correrlo: python figuras.py

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

entidades = pd.read_csv("resultados/resultados_entidades.csv")
heterogeneidad = pd.read_csv("resultados/heterogeneidad.csv")
with open("resultados/resultados.json") as archivo:
    res = json.load(archivo)

niveles = ["Menos que\nprimaria", "Primaria", "Secundaria", "Media\nsuperior", "Superior"]
AZUL = "#257de0"      # padre
NARANJA = "#f47230"   # madre

# ---------------------------------------------------------------
# Figura 1: matrices de transición
# ---------------------------------------------------------------
fig, ejes = plt.subplots(1, 2, figsize=(11, 4.8))
for eje, progenitor, titulo in [(ejes[0], "p", "Padre -> hijo(a)"), (ejes[1], "m", "Madre -> hijo(a)")]:
    P = np.array(res["matrices"][progenitor]["P"]) * 100
    eje.imshow(P, cmap="Blues", vmin=0, vmax=100)
    for i in range(5):
        for j in range(5):
            if P[i, j] > 50:
                color = "white"
            else:
                color = "black"
            eje.text(j, i, str(round(P[i, j], 1)), ha="center", va="center", color=color, fontsize=8)
    eje.set_xticks(range(5))
    eje.set_xticklabels(niveles, fontsize=7)
    eje.set_yticks(range(5))
    eje.set_yticklabels(niveles, fontsize=7)
    eje.set_xlabel("Nivel del hijo(a)")
    eje.set_title(titulo + "  (Shorrocks = " + str(round(res["matrices"][progenitor]["indices"]["shorrocks"], 3)) + ")")
ejes[0].set_ylabel("Nivel del padre")
ejes[1].set_ylabel("Nivel de la madre")
plt.tight_layout()
plt.savefig("resultados/fig1_matrices.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# Figura 2: distribución por nivel educativo de padres e hijos
# ---------------------------------------------------------------
x = np.arange(5)
plt.figure(figsize=(8, 4))
plt.bar(x - 0.27, np.array(res["matrices"]["p"]["origen"]) * 100, width=0.27, color=AZUL, label="Padres")
plt.bar(x, np.array(res["matrices"]["m"]["origen"]) * 100, width=0.27, color=NARANJA, label="Madres")
plt.bar(x + 0.27, np.array(res["matrices"]["p"]["destino"]) * 100, width=0.27, color="#00b894", label="Hijos(as)")
plt.xticks(x, niveles, fontsize=8)
plt.ylabel("% de la población")
plt.title("Expansión educativa entre generaciones")
plt.legend()
plt.tight_layout()
plt.savefig("resultados/fig2_expansion.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# Figura 3: curva del Gran Gatsby (beta contra Gini)
# ---------------------------------------------------------------
fig, ejes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for eje, columna, color, titulo in [(ejes[0], "beta_P", AZUL, "Padre"), (ejes[1], "beta_M", NARANJA, "Madre")]:
    eje.scatter(entidades["gini"], entidades[columna], color=color)
    for i, fila in entidades.iterrows():
        eje.annotate(fila["estado"], (fila["gini"], fila[columna]), fontsize=6)
    g = res["gatsby"][columna]
    xs = np.linspace(entidades["gini"].min(), entidades["gini"].max(), 50)
    eje.plot(xs, g["a"] + g["b"] * xs, color="black")
    eje.set_title(titulo + ": pendiente = " + str(round(g["b"], 2)) + " (p = " + str(round(g["p"], 2)) + ")")
    eje.set_xlabel("Coeficiente de Gini (2016)")
ejes[0].set_ylabel("Beta intergeneracional")
plt.tight_layout()
plt.savefig("resultados/fig3_gatsby.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# Figura 4: diferencia beta_madre - beta_padre por entidad (IC 95% bootstrap)
# ---------------------------------------------------------------
orden = entidades.sort_values("dif_beta")
plt.figure(figsize=(7, 8))
y = np.arange(len(orden))
plt.errorbar(orden["dif_beta"], y,
             xerr=[orden["dif_beta"] - orden["dif_inf"], orden["dif_sup"] - orden["dif_beta"]],
             fmt="o", color="black", ecolor="gray", capsize=2)
plt.axvline(0, color="gray", linewidth=0.8)
plt.yticks(y, orden["estado"], fontsize=7)
plt.xlabel("beta madre - beta padre (IC 95%, bootstrap)")
plt.title("¿Quién transmite más escolaridad?")
plt.tight_layout()
plt.savefig("resultados/fig4_diferencias.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# Figura 5: beta contra la escolaridad media de los padres en la entidad
# ---------------------------------------------------------------
plt.figure(figsize=(7, 4.5))
plt.scatter(entidades["media_prog_P"], entidades["beta_P"], color=AZUL, label="Padre")
plt.scatter(entidades["media_prog_M"], entidades["beta_M"], color=NARANJA, label="Madre")
plt.xlabel("Escolaridad media del progenitor en la entidad (años)")
plt.ylabel("Beta intergeneracional")
plt.legend()
plt.tight_layout()
plt.savefig("resultados/fig5_beta_nivel.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# Figura 6: heterogeneidad nacional
# ---------------------------------------------------------------
plt.figure(figsize=(7, 4))
y = np.arange(len(heterogeneidad))
plt.errorbar(heterogeneidad["beta_P"], y + 0.15, xerr=1.96 * heterogeneidad["se_P"], fmt="o", color=AZUL, label="Padre")
plt.errorbar(heterogeneidad["beta_M"], y - 0.15, xerr=1.96 * heterogeneidad["se_M"], fmt="o", color=NARANJA, label="Madre")
plt.yticks(y, heterogeneidad["grupo"], fontsize=8)
plt.xlabel("Beta intergeneracional nacional (IC 95%)")
plt.legend()
plt.tight_layout()
plt.savefig("resultados/fig6_heterogeneidad.png", dpi=150)
plt.close()

print("Listo. Gráficas en la carpeta resultados/")
