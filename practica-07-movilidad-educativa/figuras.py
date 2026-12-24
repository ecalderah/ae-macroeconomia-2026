import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

entidades = pd.read_csv("resultados/resultados_entidades.csv")
heterogeneidad = pd.read_csv("resultados/heterogeneidad.csv")
with open("resultados/resultados.json") as archivo:
    res = json.load(archivo)
NIVELES = ["Menos que\nprimaria", "Primaria", "Secundaria", "Media\nsuperior", "Superior"]
AZUL, NARANJA, VERDE = "#257de0", "#f47230", "#00b894"


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(f"resultados/{nombre}.png", dpi=150)
    plt.close(fig)


fig, ejes = plt.subplots(1, 2, figsize=(11, 4.8))
for eje, p, titulo, etiqueta in [(ejes[0], "p", "Padre", "del padre"), (ejes[1], "m", "Madre", "de la madre")]:
    P = np.array(res["matrices"][p]["P"]) * 100
    eje.imshow(P, cmap="Blues", vmin=0, vmax=100)
    for (i, j), valor in np.ndenumerate(P):
        eje.text(j, i, f"{valor:.1f}", ha="center", va="center", fontsize=8, color="white" if valor > 50 else "black")
    eje.set_xticks(range(5), NIVELES, fontsize=7)
    eje.set_yticks(range(5), NIVELES, fontsize=7)
    eje.set(xlabel="Nivel del hijo(a)", ylabel=f"Nivel {etiqueta}",
            title=f"{titulo} -> hijo(a)  (Shorrocks = {res['matrices'][p]['indices']['shorrocks']:.3f})")
guardar(fig, "fig1_matrices")

fig, eje = plt.subplots(figsize=(8, 4))
x = np.arange(5)
for dx, datos, color, etiqueta in [(-0.27, res["matrices"]["p"]["origen"], AZUL, "Padres"),
                                   (0, res["matrices"]["m"]["origen"], NARANJA, "Madres"),
                                   (0.27, res["matrices"]["p"]["destino"], VERDE, "Hijos(as)")]:
    eje.bar(x + dx, np.array(datos) * 100, width=0.27, color=color, label=etiqueta)
eje.set_xticks(x, NIVELES, fontsize=8)
eje.set(ylabel="% de la población", title="Expansión educativa entre generaciones")
eje.legend()
guardar(fig, "fig2_expansion")

fig, ejes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
xs = np.linspace(entidades["gini"].min(), entidades["gini"].max(), 50)
for eje, y, color, titulo in [(ejes[0], "beta_P", AZUL, "Padre"), (ejes[1], "beta_M", NARANJA, "Madre")]:
    g = res["gatsby"][y]
    eje.scatter(entidades["gini"], entidades[y], color=color)
    for _, fila in entidades.iterrows():
        eje.annotate(fila["estado"], (fila["gini"], fila[y]), fontsize=6)
    eje.plot(xs, g["a"] + g["b"] * xs, color="black")
    eje.set(title=f"{titulo}: pendiente = {g['b']:.2f} (p = {g['p']:.2f})", xlabel="Coeficiente de Gini (2016)")
ejes[0].set_ylabel("Beta intergeneracional")
guardar(fig, "fig3_gatsby")

orden = entidades.sort_values("dif_beta")
fig, eje = plt.subplots(figsize=(7, 8))
eje.errorbar(orden["dif_beta"], range(len(orden)), fmt="o", color="black", ecolor="gray", capsize=2,
             xerr=[orden["dif_beta"] - orden["dif_inf"], orden["dif_sup"] - orden["dif_beta"]])
eje.axvline(0, color="gray", linewidth=0.8)
eje.set_yticks(range(len(orden)), orden["estado"], fontsize=7)
eje.set(xlabel="beta madre - beta padre (IC 95%, bootstrap)", title="¿Quién transmite más escolaridad?")
guardar(fig, "fig4_diferencias")

fig, eje = plt.subplots(figsize=(7, 4.5))
eje.scatter(entidades["media_prog_P"], entidades["beta_P"], color=AZUL, label="Padre")
eje.scatter(entidades["media_prog_M"], entidades["beta_M"], color=NARANJA, label="Madre")
eje.set(xlabel="Escolaridad media del progenitor en la entidad (años)", ylabel="Beta intergeneracional")
eje.legend()
guardar(fig, "fig5_beta_nivel")

fig, eje = plt.subplots(figsize=(7, 4))
y = np.arange(len(heterogeneidad))
for p, dy, color, etiqueta in [("P", 0.15, AZUL, "Padre"), ("M", -0.15, NARANJA, "Madre")]:
    eje.errorbar(heterogeneidad[f"beta_{p}"], y + dy, xerr=1.96 * heterogeneidad[f"se_{p}"], fmt="o",
                 color=color, label=etiqueta)
eje.set_yticks(y, heterogeneidad["grupo"], fontsize=8)
eje.set_xlabel("Beta intergeneracional nacional (IC 95%)")
eje.legend()
guardar(fig, "fig6_heterogeneidad")
