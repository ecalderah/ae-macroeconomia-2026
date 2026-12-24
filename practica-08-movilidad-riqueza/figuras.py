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
AZUL, NARANJA, VERDE = "#257de0", "#f47230", "#00b894"
base = res["movilidad"]["base"]


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(f"resultados/{nombre}.png", dpi=150)
    plt.close(fig)


fig, ejes = plt.subplots(1, 2, figsize=(11, 6))
for eje, clave, titulo in [(ejes[0], "p_joven", "Hogar a los 14 años (25-34 años)"), (ejes[1], "h_todos", "Hogar actual")]:
    c = res["cargas"][clave]
    orden = np.argsort(c["pesos"])
    eje.barh(np.array(c["bienes"])[orden], np.array(c["pesos"])[orden], color=AZUL)
    eje.set(title=f"{titulo}\nvarianza explicada = {c['varianza_pca']:.1%}", xlabel="Peso en el primer componente")
    eje.tick_params(axis="y", labelsize=7)
guardar(fig, "fig1_pesos")

fig, ejes = plt.subplots(1, 2, figsize=(11, 4.5))
P = np.array(res["movilidad"]["matriz"]["P"]) * 100
quintiles = [f"Q{i}" for i in range(1, 6)]
ejes[0].imshow(P, cmap="Blues", vmin=0, vmax=60)
for (i, j), valor in np.ndenumerate(P):
    ejes[0].text(j, i, f"{valor:.1f}", ha="center", va="center", fontsize=8)
ejes[0].set_xticks(range(5), quintiles)
ejes[0].set_yticks(range(5), quintiles)
ejes[0].set(xlabel="Quintil de riqueza actual", ylabel="Quintil de riqueza de origen", title="A. Matriz de transición (%)")
xs = np.linspace(0, 100, 50)
ejes[1].scatter(veintiles["x"], veintiles["y"], color=AZUL)
ejes[1].plot(xs, base["alfa"] + base["beta"] * xs, color="black", label=f"Pendiente = {base['beta']:.3f}")
ejes[1].plot(xs, xs, color="gray", linestyle=":", label="Inmovilidad total (pendiente 1)")
ejes[1].axhline(50, color="gray", linewidth=0.6, linestyle="--", label="Movilidad total (pendiente 0)")
ejes[1].set(xlabel="Percentil de riqueza de origen", ylabel="Percentil de riqueza actual (promedio)",
            title="B. Curva rango-rango")
ejes[1].legend(fontsize=7)
guardar(fig, "fig2_movilidad")

fig, eje = plt.subplots(figsize=(7, 4.5))
eje.errorbar(heterogeneidad["beta"], range(len(heterogeneidad)), xerr=1.96 * heterogeneidad["se"], fmt="o",
             color="black", ecolor="gray")
eje.axvline(base["beta"], color=AZUL, linestyle="--", label="Nacional")
eje.set_yticks(range(len(heterogeneidad)), heterogeneidad["categoria"], fontsize=8)
eje.set_xlabel("Pendiente rango-rango (IC 95%)")
eje.legend()
guardar(fig, "fig3_heterogeneidad")

fig, eje = plt.subplots(figsize=(7, 4.5))
for variable, color in [("Padre", AZUL), ("Madre", NARANJA), ("Riqueza", VERDE)]:
    s = efectos[efectos["variable"] == variable]
    eje.plot(s["edad"], s["efecto"], color=color, label=variable)
    eje.fill_between(s["edad"], s["efecto"] - 1.96 * s["se"], s["efecto"] + 1.96 * s["se"], color=color, alpha=0.2)
eje.axhline(0, color="gray", linewidth=0.8)
eje.set(xlabel="Edad del informante", ylabel="Efecto sobre los años de escolaridad",
        title="Efecto de cada variable por edad (modelo 4)")
eje.legend()
guardar(fig, "fig4_educacion")

fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
niveles = esc_riq["nivel"].unique()
x = np.arange(len(niveles))
for i, (gen, color) in enumerate([("Origen", AZUL), ("Actual", VERDE)]):
    s = esc_riq[esc_riq["generacion"] == gen]
    ejes[0].bar(x + (i - 0.5) * 0.4, s["percentil_medio"], width=0.4, color=color, label=gen)
    ejes[1].bar(x + (i - 0.5) * 0.4, s["pct_en_Q5"], width=0.4, color=color, label=gen)
for eje, ylabel, titulo in [(ejes[0], "Percentil medio de riqueza", "A. Riqueza media por escolaridad"),
                            (ejes[1], "% en el quintil más rico", "B. Proporción en el quintil más rico")]:
    eje.set_xticks(x, niveles, fontsize=7)
    eje.set(ylabel=ylabel, title=titulo)
    eje.legend()
guardar(fig, "fig5_escolaridad_riqueza")
