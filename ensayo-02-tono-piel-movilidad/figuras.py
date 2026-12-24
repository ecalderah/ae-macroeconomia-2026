import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

with open("resultados/resultados.json") as archivo:
    res = json.load(archivo)
GRUPOS = ["Oscuro (A-E)", "Medio (F-H)", "Claro (I-K)"]
COLORES = dict(zip(GRUPOS, ["#8c510a", "#d8b365", "#5ab4ac"]))
ENCUESTAS = [("MMSI", "MMSI 2016", "mmsi"), ("EMOVI", "ESRU-EMOVI 2017", "emovi")]


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(f"resultados/{nombre}.png", dpi=150)
    plt.close(fig)


fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
for i, (clave, nombre, _) in enumerate(ENCUESTAS):
    dist = pd.Series(res[clave]["distribucion_tono"]).rename(float).sort_index()
    ejes[0].bar(dist.index + (i - 0.5) * 0.4, dist.values, width=0.4, label=nombre)
    por_tono = pd.DataFrame(res[clave]["por_tono"])
    ejes[1].plot(por_tono["tono"], por_tono["R_actual"], marker="o", label=nombre)
for eje, ylabel, titulo in [(ejes[0], "% de la población", "A. Tono de piel autopercibido"),
                            (ejes[1], "Percentil medio de riqueza actual", "B. Riqueza actual por tono")]:
    eje.set_xticks(range(1, 12), list("ABCDEFGHIJK"))
    eje.set(xlabel="Tono de piel (A = más oscuro, K = más claro)", ylabel=ylabel, title=titulo)
    eje.legend()
guardar(fig, "e2f1_tono")

fig, ejes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for eje, (_, nombre, archivo) in zip(ejes, ENCUESTAS):
    curva = pd.read_csv(f"resultados/curva_{archivo}.csv")
    for g, s in curva.groupby("grupo", sort=False):
        eje.plot(s["x"], s["y"], marker="o", color=COLORES[g], label=g)
    eje.plot([0, 100], [0, 100], color="gray", linestyle=":", linewidth=0.8)
    eje.set(xlabel="Percentil de riqueza de origen", title=nombre)
    eje.legend()
ejes[0].set_ylabel("Percentil de riqueza actual")
guardar(fig, "e2f2_rangos")

MODELOS = [("M1", "M1: mismo origen"), ("M3", "M3: + origen indígena"), ("M3_muestra_M4", "M3 (muestra de M4)"),
           ("M4", "M4: + escolaridad propia")]
fig, eje = plt.subplots(figsize=(8, 4))
for i, ((clave, nombre, _), color) in enumerate(zip(ENCUESTAS, ["black", "steelblue"])):
    brechas = [res[clave]["modelos"][m]["brecha"] for m, _ in MODELOS]
    errores = [1.96 * res[clave]["modelos"][m]["se_brecha"] for m, _ in MODELOS]
    eje.errorbar(brechas, np.arange(len(MODELOS)) + (i - 0.5) * 0.3, xerr=errores, fmt="o", color=color, label=nombre)
eje.axvline(0, color="gray", linewidth=0.8)
eje.set_yticks(range(len(MODELOS)), [m[1] for m in MODELOS])
eje.invert_yaxis()
eje.set_xlabel("Ventaja de la piel clara sobre la oscura (percentiles de riqueza actual), IC 95%")
eje.legend()
guardar(fig, "e2f3_brecha")

fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
for i, (clave, nombre, _) in enumerate(ENCUESTAS):
    desc = pd.DataFrame(res[clave]["descriptivos"])
    for eje, columna in zip(ejes, ("P11", "ascenso_40_a_40")):
        eje.bar(np.arange(3) + (i - 0.5) * 0.4, desc[columna], width=0.4, label=nombre)
for eje, titulo in zip(ejes, ("A. Nacen en el quintil más pobre y se quedan",
                              "B. Nacen en el 40% más pobre y llegan al 40% más rico")):
    eje.set_xticks(range(3), GRUPOS)
    eje.set(ylabel="%", title=titulo)
    eje.legend()
guardar(fig, "e2f4_extremos")
