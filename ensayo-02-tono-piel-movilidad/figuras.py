# Ensayo 2: gráficas
# Primero hay que correr analisis.py, porque aquí se leen sus resultados.
# Para correrlo: python figuras.py

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

with open("resultados/resultados.json") as archivo:
    res = json.load(archivo)

GRUPOS = ["Oscuro (A-E)", "Medio (F-H)", "Claro (I-K)"]
COLORES = {"Oscuro (A-E)": "#8c510a", "Medio (F-H)": "#d8b365", "Claro (I-K)": "#5ab4ac"}
ENCUESTAS = [("MMSI", "MMSI 2016", "mmsi"), ("EMOVI", "ESRU-EMOVI 2017", "emovi")]
LETRAS = "ABCDEFGHIJK"

# ---------------------------------------------------------------
# Figura 1: distribución del tono y riqueza actual por tono
# ---------------------------------------------------------------
fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
for i, (clave, nombre, archivo) in enumerate(ENCUESTAS):
    dist = pd.Series(res[clave]["distribucion_tono"])
    dist.index = dist.index.astype(float)
    dist = dist.sort_index()
    desplazamiento = (i - 0.5) * 0.4
    ejes[0].bar(dist.index + desplazamiento, dist.values, width=0.4, label=nombre)
    por_tono = pd.DataFrame(res[clave]["por_tono"])
    ejes[1].plot(por_tono["tono"], por_tono["R_actual"], marker="o", label=nombre)
for eje in ejes:
    eje.set_xticks(range(1, 12))
    eje.set_xticklabels(list(LETRAS))
    eje.set_xlabel("Tono de piel (A = más oscuro, K = más claro)")
    eje.legend()
ejes[0].set_ylabel("% de la población")
ejes[0].set_title("A. Tono de piel autopercibido")
ejes[1].set_ylabel("Percentil medio de riqueza actual")
ejes[1].set_title("B. Riqueza actual por tono")
plt.tight_layout()
plt.savefig("resultados/e2f1_tono.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# Figura 2: curvas rango-rango por grupo de tono
# ---------------------------------------------------------------
fig, ejes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for eje, (clave, nombre, archivo) in zip(ejes, ENCUESTAS):
    curva = pd.read_csv("resultados/curva_" + archivo + ".csv")
    for g in GRUPOS:
        s = curva[curva["grupo"] == g]
        eje.plot(s["x"], s["y"], marker="o", color=COLORES[g], label=g)
    eje.plot([0, 100], [0, 100], color="gray", linestyle=":", linewidth=0.8)
    eje.set_xlabel("Percentil de riqueza de origen")
    eje.set_title(nombre)
    eje.legend()
ejes[0].set_ylabel("Percentil de riqueza actual")
plt.tight_layout()
plt.savefig("resultados/e2f2_rangos.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# Figura 3: brecha claro - oscuro con el mismo origen, en cada modelo
# ---------------------------------------------------------------
modelos = [("M1", "M1: mismo origen"), ("M3", "M3: + origen indígena"),
           ("M3_muestra_M4", "M3 (muestra de M4)"), ("M4", "M4: + escolaridad propia")]
plt.figure(figsize=(8, 4))
for i, (clave, nombre, archivo) in enumerate(ENCUESTAS):
    for j, (m, etiqueta) in enumerate(modelos):
        brecha = res[clave]["modelos"][m]["brecha"]
        se = res[clave]["modelos"][m]["se_brecha"]
        y = j + (i - 0.5) * 0.3
        if j == 0:
            plt.errorbar(brecha, y, xerr=1.96 * se, fmt="o", color=["black", "steelblue"][i], label=nombre)
        else:
            plt.errorbar(brecha, y, xerr=1.96 * se, fmt="o", color=["black", "steelblue"][i])
plt.axvline(0, color="gray", linewidth=0.8)
plt.yticks(range(len(modelos)), [m[1] for m in modelos])
plt.gca().invert_yaxis()
plt.xlabel("Ventaja de la piel clara sobre la oscura (percentiles de riqueza actual), IC 95%")
plt.legend()
plt.tight_layout()
plt.savefig("resultados/e2f3_brecha.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# Figura 4: quedarse abajo y subir, por grupo de tono
# ---------------------------------------------------------------
fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
x = np.arange(3)
for i, (clave, nombre, archivo) in enumerate(ENCUESTAS):
    desc = pd.DataFrame(res[clave]["descriptivos"])
    ejes[0].bar(x + (i - 0.5) * 0.4, desc["P11"], width=0.4, label=nombre)
    ejes[1].bar(x + (i - 0.5) * 0.4, desc["ascenso_40_a_40"], width=0.4, label=nombre)
for eje in ejes:
    eje.set_xticks(x)
    eje.set_xticklabels(GRUPOS)
    eje.set_ylabel("%")
    eje.legend()
ejes[0].set_title("A. Nacen en el quintil más pobre y se quedan")
ejes[1].set_title("B. Nacen en el 40% más pobre y llegan al 40% más rico")
plt.tight_layout()
plt.savefig("resultados/e2f4_extremos.png", dpi=150)
plt.close()

print("Listo. Gráficas en la carpeta resultados/")
