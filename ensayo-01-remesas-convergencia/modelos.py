# Ensayo 1: Remesas y convergencia regional en México, 2003-2024
# Paso 3 de 3: modelos de convergencia con remesas.
#
#   A) Corte transversal 2003-2024 (32 entidades, y 31 sin Chiapas):
#        M1 beta absoluta (MCO), M2 beta condicional con remesas (MCO),
#        M3 2SLS: las remesas se instrumentan con el % de viviendas con emigrantes en 2000
#      Para el PIB per cápita no petrolero (principal) y el total.
#   B) Panel de 4 periodos (2003-08, 2008-13, 2013-18, 2018-24) con efectos fijos de estado y periodo:
#        MCO-EF y 2SLS-EF con instrumento shift-share (exposición migratoria x empleo en EE. UU.)
#   C) Robustez
# Errores: robustos (HC1) en corte transversal; agrupados por estado en el panel.
#
# Para correrlo: python modelos.py

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from linearmodels.iv import IV2SLS

os.makedirs("resultados", exist_ok=True)
panel = pd.read_csv("../datos/panel_remesas_pibe_2003_2024.csv")

# ---------------------------------------------------------------
# A) Corte transversal
# ---------------------------------------------------------------
inicio = panel[panel["anio"] == 2003].set_index("cve_ent")
fin = panel[panel["anio"] == 2024].set_index("cve_ent")
T = 2024 - 2003
corte = pd.DataFrame({"entidad": inicio["entidad"]})
corte["g_np"] = np.log(fin["pibe_nopetro_pc_2018"] / inicio["pibe_nopetro_pc_2018"]) / T * 100   # crecimiento anual, %
corte["lny0_np"] = np.log(inicio["pibe_nopetro_pc_2018"])
corte["g_tot"] = np.log(fin["pibe_pc_2018"] / inicio["pibe_pc_2018"]) / T * 100
corte["lny0_tot"] = np.log(inicio["pibe_pc_2018"])
corte["R"] = panel.groupby("cve_ent")["remesas_pct_pibe"].mean()          # remesas % PIB, promedio
corte["R0"] = inicio["remesas_pct_pibe"]                                   # remesas % PIB en 2003
corte["Rpc"] = np.log(panel.groupby("cve_ent")["remesas_pc_2018"].mean())  # ln remesas per cápita
corte["Z"] = inicio["viv_emig_2000"]                                       # instrumento
corte["const"] = 1.0


def estimar(d, y, exogenas, endogena=None, instrumento=None, errores="robust", grupos=None):
    if endogena is None:
        modelo = IV2SLS(d[y], d[exogenas], None, None)   # sin endógena = MCO
    else:
        modelo = IV2SLS(d[y], d[exogenas], d[endogena], d[instrumento])
    if errores == "clustered":
        return modelo.fit(cov_type="clustered", clusters=grupos)
    return modelo.fit(cov_type="robust")


def resumen(r, variable):
    return {"coef": float(r.params[variable]), "se": float(r.std_errors[variable]), "p": float(r.pvalues[variable])}


resultados = {"corte": {}, "panel": {}, "robustez": {}}
for etiqueta, d in [("todos", corte), ("sin_chiapas", corte.drop(7))]:
    for k in ["np", "tot"]:
        y = "g_" + k
        x0 = "lny0_" + k
        m1 = estimar(d, y, ["const", x0])
        m2 = estimar(d, y, ["const", x0, "R"])
        m3 = estimar(d, y, ["const", x0], ["R"], ["Z"])
        diagnostico = m3.first_stage.diagnostics
        resultados["corte"][k + "_" + etiqueta] = {
            "N": int(m1.nobs),
            "M1_absoluta": {"b": resumen(m1, x0), "r2": float(m1.rsquared)},
            "M2_condicional": {"b": resumen(m2, x0), "R": resumen(m2, "R"), "r2": float(m2.rsquared)},
            "M3_2sls": {"b": resumen(m3, x0), "R": resumen(m3, "R"),
                        "F_primera_etapa": float(diagnostico["f.stat"].iloc[0]),
                        "r2_parcial": float(diagnostico["partial.rsquared"].iloc[0]),
                        "wu_hausman_p": float(m3.wu_hausman().pval)}}

robustez = {}
robustez["R0_inicial_mco"] = resumen(estimar(corte, "g_np", ["const", "lny0_np", "R0"]), "R0")
robustez["R0_inicial_2sls"] = resumen(estimar(corte, "g_np", ["const", "lny0_np"], ["R0"], ["Z"]), "R0")
robustez["Rpc_mco"] = resumen(estimar(corte, "g_np", ["const", "lny0_np", "Rpc"]), "Rpc")
robustez["Rpc_2sls"] = resumen(estimar(corte, "g_np", ["const", "lny0_np"], ["Rpc"], ["Z"]), "Rpc")
robustez["sin_chiapas_ni_cdmx_2sls"] = resumen(estimar(corte.drop([7, 9]), "g_np", ["const", "lny0_np"], ["R"], ["Z"]), "R")
robustez["total_sin_campeche_tabasco_2sls"] = resumen(estimar(corte.drop([4, 27]), "g_tot", ["const", "lny0_tot"], ["R"], ["Z"]), "R")
resultados["robustez"]["corte"] = robustez

# ---------------------------------------------------------------
# B) Panel de 4 periodos
# ---------------------------------------------------------------
periodos = [(2003, 2008), (2008, 2013), (2013, 2018), (2018, 2024)]
filas = []
for k, (a0, a1) in enumerate(periodos):
    A = panel[panel["anio"] == a0].set_index("cve_ent")
    B = panel[panel["anio"] == a1].set_index("cve_ent")
    dentro = panel[(panel["anio"] >= a0) & (panel["anio"] < a1)].groupby("cve_ent")   # promedio sin el año final
    for i in A.index:
        filas.append({"cve_ent": i, "periodo": k, "entidad": A.loc[i, "entidad"],
                      "g_np": np.log(B.loc[i, "pibe_nopetro_pc_2018"] / A.loc[i, "pibe_nopetro_pc_2018"]) / (a1 - a0) * 100,
                      "g_tot": np.log(B.loc[i, "pibe_pc_2018"] / A.loc[i, "pibe_pc_2018"]) / (a1 - a0) * 100,
                      "lny0_np": np.log(A.loc[i, "pibe_nopetro_pc_2018"]),
                      "lny0_tot": np.log(A.loc[i, "pibe_pc_2018"]),
                      "R": dentro["remesas_pct_pibe"].mean().loc[i],
                      "Rpc": np.log(dentro["remesas_pc_2018"].mean().loc[i]),
                      "Zh": dentro["z_bartik_hisp"].mean().loc[i],
                      "Zc": dentro["z_bartik_cons"].mean().loc[i]})
periodos_df = pd.DataFrame(filas)
efectos_estado = pd.get_dummies(periodos_df["cve_ent"], prefix="e", drop_first=True, dtype=float)
efectos_periodo = pd.get_dummies(periodos_df["periodo"], prefix="p", drop_first=True, dtype=float)
periodos_df = pd.concat([periodos_df, efectos_estado, efectos_periodo], axis=1)
periodos_df["const"] = 1.0
TODOS_LOS_EFECTOS = ["const"] + list(efectos_estado.columns) + list(efectos_periodo.columns)


def modelos_panel(d, k, instrumento="Zh"):
    y = "g_" + k
    x0 = "lny0_" + k
    # quito las dummies que quedan vacías en submuestras
    efectos = []
    for c in TODOS_LOS_EFECTOS:
        if c == "const" or d[c].abs().sum() > 0:
            efectos.append(c)
    m1 = estimar(d, y, efectos + [x0, "R"], errores="clustered", grupos=d["cve_ent"])
    m2 = estimar(d, y, efectos + [x0], ["R"], [instrumento], errores="clustered", grupos=d["cve_ent"])
    diagnostico = m2.first_stage.diagnostics
    return {"N": int(m1.nobs),
            "MCO_EF": {"b": resumen(m1, x0), "R": resumen(m1, "R"), "r2": float(m1.rsquared)},
            "2SLS_EF": {"b": resumen(m2, x0), "R": resumen(m2, "R"),
                        "F_primera_etapa": float(diagnostico["f.stat"].iloc[0]),
                        "r2_parcial": float(diagnostico["partial.rsquared"].iloc[0])}}


for etiqueta, d in [("todos", periodos_df), ("sin_chiapas", periodos_df[periodos_df["cve_ent"] != 7])]:
    for k in ["np", "tot"]:
        resultados["panel"][k + "_" + etiqueta] = modelos_panel(d, k)
resultados["robustez"]["panel_np_instrumento_construccion"] = modelos_panel(periodos_df, "np", instrumento="Zc")
resultados["robustez"]["panel_np_sin_2018_24"] = modelos_panel(periodos_df[periodos_df["periodo"] < 3], "np")

# velocidad de convergencia implícita (MCO absoluta, no petrolero)
b = resultados["corte"]["np_todos"]["M1_absoluta"]["b"]["coef"] / 100
if 1 + b * 21 > 0:
    resultados["lambda_np"] = float(-np.log(1 + b * 21) / 21)
else:
    resultados["lambda_np"] = None

with open("resultados/modelos.json", "w") as archivo:
    json.dump(resultados, archivo, indent=1)
periodos_df.drop(columns=list(efectos_estado.columns) + list(efectos_periodo.columns)).to_csv("resultados/panel_periodos.csv", index=False)

for k, v in resultados["corte"].items():
    print(k, "N", v["N"],
          "| absoluta b", round(v["M1_absoluta"]["b"]["coef"], 3), "p", round(v["M1_absoluta"]["b"]["p"], 3),
          "| condicional R", round(v["M2_condicional"]["R"]["coef"], 3), "p", round(v["M2_condicional"]["R"]["p"], 3),
          "| 2SLS R", round(v["M3_2sls"]["R"]["coef"], 3), "p", round(v["M3_2sls"]["R"]["p"], 3),
          "F", round(v["M3_2sls"]["F_primera_etapa"], 1))
for k, v in resultados["panel"].items():
    print(k, "N", v["N"], "| MCO-EF R", round(v["MCO_EF"]["R"]["coef"], 3), "p", round(v["MCO_EF"]["R"]["p"], 3),
          "| 2SLS-EF R", round(v["2SLS_EF"]["R"]["coef"], 3), "p", round(v["2SLS_EF"]["R"]["p"], 3),
          "F", round(v["2SLS_EF"]["F_primera_etapa"], 1))
print("lambda:", resultados["lambda_np"])

# ---------------------------------------------------------------
# Figura 5: efecto de las remesas en cada especificación
# ---------------------------------------------------------------
cs = resultados["corte"]
pn = resultados["panel"]
rb = resultados["robustez"]
renglones = [("MCO, todos", cs["np_todos"]["M2_condicional"]["R"], "MCO"),
             ("2SLS, todos", cs["np_todos"]["M3_2sls"]["R"], "2SLS"),
             ("MCO, sin Chiapas", cs["np_sin_chiapas"]["M2_condicional"]["R"], "MCO"),
             ("2SLS, sin Chiapas", cs["np_sin_chiapas"]["M3_2sls"]["R"], "2SLS"),
             ("2SLS, sin Chiapas ni CDMX", rb["corte"]["sin_chiapas_ni_cdmx_2sls"], "2SLS"),
             ("2SLS, remesas iniciales (2003)", rb["corte"]["R0_inicial_2sls"], "2SLS"),
             ("2SLS, PIB total sin CAM y TAB", rb["corte"]["total_sin_campeche_tabasco_2sls"], "2SLS"),
             ("Panel EF, MCO", pn["np_todos"]["MCO_EF"]["R"], "MCO"),
             ("Panel EF, 2SLS (Bartik hispano)", pn["np_todos"]["2SLS_EF"]["R"], "2SLS débil"),
             ("Panel EF, 2SLS (Bartik construcción)", rb["panel_np_instrumento_construccion"]["2SLS_EF"]["R"], "2SLS")]
colores = {"MCO": "#9c9c9c", "2SLS": "#257de0", "2SLS débil": "#84b9f3"}

plt.figure(figsize=(8, 4.5))
y = np.arange(len(renglones))[::-1]
for yi, (etiqueta, d, tipo) in zip(y, renglones):
    plt.hlines(yi, d["coef"] - 1.96 * d["se"], d["coef"] + 1.96 * d["se"], color=colores[tipo], linewidth=1.8)
    if tipo == "2SLS débil":
        plt.plot(d["coef"], yi, "o", color=colores[tipo], markerfacecolor="white")
    else:
        plt.plot(d["coef"], yi, "o", color=colores[tipo])
plt.axvline(0, color="gray", linewidth=0.8)
plt.axhline(2.5, color="#d0d0d0", linestyle=":")
plt.yticks(y, [r[0] for r in renglones], fontsize=8)
plt.xlabel("Efecto de 1 p.p. de remesas/PIB sobre el crecimiento anual del PIB per cápita no petrolero (p.p.)", fontsize=8)
plt.title("Gris: MCO | Azul: 2SLS | Azul claro: 2SLS con instrumento débil (F < 10)", fontsize=8)
plt.tight_layout()
plt.savefig("resultados/e5_coeficientes.png", dpi=150)
plt.close()
