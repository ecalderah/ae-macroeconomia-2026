import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from linearmodels.iv import IV2SLS

os.makedirs("resultados", exist_ok=True)
panel = pd.read_csv("../datos/panel_remesas_pibe_2003_2024.csv")


def crecimiento_y_nivel(a0, a1, dentro):
    A, B = (panel[panel["anio"] == a].set_index("cve_ent") for a in (a0, a1))
    return pd.DataFrame({
        "entidad": A["entidad"],
        "g_np": np.log(B["pibe_nopetro_pc_2018"] / A["pibe_nopetro_pc_2018"]) / (a1 - a0) * 100,
        "lny0_np": np.log(A["pibe_nopetro_pc_2018"]),
        "g_tot": np.log(B["pibe_pc_2018"] / A["pibe_pc_2018"]) / (a1 - a0) * 100,
        "lny0_tot": np.log(A["pibe_pc_2018"]),
        "R": dentro["remesas_pct_pibe"].mean(), "Rpc": np.log(dentro["remesas_pc_2018"].mean()), "const": 1.0})


corte = crecimiento_y_nivel(2003, 2024, panel.groupby("cve_ent"))
corte["R0"] = panel[panel["anio"] == 2003].set_index("cve_ent")["remesas_pct_pibe"]
corte["Z"] = panel[panel["anio"] == 2003].set_index("cve_ent")["viv_emig_2000"]


def estimar(d, y, exogenas, endogena=None, instrumento=None, grupos=None):
    m = IV2SLS(d[y], d[exogenas], None if endogena is None else d[endogena],
               None if instrumento is None else d[instrumento])
    return m.fit(cov_type="clustered", clusters=grupos) if grupos is not None else m.fit(cov_type="robust")


def resumen(r, variable):
    return {"coef": float(r.params[variable]), "se": float(r.std_errors[variable]), "p": float(r.pvalues[variable])}


def primera_etapa(r):
    diagnostico = r.first_stage.diagnostics
    return {"F_primera_etapa": float(diagnostico["f.stat"].iloc[0]),
            "r2_parcial": float(diagnostico["partial.rsquared"].iloc[0])}


resultados = {"corte": {}, "panel": {}, "robustez": {}}
for etiqueta, d in [("todos", corte), ("sin_chiapas", corte.drop(7))]:
    for k in ("np", "tot"):
        y, x0 = f"g_{k}", f"lny0_{k}"
        m1, m2 = estimar(d, y, ["const", x0]), estimar(d, y, ["const", x0, "R"])
        m3 = estimar(d, y, ["const", x0], ["R"], ["Z"])
        resultados["corte"][f"{k}_{etiqueta}"] = {
            "N": int(m1.nobs), "M1_absoluta": {"b": resumen(m1, x0), "r2": float(m1.rsquared)},
            "M2_condicional": {"b": resumen(m2, x0), "R": resumen(m2, "R"), "r2": float(m2.rsquared)},
            "M3_2sls": {"b": resumen(m3, x0), "R": resumen(m3, "R"), **primera_etapa(m3),
                        "wu_hausman_p": float(m3.wu_hausman().pval)}}
resultados["robustez"]["corte"] = {
    "R0_inicial_mco": resumen(estimar(corte, "g_np", ["const", "lny0_np", "R0"]), "R0"),
    "R0_inicial_2sls": resumen(estimar(corte, "g_np", ["const", "lny0_np"], ["R0"], ["Z"]), "R0"),
    "Rpc_mco": resumen(estimar(corte, "g_np", ["const", "lny0_np", "Rpc"]), "Rpc"),
    "Rpc_2sls": resumen(estimar(corte, "g_np", ["const", "lny0_np"], ["Rpc"], ["Z"]), "Rpc"),
    "sin_chiapas_ni_cdmx_2sls": resumen(estimar(corte.drop([7, 9]), "g_np", ["const", "lny0_np"], ["R"], ["Z"]), "R"),
    "total_sin_campeche_tabasco_2sls": resumen(estimar(corte.drop([4, 27]), "g_tot", ["const", "lny0_tot"], ["R"], ["Z"]), "R")}

periodos = []
for k, (a0, a1) in enumerate([(2003, 2008), (2008, 2013), (2013, 2018), (2018, 2024)]):
    dentro = panel[(panel["anio"] >= a0) & (panel["anio"] < a1)].groupby("cve_ent")
    periodos.append(crecimiento_y_nivel(a0, a1, dentro).assign(
        periodo=k, Zh=dentro["z_bartik_hisp"].mean(), Zc=dentro["z_bartik_cons"].mean()).reset_index())
periodos = pd.concat(periodos, ignore_index=True)
efectos = pd.get_dummies(periodos["cve_ent"], prefix="e", drop_first=True, dtype=float).join(
    pd.get_dummies(periodos["periodo"], prefix="p", drop_first=True, dtype=float))
periodos = periodos.join(efectos)


def modelos_panel(d, k, instrumento="Zh"):
    y, x0 = f"g_{k}", f"lny0_{k}"
    fe = ["const"] + [c for c in efectos if d[c].abs().sum() > 0]
    m1 = estimar(d, y, fe + [x0, "R"], grupos=d["cve_ent"])
    m2 = estimar(d, y, fe + [x0], ["R"], [instrumento], grupos=d["cve_ent"])
    return {"N": int(m1.nobs), "MCO_EF": {"b": resumen(m1, x0), "R": resumen(m1, "R"), "r2": float(m1.rsquared)},
            "2SLS_EF": {"b": resumen(m2, x0), "R": resumen(m2, "R"), **primera_etapa(m2)}}


for etiqueta, d in [("todos", periodos), ("sin_chiapas", periodos[periodos["cve_ent"] != 7])]:
    for k in ("np", "tot"):
        resultados["panel"][f"{k}_{etiqueta}"] = modelos_panel(d, k)
resultados["robustez"]["panel_np_instrumento_construccion"] = modelos_panel(periodos, "np", "Zc")
resultados["robustez"]["panel_np_sin_2018_24"] = modelos_panel(periodos[periodos["periodo"] < 3], "np")
b = resultados["corte"]["np_todos"]["M1_absoluta"]["b"]["coef"] / 100
resultados["lambda_np"] = float(-np.log(1 + b * 21) / 21) if 1 + b * 21 > 0 else None

with open("resultados/modelos.json", "w") as archivo:
    json.dump(resultados, archivo, indent=1)
periodos.drop(columns=list(efectos)).to_csv("resultados/panel_periodos.csv", index=False)

cs, pn, rb = resultados["corte"], resultados["panel"], resultados["robustez"]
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
fig, eje = plt.subplots(figsize=(8, 4.5))
for y, (etiqueta, r, tipo) in zip(range(len(renglones) - 1, -1, -1), renglones):
    eje.hlines(y, r["coef"] - 1.96 * r["se"], r["coef"] + 1.96 * r["se"], color=colores[tipo], linewidth=1.8)
    eje.plot(r["coef"], y, "o", color=colores[tipo], markerfacecolor="white" if tipo == "2SLS débil" else colores[tipo])
eje.axvline(0, color="gray", linewidth=0.8)
eje.axhline(2.5, color="#d0d0d0", linestyle=":")
eje.set_yticks(range(len(renglones) - 1, -1, -1), [r[0] for r in renglones], fontsize=8)
eje.set_xlabel("Efecto de 1 p.p. de remesas/PIB sobre el crecimiento anual del PIB per cápita no petrolero (p.p.)",
               fontsize=8)
eje.set_title("Gris: MCO | Azul: 2SLS | Azul claro: 2SLS con instrumento débil (F < 10)", fontsize=8)
fig.tight_layout()
fig.savefig("resultados/e5_coeficientes.png", dpi=150)
plt.close(fig)

print(pd.DataFrame({k: {"R 2SLS": v["M3_2sls"]["R"]["coef"], "p": v["M3_2sls"]["R"]["p"],
                        "F": v["M3_2sls"]["F_primera_etapa"]} for k, v in cs.items()}).T.round(3).to_string())
