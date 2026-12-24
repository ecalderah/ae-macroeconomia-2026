# Ensayo 1: Remesas y convergencia regional en México, 2003-2024
# Paso 2 de 3: estadísticos descriptivos y gráficas de la sección de datos.
#
# Lee ../datos/panel_remesas_pibe_2003_2024.csv (lo arma construir_panel.py)
# Para correrlo: python descriptivo.py

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

os.makedirs("resultados", exist_ok=True)
AZUL = "#257de0"
NARANJA = "#f47230"
VERDE = "#00b894"
GRIS = "#9c9c9c"

panel = pd.read_csv("../datos/panel_remesas_pibe_2003_2024.csv")
abreviaturas = ["AGS", "BC", "BCS", "CAM", "COAH", "COL", "CHIS", "CHIH", "CDMX", "DGO", "GTO", "GRO",
                "HGO", "JAL", "MEX", "MICH", "MOR", "NAY", "NL", "OAX", "PUE", "QRO", "QROO", "SLP",
                "SIN", "SON", "TAB", "TAMS", "TLAX", "VER", "YUC", "ZAC"]
panel["ab"] = panel["cve_ent"].map(dict(zip(range(1, 33), abreviaturas)))
resultados = {}

# ---------------------------------------------------------------
# Corte transversal 2003-2024
# ---------------------------------------------------------------
inicio = panel[panel["anio"] == 2003].set_index("cve_ent")
fin = panel[panel["anio"] == 2024].set_index("cve_ent")
T = 2024 - 2003

corte = inicio[["ab", "entidad", "pibe_pc_2018", "pibe_nopetro_pc_2018", "remesas_pct_pibe", "viv_emig_2000"]].copy()
corte["crec_total"] = np.log(fin["pibe_pc_2018"] / inicio["pibe_pc_2018"]) / T * 100
corte["crec_nopetro"] = np.log(fin["pibe_nopetro_pc_2018"] / inicio["pibe_nopetro_pc_2018"]) / T * 100
corte["remesas_promedio"] = panel.groupby("cve_ent")["remesas_pct_pibe"].mean()
corte["remesas_2024"] = fin["remesas_pct_pibe"]
corte["ln_y0_nopetro"] = np.log(corte["pibe_nopetro_pc_2018"])

# ---------------------------------------------------------------
# Figura 1: remesas como % del PIB estatal, 2003 y 2024
# ---------------------------------------------------------------
orden = corte.sort_values("remesas_2024")
y = np.arange(len(orden))
nacional_2003 = panel[panel["anio"] == 2003]["remesas_mdp_corr"].sum() / panel[panel["anio"] == 2003]["pibe_mdp_corr"].sum() * 100
nacional_2024 = panel[panel["anio"] == 2024]["remesas_mdp_corr"].sum() / panel[panel["anio"] == 2024]["pibe_mdp_corr"].sum() * 100
resultados["remesas_pib_nacional"] = {"2003": nacional_2003, "2024": nacional_2024}

plt.figure(figsize=(7, 7))
plt.hlines(y, orden["remesas_pct_pibe"], orden["remesas_2024"], color="#d0d0d0", linewidth=2)
plt.scatter(orden["remesas_pct_pibe"], y, color=GRIS, label="2003", zorder=3)
plt.scatter(orden["remesas_2024"], y, color=AZUL, label="2024", zorder=3)
plt.axvline(nacional_2024, color=AZUL, linestyle=":", linewidth=0.8)
plt.text(nacional_2024 + 0.3, 0.3, "Nacional 2024: " + str(round(nacional_2024, 1)) + " %", fontsize=8)
plt.yticks(y, orden["entidad"], fontsize=7.5)
plt.xlabel("Remesas como % del PIB estatal")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("resultados/e1_remesas_pib.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# Figura 2: sigma convergencia
# ---------------------------------------------------------------
filas = []
for anio, g in panel.groupby("anio"):
    filas.append({"anio": anio,
                  "total": np.log(g["pibe_pc_2018"]).std(ddof=1),
                  "no_petrolero": np.log(g["pibe_nopetro_pc_2018"]).std(ddof=1),
                  "no_petrolero_sin_cdmx": np.log(g[g["cve_ent"] != 9]["pibe_nopetro_pc_2018"]).std(ddof=1)})
sigma = pd.DataFrame(filas).set_index("anio")

plt.figure(figsize=(7, 3.2))
plt.plot(sigma.index, sigma["total"], color=GRIS, linewidth=2, label="PIB per cápita total")
plt.plot(sigma.index, sigma["no_petrolero"], color=AZUL, linewidth=2, label="PIB per cápita no petrolero")
plt.plot(sigma.index, sigma["no_petrolero_sin_cdmx"], color=AZUL, linestyle="--", label="No petrolero, sin CDMX")
plt.ylabel("sigma de ln PIB per cápita")
plt.legend()
plt.tight_layout()
plt.savefig("resultados/e2_sigma.png", dpi=150)
plt.close()

resultados["sigma"] = {}
for columna in sigma.columns:
    resultados["sigma"][columna] = {"2003": sigma[columna].iloc[0], "2024": sigma[columna].iloc[-1]}
tendencia = sm.OLS(sigma["no_petrolero"].values, sm.add_constant(np.arange(len(sigma)))).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
resultados["tendencia_sigma_no_petrolero"] = {"b": tendencia.params[1], "p": tendencia.pvalues[1]}

# ---------------------------------------------------------------
# Figura 3: beta convergencia absoluta (PIB no petrolero), color = remesas promedio
# ---------------------------------------------------------------
modelo = sm.OLS(corte["crec_nopetro"], sm.add_constant(corte["ln_y0_nopetro"])).fit(cov_type="HC1")
resultados["beta_absoluta_no_petrolero"] = {"b": modelo.params.iloc[1], "se": modelo.bse.iloc[1],
                                            "p": modelo.pvalues.iloc[1], "r2": modelo.rsquared}
modelo_total = sm.OLS(corte["crec_total"], sm.add_constant(np.log(corte["pibe_pc_2018"]))).fit(cov_type="HC1")
resultados["beta_absoluta_total"] = {"b": modelo_total.params.iloc[1], "se": modelo_total.bse.iloc[1],
                                     "p": modelo_total.pvalues.iloc[1], "r2": modelo_total.rsquared}
resultados["corr_remesas_ln_y0"] = np.corrcoef(corte["remesas_promedio"], corte["ln_y0_nopetro"])[0, 1]
resultados["corr_remesas_crecimiento"] = np.corrcoef(corte["remesas_promedio"], corte["crec_nopetro"])[0, 1]

plt.figure(figsize=(7, 4.2))
xs = np.linspace(corte["ln_y0_nopetro"].min() - 0.05, corte["ln_y0_nopetro"].max() + 0.05, 50)
plt.plot(xs, modelo.params.iloc[0] + modelo.params.iloc[1] * xs, color="gray", linestyle="--")
puntos = plt.scatter(corte["ln_y0_nopetro"], corte["crec_nopetro"], c=corte["remesas_promedio"],
                     cmap="Blues", vmin=0, vmax=12, edgecolor="#555555", s=45, zorder=3)
for i, fila in corte.iterrows():
    plt.annotate(fila["ab"], (fila["ln_y0_nopetro"], fila["crec_nopetro"]), fontsize=6.5, xytext=(3, 2), textcoords="offset points")
barra = plt.colorbar(puntos)
barra.set_label("Remesas, % del PIB (promedio 2003-2024)")
plt.xlabel("ln PIB per cápita no petrolero, 2003")
plt.ylabel("Crecimiento medio anual, 2003-2024 (%)")
plt.title("b = " + str(round(modelo.params.iloc[1], 3)) + " (e.e. " + str(round(modelo.bse.iloc[1], 3)) + "), p = "
          + str(round(modelo.pvalues.iloc[1], 2)) + ", R2 = " + str(round(modelo.rsquared, 2)), fontsize=9)
plt.tight_layout()
plt.savefig("resultados/e3_beta_absoluta.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# Figura 4: el instrumento
# ---------------------------------------------------------------
primera_etapa = sm.OLS(corte["remesas_promedio"], sm.add_constant(corte["viv_emig_2000"])).fit(cov_type="HC1")
correlacion = np.corrcoef(corte["viv_emig_2000"], corte["remesas_promedio"])[0, 1]
resultados["primera_etapa_corte"] = {"b": primera_etapa.params.iloc[1], "F_HC1": primera_etapa.tvalues.iloc[1] ** 2, "r": correlacion}

nacional = panel.groupby("anio").agg(remesas=("remesas_mdd", "sum"),
                                     hispanos=("us_empleo_hispano_miles", "first"),
                                     construccion=("us_empleo_construccion_miles", "first"))
resultados["corr_dlog_remesas_hispanos"] = np.corrcoef(np.diff(np.log(nacional["remesas"])), np.diff(np.log(nacional["hispanos"])))[0, 1]
resultados["corr_dlog_remesas_construccion"] = np.corrcoef(np.diff(np.log(nacional["remesas"])), np.diff(np.log(nacional["construccion"])))[0, 1]

fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
xs = np.linspace(0, corte["viv_emig_2000"].max() + 0.5, 50)
ejes[0].plot(xs, primera_etapa.params.iloc[0] + primera_etapa.params.iloc[1] * xs, color=NARANJA)
ejes[0].scatter(corte["viv_emig_2000"], corte["remesas_promedio"], color=NARANJA)
for i, fila in corte.iterrows():
    if fila["remesas_promedio"] > 6 or fila["viv_emig_2000"] > 7:
        ejes[0].annotate(fila["ab"], (fila["viv_emig_2000"], fila["remesas_promedio"]), fontsize=7)
ejes[0].set_xlabel("% viviendas con emigrantes a EE. UU., 2000")
ejes[0].set_ylabel("Remesas, % del PIB (prom. 2003-2024)")
ejes[0].set_title("A. Redes migratorias y remesas (r = " + str(round(correlacion, 2)) + ")")
for columna, color, etiqueta, estilo in [("remesas", AZUL, "Remesas a México (USD)", "-"),
                                         ("hispanos", VERDE, "Empleo hispano EE. UU.", "-"),
                                         ("construccion", GRIS, "Empleo construcción EE. UU.", "--")]:
    ejes[1].plot(nacional.index, nacional[columna] / nacional[columna].iloc[0] * 100, color=color, linestyle=estilo, label=etiqueta)
ejes[1].axvspan(2008, 2010, color="#f0f0f0")
ejes[1].set_ylabel("Índice, 2003 = 100")
ejes[1].set_title("B. Choques desde EE. UU.")
ejes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig("resultados/e4_instrumento.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# Tabla descriptiva
# ---------------------------------------------------------------
variables = {"pibe_pc_2018": "PIB per cápita (pesos de 2018)",
             "pibe_nopetro_pc_2018": "PIB per cápita no petrolero (pesos de 2018)",
             "remesas_pc_usd": "Remesas per cápita (USD)",
             "remesas_pc_2018": "Remesas per cápita (pesos de 2018)",
             "remesas_pct_pibe": "Remesas (% del PIB estatal)",
             "viv_emig_2000": "Viviendas con emigrantes, 2000 (%)"}
descriptivos = panel[list(variables)].describe().T[["mean", "std", "min", "max"]]
descriptivos.index = [variables[v] for v in descriptivos.index]
descriptivos.to_csv("resultados/descriptivos.csv")
corte.to_csv("resultados/corte_transversal.csv")
with open("resultados/descriptivo.json", "w") as archivo:
    json.dump(resultados, archivo, indent=1, default=float)

print(json.dumps(resultados, indent=1, default=float))
print(descriptivos.round(2).to_string())
