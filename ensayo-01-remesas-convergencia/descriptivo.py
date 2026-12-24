import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

os.makedirs("resultados", exist_ok=True)
AZUL, NARANJA, VERDE, GRIS = "#257de0", "#f47230", "#00b894", "#9c9c9c"
ABREVIATURAS = ["AGS", "BC", "BCS", "CAM", "COAH", "COL", "CHIS", "CHIH", "CDMX", "DGO", "GTO", "GRO", "HGO", "JAL",
                "MEX", "MICH", "MOR", "NAY", "NL", "OAX", "PUE", "QRO", "QROO", "SLP", "SIN", "SON", "TAB", "TAMS",
                "TLAX", "VER", "YUC", "ZAC"]
panel = pd.read_csv("../datos/panel_remesas_pibe_2003_2024.csv")
panel["ab"] = panel["cve_ent"].map(dict(zip(range(1, 33), ABREVIATURAS)))
inicio, fin = (panel[panel["anio"] == a].set_index("cve_ent") for a in (2003, 2024))

corte = inicio[["ab", "entidad", "pibe_pc_2018", "pibe_nopetro_pc_2018", "remesas_pct_pibe", "viv_emig_2000"]].assign(
    crec_total=np.log(fin["pibe_pc_2018"] / inicio["pibe_pc_2018"]) / 21 * 100,
    crec_nopetro=np.log(fin["pibe_nopetro_pc_2018"] / inicio["pibe_nopetro_pc_2018"]) / 21 * 100,
    remesas_promedio=panel.groupby("cve_ent")["remesas_pct_pibe"].mean(),
    remesas_2024=fin["remesas_pct_pibe"],
    ln_y0_nopetro=np.log(inicio["pibe_nopetro_pc_2018"]))
nacional_anual = panel.groupby("anio").agg(remesas_mdp=("remesas_mdp_corr", "sum"), pibe=("pibe_mdp_corr", "sum"),
                                           remesas=("remesas_mdd", "sum"), hispanos=("us_empleo_hispano_miles", "first"),
                                           construccion=("us_empleo_construccion_miles", "first"))
remesas_pib = nacional_anual["remesas_mdp"] / nacional_anual["pibe"] * 100
sigma = panel.groupby("anio").apply(lambda g: pd.Series({
    "total": np.log(g["pibe_pc_2018"]).std(), "no_petrolero": np.log(g["pibe_nopetro_pc_2018"]).std(),
    "no_petrolero_sin_cdmx": np.log(g.loc[g["cve_ent"] != 9, "pibe_nopetro_pc_2018"]).std()}), include_groups=False)
tendencia = sm.OLS(sigma["no_petrolero"].values, sm.add_constant(np.arange(len(sigma)))).fit(
    cov_type="HAC", cov_kwds={"maxlags": 3})
beta_np = sm.OLS(corte["crec_nopetro"], sm.add_constant(corte["ln_y0_nopetro"])).fit(cov_type="HC1")
beta_tot = sm.OLS(corte["crec_total"], sm.add_constant(np.log(corte["pibe_pc_2018"]))).fit(cov_type="HC1")
primera = sm.OLS(corte["remesas_promedio"], sm.add_constant(corte["viv_emig_2000"])).fit(cov_type="HC1")
dlog = np.log(nacional_anual[["remesas", "hispanos", "construccion"]]).diff().dropna()

resultados = {
    "remesas_pib_nacional": {"2003": remesas_pib[2003], "2024": remesas_pib[2024]},
    "sigma": {c: {"2003": sigma[c].iloc[0], "2024": sigma[c].iloc[-1]} for c in sigma},
    "tendencia_sigma_no_petrolero": {"b": tendencia.params[1], "p": tendencia.pvalues[1]},
    **{nombre: {"b": m.params.iloc[1], "se": m.bse.iloc[1], "p": m.pvalues.iloc[1], "r2": m.rsquared}
       for nombre, m in [("beta_absoluta_no_petrolero", beta_np), ("beta_absoluta_total", beta_tot)]},
    "corr_remesas_ln_y0": corte["remesas_promedio"].corr(corte["ln_y0_nopetro"]),
    "corr_remesas_crecimiento": corte["remesas_promedio"].corr(corte["crec_nopetro"]),
    "primera_etapa_corte": {"b": primera.params.iloc[1], "F_HC1": primera.tvalues.iloc[1] ** 2,
                            "r": corte["viv_emig_2000"].corr(corte["remesas_promedio"])},
    "corr_dlog_remesas_hispanos": dlog["remesas"].corr(dlog["hispanos"]),
    "corr_dlog_remesas_construccion": dlog["remesas"].corr(dlog["construccion"])}

VARIABLES = {"pibe_pc_2018": "PIB per cápita (pesos de 2018)",
             "pibe_nopetro_pc_2018": "PIB per cápita no petrolero (pesos de 2018)",
             "remesas_pc_usd": "Remesas per cápita (USD)", "remesas_pc_2018": "Remesas per cápita (pesos de 2018)",
             "remesas_pct_pibe": "Remesas (% del PIB estatal)", "viv_emig_2000": "Viviendas con emigrantes, 2000 (%)"}
descriptivos = panel[list(VARIABLES)].describe().T[["mean", "std", "min", "max"]].rename(index=VARIABLES)
descriptivos.to_csv("resultados/descriptivos.csv")
corte.to_csv("resultados/corte_transversal.csv")
with open("resultados/descriptivo.json", "w") as archivo:
    json.dump(resultados, archivo, indent=1, default=float)


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(f"resultados/{nombre}.png", dpi=150)
    plt.close(fig)


orden = corte.sort_values("remesas_2024")
y = np.arange(len(orden))
fig, eje = plt.subplots(figsize=(7, 7))
eje.hlines(y, orden["remesas_pct_pibe"], orden["remesas_2024"], color="#d0d0d0", linewidth=2)
eje.scatter(orden["remesas_pct_pibe"], y, color=GRIS, label="2003", zorder=3)
eje.scatter(orden["remesas_2024"], y, color=AZUL, label="2024", zorder=3)
eje.axvline(remesas_pib[2024], color=AZUL, linestyle=":", linewidth=0.8)
eje.text(remesas_pib[2024] + 0.3, 0.3, f"Nacional 2024: {remesas_pib[2024]:.1f} %", fontsize=8)
eje.set_yticks(y, orden["entidad"], fontsize=7.5)
eje.set_xlabel("Remesas como % del PIB estatal")
eje.legend(loc="lower right")
guardar(fig, "e1_remesas_pib")

fig, eje = plt.subplots(figsize=(7, 3.2))
eje.plot(sigma["total"], color=GRIS, linewidth=2, label="PIB per cápita total")
eje.plot(sigma["no_petrolero"], color=AZUL, linewidth=2, label="PIB per cápita no petrolero")
eje.plot(sigma["no_petrolero_sin_cdmx"], color=AZUL, linestyle="--", label="No petrolero, sin CDMX")
eje.set_ylabel("sigma de ln PIB per cápita")
eje.legend()
guardar(fig, "e2_sigma")

fig, eje = plt.subplots(figsize=(7, 4.2))
xs = np.linspace(corte["ln_y0_nopetro"].min() - 0.05, corte["ln_y0_nopetro"].max() + 0.05, 50)
eje.plot(xs, beta_np.params.iloc[0] + beta_np.params.iloc[1] * xs, color="gray", linestyle="--")
puntos = eje.scatter(corte["ln_y0_nopetro"], corte["crec_nopetro"], c=corte["remesas_promedio"], cmap="Blues",
                     vmin=0, vmax=12, edgecolor="#555555", s=45, zorder=3)
for _, fila in corte.iterrows():
    eje.annotate(fila["ab"], (fila["ln_y0_nopetro"], fila["crec_nopetro"]), fontsize=6.5, xytext=(3, 2),
                 textcoords="offset points")
fig.colorbar(puntos, ax=eje).set_label("Remesas, % del PIB (promedio 2003-2024)")
eje.set(xlabel="ln PIB per cápita no petrolero, 2003", ylabel="Crecimiento medio anual, 2003-2024 (%)")
eje.set_title(f"b = {beta_np.params.iloc[1]:.3f} (e.e. {beta_np.bse.iloc[1]:.3f}), p = {beta_np.pvalues.iloc[1]:.2f}, "
              f"R2 = {beta_np.rsquared:.2f}", fontsize=9)
guardar(fig, "e3_beta_absoluta")

fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
xs = np.linspace(0, corte["viv_emig_2000"].max() + 0.5, 50)
ejes[0].plot(xs, primera.params.iloc[0] + primera.params.iloc[1] * xs, color=NARANJA)
ejes[0].scatter(corte["viv_emig_2000"], corte["remesas_promedio"], color=NARANJA)
for _, fila in corte[(corte["remesas_promedio"] > 6) | (corte["viv_emig_2000"] > 7)].iterrows():
    ejes[0].annotate(fila["ab"], (fila["viv_emig_2000"], fila["remesas_promedio"]), fontsize=7)
ejes[0].set(xlabel="% viviendas con emigrantes a EE. UU., 2000", ylabel="Remesas, % del PIB (prom. 2003-2024)",
            title=f"A. Redes migratorias y remesas (r = {resultados['primera_etapa_corte']['r']:.2f})")
for columna, color, etiqueta, estilo in [("remesas", AZUL, "Remesas a México (USD)", "-"),
                                         ("hispanos", VERDE, "Empleo hispano EE. UU.", "-"),
                                         ("construccion", GRIS, "Empleo construcción EE. UU.", "--")]:
    serie = nacional_anual[columna]
    ejes[1].plot(serie / serie.iloc[0] * 100, color=color, linestyle=estilo, label=etiqueta)
ejes[1].axvspan(2008, 2010, color="#f0f0f0")
ejes[1].set(ylabel="Índice, 2003 = 100", title="B. Choques desde EE. UU.")
ejes[1].legend(fontsize=8)
guardar(fig, "e4_instrumento")

print(descriptivos.round(2).to_string())
