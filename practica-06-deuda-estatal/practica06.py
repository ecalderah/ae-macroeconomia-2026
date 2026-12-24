import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

os.makedirs("resultados", exist_ok=True)
datos = pd.read_csv("../datos/deuda_estatal_1989_2024.csv").assign(
    d=lambda x: x["deuda"] / x["pibe"],
    Dpc=lambda x: 1e6 * x["deuda"] / x["poblacion"],
    PIBEpc=lambda x: 1e6 * x["pibe"] / x["poblacion"])
regiones = datos.drop_duplicates("entidad").set_index("entidad")["region"]
VARIABLES = ["d", "Dpc", "PIBEpc"]


def beta_convergencia(variable, inicio, fin, quitar=()):
    ancho = datos.pivot_table(index="entidad", columns="anio", values=variable)
    base = pd.DataFrame({"x0": ancho[inicio], "x1": ancho[fin]}).dropna().drop(list(quitar))
    base = base[(base > 0).all(axis=1)]
    base["crecimiento"] = np.log(base["x1"] / base["x0"]) / (fin - inicio)
    base["log_x0"] = np.log(base["x0"])
    return smf.ols("crecimiento ~ log_x0", data=base).fit(), base


filas = []
for variable in VARIABLES:
    for inicio, fin in [(1989, 2024), (1989, 2000), (2000, 2010), (2010, 2024)]:
        m, _ = beta_convergencia(variable, inicio, fin)
        b, p, T = m.params["log_x0"], m.pvalues["log_x0"], fin - inicio
        filas.append({"Variable": variable, "Periodo": f"{inicio}-{fin}", "n": int(m.nobs),
                      "a": m.params["Intercept"], "b": b, "e.e.": m.bse["log_x0"], "t": m.tvalues["log_x0"],
                      "p": p, "R2": m.rsquared,
                      "lambda (%)": -np.log(1 + b * T) / T * 100 if 1 + b * T > 0 else np.nan,
                      "¿Beta convergencia?": "Sí" if b < 0 and p < 0.05 else "No"})
tabla = pd.DataFrame(filas)

variantes = {"Base": (), "Sin Ciudad de México": ("Ciudad de México",),
             "Sin Chiapas e Hidalgo": ("Chiapas", "Hidalgo"), "Sin Campeche y Tabasco": ("Campeche", "Tabasco")}
robustez = {}
for nombre, quitar in variantes.items():
    modelos = {v: beta_convergencia(v, 1989, 2024, quitar)[0] for v in VARIABLES}
    robustez[nombre] = {**{f"b {v}": m.params["log_x0"] for v, m in modelos.items()},
                        **{f"p {v}": m.pvalues["log_x0"] for v, m in modelos.items()},
                        "n (d)": int(modelos["d"].nobs)}
robustez = pd.DataFrame.from_dict(robustez, orient="index")

crecimiento = pd.DataFrame({v: beta_convergencia(v, 1989, 2024)[1]["crecimiento"] * 100 for v in ("d", "PIBEpc")})
por_region = crecimiento.groupby(regiones).mean()
dispersion = pd.DataFrame({v: np.log(datos.pivot_table(index="entidad", columns="anio", values=v)).std()
                           for v in ("d", "PIBEpc")})

tabla.round(5).to_csv("resultados/beta_convergencia.csv", index=False)
robustez.round(4).to_csv("resultados/robustez.csv")
por_region.round(3).to_csv("resultados/crecimiento_por_region.csv")
dispersion.round(4).to_csv("resultados/dispersion.csv")

fig, ejes = plt.subplots(1, 3, figsize=(14, 4.5))
for eje, variable in zip(ejes, VARIABLES):
    m, base = beta_convergencia(variable, 1989, 2024)
    x = np.linspace(base["log_x0"].min(), base["log_x0"].max(), 50)
    eje.scatter(base["log_x0"], base["crecimiento"] * 100, color="steelblue")
    eje.plot(x, (m.params["Intercept"] + m.params["log_x0"] * x) * 100, color="black")
    orden = m.resid.sort_values().index
    for entidad in [*orden[:2], *orden[-2:]]:
        eje.annotate(entidad, (base.loc[entidad, "log_x0"], base.loc[entidad, "crecimiento"] * 100), fontsize=7)
    eje.set(title=f"{variable}:  b = {m.params['log_x0']:.4f},  R2 = {m.rsquared:.2f}",
            xlabel=f"ln {variable} en 1989", ylabel="Crecimiento medio anual (%)")
fig.tight_layout()
fig.savefig("resultados/modelos_beta_1989_2024.png", dpi=150)
plt.close(fig)

fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
for eje, variable, color in zip(ejes, ("d", "PIBEpc"), ("black", "steelblue")):
    eje.plot(dispersion[variable], color=color)
    eje.set_title(f"Dispersión de ln({variable})")
fig.tight_layout()
fig.savefig("resultados/dispersion.png", dpi=150)
plt.close(fig)

print(tabla.round(4).to_string(index=False))
