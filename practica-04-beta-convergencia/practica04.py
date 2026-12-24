import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

os.makedirs("resultados", exist_ok=True)
pib_pc = pd.read_csv("../datos/europa_pib_pc_usd2015.csv", index_col="pais").drop(columns="codigo")
pib_pc.columns = pib_pc.columns.astype(int)

modelos, bases, filas = {}, {}, []
for t0 in (1960, 1990, 2000, 2010):
    base = pd.DataFrame({"log_y0": np.log10(pib_pc[t0]),
                         "tc": np.log10(pib_pc[2025] / pib_pc[t0]) / (2025 - t0)}).dropna()
    m = smf.ols("tc ~ log_y0", data=base).fit()
    modelos[t0], bases[t0] = m, base
    b, p = m.params["log_y0"], m.pvalues["log_y0"]
    filas.append({"Periodo": f"{t0}-2025", "n": int(m.nobs), "a": m.params["Intercept"], "b": b,
                  "e.e.": m.bse["log_y0"], "t": m.tvalues["log_y0"], "p": p, "R2": m.rsquared,
                  "¿Beta convergencia?": "Sí" if b < 0 and p < 0.05 else "No",
                  "Crecimiento medio anual (%)": base["tc"].mean() * 100 * np.log(10)})
tabla = pd.DataFrame(filas)

residuos = pd.DataFrame({str(t0): m.resid * 100 for t0, m in modelos.items()})
residuos = residuos.assign(promedio=residuos.mean(axis=1)).sort_values("promedio")

tabla.to_csv("resultados/beta_convergencia.csv", index=False)
residuos.round(4).to_csv("resultados/residuos.csv")

fig, ejes = plt.subplots(2, 2, figsize=(10, 8))
for eje, (t0, m) in zip(ejes.flat, modelos.items()):
    base = bases[t0]
    x = np.linspace(base["log_y0"].min(), base["log_y0"].max(), 50)
    eje.scatter(base["log_y0"], base["tc"] * 100, color="steelblue")
    eje.plot(x, (m.params["Intercept"] + m.params["log_y0"] * x) * 100, color="black")
    orden = m.resid.sort_values().index
    for pais in [*orden[:3], *orden[-3:]]:
        eje.annotate(pais, (base.loc[pais, "log_y0"], base.loc[pais, "tc"] * 100), fontsize=7)
    eje.set(title=f"{t0}-2025:  b = {m.params['log_y0']:.5f},  R2 = {m.rsquared:.2f}",
            xlabel="log10 PIB per cápita inicial", ylabel="TC x 100")
fig.tight_layout()
fig.savefig("resultados/modelos_beta.png", dpi=150)
plt.close(fig)

intervalos = pd.DataFrame({t0: m.conf_int().loc["log_y0"] for t0, m in modelos.items()}).T
fig, eje = plt.subplots(figsize=(6, 4))
eje.errorbar(range(4), tabla["b"], yerr=[tabla["b"] - intervalos[0].values, intervalos[1].values - tabla["b"]],
             fmt="o", color="black", capsize=4)
eje.axhline(0, color="gray", linewidth=0.8)
eje.set_xticks(range(4), tabla["Periodo"])
eje.set_ylabel("Pendiente b (IC 95%)")
fig.tight_layout()
fig.savefig("resultados/pendientes_beta.png", dpi=150)
plt.close(fig)

print(tabla.round(5).to_string(index=False))
