import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

os.makedirs("resultados", exist_ok=True)


def leer(archivo):
    tabla = pd.read_csv(f"../datos/{archivo}", index_col="pais").drop(columns="codigo")
    tabla.columns = tabla.columns.astype(int)
    return tabla


pib_pc = leer("europa_pib_pc_usd2015.csv").drop("Liechtenstein")
poblacion = leer("europa_poblacion.csv")
pib_pc_ppa = leer("europa_pib_pc_ppa.csv")
nucleo = pib_pc.index[pib_pc[1960].notna()]
ampliada = pib_pc.index[pib_pc[1990].notna()]

sigma_nucleo = np.log(pib_pc.loc[nucleo]).std()
sigma_ampliada = np.log(pib_pc.loc[ampliada]).std()
sigmas = pd.DataFrame({"nucleo_18": sigma_nucleo, "ampliada_30": sigma_ampliada.loc[1990:],
                       "todos": np.log(pib_pc).std()})


def tendencia(sigma, inicio, fin, hac=True):
    base = sigma.loc[inicio:fin].rename("sigma").to_frame().assign(t=lambda d: d.index)
    if not hac:
        return smf.ols("sigma ~ t", data=base).fit()
    rezagos = int(4 * (len(base) / 100) ** (2 / 9))
    return smf.ols("sigma ~ t", data=base).fit(cov_type="HAC", cov_kwds={"maxlags": rezagos}, use_t=True)


def ar1(sigma, inicio, fin):
    s2 = sigma.loc[inicio:fin] ** 2
    m = smf.ols("s2 ~ s2_1", data=pd.DataFrame({"s2": s2, "s2_1": s2.shift(1)}).dropna()).fit()
    phi = m.params["s2_1"]
    return phi, -np.log(phi) / 2 if phi < 0.995 else np.nan, (phi - 1) / m.bse["s2_1"]


filas = []
for muestra, sigma, inicio in [("Núcleo (18)", sigma_nucleo, a) for a in (1960, 1990, 2000, 2010)] + \
                              [("Europa ampliada (30)", sigma_ampliada, a) for a in (1990, 2000, 2010)]:
    m = tendencia(sigma, inicio, 2025)
    phi, beta, t_df = ar1(sigma, inicio, 2025)
    filas.append({"Muestra": muestra, "Periodo": f"{inicio}-2025", "n": int(m.nobs),
                  "delta x100": m.params["t"] * 100, "e.e. HAC": m.bse["t"] * 100, "p": m.pvalues["t"],
                  "R2": m.rsquared, "sigma inicial": sigma[inicio], "sigma final": sigma[2025],
                  "phi": phi, "beta": beta, "t DF": t_df})
tabla = pd.DataFrame(filas)

DECADAS = [(1960, 1970), (1970, 1980), (1980, 1990), (1990, 2000), (2000, 2010), (2010, 2025)]
EPISODIOS = [(1960, 1973), (1973, 1990), (1990, 1995), (1995, 2008), (2008, 2013), (2013, 2019), (2019, 2025)]
filas = []
for tipo, lista in [("Década", DECADAS), ("Episodio", EPISODIOS)]:
    for muestra, sigma, desde in [("Núcleo (18)", sigma_nucleo, 1960), ("Europa ampliada (30)", sigma_ampliada, 1990)]:
        for inicio, fin in lista:
            if inicio < desde:
                continue
            m = tendencia(sigma, inicio, fin, hac=False)
            delta, p = m.params["t"], m.pvalues["t"]
            filas.append({"Tipo": tipo, "Muestra": muestra, "Periodo": f"{inicio}-{fin}", "n": int(m.nobs),
                          "delta x100": delta * 100, "p": p, "cambio sigma": sigma[fin] - sigma[inicio],
                          "sigma inicial": sigma[inicio], "sigma final": sigma[fin],
                          "Lectura": "Sin cambio claro" if p >= 0.05 else "Se acerca" if delta < 0 else "Se aleja"})
periodos = pd.DataFrame(filas)


def sigma_ponderada(paises, anios):
    log_y, w = np.log(pib_pc.loc[paises, anios]), poblacion.loc[paises, anios]
    media = (w * log_y).sum() / w.sum()
    return np.sqrt((w * (log_y - media) ** 2).sum() / w.sum())


sigma_nucleo_pond = sigma_ponderada(nucleo, range(1960, 2026))
sigma_ampliada_pond = sigma_ponderada(ampliada, range(1990, 2026))
sigma_sin_hungria = np.log(pib_pc.loc[nucleo.drop("Hungary")]).std()
sigma_nucleo_ppa = np.log(pib_pc_ppa.loc[nucleo]).std()
sigma_ampliada_ppa = np.log(pib_pc_ppa.loc[ampliada]).std()
variantes = [("Núcleo (18), sin ponderar", sigma_nucleo, 1960, 2025),
             ("Núcleo (18), ponderada por población", sigma_nucleo_pond, 1960, 2025),
             ("Núcleo sin Hungría (17)", sigma_sin_hungria, 1960, 2025),
             ("Núcleo (18)", sigma_nucleo, 1960, 1973),
             ("Núcleo sin Hungría (17)", sigma_sin_hungria, 1960, 1973),
             ("Núcleo (18), sin ponderar", sigma_nucleo, 1990, 2025),
             ("Núcleo (18), PIBpc en PPA", sigma_nucleo_ppa, 1990, 2025),
             ("Europa ampliada (30), sin ponderar", sigma_ampliada, 1990, 2025),
             ("Europa ampliada (30), ponderada por población", sigma_ampliada_pond, 1990, 2025),
             ("Europa ampliada (30), PIBpc en PPA", sigma_ampliada_ppa, 1990, 2025)]
robustez = pd.DataFrame([{"Variante": nombre, "Periodo": f"{a}-{b}", "n": int(m.nobs),
                          "delta x100": m.params["t"] * 100, "p (HAC)": m.pvalues["t"],
                          "sigma inicial": s[a], "sigma final": s[b]}
                         for nombre, s, a, b in variantes for m in [tendencia(s, a, b)]])

sigmas.round(4).to_csv("resultados/sigma_por_anio.csv")
tabla.round(4).to_csv("resultados/sigma_convergencia.csv", index=False)
periodos.round(4).to_csv("resultados/sigma_por_periodo.csv", index=False)
robustez.round(4).to_csv("resultados/robustez.csv", index=False)

fig, eje = plt.subplots(figsize=(8, 4))
eje.plot(sigmas["todos"], color="lightgray", label="Todos los países disponibles")
eje.plot(sigmas["nucleo_18"], color="black", label="Núcleo (18)")
eje.plot(sigmas["ampliada_30"], color="steelblue", label="Europa ampliada (30)")
eje.set(title="Sigma convergencia en Europa", ylabel="sigma (desv. est. de ln PIB pc)")
eje.legend()
fig.tight_layout()
fig.savefig("resultados/sigma_europa.png", dpi=150)
plt.close(fig)

fig, eje = plt.subplots(figsize=(8, 4))
eje.plot(sigma_nucleo, color="black", label="Sin ponderar")
eje.plot(sigma_nucleo_pond, color="steelblue", label="Ponderada por población")
eje.plot(sigma_sin_hungria, color="gray", linestyle="--", label="Sin Hungría")
eje.plot(sigma_nucleo_ppa.loc[1990:], color="darkorange", label="PIB pc en PPA")
eje.set(title="Robustez de sigma, núcleo de 18 países", ylabel="sigma")
eje.legend()
fig.tight_layout()
fig.savefig("resultados/sigma_robustez.png", dpi=150)
plt.close(fig)

print(tabla.round(3).to_string(index=False))
