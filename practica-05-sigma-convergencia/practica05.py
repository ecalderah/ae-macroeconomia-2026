# Práctica 5: Sigma convergencia en Europa, 1960-2025
# AE Macroeconomía 2026 - Universidad de Guanajuato
#
# Pregunta: ¿la dispersión del PIB per cápita entre países europeos baja con el tiempo?
#
# sigma_t = desviación estándar de ln(PIB per cápita) entre países en el año t
# Dos grupos fijos para comparar siempre a los mismos países:
#   - Núcleo: los 18 países con datos desde 1960 (1960-2025)
#   - Europa ampliada: los 30 países con datos desde 1990 (1990-2025)
#
# Dos modelos:
#   1. Tendencia:  sigma_t = c + delta * t   (MCO con errores Newey-West)
#   2. AR(1):      sigma2_t = a + phi * sigma2_{t-1}   ->  beta = -ln(phi) / 2
#
# Para correrlo: abre una terminal en esta carpeta y escribe  python practica05.py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

os.makedirs("resultados", exist_ok=True)


# ---------------------------------------------------------------
# 1. Datos
# ---------------------------------------------------------------
def leer(archivo):
    tabla = pd.read_csv(archivo)
    tabla = tabla.set_index("pais")
    tabla = tabla.drop(columns=["codigo"])
    tabla.columns = tabla.columns.astype(int)
    return tabla


pib_pc = leer("../datos/europa_pib_pc_usd2015.csv")
poblacion = leer("../datos/europa_poblacion.csv")
pib_pc_ppa = leer("../datos/europa_pib_pc_ppa.csv")

# Liechtenstein solo tiene un dato (2015), así que lo quito
pib_pc = pib_pc.drop("Liechtenstein")

nucleo = pib_pc[pib_pc[1960].notna()].index      # 18 países
ampliada = pib_pc[pib_pc[1990].notna()].index    # 30 países
print("Núcleo:", len(nucleo), "países")
print("Europa ampliada:", len(ampliada), "países")

# ---------------------------------------------------------------
# 2. Sigma de cada año
# ---------------------------------------------------------------
# std() de pandas divide entre N-1, como en la fórmula del reporte
sigma_nucleo = np.log(pib_pc.loc[nucleo]).std()
sigma_ampliada = np.log(pib_pc.loc[ampliada]).std()
sigma_todos = np.log(pib_pc).std()   # con los países que haya cada año

sigmas = pd.DataFrame({"nucleo_18": sigma_nucleo,
                       "ampliada_30": sigma_ampliada,
                       "todos": sigma_todos})
sigmas.loc[sigmas.index < 1990, "ampliada_30"] = np.nan
sigmas.round(4).to_csv("resultados/sigma_por_anio.csv")


# ---------------------------------------------------------------
# 3. Funciones para los modelos
# ---------------------------------------------------------------
def tendencia(sigma, inicio, fin, errores="HAC"):
    base = pd.DataFrame({"sigma": sigma.loc[inicio:fin]})
    base["t"] = base.index
    T = len(base)
    if errores == "HAC":
        # número de rezagos de Newey-West: regla de siempre 4 * (T/100)^(2/9)
        rezagos = int(4 * (T / 100) ** (2 / 9))
        # use_t=True: los valores p salen de la t de Student (como en gretl)
        modelo = smf.ols("sigma ~ t", data=base).fit(cov_type="HAC", cov_kwds={"maxlags": rezagos}, use_t=True)
    else:
        modelo = smf.ols("sigma ~ t", data=base).fit()
    return modelo


def ar1(sigma, inicio, fin):
    s2 = sigma.loc[inicio:fin] ** 2
    base = pd.DataFrame({"s2": s2, "s2_anterior": s2.shift(1)}).dropna()
    modelo = smf.ols("s2 ~ s2_anterior", data=base).fit()
    phi = modelo.params["s2_anterior"]
    # t de Dickey-Fuller para phi = 1 (valor crítico al 5% aprox. -2.9)
    t_df = (phi - 1) / modelo.bse["s2_anterior"]
    if phi < 0.995:
        beta = -np.log(phi) / 2
    else:
        beta = np.nan   # no definido: la dispersión se comporta como caminata aleatoria
    return phi, beta, t_df


def estrellas(p):
    if p < 0.01:
        return "***"
    elif p < 0.05:
        return "**"
    elif p < 0.10:
        return "*"
    return ""


# ---------------------------------------------------------------
# 4. Tabla principal: tendencia y AR(1) por ventana
# ---------------------------------------------------------------
ventanas = [("Núcleo (18)", sigma_nucleo, 1960),
            ("Núcleo (18)", sigma_nucleo, 1990),
            ("Núcleo (18)", sigma_nucleo, 2000),
            ("Núcleo (18)", sigma_nucleo, 2010),
            ("Europa ampliada (30)", sigma_ampliada, 1990),
            ("Europa ampliada (30)", sigma_ampliada, 2000),
            ("Europa ampliada (30)", sigma_ampliada, 2010)]

filas = []
for muestra, sigma, inicio in ventanas:
    modelo = tendencia(sigma, inicio, 2025)
    phi, beta, t_df = ar1(sigma, inicio, 2025)
    p = modelo.pvalues["t"]
    filas.append({"Muestra": muestra,
                  "Periodo": str(inicio) + "-2025",
                  "n": int(modelo.nobs),
                  "delta x100": modelo.params["t"] * 100,
                  "e.e. HAC": modelo.bse["t"] * 100,
                  "p": p,
                  "sig.": estrellas(p),
                  "R2": modelo.rsquared,
                  "sigma inicial": sigma[inicio],
                  "sigma final": sigma[2025],
                  "phi": phi,
                  "beta": beta,
                  "t DF": t_df})
tabla = pd.DataFrame(filas)
print("\nSIGMA CONVERGENCIA: TENDENCIA Y AR(1)")
print(tabla.round(3).to_string(index=False))
tabla.round(4).to_csv("resultados/sigma_convergencia.csv", index=False)

# ---------------------------------------------------------------
# 5. ¿Qué periodos acercaron o alejaron a Europa?
# ---------------------------------------------------------------
decadas = [(1960, 1970), (1970, 1980), (1980, 1990), (1990, 2000), (2000, 2010), (2010, 2025)]
episodios = [(1960, 1973), (1973, 1990), (1990, 1995), (1995, 2008), (2008, 2013), (2013, 2019), (2019, 2025)]

filas = []
for tipo, lista in [("Década", decadas), ("Episodio", episodios)]:
    for muestra, sigma in [("Núcleo (18)", sigma_nucleo), ("Europa ampliada (30)", sigma_ampliada)]:
        for inicio, fin in lista:
            if muestra == "Europa ampliada (30)" and inicio < 1990:
                continue
            modelo = tendencia(sigma, inicio, fin, errores="MCO")   # ventanas cortas: p de MCO
            delta = modelo.params["t"]
            p = modelo.pvalues["t"]
            if p < 0.05 and delta < 0:
                lectura = "Se acerca"
            elif p < 0.05 and delta > 0:
                lectura = "Se aleja"
            else:
                lectura = "Sin cambio claro"
            filas.append({"Tipo": tipo, "Muestra": muestra,
                          "Periodo": str(inicio) + "-" + str(fin),
                          "n": int(modelo.nobs),
                          "delta x100": delta * 100,
                          "p": p,
                          "cambio sigma": sigma[fin] - sigma[inicio],
                          "sigma inicial": sigma[inicio],
                          "sigma final": sigma[fin],
                          "Lectura": lectura})
periodos = pd.DataFrame(filas)
print("\nCAMBIO DE SIGMA POR DÉCADA Y POR EPISODIO")
print(periodos.round(3).to_string(index=False))
periodos.round(4).to_csv("resultados/sigma_por_periodo.csv", index=False)


# ---------------------------------------------------------------
# 6. Robustez: ponderar por población, quitar Hungría y usar PPA
# ---------------------------------------------------------------
def sigma_ponderada(paises, anio):
    log_y = np.log(pib_pc.loc[paises, anio])
    w = poblacion.loc[paises, anio]
    media = (w * log_y).sum() / w.sum()
    return np.sqrt((w * (log_y - media) ** 2).sum() / w.sum())


sigma_nucleo_pond = pd.Series({a: sigma_ponderada(nucleo, a) for a in range(1960, 2026)})
sigma_ampliada_pond = pd.Series({a: sigma_ponderada(ampliada, a) for a in range(1990, 2026)})
sin_hungria = nucleo.drop("Hungary")
sigma_sin_hungria = np.log(pib_pc.loc[sin_hungria]).std()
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

filas = []
for nombre, sigma, inicio, fin in variantes:
    modelo = tendencia(sigma, inicio, fin)
    filas.append({"Variante": nombre, "Periodo": str(inicio) + "-" + str(fin),
                  "n": int(modelo.nobs), "delta x100": modelo.params["t"] * 100,
                  "p (HAC)": modelo.pvalues["t"],
                  "sigma inicial": sigma[inicio], "sigma final": sigma[fin]})
robustez = pd.DataFrame(filas)
print("\nROBUSTEZ")
print(robustez.round(3).to_string(index=False))
robustez.round(4).to_csv("resultados/robustez.csv", index=False)

# ---------------------------------------------------------------
# 7. Gráficas
# ---------------------------------------------------------------
plt.figure(figsize=(8, 4))
plt.plot(sigmas.index, sigmas["todos"], color="lightgray", label="Todos los países disponibles")
plt.plot(sigmas.index, sigmas["nucleo_18"], color="black", label="Núcleo (18)")
plt.plot(sigmas.index, sigmas["ampliada_30"], color="steelblue", label="Europa ampliada (30)")
plt.ylabel("sigma (desv. est. de ln PIB pc)")
plt.title("Sigma convergencia en Europa")
plt.legend()
plt.tight_layout()
plt.savefig("resultados/sigma_europa.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 4))
plt.plot(sigma_nucleo.index, sigma_nucleo, color="black", label="Sin ponderar")
plt.plot(sigma_nucleo_pond.index, sigma_nucleo_pond, color="steelblue", label="Ponderada por población")
plt.plot(sigma_sin_hungria.index, sigma_sin_hungria, color="gray", linestyle="--", label="Sin Hungría")
plt.plot(sigma_nucleo_ppa.loc[1990:].index, sigma_nucleo_ppa.loc[1990:], color="darkorange", label="PIB pc en PPA")
plt.ylabel("sigma")
plt.title("Robustez de sigma, núcleo de 18 países")
plt.legend()
plt.tight_layout()
plt.savefig("resultados/sigma_robustez.png", dpi=150)
plt.close()

print("\nListo. Tablas y gráficas en la carpeta resultados/")
