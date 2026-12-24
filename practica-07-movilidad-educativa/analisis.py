# Práctica 7: Movilidad social intergeneracional en educación (MMSI 2016)
# AE Macroeconomía 2026 - Universidad de Guanajuato
#
# Qué hace este código:
#   1. Calcula los años de escolaridad del informante, de su padre y de su madre
#   2. Matrices de transición por nivel educativo (padre -> hijo y madre -> hijo) e índices
#   3. Beta intergeneracional (MCO ponderado) y rho (correlación) nacional y por entidad
#   4. Bootstrap de la diferencia beta_madre - beta_padre en cada entidad
#   5. Curva del Gran Gatsby: beta de cada entidad contra su Gini
#
# Antes de correrlo: descarga MMSI_2016.csv (ver datos/README.md) y ponlo en la carpeta datos/
# Para correrlo: abre una terminal en esta carpeta y escribe  python analisis.py
# Después corre  python figuras.py  para las gráficas.

import os
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm

os.makedirs("resultados", exist_ok=True)
generador = np.random.default_rng(314484)   # semilla fija para que el bootstrap salga igual siempre

# ---------------------------------------------------------------
# 0. Leer la base y limpiar espacios
# ---------------------------------------------------------------
d = pd.read_csv("../datos/MMSI_2016.csv", low_memory=False, encoding="utf-8-sig")
for columna in d.columns:
    if not pd.api.types.is_numeric_dtype(d[columna]):
        d[columna] = d[columna].astype(str).str.strip().replace("nan", "")
d = d.copy()   # copia "limpia" de la tabla para que pandas no avise que está fragmentada


def numero(columna):
    # convierte una columna a número (los blancos quedan como NaN)
    return pd.to_numeric(d[columna].replace("", np.nan), errors="coerce")


# ---------------------------------------------------------------
# 1. Años de escolaridad
# ---------------------------------------------------------------
# Para cada nivel (código del INEGI): años acumulados al empezar el nivel y máximo de grados del nivel
ANIOS_BASE = {0: 0, 1: 0, 2: 0, 3: 6, 4: 9, 5: 9, 6: 6, 7: 9, 8: 12, 9: 12, 10: 12, 11: 16, 12: 18}
GRADOS_MAX = {0: 0, 1: 0, 2: 6, 3: 3, 4: 3, 5: 4, 6: 3, 7: 4, 8: 3, 9: 5, 10: 6, 11: 2, 12: 5}


def anios_escolaridad(col_nivel, col_grado):
    nivel = numero(col_nivel)
    grado = numero(col_grado)
    valido = nivel.notna() & (nivel != 99) & grado.notna()
    # grado 9 en licenciatura, maestría o doctorado significa "no recuerda": lo dejo faltante
    valido = valido & ~(nivel.isin([9, 10, 12]) & (grado == 9))
    anios = pd.Series(np.nan, index=d.index)
    anios[valido] = nivel[valido].map(ANIOS_BASE) + np.minimum(grado[valido], nivel[valido].map(GRADOS_MAX))
    return anios


d["esc_h"] = anios_escolaridad("P8_3N", "P8_3G")   # hijo(a) = informante
d["esc_p"] = anios_escolaridad("P3_5N", "P3_5G")   # padre
d["esc_m"] = anios_escolaridad("P4_5N", "P4_5G")   # madre

# padres que nunca fueron a la escuela -> 0 años
d.loc[numero("P3_4") == 2, "esc_p"] = 0
d.loc[numero("P4_4") == 2, "esc_m"] = 0
# informante sin nivel y con P8_2 = 88 (nunca asistió) -> 0 años
sin_nivel = d["P8_3N"] == ""
d.loc[sin_nivel & (numero("P8_2") == 88), "esc_h"] = 0

d["w"] = numero("Factor_Per")   # factor de expansión
d["ent"] = numero("ent_ENH").astype(int)
d["edad"] = numero("Edad")
d["mujer"] = (numero("Sexo") == 2).astype(int)
d["asiste"] = (numero("P8_1") == 1).astype(int)

diagnostico = {
    "n_total": len(d),
    "n_con_esc_hijo": int(d["esc_h"].notna().sum()),
    "n_hijo_y_padre": int((d["esc_h"].notna() & d["esc_p"].notna()).sum()),
    "n_hijo_y_madre": int((d["esc_h"].notna() & d["esc_m"].notna()).sum()),
    "n_hijo_padre_madre": int((d["esc_h"].notna() & d["esc_p"].notna() & d["esc_m"].notna()).sum()),
}


def media_ponderada(x, w):
    return np.sum(w * x) / np.sum(w)


def sd_ponderada(x, w):
    m = media_ponderada(x, w)
    return np.sqrt(np.sum(w * (x - m) ** 2) / np.sum(w))


for v in ["esc_h", "esc_p", "esc_m"]:
    sub = d[d[v].notna()]
    diagnostico["media_" + v] = media_ponderada(sub[v], sub["w"])
    diagnostico["sd_" + v] = sd_ponderada(sub[v], sub["w"])

# ---------------------------------------------------------------
# 2. Matrices de transición por nivel educativo
# ---------------------------------------------------------------
CORTES = [-0.5, 5.5, 8.5, 11.5, 15.5, 99]
NIVELES = ["Menos que primaria", "Primaria", "Secundaria", "Media superior", "Superior"]
for quien in ["h", "p", "m"]:
    d["niv_" + quien] = pd.cut(d["esc_" + quien], CORTES, labels=range(5)).astype(float)


def matriz_transicion(progenitor, filtro=None):
    if filtro is None:
        s = d
    else:
        s = d[filtro]
    s = s[s["niv_" + progenitor].notna() & s["niv_h"].notna()]
    tabla = pd.crosstab(s["niv_" + progenitor], s["niv_h"], values=s["w"], aggfunc="sum").fillna(0)
    tabla = tabla.reindex(index=range(5), columns=range(5), fill_value=0)
    total = tabla.values.sum()
    P = tabla.div(tabla.sum(axis=1), axis=0).values   # cada renglón suma 1

    sube = 0
    baja = 0
    for i in range(5):
        for j in range(5):
            if j > i:
                sube += tabla.values[i, j]
            if j < i:
                baja += tabla.values[i, j]

    indices = {"shorrocks": (5 - np.trace(P)) / 4,
               "inmovilidad_diagonal": np.trace(tabla.values) / total,
               "ascendente": sube / total,
               "descendente": baja / total,
               "P11": P[0, 0], "P55": P[4, 4], "P15": P[0, 4],
               "P1_secundaria_o_mas": P[0, 2:].sum(),
               "n": len(s)}
    origen = (tabla.sum(axis=1) / total).tolist()
    destino = (tabla.sum(axis=0) / total).tolist()
    return P, origen, destino, indices


matrices = {}
for progenitor in ["p", "m"]:
    P, origen, destino, indices = matriz_transicion(progenitor)
    matrices[progenitor] = {"P": P.tolist(), "origen": origen, "destino": destino, "indices": indices}

# por sexo del hijo y por cohorte (robustez)
cohortes = {"25-34": (25, 34), "35-44": (35, 44), "45-54": (45, 54), "55-64": (55, 64)}
indices_extra = {}
for progenitor in ["p", "m"]:
    indices_extra[progenitor + "_hombres"] = matriz_transicion(progenitor, d["mujer"] == 0)[3]
    indices_extra[progenitor + "_mujeres"] = matriz_transicion(progenitor, d["mujer"] == 1)[3]
    for nombre, (a, b) in cohortes.items():
        indices_extra[progenitor + "_" + nombre] = matriz_transicion(progenitor, d["edad"].between(a, b))[3]


# ---------------------------------------------------------------
# 3. Beta y rho
# ---------------------------------------------------------------
# beta: cuántos años de escolaridad del hijo se asocian con un año más del progenitor
# rho = beta * sd(progenitor) / sd(hijo): la misma relación pero en desviaciones estándar
def mco_ponderado(y, x, w, x2=None):
    if x2 is None:
        X = np.column_stack([np.ones(len(x)), x])
    else:
        X = np.column_stack([np.ones(len(x)), x, x2])
    return sm.WLS(y, X, weights=w).fit(cov_type="HC1")


def beta_y_rho(s, progenitor):
    s = s[s["esc_h"].notna() & s["esc_" + progenitor].notna()]
    modelo = mco_ponderado(s["esc_h"].values, s["esc_" + progenitor].values, s["w"].values)
    b = modelo.params[1]
    se = modelo.bse[1]
    sd_prog = sd_ponderada(s["esc_" + progenitor], s["w"])
    sd_hijo = sd_ponderada(s["esc_h"], s["w"])
    return {"beta": b, "se": se, "ic_inf": b - 1.96 * se, "ic_sup": b + 1.96 * se,
            "rho": b * sd_prog / sd_hijo, "media_prog": media_ponderada(s["esc_" + progenitor], s["w"]),
            "media_hijo": media_ponderada(s["esc_h"], s["w"]), "n": len(s), "r2": modelo.rsquared}


def beta_rapida(y, x, w):
    # la misma beta de MCO ponderado pero con la fórmula directa (más rápido para el bootstrap)
    xm = np.sum(w * x) / np.sum(w)
    ym = np.sum(w * y) / np.sum(w)
    return np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2)


entidades = pd.read_csv("../datos/gini_entidades_2016.csv")

repeticiones = 999
filas = []
for e in range(1, 33):
    s = d[d["ent"] == e]
    padre = beta_y_rho(s, "p")
    madre = beta_y_rho(s, "m")

    # regresión con los dos padres juntos (solo quienes reportan a ambos)
    s2 = s[s["esc_h"].notna() & s["esc_p"].notna() & s["esc_m"].notna()]
    conjunta = mco_ponderado(s2["esc_h"].values, s2["esc_p"].values, s2["w"].values, s2["esc_m"].values)

    # bootstrap: remuestreo personas con reemplazo y calculo beta_madre - beta_padre
    y = s2["esc_h"].values
    xp = s2["esc_p"].values
    xm = s2["esc_m"].values
    w = s2["w"].values
    dif_beta = np.empty(repeticiones)
    dif_rho = np.empty(repeticiones)
    for i in range(repeticiones):
        k = generador.integers(0, len(y), len(y))
        bp = beta_rapida(y[k], xp[k], w[k])
        bm = beta_rapida(y[k], xm[k], w[k])
        dif_beta[i] = bm - bp
        dif_rho[i] = bm * sd_ponderada(xm[k], w[k]) / sd_ponderada(y[k], w[k]) \
            - bp * sd_ponderada(xp[k], w[k]) / sd_ponderada(y[k], w[k])

    bp = beta_rapida(y, xp, w)
    bm = beta_rapida(y, xm, w)
    fila = {"ent": e}
    for clave, valor in padre.items():
        fila[clave + "_P"] = valor
    for clave, valor in madre.items():
        fila[clave + "_M"] = valor
    fila["bP_conjunta"] = conjunta.params[1]
    fila["bM_conjunta"] = conjunta.params[2]
    fila["n_conjunta"] = len(s2)
    fila["dif_beta"] = bm - bp
    fila["dif_inf"] = np.percentile(dif_beta, 2.5)
    fila["dif_sup"] = np.percentile(dif_beta, 97.5)
    fila["dif_rho"] = bm * sd_ponderada(xm, w) / sd_ponderada(y, w) - bp * sd_ponderada(xp, w) / sd_ponderada(y, w)
    fila["difrho_inf"] = np.percentile(dif_rho, 2.5)
    fila["difrho_sup"] = np.percentile(dif_rho, 97.5)
    filas.append(fila)

resultados = entidades.merge(pd.DataFrame(filas), on="ent")
resultados["razon_M_P"] = resultados["beta_M"] / resultados["beta_P"]
# ¿quién transmite más? solo si el intervalo de la diferencia no incluye al cero
resultados["quien"] = "Ambos (sin dif. sig.)"
resultados.loc[resultados["dif_inf"] > 0, "quien"] = "Madre"
resultados.loc[resultados["dif_sup"] < 0, "quien"] = "Padre"

# nacional
nacional = {"P": beta_y_rho(d, "p"), "M": beta_y_rho(d, "m")}
s2 = d[d["esc_h"].notna() & d["esc_p"].notna() & d["esc_m"].notna()]
conjunta = mco_ponderado(s2["esc_h"].values, s2["esc_p"].values, s2["w"].values, s2["esc_m"].values)
nacional["conjunta"] = {"bP": conjunta.params[1], "seP": conjunta.bse[1],
                        "bM": conjunta.params[2], "seM": conjunta.bse[2], "n": len(s2),
                        "corr_padre_madre": np.corrcoef(s2["esc_p"], s2["esc_m"])[0, 1]}

# por sexo, cohorte y sin quienes todavía estudian
grupos = [("Hijos (hombres)", d["mujer"] == 0), ("Hijas (mujeres)", d["mujer"] == 1)]
for nombre, (a, b) in cohortes.items():
    grupos.append(("Cohorte " + nombre, d["edad"].between(a, b)))
grupos.append(("Sin quienes aún estudian", d["asiste"] == 0))
filas = []
for nombre, filtro in grupos:
    fila = {"grupo": nombre}
    for clave, valor in beta_y_rho(d[filtro], "p").items():
        fila[clave + "_P"] = valor
    for clave, valor in beta_y_rho(d[filtro], "m").items():
        fila[clave + "_M"] = valor
    filas.append(fila)
heterogeneidad = pd.DataFrame(filas)


# ---------------------------------------------------------------
# 4. Curva del Gran Gatsby
# ---------------------------------------------------------------
def gran_gatsby(columna):
    X = sm.add_constant(resultados["gini"])
    modelo = sm.OLS(resultados[columna], X).fit()
    robusto = sm.OLS(resultados[columna], X).fit(cov_type="HC1")
    sin_gto_nl = resultados[~resultados["estado"].isin(["GTO", "NL"])]
    modelo2 = sm.OLS(sin_gto_nl[columna], sm.add_constant(sin_gto_nl["gini"])).fit()
    return {"a": modelo.params.iloc[0], "b": modelo.params.iloc[1], "se": modelo.bse.iloc[1],
            "p": modelo.pvalues.iloc[1], "p_HC1": robusto.pvalues.iloc[1], "r2": modelo.rsquared,
            "correlacion": resultados[["gini", columna]].corr().iloc[0, 1],
            "spearman": resultados[["gini", columna]].rank().corr().iloc[0, 1],
            "b_sin_GTO_NL": modelo2.params.iloc[1], "p_sin_GTO_NL": modelo2.pvalues.iloc[1]}


gatsby = {}
for columna in ["beta_P", "beta_M", "rho_P", "rho_M"]:
    gatsby[columna] = gran_gatsby(columna)

# ¿la beta depende del nivel educativo de los padres en la entidad?
for prog in ["P", "M"]:
    X = sm.add_constant(resultados[["gini", "media_prog_" + prog]])
    modelo = sm.OLS(resultados["beta_" + prog], X).fit()
    gatsby["beta_" + prog + "_con_control"] = {"b_gini": modelo.params["gini"], "p_gini": modelo.pvalues["gini"],
                                               "b_media": modelo.params["media_prog_" + prog],
                                               "p_media": modelo.pvalues["media_prog_" + prog]}

# ---------------------------------------------------------------
# 5. Guardar y mostrar
# ---------------------------------------------------------------
resultados.to_csv("resultados/resultados_entidades.csv", index=False)
heterogeneidad.to_csv("resultados/heterogeneidad.csv", index=False)
with open("resultados/resultados.json", "w") as archivo:
    json.dump({"diagnostico": diagnostico, "matrices": matrices, "indices_extra": indices_extra,
               "nacional": nacional, "gatsby": gatsby, "niveles": NIVELES},
              archivo, indent=1, default=float)

pd.set_option("display.width", 250)
print("\nDIAGNÓSTICO")
for clave, valor in diagnostico.items():
    print(" ", clave, round(valor, 3))
print("\nÍNDICES DE LAS MATRICES DE TRANSICIÓN")
print(pd.DataFrame({"Padre": matrices["p"]["indices"], "Madre": matrices["m"]["indices"]}).round(3))
print("\nMATRIZ PADRE -> HIJO (%)")
print(np.round(np.array(matrices["p"]["P"]) * 100, 1))
print("\nMATRIZ MADRE -> HIJO (%)")
print(np.round(np.array(matrices["m"]["P"]) * 100, 1))
print("\nBETA Y RHO NACIONAL")
print(pd.DataFrame({"Padre": nacional["P"], "Madre": nacional["M"]}).round(3))
print("Regresión conjunta:", {k: round(v, 3) for k, v in nacional["conjunta"].items()})
print("\nRESULTADOS POR ENTIDAD")
print(resultados[["estado", "gini", "beta_P", "se_P", "beta_M", "se_M", "rho_P", "rho_M",
                  "dif_beta", "dif_inf", "dif_sup", "quien"]].round(3).to_string(index=False))
print("\nHETEROGENEIDAD")
print(heterogeneidad[["grupo", "beta_P", "se_P", "beta_M", "se_M", "n_P"]].round(3).to_string(index=False))
print("\nCURVA DEL GRAN GATSBY")
print(pd.DataFrame({k: v for k, v in gatsby.items() if k in ["beta_P", "beta_M", "rho_P", "rho_M"]}).round(3))
