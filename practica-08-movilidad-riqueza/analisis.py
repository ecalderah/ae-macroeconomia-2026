# Práctica 8: Movilidad social intergeneracional de riqueza y educación (MMSI 2016)
# AE Macroeconomía 2026 - Universidad de Guanajuato
#
# Qué hace este código:
#   1. Escolaridad (misma regla que la Práctica 7), edad, sexo y región de origen
#   2. Bienes del hogar a los 14 años (21) y del hogar actual (25), según la tabla de la práctica
#   3. Índices de riqueza: PCA (principal), MCA y conteo de bienes (robustez).
#      Cada índice se pasa a percentiles dentro de cohortes de 5 años de edad.
#   4. Movilidad de riqueza: regresión rango-rango, matriz de quintiles, Shorrocks, heterogeneidad
#   5. Modelo de movilidad educativa: escolaridad de los padres + riqueza de origen + edad
#   6. ¿Los hogares con más escolaridad son los que tienen más riqueza?
#
# Antes de correrlo: pon MMSI_2016.csv en la carpeta datos/ (ver datos/README.md)
# Para correrlo: python analisis.py   y después   python figuras.py

import os
import json
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import Table

warnings.filterwarnings("ignore")
os.makedirs("resultados", exist_ok=True)

# ---------------------------------------------------------------
# 0. Leer la base
# ---------------------------------------------------------------
d = pd.read_csv("../datos/MMSI_2016.csv", low_memory=False, encoding="utf-8-sig")
for columna in d.columns:
    if not pd.api.types.is_numeric_dtype(d[columna]):
        d[columna] = d[columna].astype(str).str.strip().replace("nan", "")


def numero(columna):
    return pd.to_numeric(d[columna].astype(str).str.strip().replace("", np.nan), errors="coerce")


def texto(columna):
    return d[columna].astype(str).str.strip()


# ---------------------------------------------------------------
# 1. Escolaridad y variables demográficas
# ---------------------------------------------------------------
ANIOS_BASE = {0: 0, 1: 0, 2: 0, 3: 6, 4: 9, 5: 9, 6: 6, 7: 9, 8: 12, 9: 12, 10: 12, 11: 16, 12: 18}
GRADOS_MAX = {0: 0, 1: 0, 2: 6, 3: 3, 4: 3, 5: 4, 6: 3, 7: 4, 8: 3, 9: 5, 10: 6, 11: 2, 12: 5}


def anios_escolaridad(col_nivel, col_grado):
    nivel = numero(col_nivel)
    grado = numero(col_grado)
    valido = nivel.notna() & (nivel != 99) & grado.notna() & ~(nivel.isin([9, 10, 12]) & (grado == 9))
    anios = pd.Series(np.nan, index=d.index)
    anios[valido] = nivel[valido].map(ANIOS_BASE) + np.minimum(grado[valido], nivel[valido].map(GRADOS_MAX))
    return anios


d["esc_h"] = anios_escolaridad("P8_3N", "P8_3G")
d["esc_p"] = anios_escolaridad("P3_5N", "P3_5G")
d["esc_m"] = anios_escolaridad("P4_5N", "P4_5G")
d.loc[numero("P3_4") == 2, "esc_p"] = 0
d.loc[numero("P4_4") == 2, "esc_m"] = 0
d.loc[(texto("P8_3N") == "") & (numero("P8_2") == 88), "esc_h"] = 0
d["esc_padres"] = d[["esc_p", "esc_m"]].max(axis=1)   # escolaridad del hogar de origen: la del padre más escolarizado

d["w"] = numero("Factor_Per")
d["edad"] = numero("Edad")
d["mujer"] = (numero("Sexo") == 2).astype(int)
d["upm"] = texto("upm_ENH")
d["coh5"] = pd.cut(d["edad"], [24, 29, 34, 39, 44, 49, 54, 59, 64]).astype(str)
d["coh10"] = pd.cut(d["edad"], [24, 34, 44, 54, 64], labels=["25-34", "35-44", "45-54", "55-64"]).astype(str)
d["joven"] = d["edad"] <= 34   # a los de 25-34 años se les preguntaron 6 bienes más del hogar de origen
d["vive_padres"] = texto("¿Qué es usted del jefe de su hogar?") == "3"   # hijo(a) del jefe

# Región de origen: estado donde vivía a los 14 años (si falta, el actual). Regiones del CEEY.
estado14 = pd.to_numeric(d["A esa edad, ¿en qué estado o entidad federativa vivía?"], errors="coerce")
d["ent14"] = np.where(estado14.between(1, 32), estado14, numero("ent_ENH"))
REGIONES = {"Norte": [2, 5, 8, 19, 26, 28],
            "Norte-occidente": [3, 10, 18, 25, 32],
            "Centro-norte": [1, 6, 14, 16, 24],
            "Centro": [9, 11, 13, 15, 17, 21, 22, 29],
            "Sur": [4, 7, 12, 20, 23, 27, 30, 31]}
estado_a_region = {}
for region, estados in REGIONES.items():
    for e in estados:
        estado_a_region[e] = region
d["region"] = d["ent14"].map(estado_a_region)

# ---------------------------------------------------------------
# 2. Bienes (TablaMS_Riqueza_2026)
# ---------------------------------------------------------------
# hogar a los 14 años: 15 bienes para todos + 6 bienes que solo se preguntaron a los de 25-34 años
ORIGEN_TODOS = ["P2_8", "P2_9_1", "P2_9_2", "P2_9_3", "P2_10_1", "P2_10_2", "P2_10_3", "P2_10_4",
                "P2_10_5", "P2_10_6", "P2_10_7", "P2_11_5", "P2_11_9", "P2_11_10", "P2_11_11"]
ORIGEN_JOVENES = ["P2_10_8", "P2_10_9", "P2_10_10", "P2_10_11", "P2_10_12", "P2_10_13"]
# hogar actual: 25 bienes
ACTUAL = ["P11_2", "disp_agua_ENH", "P11_7_12", "disp_elect_ENH", "P11_7_6", "P11_7_11", "P11_7_13",
          "P11_7_8", "P11_7_5", "P11_7_9", "P11_7_1", "P11_7_19", "P11_7_7", "P11_7_10", "P11_7_3",
          "P11_7_4", "P11_7_17", "P11_1_3", "P11_5_1", "P11_5_2", "P11_5_3", "P11_7_2", "P11_7_14",
          "P11_7_18", "P11_7_20"]

# quito a los 10 informantes que no contestaron nada del bloque de vivienda a los 14 años
d = d[texto("P2_9_3") != ""].copy()


def tiene_bien(columna):
    # 1 = tiene el bien. "No recuerda" y los blancos por pase cuentan como 0 (no lo tenía)
    if columna == "disp_elect_ENH":
        return texto(columna).isin(["1", "2", "3", "4"]).astype(float)   # luz de cualquier fuente
    return (texto(columna) == "1").astype(float)


for columna in ORIGEN_TODOS + ORIGEN_JOVENES + ACTUAL:
    d["b_" + columna] = tiene_bien(columna)


# ---------------------------------------------------------------
# 3. Índices de riqueza
# ---------------------------------------------------------------
def pca_ponderado(X, w):
    # estandarizo cada bien, saco la matriz de correlaciones ponderada y me quedo con el primer componente
    media = np.average(X, weights=w, axis=0)
    sd = np.sqrt(np.average((X - media) ** 2, weights=w, axis=0))
    Z = (X - media) / sd
    C = (Z * w[:, None]).T @ Z / w.sum()
    valores, vectores = np.linalg.eigh(C)
    v = vectores[:, -1]   # el último es el de mayor valor propio
    if v.sum() < 0:
        v = -v            # que más bienes = más riqueza
    varianza_explicada = valores[-1] / valores.sum()
    return Z @ v, v, varianza_explicada


def mca_ponderado(categorias, w):
    # análisis de correspondencias múltiples: cada respuesta (sí, no, no recuerda, blanco) es una categoría
    Z = pd.get_dummies(categorias).values.astype(float)
    J = categorias.shape[1]
    r = w / w.sum()
    P = Z * r[:, None] / J
    c = P.sum(axis=0)
    S = (P - np.outer(r, c)) / np.sqrt(r)[:, None] / np.sqrt(c)[None, :]
    U, s, Vt = np.linalg.svd(S, full_matrices=False)
    puntaje = U[:, 0] * s[0] / np.sqrt(r)
    inercia = s[0] ** 2 / np.sum(s ** 2)
    return puntaje, inercia


def percentil_ponderado(x, w):
    # percentil (0-100) de cada persona; los empates quedan en el punto medio
    t = pd.DataFrame({"x": np.round(x, 10), "w": w})
    peso_por_valor = t.groupby("x")["w"].sum().sort_index()
    punto_medio = (peso_por_valor.cumsum() - peso_por_valor / 2) / peso_por_valor.sum() * 100
    return t["x"].map(punto_medio).values


cargas = {}
grupos = [("p", "joven", d["joven"], ORIGEN_TODOS + ORIGEN_JOVENES),
          ("p", "mayor", ~d["joven"], ORIGEN_TODOS),
          ("h", "todos", pd.Series(True, index=d.index), ACTUAL)]
for generacion in ["p", "h"]:
    for metodo in ["pca", "mca", "cnt"]:
        d["I_" + generacion + "_" + metodo] = np.nan

for generacion, nombre, filtro, bienes in grupos:
    X = d.loc[filtro, ["b_" + b for b in bienes]].values
    w = d.loc[filtro, "w"].values

    puntaje, pesos, varianza = pca_ponderado(X, w)
    d.loc[filtro, "I_" + generacion + "_pca"] = puntaje

    categorias = pd.DataFrame()
    for b in bienes:
        categorias[b] = b + "=" + texto(b)[filtro].replace("", "b")
    puntaje_mca, inercia = mca_ponderado(categorias, w)
    if np.corrcoef(puntaje_mca, X.sum(axis=1))[0, 1] < 0:
        puntaje_mca = -puntaje_mca
    d.loc[filtro, "I_" + generacion + "_mca"] = puntaje_mca

    d.loc[filtro, "I_" + generacion + "_cnt"] = X.sum(axis=1)   # conteo simple de bienes

    cargas[generacion + "_" + nombre] = {"bienes": bienes, "pesos": pesos.tolist(),
                                         "proporcion_con_bien": np.average(X, weights=w, axis=0).tolist(),
                                         "varianza_pca": varianza, "inercia_mca": inercia, "n": int(filtro.sum())}

# robustez: índice de origen solo con los 15 bienes que se preguntaron a todos
puntaje15, pesos15, varianza15 = pca_ponderado(d[["b_" + b for b in ORIGEN_TODOS]].values, d["w"].values)
d["I_p_pca15"] = puntaje15

# percentiles dentro de cada cohorte de 5 años (así no comparo a jóvenes con mayores)
for columna in [c for c in d.columns if c.startswith("I_")]:
    nueva = "R" + columna[1:]
    d[nueva] = np.nan
    for cohorte, s in d.groupby("coh5"):
        d.loc[s.index, nueva] = percentil_ponderado(s[columna].values, s["w"].values)

d["Q_p"] = np.ceil(d["R_p_pca"] / 20).clip(1, 5).astype(int)   # quintil de origen
d["Q_h"] = np.ceil(d["R_h_pca"] / 20).clip(1, 5).astype(int)   # quintil actual

info = {"n": len(d)}
for generacion in ["p", "h"]:
    info["spearman_" + generacion + "_pca_mca"] = d["I_" + generacion + "_pca"].corr(d["I_" + generacion + "_mca"], method="spearman")
    info["spearman_" + generacion + "_pca_conteo"] = d["I_" + generacion + "_pca"].corr(d["I_" + generacion + "_cnt"], method="spearman")


# ---------------------------------------------------------------
# 4. Movilidad de riqueza
# ---------------------------------------------------------------
def mco_ponderado(y, X, w, upm):
    # MCO ponderado con errores agrupados por UPM (unidad primaria de muestreo)
    X = sm.add_constant(X)
    return sm.WLS(y, X, weights=w).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(upm)[0]})


def rango_rango(s, rp="R_p_pca", rh="R_h_pca", controles=None):
    s = s.dropna(subset=[rp, rh])
    if controles is None:
        X = s[[rp]]
    else:
        X = pd.concat([s[[rp]], controles.loc[s.index]], axis=1)
    modelo = mco_ponderado(s[rh], X.astype(float), s["w"], s["upm"])
    b = modelo.params[rp]
    a = modelo.params["const"]
    resultado = {"beta": b, "se": modelo.bse[rp], "alfa": a, "t_beta_igual_1": (b - 1) / modelo.bse[rp],
                 "r2": modelo.rsquared, "n": len(s)}
    if controles is None:
        # rango esperado de quien nace en el percentil 25
        V = modelo.cov_params()
        resultado["p25"] = a + 25 * b
        resultado["se_p25"] = np.sqrt(V.loc["const", "const"] + 625 * V.loc[rp, rp] + 50 * V.loc["const", rp])
    return resultado


def matriz_quintiles(s, qp="Q_p", qh="Q_h"):
    tabla = pd.crosstab(s[qp], s[qh], values=s["w"], aggfunc="sum").fillna(0)
    tabla = tabla.reindex(index=range(1, 6), columns=range(1, 6), fill_value=0)
    P = tabla.div(tabla.sum(axis=1), axis=0).values
    total = tabla.values.sum()
    sube = 0
    baja = 0
    for i in range(5):
        for j in range(5):
            if j > i:
                sube += tabla.values[i, j]
            if j < i:
                baja += tabla.values[i, j]
    prueba = Table(pd.crosstab(s[qp], s[qh]).values).test_nominal_association()   # chi cuadrada sin ponderar
    indices = {"shorrocks": (5 - np.trace(P)) / 4, "diagonal": np.trace(tabla.values) / total,
               "sube": sube / total, "baja": baja / total,
               "P11": P[0, 0], "P55": P[4, 4], "P15": P[0, 4], "P51": P[4, 0],
               "P1_a_45": P[0, 3:].sum(), "P5_a_12": P[4, :2].sum(),
               "chi2": prueba.statistic, "chi2_p": prueba.pvalue, "chi2_gl": prueba.df}
    return P, indices


movilidad = {"base": rango_rango(d)}
controles = pd.concat([d[["mujer"]], pd.get_dummies(d["region"], drop_first=True, dtype=float)], axis=1)
movilidad["con_controles"] = rango_rango(d, controles=controles)
P_quintiles, indices_quintiles = matriz_quintiles(d)
movilidad["matriz"] = {"P": P_quintiles.tolist(), "indices": indices_quintiles}

# heterogeneidad: por sexo, cohorte y región de origen
filas = []
for grupo, columna in [("Sexo", "mujer"), ("Cohorte", "coh10"), ("Región de origen", "region")]:
    for valor, s in d.groupby(columna):
        if columna == "mujer":
            etiqueta = {0: "Hombres", 1: "Mujeres"}[valor]
        else:
            etiqueta = valor
        fila = {"grupo": grupo, "categoria": etiqueta}
        fila.update(rango_rango(s))
        indices = matriz_quintiles(s)[1]
        fila["shorrocks"] = indices["shorrocks"]
        fila["P11"] = indices["P11"]
        fila["P55"] = indices["P55"]
        filas.append(fila)
heterogeneidad = pd.DataFrame(filas)
heterogeneidad.to_csv("resultados/heterogeneidad.csv", index=False)

# robustez: otros índices y sin quienes viven con sus padres
filas = []
for metodo, etiqueta in [("pca", "PCA (principal)"), ("mca", "MCA"), ("cnt", "Conteo de bienes"),
                         ("pca15", "PCA, 15 bienes comunes")]:
    rp = "R_p_" + metodo
    if metodo == "pca15":
        rh = "R_h_pca"
    else:
        rh = "R_h_" + metodo
    s = d.copy()
    s["Qp"] = np.ceil(s[rp] / 20).clip(1, 5)
    s["Qh"] = np.ceil(s[rh] / 20).clip(1, 5)
    fila = {"indice": etiqueta}
    fila.update(rango_rango(s, rp, rh))
    indices = matriz_quintiles(s, "Qp", "Qh")[1]
    fila["shorrocks"] = indices["shorrocks"]
    fila["P11"] = indices["P11"]
    fila["P55"] = indices["P55"]
    filas.append(fila)
s = d[~d["vive_padres"]].copy()
fila = {"indice": "PCA, sin quienes viven con sus padres"}
fila.update(rango_rango(s))
indices = matriz_quintiles(s)[1]
fila["shorrocks"] = indices["shorrocks"]
fila["P11"] = indices["P11"]
fila["P55"] = indices["P55"]
filas.append(fila)
robustez = pd.DataFrame(filas)
robustez.to_csv("resultados/robustez.csv", index=False)

# curva rango-rango por veintiles (para la figura)
d["veintil_p"] = np.ceil(d["R_p_pca"] / 5).clip(1, 20)
filas = []
for v, s in d.groupby("veintil_p"):
    filas.append({"veintil": v, "x": np.average(s["R_p_pca"], weights=s["w"]),
                  "y": np.average(s["R_h_pca"], weights=s["w"])})
pd.DataFrame(filas).to_csv("resultados/rangorango_veintiles.csv", index=False)

# ---------------------------------------------------------------
# 5. Modelo de movilidad educativa
# ---------------------------------------------------------------
e = d.dropna(subset=["esc_h", "esc_p", "esc_m"]).copy()
e["Rp10"] = e["R_p_pca"] / 10            # riqueza de origen en decenas de percentiles
e["edad10"] = (e["edad"] - 40) / 10      # edad centrada en 40 años, en décadas
e["edad10_2"] = e["edad10"] ** 2
e["padre_x_edad"] = e["esc_p"] * e["edad10"]
e["madre_x_edad"] = e["esc_m"] * e["edad10"]
e["riqueza_x_edad"] = e["Rp10"] * e["edad10"]
efectos_region = pd.get_dummies(e["region"], drop_first=True, dtype=float)

especificaciones = {
    "(1)": ["esc_p", "esc_m"],
    "(2)": ["esc_p", "esc_m", "Rp10"],
    "(3)": ["esc_p", "esc_m", "Rp10", "edad10", "edad10_2", "mujer"],
    "(4)": ["esc_p", "esc_m", "Rp10", "edad10", "edad10_2", "mujer", "padre_x_edad", "madre_x_edad", "riqueza_x_edad"],
}
educacion = {}
for nombre, variables in especificaciones.items():
    X = e[variables].astype(float)
    if nombre in ["(3)", "(4)"]:
        X = pd.concat([X, efectos_region], axis=1)   # efectos fijos de región
    modelo = mco_ponderado(e["esc_h"], X, e["w"], e["upm"])
    educacion[nombre] = {"coef": modelo.params.to_dict(), "se": modelo.bse.to_dict(), "p": modelo.pvalues.to_dict(),
                         "r2": modelo.rsquared, "n": int(modelo.nobs)}
    if nombre == "(4)":
        modelo4 = modelo


# coeficientes estandarizados del modelo (3)
def sd_ponderada(x):
    return np.sqrt(np.cov(x, aweights=e["w"]))


educacion["estandarizados_(3)"] = {}
for v in ["esc_p", "esc_m", "Rp10", "edad10"]:
    educacion["estandarizados_(3)"][v] = educacion["(3)"]["coef"][v] * sd_ponderada(e[v]) / sd_ponderada(e["esc_h"])

# efecto de cada variable según la edad (modelo 4)
V = modelo4.cov_params()
b4 = modelo4.params
filas = []
for edad in range(25, 65):
    z = (edad - 40) / 10
    for base, interaccion, etiqueta in [("esc_p", "padre_x_edad", "Padre"), ("esc_m", "madre_x_edad", "Madre"),
                                        ("Rp10", "riqueza_x_edad", "Riqueza")]:
        efecto = b4[base] + z * b4[interaccion]
        se = np.sqrt(V.loc[base, base] + z * z * V.loc[interaccion, interaccion] + 2 * z * V.loc[base, interaccion])
        filas.append({"edad": edad, "variable": etiqueta, "efecto": efecto, "se": se})
pd.DataFrame(filas).to_csv("resultados/efectos_por_edad.csv", index=False)

# ---------------------------------------------------------------
# 6. ¿Los hogares con más escolaridad son los más ricos?
# ---------------------------------------------------------------
CORTES = [-0.5, 5.5, 8.5, 11.5, 15.5, 99]
NIVELES = ["Menos que primaria", "Primaria", "Secundaria", "Media superior", "Superior"]
d["niv_h"] = pd.cut(d["esc_h"], CORTES, labels=NIVELES)
d["niv_padres"] = pd.cut(d["esc_padres"], CORTES, labels=NIVELES)
filas = []
for generacion, nivel, rango in [("Origen", "niv_padres", "R_p_pca"), ("Actual", "niv_h", "R_h_pca")]:
    for valor, s in d.dropna(subset=[nivel]).groupby(nivel, observed=True):
        filas.append({"generacion": generacion, "nivel": valor,
                      "percentil_medio": np.average(s[rango], weights=s["w"]),
                      "pct_en_Q5": np.average(s[rango] > 80, weights=s["w"]) * 100,
                      "pct_en_Q1_Q2": np.average(s[rango] <= 40, weights=s["w"]) * 100,
                      "poblacion": s["w"].sum(), "n": len(s)})
escolaridad_riqueza = pd.DataFrame(filas)
escolaridad_riqueza["pct_poblacion"] = escolaridad_riqueza.groupby("generacion")["poblacion"].transform(lambda x: x / x.sum() * 100)
escolaridad_riqueza.to_csv("resultados/escolaridad_riqueza.csv", index=False)

s1 = d.dropna(subset=["esc_padres"])
s2 = d.dropna(subset=["esc_h"])
info["spearman_escolaridad_riqueza_origen"] = s1["esc_padres"].corr(s1["R_p_pca"], method="spearman")
info["spearman_escolaridad_riqueza_actual"] = s2["esc_h"].corr(s2["R_h_pca"], method="spearman")

# ¿cuánto de la transmisión de riqueza pasa por la escolaridad? (mediación simple)
m = d.dropna(subset=["esc_h"]).copy()
m["esc_h"] = m["esc_h"].astype(float)
sin_escolaridad = mco_ponderado(m["R_h_pca"], m[["R_p_pca"]], m["w"], m["upm"])
con_escolaridad = mco_ponderado(m["R_h_pca"], m[["R_p_pca", "esc_h"]], m["w"], m["upm"])
info["mediacion"] = {"beta_sin_escolaridad": sin_escolaridad.params["R_p_pca"],
                     "beta_con_escolaridad": con_escolaridad.params["R_p_pca"],
                     "b_escolaridad": con_escolaridad.params["esc_h"], "se_escolaridad": con_escolaridad.bse["esc_h"],
                     "n": int(con_escolaridad.nobs)}
info["mediacion"]["proporcion_mediada"] = 1 - info["mediacion"]["beta_con_escolaridad"] / info["mediacion"]["beta_sin_escolaridad"]

# ---------------------------------------------------------------
# 7. Guardar y mostrar
# ---------------------------------------------------------------
with open("resultados/resultados.json", "w") as archivo:
    json.dump({"info": info, "cargas": cargas, "movilidad": movilidad, "educacion": educacion},
              archivo, indent=1, default=float)

# base de trabajo (la usa el Ensayo 2)
columnas = ["edad", "coh5", "coh10", "mujer", "region", "w", "upm", "esc_h", "esc_p", "esc_m", "esc_padres"]
columnas += [c for c in d.columns if c.startswith("I_") or c.startswith("R_")] + ["Q_p", "Q_h"]
d[columnas].to_csv("resultados/base_p8.csv", index=False)

pd.set_option("display.width", 250)
print("Informantes:", info["n"], "| modelo educativo:", len(e))
for clave, valor in cargas.items():
    print(clave, "varianza PCA:", round(valor["varianza_pca"], 3), "| inercia MCA:", round(valor["inercia_mca"], 3))
print("\nRANGO-RANGO:", {k: round(v, 3) for k, v in movilidad["base"].items()})
print("Con controles: beta =", round(movilidad["con_controles"]["beta"], 3), "se =", round(movilidad["con_controles"]["se"], 3))
print("\nMATRIZ DE QUINTILES (%)")
print(np.round(P_quintiles * 100, 1))
print({k: round(v, 3) for k, v in indices_quintiles.items()})
print("\nHETEROGENEIDAD")
print(heterogeneidad[["grupo", "categoria", "beta", "se", "p25", "shorrocks", "P11", "P55", "n"]].round(3).to_string(index=False))
print("\nROBUSTEZ")
print(robustez[["indice", "beta", "se", "p25", "shorrocks", "P11", "P55"]].round(3).to_string(index=False))
print("\nMODELO EDUCATIVO")
for nombre in ["(1)", "(2)", "(3)", "(4)"]:
    coefs = {}
    for v, c in educacion[nombre]["coef"].items():
        if v.startswith(("Centro", "Norte", "Sur")):
            continue
        coefs[v] = (round(c, 3), round(educacion[nombre]["se"][v], 3))
    print(nombre, coefs, "R2", round(educacion[nombre]["r2"], 3), "n", educacion[nombre]["n"])
print("\nESCOLARIDAD Y RIQUEZA")
print(escolaridad_riqueza.round(2).to_string(index=False))
print("\nMEDIACIÓN:", {k: round(v, 3) for k, v in info["mediacion"].items()})
