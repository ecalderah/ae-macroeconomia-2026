# Ensayo 2: Color de piel y movilidad social intergeneracional en México
# AE Macroeconomía 2026 - Universidad de Guanajuato
#
# Pregunta: con la misma riqueza de origen, ¿las personas de piel más oscura llegan menos lejos?
#
# Dos encuestas, mismas estimaciones:
#   - MMSI 2016 (INEGI): uso los índices de riqueza de la Práctica 8
#   - ESRU-EMOVI 2017 (CEEY): construyo los índices de riqueza con PCA
# Tono de piel (escala PERLA, A = más oscuro, K = más claro) en tres grupos:
#   Oscuro (A-E), Medio (F-H), Claro (I-K)
#
# Estimaciones:
#   a) descriptivos y regresión rango-rango por grupo de tono
#   b) modelos con todos juntos: brecha de destino con el mismo origen (M1), pendientes por grupo (M2),
#      + origen indígena (M3), + escolaridad propia (M4)
#   c) probabilidad de subir desde el 40% más pobre al 40% más rico
#   d) robustez
#
# Antes de correrlo:
#   1. Corre la Práctica 8 (este código usa su archivo resultados/base_p8.csv)
#   2. Pon MMSI_2016.csv y la carpeta emovi/ en datos/ (ver datos/README.md)
# Para correrlo: python analisis.py   y después   python figuras.py

import os
import json
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
os.makedirs("resultados", exist_ok=True)
GRUPOS = ["Oscuro (A-E)", "Medio (F-H)", "Claro (I-K)"]


# ---------------------------------------------------------------
# Funciones
# ---------------------------------------------------------------
def grupo_de_tono(tono):
    return pd.cut(tono, [0, 5, 8, 11], labels=GRUPOS)


def pca_ponderado(X, w):
    media = np.average(X, weights=w, axis=0)
    sd = np.sqrt(np.average((X - media) ** 2, weights=w, axis=0))
    sd[sd == 0] = 1
    Z = (X - media) / sd
    C = (Z * w[:, None]).T @ Z / w.sum()
    valores, vectores = np.linalg.eigh(C)
    v = vectores[:, -1]
    if v.sum() < 0:
        v = -v
    return Z @ v, valores[-1] / valores.sum()


def percentil_ponderado(x, w):
    t = pd.DataFrame({"x": np.round(x, 10), "w": w})
    peso_por_valor = t.groupby("x")["w"].sum().sort_index()
    punto_medio = (peso_por_valor.cumsum() - peso_por_valor / 2) / peso_por_valor.sum() * 100
    return t["x"].map(punto_medio).values


def percentil_dentro_de(d, columna, grupos):
    resultado = pd.Series(np.nan, index=d.index)
    for clave, s in d.groupby(grupos):
        resultado[s.index] = percentil_ponderado(s[columna].values, s["w"].values)
    return resultado


def mco_ponderado(y, X, w, upm):
    X = sm.add_constant(X.astype(float))
    return sm.WLS(y.astype(float), X, weights=w).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(upm)[0]})


# ---------------------------------------------------------------
# 1. MMSI 2016
# ---------------------------------------------------------------
original = pd.read_csv("../datos/MMSI_2016.csv", low_memory=False)
original = original[original["P2_9_3"].astype(str).str.strip() != ""].reset_index(drop=True)   # misma muestra que la P8
m = pd.read_csv("../practica-08-movilidad-riqueza/resultados/base_p8.csv")
m["tono"] = pd.to_numeric(original["P10_2"], errors="coerce").values
m["habla_ind"] = (original["P10_1"].astype(str).str.strip() == "1").astype(int).values
padre_ind = original["P3_3"].astype(str).str.strip() == "1"
madre_ind = original["P4_3"].astype(str).str.strip() == "1"
m["padres_ind"] = (padre_ind | madre_ind).astype(int).values
m["R_p"] = m["R_p_pca"]
m["R_h"] = m["R_h_pca"]
m["S_h"] = m["esc_h"]

# ---------------------------------------------------------------
# 2. ESRU-EMOVI 2017
# ---------------------------------------------------------------
emovi = pd.read_stata("../datos/emovi/ESRU-EMOVI 2017 Entrevistado.dta", convert_categoricals=False)
e = pd.DataFrame(index=emovi.index)
e["w"] = emovi["factor"].astype(float)
e["upm"] = emovi["est_dis"].astype(str) + "_" + emovi["upm"].astype(str)
e["edad"] = emovi["p05"].astype(float)
e["mujer"] = (emovi["p06"] == 2).astype(int)
e["region"] = emovi["region"].map({1: "Norte", 2: "Norte-occidente", 3: "Centro-norte", 4: "Centro", 5: "Sur"})
e["coh5"] = pd.cut(e["edad"], [24, 29, 34, 39, 44, 49, 54, 59, 64]).astype(str)
e["coh10"] = pd.cut(e["edad"], [24, 34, 44, 54, 64], labels=["25-34", "35-44", "45-54", "55-64"]).astype(str)
e["tono"] = emovi["p151"].astype(float)
e["padres_ind"] = ((emovi["p39"] == 1) | (emovi["p39m"] == 1)).astype(int)
e["habla_ind"] = np.nan   # la EMOVI 2017 no pregunta si el entrevistado habla lengua indígena

# bienes del hogar a los 14 años (31) y del hogar actual (35)
bienes_origen = []
for letra in "abcde":
    bienes_origen.append("p30_" + letra)
for letra in "abcd":
    bienes_origen.append("p32_" + letra)
for letra in "abcdefghijklmn":
    bienes_origen.append("p33_" + letra)
for letra in "abcdefgh":
    bienes_origen.append("p34_" + letra)

bienes_actual = []
for letra in "abcde":
    bienes_actual.append("p125" + letra)
for letra in "abcdefghijklmnopqr":
    bienes_actual.append("p126" + letra)
for letra in "abcdef":
    bienes_actual.append("p128" + letra)
for letra in "abcde":
    bienes_actual.append("p129" + letra)

X_origen = np.column_stack([(emovi[b] == 1).astype(float) for b in bienes_origen])
X_actual = np.column_stack([(emovi[b] == 1).astype(float) for b in bienes_actual] + [(emovi["p131"] > 0).astype(float)])   # + automóvil
e["I_p"], varianza_origen = pca_ponderado(X_origen, e["w"].values)
e["I_h"], varianza_actual = pca_ponderado(X_actual, e["w"].values)
e["R_p"] = percentil_dentro_de(e, "I_p", "coh5")
e["R_h"] = percentil_dentro_de(e, "I_h", "coh5")


def anios_emovi(col_nivel, col_grado, col_asistio=None):
    nivel = emovi[col_nivel].astype(float)
    grado = emovi[col_grado].astype(float)
    anios_base = {1: 0, 2: 0, 3: 6, 4: 6, 5: 9, 6: 9, 7: 9, 8: 12, 9: 9, 10: 12, 11: 12, 12: 16}
    grados_max = {1: 0, 2: 6, 3: 3, 4: 3, 5: 3, 6: 3, 7: 3, 8: 3, 9: 4, 10: 4, 11: 5, 12: 4}
    anios = pd.Series(np.nan, index=emovi.index)
    valido = nivel.isin(anios_base.keys())
    maximo = nivel[valido].map(grados_max)
    anios[valido] = nivel[valido].map(anios_base) + np.minimum(grado[valido].fillna(maximo), maximo)
    anios[nivel == 97] = 0
    if col_asistio is not None:
        anios[emovi[col_asistio] == 2] = 0   # nunca asistió
    return anios


e["S_h"] = anios_emovi("p13", "p14")
e["esc_p"] = anios_emovi("p43", "p44", "p42")
e["esc_m"] = anios_emovi("p43m", "p44m", "p42m")


# ---------------------------------------------------------------
# 3. Las mismas estimaciones para cada encuesta
# ---------------------------------------------------------------
def guardar_modelo(modelo):
    return {"coef": modelo.params.to_dict(), "se": modelo.bse.to_dict(), "p": modelo.pvalues.to_dict(),
            "r2": modelo.rsquared, "n": int(modelo.nobs), "cov_oscuro_claro": modelo.cov_params().loc["oscuro", "claro"]}


def analizar(d, nombre):
    d = d.dropna(subset=["R_p", "R_h", "tono"]).copy()
    d["grupo"] = grupo_de_tono(d["tono"])
    d["oscuro"] = (d["grupo"] == GRUPOS[0]).astype(int)
    d["claro"] = (d["grupo"] == GRUPOS[2]).astype(int)
    d["Qp"] = np.ceil(d["R_p"] / 20).clip(1, 5)
    d["Qh"] = np.ceil(d["R_h"] / 20).clip(1, 5)
    salida = {"n": len(d)}

    # a) descriptivos y rango-rango por grupo de tono
    filas = []
    for g, s in d.groupby("grupo", observed=True):
        modelo = mco_ponderado(s["R_h"], s[["R_p"]], s["w"], s["upm"])
        V = modelo.cov_params()
        cuarenta_pobre = s[s["Qp"] <= 2]
        quintil1 = s[s["Qp"] == 1]
        con_esc = s["S_h"].notna()
        filas.append({"grupo": g, "n": len(s), "poblacion": s["w"].sum(),
                      "R_origen": np.average(s["R_p"], weights=s["w"]),
                      "R_actual": np.average(s["R_h"], weights=s["w"]),
                      "escolaridad": np.average(s["S_h"][con_esc], weights=s["w"][con_esc]),
                      "beta": modelo.params["R_p"], "se": modelo.bse["R_p"],
                      "p25": modelo.params["const"] + 25 * modelo.params["R_p"],
                      "se_p25": np.sqrt(V.loc["const", "const"] + 625 * V.loc["R_p", "R_p"] + 50 * V.loc["const", "R_p"]),
                      "P11": np.average(quintil1["Qh"] == 1, weights=quintil1["w"]) * 100,
                      "ascenso_40_a_40": np.average(cuarenta_pobre["Qh"] >= 4, weights=cuarenta_pobre["w"]) * 100})
    descriptivos = pd.DataFrame(filas)
    descriptivos["pct_poblacion"] = descriptivos["poblacion"] / descriptivos["poblacion"].sum() * 100
    salida["descriptivos"] = descriptivos.to_dict("records")

    # curva por deciles de origen y grupo (para la figura)
    d["decil"] = np.ceil(d["R_p"] / 10).clip(1, 10)
    filas = []
    for (g, decil), s in d.groupby(["grupo", "decil"], observed=True):
        filas.append({"grupo": g, "decil": decil, "x": np.average(s["R_p"], weights=s["w"]),
                      "y": np.average(s["R_h"], weights=s["w"]), "n": len(s)})
    pd.DataFrame(filas).to_csv("resultados/curva_" + nombre + ".csv", index=False)

    # b) modelos con todos juntos (efectos fijos de región y cohorte)
    efectos_fijos = pd.concat([pd.get_dummies(d["region"], prefix="reg", drop_first=True, dtype=float),
                               pd.get_dummies(d["coh10"], prefix="coh", drop_first=True, dtype=float)], axis=1)
    d["Rp_x_oscuro"] = d["R_p"] * d["oscuro"]
    d["Rp_x_claro"] = d["R_p"] * d["claro"]
    if d["habla_ind"].notna().all():
        indigena = ["padres_ind", "habla_ind"]
    else:
        indigena = ["padres_ind"]
    base = ["R_p", "oscuro", "claro", "mujer"]

    modelos = {}
    modelos["M1"] = guardar_modelo(mco_ponderado(d["R_h"], pd.concat([d[base], efectos_fijos], axis=1), d["w"], d["upm"]))
    modelos["M2"] = guardar_modelo(mco_ponderado(d["R_h"], pd.concat([d[base + ["Rp_x_oscuro", "Rp_x_claro"]], efectos_fijos], axis=1), d["w"], d["upm"]))
    modelos["M3"] = guardar_modelo(mco_ponderado(d["R_h"], pd.concat([d[base + indigena], efectos_fijos], axis=1), d["w"], d["upm"]))
    s4 = d.dropna(subset=["S_h"])
    X4 = pd.concat([s4[base + ["S_h"] + indigena], efectos_fijos.loc[s4.index]], axis=1)
    modelos["M4"] = guardar_modelo(mco_ponderado(s4["R_h"], X4, s4["w"], s4["upm"]))
    # M3 en la misma muestra que M4, para comparar cuánto baja la brecha al agregar la escolaridad
    modelos["M3_muestra_M4"] = guardar_modelo(mco_ponderado(s4["R_h"], X4.drop(columns="S_h"), s4["w"], s4["upm"]))
    for clave in modelos:
        c = modelos[clave]["coef"]
        se = modelos[clave]["se"]
        modelos[clave]["brecha"] = c["claro"] - c["oscuro"]
        modelos[clave]["se_brecha"] = float(np.sqrt(se["claro"] ** 2 + se["oscuro"] ** 2 - 2 * modelos[clave]["cov_oscuro_claro"]))
    salida["modelos"] = modelos

    # c) probabilidad de subir desde el 40% más pobre al 40% más rico (modelo lineal de probabilidad)
    b = d[d["Qp"] <= 2].copy()
    b["sube"] = (b["Qh"] >= 4).astype(float) * 100
    modelo = mco_ponderado(b["sube"], pd.concat([b[base + indigena], efectos_fijos.loc[b.index]], axis=1), b["w"], b["upm"])
    salida["ascenso"] = {"coef": modelo.params.to_dict(), "se": modelo.bse.to_dict(), "p": modelo.pvalues.to_dict(),
                         "n": int(modelo.nobs), "media": float(np.average(b["sube"], weights=b["w"]))}

    # d) robustez
    robustez = {}
    modelo = mco_ponderado(d["R_h"], pd.concat([d[["R_p", "tono", "mujer"] + indigena], efectos_fijos], axis=1), d["w"], d["upm"])
    robustez["tono_continuo"] = {"b": modelo.params["tono"], "se": modelo.bse["tono"]}

    d["R_p_region"] = percentil_dentro_de(d, "R_p", ["region", "coh5"])
    d["R_h_region"] = percentil_dentro_de(d, "R_h", ["region", "coh5"])
    modelo = mco_ponderado(d["R_h_region"], pd.concat([d[["R_p_region", "oscuro", "claro", "mujer"] + indigena], efectos_fijos], axis=1), d["w"], d["upm"])
    robustez["percentiles_por_region"] = {"oscuro": modelo.params["oscuro"], "se_oscuro": modelo.bse["oscuro"],
                                          "claro": modelo.params["claro"], "se_claro": modelo.bse["claro"]}

    no_indigenas = d[(d["padres_ind"] == 0) & (d["habla_ind"].fillna(0) == 0)]
    modelo = mco_ponderado(no_indigenas["R_h"], pd.concat([no_indigenas[base], efectos_fijos.loc[no_indigenas.index]], axis=1),
                           no_indigenas["w"], no_indigenas["upm"])
    robustez["sin_origen_indigena"] = {"oscuro": modelo.params["oscuro"], "se_oscuro": modelo.bse["oscuro"],
                                       "claro": modelo.params["claro"], "se_claro": modelo.bse["claro"], "n": int(modelo.nobs)}

    for sexo, etiqueta in [(0, "hombres"), (1, "mujeres")]:
        s = d[d["mujer"] == sexo]
        modelo = mco_ponderado(s["R_h"], pd.concat([s[["R_p", "oscuro", "claro"] + indigena], efectos_fijos.loc[s.index]], axis=1), s["w"], s["upm"])
        robustez[etiqueta] = {"oscuro": modelo.params["oscuro"], "se_oscuro": modelo.bse["oscuro"],
                              "claro": modelo.params["claro"], "se_claro": modelo.bse["claro"], "n": int(modelo.nobs)}
    salida["robustez"] = robustez

    # distribución de tonos y riqueza promedio por tono
    salida["distribucion_tono"] = (d.groupby("tono")["w"].sum() / d["w"].sum() * 100).to_dict()
    filas = []
    for tono, s in d.groupby("tono"):
        filas.append({"tono": tono, "R_origen": np.average(s["R_p"], weights=s["w"]),
                      "R_actual": np.average(s["R_h"], weights=s["w"]), "n": len(s)})
    salida["por_tono"] = filas

    modelo = mco_ponderado(d["R_h"], d[["R_p"]], d["w"], d["upm"])
    salida["beta_nacional"] = {"b": modelo.params["R_p"], "se": modelo.bse["R_p"]}
    return salida


resultados = {"varianza_pca_emovi": {"origen": varianza_origen, "actual": varianza_actual,
                                     "bienes_origen": len(bienes_origen), "bienes_actual": len(bienes_actual) + 1}}
resultados["MMSI"] = analizar(m, "mmsi")
resultados["EMOVI"] = analizar(e, "emovi")
with open("resultados/resultados.json", "w") as archivo:
    json.dump(resultados, archivo, indent=1, default=float)

# ---------------------------------------------------------------
# 4. Mostrar
# ---------------------------------------------------------------
pd.set_option("display.width", 250)
print("EMOVI, varianza explicada por el PCA:", {k: round(v, 3) for k, v in resultados["varianza_pca_emovi"].items()})
for encuesta in ["MMSI", "EMOVI"]:
    r = resultados[encuesta]
    print("\n=====", encuesta, "| n =", r["n"], "| beta nacional =", round(r["beta_nacional"]["b"], 3))
    print(pd.DataFrame(r["descriptivos"]).round(2).to_string(index=False))
    for clave in ["M1", "M2", "M3", "M3_muestra_M4", "M4"]:
        mod = r["modelos"][clave]
        coefs = {}
        for v in mod["coef"]:
            if not v.startswith(("reg_", "coh_", "const")):
                coefs[v] = str(round(mod["coef"][v], 2)) + " (" + str(round(mod["se"][v], 2)) + ")"
        print(clave, coefs, "| BRECHA claro-oscuro:", round(mod["brecha"], 2), "(" + str(round(mod["se_brecha"], 2)) + ")",
              "| R2", round(mod["r2"], 3), "| n", mod["n"])
    a = r["ascenso"]
    print("Ascenso desde el 40% más pobre: media", round(a["media"], 1),
          "| oscuro", round(a["coef"]["oscuro"], 2), "| claro", round(a["coef"]["claro"], 2))
    for clave, valores in r["robustez"].items():
        print("  robustez", clave, {k: round(v, 3) for k, v in valores.items()})
