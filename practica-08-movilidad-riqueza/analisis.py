import os
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import Table

os.makedirs("resultados", exist_ok=True)
raw = pd.read_csv("../datos/MMSI_2016.csv", low_memory=False, encoding="utf-8-sig")
raw = raw.apply(lambda s: s if pd.api.types.is_numeric_dtype(s) else s.astype(str).str.strip().replace("nan", ""))
raw = raw[raw["P2_9_3"] != ""].copy()
num = raw.apply(lambda s: pd.to_numeric(s.mask(s.eq("")), errors="coerce"))
txt = raw.astype(str)

ANIOS_BASE = {0: 0, 1: 0, 2: 0, 3: 6, 4: 9, 5: 9, 6: 6, 7: 9, 8: 12, 9: 12, 10: 12, 11: 16, 12: 18}
GRADOS_MAX = {0: 0, 1: 0, 2: 6, 3: 3, 4: 3, 5: 4, 6: 3, 7: 4, 8: 3, 9: 5, 10: 6, 11: 2, 12: 5}
REGIONES = {"Norte": [2, 5, 8, 19, 26, 28], "Norte-occidente": [3, 10, 18, 25, 32], "Centro-norte": [1, 6, 14, 16, 24],
            "Centro": [9, 11, 13, 15, 17, 21, 22, 29], "Sur": [4, 7, 12, 20, 23, 27, 30, 31]}
ORIGEN_TODOS = ["P2_8", "P2_9_1", "P2_9_2", "P2_9_3", *[f"P2_10_{i}" for i in range(1, 8)],
                "P2_11_5", "P2_11_9", "P2_11_10", "P2_11_11"]
ORIGEN_JOVENES = [f"P2_10_{i}" for i in range(8, 14)]
ACTUAL = ["P11_2", "disp_agua_ENH", "P11_7_12", "disp_elect_ENH", "P11_7_6", "P11_7_11", "P11_7_13", "P11_7_8",
          "P11_7_5", "P11_7_9", "P11_7_1", "P11_7_19", "P11_7_7", "P11_7_10", "P11_7_3", "P11_7_4", "P11_7_17",
          "P11_1_3", "P11_5_1", "P11_5_2", "P11_5_3", "P11_7_2", "P11_7_14", "P11_7_18", "P11_7_20"]
CORTES = [-0.5, 5.5, 8.5, 11.5, 15.5, 99]
NIVELES = ["Menos que primaria", "Primaria", "Secundaria", "Media superior", "Superior"]


def anios_escolaridad(col_nivel, col_grado):
    nivel, grado = num[col_nivel], num[col_grado]
    valido = nivel.notna() & (nivel != 99) & grado.notna() & ~(nivel.isin([9, 10, 12]) & (grado == 9))
    return (nivel.map(ANIOS_BASE) + np.minimum(grado, nivel.map(GRADOS_MAX))).where(valido)


estado14 = pd.to_numeric(raw["A esa edad, ¿en qué estado o entidad federativa vivía?"], errors="coerce")
d = pd.DataFrame({
    "edad": num["Edad"], "mujer": (num["Sexo"] == 2).astype(int), "w": num["Factor_Per"], "upm": txt["upm_ENH"],
    "esc_h": anios_escolaridad("P8_3N", "P8_3G").mask((raw["P8_3N"] == "") & (num["P8_2"] == 88), 0),
    "esc_p": anios_escolaridad("P3_5N", "P3_5G").mask(num["P3_4"] == 2, 0),
    "esc_m": anios_escolaridad("P4_5N", "P4_5G").mask(num["P4_4"] == 2, 0),
    "vive_padres": txt["¿Qué es usted del jefe de su hogar?"] == "3",
    "region": estado14.where(estado14.between(1, 32), num["ent_ENH"]).map(
        {e: r for r, estados in REGIONES.items() for e in estados})})
d["esc_padres"] = d[["esc_p", "esc_m"]].max(axis=1)
d["coh5"] = pd.cut(d["edad"], [24, 29, 34, 39, 44, 49, 54, 59, 64]).astype(str)
d["coh10"] = pd.cut(d["edad"], [24, 34, 44, 54, 64], labels=["25-34", "35-44", "45-54", "55-64"]).astype(str)
d["joven"] = d["edad"] <= 34
bienes = pd.DataFrame({b: (txt[b].isin(["1", "2", "3", "4"]) if b == "disp_elect_ENH" else txt[b] == "1").astype(float)
                       for b in ORIGEN_TODOS + ORIGEN_JOVENES + ACTUAL})


def pca_w(X, w):
    media = np.average(X, weights=w, axis=0)
    Z = (X - media) / np.sqrt(np.average((X - media) ** 2, weights=w, axis=0))
    valores, vectores = np.linalg.eigh((Z * w[:, None]).T @ Z / w.sum())
    v = vectores[:, -1] * np.sign(vectores[:, -1].sum())
    return Z @ v, v, valores[-1] / valores.sum()


def mca_w(categorias, w):
    r = w / w.sum()
    P = pd.get_dummies(categorias).values * r[:, None] / categorias.shape[1]
    c = P.sum(axis=0)
    U, s, _ = np.linalg.svd((P - np.outer(r, c)) / np.sqrt(r)[:, None] / np.sqrt(c), full_matrices=False)
    return U[:, 0] * s[0] / np.sqrt(r), s[0] ** 2 / (s ** 2).sum()


def percentil_w(x, w):
    t = pd.DataFrame({"x": np.round(x, 10), "w": w})
    g = t.groupby("x")["w"].sum()
    return t["x"].map((g.cumsum() - g / 2) / g.sum() * 100).values


cargas = {}
for gen, nombre, filtro, lista in [("p", "joven", d["joven"], ORIGEN_TODOS + ORIGEN_JOVENES),
                                   ("p", "mayor", ~d["joven"], ORIGEN_TODOS),
                                   ("h", "todos", d["joven"] | True, ACTUAL)]:
    X, w = bienes.loc[filtro, lista].values, d.loc[filtro, "w"].values
    puntaje, pesos, varianza = pca_w(X, w)
    mca, inercia = mca_w(pd.DataFrame({b: b + "=" + raw.loc[filtro, b].astype(str).replace("", "b") for b in lista}), w)
    d.loc[filtro, f"I_{gen}_pca"] = puntaje
    d.loc[filtro, f"I_{gen}_mca"] = mca * np.sign(np.corrcoef(mca, X.sum(axis=1))[0, 1])
    d.loc[filtro, f"I_{gen}_cnt"] = X.sum(axis=1)
    cargas[f"{gen}_{nombre}"] = {"bienes": lista, "pesos": pesos.tolist(), "varianza_pca": varianza,
                                 "proporcion_con_bien": np.average(X, weights=w, axis=0).tolist(),
                                 "inercia_mca": inercia, "n": int(filtro.sum())}
d["I_p_pca15"] = pca_w(bienes[ORIGEN_TODOS].values, d["w"].values)[0]
for col in [c for c in d if c.startswith("I_")]:
    d["R" + col[1:]] = pd.concat([pd.Series(percentil_w(s[col].values, s["w"].values), index=s.index)
                                  for _, s in d.groupby("coh5")])
d["Q_p"] = np.ceil(d["R_p_pca"] / 20).clip(1, 5).astype(int)
d["Q_h"] = np.ceil(d["R_h_pca"] / 20).clip(1, 5).astype(int)
info = {"n": len(d), **{f"spearman_{g}_pca_{m}": d[f"I_{g}_pca"].corr(d[f"I_{g}_{m}"], method="spearman")
                        for g in "ph" for m in ("mca", "cnt")}}


def mco_w(y, X, s):
    return sm.WLS(y, sm.add_constant(X.astype(float)), weights=s["w"]).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(s["upm"])[0]})


def rango_rango(s, rp="R_p_pca", rh="R_h_pca", controles=None):
    s = s.dropna(subset=[rp, rh])
    m = mco_w(s[rh], s[[rp]] if controles is None else pd.concat([s[[rp]], controles.loc[s.index]], axis=1), s)
    b, a, V = m.params[rp], m.params["const"], m.cov_params()
    resultado = {"beta": b, "se": m.bse[rp], "alfa": a, "t_beta_igual_1": (b - 1) / m.bse[rp], "r2": m.rsquared,
                 "n": len(s)}
    if controles is None:
        resultado["p25"] = a + 25 * b
        resultado["se_p25"] = np.sqrt(V.loc["const", "const"] + 625 * V.loc[rp, rp] + 50 * V.loc["const", rp])
    return resultado


def matriz_quintiles(s, qp="Q_p", qh="Q_h"):
    tabla = pd.crosstab(s[qp], s[qh], values=s["w"], aggfunc="sum").reindex(index=range(1, 6), columns=range(1, 6))
    tabla = tabla.fillna(0).values
    P, total = tabla / tabla.sum(axis=1, keepdims=True), tabla.sum()
    chi2 = Table(pd.crosstab(s[qp], s[qh]).values).test_nominal_association()
    return P, {"shorrocks": (5 - np.trace(P)) / 4, "diagonal": np.trace(tabla) / total,
               "sube": np.triu(tabla, 1).sum() / total, "baja": np.tril(tabla, -1).sum() / total,
               "P11": P[0, 0], "P55": P[4, 4], "P15": P[0, 4], "P51": P[4, 0], "P1_a_45": P[0, 3:].sum(),
               "P5_a_12": P[4, :2].sum(), "chi2": chi2.statistic, "chi2_p": chi2.pvalue, "chi2_gl": chi2.df}


def resumen(s, rp="R_p_pca", rh="R_h_pca", qp="Q_p", qh="Q_h"):
    indices = matriz_quintiles(s, qp, qh)[1]
    return {**rango_rango(s, rp, rh), **{k: indices[k] for k in ("shorrocks", "P11", "P55")}}


P_quintiles, indices_quintiles = matriz_quintiles(d)
controles = pd.concat([d[["mujer"]], pd.get_dummies(d["region"], drop_first=True)], axis=1)
movilidad = {"base": rango_rango(d), "con_controles": rango_rango(d, controles=controles),
             "matriz": {"P": P_quintiles.tolist(), "indices": indices_quintiles}}

etiquetas = {"mujer": {0: "Hombres", 1: "Mujeres"}}
heterogeneidad = pd.DataFrame([{"grupo": grupo, "categoria": etiquetas.get(col, {}).get(valor, valor), **resumen(s)}
                               for grupo, col in [("Sexo", "mujer"), ("Cohorte", "coh10"), ("Región de origen", "region")]
                               for valor, s in d.groupby(col)])

filas = []
for metodo, etiqueta in [("pca", "PCA (principal)"), ("mca", "MCA"), ("cnt", "Conteo de bienes"),
                         ("pca15", "PCA, 15 bienes comunes")]:
    rp, rh = f"R_p_{metodo}", "R_h_pca" if metodo == "pca15" else f"R_h_{metodo}"
    s = d.assign(Qp=np.ceil(d[rp] / 20).clip(1, 5), Qh=np.ceil(d[rh] / 20).clip(1, 5))
    filas.append({"indice": etiqueta, **resumen(s, rp, rh, "Qp", "Qh")})
filas.append({"indice": "PCA, sin quienes viven con sus padres", **resumen(d[~d["vive_padres"]])})
robustez = pd.DataFrame(filas)

veintiles = d.assign(v=np.ceil(d["R_p_pca"] / 5).clip(1, 20)).groupby("v").apply(
    lambda s: pd.Series({"x": np.average(s["R_p_pca"], weights=s["w"]), "y": np.average(s["R_h_pca"], weights=s["w"])}), include_groups=False)

e = d.dropna(subset=["esc_h", "esc_p", "esc_m"]).copy()
e["Rp10"], e["edad10"] = e["R_p_pca"] / 10, (e["edad"] - 40) / 10
e["edad10_2"] = e["edad10"] ** 2
e[["padre_x_edad", "madre_x_edad", "riqueza_x_edad"]] = e[["esc_p", "esc_m", "Rp10"]].mul(e["edad10"], axis=0).values
efectos_region = pd.get_dummies(e["region"], drop_first=True)
base = ["esc_p", "esc_m"]
especificaciones = {"(1)": base, "(2)": base + ["Rp10"], "(3)": base + ["Rp10", "edad10", "edad10_2", "mujer"],
                    "(4)": base + ["Rp10", "edad10", "edad10_2", "mujer", "padre_x_edad", "madre_x_edad", "riqueza_x_edad"]}
modelos = {k: mco_w(e["esc_h"], pd.concat([e[v], efectos_region], axis=1) if k in ("(3)", "(4)") else e[v], e)
           for k, v in especificaciones.items()}
educacion = {k: {"coef": m.params.to_dict(), "se": m.bse.to_dict(), "p": m.pvalues.to_dict(), "r2": m.rsquared,
                 "n": int(m.nobs)} for k, m in modelos.items()}
sd_e = lambda x: np.sqrt(np.cov(x, aweights=e["w"]))
educacion["estandarizados_(3)"] = {v: modelos["(3)"].params[v] * sd_e(e[v]) / sd_e(e["esc_h"])
                                   for v in ("esc_p", "esc_m", "Rp10", "edad10")}
b4, V = modelos["(4)"].params, modelos["(4)"].cov_params()
efectos = pd.DataFrame([{"edad": edad, "variable": etiqueta, "efecto": b4[x] + z * b4[ix],
                         "se": np.sqrt(V.loc[x, x] + z * z * V.loc[ix, ix] + 2 * z * V.loc[x, ix])}
                        for edad in range(25, 65) for z in [(edad - 40) / 10]
                        for x, ix, etiqueta in [("esc_p", "padre_x_edad", "Padre"), ("esc_m", "madre_x_edad", "Madre"),
                                                ("Rp10", "riqueza_x_edad", "Riqueza")]])

d["niv_h"] = pd.cut(d["esc_h"], CORTES, labels=NIVELES)
d["niv_padres"] = pd.cut(d["esc_padres"], CORTES, labels=NIVELES)
escolaridad_riqueza = pd.DataFrame([{"generacion": gen, "nivel": nivel,
                                     "percentil_medio": np.average(s[r], weights=s["w"]),
                                     "pct_en_Q5": np.average(s[r] > 80, weights=s["w"]) * 100,
                                     "pct_en_Q1_Q2": np.average(s[r] <= 40, weights=s["w"]) * 100,
                                     "poblacion": s["w"].sum(), "n": len(s)}
                                    for gen, niv, r in [("Origen", "niv_padres", "R_p_pca"), ("Actual", "niv_h", "R_h_pca")]
                                    for nivel, s in d.dropna(subset=[niv]).groupby(niv, observed=True)])
escolaridad_riqueza["pct_poblacion"] = escolaridad_riqueza.groupby("generacion")["poblacion"].transform(lambda x: x / x.sum() * 100)
info["spearman_escolaridad_riqueza_origen"] = d["esc_padres"].corr(d["R_p_pca"], method="spearman")
info["spearman_escolaridad_riqueza_actual"] = d["esc_h"].corr(d["R_h_pca"], method="spearman")

m = d.dropna(subset=["esc_h"])
sin_esc, con_esc = mco_w(m["R_h_pca"], m[["R_p_pca"]], m), mco_w(m["R_h_pca"], m[["R_p_pca", "esc_h"]], m)
info["mediacion"] = {"beta_sin_escolaridad": sin_esc.params["R_p_pca"], "beta_con_escolaridad": con_esc.params["R_p_pca"],
                     "b_escolaridad": con_esc.params["esc_h"], "se_escolaridad": con_esc.bse["esc_h"],
                     "n": int(con_esc.nobs), "proporcion_mediada": 1 - con_esc.params["R_p_pca"] / sin_esc.params["R_p_pca"]}

heterogeneidad.to_csv("resultados/heterogeneidad.csv", index=False)
robustez.to_csv("resultados/robustez.csv", index=False)
veintiles.to_csv("resultados/rangorango_veintiles.csv")
efectos.to_csv("resultados/efectos_por_edad.csv", index=False)
escolaridad_riqueza.to_csv("resultados/escolaridad_riqueza.csv", index=False)
with open("resultados/resultados.json", "w") as archivo:
    json.dump({"info": info, "cargas": cargas, "movilidad": movilidad, "educacion": educacion}, archivo,
              indent=1, default=float)
d[["edad", "coh5", "coh10", "mujer", "region", "w", "upm", "esc_h", "esc_p", "esc_m", "esc_padres",
   *[c for c in d if c[:2] in ("I_", "R_")], "Q_p", "Q_h"]].to_csv("resultados/base_p8.csv", index=False)

print(pd.Series({k: movilidad["base"][k] for k in ("beta", "se", "p25")}
                | {k: indices_quintiles[k] for k in ("shorrocks", "P11", "P55")}
                | {"proporcion_mediada": info["mediacion"]["proporcion_mediada"]}).round(3).to_string())
