import os
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm

os.makedirs("resultados", exist_ok=True)
d = pd.read_csv("../datos/MMSI_2016.csv", low_memory=False, encoding="utf-8-sig")
d = d.apply(lambda s: s if pd.api.types.is_numeric_dtype(s) else s.astype(str).str.strip().replace("nan", ""))
num = d.apply(lambda s: pd.to_numeric(s.mask(s.eq("")), errors="coerce"))

ANIOS_BASE = {0: 0, 1: 0, 2: 0, 3: 6, 4: 9, 5: 9, 6: 6, 7: 9, 8: 12, 9: 12, 10: 12, 11: 16, 12: 18}
GRADOS_MAX = {0: 0, 1: 0, 2: 6, 3: 3, 4: 3, 5: 4, 6: 3, 7: 4, 8: 3, 9: 5, 10: 6, 11: 2, 12: 5}


def anios_escolaridad(col_nivel, col_grado):
    nivel, grado = num[col_nivel], num[col_grado]
    valido = nivel.notna() & (nivel != 99) & grado.notna() & ~(nivel.isin([9, 10, 12]) & (grado == 9))
    return (nivel.map(ANIOS_BASE) + np.minimum(grado, nivel.map(GRADOS_MAX))).where(valido)


d = pd.DataFrame({
    "esc_h": anios_escolaridad("P8_3N", "P8_3G").mask((d["P8_3N"] == "") & (num["P8_2"] == 88), 0),
    "esc_p": anios_escolaridad("P3_5N", "P3_5G").mask(num["P3_4"] == 2, 0),
    "esc_m": anios_escolaridad("P4_5N", "P4_5G").mask(num["P4_4"] == 2, 0),
    "w": num["Factor_Per"], "ent": num["ent_ENH"].astype(int), "edad": num["Edad"],
    "mujer": (num["Sexo"] == 2).astype(int), "asiste": (num["P8_1"] == 1).astype(int)})
CORTES = [-0.5, 5.5, 8.5, 11.5, 15.5, 99]
NIVELES = ["Menos que primaria", "Primaria", "Secundaria", "Media superior", "Superior"]
for q in "hpm":
    d[f"niv_{q}"] = pd.cut(d[f"esc_{q}"], CORTES, labels=range(5)).astype(float)


def media_w(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    return (w * x).sum(-1) / w.sum(-1)


def sd_w(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    return np.sqrt(media_w((x - media_w(x, w)[..., None]) ** 2, w))


def beta_w(y, x, w):
    y, x, w = np.asarray(y, float), np.asarray(x, float), np.asarray(w, float)
    xc, yc = x - media_w(x, w)[..., None], y - media_w(y, w)[..., None]
    return (w * xc * yc).sum(-1) / (w * xc ** 2).sum(-1)


diagnostico = {"n_total": len(d), "n_con_esc_hijo": int(d["esc_h"].notna().sum()),
               "n_hijo_y_padre": int(d[["esc_h", "esc_p"]].notna().all(axis=1).sum()),
               "n_hijo_y_madre": int(d[["esc_h", "esc_m"]].notna().all(axis=1).sum()),
               "n_hijo_padre_madre": int(d[["esc_h", "esc_p", "esc_m"]].notna().all(axis=1).sum())}
for v in ("esc_h", "esc_p", "esc_m"):
    s = d.dropna(subset=[v])
    diagnostico[f"media_{v}"], diagnostico[f"sd_{v}"] = media_w(s[v], s["w"]), sd_w(s[v], s["w"])


def matriz_transicion(progenitor, s=d):
    s = s.dropna(subset=[f"niv_{progenitor}", "niv_h"])
    tabla = pd.crosstab(s[f"niv_{progenitor}"], s["niv_h"], values=s["w"], aggfunc="sum")
    tabla = tabla.reindex(index=range(5), columns=range(5)).fillna(0).values
    total = tabla.sum()
    P = tabla / tabla.sum(axis=1, keepdims=True)
    indices = {"shorrocks": (5 - np.trace(P)) / 4, "inmovilidad_diagonal": np.trace(tabla) / total,
               "ascendente": np.triu(tabla, 1).sum() / total, "descendente": np.tril(tabla, -1).sum() / total,
               "P11": P[0, 0], "P55": P[4, 4], "P15": P[0, 4], "P1_secundaria_o_mas": P[0, 2:].sum(), "n": len(s)}
    return {"P": P.tolist(), "origen": (tabla.sum(1) / total).tolist(), "destino": (tabla.sum(0) / total).tolist(),
            "indices": indices}


COHORTES = {"25-34": (25, 34), "35-44": (35, 44), "45-54": (45, 54), "55-64": (55, 64)}
SUBGRUPOS = {"hombres": d["mujer"] == 0, "mujeres": d["mujer"] == 1,
             **{c: d["edad"].between(a, b) for c, (a, b) in COHORTES.items()}}
matrices = {p: matriz_transicion(p) for p in "pm"}
indices_extra = {f"{p}_{g}": matriz_transicion(p, d[f])["indices"] for p in "pm" for g, f in SUBGRUPOS.items()}


def mco_w(s, x):
    return sm.WLS(s["esc_h"], sm.add_constant(s[x]), weights=s["w"]).fit(cov_type="HC1")


def beta_y_rho(s, progenitor):
    x = f"esc_{progenitor}"
    s = s.dropna(subset=["esc_h", x])
    m = mco_w(s, [x])
    b, se = m.params[x], m.bse[x]
    return {"beta": b, "se": se, "ic_inf": b - 1.96 * se, "ic_sup": b + 1.96 * se,
            "rho": b * sd_w(s[x], s["w"]) / sd_w(s["esc_h"], s["w"]),
            "media_prog": media_w(s[x], s["w"]), "media_hijo": media_w(s["esc_h"], s["w"]), "n": len(s),
            "r2": m.rsquared}


generador = np.random.default_rng(314484)
filas = []
for e in range(1, 33):
    s = d[d["ent"] == e]
    ambos = s.dropna(subset=["esc_h", "esc_p", "esc_m"])
    conjunta = mco_w(ambos, ["esc_p", "esc_m"])
    y, xp, xm, w = (ambos[c].values for c in ("esc_h", "esc_p", "esc_m", "w"))
    K = np.stack([generador.integers(0, len(y), len(y)) for _ in range(999)])
    Y, XP, XM, W = y[K], xp[K], xm[K], w[K]
    dif_beta = beta_w(Y, XM, W) - beta_w(Y, XP, W)
    dif_rho = (beta_w(Y, XM, W) * sd_w(XM, W) - beta_w(Y, XP, W) * sd_w(XP, W)) / sd_w(Y, W)
    filas.append({"ent": e,
                  **{f"{k}_P": v for k, v in beta_y_rho(s, "p").items()},
                  **{f"{k}_M": v for k, v in beta_y_rho(s, "m").items()},
                  "bP_conjunta": conjunta.params["esc_p"], "bM_conjunta": conjunta.params["esc_m"],
                  "n_conjunta": len(ambos), "dif_beta": beta_w(y, xm, w) - beta_w(y, xp, w),
                  "dif_inf": np.percentile(dif_beta, 2.5), "dif_sup": np.percentile(dif_beta, 97.5),
                  "dif_rho": (beta_w(y, xm, w) * sd_w(xm, w) - beta_w(y, xp, w) * sd_w(xp, w)) / sd_w(y, w),
                  "difrho_inf": np.percentile(dif_rho, 2.5), "difrho_sup": np.percentile(dif_rho, 97.5)})
resultados = pd.read_csv("../datos/gini_entidades_2016.csv").merge(pd.DataFrame(filas), on="ent")
resultados["razon_M_P"] = resultados["beta_M"] / resultados["beta_P"]
resultados["quien"] = np.select([resultados["dif_inf"] > 0, resultados["dif_sup"] < 0], ["Madre", "Padre"],
                                "Ambos (sin dif. sig.)")

ambos = d.dropna(subset=["esc_h", "esc_p", "esc_m"])
conjunta = mco_w(ambos, ["esc_p", "esc_m"])
nacional = {"P": beta_y_rho(d, "p"), "M": beta_y_rho(d, "m"),
            "conjunta": {"bP": conjunta.params["esc_p"], "seP": conjunta.bse["esc_p"],
                         "bM": conjunta.params["esc_m"], "seM": conjunta.bse["esc_m"], "n": len(ambos),
                         "corr_padre_madre": ambos["esc_p"].corr(ambos["esc_m"])}}
grupos = {"Hijos (hombres)": d["mujer"] == 0, "Hijas (mujeres)": d["mujer"] == 1,
          **{f"Cohorte {c}": d["edad"].between(a, b) for c, (a, b) in COHORTES.items()},
          "Sin quienes aún estudian": d["asiste"] == 0}
heterogeneidad = pd.DataFrame([{"grupo": g, **{f"{k}_P": v for k, v in beta_y_rho(d[f], "p").items()},
                                **{f"{k}_M": v for k, v in beta_y_rho(d[f], "m").items()}}
                               for g, f in grupos.items()])


def gran_gatsby(y):
    X = sm.add_constant(resultados["gini"])
    m, robusto = sm.OLS(resultados[y], X).fit(), sm.OLS(resultados[y], X).fit(cov_type="HC1")
    sub = resultados[~resultados["estado"].isin(["GTO", "NL"])]
    m2 = sm.OLS(sub[y], sm.add_constant(sub["gini"])).fit()
    return {"a": m.params["const"], "b": m.params["gini"], "se": m.bse["gini"], "p": m.pvalues["gini"],
            "p_HC1": robusto.pvalues["gini"], "r2": m.rsquared, "correlacion": resultados["gini"].corr(resultados[y]),
            "spearman": resultados["gini"].corr(resultados[y], method="spearman"),
            "b_sin_GTO_NL": m2.params["gini"], "p_sin_GTO_NL": m2.pvalues["gini"]}


gatsby = {y: gran_gatsby(y) for y in ("beta_P", "beta_M", "rho_P", "rho_M")}
for p in "PM":
    m = sm.OLS(resultados[f"beta_{p}"], sm.add_constant(resultados[["gini", f"media_prog_{p}"]])).fit()
    gatsby[f"beta_{p}_con_control"] = {"b_gini": m.params["gini"], "p_gini": m.pvalues["gini"],
                                       "b_media": m.params[f"media_prog_{p}"], "p_media": m.pvalues[f"media_prog_{p}"]}

resultados.to_csv("resultados/resultados_entidades.csv", index=False)
heterogeneidad.to_csv("resultados/heterogeneidad.csv", index=False)
with open("resultados/resultados.json", "w") as archivo:
    json.dump({"diagnostico": diagnostico, "matrices": matrices, "indices_extra": indices_extra, "nacional": nacional,
               "gatsby": gatsby, "niveles": NIVELES}, archivo, indent=1, default=float)

print(pd.DataFrame({"Padre": nacional["P"], "Madre": nacional["M"]}).loc[["beta", "se", "rho", "n"]].round(3))
print(pd.DataFrame(gatsby).loc[["b", "p", "r2"], ["beta_P", "beta_M"]].round(3))
