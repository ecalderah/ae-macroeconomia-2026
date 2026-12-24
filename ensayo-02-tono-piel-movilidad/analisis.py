import os
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm

os.makedirs("resultados", exist_ok=True)
GRUPOS = ["Oscuro (A-E)", "Medio (F-H)", "Claro (I-K)"]
COHORTES5 = [24, 29, 34, 39, 44, 49, 54, 59, 64]


def pca_w(X, w):
    media = np.average(X, weights=w, axis=0)
    sd = np.sqrt(np.average((X - media) ** 2, weights=w, axis=0))
    Z = (X - media) / np.where(sd == 0, 1, sd)
    valores, vectores = np.linalg.eigh((Z * w[:, None]).T @ Z / w.sum())
    return Z @ (vectores[:, -1] * np.sign(vectores[:, -1].sum())), valores[-1] / valores.sum()


def percentil_w(x, w):
    t = pd.DataFrame({"x": np.round(x, 10), "w": w})
    g = t.groupby("x")["w"].sum()
    return t["x"].map((g.cumsum() - g / 2) / g.sum() * 100).values


def percentil_dentro(d, columna, grupos):
    return pd.concat([pd.Series(percentil_w(s[columna].values, s["w"].values), index=s.index)
                      for _, s in d.groupby(grupos)])


def mco_w(y, X, s):
    return sm.WLS(y.astype(float), sm.add_constant(X.astype(float)), weights=s["w"]).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(s["upm"])[0]})


raw = pd.read_csv("../datos/MMSI_2016.csv", low_memory=False)
raw = raw[raw["P2_9_3"].astype(str).str.strip() != ""].reset_index(drop=True).astype(str).apply(lambda s: s.str.strip())
m = pd.read_csv("../practica-08-movilidad-riqueza/resultados/base_p8.csv").assign(
    tono=pd.to_numeric(raw["P10_2"], errors="coerce"), habla_ind=(raw["P10_1"] == "1").astype(int),
    padres_ind=((raw["P3_3"] == "1") | (raw["P4_3"] == "1")).astype(int))
m = m.rename(columns={"R_p_pca": "R_p", "R_h_pca": "R_h", "esc_h": "S_h"})

emovi = pd.read_stata("../datos/emovi/ESRU-EMOVI 2017 Entrevistado.dta", convert_categoricals=False)
BIENES_ORIGEN = [f"p30_{x}" for x in "abcde"] + [f"p32_{x}" for x in "abcd"] + [f"p33_{x}" for x in "abcdefghijklmn"] + \
                [f"p34_{x}" for x in "abcdefgh"]
BIENES_ACTUAL = [f"p125{x}" for x in "abcde"] + [f"p126{x}" for x in "abcdefghijklmnopqr"] + \
                [f"p128{x}" for x in "abcdef"] + [f"p129{x}" for x in "abcde"]
ANIOS_BASE = {1: 0, 2: 0, 3: 6, 4: 6, 5: 9, 6: 9, 7: 9, 8: 12, 9: 9, 10: 12, 11: 12, 12: 16}
GRADOS_MAX = {1: 0, 2: 6, 3: 3, 4: 3, 5: 3, 6: 3, 7: 3, 8: 3, 9: 4, 10: 4, 11: 5, 12: 4}


def anios_emovi(col_nivel, col_grado, col_asistio=None):
    nivel, grado = emovi[col_nivel].astype(float), emovi[col_grado].astype(float)
    maximo = nivel.map(GRADOS_MAX)
    anios = nivel.map(ANIOS_BASE) + np.minimum(grado.fillna(maximo), maximo)
    anios = anios.mask(nivel == 97, 0)
    return anios if col_asistio is None else anios.mask(emovi[col_asistio] == 2, 0)


e = pd.DataFrame({
    "w": emovi["factor"].astype(float), "upm": emovi["est_dis"].astype(str) + "_" + emovi["upm"].astype(str),
    "edad": emovi["p05"].astype(float), "mujer": (emovi["p06"] == 2).astype(int),
    "region": emovi["region"].map({1: "Norte", 2: "Norte-occidente", 3: "Centro-norte", 4: "Centro", 5: "Sur"}),
    "tono": emovi["p151"].astype(float), "padres_ind": ((emovi["p39"] == 1) | (emovi["p39m"] == 1)).astype(int),
    "habla_ind": np.nan, "S_h": anios_emovi("p13", "p14")})
e["coh5"] = pd.cut(e["edad"], COHORTES5).astype(str)
e["coh10"] = pd.cut(e["edad"], [24, 34, 44, 54, 64], labels=["25-34", "35-44", "45-54", "55-64"]).astype(str)
e["I_p"], varianza_origen = pca_w((emovi[BIENES_ORIGEN] == 1).values.astype(float), e["w"].values)
e["I_h"], varianza_actual = pca_w(np.column_stack([(emovi[BIENES_ACTUAL] == 1).values, emovi["p131"] > 0]).astype(float),
                                  e["w"].values)
e["R_p"], e["R_h"] = percentil_dentro(e, "I_p", "coh5"), percentil_dentro(e, "I_h", "coh5")


def guardar_modelo(r):
    return {"coef": r.params.to_dict(), "se": r.bse.to_dict(), "p": r.pvalues.to_dict(), "r2": r.rsquared,
            "n": int(r.nobs), "cov_oscuro_claro": r.cov_params().loc["oscuro", "claro"]}


def efecto_tono(r, **extra):
    return {"oscuro": r.params["oscuro"], "se_oscuro": r.bse["oscuro"], "claro": r.params["claro"],
            "se_claro": r.bse["claro"], **extra}


def analizar(d, nombre):
    d = d.dropna(subset=["R_p", "R_h", "tono"]).copy()
    d["grupo"] = pd.cut(d["tono"], [0, 5, 8, 11], labels=GRUPOS)
    d["oscuro"], d["claro"] = (d["grupo"] == GRUPOS[0]).astype(int), (d["grupo"] == GRUPOS[2]).astype(int)
    d["Qp"], d["Qh"] = np.ceil(d["R_p"] / 20).clip(1, 5), np.ceil(d["R_h"] / 20).clip(1, 5)
    d["Rp_x_oscuro"], d["Rp_x_claro"] = d["R_p"] * d["oscuro"], d["R_p"] * d["claro"]
    d["decil"] = np.ceil(d["R_p"] / 10).clip(1, 10)

    filas = []
    for g, s in d.groupby("grupo", observed=True):
        r = mco_w(s["R_h"], s[["R_p"]], s)
        V = r.cov_params()
        pobres, q1, esc = s[s["Qp"] <= 2], s[s["Qp"] == 1], s.dropna(subset=["S_h"])
        filas.append({"grupo": g, "n": len(s), "poblacion": s["w"].sum(),
                      "R_origen": np.average(s["R_p"], weights=s["w"]), "R_actual": np.average(s["R_h"], weights=s["w"]),
                      "escolaridad": np.average(esc["S_h"], weights=esc["w"]),
                      "beta": r.params["R_p"], "se": r.bse["R_p"], "p25": r.params["const"] + 25 * r.params["R_p"],
                      "se_p25": np.sqrt(V.loc["const", "const"] + 625 * V.loc["R_p", "R_p"] + 50 * V.loc["const", "R_p"]),
                      "P11": np.average(q1["Qh"] == 1, weights=q1["w"]) * 100,
                      "ascenso_40_a_40": np.average(pobres["Qh"] >= 4, weights=pobres["w"]) * 100})
    descriptivos = pd.DataFrame(filas)
    descriptivos["pct_poblacion"] = descriptivos["poblacion"] / descriptivos["poblacion"].sum() * 100
    d.groupby(["grupo", "decil"], observed=True).apply(lambda s: pd.Series({
        "x": np.average(s["R_p"], weights=s["w"]), "y": np.average(s["R_h"], weights=s["w"]), "n": len(s)}),
        include_groups=False).reset_index().to_csv(f"resultados/curva_{nombre}.csv", index=False)

    fe = pd.get_dummies(d["region"], prefix="reg", drop_first=True).join(
        pd.get_dummies(d["coh10"], prefix="coh", drop_first=True))
    indigena = ["padres_ind", "habla_ind"] if d["habla_ind"].notna().all() else ["padres_ind"]
    base = ["R_p", "oscuro", "claro", "mujer"]
    X = lambda s, cols: s[cols].join(fe)
    s4 = d.dropna(subset=["S_h"])
    modelos = {"M1": mco_w(d["R_h"], X(d, base), d),
               "M2": mco_w(d["R_h"], X(d, base + ["Rp_x_oscuro", "Rp_x_claro"]), d),
               "M3": mco_w(d["R_h"], X(d, base + indigena), d),
               "M4": mco_w(s4["R_h"], X(s4, base + ["S_h"] + indigena), s4),
               "M3_muestra_M4": mco_w(s4["R_h"], X(s4, base + indigena), s4)}
    modelos = {k: guardar_modelo(r) for k, r in modelos.items()}
    for mod in modelos.values():
        c, se = mod["coef"], mod["se"]
        mod["brecha"] = c["claro"] - c["oscuro"]
        mod["se_brecha"] = float(np.sqrt(se["claro"] ** 2 + se["oscuro"] ** 2 - 2 * mod["cov_oscuro_claro"]))

    b = d[d["Qp"] <= 2].assign(sube=lambda s: (s["Qh"] >= 4) * 100.0)
    r = mco_w(b["sube"], X(b, base + indigena), b)
    ascenso = {"coef": r.params.to_dict(), "se": r.bse.to_dict(), "p": r.pvalues.to_dict(), "n": int(r.nobs),
               "media": float(np.average(b["sube"], weights=b["w"]))}

    r = mco_w(d["R_h"], X(d, ["R_p", "tono", "mujer"] + indigena), d)
    d["R_p_region"], d["R_h_region"] = (percentil_dentro(d, c, ["region", "coh5"]) for c in ("R_p", "R_h"))
    no_ind = d[(d["padres_ind"] == 0) & (d["habla_ind"].fillna(0) == 0)]
    r_no_ind = mco_w(no_ind["R_h"], X(no_ind, base), no_ind)
    robustez = {"tono_continuo": {"b": r.params["tono"], "se": r.bse["tono"]},
                "percentiles_por_region": efecto_tono(mco_w(d["R_h_region"],
                                                            X(d, ["R_p_region", "oscuro", "claro", "mujer"] + indigena), d)),
                "sin_origen_indigena": efecto_tono(r_no_ind, n=int(r_no_ind.nobs))}
    for sexo, etiqueta in [(0, "hombres"), (1, "mujeres")]:
        s = d[d["mujer"] == sexo]
        r = mco_w(s["R_h"], X(s, ["R_p", "oscuro", "claro"] + indigena), s)
        robustez[etiqueta] = efecto_tono(r, n=int(r.nobs))

    r = mco_w(d["R_h"], d[["R_p"]], d)
    return {"n": len(d), "descriptivos": descriptivos.to_dict("records"), "modelos": modelos, "ascenso": ascenso,
            "robustez": robustez, "distribucion_tono": (d.groupby("tono")["w"].sum() / d["w"].sum() * 100).to_dict(),
            "por_tono": [{"tono": t, "R_origen": np.average(s["R_p"], weights=s["w"]),
                          "R_actual": np.average(s["R_h"], weights=s["w"]), "n": len(s)} for t, s in d.groupby("tono")],
            "beta_nacional": {"b": r.params["R_p"], "se": r.bse["R_p"]}}


resultados = {"varianza_pca_emovi": {"origen": varianza_origen, "actual": varianza_actual,
                                     "bienes_origen": len(BIENES_ORIGEN), "bienes_actual": len(BIENES_ACTUAL) + 1},
              "MMSI": analizar(m, "mmsi"), "EMOVI": analizar(e, "emovi")}
with open("resultados/resultados.json", "w") as archivo:
    json.dump(resultados, archivo, indent=1, default=float)

print(pd.DataFrame({encuesta: {f"brecha {k}": resultados[encuesta]["modelos"][k]["brecha"] for k in ("M1", "M3", "M4")}
                    | {"beta nacional": resultados[encuesta]["beta_nacional"]["b"]}
                    for encuesta in ("MMSI", "EMOVI")}).round(2).to_string())
