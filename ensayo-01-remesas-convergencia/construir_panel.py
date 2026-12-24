import csv
import numpy as np
import pandas as pd

CRUDOS = "../datos/remesas/"
ENTIDADES = ["Aguascalientes", "Baja California", "Baja California Sur", "Campeche", "Coahuila", "Colima",
             "Chiapas", "Chihuahua", "Ciudad de México", "Durango", "Guanajuato", "Guerrero", "Hidalgo",
             "Jalisco", "México", "Michoacán", "Morelos", "Nayarit", "Nuevo León", "Oaxaca", "Puebla",
             "Querétaro", "Quintana Roo", "San Luis Potosí", "Sinaloa", "Sonora", "Tabasco", "Tamaulipas",
             "Tlaxcala", "Veracruz", "Yucatán", "Zacatecas"]
CLAVE = {entidad: i + 1 for i, entidad in enumerate(ENTIDADES)}


def leer_banxico(archivo):
    lineas = open(CRUDOS + archivo, encoding="latin1").read().splitlines()
    titulos = next(r for r in csv.reader(lineas) if r and r[0] == "Título")
    inicio = next(i for i, linea in enumerate(lineas) if linea.startswith('"Fecha"')) + 1
    return titulos, pd.DataFrame([linea.split(",") for linea in lineas[inicio:] if linea.strip()])


titulos, remesas = leer_banxico("Banxico_CE100_remesas_entidad_2003T1-2026T3.csv")
nombres = [t.replace("Ingresos por Remesas Familiares", "").strip(" ,") for t in titulos[1:]]
nombres = [{"Estado de México": "México", "Distrito Federal": "Ciudad de México"}.get(n, n) for n in nombres]
remesas = remesas.iloc[:, :34].set_axis(["fecha"] + [n if n in ENTIDADES else "Nacional" for n in nombres], axis=1)
remesas = remesas[["fecha"] + ENTIDADES + ["Nacional"]].set_index("fecha").astype(float)
remesas.index = pd.to_datetime(remesas.index, format="%d/%m/%Y").year
completos = remesas.groupby(level=0).size().loc[lambda n: n == 4].index
remesas_anuales = remesas.groupby(level=0).sum().loc[completos]

_, fix = leer_banxico("Banxico_SF43718_tipo_cambio_FIX_diario_2003-2026.csv")
fix = fix[fix[1].str.match(r"^[0-9.]+$")]
fix_anual = fix[1].astype(float).groupby(pd.to_datetime(fix[0], format="%d/%m/%Y").dt.year).mean()


def leer_pibe(archivo, unidad):
    hoja = pd.read_excel(CRUDOS + "pibe/" + archivo, header=None)
    inicio = hoja.index[hoja[0].astype(str).str.strip() == unidad][0]
    bloque = hoja.iloc[inicio + 2:inicio + 35].set_axis(["entidad"] + [int(str(a)[:4]) for a in hoja.iloc[4, 1:]], axis=1)
    bloque["entidad"] = bloque["entidad"].astype(str).str.strip().replace(
        {"Coahuila de Zaragoza": "Coahuila", "Michoacán de Ocampo": "Michoacán",
         "Veracruz de Ignacio de la Llave": "Veracruz", "Estados Unidos Mexicanos": "Nacional"})
    return bloque.set_index("entidad").astype(float)


pibe_2018 = leer_pibe("PIBE_2.xlsx", "Millones de pesos a precios de 2018")
pibe_corrientes = leer_pibe("PIBE_2.xlsx", "Millones de pesos")
petrolero_2018 = leer_pibe("PIBE_14.xlsx", "Millones de pesos a precios de 2018").reindex(pibe_2018.index).fillna(0.0)
poblacion = pd.read_csv(CRUDOS + "00_Pob_Mitad_1950_2070.csv", usecols=["ANIO", "CVE_GEO", "POBLACION"])
poblacion = poblacion.groupby(["ANIO", "CVE_GEO"])["POBLACION"].sum().unstack()

anios = [a for a in remesas_anuales.index if a in pibe_2018.columns]
panel = pd.DataFrame([{"cve_ent": CLAVE[e], "entidad": e, "anio": a, "poblacion": poblacion.loc[a, CLAVE[e]],
                       "remesas_mdd": remesas_anuales.loc[a, e], "tc_fix_prom": fix_anual.loc[a],
                       "remesas_mdp_corr": remesas_anuales.loc[a, e] * fix_anual.loc[a],
                       "pibe_mdp_2018": pibe_2018.loc[e, a], "pibe_mdp_corr": pibe_corrientes.loc[e, a],
                       "pibe_petrolero_mdp_2018": petrolero_2018.loc[e, a]} for e in ENTIDADES for a in anios])
panel["deflactor_pibe_2018"] = panel["pibe_mdp_corr"] / panel["pibe_mdp_2018"] * 100
panel["pibe_pc_2018"] = panel["pibe_mdp_2018"] * 1e6 / panel["poblacion"]
panel["pibe_nopetro_pc_2018"] = (panel["pibe_mdp_2018"] - panel["pibe_petrolero_mdp_2018"]) * 1e6 / panel["poblacion"]
panel["remesas_pc_usd"] = panel["remesas_mdd"] * 1e6 / panel["poblacion"]
panel["remesas_pc_2018"] = panel["remesas_mdp_corr"] * 1e6 / panel["poblacion"] / (panel["deflactor_pibe_2018"] / 100)
panel["remesas_pct_pibe"] = panel["remesas_mdp_corr"] / panel["pibe_mdp_corr"] * 100

migracion = {anio: pd.read_csv(CRUDOS + archivo).set_index("cve_ent") for anio, archivo in
             [(2000, "01_iim_mex_eeuu_2000_entidad.csv"), (2010, "02_iim_mex_eeuu_2010_entidad_conapo.csv")]}
for columna in ("viv_emig", "viv_rem", "viv_circ", "viv_ret", "iaim"):
    for anio, tabla in migracion.items():
        panel[f"{columna}_{anio}"] = panel["cve_ent"].map(tabla[columna])
eeuu = pd.read_csv(CRUDOS + "FRED_LNU02000009_USCONS_mensual.csv", parse_dates=["observation_date"])
eeuu = eeuu.groupby(eeuu["observation_date"].dt.year)[["LNU02000009", "USCONS"]].mean()
panel["us_empleo_hispano_miles"] = panel["anio"].map(eeuu["LNU02000009"])
panel["us_empleo_construccion_miles"] = panel["anio"].map(eeuu["USCONS"])
panel["z_bartik_hisp"] = panel["viv_emig_2000"] / 100 * np.log(panel["us_empleo_hispano_miles"])
panel["z_bartik_cons"] = panel["viv_emig_2000"] / 100 * np.log(panel["us_empleo_construccion_miles"])

panel.sort_values(["cve_ent", "anio"]).to_csv("../datos/panel_remesas_pibe_2003_2024.csv", index=False, encoding="utf-8-sig")
print(f"Panel {panel.shape}, {panel['anio'].min()}-{panel['anio'].max()}; "
      f"diferencia estados vs nacional: {(remesas_anuales[ENTIDADES].sum(axis=1) - remesas_anuales['Nacional']).abs().max():.4f}")
