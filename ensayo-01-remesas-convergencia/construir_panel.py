# Ensayo 1: Remesas y convergencia regional en México, 2003-2024
# Paso 1 de 3: armar el panel anual por entidad a partir de los archivos originales.
#
# Archivos que necesita en ../datos/remesas/ (ver datos/README.md para descargarlos):
#   - Banxico_CE100_remesas_entidad_2003T1-2026T3.csv     remesas por entidad, trimestral, millones de USD
#   - Banxico_SF43718_tipo_cambio_FIX_diario_2003-2026.csv tipo de cambio FIX diario
#   - pibe/PIBE_2.xlsx y pibe/PIBE_14.xlsx                 PIB por entidad y minería petrolera (INEGI)
#   - 00_Pob_Mitad_1950_2070.csv                           población a mitad de año (CONAPO)
#   - 01_iim_mex_eeuu_2000_entidad.csv y 02_iim_...2010    intensidad migratoria (CONAPO)
#   - FRED_LNU02000009_USCONS_mensual.csv                  empleo hispano y de construcción en EE. UU.
#
# Resultado: ../datos/panel_remesas_pibe_2003_2024.csv
# Para correrlo: python construir_panel.py

import csv
import numpy as np
import pandas as pd

CRUDOS = "../datos/remesas/"

ENTIDADES = ["Aguascalientes", "Baja California", "Baja California Sur", "Campeche", "Coahuila", "Colima",
             "Chiapas", "Chihuahua", "Ciudad de México", "Durango", "Guanajuato", "Guerrero", "Hidalgo",
             "Jalisco", "México", "Michoacán", "Morelos", "Nayarit", "Nuevo León", "Oaxaca", "Puebla",
             "Querétaro", "Quintana Roo", "San Luis Potosí", "Sinaloa", "Sonora", "Tabasco", "Tamaulipas",
             "Tlaxcala", "Veracruz", "Yucatán", "Zacatecas"]
CLAVE = {}
for i, entidad in enumerate(ENTIDADES):
    CLAVE[entidad] = i + 1

# ---------------------------------------------------------------
# 1. Remesas (Banxico CE100)
# ---------------------------------------------------------------
lineas = open(CRUDOS + "Banxico_CE100_remesas_entidad_2003T1-2026T3.csv", encoding="latin1").read().splitlines()
# los títulos de las series vienen en el renglón que empieza con "Título"
for renglon in csv.reader(lineas):
    if renglon and renglon[0] == "Título":
        titulos = renglon
        break
# Banxico ordena las entidades distinto que el INEGI, por eso empato por nombre y no por posición
nombres_banxico = {"Estado de México": "México", "Distrito Federal": "Ciudad de México"}
columnas = []
for t in titulos[1:]:
    nombre = t.replace("Ingresos por Remesas Familiares, ", "").replace("Ingresos por Remesas Familiares", "").strip(" ,")
    nombre = nombres_banxico.get(nombre, nombre)
    if nombre in ENTIDADES:
        columnas.append(nombre)
    else:
        columnas.append("Nacional")

inicio = 0
for i, linea in enumerate(lineas):
    if linea.startswith('"Fecha"'):
        inicio = i + 1
        break
filas = []
for linea in lineas[inicio:]:
    if linea.strip():
        filas.append(linea.split(","))
remesas = pd.DataFrame(filas).iloc[:, :34]
remesas.columns = ["fecha"] + columnas
remesas = remesas[["fecha"] + ENTIDADES + ["Nacional"]]
remesas["fecha"] = pd.to_datetime(remesas["fecha"], format="%d/%m/%Y")
remesas[ENTIDADES + ["Nacional"]] = remesas[ENTIDADES + ["Nacional"]].astype(float)
remesas["anio"] = remesas["fecha"].dt.year

# remesas anuales = suma de los 4 trimestres (solo años completos)
trimestres = remesas.groupby("anio").size()
anios_completos = trimestres[trimestres == 4].index
remesas_anuales = remesas.groupby("anio")[ENTIDADES + ["Nacional"]].sum().loc[anios_completos]
diferencia = (remesas_anuales[ENTIDADES].sum(axis=1) - remesas_anuales["Nacional"]).abs().max()
print("Remesas: años completos", anios_completos.min(), "a", anios_completos.max(),
      "| diferencia máxima entre la suma de estados y el nacional:", round(diferencia, 4))

# ---------------------------------------------------------------
# 2. Tipo de cambio FIX (promedio anual)
# ---------------------------------------------------------------
lineas = open(CRUDOS + "Banxico_SF43718_tipo_cambio_FIX_diario_2003-2026.csv", encoding="latin1").read().splitlines()
for i, linea in enumerate(lineas):
    if linea.startswith('"Fecha"'):
        inicio = i + 1
        break
filas = []
for linea in lineas[inicio:]:
    if linea.strip():
        filas.append(linea.split(","))
tipo_cambio = pd.DataFrame(filas, columns=["fecha", "fix"])
tipo_cambio = tipo_cambio[tipo_cambio["fix"].str.match(r"^[0-9.]+$")]   # quito los días sin dato
tipo_cambio["fecha"] = pd.to_datetime(tipo_cambio["fecha"], format="%d/%m/%Y")
tipo_cambio["fix"] = tipo_cambio["fix"].astype(float)
fix_anual = tipo_cambio.groupby(tipo_cambio["fecha"].dt.year)["fix"].mean()


# ---------------------------------------------------------------
# 3. PIB por entidad (INEGI)
# ---------------------------------------------------------------
def leer_bloque_pibe(archivo, unidad):
    hoja = pd.read_excel(archivo, header=None)
    anios = []
    for a in hoja.iloc[4, 1:].tolist():
        anios.append(int(str(a)[:4]))
    renglon_inicio = hoja.index[hoja[0].astype(str).str.strip() == unidad][0]
    bloque = hoja.iloc[renglon_inicio + 2:renglon_inicio + 35, :].copy()   # nacional + 32 entidades
    bloque.columns = ["entidad"] + anios
    bloque["entidad"] = bloque["entidad"].astype(str).str.strip()
    nombres_inegi = {"Coahuila de Zaragoza": "Coahuila", "Michoacán de Ocampo": "Michoacán",
                     "Veracruz de Ignacio de la Llave": "Veracruz", "Estados Unidos Mexicanos": "Nacional"}
    bloque["entidad"] = bloque["entidad"].replace(nombres_inegi)
    return bloque.set_index("entidad").astype(float)


pibe_2018 = leer_bloque_pibe(CRUDOS + "pibe/PIBE_2.xlsx", "Millones de pesos a precios de 2018")
pibe_corrientes = leer_bloque_pibe(CRUDOS + "pibe/PIBE_2.xlsx", "Millones de pesos")
petrolero_2018 = leer_bloque_pibe(CRUDOS + "pibe/PIBE_14.xlsx", "Millones de pesos a precios de 2018")
petrolero_2018 = petrolero_2018.reindex(pibe_2018.index).fillna(0.0)   # entidades sin petróleo = 0

# ---------------------------------------------------------------
# 4. Población (CONAPO): sumo todas las edades y ambos sexos
# ---------------------------------------------------------------
poblacion = pd.read_csv(CRUDOS + "00_Pob_Mitad_1950_2070.csv", usecols=["ANIO", "CVE_GEO", "POBLACION"])
poblacion = poblacion.groupby(["ANIO", "CVE_GEO"])["POBLACION"].sum().unstack()

# ---------------------------------------------------------------
# 5. Armar el panel
# ---------------------------------------------------------------
anios = []
for a in remesas_anuales.index:
    if a in pibe_2018.columns:
        anios.append(a)

filas = []
for entidad in ENTIDADES:
    clave = CLAVE[entidad]
    for a in anios:
        filas.append({"cve_ent": clave, "entidad": entidad, "anio": a,
                      "poblacion": poblacion.loc[a, clave],
                      "remesas_mdd": remesas_anuales.loc[a, entidad],
                      "tc_fix_prom": fix_anual.loc[a],
                      "remesas_mdp_corr": remesas_anuales.loc[a, entidad] * fix_anual.loc[a],
                      "pibe_mdp_2018": pibe_2018.loc[entidad, a],
                      "pibe_mdp_corr": pibe_corrientes.loc[entidad, a],
                      "pibe_petrolero_mdp_2018": petrolero_2018.loc[entidad, a]})
panel = pd.DataFrame(filas)

panel["deflactor_pibe_2018"] = panel["pibe_mdp_corr"] / panel["pibe_mdp_2018"] * 100
panel["pibe_pc_2018"] = panel["pibe_mdp_2018"] * 1e6 / panel["poblacion"]
panel["pibe_nopetro_pc_2018"] = (panel["pibe_mdp_2018"] - panel["pibe_petrolero_mdp_2018"]) * 1e6 / panel["poblacion"]
panel["remesas_pc_usd"] = panel["remesas_mdd"] * 1e6 / panel["poblacion"]
panel["remesas_pc_2018"] = panel["remesas_mdp_corr"] * 1e6 / panel["poblacion"] / (panel["deflactor_pibe_2018"] / 100)
panel["remesas_pct_pibe"] = panel["remesas_mdp_corr"] / panel["pibe_mdp_corr"] * 100

# ---------------------------------------------------------------
# 6. Variables para el instrumento
# ---------------------------------------------------------------
# migración histórica: % de viviendas con emigrantes a EE. UU., etc. (CONAPO 2000 y 2010)
migracion_2000 = pd.read_csv(CRUDOS + "01_iim_mex_eeuu_2000_entidad.csv").set_index("cve_ent")
migracion_2010 = pd.read_csv(CRUDOS + "02_iim_mex_eeuu_2010_entidad_conapo.csv").set_index("cve_ent")
for columna in ["viv_emig", "viv_rem", "viv_circ", "viv_ret", "iaim"]:
    panel[columna + "_2000"] = panel["cve_ent"].map(migracion_2000[columna])
    panel[columna + "_2010"] = panel["cve_ent"].map(migracion_2010[columna])

# mercado laboral de EE. UU. (promedio anual de los datos mensuales de FRED)
eeuu = pd.read_csv(CRUDOS + "FRED_LNU02000009_USCONS_mensual.csv", parse_dates=["observation_date"])
eeuu = eeuu.groupby(eeuu["observation_date"].dt.year)[["LNU02000009", "USCONS"]].mean()
panel["us_empleo_hispano_miles"] = panel["anio"].map(eeuu["LNU02000009"])
panel["us_empleo_construccion_miles"] = panel["anio"].map(eeuu["USCONS"])

# instrumento shift-share (Bartik): exposición migratoria de 2000 x choque del empleo en EE. UU.
panel["z_bartik_hisp"] = panel["viv_emig_2000"] / 100 * np.log(panel["us_empleo_hispano_miles"])
panel["z_bartik_cons"] = panel["viv_emig_2000"] / 100 * np.log(panel["us_empleo_construccion_miles"])

panel = panel.sort_values(["cve_ent", "anio"]).reset_index(drop=True)
panel.to_csv("../datos/panel_remesas_pibe_2003_2024.csv", index=False, encoding="utf-8-sig")

print("Panel:", panel.shape, "| años", panel["anio"].min(), "a", panel["anio"].max())
print("Población nacional 2024:", round(panel[panel["anio"] == 2024]["poblacion"].sum()))
ultimo = panel[panel["anio"] == 2024]
print("Remesas/PIB nacional 2024 (%):", round(ultimo["remesas_mdp_corr"].sum() / ultimo["pibe_mdp_corr"].sum() * 100, 2))
