# Datos

## Incluidos en el repositorio

| Archivo | Contenido | Fuente | Lo usa |
|---|---|---|---|
| `mexico_1960_2025.csv` | PIB, consumo, inversión bruta, gobierno, exportaciones, importaciones, valor agregado por sector (dólares constantes de 2015) y desempleo de México, 1960-2025 | Banco Mundial, World Development Indicators (base de la sesión de gretl del curso) | Prácticas 1, 2 y 3 |
| `europa_pib_pc_usd2015.csv` | PIB per cápita en dólares constantes de 2015, 31 países europeos, 1960-2025 | Banco Mundial, WDI (archivo `UE27.xlsx` del curso) | Prácticas 4 y 5 |
| `europa_poblacion.csv` | Población total, mismos países | Banco Mundial, WDI | Práctica 5 |
| `europa_pib_pc_ppa.csv` | PIB per cápita en PPA (dólares internacionales corrientes), desde 1990 | Banco Mundial, WDI | Práctica 5 |
| `deuda_estatal_1989_2024.csv` | Deuda pública estatal y PIB estatal (millones de pesos de 2018), población y región, 32 entidades, 1989-2024 | SHCP (deuda), INEGI (PIBE base 2018), CONAPO (población), INPC para deflactar; archivo `Deuda_PIBE1989-2024.xlsx` del curso | Práctica 6 |
| `gini_entidades_2016.csv` | Coeficiente de Gini por entidad, 2016 | Plantilla `CurvaGranGatsby2016_2026.xlsx` del curso | Práctica 7 |
| `panel_remesas_pibe_2003_2024.csv` | Panel de remesas, PIB estatal (total y no petrolero), población e instrumentos, 32 entidades, 2003-2024 | Lo arma `ensayo-01-remesas-convergencia/construir_panel.py` | Ensayo 1 |

## Qué hay que descargar (no se suben por su tamaño o por sus términos de uso)

| Qué | Dónde ponerlo | De dónde |
|---|---|---|
| Módulo de Movilidad Social Intergeneracional 2016 (`MMSI_2016.csv`) | `datos/MMSI_2016.csv` | INEGI: https://www.inegi.org.mx/programas/mmsi/2016/ |
| ESRU-EMOVI 2017 (`ESRU-EMOVI 2017 Entrevistado.dta`) | `datos/emovi/` | Centro de Estudios Espinosa Yglesias, con registro: https://ceey.org.mx/contenido/que-hacemos/emovi/ |
| Archivos originales del Ensayo 1 (solo para volver a armar el panel) | `datos/remesas/` | Ver la lista abajo |

### Archivos originales del Ensayo 1 (`datos/remesas/`)

- `Banxico_CE100_remesas_entidad_2003T1-2026T3.csv`: Banco de México, SIE, cuadro CE100 (remesas por entidad, trimestral).
- `Banxico_SF43718_tipo_cambio_FIX_diario_2003-2026.csv`: Banco de México, SIE, serie SF43718 (tipo de cambio FIX).
- `pibe/PIBE_2.xlsx` y `pibe/PIBE_14.xlsx`: INEGI, PIB por Entidad Federativa base 2018 (https://www.inegi.org.mx/programas/pibent/2018/). Se descomprime el archivo de tabulados en `pibe/`.
- `00_Pob_Mitad_1950_2070.csv`: CONAPO, población a mitad de año (https://www.datos.gob.mx/dataset/proyecciones-de-poblacion).
- `01_iim_mex_eeuu_2000_entidad.csv` y `02_iim_mex_eeuu_2010_entidad_conapo.csv`: CONAPO, Índice de intensidad migratoria México-Estados Unidos (https://www.datos.gob.mx/dataset/indice_intensidad_migratoria).
- `FRED_LNU02000009_USCONS_mensual.csv`: empleo hispano (LNU02000009) y en construcción (USCONS) en EE. UU., vía FRED (https://fred.stlouisfed.org).
