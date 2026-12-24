# Aplicaciones Empíricas de Macroeconomía 2026

Código de las prácticas y ensayos del curso **Temas Selectos: Aplicaciones Empíricas de Macroeconomía** (Universidad de Guanajuato, 2026).
Cada carpeta corresponde a una entrega y reproduce las tablas y gráficas de su reporte.

**Autor:** Edgar Israel Caldera Hernández, División de Ciencias Económico Administrativas, Universidad de Guanajuato.

## Contenido

| Carpeta | Tema | Métodos | Datos |
|---|---|---|---|
| [`practica-01-filtro-hp`](practica-01-filtro-hp) | Ciclos económicos de México, 1960-2025 | Filtro Hodrick-Prescott (λ = 100), correlación cruzada, persistencia | Banco Mundial |
| [`practica-02-filtro-bk`](practica-02-filtro-bk) | Ciclos económicos de México | Filtro Baxter-King (2-8 años, K = 3), comparación con HP | Banco Mundial |
| [`practica-03-filtro-cf`](practica-03-filtro-cf) | Ciclos económicos de México | Filtro Christiano-Fitzgerald (2-8 años), comparación con HP | Banco Mundial |
| [`practica-04-beta-convergencia`](practica-04-beta-convergencia) | Convergencia en Europa, 1960-2025 | β convergencia absoluta (MCO) | Banco Mundial |
| [`practica-05-sigma-convergencia`](practica-05-sigma-convergencia) | Convergencia en Europa, 1960-2025 | σ convergencia, tendencia con errores Newey-West, AR(1) | Banco Mundial |
| [`practica-06-deuda-estatal`](practica-06-deuda-estatal) | Deuda pública de los estados de México, 1989-2024 | β convergencia de la deuda y del PIB estatal | SHCP, INEGI, CONAPO |
| [`practica-07-movilidad-educativa`](practica-07-movilidad-educativa) | Movilidad social en educación | Matrices de transición, β y ρ intergeneracionales, bootstrap, curva del Gran Gatsby | INEGI, MMSI 2016 |
| [`practica-08-movilidad-riqueza`](practica-08-movilidad-riqueza) | Movilidad social en riqueza | Índices de riqueza (PCA, MCA), regresión rango-rango, matriz de quintiles | INEGI, MMSI 2016 |
| [`ensayo-01-remesas-convergencia`](ensayo-01-remesas-convergencia) | Remesas y convergencia regional, 2003-2024 | β y σ convergencia, 2SLS, panel con efectos fijos, instrumento shift-share | Banxico, INEGI, CONAPO, FRED |
| [`ensayo-02-tono-piel-movilidad`](ensayo-02-tono-piel-movilidad) | Tono de piel y movilidad social | Regresión rango-rango por tono de piel, brechas, mediación por escolaridad | MMSI 2016, ESRU-EMOVI 2017 |

## Estructura

```
.
├── datos/                     bases que usa el código (ver datos/README.md)
├── practica-01-filtro-hp/
│   ├── practica01.py
│   └── README.md
├── ...
└── ensayo-02-tono-piel-movilidad/
    ├── analisis.py
    ├── figuras.py
    └── README.md
```

Cada script guarda sus tablas (`.csv`) y gráficas (`.png`) en una carpeta `resultados/` dentro de su carpeta.

## Cómo correrlo

1. Instala Python 3.10 o más reciente y las librerías:

   ```
   pip install -r requirements.txt
   ```

2. Las prácticas 1 a 6 y los modelos del Ensayo 1 ya tienen sus datos en `datos/`.
   Para las prácticas 7 y 8 y el Ensayo 2 hay que descargar las encuestas (ver [`datos/README.md`](datos/README.md)).

3. Entra a la carpeta de la entrega y corre su script, por ejemplo:

   ```
   cd practica-01-filtro-hp
   python practica01.py
   ```

   En las carpetas con dos scripts, primero `analisis.py` y luego `figuras.py`.
   El Ensayo 2 usa la base que genera la Práctica 8, así que primero corre la Práctica 8.

## Licencia

El código está bajo la licencia [MIT](LICENSE). Los datos son de sus fuentes originales (ver `datos/README.md`).
