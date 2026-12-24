# Ensayo 1: Remesas y convergencia regional en México, 2003-2024

**Pregunta:** ¿Aceleran las remesas el cierre de brechas entre las entidades federativas?

**Método:** Panel de 32 entidades (2003-2024) con PIB per cápita total y no petrolero. σ y β convergencia; β condicional con remesas; 2SLS con el % de viviendas con emigrantes en 2000 como instrumento; panel de 4 periodos con efectos fijos e instrumento shift-share (exposición migratoria × empleo hispano en EE. UU.).

**Datos:** `datos/panel_remesas_pibe_2003_2024.csv` (incluido). Para volver a armarlo, los archivos originales en `datos/remesas/`.

**Cómo correrlo** (desde esta carpeta):

```
python construir_panel.py   (opcional, necesita los archivos originales)
python descriptivo.py
python modelos.py
```

**Resultados** (en `resultados/`): estadísticos descriptivos, σ y β convergencia, modelos MCO y 2SLS, panel y gráficas.
