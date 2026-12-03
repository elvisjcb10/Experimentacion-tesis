# Predicción mensual de visitas a Saqsaywaman, Cusco

**Autor:** Elvis Jair Casafranca Benavides  
**Universidad:** Universidad Nacional de San Antonio Abad del Cusco (UNSAAC)  
**Escuela profesional:** Ingeniería Informática y de Sistemas  
**Curso:** Seminario de Investigación II

## 1. Descripción del proyecto

Este proyecto implementa la experimentación de la propuesta de tesis:

> Modelo predictivo basado en aprendizaje automático y variables internas y
> externas para estimar la afluencia mensual de visitantes a Saqsaywaman,
> Cusco.

El problema de investigación es determinar si la incorporación de información
externa mejora la precisión del pronóstico mensual frente al uso exclusivo del
historial de visitantes. El objetivo general es comparar, bajo las mismas
fechas y condiciones temporales, modelos estadísticos y de aprendizaje
automático con distintos grupos de variables.

El proyecto es una experimentación científica ejecutable por terminal. No es
una aplicación web ni un sistema de predicción en producción.

## 2. Archivos entregados

El ZIP de entrega contiene únicamente:

- `1_setup_data.py`: descarga y valida el dataset público.
- `2_train.py`: audita los datos, ejecuta la experimentación y exporta resultados.
- `requirements.txt`: versiones exactas obtenidas con `pip freeze` en un entorno limpio.
- `README.md`: documentación de ejecución, metodología y resultados.

Las carpetas `data/` y `outputs/` son creadas automáticamente y no se
incluyen en el ZIP.

## 3. Dataset

El dataset consolidado contiene 210 observaciones mensuales y 34 columnas,
desde enero de 2009 hasta junio de 2026. La variable objetivo es
`visitantes_total`.

El script descarga el archivo público de Google Drive con el ID:

`1P4ma_B6WsRrJQrtesLBHWh6l08KpkB-j`

La descarga se valida antes de publicarse en `data/`:

- Rechazo de páginas HTML de error o autenticación.
- Soporte de entrada CSV o ZIP con un único CSV.
- Tamaño mínimo y codificación UTF-8.
- 210 filas y columnas obligatorias.
- Periodo 2009-01 a 2026-06 sin meses duplicados ni faltantes.
- Coherencia de nacionales + extranjeros = total.
- SHA-256 auditado:
  `f7f43912118cf9dd98c34dc491fb033d8aaf6a0f4ad4b9276b146f193167e425`.

Si ya existe una copia válida, no vuelve a descargarla. La opción
`--force` permite repetir la prueba de red y `--local RUTA` permite probar
una copia auditada sin conexión.

### Variables internas

- Visitantes totales, nacionales y extranjeros.
- Rezagos del historial.
- Promedios y desviaciones móviles.
- Mes codificado con seno y coseno.
- Tendencia y estacionalidad implícitas en los modelos temporales.

Los visitantes nacionales y extranjeros nunca se utilizan en el mismo mes
objetivo; se usan con rezago para evitar reconstruir directamente el total.

### Variables externas

- Clima: temperaturas, humedad, viento, precipitación y días lluviosos.
- Economía: tipo de cambio e inflación.
- Calendario: días del mes, fines de semana, Semana Santa, Inti Raymi,
  Fiestas Patrias y feriados.
- Otros atractivos: Ollantaytambo, Pisaq, Moray, Raqchi, Machu Picchu,
  Tipón y Pikillaqta.
- Transporte: pasajeros totales del aeropuerto de Cusco.

Las variables observacionales externas se rezagan dos meses. Solo las
variables de calendario conocidas anticipadamente se utilizan en el mes
objetivo. Las columnas con cobertura parcial de hospedajes, boletos y turismo
receptivo se auditan, pero no se introducen artificialmente en los modelos.

## 4. Diseño experimental

No se realiza división aleatoria:

- Entrenamiento inicial: 2009-2019.
- Validación temporal progresiva con ventana expansiva: 2020-2023.
- Evaluación retrospectiva: 2024-2025.
- Datos de 2026: auditoría y análisis descriptivo, no evaluación.

Para pronosticar el mes `t` se simula disponibilidad hasta `t-2`. Este
rezago es un supuesto metodológico; no constituye una comprobación de las
fechas históricas reales de publicación. La etiqueta de entrenamiento también
se corta en `t-2`.

La elección del modelo de aprendizaje automático se hace exclusivamente con
el MAE de validación. El periodo 2024-2025 no se utiliza para seleccionar
algoritmo, experimento ni hiperparámetros. Como estos datos y los de 2026 ya
fueron inspeccionados durante el desarrollo, la evaluación se describe como
retrospectiva y no como prueba independiente.

### Experimentos

| Código | Variables |
|---|---|
| E01 | Solo historial de visitantes |
| E02 | Historial + clima rezagado |
| E03 | Historial + economía rezagada |
| E04 | Historial + calendario conocido |
| E05 | Historial + otros atractivos rezagados |
| E06 | Historial + aeropuerto rezagado |
| E07 | Historial + todas las variables externas disponibles |
| E08 | E07 con selección interna de 10 características |

El aporte externo se calcula comparando el mismo algoritmo, los mismos 24
meses y el mismo calendario de entrenamiento contra E01. No se atribuye una
mejora a una variable si cambia simultáneamente el algoritmo o el periodo.

## 5. Modelos y métricas

Modelos implementados:

- Naive estacional.
- ETS.
- SARIMA.
- SARIMAX con clima rezagado y control SARIMA con la misma ventana.
- Ridge.
- Random Forest.
- XGBoost CPU.

Métricas:

- **MAE:** promedio del error absoluto.
- **RMSE:** raíz del promedio del error cuadrático.
- **WAPE:** suma de errores absolutos dividida por la suma de valores reales.
  Este denominador evita dividir individualmente entre meses con cero.
- **MASE:** error absoluto dividido por el promedio histórico del cambio
  estacional absoluto de 12 meses, calculado únicamente con datos disponibles
  en cada origen.

También se registran número de observaciones, variables, periodo y tiempo de
ajuste. La importancia por permutación, los coeficientes de Ridge y las
importancias internas de árboles son descriptivos y no implican causalidad.

Además, `outputs/04_experimentacion/sensibilidad_pandemia.csv` recalcula la
selección descriptiva en la validación completa, sin meses con cero y durante
2022-2023. `outputs/04_experimentacion/incertidumbre_comparaciones.csv` agrega
intervalos de bloques circulares de tres meses (5000 repeticiones), meses con
mejora, Wilcoxon pareado y ajuste de Holm dentro de cada algoritmo.

## 6. Requisitos

Configuración objetivo del docente:

- Ubuntu 24.04.5 LTS.
- Python 3.12.3 y pip 24.0 o posteriores compatibles.
- CPU Intel Xeon W-2123, 4 núcleos y 8 hilos.
- 62 GiB de RAM.
- GPU Quadro P2000 opcional; el proyecto no la utiliza.
- Docker no requerido.

El programa fija una semilla, desactiva CUDA, limita las bibliotecas numéricas
y estimadores a un hilo y, en Linux, aplica `RLIMIT_AS` de 4 GiB antes de
importar las bibliotecas científicas. Se registra la configuración real de
thread pools, tiempo y memoria.

Las dependencias fueron instaladas desde cero y ejecutadas en Windows con
Python 3.12.10. `xgboost-cpu==3.1.3` dispone de ruedas para Python 3.12 en
Windows x86-64 y Linux manylinux x86-64. La ejecución real en Ubuntu y en la
versión de parche exacta Python 3.12.3 queda pendiente porque WSL no estuvo
disponible durante la auditoría; no se afirma una prueba Linux que no se hizo.

## 7. Ejecución en Ubuntu

Desde la carpeta descomprimida:

```bash
python3 -m venv venv_alumno
source venv_alumno/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python 1_setup_data.py
python 2_train.py
deactivate
```

No se necesitan credenciales, CUDA, Docker ni cambios manuales de rutas.

## 8. Ejecución en Windows

En PowerShell, desde la carpeta del proyecto:

```powershell
py -3.12 -m venv venv_alumno
.\venv_alumno\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python 1_setup_data.py
python 2_train.py
deactivate
```

Si PowerShell bloquea la activación, también puede ejecutarse directamente:

```powershell
.\venv_alumno\Scripts\python.exe 1_setup_data.py
.\venv_alumno\Scripts\python.exe 2_train.py
```

## 9. Resultados generados

```text
outputs/
├── 01_auditoria/
├── 02_eda/
├── 03_correlaciones/
├── 04_experimentacion/
├── 05_predicciones/
├── 06_importancia_variables/
├── 07_modelos/
└── 08_informe_resultados/
```

Los archivos principales son:

- `04_experimentacion/metricas_modelos.csv`.
- `04_experimentacion/aporte_variables_vs_historial.csv`.
- `05_predicciones/predicciones_todas.csv`.
- `06_importancia_variables/importancia_variables.csv`.
- `07_modelos/modelo_ml_seleccionado.joblib`.
- `07_modelos/verificacion_recarga.json`.
- `08_informe_resultados/resumen_resultados.txt`.
- `08_informe_resultados/recursos_utilizados.csv`.

## 10. Resultados verificados

Prueba realizada en Windows, Python 3.12.10, con las versiones exactas de
`requirements.txt` instaladas desde cero:

| Configuración | Periodo | MAE |
|---|---|---:|
| ETS + historial | 2024-2025 | 7657.29 |
| Ridge + aeropuerto | 2024-2025 | 9176.04 |
| Ridge + economía | 2024-2025 | 9480.72 |
| Ridge + historial | 2024-2025 | 9579.23 |
| Ridge + calendario | 2024-2025 | 9588.16 |
| Ridge + todas las externas | 2024-2025 | 9629.53 |
| Ridge + otros atractivos | 2024-2025 | 9650.11 |
| Ridge + clima | 2024-2025 | 9708.65 |

El ML elegido exclusivamente en validación fue **E06 + Ridge**, con MAE de
validación 15391.32. Su MAE retrospectivo fue 9176.04. Frente a Ridge con solo
historial, el aeropuerto redujo el MAE en 4.21 % y la economía en 1.03 %.
Calendario, todas las externas, otros atractivos y clima no mejoraron Ridge en
este periodo. ETS con historial obtuvo el menor MAE global, por lo que las
variables externas no demostraron una mejora general frente a la mejor
referencia estadística.

La selección E06 + Ridge se mantuvo al excluir los meses con cero y al usar
solo 2022-2023. En la evaluación 2024-2025 mejoró frente a Ridge histórico en
14 de 24 meses. Su ganancia media fue 403.19 visitas, con intervalo de bloques
al 95 % de -854.35 a 1698.00; `p` de Wilcoxon fue 0.643 y `p` ajustado por Holm
fue 1.000. Por ello, el 4.21 % se interpreta como diferencia descriptiva
moderada, no como superioridad estadísticamente concluyente.

La diferencia frente al resultado preliminar de Ridge + aeropuerto (8993.93)
se debe a la corrección solicitada que incorporó medidas de variabilidad
histórica y amplió el calendario. No se ajustó el código para producir métricas
artificialmente mejores.

Dos ejecuciones consecutivas con el entorno limpio generaron exactamente el
mismo hash normalizado de predicciones:

`e337bcc6d12675842f7dc0f9480575832b7b00ccb3fbe0d85d917831b6cdcfab`

El tiempo medido fue de 87.5 a 118.0 segundos, con un pico aproximado de
335.6 MiB de RAM. Puede variar según el equipo. Los 2,088 ajustes y
predicciones terminaron con estado correcto y el modelo exportado reprodujo
su predicción después de recargarse con diferencia absoluta 0.

## 11. Limitaciones y advertencias

- No se demuestra causalidad; se evalúa utilidad predictiva retrospectiva.
- El supuesto de disponibilidad `t-2` no reemplaza un estudio documental de
  fechas de publicación.
- Los ceros publicados se conservan. Hay ocho meses con total cero, incluido
  febrero de 2026.
- La precipitación de febrero de 2022 (851.11 mm) requiere cotejo con la fuente.
- Los datos aeroportuarios recientes proceden parcialmente de copias
  secundarias de reportes oficiales.
- La equivalencia administrativa histórica entre Parque Arqueológico y
  Explanada de Saqsaywaman requiere confirmación institucional.
- No se dispone de una serie completa de conflictos sociales.
- Hospedajes, boletos y turismo receptivo tienen cobertura parcial y no se
  completan con valores inventados.
- Falta una evaluación verdaderamente independiente con pronósticos emitidos
  antes de observar meses nuevos.
- La prueba real en Ubuntu queda pendiente.

## 12. Fuentes de datos

- MINCETUR y Ministerio de Cultura: visitantes y compendios turísticos.
- Compendios históricos de turismo de julio y diciembre de 2019.
- NASA POWER: variables climáticas mensuales.
- Banco Central de Reserva del Perú: tipo de cambio e inflación.
- Decreto Legislativo 713 y leyes 31381, 31530, 31788 y 31822: calendario de
  feriados.
- CORPAC/MINCETUR y copias secundarias de reportes: transporte aéreo.
- Reportes regionales de turismo para series auxiliares.

Los resultados deben interpretarse junto con las advertencias de cobertura y
calidad registradas en `outputs/01_auditoria/`.

`data/trazabilidad_fuentes.csv` identifica, para cada columna, la fuente
declarada, cobertura, uso, estado documental y acción pendiente. La tabla
distingue entre haber identificado un portal institucional y poder reconstruir
cada valor desde el archivo original. No deben darse por verificadas las filas
marcadas como parciales o pendientes.
# Experimentacion-tesis
