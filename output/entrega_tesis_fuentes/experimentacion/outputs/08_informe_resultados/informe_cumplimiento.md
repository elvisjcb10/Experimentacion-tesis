# Informe de cumplimiento y auditoría final

**Proyecto:** Predicción mensual de visitas a Saqsaywaman  
**Autor:** Elvis Jair Casafranca Benavides  
**Fecha de auditoría:** 19 de noviembre de 2026  
**Entorno probado:** Windows, Python 3.12.10  
**ZIP final:** `Casafranca_Benavides_Elvis_ProyectoIA.zip`  
**SHA-256 del ZIP:** `1C936DAB89CD5132A394143F0E2AF0D86B6623D538383B0D6000AFEA7AC1FB09`

## Resumen de cumplimiento

| Requisito | Estado | Evidencia |
|---|---|---|
| Python 3.12 | CUMPLE | Entorno limpio probado con Python 3.12.10. |
| Python 3.12.3 exacto | PENDIENTE DE VERIFICACIÓN | No estaba disponible la versión de parche exacta. |
| Instalación limpia desde requirements.txt | CUMPLE | Instalación completa sin errores; todos los imports correctos. |
| requirements.txt generado por pip freeze | CUMPLE | Comparación exacta con pip freeze: verdadera. |
| XGBoost solo CPU | CUMPLE | xgboost-cpu 3.1.3; device=cpu; CUDA_VISIBLE_DEVICES=-1. |
| Descarga pública desde Google Drive | CUMPLE | Descarga real de 47,890 bytes sin credenciales. |
| Validación del dataset | CUMPLE | 210×34, 2009-01 a 2026-06, SHA-256 auditado. |
| Reejecución idempotente del descargador | CUMPLE | La copia válida existente evita otra descarga. |
| Rutas relativas o dinámicas | CUMPLE | Búsqueda de rutas personales sin coincidencias. |
| Auditoría de calidad | CUMPLE | Cobertura, tipos, duplicados, negativos válidos, sumas, ceros y atípicos exportados. |
| Conservación de ceros publicados | CUMPLE | Ocho meses con cero conservados; febrero de 2026 documentado. |
| Ausencia de fuga temporal conocida | CUMPLE | Corte t-2 para predictores observacionales y etiquetas; calendario en t. |
| División temporal no aleatoria | CUMPLE | 2009-2019, validación 2020-2023, evaluación 2024-2025. |
| Validación progresiva | CUMPLE | Ventana expansiva para 48 meses. |
| Modelos requeridos | CUMPLE | Naive, ETS, SARIMA, SARIMAX, Ridge, Random Forest y XGBoost. |
| Ocho experimentos | CUMPLE | E01-E08 con catálogo de variables exportado. |
| Comparaciones equivalentes | CUMPLE | Mismo algoritmo y 24 meses pareados contra E01. |
| MAE, RMSE, WAPE y MASE | CUMPLE | Métricas y denominadores documentados y exportados. |
| Importancia predictiva | CUMPLE | Permutación, Ridge y árboles; no se presenta como causalidad. |
| Gráficos automáticos | CUMPLE | EDA, clima, correlaciones, predicciones, errores y comparaciones. |
| Modelo recargable | CUMPLE | Diferencia de predicción tras recarga: 0. |
| Organización de outputs | CUMPLE | Ocho subcarpetas por etapa. |
| Máximo cuatro hilos | CUMPLE | OpenBLAS/OpenMP detectados con un hilo efectivo. |
| GPU desactivada | CUMPLE | Configuración y modelo en CPU. |
| Memoria máxima Linux 4 GiB | PENDIENTE DE VERIFICACIÓN | RLIMIT_AS implementado antes de imports; no se ejecutó Linux. |
| Monitoreo de recursos | CUMPLE | Tiempo y pico de RAM registrados. |
| Reproducibilidad repetida | CUMPLE | Dos ejecuciones con hash normalizado idéntico. |
| Ejecución real Ubuntu 24.04 | PENDIENTE DE VERIFICACIÓN | WSL devolvió acceso denegado. |
| README acorde al comportamiento | CUMPLE | Instrucciones, resultados y limitaciones actualizados. |
| ZIP con exactamente cuatro archivos | CUMPLE | Listado comprobado en la raíz del ZIP. |

## Archivos modificados

- `1_setup_data.py`
- `2_train.py`
- `requirements.txt`
- `README.md`

Se conservó un respaldo anterior en
`backups/auditoria_inicial_2026-11-19.zip`. No se eliminaron el dataset ni
las salidas de la ejecución preliminar.

## Errores encontrados y correcciones

1. Los archivos inicialmente habían sido restaurados desde el ZIP, pero la
   versión de entrenamiento tenía salidas planas y auditoría limitada.
2. La primera auditoría corregida trató la inflación negativa como error. Se
   comprobó que los 41 negativos pertenecían solo a inflación mensual
   (deflación) y la regla se limitó a magnitudes que no admiten signo.
3. El entorno de desarrollo no coincidía con requirements.txt. Se creó un
   entorno limpio y se fijó exactamente su salida de pip freeze.
4. La creación inicial del entorno limpio falló por restricciones de
   ensurepip del entorno aislado. Se repitió con acceso autorizado y terminó.
5. La descarga inicial de Drive falló por el proxy aislado. Con acceso de red
   autorizado, la descarga pública y la validación completa terminaron.
6. La salida acentuada del descargador no era legible en la captura inicial.
   Se configuró UTF-8 explícitamente.
7. Se añadieron desviaciones móviles y festividades al diseño solicitado. Por
   ello cambió el MAE preliminar de Ridge + aeropuerto de 8993.93 a 9176.04.

## Resultados experimentales oficiales

Las cifras oficiales corresponden al entorno limpio con las versiones de
`requirements.txt`.

| Modelo / experimento | MAE 2024-2025 |
|---|---:|
| ETS / E01 historial | 7657.29 |
| Ridge / E06 aeropuerto | 9176.04 |
| Ridge / E03 economía | 9480.72 |
| Ridge / E01 historial | 9579.23 |
| Ridge / E04 calendario | 9588.16 |
| Ridge / E07 externas | 9629.53 |
| Ridge / E05 otros sitios | 9650.11 |
| Ridge / E02 clima | 9708.65 |

El ML elegido solo en validación fue E06 + Ridge (MAE de validación 15391.32).
En evaluación retrospectiva, aeropuerto mejoró Ridge en 4.21 % y economía en
1.03 % frente al historial. ETS fue mejor que todas las configuraciones ML; no
hay evidencia de una mejora general por agregar variables externas.

## Recursos y repetibilidad

- Tiempo por ejecución limpia: 87.5 a 118.0 segundos.
- Pico de RAM observado: aproximadamente 335.6 MiB.
- Hilos efectivos detectados: 1.
- Ajustes/predicciones: 2,088, todos con estado correcto.
- Hash normalizado idéntico en dos repeticiones:
  `e337bcc6d12675842f7dc0f9480575832b7b00ccb3fbe0d85d917831b6cdcfab`.
- Modelo recargado: predicción idéntica, diferencia absoluta 0.

## Limitaciones pendientes

- No se verificó Ubuntu 24.04 ni RLIMIT_AS en ejecución real.
- No se probó Python 3.12.3 exacto, sino Python 3.12.10.
- La disponibilidad t-2 es un supuesto, no una auditoría histórica de
  publicación.
- El aeropuerto reciente, la precipitación de febrero de 2022 y la
  equivalencia Parque/Explanada requieren cotejo documental.
- No existe aún una evaluación prospectiva independiente.
