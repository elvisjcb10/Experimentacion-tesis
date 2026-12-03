# Informe de cierre de la tesis

Fecha de revisión: 3 de diciembre de 2026.

## Controles completados

- Se alinearon pregunta, objetivos, metodología, resultados y conclusiones.
- Se añadió sensibilidad de la selección para la validación completa, sin meses
  con cero y para 2022-2023.
- Se añadieron intervalos de bloques, meses favorables, Wilcoxon pareado y
  ajuste de Holm para las comparaciones de variables externas.
- Se creó `experimentacion/data/trazabilidad_fuentes.csv` con una fila por
  variable, cobertura, uso, fuente declarada, estado y acción pendiente.
- Se amplió el marco teórico con literatura sobre variables externas,
  múltiples atractivos y recuperación pospandemia.
- Dos ejecuciones completas produjeron el mismo hash normalizado de
  predicciones y los mismos CSV de sensibilidad e incertidumbre.
- El PDF fue compilado con Biber/APA, revisado visualmente y no contiene tablas
  cortadas, referencias indefinidas ni errores de compilación.

## Resultado central que debe defenderse

Ridge con pasajeros del aeropuerto redujo descriptivamente el MAE en 4.21 %
frente a Ridge con historial y permaneció seleccionado en los análisis de
sensibilidad. Sin embargo, el intervalo de bloques al 95 % incluyó cero y ETS
con historial obtuvo el menor MAE global. Por ello, la tesis concluye que el
aporte externo fue moderado y dependiente de la configuración, no una mejora
general o estadísticamente concluyente.

## Confirmaciones externas todavía necesarias

Estas acciones no pueden resolverse solo con el código y no deben declararse
como verificadas sin el documento original:

1. Confirmar institucionalmente la equivalencia histórica entre los registros
   denominados Parque Arqueológico y Explanada de Saqsaywaman.
2. Cotejar los pasajeros aeroportuarios de 2020-2025 con las tablas oficiales
   originales de CORPAC/MINCETUR.
3. Cotejar la precipitación de febrero de 2022 y archivar la consulta original
   de NASA POWER con coordenadas y parámetros.
4. Registrar los códigos exactos de las series BCRP empleadas.

Mientras estas confirmaciones estén pendientes, los resultados son válidos
como evaluación del conjunto consolidado auditado, pero no deben presentarse
como un modelo operativo institucional.
