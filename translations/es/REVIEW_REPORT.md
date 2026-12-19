# Revisión del estado del repositorio

Fecha de revisión: **9 de diciembre de 2026**. Línea base original: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Las correcciones posteriores y las validaciones de las propuestas utilizaron las ramas identificadas individualmente que se describen a continuación; esta revisión **no es** una certificación posterior a las correcciones, limpia y única, de todos los tutoriales.

La revisión siguió `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, y `TROUBLESHOOTING.md`. El checkout disperso excluyó los archivos generados `translations/` y `translated_images/`. Las correcciones se aplican únicamente a las fuentes en inglés; las traducciones generadas del plan de estudios deben volver a sincronizarse mediante Co-op Translator. Se conservaron los autores, los agradecimientos, las licencias y los marcadores de posición de los ejercicios para estudiantes existentes.

## 1. Resumen ejecutivo

**Estado general: 5/10, provisional.** Este es un juicio de mantenimiento, no una puntuación estadística de calidad. La ejecución, la precisión técnica, los enlaces, la validación de seguridad y la automatización del mantenimiento reciben cada uno una puntuación de 1/2: se verificaron mejoras importantes, pero ninguna de esas áreas está completamente despejada. La puntuación no debe interpretarse como una aprobación de lanzamiento.

El registro inicial de ejecuciones contiene **51 notebooks: 20 aprobados, 22 fallidos y 9 bloqueados porque R no estaba disponible**. De los 42 notebooks de Python, 20 se completaron inicialmente; los ejercicios vacíos están incluidos en esos recuentos sin procesar. Las ejecuciones posteriores específicas verificaron las soluciones reparadas, la estructura restaurada de los archivos iniciales, las predicciones reales de Flask, la inferencia de ONNX, la aplicación de cuestionarios y la navegación de Docsify. Un archivo inicial vacío que se aprueba solo constituye una/comprobación básica del analizador, no la finalización de la lección.

Se abrieron nueve PR de correcciones específicas. Posteriormente, GitHub informó que las nueve se habían fusionado; esas fusiones se realizaron fuera de los comandos de fusión de esta sesión. Se revisaron las cabezas de las 25 PR abiertas preexistentes; se actualizaron dos revisiones de ejecución después de que terminaran sus prolongadas ejecuciones. Los siete problemas originales siguen abiertos, con sus resoluciones y comentarios redactados a continuación.

### Los 10 principales riesgos y decisiones pendientes

1. **Filtración en la evaluación:** los datos de clasificación se sobremuestrean antes de dividirlos en conjuntos de entrenamiento/y prueba en la fuente original. #1069 es la corrección sustantiva; su validación combinada de Python con #1070 se aprobó, pero aún requiere revisión de mantenimiento.
2. **Calificación incompleta entre lenguajes:** no se ejecutaron ni renderizaron nueve notebooks de R ni nueve fuentes Rmd/. No se puede certificar la compatibilidad de los paquetes de R ni el HTML generado por R a partir de ejecuciones de Python.
3. **API heredadas de aprendizaje por refuerzo:** #la solución de Gymnasium de 1087 se ejecuta, pero la migración sigue siendo una PR funcional existente que requiere revisión. Una ejecución estocástica promedió 190.17 de recompensa; esto no demostró que se hubiera resuelto CartPole-v1.
4. **Pendientes de seguridad sin resolver:** la línea base contenía 26 alertas de Dependabot y 60 de análisis de código. Las auditorías locales limpias de entornos seleccionados no resuelven esas alertas ni demuestran la seguridad de todo el repositorio.
5. **HTML de R generado:** 57 alertas de análisis de código corresponden al HTML generado de R/y al contenido de proveedores externos. Vuelve a generar con una cadena de herramientas de R compatible y vuelve a analizar; no edites manualmente las bibliotecas empaquetadas/y minificadas.
6. **Requisitos previos de datos externos:** las soluciones de reseñas de hoteles requieren el conjunto de datos de Kaggle, que se obtiene por separado, y los archivos derivados. No se omitió ningún requisito previo de autenticación, licencia ni descarga de conjuntos de datos.
7. **Semántica de ARIMA:** horaria/se reparó la compatibilidad del tensor, pero las correcciones de los ejes del horizonte en el README/en #1072 siguen siendo una decisión de revisión independiente. No fusiones la tabla de objetivos adicionales en #1065.
8. **Deuda de enlaces restante:** 29 destinos externos únicos devolvieron inicialmente 404/410, y no se pudieron verificar 32. Se reemplazaron once endpoints retirados de cuestionarios de R, pero no se volvió a ejecutar el barrido completo de enlaces en una única revisión final combinada.
9. **Compuertas automatizadas incompletas:** los flujos de compilación actuales no califican todas las soluciones de Python/y R, los requisitos previos de conjuntos de datos ni los enlaces en cada PR. La fusión automática del repositorio está deshabilitada; no se eludió.
10. **La procedencia de las versiones aún usa artefactos de plantilla:** se reparó la conexión de salida de SLSA, pero el flujo de trabajo sigue creando artefactos de marcador de posición. Un responsable del mantenimiento debe seleccionar los elementos reales de la versión o retirar la plantilla que no se utiliza.

### Entorno y cobertura

| Área | Resultado medido |
|---|---|
| Python | Entorno aislado de Python 3.11.14; ejecución de fuentes en copias desechables |
| Pila principal probada | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Otros entornos de ejecución probados | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / contenedor | `Rscript` no disponible; el motor Linux de Docker no está disponible. No se afirma que se haya compilado R 4.x ni el devcontainer |
| Integridad de los cuestionarios | 52 IDs de cuestionarios en inglés, 156 preguntas, exactamente una clave de respuestas por pregunta |
| Inventario de enlaces | 1,409 apariciones de enlaces extraídas; 570 URL externas únicas: 509 correctas, 29 con HTTP 404/410, 32 bloqueadas/sin verificar; cuatro destinos internos realmente ausentes |
| Docsify | Se renderizó la versión 4.13.1; la barra lateral raíz tenía 19 enlaces; la navegación de la lección de herramientas de regresión se renderizó con 15 enlaces en la barra lateral y los IDs de cuestionarios 9/10 |
| Revisión del contenido | Revisión técnica específica de fallos, API, orden de evaluación, semántica de pronósticos y cuestionarios; no es una verificación independiente exhaustiva de cada afirmación en prosa, gráfico o atribución de autoría |

Dependencias/el inventario de importaciones incluye los auxiliares de Python y las celdas de notebooks, el manifiesto de requisitos de Python y ambos manifiestos de npm/archivos de bloqueo y declaraciones de bibliotecas de R. Los recuentos y las API obsoletas que se indican a continuación son más fiables que suponer que todas las dependencias declaradas están fijadas o probadas de forma independiente.

## 2. Resultados por lección

La tabla distingue entre una solución ejecutada y un archivo inicial que contiene ejercicios. **R bloqueado** significa que no se calificó ni el notebook de R ni el Rmd correspondiente. **N/A** significa que no hay ningún notebook correspondiente en esa lección, no que su prosa se haya certificado de forma independiente.

La columna de enlaces rotos cuenta los destinos externos únicos que devolvieron 404/410 en la instantánea original dentro del árbol de esa lección. El cero no excluye solicitudes bloqueadas, contenido con errores 404 suaves, enlaces genéricos a la página principal de cuestionarios ni destinos internos ausentes. Se repararon los 26 pares de cuestionario y README de las lecciones evaluadas en inglés y se contrastaron con los títulos activos en #1097.

| Lección | Ejecuciones (Py/R) | Problemas de precisión / límites | API obsoletas | Enlaces rotos, línea base | Acción |
|---|---|---|---|---:|---|
| 1. Introducción al aprendizaje automático | N/A / N/A | Tres conceptos del cuestionario requerían una redacción más precisa; no se afirma que todo el aprendizaje automático simule un cerebro | Ninguno identificado en la revisión específica de la prosa | 0 | #1104 cambia cuatro cadenas de cuestionario en inglés |
| 2. Historia del aprendizaje automático | N/A / N/A | No se identificaron defectos técnicos específicos; las afirmaciones históricas no se volvieron a documentar exhaustivamente | N/A | 0 | Enlaces del cuestionario reparados; mantener el seguimiento de la revisión del contenido |
| 3. Imparcialidad | N/A / N/A | Los reemplazos de recursos sobre IA responsable se resolvieron de forma independiente | Destinos de recursos retirados | 0 | #1046 revisado; política del repositorio rechazó la fusión automática |
| 4. Técnicas de aprendizaje automático | N/A / N/A | No se identificó ningún defecto específico; no constituye una certificación completa de precisión | N/A | 0 | Enlaces del cuestionario reparados |
| 5. Herramientas de regresión | La solución se aprobó; también se aprobó la comprobación básica del archivo inicial restaurado / R bloqueado | El archivo inicial vacío debe seguir siendo un ejercicio, no una solución copiada | Ninguno que impida la solución de Python | 1 | #1096 fusionado; aún se requiere validación de R |
| 6. Datos de regresión | Archivo inicial de Python/solución aprobada / R bloqueado | No se identificaron nuevos defectos de ejecución | No se encontraron API de Python que impidan la ejecución | 0 | Mantener la distinción entre la salida de la solución y el ejercicio para principiantes |
| 7. Regresión / polinómica | Python aprobado / R bloqueado | El reemplazo propuesto en #1057 apunta a una sección sobre transformación logarítmica | Enlace a un recurso, no a una API de modelo | 3 | Se publicó una sugerencia de ancla para polinomios en línea; #1048 abarca varios enlaces de R/imágenes |
| 8. Regresión logística | Python aprobado / R bloqueado | No se identificaron nuevos defectos de ejecución | El destino eliminado de la documentación de pandas requiere un reemplazo que corresponda correctamente | 1 | Preservar la semántica del modelo; completar la calificación de R/y de los enlaces |
| 9. Aplicación web de ovnis | Solución aprobada; comprobación básica del archivo inicial aprobada / N/A | Predicciones reales/las pruebas del orden de características se aprobaron tras las correcciones de validación/de configuración; no se afirma nada sobre la precisión | Siguen apareciendo advertencias en el notebook de entrenamiento sin cambios | 0 | #1096 y #1100 fusionados |
| 10. Introducción a la clasificación | Solución aprobada; también se volvió a ejecutar con las correcciones propuestas / R bloqueado | SMOTE debe aplicarse después de dividir los datos originales; se debe volver a generar el CSV balanceado antiguo | Corrección del orden de evaluación, no solo de sintaxis | 2 | #1096 revisado; se aprobaron cuatro ejecuciones combinadas de soluciones de Python |
| 11. Primeros clasificadores | La línea base falló; la solución propuesta se aprobó / R bloqueado | Preservar la intención explícita de OvR y eliminar el argumento obsoleto | Eliminado `multi_class` | 3 | #1070 + #la ejecución combinada de 1069 se aprobó; no es una CI independiente de la cabeza de la PR |
| 12. Más clasificadores | La solución se aprobó; la nueva ejecución de la propuesta también se aprobó / R bloqueado | Hereda el problema del orden de evaluación/de los datos de clasificación | No se identificó ninguna otra API que impida la ejecución | 2 | #1069; aún se deben calificar R y los enlaces de las fuentes |
| 13. Clasificación aplicada | La solución se aprobó; se aprobaron la inferencia nativa de ONNX y la del navegador / N/A | La misma preocupación por la filtración de datos; la comprobación básica de inferencia no valida la precisión | El entorno de ejecución CDN del navegador existente también cargó el modelo | 0 | #1096 revisado; el vector de salsa de soja produjo resultados `japanese` en ambos entornos de ejecución |
| 14. Visualización de agrupamientos | La línea base falló; la solución completa reparada se aprobó / R bloqueado | Limitar la correlación a características numéricas | `corr` tipos mixtos; seaborn `FacetGrid(size=...)` | 3 | #1098 fusionado; invariantes numéricos/del gráfico aprobados |
| 15. K-means | La línea base falló; la solución completa reparada se aprobó / R bloqueado | El notebook de prueba clasifica incorrectamente una variable objetivo continua; no se rediseñó deliberadamente | Seaborn posicional `lineplot`; celda de prosa marcada como Python | 2 | #1098 fusionado; comprobaciones del codo/y de los agrupamientos aprobadas; el notebook de prueba requiere una decisión de modelado |
| 16. Introducción al PLN | N/A / N/A | Se deben instalar los recursos de NLTK además de los paquetes de Python | Corpus/requisitos previos de recursos | 0 | No considerar la instalación de paquetes como si instalara el corpus |
| 17. Tareas de PLN | N/A / N/A | No se afirma haber ejecutado los ejemplos que solo contienen prosa | Destino de corpus externo retirado/de recursos | 1 | Seleccionar un reemplazo para el recurso |
| 18. Traducción / de sentimientos | A la línea base le faltaba texto local; posteriormente se aprobaron las seis celdas de la solución con los requisitos previos / N/A | Libro de dominio público + `punkt_tab` necesario; el servicio de traducción de reemplazo aplicó limitación de frecuencia | Eliminado `TextBlob.translate()` en la prosa | 0 | #1071/#1062 revisado; la aprobación de la dependencia sigue sin resolverse en privado |
| 19. Reseñas de hoteles 1 | Comprobación básica del archivo inicial aprobada; la solución quedó bloqueada por un requisito previo / N/A | Se requiere el conjunto de datos de Kaggle; la solución completa no se calificó | No se llegó a ninguna conclusión sobre la API aparte del bloqueo por datos | 0 | #1096 fusionado; obtener un conjunto de datos permitido y volver a ejecutar |
| 20. Reseñas de hoteles 2 | Comprobación básica del archivo inicial aprobada; tres soluciones bloqueadas por requisitos previos / N/A | Fuente/se requieren datos filtrados de hoteles; la precisión de la salida no se verificó | No se llegó a ninguna conclusión sobre la API aparte del bloqueo por datos | 0 | #1096 fusionado; ejecutar todas las etapas después de preparar los datos de forma permitida |
| 21. Introducción a las series temporales | La línea base falló; la solución completa reparada se aprobó en 46.25 s / N/A | Se verificó la conservación exacta de las 26,304 filas de entrada | Frecuencia horaria en mayúsculas | 0 | #1101 fusionado; se incluyeron todas las copias auxiliares |
| 22. ARIMA | La línea base falló; la solución completa de compatibilidad se aprobó en 581.67 s / N/A | Horizonte/de prosa/el problema de los ejes sigue siendo independiente; el MAPE informado depende de la ejecución | `H` frecuencia, eliminada `as_matrix` | 0 | #1101 fusionado; #1072 revisado, #1065 solicita cambios |
| 23. SVR | La línea base falló; la solución se aprobó en 45.81 s / N/A | El notebook de trabajo se detiene deliberadamente en `x_train, y_train = None`; no es un defecto de una solución completa | Eliminado `as_matrix`, valores horarios predeterminados | 0 | #1101 fusionado; persiste la advertencia sobre los nombres de características |
| 24. Aprendizaje Q | La línea base falló; ambas soluciones propuestas se aprobaron / N/A | Principal: 78.5 s; tarea: 156.9 s; los tiempos y resultados estocásticos no son garantías deterministas | Eliminado `np.float`; sangría del README | 0 | #1088 revisado con evidencia de la ejecución completa final |
| 25. Gym | La línea base falló; la solución completa propuesta se aprobó en 1,207.9 s / N/A | 100,000 episodios de entrenamiento; recompensa media de evaluación de 190.17/100 episodios, no es una afirmación de que se haya resuelto la tarea | De Gym a Gymnasium; API de/step/render | 1 | #1087 revisado; consolidar #1082; interfaz de escritorio sin verificar |
| 26. Aplicaciones del mundo real | N/A / N/A | No se identificaron defectos técnicos específicos | Despliegue retirado/recursos de segmentación | 2 | Enlaces del cuestionario reparados; aún falta seleccionar recursos |
| Posdata adicional de depuración | N/A / N/A | No hay ningún par de cuestionario definido en inglés; no inventar ni reutilizar IDs de evaluación no relacionados | N/A | 0 | El responsable del plan de estudios debe decidir si será una lección evaluada o una posdata no evaluada |
| Suplemento: fundamentos de PyTorch | El cuaderno completo se ejecutó correctamente en 18,6 s / N/A | La ejecución no es una certificación pedagógica completa del/contenido | No hay API bloqueantes en PyTorch probado | Consulta el inventario raíz | Mantener separado de las 26 evaluaciones clásicas de aprendizaje automático |

Los 27 archivos README de los/apéndices de lecciones incluían marcadores de/desafío/de revisión o comprobación de conocimientos. Esta verificación estructural no demuestra la calidad ni la exhaustividad de cada ejercicio. La navegación raíz enumera 25 lecciones numeradas y dos apéndices, mientras que el repositorio describe 26 lecciones evaluadas; aclarar esa presentación sin cambiar los créditos de autor ni inventar evaluaciones.

### Comprobaciones de la aplicación

La reparación de Flask cuenta con diez pruebas específicas que ejercitan un modelo entrenado a partir del cuaderno de solución real en un árbol de datos temporal. Incluyen valores válidos/reordenados/decimales, cardinalidad exacta, valores/faltantes/duplicados/no numéricos/no finitos/y fuera de rango, límites inclusivos, ubicación del modelo desde un directorio de trabajo externo, indicaciones cuando falta el modelo e inicio directo sin modo de depuración. El archivo pickle antiguo y registrado no se reemplazó ni se presentó como un modelo portátil.

El modelo ONNX de clasificación aplicado se cargó en ONNX Runtime 1.32.0 y devolvió `thai` para una prueba rápida con una entrada de vector cero float32 de forma `(1, 380)`. La aplicación real en el navegador también cargó su entorno de ejecución CDN/modelo: al seleccionar salsa de soja se obtuvo `japanese`, coincidiendo con la inferencia nativa con la característica 327 activada. La selección vacía produjo el mensaje de validación esperado, sin errores de inferencia capturados. Se trata de comprobaciones rápidas de carga,/entrada/salida e interfaz de usuario, no de validaciones de precisión ni de todas las combinaciones de entrada.

## 3. Triaje de incidencias

Se recuperaron las siete incidencias abiertas con `gh issue list --state open --limit 500` y campos estructurados. Las siete son válidas con respecto a la base original pertinente; ninguna se cerró silenciosamente por considerarse obsoleta ni se marcó como corregida solo porque haya una PR candidata.

Los siguientes comentarios son borradores, no comentarios publicados en las incidencias. Las etiquetas son recomendaciones, no afirmaciones de que se hayan aplicado. No se debe incluir información sobre vulnerabilidades en estos comentarios públicos de incidencias.

| # | Título | Categoría | Estado de reproducción / del problema | Acción recomendada |
|---|---|---|---|---|
| #1084 | El enlace al conjunto de datos de la tarea está roto (Licencia poética / Emily Dickinson) | Enlace roto / requisito de datos | Válido; el endpoint de reemplazo de PoetryDB devolvió 446 registros de poemas y la prueba rápida de sentimiento local se completó correctamente | Enlace #1085; revisión del mantenedor y cierre después de la fusión/confirmada |
| #1081 | 8-Refuerzo/2-Gym desactualizado | Error / dependencia | Fallo válido de la API heredada; la candidata #1087 se ejecuta por completo | Consolidar #1087/#1082; no fusionar automáticamente la migración |
| #1063 | 7-Series temporales/2-Errores de ARIMA | Contenido / corrección del pronóstico | Horizonte válido/problema del gráfico, independiente de la compatibilidad reparada con pandas | Revisar #1072; preferir en lugar de #1065; mantener abierto hasta verificar la corrección semántica |
| #1061 | no se encuentra la función translate en textblob | Error / API eliminada | Válido con la versión actual de TextBlob; la sustitución propuesta sufrió limitación de solicitudes | Consolidar #1071/#1062; la decisión sobre la dependencia sigue siendo privada |
| #1059 | multi_class usado en el tutorial, obsoleto en sklearn 1.5 | Error / API eliminada | La solución actual falló; la candidata explícita OvR se ejecutó correctamente | Revisar #1070 con #1069; preferir en lugar de #1060 |
| #1056 | El enlace del ejemplo de regresión polinómica está desactualizado | Enlace roto | Válido; la nueva página propuesta resuelve el problema, pero su subsección es incorrecta | Aplicar la sugerencia integrada en línea en #1057; tarea de documentación pequeña y adecuada, con una PR activa |
| #1055 | SMOTE antes de train_test_split contamina la evaluación | Contenido / corrección de la evaluación | Válido; las muestras sintéticas no deben formar parte de la distribución de prueba | Revisar #1069, regenerar los datos y revisar las métricas; no es un cambio de modelado adecuado para una buena primera incidencia |

**Borrador para #1084:** «Gracias por informar de esto. El enlace al corpus de la tarea necesita reemplazarse. Revisé el endpoint de PoetryDB propuesto en #1085: el JSON expone títulos y versos de poemas, y el archivo guardado/del ejemplo de sentimiento de TextBlob se ejecuta. Por favor, revisa ese reemplazo específico; esta incidencia debe permanecer abierta hasta que la actualización de la tarea se fusione y se confirme».

**Borrador para #1081:** «Confirmado con las dependencias actuales. La solución completa de #1087 ahora se ejecuta con Gymnasium, incluidos sus 100 000 episodios de entrenamiento y la salida GIF en un entorno sin interfaz gráfica. Esto valida la ejecución, no la puntuación de una tarea resuelta ni la representación en escritorio. Por favor, consolida los cambios superpuestos de #1082 y cierra esta incidencia solo después de que la migración se revise y se fusione».

**Borrador para #1063:** «Confirmado. Las reparaciones de compatibilidad de #1101 no resuelven por sí solas la semántica del objetivo del pronóstico y de los gráficos del README. #1072 aborda esas cuestiones; #1065, en cambio, añade un objetivo adicional para un horizonte de tres pasos. Por favor, verifica los horizontes 1 y 3 y mantén coherentes el README y la solución antes de cerrar esta incidencia».

**Borrador para #1061:** «Confirmado: TextBlob actual ya no expone translate(). #1071 ofrece una dependencia de traducción independiente, mientras que #1062 deja la llamada antigua sin posibilidad de ejecución. La solicitud al servicio de reemplazo en vivo sufrió limitación de solicitudes durante la revisión, así que no se informa como totalmente calificada. Por favor, acuerda un enfoque compatible para el servicio opcional antes de cerrar esta incidencia».

**Borrador para #1059:** «Confirmado en el entorno actual de scikit-learn. Con #1070 y la corrección independiente del orden de evaluación de #1069 aplicados juntos, las cuatro soluciones de clasificación de Python se ejecutan. Esto es evidencia de la combinación de parches, no de CI independiente en la punta de cada PR. Por favor, revisa el cambio explícito a OneVsRestClassifier en lugar de conservar la llamada principal obsoleta».

**Borrador para #1056:** «Confirmado. La página de reemplazo propuesta en #1057 existe, pero su fragmento lleva a la transformación logarítmica en vez de a los ejemplos polinómicos. Una sugerencia integrada en línea apunta ahora a la sección vigente de ejemplos de regresión polinómica. Por favor, aplica esa corrección específica y permite que las traducciones generadas se vuelvan a sincronizar desde el inglés».

**Borrador para #1055:** «Confirmado. Dividir los datos después del remuestreo compromete la distribución de evaluación. #1069 traslada el remuestreo a los datos de entrenamiento; los cuatro cuadernos de soluciones de Python se ejecutan con ese cambio y con #1070. Por favor, vuelve a generar el CSV limpio original no balanceado en lugar de reutilizar un artefacto previamente balanceado y revisa las métricas retenidas antes de cerrar esta incidencia».

## 4. Revisión de solicitudes de incorporación de cambios

El inventario original utilizaba `gh pr list --state open --limit 200`. Se revisaron las 25 PR existentes en cuanto a alcance, revisión de la rama, comprobaciones, CLA, conflictos,/estado de fusión, traducciones generadas y antigüedad. Las revisiones se publicaron solo después de confirmar que la PR seguía abierta en la punta inspeccionada; el ancla incorrecta de polinomios recibió una sugerencia en línea real de GitHub.

La columna de CI de abajo contiene las comprobaciones que GitHub notificó en la captura. Una comprobación CLA o CodeQL aprobada no equivale a ejecutar un cuaderno. Los metadatos de fusión originales indicaban que se podía fusionar, pero estaba bloqueada porque/requería revisión; algunas respuestas posteriores de la lista devolvieron `UNKNOWN`, lo que no demuestra que haya desaparecido un conflicto o un bloqueo de revisión.

La antigüedad y la inactividad son diferencias de días naturales UTC hasta el 9 de diciembre de 2026, calculadas con las horas de creación/y actualización capturadas antes de publicar estas revisiones. No son mediciones de horas transcurridas ni un motivo para cerrar automáticamente una corrección que, por lo demás, sea válida.

<!-- PR_TABLE -->

| # | Título | Antigüedad / días inactivos | Captura de CI | Riesgo | Decisión / revisión real |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Corregir np.float eliminado y error de sangría en 1-QLearning | 8 / 8 | licencia/cla: SUCCESS | Cambio funcional de la lección | La candidata completa se ejecutó correctamente; revisión humana; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrar la lección 2-Gym de Gym heredado a Gymnasium | 8 / 8 | licencia/cla: SUCCESS | Migración funcional; aprendizaje no determinista | La candidata completa se ejecutó correctamente; consolidar #1082; revisión humana; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Corregir la carga de datos horarios en pandas 3 | 8 / 8 | licencia/cla: SUCCESS | Cobertura de compatibilidad parcial | Se recomienda cerrar; sustituida por la fusionada #1101; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Restaurar un corpus de poemas descargable para la tarea de análisis de sentimiento de NLP | 13 / 13 | licencia/cla: SUCCESS | Cambio pequeño de documentación de recursos de datos | Endpoint/sentimiento local comprobado; decisión del mantenedor; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Actualizar el código del README de agrupamiento | 19 / 19 | licencia/cla: SUCCESS | Alcance mixto del flujo de trabajo; cuaderno no válido | Cambios solicitados; dividir/eliminar los cambios sustituidos; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrar los ejemplos de Gym a Gymnasium | 31 / 18 | licencia/cla: QUEUED | Migración funcional superpuesta | Consolidar con #1087; la rama distinta no se ejecutó; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | mantenimiento(i18n): sincronizar traducciones con los cambios más recientes de la fuente | 33 / 32 | Analizar (acciones): SUCCESS; Analizar (javascript-typescript): SUCCESS; Analizar (python): SUCCESS; licencia/cla: QUEUED; CodeQL: SUCCESS | Traducciones generadas; fuera del alcance de edición | Revisión del mantenedor de traducciones; no fusionar automáticamente; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Corregir los objetivos de pronóstico ARIMA y los ejes de los gráficos | 33 / 0 | Analizar (acciones): SUCCESS; Analizar (javascript-typescript): SUCCESS; Analizar (python): SUCCESS; CodeQL: SUCCESS; licencia/cla: SUCCESS | Corrección del pronóstico | Horizonte sugerido/validación de gráficos; revisión humana; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Reemplazar la API de traducción eliminada de TextBlob | 33 / 0 | Analizar (acciones): SUCCESS; Analizar (javascript-typescript): SUCCESS; Analizar (python): SUCCESS; CodeQL: SUCCESS; licencia/cla: SUCCESS | Nuevo servicio/dependencia; límite de solicitudes en tiempo de ejecución | Cambios sugeridos; pendiente de decisión privada sobre la dependencia; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Reemplazar el parámetro obsoleto de LogisticRegression multi_class parámetro | 33 / 0 | Analizar (acciones): SUCCESS; Analizar (javascript-typescript): SUCCESS; Analizar (python): SUCCESS; CodeQL: SUCCESS; licencia/cla: SUCCESS | API eliminada; conservar la semántica OvR | Ejecuciones combinadas de Python correctas; revisión humana; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Aplicar SMOTE solo después de dividir los datos de entrenamiento y prueba | 33 / 0 | Analizar (acciones): SUCCESS; Analizar (javascript-typescript): SUCCESS; Analizar (python): SUCCESS; CodeQL: SUCCESS; licencia/cla: SUCCESS | Fuga de información en la evaluación / métricas | Ejecuciones combinadas de Python correctas; revisión/de R humana; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Corregir la tabla de resultados y los gráficos de la lección ARIMA | 33 / 33 | licencia/cla: SUCCESS | Objetivo incorrecto para el cuarto paso | Cambios solicitados; preferir #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Corregir el ejemplo de translate de TextBlob en 3-Translation-Sentiment | 35 / 33 | licencia/cla: SUCCESS | El ejercicio sigue sin poder ejecutarse | Consolidar el enfoque compatible con #1071; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Corregir: multi_class error de parámetro obsoleto | 38 / 32 | licencia/cla: SUCCESS | Se conserva la llamada principal obsoleta | Cambios solicitados; preferir #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Corregir el enlace roto a los ejemplos de regresión polinómica (#1056) | 41 / 33 | licencia/cla: SUCCESS | Destino de subsección incorrecto | Cambios solicitados; reemplazo en línea publicado; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licencia/cla: QUEUED | Proyecto raíz no integrado y sin relación | Se recomienda cerrar o presentar una propuesta de alcance separado; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Corregir el cuaderno vacío restaurando una estructura JSON válida (#1010) | 62 / 33 | licencia/cla: QUEUED | La solución desarrollada reemplaza el ejercicio del alumno | Se recomienda cerrar; sustituida por #1096; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Corregir las rutas de imágenes y los enlaces rotos en los cuadernos de soluciones de R | 63 / 33 | licencia/cla: SUCCESS | Enlaces de documentación en fuentes de R | Se sugirió actualizar la rama; la renderización de R no está disponible; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Apuntar el enlace de STAT 501 Polynomial Regression Examples a la página actual | 72 / 33 | licencia/cla: SUCCESS | Traducciones generadas; subsección incorrecta | Cambios solicitados; consolidar la corrección en inglés; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Reemplazar el enlace retirado de Microsoft Responsible AI | 72 / 26 | licencia/cla: SUCCESS | Cambio trivial de enlace a recurso | Se rechazó la fusión automática protegida; decisión del mantenedor; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | corregir uso obsoleto de pandas as_matrix uso | 88 / 33 | licencia/cla: SUCCESS | Parcial/cambio duplicado de función auxiliar | Se recomienda cerrar; sustituida por #1101; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Añadir al README una guía de inicio rápido de GitHub Codespaces y una hoja de ruta de los itinerarios del plan de estudios | 88 / 33 | licencia/CLA: CORRECTO | Adición sustancial de configuración/a la hoja de ruta | Se sugiere dividir/aclaración de requisitos; revisión del responsable; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | corregir(la documentación): actualizar el formato del texto en el cuaderno 2-Regression tools | 90 / 33 | licencia/CLA: EN COLA | El ejemplo práctico reemplaza el contenido inicial | Se recomienda cerrar; sustituido por #1096; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Reemplazar as_matrix() por to_numpy() para matrices | 121 / 33 | licencia/CLA: CORRECTO | Cambio duplicado del helper central | Se recomienda cerrar; sustituido por #1101; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Reemplazar as_matrix() por to_numpy() por compatibilidad | 121 / 33 | licencia/CLA: CORRECTO | Solo un helper local | Se recomienda cerrar; sustituido por #1101; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Acciones de fusión

El único intento de fusión se hizo con cautela `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, tras comprobar su alcance limitado y los destinos de reemplazo. GitHub lo rechazó porque la fusión automática no está habilitada para este repositorio. No se realizó después ninguna fusión inmediata, uso de otra API de fusión, inserción forzada ni elusión de las protecciones.

Esta sesión no fusionó automáticamente ninguna migración de versión principal, cambio de flujo de trabajo, PR de traducción generada ni cambio sustancial de modelado. Más tarde, GitHub informó de la fusión de los PR de corrección recién abiertos; sus estados actuales se indican abajo, sin atribuir esas acciones externas de fusión a esta revisión.

## 5. Hallazgos y limitaciones de seguridad

Los registros confidenciales del escáner y la investigación sobre aplicabilidad se conservaron en artefactos privados de la sesión. No se publicaron detalles de vulnerabilidades en incidencias públicas. El borrador privado de triaje orientado a MSRC **no es** un aviso presentado ni afirma que los hallazgos del escáner se hayan validado como vulnerabilidades explotables.

La línea de base tenía **26 alertas abiertas de Dependabot** (3 críticas, 8 altas, 13 medias y 2 bajas), **60 alertas abiertas de análisis de código** (43 altas y 17 medias), y la respuesta de la API capturada no contenía registros de alertas de análisis de secretos. Las cifras de distintos escáneres se solapan y no deben sumarse para obtener el número de vulnerabilidades explotables distintas. Una respuesta vacía del análisis de secretos no demuestra que no haya secretos en el historial.

| Gravedad | Área | Hallazgo / estado de la evidencia | Corrección o siguiente acción | PR |
|---|---|---|---|---|
| CRÍTICA / ALTA / MEDIA / BAJA, asignada por el escáner | Alertas de dependencias | 26 alertas en la línea de base; no se ha establecido la afectación de todo el repositorio ni su resolución | Volver a analizar los grafos fusionados; hacer un triaje privado de las alertas restantes específicas de los manifiestos | #1102 reemplaza el grafo del cuestionario, no todas las dependencias del repositorio |
| ALTA / MEDIA, asignada por el escáner | Análisis de código | 60 alertas en la línea de base; 57 corresponden a contenido HTML de R generado/contenido de proveedores | Volver a generar con una cadena de herramientas de R compatible y ejecutar de nuevo el análisis; evaluar en privado los registros restantes de primera parte | No se descartan alertas de forma general ni se parchean manualmente bibliotecas minificadas |
| Hallazgo de auditoría de dependencias, no afirmación de explotación | Grafo npm del cuestionario | Auditoría original: 41 hallazgos; grafo nuevo con archivo de bloqueo: cero notificados | La instalación limpia, la compilación, el lint, las pruebas específicas y la revisión completa en navegador se completaron correctamente | #1102 |
| REFUERZO DE SEGURIDAD BAJO | Ámbitos de permisos de los tokens del flujo de trabajo existente | Bloqueo/La compilación SLSA carecía de ámbitos mínimos explícitos | La tarea de bloqueo de incidencias se limitó a escrituras en incidencias; los permisos predeterminados de compilación se hicieron de solo lectura; se conservaron los ámbitos de procedencia existentes | #1103 |
| CORRECCIÓN DE BAJA PRIORIDAD / integridad | Salida del flujo de trabajo de procedencia | El paso de hash emitió una clave distinta de la que consumía la salida de la tarea | Conectar la clave `digests` emitida y verificar los hashes reales de los archivos | #1103; aún hace falta decidir sobre los sujetos reales de la versión |
| Refuerzo de seguridad; no se ha establecido ninguna explotación remota | Tutorial local de Flask | El comportamiento de la entrada/configuración/y depuración era frágil; solo se observó la carga local de modelos de confianza | Funciones con/rango finito y comprobado, errores explícitos, ruta determinista al modelo e inicio sin modo de depuración | #1100 |
| Aplicabilidad no confirmada | Dependencia opcional solo para validación | El rango abierto de un aviso histórico generó una alerta adicional; no se estableció que las versiones posteriores fueran maliciosas | Se eliminó la adición sin suprimir el aviso; la auditoría restaurada del entorno informa cero; se conservó el seguimiento privado | Esta revisión no añadió ninguna dependencia nueva a partir de ese experimento |
| Sin verificar | Herramientas PDF de nivel raíz | La auditoría npm de nivel raíz falló con «must provide string spec» tanto mediante los intentos con el registro configurado como con los directos | Reparar/y reproducir por separado la auditoría del grafo de herramientas/; no es un resultado limpio | Seguimiento por parte del mantenedor |

Los cinco flujos de trabajo actuales inspeccionados ya usaban referencias a acciones fijadas por hash SHA del commit. En la revisión acotada del código fuente no se confirmó ningún `pull_request_target` uso ni interpolación directa en comandos de shell de expresiones de eventos no confiables. Esto no constituye una garantía exhaustiva para futuros cambios en los flujos de trabajo ni para el código interno de acciones de terceros.

Los informes finales del entorno aislado `pip-audit` indican cero vulnerabilidades conocidas **tras eliminar la dependencia opcional usada solo para validación**. Esto no demuestra que la ejecución anterior fuera segura, no establece la procedencia de los artefactos, no audita todas las instalaciones posibles del alumnado ni sustituye el triaje de alertas de GitHub. Antes de continuar trabajando con dependencias no confiables, hay que volver a crear entornos de validación desechables.

### Formato del resumen de revisión de seguridad

La observación de refuerzo confirmada a continuación es de gravedad baja; no se trata de una vulnerabilidad explotable recién demostrada. Los registros detectados únicamente por escáneres se mantienen separados de esta observación a nivel de código fuente.

| # | Gravedad | Archivo | Líneas | Vulnerabilidad | Confianza |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ BAJA | `.github/workflows/lock.yml` | 10-11, ámbito corregido | Faltaba especificar explícitamente el ámbito mínimo del token; corregido | 10/10 para la observación de configuración |

El mantenedor seleccionó «Corregir todos los problemas» durante la revisión. Se implementaron las correcciones acotadas anteriores; la aplicabilidad pendiente de los escáneres, la regeneración de R y la cualificación del entorno siguen explícitamente abiertas, en lugar de presentarse como vulnerabilidades corregidas.

## 6. PR de corrección abiertos

Cada corrección utiliza una rama independiente/del tema y conserva la plantilla completa de PR de traducción del repositorio con contexto N/A. El código fuente en inglés del cuestionario bajo `quiz-app/src/assets/translations/en.json` no es una traducción generada de nivel raíz. No se editaron los archivos de código fuente de cuestionarios en otros idiomas.

Los estados que se indican a continuación son instantáneas actuales, no promesas sobre el estado futuro. Cada cuerpo del PR contiene toda la evidencia y las limitaciones pendientes; el informe debe actualizarse, en lugar de tratar implícitamente todos los cambios posteriores del repositorio como parte de esta revisión.

<!-- FIX_PR_TABLE -->

| PR | Tema | Estado actual | Validación |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Restaurar cuatro cuadernos iniciales vacíos válidos | FUSIONADO | Cuatro pruebas de humo de nbformat/enlace/nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Añadir enlaces a 26 pares de cuestionarios en inglés del README | FUSIONADO | 52 títulos actuales/IDs; lista permitida exacta de solo contenido |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Compatibilidad de pandas/y seaborn en la agrupación | FUSIONADO | Dos soluciones completas y un gráfico/invariantes de agrupación |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Reparar enlaces antiguos a cuestionarios en las fuentes R en inglés | FUSIONADO | 14 archivos / 22 sustituciones; 11 títulos de destino actuales |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Entradas de predicción de Flask y configuración local | FUSIONADO | 10 pruebas de regresión con el modelo real |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Helper de series temporales/compatibilidad del cargador | FUSIONADO | Cinco helpers, tres pruebas específicas y tres soluciones completas |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Alinear el entorno de ejecución de Vue/del cuestionario/con la compilación | FUSIONADO | Instalación limpia, auditoría, pruebas/lint/compilación y revisión completa del DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Ámbitos de permisos del flujo de trabajo y salida de procedencia | FUSIONADO | Canalización Bash real para los hashes e invariantes de YAML/de fijación |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Corrección de los cuestionarios introductorios en inglés | FUSIONADO | Solo cuatro cadenas; integridad del cuestionario/lint/compilación |

Comprobaciones de resultados clave:

- Los cuatro archivos iniciales de cero bytes se convirtieron en cuadernos vacíos válidos de formato 4. Los cuatro superaron las pruebas de humo de nbformat y nbconvert; no se copiaron en los ejercicios soluciones completas ni conjuntos de datos externos.
- Los 52 endpoints de cuestionarios en inglés del README evaluados devolvieron HTTP 200 **y el H1 esperado del cuestionario**, en lugar de limitarse a una respuesta alternativa de la SPA. El seguimiento de las fuentes R corrigió 22 sustituciones en 14 archivos y comprobó los 11 títulos de endpoint distintos; no se afirmó haber ejecutado R.
- Ambas soluciones de agrupación se ejecutaron tras corregir la correlación numérica, seaborn moderno y los tipos de celda. Se comprobaron diez valores del método del codo no crecientes y la asignación completa a tres clústeres.
- Los cinco helpers cargadores de series temporales/conservaron los valores horarios exactos y los invariantes de los tensores, incluidos varios horizontes. Las tres soluciones completas se ejecutaron correctamente; las limitaciones de los filtros existentes para los avisos de/nombres de características y/covarianza están documentadas en #1101.
- La revisión final del DOM de producción de cuestionarios completó los 52 cuestionarios en inglés, 156 clics en respuestas correctas, 52 comprobaciones de comentarios ante respuestas incorrectas, un cuestionario en cada uno de los siete idiomas, restablecimientos de rutas, inicialización directa del idioma francés, alternativa del idioma mediante claves heredadas y representación de rutas desconocidas. La implementación en un subdirectorio también mostró contenido en francés con la base correcta del enrutador/para los recursos.
- La corrección posterior de cuatro cadenas de los cuestionarios superó las pruebas de integridad, el lint y la compilación. No debe darse a entender que la revisión de navegador de los 52 cuestionarios se ejecutó después de esos cambios de redacción posteriores.

## 7. Decisiones y seguimiento del mantenedor humano

Esta revisión no cerró incidencias de forma implícita, no eliminó ramas de otros colaboradores ni alteró la autoría/o las licencias, ni editó manualmente traducciones generadas. Los elementos pendientes son limitaciones reales de validación/y responsabilidad, no afirmaciones de que un requisito previo ausente sea necesariamente un defecto del código.

La siguiente cualificación debe realizarse sobre una única revisión combinada después de que se integren las correcciones revisadas. No se debe calcular un nuevo total completamente satisfactorio sumando ejecuciones de ramas, entornos, conjuntos de datos y políticas de ejecución diferentes.

| Decisión / tarea | Resultado requerido |
|---|---|
| Modelado de clasificación | Revisar #1069/#1070 en conjunto, regenerar el CSV fuente desequilibrado, volver a ejecutar Python y R, y evaluar las métricas de validación |
| Semántica de ARIMA | Revisar #1072 después de #1101; probar horizontes 1/y 3 y los gráficos; cerrar la alternativa incorrecta de objetivo adicional solo tras llegar a un acuerdo |
| Migración del aprendizaje por refuerzo | Consolidar #1087/#1082, inspeccionar la representación en escritorio y documentar el rendimiento de aprendizaje no determinista; considerar #1088 por separado |
| Ejercicio de traducción | Elegir un servicio opcional compatible/tras revisar en privado las dependencias y gestionar los límites de solicitudes; consolidar #1071/#1062 |
| Cadena de herramientas de R | Proporcionar R 4.x, paquetes de CRAN y un kernel de Jupyter para R; ejecutar nueve cuadernos de R y renderizar las nueve fuentes Rmd |
| HTML de R generado | Volver a generar y analizar de nuevo; conservar en privado la evidencia sobre aplicabilidad del escáner |
| Conjuntos de datos de hoteles | Obtener los datos conforme a sus condiciones, generar los archivos filtrados requeridos y, después, ejecutar todas las etapas de reseñas de hoteles |
| Enlaces a recursos/internos ausentes | Revisar #1048, aplicar #la corrección integrada de 1057 y seleccionar los recursos externos restantes que figuran en el apéndice |
| Estructura de las evaluaciones | Decidir si se evalúa la depuración; conciliar las 25 lecciones numeradas más los apéndices con la presentación de 26 evaluaciones; sincronizar deliberadamente el código fuente de los cuestionarios localizados |
| Versión/Herramientas PDF | Reemplazar los sujetos de marcador de posición de SLSA por artefactos reales o eliminar la plantilla sin uso; reproducir la auditoría/de la compilación PDF de nivel raíz antes de afirmar que es compatible |
| Política de fusión | Mantener la prohibición actual o habilitar explícitamente la fusión automática mediante la política habitual del repositorio; no eludirla nunca |
| Integridad del contenido | Completar una revisión independiente de gráficos/prosa/autoría/y disponibilidad de Python y R; los análisis de marcadores estructurales y la ejecución no certifican todas las explicaciones |

### CI sugerida, no implementada ni fusionada

Proponer un PR separado/para un flujo de trabajo de cualificación semanal en `pull_request` y una programación semanal, con permisos predeterminados de solo lectura, acciones fijadas por SHA, concurrencia acotada/y tiempos de espera, además de evidencia de errores cargada como artefacto. Debería ejecutar la instalación limpia del cuestionario/las pruebas/el lint/la compilación y las comprobaciones de recursos generados, las comprobaciones de enlaces, las soluciones completas de Python mediante nbconvert y los cuadernos de R/y Rmd en una tarea configurada con R 4.x.

Clasificar por separado los marcadores de posición de los archivos iniciales y las soluciones completas. Explicitar los requisitos de conjuntos de datos externos y usar datos de prueba en caché con permiso o tareas específicas habilitadas para datos; nunca simular un resultado satisfactorio omitiendo celdas de código fallidas, suprimiendo advertencias globalmente o usando silenciosamente otro conjunto de datos. Mantener las credenciales y los conjuntos de datos con acceso restringido fuera de la ejecución de PR de bifurcaciones. Este flujo de trabajo general es solo una propuesta; #1103 modifica dos flujos de trabajo existentes, no esta nueva barrera propuesta.

## Apéndice de evidencia y dependencias

La evidencia legible por máquina se conserva en artefactos privados de la sesión: el inventario de referencia, los resultados de los 51 cuadernos/los tiempos/los registros, los resultados de enlaces extraídos, los resultados finales del navegador, las ejecuciones de los PR candidatos, las comprobaciones de hashes de flujos de trabajo, las versiones de dependencias/los resultados obsoletos y los IDs de revisiones publicadas. El JSON sin procesar de alertas de seguridad, las notas privadas sobre avisos y los datos descargados del corpus **no se** incluyen en este informe.

Las secciones generadas a continuación muestran únicamente evidencia no confidencial sobre ejecución/dependencias/y enlaces. Las comprobaciones bloqueadas o fallidas se conservan deliberadamente en vez de sustituirse por un resumen que dé una falsa impresión de éxito.

<!-- GENERATED_EVIDENCE -->

### A. Inventario de dependencias y decisiones sobre versiones

Las importaciones de Python que aparecen a continuación se relacionan con sus distribuciones cuando corresponde. Los módulos de la biblioteca estándar y los locales del repositorio se separan; un inventario léxico de importaciones no puede detectar todas las dependencias cargadas dinámicamente. Las versiones instaladas describen el entorno aislado de revisión, no un archivo de bloqueo universal confirmado en el repositorio.

El [inventario de dependencias](../../REVIEW_DEPENDENCIES.json) legible por máquina/incluye las importaciones por archivo fuente (las correspondencias con paquetes de R, todas las entradas de ambos archivos de bloqueo de npm/sin credenciales de registro), los manifiestos directos, los requisitos y el entorno de validación aislado. Los valores SHA-256 de los archivos de bloqueo vinculan ese inventario con los archivos inspeccionados.

| Importación raíz | Distribución / versión instalada | Archivos fuente |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Biblioteca estándar de Python | 1 |
| `collections` | Biblioteca estándar de Python | 5 |
| `common` | módulo local del repositorio | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Biblioteca estándar de Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Biblioteca estándar de Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Biblioteca estándar de Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Biblioteca estándar de Python | 2 |
| `random` | Biblioteca estándar de Python | 8 |
| `rlboard` | módulo local del repositorio | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Biblioteca estándar de Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Biblioteca estándar de Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Biblioteca estándar de Python | 4 |
| `zipfile` | Biblioteca estándar de Python | 4 |

El único archivo de requisitos de Python versionado encontrado en el ámbito es `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, sin fijar versiones. Otras lecciones se basan en instrucciones/de importación en lugar de un archivo de bloqueo compartido completo.

**Inventario de paquetes directos de R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. No se verificaron las versiones/ni su estado de obsolescencia sin R; los paquetes transitivos instalados por estos metapaquetes no se fijan aquí de forma independiente.

| Manifiesto de npm | Dependencia directa | Rango declarado |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

Se inventariaron los archivos de bloqueo tanto de la raíz como de quiz. El manifiesto PDF de la raíz declara docsify-to-pdf 0.0.5; el registro también indicó que 0.0.5 era la versión más reciente, lo que no demuestra que su grafo transitivo ni la ejecución del PDF sean seguros. El fallo de auditoría sigue sin resolverse.

| Dependencia de quiz indicada por npm outdated | Actual | Deseada | Última en el registro |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/No se adoptaron compiler 3.6 RC ni Vue I18n 12 alpha. Router 5 y ESLint 10 son candidatos adicionales a versiones principales, no se actualizaron silenciosamente ni se presentaron como probados mediante la validación de Router 4 / con ESLint 9. Se cumplieron todos los rangos declarados existentes. El único paquete de Python instalado que se indicó como obsoleto fue mpmath 1.3.0 frente a 1.4.1; SymPy instalado requiere `mpmath>=1.1.0,<1.4`, por lo que una actualización a ciegas incumpliría esa restricción.

**Interfaces obsoletas/y eliminadas reproducidas:** sklearn `multi_class`por hora de pandas `H` y `as_matrix`de NumPy `np.float`de tipos mixtos `corr`de seaborn `FacetGrid(size=...)` y posicionales `lineplot`de TextBlob `translate`de restablecimiento de Gym heredado/de pasos/de renderizado. No se encontró ninguna `mean_squared_error(squared=...)` llamada en las fuentes de series temporales en inglés inspeccionadas, así que no se hizo ninguna sustitución especulativa.

**Dependencias de/CDN del navegador:** Docsify 4.13.1 se observó en tiempo de ejecución. El HTML de cuisine hace referencia a ONNX Runtime Web 1.9.0. La aplicación real del navegador cargó ese entorno de ejecución/del modelo, rechazó una selección vacía y devolvió japanese para soy sauce, en concordancia con la inferencia nativa de ONNX. Estas comprobaciones básicas no prueban todas las combinaciones, la precisión, la integridad de la CDN ni la compatibilidad con futuras versiones del navegador.

### B. Registro de ejecución de los cuadernos originales

Estos son los resultados de referencia originales, no los totales actualizados tras las correcciones independientes. Las duraciones son mediciones por proceso de cada cuaderno, no un tiempo total acumulado de reloj.

| Cuaderno | Resultado de referencia | Segundos |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | fallido | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | bloqueado: R no disponible | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | aprobado | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | aprobado | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | bloqueado: R no disponible | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | aprobado | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | aprobado | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | bloqueado: R no disponible | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | aprobado | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | aprobado | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | bloqueado: R no disponible | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | aprobado | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | fallido | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | aprobado | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | aprobado | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | bloqueado: R no disponible | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | aprobado | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | aprobado | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | bloqueado: R no disponible | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | fallido | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | aprobado | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | bloqueado: R no disponible | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | aprobado | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | aprobado | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | aprobado | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | aprobado | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | bloqueado: R no disponible | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | fallido | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | aprobado | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | bloqueado: R no disponible | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | fallido | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | fallido | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | fallido | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | fallido | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | fallido | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | fallido | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | fallido | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | fallido | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | fallido | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | fallido | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | aprobado | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | fallido | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | aprobado | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | fallido | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | fallido | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | fallido | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | fallido | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | fallido | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | fallido | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | fallido | 41.7 |
| `PyTorch_Fundamentals.ipynb` | aprobado | 18.6 |

También se inventariaron las nueve fuentes Rmd, pero no se generaron. Los errores sin procesar, las advertencias y las copias ejecutadas siguen siendo privados. Algunos cuadernos originales suprimen advertencias internamente, por lo que la captura de advertencias no es exhaustiva. Los avisos del bucle de eventos de Jupyter en Windows/y las advertencias no fatales de los modelos no se reclasificaron como una corrección exitosa de elementos obsoletos.

### C. Destinos externos que devuelven 404/410 en la referencia

El estado HTTP es una instantánea, no una prueba de retirada permanente. Las URL se muestran como código para que este apéndice de evidencias no presente como enlaces de aprendizaje recomendados destinos que se sabe que son incorrectos. Once destinos retirados de cuestionarios de R se reemplazaron en #1099; los destinos restantes de la referencia aún requieren curación y/revalidación.

| Estado | Destino original |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

Las cuatro referencias internas que faltaban eran las dos rutas de imágenes del cuaderno de regresión de R (`../images/slope.png`, `../images/calculation.png`) y la falta de `https://` en la URL de janitor del cuaderno de R y del Rmd. #1048 abarca estas rutas y otras relacionadas de lecciones anteriores; no se ha considerado que ya se haya fusionado.

### D. Familias de comandos reproducibles y limitaciones

Los scripts de sesión conservados registran los argumentos exactos y la preparación de copias desechables. Lo siguiente son familias de comandos; no se afirma que todas las invocaciones opcionales se hayan ejecutado correctamente.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

Los comandos del cuestionario anteriores se ejecutaron correctamente en el nuevo grafo; la prueba del recurso de producción se ejecutó dos veces. La compilación documentada `/ml-test/` con ruta base y la ruta del navegador también se ejecutaron correctamente. El antiguo arnés de proxy congelado de PR-1089 no es una prueba genérica de Vite y no se presentó como si se hubiera ejecutado correctamente con la nueva aplicación.

Clasificación de candidatos/Las ejecuciones de refuerzo utilizaron copias desechables. Se excluyeron los comandos de instalación para evitar modificar el entorno de validación compartido; las celdas mixtas de instalación/e importación conservaron sus importaciones. No se acortaron los bucles de entrenamiento. El fallo inicial de Gym por omitir la importación y el tiempo de espera agotado de Q-learning con un presupuesto breve se debieron a problemas de presupuesto del arnés que se corrigieron; los resultados finales de las ejecuciones completas se registran por separado, no se han borrado./y los resultados finales de las ejecuciones completas se registran por separado, no se han borrado.

La solución de análisis de sentimientos se ejecutó correctamente más tarde en las seis celdas, tras preparar localmente el libro de dominio público de Project Gutenberg 1342 e instalar el paquete NLTK `punkt_tab` como recurso. Ese elemento local no se incluyó en el repositorio y es distinto de una solicitud exitosa al servicio de traducción externo, que fue limitada por tasa.

La auditoría de npm en la raíz falló; la renderización de R/y las ejecuciones del kernel, la compilación del contenedor, las soluciones completas de reseñas de hoteles y una única repetición unificada de todo el contenido después de las correcciones siguen pendientes. Esas lagunas impiden afirmar que todo está en verde o que se hayan solucionado todos los problemas de seguridad.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->