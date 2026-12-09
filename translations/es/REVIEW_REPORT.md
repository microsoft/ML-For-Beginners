# Revisión del estado del repositorio

Fecha de revisión: **9 de diciembre de 2026**. Línea base original: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Las correcciones posteriores y las validaciones de las candidatas usaron las ramas identificadas individualmente que se describen a continuación; esto **no** es una certificación única y completa posterior a las correcciones de todos los tutoriales.

La revisión siguió `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md` y `TROUBLESHOOTING.md`. La extracción dispersa excluyó `translations/` y `translated_images/` generados. Las correcciones solo se aplican a las fuentes en inglés; las traducciones del currículo generadas deben volver a sincronizarse mediante Co-op Translator. Se conservaron los autores, los agradecimientos, las licencias y los marcadores de posición de los ejercicios para estudiantes existentes.

## 1. Resumen ejecutivo

**Estado general: 5/10, provisional.** Este es un juicio de mantenimiento, no una puntuación estadística de calidad. La ejecución, la precisión técnica, los enlaces, la validación de seguridad y la automatización del mantenimiento reciben cada una 1/2: se verificaron mejoras importantes, pero ninguna de esas áreas está completamente despejada. La puntuación no debe interpretarse como una aprobación para el lanzamiento.

El registro inicial de ejecución contiene **51 notebooks: 20 aprobados, 22 fallidos y 9 bloqueados porque R no estaba disponible**. De los 42 notebooks de Python, 20 se completaron inicialmente; los ejercicios vacíos están incluidos en esos recuentos sin procesar. Las ejecuciones posteriores específicas verificaron las soluciones reparadas, la estructura inicial restaurada, las predicciones reales de Flask, la inferencia de ONNX, la aplicación de cuestionarios y la navegación de Docsify. Que un ejercicio inicial vacío se ejecute correctamente solo es una comprobación básica del análisis sintáctico/ejecución, no la finalización de la lección.

Se abrieron nueve PR centradas en correcciones. Posteriormente, GitHub informó que las nueve se habían fusionado; esas fusiones ocurrieron fuera de los comandos de fusión de esta sesión. Las 25 PR abiertas preexistentes recibieron revisiones con protección de la rama de encabezado; se actualizaron dos revisiones de ejecución después de que finalizaran sus largas ejecuciones. Los siete problemas originales siguen abiertos, con sus disposiciones y comentarios redactados a continuación.

### 10 riesgos y decisiones pendientes principales

1. **Filtración en la evaluación:** en la fuente original, los datos de clasificación se sobremuestrean antes de la división en conjuntos de entrenamiento y prueba. El problema #1069 es la corrección sustantiva; su validación combinada de Python con el #1070 pasó, pero aún requiere revisión de mantenimiento.
2. **Calificación incompleta entre lenguajes:** no se ejecutaron nueve notebooks de R ni se renderizaron nueve fuentes Rmd. No se puede certificar la compatibilidad de paquetes de R ni el HTML generado por R a partir de ejecuciones de Python.
3. **API heredadas de aprendizaje por refuerzo:** la solución de #1087 con Gymnasium se ejecuta, pero la migración sigue pendiente de revisión en una PR funcional existente. Una ejecución estocástica promedió una recompensa de 190.17; no demostró que se hubiera resuelto CartPole-v1.
4. **Acumulación de problemas de seguridad sin resolver:** la línea base contenía 26 alertas de Dependabot y 60 de análisis de código. Las auditorías locales limpias de entornos seleccionados no cierran esas alertas ni establecen la seguridad de todo el repositorio.
5. **HTML generado por R:** 57 alertas de análisis de código se refieren a contenido HTML generado por R o de proveedores. Vuelva a generar con una cadena de herramientas de R compatible y repita el análisis; no edite manualmente las bibliotecas incluidas/minificadas.
6. **Requisitos previos de datos externos:** las soluciones de reseñas de hoteles requieren el conjunto de datos de Kaggle obtenido por separado y los archivos derivados. No se eludió ningún requisito previo de autenticación, licencia ni descarga del conjunto de datos.
7. **Semántica de ARIMA:** se reparó la compatibilidad horaria/con tensores, pero las correcciones del horizonte/ejes en el README de #1072 son una decisión de revisión aparte. No fusione la tabla adicional de objetivos de #1065.
8. **Deuda restante de enlaces:** 29 destinos externos únicos devolvieron inicialmente 404/410 y no se pudieron verificar 32. Se reemplazaron once endpoints retirados de cuestionarios de R, pero no se repitió el barrido completo de enlaces en una única revisión final combinada.
9. **Controles automatizados incompletos:** los flujos de trabajo de compilación actuales no califican todas las soluciones de Python/R, los requisitos de conjuntos de datos y los enlaces en cada PR. La fusión automática del repositorio está desactivada; no se eludió.
10. **La procedencia de lanzamientos todavía usa artefactos de plantilla:** se reparó la conexión de salida de SLSA, pero el flujo de trabajo aún crea artefactos de marcador de posición. Un responsable de mantenimiento debe seleccionar sujetos de lanzamiento reales o retirar la plantilla que no se usa.

### Entorno y cobertura

| Área | Resultado medido |
|---|---|
| Python | Entorno aislado de Python 3.11.14; ejecución del código fuente en copias desechables |
| Pila principal probada | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Otros entornos de ejecución probados | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / contenedor | `Rscript` no disponible; motor Linux de Docker no disponible. No se afirma que haya habido una compilación con R 4.x o con devcontainer |
| Integridad de los cuestionarios | 52 identificadores de cuestionarios en inglés, 156 preguntas, exactamente una clave de respuestas por pregunta |
| Inventario de enlaces | 1,409 apariciones de enlaces extraídas; 570 URL externas únicas: 509 correctas, 29 HTTP 404/410, 32 bloqueadas/no verificadas; cuatro destinos internos realmente inexistentes |
| Docsify | Se renderizó la versión 4.13.1; la barra lateral raíz tenía 19 enlaces; la navegación de la lección de herramientas de regresión se renderizó con 15 enlaces en la barra lateral e identificadores de cuestionario 9/10 |
| Revisión de contenido | Revisión técnica específica de fallos, API, orden de evaluación, semántica de pronósticos y cuestionarios; no es una verificación independiente exhaustiva de cada afirmación en prosa, gráfico o atribución de autor |

El inventario de dependencias/importaciones incluye auxiliares de Python y celdas de notebooks, el manifiesto de requisitos de Python, ambos manifiestos/archivos de bloqueo de npm y las declaraciones de bibliotecas de R. Los recuentos y las API obsoletas indicados abajo son más fiables que suponer que cada dependencia declarada está fijada o probada de forma independiente.

## 2. Resultados por lección

La tabla distingue una solución ejecutada de un ejercicio inicial que contiene ejercicios. **R bloqueado** significa que ni el notebook de R ni el Rmd correspondiente se calificaron. **N/A** significa que no hay un notebook correspondiente en esa lección, no que se haya certificado de forma independiente su prosa.

La columna de enlaces rotos cuenta los destinos externos únicos que devolvieron 404/410 en la instantánea original dentro del árbol de esa lección. El cero no excluye solicitudes bloqueadas, contenido con falsos 404, enlaces genéricos a la página principal de cuestionarios ni destinos internos inexistentes. Los 26 pares de cuestionarios de README de lecciones en inglés evaluados se repararon y comprobaron con los títulos activos en #1097.

| Lección | Ejecuciones (Py/R) | Problemas de precisión / límites | API obsoletas | Enlaces rotos, línea base | Acción |
|---|---|---|---|---:|---|
| 1. Introducción al ML | N/A / N/A | Tres conceptos del cuestionario necesitaban una formulación más precisa; no se afirma que todo el ML simule un cerebro | Ninguno establecido en la revisión específica de la prosa | 0 | #1104 cambia cuatro cadenas del cuestionario en inglés |
| 2. Historia del ML | N/A / N/A | No se establecieron defectos técnicos específicos; las afirmaciones históricas no se investigaron exhaustivamente en nuevas fuentes | N/A | 0 | Se repararon los enlaces del cuestionario; mantener el seguimiento de la revisión del contenido |
| 3. Imparcialidad | N/A / N/A | Se verificó de forma independiente que los recursos de IA responsable de reemplazo resuelven correctamente | Destinos de recursos retirados | 0 | #1046 revisado; se rechazó la fusión automática según la política del repositorio |
| 4. Técnicas de ML | N/A / N/A | No se estableció ningún defecto específico; no es una certificación completa de precisión | N/A | 0 | Se repararon los enlaces del cuestionario |
| 5. Herramientas de regresión | La solución pasó; pasó la comprobación básica del ejercicio inicial restaurado / R bloqueado | El ejercicio inicial vacío debe seguir siendo un ejercicio, no convertirse en una solución copiada | Ninguno que impida la solución de Python | 1 | #1096 fusionado; aún se requiere validación de R |
| 6. Datos de regresión | Pasaron el ejercicio inicial/la solución de Python / R bloqueado | No se estableció ningún nuevo defecto de ejecución | No se encontró ninguna API de Python que la impida | 0 | Mantener la distinción entre la salida de la solución y el ejercicio para principiantes |
| 7. Regresión lineal / polinómica | Python pasó / R bloqueado | El reemplazo propuesto en #1057 apunta a una sección sobre transformación logarítmica | Enlace de recurso, no API del modelo | 3 | Se publicó una sugerencia para un ancla de polinomio integrada; #1048 cubre varios enlaces/imágenes de R |
| 8. Regresión logística | Python pasó / R bloqueado | No se estableció ningún nuevo defecto de ejecución | El destino eliminado de la documentación de pandas necesita un reemplazo adecuado | 1 | Conservar la semántica del modelo; completar la calificación de R/enlaces |
| 9. Aplicación web de OVNI | Pasó la solución; pasó la comprobación básica del ejercicio inicial / N/A | Las pruebas de predicción real/orden de características pasaron después de las correcciones de validación/configuración; sin afirmación de precisión | Quedan advertencias en el notebook de entrenamiento sin cambios | 0 | #1096 y #1100 fusionados |
| 10. Introducción a la clasificación | Pasó la solución; también se volvió a ejecutar con las correcciones candidatas / R bloqueado | SMOTE debe aplicarse después de dividir los datos originales; se debe regenerar el CSV antiguo y balanceado | Corrección del orden de evaluación, no solo de sintaxis | 2 | #1069 revisado; pasaron cuatro ejecuciones combinadas de la solución de Python |
| 11. Primeros clasificadores | La línea base falló; pasó la solución candidata / R bloqueado | Conservar la intención explícita de OvR y eliminar el argumento obsoleto | Se eliminó `multi_class` | 3 | Pasó la ejecución combinada de #1070 + #1069; no es CI independiente del encabezado de la PR |
| 12. Más clasificadores | Pasó la solución; pasó la nueva ejecución candidata / R bloqueado | Hereda el problema de datos/orden de evaluación de la clasificación | No se estableció ninguna API independiente que la impida | 2 | #1069; aún se deben calificar R y los enlaces de origen |
| 13. Clasificación aplicada | Pasó la solución; pasaron la inferencia nativa y la inferencia ONNX en el navegador / N/A | La misma preocupación por la filtración de datos; la comprobación básica de inferencia no valida la precisión | El entorno de ejecución CDN existente del navegador también cargó el modelo | 0 | #1069 revisado; el vector de salsa de soja produjo `japanese` en ambos entornos de ejecución |
| 14. Visualización de agrupamiento | Falló la línea base; pasó la solución completa reparada / R bloqueado | Restringir la correlación a características numéricas | `corr` con tipos mixtos; seaborn `FacetGrid(size=...)` | 3 | #1098 fusionado; se aprobaron las invariantes numéricas/de gráficos |
| 15. K-means | Falló la línea base; pasó la solución completa reparada / R bloqueado | El notebook de prueba clasifica incorrectamente un objetivo continuo; no se rediseñó intencionalmente | `lineplot` posicional de seaborn; celda de prosa marcada como Python | 2 | #1098 fusionado; pasaron las comprobaciones de codo/agrupamiento; hace falta una decisión de modelado para el notebook de prueba |
| 16. Introducción al PLN | N/A / N/A | Se deben instalar los recursos de NLTK además de los paquetes de Python | Requisitos previos de corpus/recursos | 0 | No tratar la instalación de paquetes como si instalara el corpus |
| 17. Tareas de PLN | N/A / N/A | No se afirma que se hayan ejecutado los ejemplos que solo aparecen en la prosa | Destino externo de corpus/recurso retirado | 1 | Seleccionar cuidadosamente el recurso de reemplazo |
| 18. Traducción / análisis de sentimientos | La línea base no tenía texto local; posteriormente pasaron las seis celdas de la solución con los requisitos previos / N/A | Se requieren un libro de dominio público + `punkt_tab`; el servicio de traducción de reemplazo devolvió limitación de solicitudes | `TextBlob.translate()` eliminado de la prosa | 0 | #1071/#1062 revisados; la aprobación de la dependencia sigue sin resolverse en privado |
| 19. Reseñas de hoteles 1 | Pasó la comprobación básica del ejercicio inicial; solución bloqueada por requisitos previos / N/A | Se requiere el conjunto de datos de Kaggle; no se calificó la solución completa | No hay conclusiones sobre API aparte del bloqueo por datos | 0 | #1096 fusionado; obtener un conjunto de datos permitido y volver a ejecutar |
| 20. Reseñas de hoteles 2 | Pasó la comprobación básica del ejercicio inicial; tres soluciones bloqueadas por requisitos previos / N/A | Se requieren los datos originales/de hoteles filtrados; no se verificó la precisión de la salida | No hay conclusiones sobre API aparte del bloqueo por datos | 0 | #1096 fusionado; ejecutar todas las etapas después de preparar los datos de forma permitida |
| 21. Introducción a las series temporales | Falló la línea base; pasó la solución completa reparada en 46.25 s / N/A | Se verificó la conservación exacta de las 26,304 filas de entrada | Frecuencia horaria en mayúsculas | 0 | #1101 fusionado; se cubrieron todas las copias auxiliares |
| 22. ARIMA | Falló la línea base; pasó la solución completa de compatibilidad en 581.67 s / N/A | El problema de horizonte/prosa/ejes sigue siendo independiente; el MAPE informado depende de la ejecución | Frecuencia `H`, se eliminó `as_matrix` | 0 | #1101 fusionado; #1072 revisado, cambios solicitados en #1065 |
| 23. SVR | Falló la línea base; pasó la solución en 45.81 s / N/A | El notebook de trabajo se detiene intencionalmente en `x_train, y_train = None`; no es un defecto de una solución completada | Se eliminó `as_matrix`, valores horarios predeterminados | 0 | #1101 fusionado; queda una advertencia sobre nombres de características |
| 24. Q-learning | Falló la línea base; pasaron ambas soluciones candidatas / N/A | Principal: 78.5 s; tarea: 156.9 s; el tiempo y los resultados estocásticos no son garantías deterministas | Se eliminó `np.float`; sangría del README | 0 | #1088 revisado con evidencia de la ejecución completa final |
| 25. Gym | Falló la línea base; pasó la solución candidata completa en 1,207.9 s / N/A | 100,000 episodios de entrenamiento; recompensa media de evaluación de 190.17/100 episodios, sin afirmar que la tarea esté resuelta | De Gym a Gymnasium; API de reset/step/render | 1 | #1087 revisado; consolidar #1082; interfaz de escritorio sin comprobar |
| 26. Aplicaciones del mundo real | N/A / N/A | No se estableció ningún defecto técnico específico | Recursos de implementación/segmentación retirados | 2 | Se repararon los enlaces del cuestionario; queda pendiente la selección de recursos |
| Posdata adicional de depuración | N/A / N/A | No tiene un par de cuestionario en inglés definido; no inventar ni reutilizar identificadores de evaluación no relacionados | N/A | 0 | El responsable del currículo debe decidir si será una lección evaluada o una posdata no evaluada |
| Suplemento: Fundamentos de PyTorch | Cuaderno completo ejecutado en 18.6s / N/A | La ejecución no constituye una certificación pedagógica/de contenido completa | Ninguna API bloqueante en PyTorch probado | Ver inventario raíz | Mantenerlo separado de las 26 evaluaciones clásicas de ML |

Los 27 archivos README de lecciones/apéndices tenían marcadores de tareas/desafíos/revisión o comprobación de conocimientos. Esta verificación estructural no demuestra la calidad ni la exhaustividad de cada ejercicio. La navegación raíz enumera 25 lecciones numeradas y dos apéndices, mientras que el repositorio describe 26 lecciones evaluadas; aclarar esa presentación sin cambiar los créditos de autoría ni inventar evaluaciones.

### Comprobaciones de la aplicación

La reparación de Flask tiene diez pruebas específicas que ejercitan un modelo entrenado a partir del cuaderno de soluciones real en un árbol de datos temporal. Abarcan características válidas/reordenadas/decimales, cardinalidad exacta, entrada faltante/extra/duplicada/no numérica/no finita/fuera de rango, límites inclusivos, ubicación del modelo desde un directorio de trabajo ajeno, indicaciones cuando falta el modelo e inicio directo sin modo de depuración. El archivo pickle antiguo registrado no se reemplazó ni se presentó como modelo portátil.

El modelo ONNX de clasificación aplicada se cargó con ONNX Runtime 1.32.0 y devolvió `thai` para una prueba de humo con entrada de vector cero float32 de forma `(1, 380)`. La aplicación web real también cargó su entorno de ejecución/modelo de CDN: al seleccionar salsa de soja produjo `japanese`, coincidente con la inferencia nativa con la característica 327 activada. La selección vacía produjo el mensaje de validación esperado, sin errores de inferencia capturados. Estas son comprobaciones de carga/entrada/salida y de humo de la interfaz de usuario, no validaciones de precisión ni de todas las combinaciones de entrada.

## 3. Triaje de problemas

Se obtuvieron los siete problemas abiertos con `gh issue list --state open --limit 500` y campos estructurados. Los siete son válidos respecto de la línea base original pertinente; ninguno se cerró en silencio como obsoleto ni se etiquetó como corregido solo porque exista una PR candidata.

Los siguientes comentarios son borradores, no comentarios publicados en los problemas. Las etiquetas son recomendaciones, no afirmaciones de que se hayan aplicado. Ninguna información sobre vulnerabilidades debe incluirse en estos comentarios públicos sobre problemas.

| # | Título | Categoría | Reproducción / estado | Acción recomendada |
|---|---|---|---|---|
| #1084 | El enlace al conjunto de datos de la tarea no funciona (licencia poética / Emily Dickinson) | Enlace roto / requisito previo de datos | Válido; el endpoint de reemplazo de PoetryDB devolvió 446 registros de poemas y la prueba de humo local del análisis de sentimientos pasó | Enlazar #1085; revisión del mantenedor y, luego, cerrar cuando se integre/confirme |
| #1081 | 8-Reinforcement/2-Gym está desactualizado | Error / dependencia | Fallo válido de la API heredada; el candidato #1087 se ejecuta completamente | Unificar #1087/#1082; no integrar la migración automáticamente |
| #1063 | Errores en 7-TimeSeries/2-ARIMA | Contenido / corrección del pronóstico | Problema válido con el horizonte/gráfico, independiente de la compatibilidad de pandas reparada | Revisar #1072; preferirlo a #1065; mantener abierto hasta verificar la corrección semántica |
| #1061 | No se encuentra la función translate en textblob | Error / API eliminada | Válido con TextBlob actual; la sustitución propuesta encontró limitación de solicitudes | Unificar #1071/#1062; la decisión sobre dependencias sigue siendo privada |
| #1059 | multi_class usado en el tutorial está obsoleto en sklearn 1.5 | Error / API eliminada | La solución actual falló; el candidato con OvR explícito pasó | Revisar #1070 junto con #1069; preferirlo a #1060 |
| #1056 | El enlace del ejemplo de regresión polinómica está desactualizado | Enlace roto | Válido; la nueva página propuesta resuelve el enlace, pero la subsección es incorrecta | Aplicar la sugerencia en línea de #1057; tarea pequeña de documentación adecuada, ya tiene una PR activa |
| #1055 | SMOTE antes de train_test_split contamina la evaluación | Contenido / corrección de la evaluación | Válido; las muestras sintéticas no deben entrar en la distribución de prueba | Revisar #1069, regenerar datos y revisar métricas; no es un cambio de modelado adecuado para una primera contribución |

**Borrador para #1084:** «Gracias por informarlo. Es necesario reemplazar el enlace al corpus de la tarea. Revisé el endpoint de PoetryDB propuesto en #1085: el JSON expone títulos y versos de poemas, y el ejemplo de análisis de sentimientos con archivo guardado/TextBlob se ejecuta. Revisen esa sustitución específica; este problema debe permanecer abierto hasta que se integre y confirme la actualización de la tarea».

**Borrador para #1081:** «Confirmado con las dependencias actuales. La solución completa de #1087 ya se ejecuta con Gymnasium, incluidos sus 100,000 episodios de entrenamiento y la salida GIF en un entorno sin interfaz gráfica. Esto valida la ejecución, no una puntuación de tarea resuelta ni la representación en escritorio. Unifiquen los cambios superpuestos de #1082 y cierren este problema solo después de que se revise e integre la migración».

**Borrador para #1063:** «Confirmado. Las reparaciones de compatibilidad de #1101 no resuelven por sí solas la semántica del objetivo del pronóstico y del gráfico del README. #1072 aborda esas cuestiones; #1065, en cambio, añade un objetivo adicional para un horizonte de tres pasos. Verifiquen los horizontes 1 y 3 y mantengan la coherencia entre el README y la solución antes de cerrar esto».

**Borrador para #1061:** «Confirmado: TextBlob actual ya no expone translate(). #1071 ofrece una dependencia de traducción independiente, mientras que #1062 hace que la llamada antigua no sea ejecutable. La solicitud al reemplazo en funcionamiento estuvo limitada por tasa durante la revisión, así que no se informa como plenamente cualificada. Decidan un enfoque compatible para el servicio opcional antes de cerrar esto».

**Borrador para #1059:** «Confirmado en el entorno actual de scikit-learn. Al aplicar conjuntamente #1070 y la corrección independiente del orden de evaluación de #1069, se ejecutan las cuatro soluciones de clasificación en Python. Esto demuestra la ejecución del parche combinado, no la CI independiente de las ramas de las PR. Revisen el cambio explícito a OneVsRestClassifier en lugar de conservar la llamada principal obsoleta».

**Borrador para #1056:** «Confirmado. La página de reemplazo propuesta en #1057 existe, pero su fragmento apunta a la transformación logarítmica en lugar de a los ejemplos polinómicos. Una sugerencia en línea ahora apunta a la sección activa de ejemplos de regresión polinómica. Apliquen esa corrección específica y permitan que las traducciones generadas se vuelvan a sincronizar desde el inglés».

**Borrador para #1055:** «Confirmado. Dividir después del remuestreo compromete la distribución de evaluación. #1069 traslada el remuestreo a los datos de entrenamiento; los cuatro cuadernos de soluciones de Python se ejecutan con ese cambio y #1070. Regeneren el CSV limpio original no balanceado en lugar de reutilizar un artefacto previamente balanceado y revisen las métricas resultantes del conjunto retenido antes de cerrar esto».

## 4. Revisión de solicitudes de incorporación de cambios

El inventario original usó `gh pr list --state open --limit 200`. Se revisaron las 25 PR existentes en cuanto a alcance, revisión de la rama, comprobaciones, CLA, conflictos/estado de integración, traducciones generadas y antigüedad. Las revisiones se publicaron solo después de confirmar que la PR seguía abierta en la rama inspeccionada; el anclaje polinómico incorrecto recibió una sugerencia en línea real de GitHub.

La columna de CI siguiente contiene las comprobaciones que GitHub informó en la instantánea capturada. Una comprobación de CLA o CodeQL aprobada no equivale a la ejecución de un cuaderno. Los metadatos de integración originales indicaban que se podía integrar, pero estaba bloqueada/requería revisión; las respuestas posteriores de la lista a veces devolvieron `UNKNOWN`, lo cual no demuestra que haya desaparecido un conflicto ni una barrera de revisión.

La antigüedad y la inactividad son diferencias en días calendario UTC hasta el 9 de diciembre de 2026, calculadas a partir de las horas de creación/actualización capturadas antes de publicar estas revisiones. No son mediciones de horas transcurridas ni un motivo para cerrar automáticamente una corrección válida.

<!-- PR_TABLE -->

| # | Título | Días de antigüedad / inactividad | Instantánea de CI | Riesgo | Decisión / revisión realizada |
|---|---|---|---|---|---|
| #1088 | [Refuerzo] Corregir np.float eliminado y error de sangría en 1-QLearning | 8 / 8 | license/cla: SUCCESS | Cambio funcional en la lección | El candidato completo pasó; revisión humana; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Refuerzo] Migrar la lección 2-Gym de Gym heredado a Gymnasium | 8 / 8 | license/cla: SUCCESS | Migración funcional; aprendizaje no determinista | El candidato completo pasó; unificar con #1082; revisión humana; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [Series temporales] Corregir la carga de datos horarios en pandas 3 | 8 / 8 | license/cla: SUCCESS | Cobertura de compatibilidad parcial | Se recomienda cerrar; reemplazada por #1101 integrada; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Restaurar un corpus de poemas descargable para la tarea de análisis de sentimientos de PLN | 13 / 13 | license/cla: SUCCESS | Cambio pequeño de documentación de recursos de datos | Endpoint/análisis de sentimientos local comprobados; decisión del mantenedor; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [Agrupamiento] Actualización del código del README de agrupamiento | 19 / 19 | license/cla: SUCCESS | Alcance de flujo de trabajo mixto; cuaderno no válido | Se solicitaron cambios; separar/eliminar cambios reemplazados; [SOLICITAR_CAMBIOS](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrar ejemplos de Gym a Gymnasium | 31 / 18 | license/cla: QUEUED | Migración funcional superpuesta | Unificar con #1087; no se ejecutó la rama distinta; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | chore(i18n): sincronizar traducciones con los cambios más recientes de la fuente | 33 / 32 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; license/cla: QUEUED; CodeQL: SUCCESS | Traducciones generadas; fuera del alcance de edición | Revisión del responsable de traducciones; no integrar automáticamente; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [Series temporales] Corregir los objetivos del pronóstico ARIMA y los ejes del gráfico | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; license/cla: SUCCESS | Corrección del pronóstico | Se sugirió validar el horizonte/gráfico; revisión humana; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [PLN] Reemplazar la API de traducción eliminada de TextBlob | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; license/cla: SUCCESS | Nuevo servicio/dependencia; limitación de solicitudes en tiempo de ejecución | Se sugirieron cambios; pendiente decisión privada sobre dependencias; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Clasificación] Reemplazar el parámetro obsoleto multi_class de LogisticRegression | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; license/cla: SUCCESS | API eliminada; conservar la semántica OvR | Ejecuciones combinadas de Python aprobadas; revisión humana; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Clasificación] Aplicar SMOTE solo después de dividir los datos de entrenamiento y prueba | 33 / 0 | Analyze (actions): SUCCESS; Analyze (javascript-typescript): SUCCESS; Analyze (python): SUCCESS; CodeQL: SUCCESS; license/cla: SUCCESS | Fuga de evaluación / métricas | Ejecuciones combinadas de Python aprobadas; revisión humana/de R; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Corregir la tabla de salida y el gráfico de la lección ARIMA | 33 / 33 | license/cla: SUCCESS | Cuarto objetivo incorrecto | Se solicitaron cambios; preferir #1072; [SOLICITAR_CAMBIOS](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [PLN] Corregir el ejemplo translate de TextBlob en 3-Translation-Sentiment | 35 / 33 | license/cla: SUCCESS | El ejercicio sigue sin ser ejecutable | Unificar con #1071 para usar un enfoque compatible; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Corrección: error por parámetro multi_class obsoleto | 38 / 32 | license/cla: SUCCESS | Se conserva la llamada principal obsoleta | Se solicitaron cambios; preferir #1070; [SOLICITAR_CAMBIOS](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Corregir el enlace roto a los ejemplos de regresión polinómica (#1056) | 41 / 33 | license/cla: SUCCESS | Destino de subsección incorrecto | Se solicitaron cambios; se publicó un reemplazo en línea; [SOLICITAR_CAMBIOS](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | APLICACIÓN WEB | 57 / 33 | license/cla: QUEUED | Proyecto raíz no relacionado y no integrado | Se recomienda cerrar o presentar una propuesta independiente con alcance definido; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Corregir un cuaderno vacío restaurando una estructura JSON válida (#1010) | 62 / 33 | license/cla: QUEUED | La solución desarrollada reemplaza el ejercicio del estudiante | Se recomienda cerrar; reemplazada por #1096; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [Lecciones de R] Corregir rutas de imágenes y enlaces rotos en los cuadernos de soluciones de R | 63 / 33 | license/cla: SUCCESS | Enlaces de documentación en fuentes R | Se sugirió actualizar la rama base; renderizado de R no disponible; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Enlazar la página actual de ejemplos de regresión polinómica de STAT 501 | 72 / 33 | license/cla: SUCCESS | Traducciones generadas; subsección incorrecta | Se solicitaron cambios; unificar la corrección en inglés; [SOLICITAR_CAMBIOS](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Equidad] Reemplazar el enlace retirado de Microsoft Responsible AI | 72 / 26 | license/cla: SUCCESS | Cambio trivial de enlace a recurso | Se rechazó la integración automática protegida; decisión del mantenedor; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | corregir el uso obsoleto de pandas as_matrix | 88 / 33 | license/cla: SUCCESS | Cambio parcial/duplicado del ayudante | Se recomienda cerrar; reemplazada por #1101; [COMENTARIO](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Añadir al README una guía de inicio rápido de GitHub Codespaces y la hoja de ruta de itinerarios curriculares | 88 / 33 | license/cla: SUCCESS | Adición sustancial de configuración/hoja de ruta | Se sugiere aclarar la división/requisitos; revisión del responsable; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | fix(docs): actualizar el formato del texto en el cuaderno 2-Regression tools | 90 / 33 | license/cla: QUEUED | El ejemplo resuelto reemplaza al inicial | Se recomienda cerrar; reemplazado por #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Reemplazar as_matrix() por to_numpy() para arrays | 121 / 33 | license/cla: SUCCESS | Cambio duplicado en el helper central | Se recomienda cerrar; reemplazado por #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Reemplazar as_matrix() por to_numpy() por compatibilidad | 121 / 33 | license/cla: SUCCESS | Solo un helper local | Se recomienda cerrar; reemplazado por #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Acciones de fusión

El único intento de fusión estaba protegido por `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, tras comprobar su alcance limitado y los destinos de reemplazo. GitHub lo rechazó porque la fusión automática no está habilitada para este repositorio. No hubo ninguna fusión inmediata, API de fusión alternativa, inserción forzada ni elusión de protecciones después de eso.

Esta sesión no fusionó automáticamente ninguna migración de versión principal, cambio de flujo de trabajo, PR de traducción generada ni cambio sustancial de modelado. Posteriormente, GitHub informó de fusiones de PR de corrección recién abiertos; sus estados actuales se indican a continuación sin atribuir esas acciones externas de fusión a esta revisión.

## 5. Hallazgos de seguridad y limitaciones

Los registros confidenciales del análisis y la investigación de aplicabilidad se conservaron en artefactos privados de la sesión. No se presentaron detalles de vulnerabilidades en incidencias públicas. El borrador privado de triaje orientado a MSRC **no** es un aviso enviado y no afirma que los hallazgos del análisis se hayan validado como vulnerabilidades explotables.

La línea de base tenía **26 alertas abiertas de Dependabot** (3 críticas, 8 altas, 13 medias, 2 bajas), **60 alertas abiertas de análisis de código** (43 altas, 17 medias) y ningún registro de alertas de análisis de secretos en la respuesta de API capturada. Los recuentos de distintos analizadores se solapan y no deben sumarse para obtener un recuento de vulnerabilidades explotables únicas. Una respuesta vacía del análisis de secretos no demuestra que no haya ningún secreto en el historial.

| Gravedad | Área | Hallazgo / estado de la evidencia | Corrección o próxima acción | PR |
|---|---|---|---|---|
| CRÍTICA / ALTA / MEDIA / BAJA, asignada por el analizador | Alertas de dependencias | 26 alertas de referencia; no se establecieron el impacto en todo el repositorio ni el cierre | Volver a analizar los grafos fusionados; hacer un triaje privado de las alertas restantes específicas de los manifiestos | #1102 reemplaza el grafo del cuestionario, no todas las dependencias del repositorio |
| ALTA / MEDIA, asignada por el analizador | Análisis de código | 60 alertas de referencia; 57 corresponden a contenido HTML generado de R/de proveedores | Regenerar con una cadena de herramientas R compatible y volver a analizar; evaluar en privado los registros restantes del código propio | No descartar todo de forma general ni aplicar parches manuales a bibliotecas minimizadas |
| Hallazgo de auditoría de dependencias, no una afirmación de explotación | Grafo npm del cuestionario | Auditoría original: 41 hallazgos; grafo bloqueado nuevo: cero reportados | Se aprobaron la instalación limpia, compilación, lint, pruebas específicas y revisión completa del navegador | #1102 |
| Refuerzo de seguridad BAJO | Ámbitos de tokens de flujos de trabajo existentes | La compilación de bloqueo/SLSA carecía de ámbitos mínimos explícitos | Trabajo de bloqueo de incidencias limitado a escritura de incidencias; valor predeterminado de compilación establecido como solo lectura; se conservaron los ámbitos de procedencia existentes | #1103 |
| CORRECCIÓN / INTEGRIDAD BAJA | Salida del flujo de trabajo de procedencia | El paso de hash emitía una clave distinta de la que consumía la salida del trabajo | Conectar la clave emitida `digests` y verificar los hashes de los archivos reales | #1103; aún se debe decidir sobre los sujetos reales de la versión |
| Refuerzo de seguridad, sin explotación remota establecida | Tutorial local de Flask | El comportamiento de entrada/configuración/depuración era frágil; solo se observó la carga local de modelos de confianza | Características con nombre y comprobación explícita de finitud/rango, errores explícitos, ruta determinista del modelo e inicio sin modo de depuración | #1100 |
| Aplicabilidad sin confirmar | Dependencia opcional solo para validación | El rango abierto de un aviso histórico generó una alerta adicional; no se estableció que las versiones posteriores fueran maliciosas | Se eliminó la adición sin suprimir el aviso; la auditoría del entorno restaurado informa cero; se conservó el seguimiento privado | Esta revisión no añadió ninguna dependencia nueva de ese experimento |
| Sin verificar | Herramientas PDF raíz | La auditoría npm raíz falló con «must provide string spec» tanto mediante el registro configurado como con intentos directos al registro | Reparar/reproducir por separado el grafo de herramientas/auditoría; no es un resultado limpio | Seguimiento del responsable de mantenimiento |

Los cinco flujos de trabajo actuales inspeccionados ya usaban referencias de acciones fijadas a SHA de confirmación. La revisión acotada del código fuente no estableció ningún uso de `pull_request_target` ni interpolación directa en comandos de shell de expresiones de eventos no confiables. Esto no constituye una garantía exhaustiva para futuros cambios de flujos de trabajo ni para el funcionamiento interno de acciones de terceros.

El `pip-audit` del entorno aislado final informa cero vulnerabilidades conocidas **después de eliminar la dependencia opcional solo para validación**. No demuestra que la ejecución anterior fuera segura, no establece la procedencia de los artefactos, no audita todas las instalaciones posibles de los estudiantes ni sustituye el triaje de alertas de GitHub. Recrear entornos de validación desechables antes de seguir trabajando con dependencias no confiables.

### Formato del resumen de revisión de seguridad

La observación de refuerzo confirmada a continuación es de gravedad baja; no es una vulnerabilidad explotable demostrada recientemente. Los registros exclusivos del análisis se mantienen separados de esta observación a nivel del código fuente.

| # | Gravedad | Archivo | Líneas | Vulnerabilidad | Confianza |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ BAJA | `.github/workflows/lock.yml` | 10-11, ámbito corregido | Falta de un ámbito mínimo explícito del token; corregido | 10/10 para la observación de configuración |

El responsable de mantenimiento seleccionó «Corregir todos los problemas» durante la revisión. Se implementaron las correcciones acotadas anteriores; la aplicabilidad de los análisis aún sin resolver, la regeneración de R y la calificación del entorno siguen explícitamente abiertas, en lugar de presentarse como vulnerabilidades corregidas.

## 6. PR de corrección abiertos

Cada corrección usa una rama/tema independiente y conserva la plantilla completa de PR de traducción del repositorio con contexto N/A. El código fuente del cuestionario en inglés bajo `quiz-app/src/assets/translations/en.json` no es una traducción raíz generada. No se editaron archivos de código fuente del cuestionario en otros idiomas.

Los estados que aparecen a continuación son instantáneas actuales, no promesas de estados futuros. Cada cuerpo de PR contiene la evidencia completa y las limitaciones restantes; el informe debe actualizarse en lugar de considerar silenciosamente que todos los cambios posteriores del repositorio forman parte de esta revisión.

<!-- FIX_PR_TABLE -->

| PR | Tema | Estado actual | Validación |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Restaurar cuatro cuadernos iniciales vacíos válidos | FUSIONADO | Cuatro comprobaciones de humo de nbformat/enlaces/nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Enlazar 26 pares de cuestionarios del README en inglés | FUSIONADO | 52 títulos/ID actuales; lista de permitidos exacta, solo de contenido |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Compatibilidad de pandas/seaborn en agrupamiento | FUSIONADO | Dos soluciones completas más invariantes de gráficos/agrupamientos |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Reparar enlaces de cuestionarios heredados en fuentes R en inglés | FUSIONADO | 14 archivos / 22 sustituciones; 11 títulos de endpoint actuales |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Entradas de predicción y configuración local de Flask | FUSIONADO | 10 pruebas de regresión con el modelo real |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Compatibilidad de helpers/cargadores de series temporales | FUSIONADO | Cinco helpers, tres pruebas específicas, tres soluciones completas |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Alineación de Vue/tiempo de ejecución/compilación del cuestionario | FUSIONADO | Instalación limpia, auditoría, pruebas/lint/compilación y revisión completa del DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Ámbitos de flujos de trabajo y salida de procedencia | FUSIONADO | Canalización Bash real de hashes e invariantes de YAML/fijación |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Precisión del cuestionario introductorio en inglés | FUSIONADO | Solo cuatro cadenas; integridad del cuestionario/lint/compilación |

Comprobaciones de resultados clave:

- Cuatro archivos iniciales de cero bytes se convirtieron en cuadernos vacíos válidos de formato 4. Los cuatro superaron las comprobaciones de humo de nbformat y nbconvert; no se copiaron soluciones completas ni conjuntos de datos externos en los ejercicios.
- Los 52 endpoints de cuestionarios del README en inglés evaluados devolvieron HTTP 200 **y el H1 esperado del cuestionario**, no simplemente una alternativa de SPA. El seguimiento de las fuentes R corrigió 22 sustituciones en 14 archivos y comprobó los 11 títulos de endpoint distintos; no afirmó haber ejecutado R.
- Se ejecutaron ambas soluciones de agrupamiento tras corregir la correlación numérica, seaborn moderno y los tipos de celdas. Se comprobaron diez valores del método del codo no crecientes y la asignación completa de tres agrupamientos.
- Los cinco cargadores/helpers de series temporales conservaron los valores horarios exactos y las invariantes de tensores, incluidos varios horizontes. Se aprobaron las tres soluciones completas; en #1101 se documentan las limitaciones existentes en cuanto a nombres de características/covarianza/filtro de advertencias.
- La revisión final del DOM de producción del cuestionario completó los 52 cuestionarios en inglés, 156 clics en respuestas correctas, 52 comprobaciones de comentarios para respuestas incorrectas, un cuestionario en cada uno de los siete idiomas, reinicios de ruta, inicialización directa del idioma francés, alternativa de idioma con claves heredadas y visualización de rutas desconocidas. La implementación en subdirectorio también mostró contenido en francés con la base correcta de enrutador/recursos.
- La corrección posterior de precisión del cuestionario, de cuatro cadenas, superó las pruebas de integridad, lint y compilación. No se debe presentar de forma engañosa la revisión del navegador de los 52 cuestionarios anterior como si se hubiera ejecutado después de esos cambios posteriores en la redacción.

## 7. Decisiones y seguimiento del responsable de mantenimiento

Esta revisión no cerró incidencias silenciosamente, eliminó ramas de otros colaboradores, alteró la autoría/licencia ni editó manualmente traducciones generadas. Los elementos restantes son limitaciones reales de validación/responsabilidad, no afirmaciones de que un requisito previo faltante sea necesariamente un defecto del código.

La siguiente calificación debe usar una revisión combinada después de incorporar las correcciones revisadas. No calcular un nuevo total completamente aprobado sumando ejecuciones de ramas, entornos, conjuntos de datos y políticas de ejecución distintos.

| Decisión / trabajo | Resultado requerido |
|---|---|
| Modelado de clasificación | Revisar #1069/#1070 juntos, regenerar el CSV de origen no equilibrado, volver a ejecutar Python y R y evaluar métricas de datos reservados |
| Semántica de ARIMA | Revisar #1072 después de #1101; probar horizontes 1/3 y gráficos; cerrar la alternativa incorrecta de objetivo adicional solo tras llegar a un acuerdo |
| Migración de aprendizaje por refuerzo | Consolidar #1087/#1082, inspeccionar la representación de escritorio y documentar el rendimiento no determinista del aprendizaje; considerar #1088 por separado |
| Ejercicio de traducción | Elegir un servicio/dependencia opcional compatible tras la revisión privada de dependencias y la gestión de límites de solicitudes; consolidar #1071/#1062 |
| Cadena de herramientas R | Proporcionar R 4.x, paquetes CRAN y un kernel Jupyter de R; ejecutar nueve cuadernos R y renderizar los nueve archivos Rmd |
| HTML R generado | Regenerar y volver a analizar; conservar en privado la evidencia de aplicabilidad del analizador |
| Conjuntos de datos de hoteles | Obtener los datos conforme a sus condiciones, generar los archivos filtrados de requisitos previos y luego ejecutar todas las etapas de reseñas de hoteles |
| Enlaces internos/de recursos faltantes | Revisar #1048, aplicar la corrección integrada de #1057 y seleccionar los recursos externos restantes enumerados en el apéndice |
| Estructura de evaluación | Decidir si se evalúa la depuración; conciliar las 25 lecciones numeradas + posdatas con la presentación de 26 evaluaciones; sincronizar deliberadamente el código fuente localizado del cuestionario |
| Herramientas de publicación/PDF | Reemplazar los sujetos de marcador de posición de SLSA por artefactos reales o eliminar la plantilla sin usar; reproducir la compilación/auditoría del PDF raíz antes de afirmar que es compatible |
| Política de fusión | Mantener la prohibición actual o habilitar explícitamente la fusión automática mediante la política habitual del repositorio; nunca eludirla |
| Exhaustividad del contenido | Completar la revisión independiente de gráficos/redacción/autores/disponibilidad de Python-R; los análisis de marcadores estructurales y la ejecución no certifican todas las explicaciones |

### CI sugerida, no implementada ni fusionada

Proponer un flujo de trabajo de calificación independiente de PR/semanal en `pull_request` y una programación semanal, con permisos predeterminados de solo lectura, acciones fijadas a SHA, concurrencia/límites de tiempo acotados y carga de evidencia de fallos. Debería ejecutar la instalación limpia/pruebas/lint/compilación del cuestionario y comprobaciones de recursos generados, comprobaciones de enlaces, soluciones completas de Python mediante nbconvert y cuadernos R/Rmd en un trabajo configurado con R 4.x.

Clasificar los marcadores de posición de los cuadernos iniciales por separado de las soluciones completas. Hacer explícitos los requisitos de conjuntos de datos externos y usar datos de prueba en caché permitidos o trabajos específicos con acceso a datos; nunca fabricar un resultado satisfactorio omitiendo celdas de código fallidas, suprimiendo advertencias globalmente ni usando silenciosamente un conjunto de datos distinto. Mantener las credenciales y los conjuntos de datos restringidos fuera de la ejecución de PR de bifurcaciones. Este flujo de trabajo general es solo una propuesta; #1103 edita dos flujos de trabajo existentes, no esta nueva barrera propuesta.

## Apéndice de evidencias y dependencias

La evidencia legible por máquina se conserva en artefactos privados de la sesión: el inventario de referencia, los resultados/tiempos/registros de los 51 cuadernos, los resultados de enlaces extraídos, los resultados finales del navegador, las ejecuciones de PR candidatas, las comprobaciones de hashes de flujos de trabajo, las versiones de dependencias/resultados de obsolescencia y los ID de revisiones publicadas. El JSON sin procesar de alertas de seguridad, las notas privadas de avisos y los datos de corpus descargados **no** se incluyen en este informe.

Las secciones generadas a continuación exponen únicamente evidencia no confidencial de ejecución/dependencias/enlaces. Una comprobación bloqueada o fallida se conserva deliberadamente en lugar de sustituirse por un resumen que parezca indicar éxito.

<!-- GENERATED_EVIDENCE -->

### A. Inventario de dependencias y decisiones de versiones

Las importaciones de Python a continuación se asocian a distribuciones cuando corresponde. Los módulos de la biblioteca estándar y los locales del repositorio se separan; un inventario léxico de importaciones no puede detectar todas las dependencias que se carguen dinámicamente. Las versiones instaladas describen el entorno aislado de revisión, no un archivo de bloqueo universal incluido en el repositorio.

El [inventario de dependencias](../../REVIEW_DEPENDENCIES.json) legible por máquina incluye asociaciones de importaciones/paquetes R por fuente, todas las entradas de ambos archivos de bloqueo npm (sin credenciales/URL de registros), manifiestos directos, requisitos y el entorno aislado de validación. Los valores SHA-256 de los archivos de bloqueo vinculan ese inventario con los archivos inspeccionados.

| Importación raíz | Distribución / versión instalada | Archivos de origen |
|---|---|---|
| `IPython` | biblioteca estándar de Python | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | biblioteca estándar de Python | 1 |
| `collections` | biblioteca estándar de Python | 5 |
| `common` | módulo local del repositorio | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | biblioteca estándar de Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | biblioteca estándar de Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | biblioteca estándar de Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | biblioteca estándar de Python | 2 |
| `random` | biblioteca estándar de Python | 8 |
| `rlboard` | módulo local del repositorio | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | biblioteca estándar de Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | biblioteca estándar de Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | biblioteca estándar de Python | 4 |
| `zipfile` | biblioteca estándar de Python | 4 |

El único archivo de requisitos de Python bajo seguimiento encontrado dentro del alcance es `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, todos sin versión fijada. Otras lecciones se basan en instrucciones/importaciones, en lugar de un archivo de bloqueo compartido completo.

**Inventario directo de paquetes de R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. No se verificaron las versiones ni el estado de obsolescencia porque no se disponía de R; aquí no se fijan de forma independiente los paquetes transitivos instalados por estos metapaquetes.

| Manifiesto npm | Dependencia directa | Rango declarado |
|---|---|---|
| `package.json` (dependencias de desarrollo) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencias) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencias) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencias) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (dependencias de desarrollo) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (dependencias de desarrollo) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (dependencias de desarrollo) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (dependencias de desarrollo) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (dependencias de desarrollo) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (dependencias de desarrollo) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (dependencias de desarrollo) | `vue-eslint-parser` | `^10.0.0` |

Se inventariaron los archivos de bloqueo de la raíz y de los cuestionarios. El manifiesto PDF de la raíz declara docsify-to-pdf 0.0.5; el registro también informó que 0.0.5 es la versión más reciente, lo cual no demuestra que su grafo transitivo ni la ejecución de PDF sean seguros. El fallo de auditoría sigue sin resolverse.

| Dependencia del cuestionario informada por npm outdated | Actual | Deseada | Última en el registro |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

No se adoptaron Vue/compiler 3.6 RC ni Vue I18n 12 alpha. Router 5 y ESLint 10 son candidatos adicionales a una actualización de versión principal; no se actualizaron silenciosamente ni se presentan como probados por la validación de Router 4 / ESLint 9. Se cumplieron todos los rangos declarados existentes. El único paquete de Python instalado que se informó como obsoleto fue mpmath 1.3.0 frente a 1.4.1; SymPy, que está instalado, requiere `mpmath>=1.1.0,<1.4`, por lo que una actualización a ciegas incumpliría esa restricción.

**Interfaces obsoletas/eliminadas reproducidas:** sklearn `multi_class`; pandas por hora `H` y `as_matrix`; NumPy `np.float`; `corr` de tipos mixtos; seaborn `FacetGrid(size=...)` y `lineplot` posicionales; TextBlob `translate`; contratos heredados de reinicio/paso/renderizado de Gym. No había ninguna llamada a `mean_squared_error(squared=...)` en las fuentes inspeccionadas de series temporales en inglés, así que no se hizo ningún reemplazo especulativo.

**Dependencias de navegador/CDN:** Se observó Docsify 4.13.1 en tiempo de ejecución. El HTML de cocina hace referencia a ONNX Runtime Web 1.9.0. La aplicación real del navegador cargó ese entorno de ejecución/modelo, rechazó una selección vacía y devolvió japanese para salsa de soja, coincidiendo con la inferencia nativa de ONNX. Estas comprobaciones rápidas no demuestran que funcionen todas las combinaciones, la precisión, la integridad del CDN ni la compatibilidad con futuras versiones del navegador.

### B. Registro de ejecución de los cuadernos originales

Estos son los resultados de referencia originales, no los totales actualizados tras las correcciones independientes. Las duraciones son mediciones por proceso de cada cuaderno, no tiempos de reloj acumulables.

| Cuaderno | Resultado de referencia | Segundos |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | falló | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | bloqueado: R no disponible | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | correcto | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | correcto | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | bloqueado: R no disponible | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | correcto | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | correcto | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | bloqueado: R no disponible | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | correcto | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | correcto | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | bloqueado: R no disponible | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | correcto | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | falló | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | correcto | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | correcto | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | bloqueado: R no disponible | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | correcto | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | correcto | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | bloqueado: R no disponible | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | falló | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | correcto | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | bloqueado: R no disponible | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | correcto | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | correcto | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | correcto | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | correcto | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | bloqueado: R no disponible | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | falló | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | correcto | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | bloqueado: R no disponible | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | falló | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | falló | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | falló | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | falló | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | falló | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | falló | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | falló | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | falló | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | falló | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | falló | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | correcto | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | falló | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | correcto | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | falló | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | falló | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | falló | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | falló | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | falló | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | falló | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | falló | 41.7 |
| `PyTorch_Fundamentals.ipynb` | correcto | 18.6 |

También se inventariaron las nueve fuentes Rmd, pero no se renderizaron. Los errores y advertencias sin procesar, así como las copias ejecutadas, siguen siendo privados. Algunos cuadernos originales suprimen las advertencias internamente, por lo que la captura de advertencias no es exhaustiva. Los avisos del bucle de eventos de Windows/Jupyter y las advertencias no fatales de modelos no se reclasificaron como correcciones exitosas de obsolescencias.

### C. Destinos externos que devolvían 404/410 en la línea de base

El estado HTTP es una instantánea, no una prueba de retirada permanente. Las URL se muestran como código para que este apéndice de evidencia no presente destinos que se sabe que no funcionan como enlaces de aprendizaje recomendados. Se reemplazaron once destinos retirados de cuestionarios de R en #1099; los destinos restantes de la línea de base aún requieren curación y revalidación.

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

Cuatro referencias internas faltantes eran las dos rutas de imágenes del cuaderno R de regresión (`../images/slope.png`, `../images/calculation.png`) y `https://`, que faltaba en la URL de janitor en el cuaderno R y el Rmd. #1048 cubre estas rutas y otras relacionadas de lecciones anteriores; no se ha tratado como si ya se hubiera integrado.

### D. Familias de comandos reproducibles y limitaciones

Los scripts de sesión conservados registran los argumentos exactos y la preparación de copias desechables. Lo siguiente son familias de comandos, no una afirmación de que se haya ejecutado correctamente cada invocación opcional.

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

Los comandos del cuestionario anteriores se ejecutaron correctamente en el nuevo grafo; la prueba de recursos de producción se ejecutó correctamente dos veces. También se ejecutaron correctamente la compilación documentada de `/ml-test/` con ruta base y la ruta del navegador. El antiguo arnés de proxy congelado de PR-1089 no es una prueba genérica de Vite y no se presentó como una ejecución correcta de la nueva aplicación.

Las ejecuciones candidatas de clasificación/refuerzo utilizaron copias desechables. Se excluyeron los comandos de instalación para evitar modificar el entorno de validación compartido; las celdas mixtas de instalación/importación conservaron sus importaciones. No se acortaron los bucles de entrenamiento. El fallo inicial de Gym por una importación omitida y el tiempo de espera agotado de Q-learning con un presupuesto reducido eran problemas del arnés/presupuesto; los resultados finales de la ejecución completa se registran por separado, no se borraron.

La solución de análisis de sentimientos superó posteriormente las seis celdas tras preparar localmente el libro 1342 de dominio público de Project Gutenberg e instalar el recurso `punkt_tab` de NLTK. Ese accesorio local no se confirmó en el repositorio y es distinto de una solicitud correcta al servicio de traducción externo, que fue limitada por tasa.

La auditoría npm de la raíz falló; las ejecuciones de renderizado/kernel de R, la compilación del contenedor, las soluciones completas de reseñas de hoteles y una única nueva ejecución unificada de todo el contenido después de las correcciones siguen incompletas. Esas carencias impiden afirmar que todo está en verde o que se hayan solucionado todos los problemas de seguridad.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->