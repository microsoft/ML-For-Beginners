# Posdata: Depuración de modelos en el aprendizaje automático mediante componentes del panel de IA responsable
 

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/)
 
## Introducción

El aprendizaje automático influye en nuestra vida cotidiana. La IA está llegando a algunos de los sistemas más importantes que nos afectan tanto a nivel individual como social, desde la atención sanitaria, las finanzas, la educación y el empleo. Por ejemplo, los sistemas y modelos intervienen en tareas cotidianas de toma de decisiones, como los diagnósticos médicos o la detección de fraudes. En consecuencia, los avances en IA y su rápida adopción se enfrentan a expectativas sociales cambiantes y a una regulación cada vez mayor. Vemos constantemente ámbitos en los que los sistemas de IA no cumplen las expectativas; plantean nuevos desafíos; y los gobiernos empiezan a regular las soluciones de IA. Por eso, es importante analizar estos modelos para ofrecer resultados justos, fiables, inclusivos, transparentes y responsables para todos.

En este plan de estudios, veremos herramientas prácticas que pueden utilizarse para evaluar si un modelo presenta problemas de IA responsable. Las técnicas tradicionales de depuración del aprendizaje automático suelen basarse en cálculos cuantitativos, como la precisión agregada o el error promedio. Imagina lo que puede ocurrir si los datos que utilizas para crear estos modelos carecen de ciertos grupos demográficos, como los definidos por raza, género, opinión política o religión, o los representan de manera desproporcionada. ¿Y qué pasa cuando se interpreta que el resultado del modelo favorece a algún grupo demográfico? Esto puede dar lugar a una representación excesiva o insuficiente de estos grupos de características sensibles, lo que provoca problemas de equidad, inclusión o fiabilidad en el modelo. Otro factor es que los modelos de aprendizaje automático se consideran cajas negras, lo que dificulta comprender y explicar qué determina sus predicciones. Todos estos son desafíos a los que se enfrentan los científicos de datos y los desarrolladores de IA cuando no disponen de herramientas adecuadas para depurar y evaluar la equidad o la fiabilidad de un modelo.

En esta lección, aprenderás a depurar tus modelos mediante:

-	**Análisis de errores**: identificar en qué partes de la distribución de los datos el modelo presenta tasas de error elevadas.
-	**Información general del modelo**: realizar análisis comparativos entre distintos grupos de datos para descubrir disparidades en las métricas de rendimiento del modelo.
-	**Análisis de datos**: investigar si hay una representación excesiva o insuficiente de los datos que pueda sesgar el modelo para favorecer a un grupo demográfico frente a otro.
-	**Importancia de las características**: comprender qué características determinan las predicciones del modelo a nivel global o local.

## Requisitos previos

Como requisito previo, consulta la reseña [Herramientas de IA responsable para desarrolladores](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF sobre las herramientas de IA responsable](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Análisis de errores

Las métricas tradicionales de rendimiento de modelos que se utilizan para medir la precisión se basan principalmente en cálculos de predicciones correctas frente a incorrectas. Por ejemplo, considerar que un modelo tiene una precisión del 89 % y un error de 0,001 puede indicar un buen rendimiento. Los errores no suelen distribuirse uniformemente en el conjunto de datos subyacente. Puede que el modelo obtenga una puntuación de precisión del 89 %, pero que descubras distintas regiones de los datos en las que falla el 42 % de las veces. Las consecuencias de estos patrones de fallo en determinados grupos de datos pueden causar problemas de equidad o fiabilidad. Es fundamental comprender en qué áreas el modelo funciona bien y en cuáles no. Las regiones de datos en las que hay un gran número de inexactitudes en el modelo pueden corresponder a un grupo demográfico importante.  

![Analizar y depurar los errores del modelo](../../../../translated_images/es/ea-error-distribution.117452e1177c1dd8.webp)

El componente Análisis de errores del panel de RAI muestra, mediante una visualización en forma de árbol, cómo se distribuyen los fallos del modelo entre distintos grupos. Esto resulta útil para identificar características o áreas en las que el conjunto de datos presenta una tasa de error elevada. Al ver de dónde provienen la mayoría de las inexactitudes del modelo, puedes empezar a investigar la causa raíz. También puedes crear grupos de datos para analizarlos. Estos grupos ayudan en el proceso de depuración a determinar por qué el rendimiento del modelo es bueno en un grupo, pero deficiente en otro.   

![Análisis de errores](../../../../translated_images/es/ea-error-cohort.6886209ea5d438c4.webp)

Los indicadores visuales del mapa de árbol permiten localizar más rápidamente las áreas problemáticas. Por ejemplo, cuanto más oscuro sea el tono rojo de un nodo del árbol, mayor será la tasa de error.  

El mapa de calor es otra función de visualización que se puede utilizar para investigar la tasa de error mediante una o dos características y encontrar factores que contribuyan a los errores del modelo en todo el conjunto de datos o en determinados grupos.

![Mapa de calor del análisis de errores](../../../../translated_images/es/ea-heatmap.8d27185e28cee383.webp)

Usa el análisis de errores cuando necesites:

* Comprender a fondo cómo se distribuyen los fallos del modelo en un conjunto de datos y en varias dimensiones de entrada y características.
* Desglosar las métricas de rendimiento agregadas para descubrir automáticamente grupos con errores y orientar las medidas de mitigación específicas.

## Información general del modelo

Evaluar el rendimiento de un modelo de aprendizaje automático requiere obtener una comprensión integral de su comportamiento. Para ello, se puede revisar más de una métrica, como la tasa de error, la precisión, la recuperación, la precisión positiva o el MAE (error absoluto medio) para encontrar disparidades entre las métricas de rendimiento. Una métrica puede parecer excelente, pero otra puede revelar inexactitudes. Además, comparar las métricas para detectar disparidades en todo el conjunto de datos o entre grupos ayuda a comprender dónde funciona bien el modelo y dónde no. Esto es especialmente importante para observar el rendimiento del modelo entre características sensibles y no sensibles (por ejemplo, raza, género o edad del paciente) y descubrir posibles inequidades en el modelo. Por ejemplo, descubrir que el modelo comete más errores en un grupo que presenta características sensibles puede revelar posibles inequidades.

El componente Información general del modelo del panel de RAI no solo ayuda a analizar las métricas de rendimiento de la representación de datos de un grupo, sino que también permite comparar el comportamiento del modelo entre distintos grupos.

![Grupos de datos: información general del modelo en el panel de RAI](../../../../translated_images/es/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

La función de análisis basado en características del componente permite a los usuarios acotar subgrupos de datos dentro de una característica concreta para identificar anomalías con un nivel de detalle minucioso. Por ejemplo, el panel tiene inteligencia integrada para generar automáticamente grupos según la característica que seleccione el usuario (p. ej., *"time_in_hospital < 3"* o *"time_in_hospital >= 7"*). Esto permite aislar una característica específica de un grupo de datos más amplio para determinar si influye de manera importante en los resultados erróneos del modelo.

![Grupos de características: información general del modelo en el panel de RAI](../../../../translated_images/es/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

El componente Información general del modelo admite dos clases de métricas de disparidad:

**Disparidad en el rendimiento del modelo**: Estos conjuntos de métricas calculan la disparidad (diferencia) entre los valores de la métrica de rendimiento seleccionada en distintos subgrupos de datos. Estos son algunos ejemplos:

* Disparidad en la tasa de precisión
* Disparidad en la tasa de error
* Disparidad en la precisión positiva
* Disparidad en la recuperación
* Disparidad en el error absoluto medio (MAE)

**Disparidad en la tasa de selección**: Esta métrica incluye la diferencia en la tasa de selección (predicción favorable) entre subgrupos. Un ejemplo es la disparidad en las tasas de aprobación de préstamos. La tasa de selección es la fracción de puntos de datos de cada clase clasificados como 1 (en la clasificación binaria) o la distribución de los valores de predicción (en la regresión).

## Análisis de datos

> «Si torturas los datos lo suficiente, confesarán cualquier cosa» - Ronald Coase

Esta afirmación parece extrema, pero es cierto que los datos se pueden manipular para respaldar cualquier conclusión. A veces, esta manipulación puede ocurrir involuntariamente. Como seres humanos, todos tenemos sesgos y, a menudo, es difícil reconocer conscientemente cuándo los estamos introduciendo en los datos. Garantizar la equidad en la IA y el aprendizaje automático sigue siendo un desafío complejo. 

Los datos son un gran punto ciego de las métricas tradicionales de rendimiento de los modelos. Puede que obtengas puntuaciones de precisión elevadas, pero esto no siempre refleja el sesgo subyacente que podría haber en el conjunto de datos. Por ejemplo, si un conjunto de datos de empleados indica que el 27 % de los puestos directivos de una empresa los ocupan mujeres y el 73 % hombres, un modelo de IA para anuncios de empleo entrenado con estos datos podría dirigirse principalmente a hombres para puestos de alto nivel. Este desequilibrio en los datos sesgó las predicciones del modelo para favorecer a un género. Esto revela un problema de equidad: existe un sesgo de género en el modelo de IA.  

El componente Análisis de datos del panel de RAI ayuda a identificar áreas en las que hay una representación excesiva o insuficiente en el conjunto de datos. Ayuda a los usuarios a diagnosticar la causa raíz de los errores y los problemas de equidad introducidos por desequilibrios en los datos o por la falta de representación de un grupo específico. Esto permite visualizar los conjuntos de datos en función de los resultados previstos y reales, los grupos de errores y características concretas. A veces, descubrir que un grupo de datos está infrarrepresentado también puede revelar que el modelo no está aprendiendo bien, lo que explica la elevada cantidad de inexactitudes. Un modelo con sesgo en los datos no solo plantea un problema de equidad, sino que también demuestra que no es inclusivo ni fiable.

![Componente Análisis de datos del panel de RAI](../../../../translated_images/es/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Usa el análisis de datos cuando necesites:

* Explorar las estadísticas del conjunto de datos seleccionando distintos filtros para dividir los datos en varias dimensiones (también conocidos como grupos).
* Comprender la distribución del conjunto de datos entre distintos grupos y grupos de características.
* Determinar si tus conclusiones relacionadas con la equidad, el análisis de errores y la causalidad (obtenidas a partir de otros componentes del panel) son consecuencia de la distribución de tu conjunto de datos.
* Decidir en qué áreas recopilar más datos para mitigar los errores derivados de problemas de representación, ruido en las etiquetas, ruido en las características, sesgo en las etiquetas y factores similares.

## Interpretabilidad del modelo

Los modelos de aprendizaje automático suelen ser cajas negras. Comprender qué características clave de los datos determinan las predicciones de un modelo puede ser difícil. Es importante explicar de forma transparente por qué un modelo hace una predicción concreta. Por ejemplo, si un sistema de IA predice que un paciente diabético corre el riesgo de volver a ingresar en el hospital en menos de 30 días, debería poder proporcionar los datos que respaldan esa predicción. Contar con indicadores de respaldo aporta transparencia y ayuda a los profesionales clínicos o a los hospitales a tomar decisiones bien fundamentadas. Además, poder explicar por qué un modelo hizo una predicción para un paciente concreto facilita la rendición de cuentas en relación con las normativas sanitarias. Cuando se utilizan modelos de aprendizaje automático de maneras que afectan la vida de las personas, es fundamental comprender y explicar qué influye en el comportamiento del modelo. La explicabilidad y la interpretabilidad de los modelos ayudan a responder preguntas en situaciones como las siguientes:

* Depuración de modelos: ¿Por qué cometió este error mi modelo? ¿Cómo puedo mejorarlo?
* Colaboración entre personas e IA: ¿Cómo puedo comprender y confiar en las decisiones del modelo?
* Cumplimiento normativo: ¿Cumple mi modelo los requisitos legales?

El componente Importancia de las características del panel de RAI te ayuda a depurar y comprender en profundidad cómo hace predicciones un modelo. También es una herramienta útil para profesionales del aprendizaje automático y responsables de la toma de decisiones que necesitan explicar y mostrar pruebas de las características que influyen en el comportamiento de un modelo para cumplir las normativas. A continuación, los usuarios pueden explorar explicaciones globales y locales para validar qué características determinan las predicciones del modelo. Las explicaciones globales enumeran las principales características que afectaron las predicciones generales del modelo. Las explicaciones locales muestran qué características determinaron la predicción del modelo para un caso individual. La posibilidad de evaluar explicaciones locales también ayuda a depurar o auditar un caso concreto para comprender e interpretar mejor por qué el modelo hizo una predicción correcta o incorrecta. 

![Componente Importancia de las características del panel de RAI](../../../../translated_images/es/9-feature-importance.cd3193b4bba3fd4b.webp)

* Explicaciones globales: por ejemplo, ¿qué características afectan al comportamiento general de un modelo que predice los reingresos hospitalarios por diabetes?
* Explicaciones locales: por ejemplo, ¿por qué se predijo que un paciente diabético mayor de 60 años con hospitalizaciones previas volvería o no volvería al hospital en un plazo de 30 días?

Durante la depuración, al examinar el rendimiento de un modelo en distintos grupos, Importancia de las características muestra el grado de impacto que tiene una característica en cada grupo. Ayuda a revelar anomalías al comparar el grado de influencia de la característica en las predicciones erróneas del modelo. El componente Importancia de las características puede mostrar qué valores de una característica influyeron positiva o negativamente en el resultado del modelo. Por ejemplo, si el modelo hizo una predicción inexacta, el componente permite profundizar en el análisis y determinar qué características o valores de características dieron lugar a esa predicción. Este nivel de detalle no solo ayuda a depurar, sino que también aporta transparencia y responsabilidad en las auditorías. Por último, el componente puede ayudarte a identificar problemas de equidad. Por ejemplo, si una característica sensible, como el origen étnico o el género, influye mucho en la predicción del modelo, esto podría ser indicio de sesgo racial o de género.

![Importancia de las características](../../../../translated_images/es/9-features-influence.3ead3d3f68a84029.webp)

Usa la interpretabilidad cuando necesites:

* Determinar cuán fiables son las predicciones de tu sistema de IA comprendiendo qué características son más importantes para realizarlas.
* Abordar la depuración de tu modelo empezando por comprenderlo e identificar si utiliza características relevantes o simplemente correlaciones falsas.
* Descubrir posibles fuentes de inequidad determinando si el modelo basa sus predicciones en características sensibles o en características muy correlacionadas con ellas.
* Generar confianza de los usuarios en las decisiones de tu modelo mediante explicaciones locales que ilustren sus resultados.
* Completar una auditoría normativa de un sistema de IA para validar los modelos y supervisar el impacto de sus decisiones en las personas.

## Conclusión

Todos los componentes del panel de RAI son herramientas prácticas que ayudan a crear modelos de aprendizaje automático menos perjudiciales y más fiables para la sociedad. Contribuyen a prevenir las amenazas a los derechos humanos, la discriminación o exclusión de determinados grupos respecto a oportunidades vitales y el riesgo de daño físico o psicológico. También ayudan a generar confianza en las decisiones del modelo mediante explicaciones locales que ilustran sus resultados. Algunos de los daños potenciales se pueden clasificar como:

- **Asignación**, si, por ejemplo, se favorece un género o grupo étnico frente a otro.
- **Calidad del servicio**. Si entrenas los datos para un escenario concreto, pero la realidad es mucho más compleja, el servicio tendrá un rendimiento deficiente.
- **Estereotipos**. Asociar un grupo determinado con atributos preasignados.
- **Denigración**. Criticar y etiquetar injustamente algo o a alguien.
- **Representación excesiva o insuficiente**. La idea es que cierto grupo no está representado en determinada profesión, y cualquier servicio o función que siga promoviendo esto contribuye al daño.

### Panel de control RAI de Azure
 
[Panel de control RAI de Azure](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) se basa en herramientas de código abierto desarrolladas por destacadas instituciones académicas y organizaciones, entre ellas Microsoft, y son fundamentales para que los científicos de datos y los desarrolladores de IA comprendan mejor el comportamiento de los modelos, descubran problemas indeseables en los modelos de IA y los mitiguen.

- Aprende a usar los distintos componentes consultando la [documentación del panel de control RAI.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Consulta algunos [cuadernos de ejemplo del panel de control RAI](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) para depurar más situaciones de IA responsable en Azure Machine Learning. 
  
---
## 🚀 Desafío 
 
Para evitar que se introduzcan sesgos estadísticos o de datos desde el principio, debemos: 

- contar con personas de diversos orígenes y perspectivas que trabajen en los sistemas 
- invertir en conjuntos de datos que reflejen la diversidad de nuestra sociedad 
- desarrollar mejores métodos para detectar y corregir los sesgos cuando se produzcan 

Piensa en situaciones de la vida real en las que la injusticia sea evidente en la creación y el uso de modelos. ¿Qué más deberíamos tener en cuenta? 

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/)
## Repaso y estudio autónomo 
 
En esta lección, has aprendido algunas herramientas prácticas para incorporar la IA responsable al aprendizaje automático.  

Mira este taller para profundizar en los temas: 

- Panel de control de IA responsable: una solución integral para poner en práctica la IA responsable, de Besmira Nushi y Mehrnoosh Sameki

[![Panel de control de IA responsable: una solución integral para poner en práctica la IA responsable](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Haz clic en la imagen de arriba para ver un video: Panel de control de IA responsable: una solución integral para poner en práctica la IA responsable, de Besmira Nushi y Mehrnoosh Sameki
 
Consulta los siguientes materiales para obtener más información sobre la IA responsable y cómo crear modelos más fiables: 

- Herramientas del panel de control RAI de Microsoft para depurar modelos de aprendizaje automático: [Recursos sobre las herramientas de IA responsable](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Explora el kit de herramientas de IA responsable: [Github](https://github.com/microsoft/responsible-ai-toolbox)

- Centro de recursos de IA responsable de Microsoft: [Recursos sobre IA responsable – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grupo de investigación FATE de Microsoft: [FATE: Equidad, responsabilidad, transparencia y ética en la IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Tarea

[Explora el panel de control RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->