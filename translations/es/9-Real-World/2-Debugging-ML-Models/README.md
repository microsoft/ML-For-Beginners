# Posdata: Depuración de modelos en aprendizaje automático mediante componentes del panel de IA responsable
 

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/)
 
## Introducción

El aprendizaje automático influye en nuestra vida cotidiana. La IA está llegando a algunos de los sistemas más importantes que nos afectan tanto a nivel individual como social, desde la atención médica, las finanzas, la educación y el empleo. Por ejemplo, los sistemas y modelos participan en tareas cotidianas de toma de decisiones, como diagnosticar enfermedades o detectar fraudes. En consecuencia, los avances en IA y su adopción acelerada han venido acompañados de expectativas sociales cambiantes y una regulación cada vez mayor. Constantemente vemos casos en los que los sistemas de IA siguen sin cumplir las expectativas, plantean nuevos desafíos y llevan a los gobiernos a empezar a regular las soluciones de IA. Por eso, es importante analizar estos modelos para ofrecer resultados justos, confiables, inclusivos, transparentes y responsables para todos.

En este plan de estudios, veremos herramientas prácticas que pueden utilizarse para evaluar si un modelo presenta problemas relacionados con la IA responsable. Las técnicas tradicionales de depuración del aprendizaje automático suelen basarse en cálculos cuantitativos, como la precisión agregada o la pérdida de error promedio. Imagina lo que puede ocurrir cuando los datos que utilizas para crear estos modelos no incluyen ciertos grupos demográficos, como los definidos por raza, género, opinión política o religión, o los representan de forma desproporcionada. ¿Y qué ocurre cuando se interpreta que el resultado del modelo favorece a algún grupo demográfico? Esto puede provocar una representación excesiva o insuficiente de estos grupos de características sensibles, lo que genera problemas de equidad, inclusión o confiabilidad en el modelo. Otro factor es que los modelos de aprendizaje automático se consideran cajas negras, lo que dificulta entender y explicar qué determina sus predicciones. Todos estos son desafíos a los que se enfrentan los científicos de datos y los desarrolladores de IA cuando no disponen de herramientas adecuadas para depurar y evaluar la equidad o confiabilidad de un modelo.

En esta lección, aprenderás a depurar tus modelos mediante:

-	**Análisis de errores**: identificar en qué partes de la distribución de los datos el modelo presenta tasas de error elevadas.
-	**Información general del modelo**: realizar análisis comparativos en distintos grupos de datos para descubrir disparidades en las métricas de rendimiento del modelo.
-	**Análisis de datos**: investigar dónde podría haber una representación excesiva o insuficiente de los datos que haga que el modelo favorezca a un grupo demográfico frente a otro.
-	**Importancia de las características**: entender qué características determinan las predicciones del modelo a nivel global o local.

## Requisitos previos

Como requisito previo, consulta el repaso sobre [Herramientas de IA responsable para desarrolladores](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF sobre herramientas de IA responsable](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Análisis de errores

Las métricas tradicionales de rendimiento de los modelos que se utilizan para medir la precisión se basan principalmente en cálculos de predicciones correctas frente a incorrectas. Por ejemplo, considerar que un modelo tiene una precisión del 89 % y una pérdida de error de 0,001 puede indicar un buen rendimiento. Los errores no suelen distribuirse de manera uniforme en el conjunto de datos subyacente. Podrías obtener una puntuación de precisión del 89 % y descubrir, sin embargo, que hay distintas regiones de los datos en las que el modelo falla el 42 % de las veces. Las consecuencias de estos patrones de fallo en ciertos grupos de datos pueden generar problemas de equidad o confiabilidad. Es fundamental entender en qué áreas el modelo funciona bien y en cuáles no. Las regiones de datos en las que hay un gran número de imprecisiones en el modelo podrían corresponder a un grupo demográfico importante.  

![Analizar y depurar los errores del modelo](../../../../translated_images/es/ea-error-distribution.117452e1177c1dd8.webp)

El componente Análisis de errores del panel de RAI ilustra mediante una visualización en árbol cómo se distribuyen los fallos del modelo entre distintos grupos. Esto resulta útil para identificar características o áreas en las que el conjunto de datos presenta una tasa de error elevada. Al observar de dónde provienen la mayoría de las imprecisiones del modelo, puedes empezar a investigar su causa raíz. También puedes crear grupos de datos para analizarlos. Estos grupos ayudan en el proceso de depuración a determinar por qué el rendimiento del modelo es bueno en un grupo, pero deficiente en otro.   

![Análisis de errores](../../../../translated_images/es/ea-error-cohort.6886209ea5d438c4.webp)

Los indicadores visuales del mapa de árbol ayudan a localizar más rápidamente las áreas problemáticas. Por ejemplo, cuanto más intenso sea el tono rojo de un nodo del árbol, mayor será la tasa de error.  

El mapa de calor es otra función de visualización que los usuarios pueden emplear para investigar la tasa de error mediante una o dos características y encontrar factores que contribuyan a los errores del modelo en todo el conjunto de datos o en distintos grupos.

![Mapa de calor de análisis de errores](../../../../translated_images/es/ea-heatmap.8d27185e28cee383.webp)

Usa el análisis de errores cuando necesites:

* Comprender a fondo cómo se distribuyen los fallos del modelo en un conjunto de datos y en varias dimensiones de entrada y características.
* Desglosar las métricas de rendimiento agregadas para descubrir automáticamente grupos con errores y orientar las medidas de mitigación específicas.

## Información general del modelo

Evaluar el rendimiento de un modelo de aprendizaje automático requiere comprender su comportamiento de forma integral. Para ello, se pueden revisar varias métricas, como la tasa de error, la precisión, la exhaustividad, la precisión positiva o el MAE (Error absoluto medio) para encontrar disparidades entre las métricas de rendimiento. Una métrica puede parecer excelente, pero otra puede poner de manifiesto imprecisiones. Además, comparar las métricas entre grupos o en todo el conjunto de datos ayuda a entender en qué casos el modelo funciona bien o no. Esto es especialmente importante para observar el rendimiento del modelo en relación con características sensibles y no sensibles (por ejemplo, la raza, el género o la edad del paciente) y descubrir posibles casos de inequidad en el modelo. Por ejemplo, descubrir que el modelo comete más errores en un grupo que presenta características sensibles puede revelar posibles inequidades.

El componente Información general del modelo del panel de RAI no solo ayuda a analizar las métricas de rendimiento de la representación de datos en un grupo, sino que también permite comparar el comportamiento del modelo en distintos grupos.

![Grupos de datos: información general del modelo en el panel de RAI](../../../../translated_images/es/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

La función de análisis basado en características del componente permite a los usuarios delimitar subgrupos de datos dentro de una característica determinada para identificar anomalías a un nivel granular. Por ejemplo, el panel tiene inteligencia integrada para generar automáticamente grupos según la característica que seleccione el usuario (por ejemplo, *"time_in_hospital < 3"* o *"time_in_hospital >= 7"*). Esto permite aislar una característica concreta de un grupo de datos más grande para determinar si influye de manera decisiva en los resultados erróneos del modelo.

![Grupos de características: información general del modelo en el panel de RAI](../../../../translated_images/es/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

El componente Información general del modelo admite dos clases de métricas de disparidad:

**Disparidad en el rendimiento del modelo**: Estos conjuntos de métricas calculan la disparidad (diferencia) entre los valores de la métrica de rendimiento seleccionada en distintos subgrupos de datos. Estos son algunos ejemplos:

* Disparidad en la tasa de precisión
* Disparidad en la tasa de error
* Disparidad en la precisión positiva
* Disparidad en la exhaustividad
* Disparidad en el error absoluto medio (MAE)

**Disparidad en la tasa de selección**: Esta métrica representa la diferencia en la tasa de selección (predicción favorable) entre subgrupos. Un ejemplo es la disparidad en las tasas de aprobación de préstamos. La tasa de selección es la fracción de puntos de datos de cada clase clasificados como 1 (en una clasificación binaria) o la distribución de los valores de predicción (en una regresión).

## Análisis de datos

> «Si torturas los datos el tiempo suficiente, confesarán cualquier cosa». — Ronald Coase

Esta afirmación parece extrema, pero es cierto que se pueden manipular los datos para respaldar cualquier conclusión. A veces, esta manipulación ocurre sin intención. Como seres humanos, todos tenemos sesgos y, a menudo, es difícil darse cuenta conscientemente de cuándo se están introduciendo sesgos en los datos. Garantizar la equidad en la IA y el aprendizaje automático sigue siendo un desafío complejo. 

Los datos son un enorme punto ciego para las métricas tradicionales de rendimiento de los modelos. Puede que obtengas puntuaciones de precisión altas, pero esto no siempre refleja los sesgos subyacentes que podría haber en tu conjunto de datos. Por ejemplo, si el 27 % de los puestos ejecutivos de una empresa están ocupados por mujeres y el 73 % por hombres, un modelo de IA para anuncios de empleo entrenado con esos datos podría dirigir sus anuncios principalmente a hombres para puestos sénior. Este desequilibrio en los datos sesgó las predicciones del modelo para favorecer a un género. Esto revela un problema de equidad: hay un sesgo de género en el modelo de IA.  

El componente Análisis de datos del panel de RAI ayuda a identificar áreas en las que hay una representación excesiva o insuficiente en el conjunto de datos. Ayuda a los usuarios a diagnosticar la causa raíz de los errores y los problemas de equidad originados por desequilibrios en los datos o por la falta de representación de un grupo determinado. Permite visualizar los conjuntos de datos según los resultados previstos y reales, los grupos de errores y características específicas. A veces, descubrir un grupo de datos infrarrepresentado también permite detectar que el modelo no está aprendiendo bien y, por lo tanto, comete muchas imprecisiones. Un modelo con sesgo en los datos no solo plantea un problema de equidad, sino que también demuestra que no es inclusivo ni confiable.

![Componente Análisis de datos del panel de RAI](../../../../translated_images/es/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Usa el análisis de datos cuando necesites:

* Explorar las estadísticas del conjunto de datos seleccionando distintos filtros para dividir los datos en diferentes dimensiones (también conocidos como grupos).
* Entender la distribución del conjunto de datos entre distintos grupos y grupos de características.
* Determinar si tus conclusiones relacionadas con la equidad, el análisis de errores y la causalidad (obtenidas de otros componentes del panel) se deben a la distribución del conjunto de datos.
* Decidir en qué áreas recopilar más datos para mitigar los errores causados por problemas de representación, ruido en las etiquetas, ruido en las características, sesgo en las etiquetas y factores similares.

## Interpretabilidad del modelo

Los modelos de aprendizaje automático suelen ser cajas negras. Puede ser difícil entender qué características clave de los datos determinan las predicciones de un modelo. Es importante explicar de forma transparente por qué un modelo realiza una predicción determinada. Por ejemplo, si un sistema de IA predice que un paciente con diabetes corre el riesgo de volver a ser hospitalizado en menos de 30 días, debería poder proporcionar los datos que respaldan esa predicción. Contar con indicadores de respaldo basados en datos aporta transparencia y ayuda a médicos y hospitales a tomar decisiones bien fundamentadas. Además, poder explicar por qué un modelo hizo una predicción sobre un paciente permite cumplir con la responsabilidad exigida por las normativas sanitarias. Cuando se usan modelos de aprendizaje automático de maneras que afectan la vida de las personas, es fundamental entender y explicar qué influye en el comportamiento del modelo. La explicabilidad y la interpretabilidad de los modelos ayudan a responder preguntas en situaciones como las siguientes:

* Depuración de modelos: ¿Por qué cometió este error mi modelo? ¿Cómo puedo mejorarlo?
* Colaboración entre personas e IA: ¿Cómo puedo entender y confiar en las decisiones del modelo?
* Cumplimiento normativo: ¿Cumple mi modelo los requisitos legales?

El componente Importancia de las características del panel de RAI te ayuda a depurar y comprender de forma integral cómo realiza predicciones un modelo. También es una herramienta útil para que los profesionales del aprendizaje automático y quienes toman decisiones expliquen y aporten pruebas de qué características influyen en el comportamiento del modelo para cumplir con las normativas. Además, los usuarios pueden explorar explicaciones globales y locales para validar qué características determinan las predicciones del modelo. Las explicaciones globales enumeran las principales características que influyeron en las predicciones generales del modelo. Las explicaciones locales muestran qué características determinaron la predicción del modelo para un caso individual. Evaluar las explicaciones locales también resulta útil para depurar o auditar un caso específico y comprender e interpretar mejor por qué el modelo hizo una predicción correcta o incorrecta. 

![Componente Importancia de las características del panel de RAI](../../../../translated_images/es/9-feature-importance.cd3193b4bba3fd4b.webp)

* Explicaciones globales: por ejemplo, ¿qué características afectan el comportamiento general de un modelo que predice la readmisión hospitalaria de pacientes con diabetes?
* Explicaciones locales: por ejemplo, ¿por qué se predijo que un paciente con diabetes, mayor de 60 años y con hospitalizaciones previas volvería o no al hospital en un plazo de 30 días?

Al examinar el rendimiento de un modelo en distintos grupos durante el proceso de depuración, Importancia de las características muestra el grado de impacto de una característica en cada grupo. Ayuda a revelar anomalías al comparar cuánto influye una característica en las predicciones erróneas del modelo. El componente Importancia de las características puede mostrar qué valores de una característica influyeron positiva o negativamente en el resultado del modelo. Por ejemplo, si el modelo hizo una predicción imprecisa, el componente permite profundizar para identificar qué características o valores de características determinaron esa predicción. Este nivel de detalle no solo ayuda a depurar, sino que también aporta transparencia y responsabilidad en las auditorías. Por último, el componente puede ayudar a identificar problemas de equidad. Por ejemplo, si una característica sensible, como la etnia o el género, influye mucho en las predicciones del modelo, esto podría indicar un sesgo racial o de género.

![Importancia de las características](../../../../translated_images/es/9-features-influence.3ead3d3f68a84029.webp)

Usa la interpretabilidad cuando necesites:

* Determinar qué tan confiables son las predicciones de tu sistema de IA entendiendo qué características son más importantes para realizarlas.
* Abordar la depuración del modelo comprendiéndolo primero e identificando si utiliza características adecuadas o simplemente correlaciones falsas.
* Descubrir posibles fuentes de inequidad entendiendo si el modelo basa sus predicciones en características sensibles o en características muy correlacionadas con ellas.
* Generar confianza en las decisiones del modelo mediante explicaciones locales que ilustren sus resultados.
* Completar una auditoría normativa de un sistema de IA para validar los modelos y supervisar el impacto de sus decisiones en las personas.

## Conclusión

Todos los componentes del panel de RAI son herramientas prácticas que ayudan a crear modelos de aprendizaje automático menos perjudiciales y más confiables para la sociedad. Ayudan a prevenir amenazas a los derechos humanos, la discriminación o exclusión de ciertos grupos de oportunidades vitales, y el riesgo de daños físicos o psicológicos. También ayudan a generar confianza en las decisiones del modelo mediante explicaciones locales que ilustran sus resultados. Algunos de los posibles daños se pueden clasificar de la siguiente manera:

- **Asignación**, por ejemplo, si se favorece un género o una etnia frente a otro.
- **Calidad del servicio**. Si entrenas el modelo para una situación específica, pero la realidad es mucho más compleja, el servicio tendrá un rendimiento deficiente.
- **Estereotipos**. Asociar un grupo determinado con atributos preasignados.
- **Denigración**. Criticar y etiquetar injustamente algo o a alguien.
- **Representación excesiva o insuficiente**. La idea es que un grupo determinado no está representado en una profesión determinada, y cualquier servicio o función que siga promoviendo esto contribuye al daño.

### Panel de RAI de Azure
 
[Panel de RAI de Azure](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) se basa en herramientas de código abierto desarrolladas por instituciones académicas y organizaciones líderes, entre ellas Microsoft, que son fundamentales para que los científicos de datos y los desarrolladores de IA comprendan mejor el comportamiento de los modelos, descubran problemas no deseados en los modelos de IA y los mitiguen.

- Aprende a usar los distintos componentes consultando la [documentación.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Consulta algunos [cuadernos de ejemplo](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) para depurar más escenarios de IA responsable en Azure Machine Learning. 
  
---
## 🚀 Desafío 
 
Para evitar que se introduzcan sesgos estadísticos o de datos desde el principio, debemos: 

- contar con personas de diversos orígenes y perspectivas trabajando en los sistemas 
- invertir en conjuntos de datos que reflejen la diversidad de nuestra sociedad 
- desarrollar mejores métodos para detectar y corregir los sesgos cuando se produzcan 

Piensa en situaciones de la vida real en las que la injusticia sea evidente al crear y utilizar modelos. ¿Qué más deberíamos tener en cuenta? 

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/)
## Repaso y estudio autónomo 
 
En esta lección, has aprendido algunas herramientas prácticas para incorporar la IA responsable al aprendizaje automático.  

Mira este taller para profundizar en los temas: 

- Panel de IA responsable: una solución integral para poner en práctica la RAI, a cargo de Besmira Nushi y Mehrnoosh Sameki

[![Panel de IA responsable: una solución integral para poner en práctica la RAI](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Haz clic en la imagen de arriba para ver el video: Panel de IA responsable: una solución integral para poner en práctica la RAI, a cargo de Besmira Nushi y Mehrnoosh Sameki
 
Consulta los siguientes materiales para obtener más información sobre la IA responsable y cómo crear modelos más confiables: 

- Herramientas del panel de RAI de Microsoft para depurar modelos de ML: [Recursos sobre herramientas de IA responsable](https://aka.ms/rai-dashboard)

- Explora el conjunto de herramientas de IA responsable: [Github](https://github.com/microsoft/responsible-ai-toolbox)

- Centro de recursos de RAI de Microsoft: [Recursos de IA responsable – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grupo de investigación FATE de Microsoft: [FATE: equidad, responsabilidad, transparencia y ética en la IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Tarea

[Explora el panel de RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->