# Posdata: aprendizaje automático en el mundo real


![Resumen del aprendizaje automático en el mundo real en una nota visual](../../../../translated_images/es/ml-realworld.26ee274671615577.webp)
> Nota visual de [Tomomi Imura](https://www.twitter.com/girlie_mac)

En este plan de estudios, has aprendido muchas formas de preparar datos para el entrenamiento y crear modelos de aprendizaje automático. Creaste una serie de modelos clásicos de regresión, agrupamiento, clasificación, procesamiento del lenguaje natural y series temporales. ¡Enhorabuena! Ahora quizá te preguntes para qué sirve todo esto... ¿cuáles son las aplicaciones reales de estos modelos?

Aunque la IA, que suele aprovechar el aprendizaje profundo, ha despertado mucho interés en la industria, siguen existiendo aplicaciones valiosas para los modelos clásicos de aprendizaje automático. Puede que incluso uses algunas de estas aplicaciones hoy en día! En esta lección, explorarás cómo ocho industrias y ámbitos especializados diferentes utilizan este tipo de modelos para que sus aplicaciones sean más eficientes, fiables, inteligentes y valiosas para los usuarios.

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finanzas

El sector financiero ofrece muchas oportunidades para el aprendizaje automático. Muchos problemas de este ámbito se prestan a ser modelados y resueltos mediante el aprendizaje automático.

### Detección del fraude con tarjetas de crédito

Aprendimos sobre el [agrupamiento k-means](../../5-Clustering/2-K-Means/README.md) anteriormente en el curso, pero ¿cómo se puede usar para resolver problemas relacionados con el fraude con tarjetas de crédito?

El agrupamiento k-means resulta útil en una técnica de detección del fraude con tarjetas de crédito llamada **detección de valores atípicos**. Los valores atípicos, o las desviaciones en las observaciones de un conjunto de datos, pueden indicarnos si una tarjeta de crédito se está usando de manera habitual o si ocurre algo inusual. Como se muestra en el artículo enlazado a continuación, puedes ordenar los datos de tarjetas de crédito mediante un algoritmo de agrupamiento k-means y asignar cada transacción a un grupo según el grado en que parezca atípica. Después, puedes evaluar los grupos de mayor riesgo para identificar transacciones fraudulentas frente a las legítimas.
[Referencia](https://ijariie.com/manuscript/4783)

### Gestión patrimonial

En la gestión patrimonial, una persona o empresa administra inversiones en nombre de sus clientes. Su trabajo consiste en mantener y aumentar el patrimonio a largo plazo, por lo que es esencial elegir inversiones que tengan un buen rendimiento.

Una forma de evaluar el rendimiento de una inversión específica es mediante la regresión estadística. [La regresión lineal](../../2-Regression/1-Tools/README.md) es una herramienta valiosa para comprender el rendimiento de un fondo en relación con un índice de referencia. También podemos deducir si los resultados de la regresión son estadísticamente significativos o cuánto afectarían a las inversiones de un cliente. Incluso podrías ampliar el análisis usando la regresión múltiple, que permite tener en cuenta factores de riesgo adicionales. Para ver un ejemplo de cómo funcionaría esto con un fondo específico, consulta el siguiente artículo sobre la evaluación del rendimiento de fondos mediante regresión.
[Referencia](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Educación

El sector educativo también es un ámbito muy interesante para aplicar el aprendizaje automático. Hay problemas interesantes que abordar, como detectar trampas en exámenes o ensayos, o gestionar los sesgos, intencionales o no, durante la corrección.

### Predicción del comportamiento de los estudiantes

[Coursera](https://www.coursera.org/), un proveedor de cursos abiertos en línea, tiene un excelente blog de tecnología en el que se analizan muchas decisiones de ingeniería. En este estudio de caso, trazaron una línea de regresión para intentar explorar si existía una correlación entre una puntuación NPS baja (índice de recomendación neta) y la retención o el abandono de cursos.
[Referencia](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Mitigación de sesgos

[Grammarly](https://grammarly.com), un asistente de escritura que revisa errores ortográficos y gramaticales, utiliza sofisticados [sistemas de procesamiento del lenguaje natural](../../6-NLP/README.md) en todos sus productos. Publicaron un interesante estudio de caso en su blog de tecnología sobre cómo abordaron los sesgos de género en el aprendizaje automático, tema que aprendiste en nuestra [lección introductoria sobre equidad](../../1-Introduction/3-fairness/README.md).
[Referencia](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Comercio minorista

El sector minorista puede beneficiarse sin duda del uso del aprendizaje automático, desde crear una mejor experiencia para el cliente hasta gestionar las existencias de forma óptima.

### Personalización de la experiencia del cliente

En Wayfair, una empresa que vende artículos para el hogar, como muebles, ayudar a los clientes a encontrar los productos adecuados para sus gustos y necesidades es primordial. En este artículo, los ingenieros de la empresa describen cómo utilizan el aprendizaje automático y el procesamiento del lenguaje natural para «mostrar los resultados adecuados a los clientes». En particular, su motor de intención de consulta se ha diseñado para usar la extracción de entidades, el entrenamiento de clasificadores, la extracción de atributos y opiniones, y el análisis de sentimientos en las reseñas de los clientes. Este es un caso clásico de cómo funciona el procesamiento del lenguaje natural en el comercio minorista en línea.
[Referencia](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Gestión de inventario

Empresas innovadoras y ágiles como [StitchFix](https://stitchfix.com), un servicio de cajas que envía ropa a los consumidores, dependen en gran medida del aprendizaje automático para las recomendaciones y la gestión de inventario. De hecho, sus equipos de estilismo colaboran con los equipos de comercialización: «uno de nuestros científicos de datos experimentó con un algoritmo genético y lo aplicó a la ropa para predecir qué prenda que aún no existe tendría éxito. Se lo presentamos al equipo de comercialización y ahora pueden usarlo como herramienta».
[Referencia](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Atención sanitaria

El sector sanitario puede aprovechar el aprendizaje automático para optimizar las tareas de investigación y también resolver problemas logísticos, como los reingresos hospitalarios o la propagación de enfermedades.

### Gestión de ensayos clínicos

La toxicidad en los ensayos clínicos es una preocupación importante para los fabricantes de medicamentos. ¿Cuánta toxicidad es tolerable? En este estudio, el análisis de diversos métodos de ensayos clínicos condujo al desarrollo de un nuevo enfoque para predecir las probabilidades de los resultados de los ensayos clínicos. En concreto, pudieron usar un bosque aleatorio para crear un [clasificador](../../4-Classification/README.md) capaz de distinguir entre grupos de medicamentos.
[Referencia](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Gestión de reingresos hospitalarios

La atención hospitalaria es costosa, sobre todo cuando los pacientes tienen que volver a ingresar. Este artículo habla de una empresa que utiliza el aprendizaje automático para predecir la probabilidad de reingreso mediante algoritmos de [agrupamiento](../../5-Clustering/README.md) . Estos grupos ayudan a los analistas a «descubrir grupos de reingresos que podrían compartir una causa común».
[Referencia](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Gestión de enfermedades

Durante la pandemia de COVID-19, los investigadores compararon los modelos SIR, de regresión lineal, de función logística y ARIMA para pronosticar los casos.
[Referencia](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ecología y tecnología verde

La naturaleza y la ecología comprenden muchos sistemas delicados en los que las interacciones entre los animales y la naturaleza cobran protagonismo. Es importante poder medir estos sistemas con precisión y actuar adecuadamente si ocurre algo, como un incendio forestal o una disminución de la población animal.

### Gestión forestal

Aprendiste sobre [el aprendizaje por refuerzo](../../8-Reinforcement/README.md) en lecciones anteriores. Puede ser muy útil para intentar predecir patrones en la naturaleza. En particular, puede utilizarse para hacer un seguimiento de problemas ecológicos, como los incendios forestales y la propagación de especies invasoras. En Canadá, un grupo de investigadores utilizó el aprendizaje por refuerzo para crear modelos de dinámica de incendios forestales a partir de imágenes satelitales. Mediante un innovador «proceso de propagación espacial (SSP)», imaginaron un incendio forestal como «el agente en cualquier celda del paisaje». «El conjunto de acciones que el fuego puede realizar desde una ubicación en cualquier momento incluye propagarse hacia el norte, el sur, el este o el oeste, o no propagarse».

Este enfoque invierte la configuración habitual del aprendizaje por refuerzo, ya que la dinámica del correspondiente proceso de decisión de Markov (MDP) es una función conocida para la propagación inmediata de los incendios forestales». Lee más sobre los algoritmos clásicos que utilizó este grupo en el enlace siguiente.
[Referencia](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Detección del movimiento de animales

Aunque el aprendizaje profundo ha revolucionado el seguimiento visual de los movimientos de los animales (puedes crear tu propio [rastreador de osos polares](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) aquí), el aprendizaje automático clásico sigue teniendo cabida en esta tarea.

Los sensores para seguir los movimientos de los animales de granja y el IoT utilizan este tipo de procesamiento visual, pero las técnicas más básicas de aprendizaje automático son útiles para preprocesar datos. Por ejemplo, en este artículo se supervisaron y analizaron las posturas de las ovejas mediante varios algoritmos de clasificación. Quizá reconozcas la curva ROC en la página 335.
[Referencia](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Gestión de la energía
  
En nuestras lecciones sobre [pronóstico de series temporales](../../7-TimeSeries/README.md), recurrimos al concepto de parquímetros inteligentes para generar ingresos para una ciudad a partir de la comprensión de la oferta y la demanda. Este artículo analiza en detalle cómo se combinaron el agrupamiento, la regresión y el pronóstico de series temporales para ayudar a predecir el consumo energético futuro en Irlanda a partir de medidores inteligentes.
[Referencia](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Seguros

El sector de los seguros es otro ámbito que utiliza el aprendizaje automático para construir y optimizar modelos financieros y actuariales viables. 

### Gestión de la volatilidad

MetLife, una compañía de seguros de vida, explica abiertamente cómo analiza y mitiga la volatilidad en sus modelos financieros. En este artículo verás visualizaciones de clasificación binaria y ordinal. También encontrarás visualizaciones de pronósticos.
[Referencia](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (copia archivada)

## 🎨 Arte, cultura y literatura

En las artes, por ejemplo, en el periodismo, hay muchos problemas interesantes. Detectar noticias falsas es un problema enorme, pues se ha demostrado que influye en la opinión pública e incluso puede derrocar democracias. Los museos también pueden beneficiarse del aprendizaje automático en ámbitos que van desde encontrar vínculos entre objetos hasta planificar recursos.

### Detección de noticias falsas

Detectar noticias falsas se ha convertido en un juego del gato y el ratón en los medios actuales. En este artículo, los investigadores proponen probar un sistema que combine varias de las técnicas de aprendizaje automático que hemos estudiado y desplegar el mejor modelo: «Este sistema se basa en el procesamiento del lenguaje natural para extraer características de los datos; después, estas características se utilizan para entrenar clasificadores de aprendizaje automático, como Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)y Logistic Regression(LR)."
[Referencia](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Este artículo muestra cómo combinar distintos ámbitos del aprendizaje automático puede producir resultados interesantes que ayuden a impedir que las noticias falsas se propaguen y causen daños reales; en este caso, el impulso fue la difusión de rumores sobre tratamientos contra la COVID que incitaron a la violencia colectiva.

### Aprendizaje automático en museos

Los museos están al borde de una revolución de la IA, en la que catalogar y digitalizar colecciones, así como encontrar vínculos entre objetos, resulta cada vez más fácil a medida que avanza la tecnología. Proyectos como [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) ayudan a desvelar los misterios de colecciones inaccesibles, como los Archivos Vaticanos. Pero el aspecto empresarial de los museos también se beneficia de los modelos de aprendizaje automático.

Por ejemplo, el Art Institute of Chicago creó modelos para predecir qué interesa al público y cuándo asistirá a las exposiciones. El objetivo es crear experiencias individualizadas y optimizadas para los visitantes cada vez que acuden al museo. «Durante el año fiscal 2017, el modelo predijo la asistencia y las admisiones con una precisión del 1 %, afirma Andrew Simnick, vicepresidente sénior del Art Institute».
[Referencia](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentación de clientes

Las estrategias de marketing más eficaces se dirigen a los clientes de distintas maneras según diversos grupos. El análisis de conglomerados puede ayudar a identificar grupos de clientes para realizar un marketing más dirigido. Obtén más información en este [resumen del análisis de conglomerados en marketing](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Desafío

Identifica otro sector que se beneficie de algunas de las técnicas que aprendiste en este plan de estudios y descubre cómo utiliza el aprendizaje automático.

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Repaso y estudio independiente

El equipo de ciencia de datos de Wayfair tiene varios videos interesantes sobre cómo utilizan el aprendizaje automático en su empresa. Vale la pena [echarles un vistazo](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Tarea

[Una búsqueda del tesoro de aprendizaje automático](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->