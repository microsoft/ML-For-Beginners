# Posdata: Aprendizaje automático en el mundo real


![Resumen del aprendizaje automático en el mundo real en una nota visual](../../../../translated_images/es/ml-realworld.26ee274671615577.webp)
> Nota visual de [Tomomi Imura](https://www.twitter.com/girlie_mac)

En este currículo, has aprendido muchas formas de preparar datos para entrenar y crear modelos de aprendizaje automático. Construiste una serie de modelos clásicos de regresión, agrupamiento, clasificación, procesamiento del lenguaje natural y series temporales. ¡Felicitaciones! Ahora, quizás te preguntes para qué sirve todo esto... ¿cuáles son las aplicaciones de estos modelos en el mundo real?

Aunque la IA, que suele aprovechar el aprendizaje profundo, ha generado mucho interés en la industria, todavía existen aplicaciones valiosas para los modelos clásicos de aprendizaje automático. ¡Incluso podrías usar algunas de estas aplicaciones hoy! En esta lección, explorarás cómo ocho industrias y ámbitos especializados diferentes utilizan estos tipos de modelos para que sus aplicaciones sean más eficaces, confiables, inteligentes y valiosas para los usuarios.

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finanzas

El sector financiero ofrece muchas oportunidades para el aprendizaje automático. Muchos problemas de este ámbito se prestan a ser modelados y resueltos mediante ML.

### Detección de fraude con tarjetas de crédito

Aprendimos sobre el [agrupamiento k-means](../../5-Clustering/2-K-Means/README.md) anteriormente en el curso, pero ¿cómo puede utilizarse para resolver problemas relacionados con el fraude con tarjetas de crédito?

El agrupamiento k-means resulta útil en una técnica de detección de fraude con tarjetas de crédito llamada **detección de valores atípicos**. Los valores atípicos, o las desviaciones en las observaciones de un conjunto de datos, pueden indicarnos si una tarjeta de crédito se está utilizando de manera habitual o si ocurre algo inusual. Como se muestra en el artículo enlazado a continuación, puedes ordenar los datos de tarjetas de crédito mediante un algoritmo de agrupamiento k-means y asignar cada transacción a un grupo según qué tan atípica parezca. Luego, puedes evaluar los grupos de mayor riesgo para distinguir las transacciones fraudulentas de las legítimas.
[Referencia](https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf)

### Gestión patrimonial

En la gestión patrimonial, una persona o empresa administra inversiones en nombre de sus clientes. Su trabajo consiste en mantener y aumentar el patrimonio a largo plazo, por lo que es esencial elegir inversiones que rindan bien.

Una forma de evaluar el rendimiento de una inversión determinada es mediante la regresión estadística. La [regresión lineal](../../2-Regression/1-Tools/README.md) es una herramienta valiosa para entender cómo se desempeña un fondo en relación con algún índice de referencia. También podemos deducir si los resultados de la regresión son estadísticamente significativos o cuánto afectarían las inversiones de un cliente. Incluso podrías ampliar tu análisis mediante una regresión múltiple, en la que se pueden tener en cuenta factores de riesgo adicionales. Para ver un ejemplo de cómo funcionaría esto con un fondo específico, consulta el artículo siguiente sobre la evaluación del rendimiento de fondos mediante regresión.
[Referencia](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Educación

El sector educativo también es un ámbito muy interesante en el que se puede aplicar ML. Hay problemas interesantes que abordar, como detectar trampas en exámenes o ensayos, o gestionar los sesgos, intencionales o no, en el proceso de corrección.

### Predicción del comportamiento estudiantil

[Coursera](https://coursera.com), un proveedor de cursos abiertos en línea, tiene un excelente blog de tecnología donde se analizan muchas decisiones de ingeniería. En este caso práctico, trazaron una línea de regresión para intentar explorar cualquier correlación entre una puntuación NPS (Net Promoter Score) baja y la continuidad o el abandono de un curso.
[Referencia](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Mitigación de sesgos

[Grammarly](https://grammarly.com), un asistente de escritura que detecta errores ortográficos y gramaticales, utiliza sofisticados [sistemas de procesamiento del lenguaje natural](../../6-NLP/README.md) en todos sus productos. Publicaron un interesante caso práctico en su blog de tecnología sobre cómo abordaron los sesgos de género en el aprendizaje automático, que aprendiste en nuestra [lección introductoria sobre equidad](../../1-Introduction/3-fairness/README.md).
[Referencia](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Comercio minorista

El sector minorista definitivamente puede beneficiarse del uso de ML, desde crear una mejor experiencia para los clientes hasta almacenar inventario de manera óptima.

### Personalización de la experiencia del cliente

En Wayfair, una empresa que vende artículos para el hogar, como muebles, ayudar a los clientes a encontrar los productos adecuados para sus gustos y necesidades es fundamental. En este artículo, los ingenieros de la empresa describen cómo usan ML y NLP para «mostrar los resultados adecuados a los clientes». Cabe destacar que su motor de intención de consulta se diseñó para utilizar extracción de entidades, entrenamiento de clasificadores, extracción de atributos y opiniones, y etiquetado de sentimientos en las reseñas de los clientes. Este es un caso clásico de cómo funciona NLP en el comercio minorista en línea.
[Referencia](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Gestión de inventario

Empresas innovadoras y ágiles como [StitchFix](https://stitchfix.com), un servicio de cajas que envía ropa a los consumidores, dependen en gran medida de ML para las recomendaciones y la gestión de inventario. De hecho, sus equipos de estilismo colaboran con sus equipos de comercialización: «uno de nuestros científicos de datos experimentó con un algoritmo genético y lo aplicó a la ropa para predecir qué prenda que aún no existe tendría éxito. Se lo presentamos al equipo de comercialización y ahora pueden utilizarlo como herramienta».
[Referencia](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Atención médica

El sector de la atención médica puede aprovechar ML para optimizar las tareas de investigación y también problemas logísticos, como los reingresos de pacientes o la prevención de la propagación de enfermedades.

### Gestión de ensayos clínicos

La toxicidad en los ensayos clínicos es una preocupación importante para los fabricantes de medicamentos. ¿Cuánta toxicidad es tolerable? En este estudio, el análisis de diversos métodos de ensayos clínicos llevó al desarrollo de un nuevo enfoque para predecir las probabilidades de los resultados de los ensayos clínicos. En concreto, pudieron utilizar un bosque aleatorio para crear un [clasificador](../../4-Classification/README.md) capaz de distinguir entre grupos de medicamentos.
[Referencia](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Gestión de reingresos hospitalarios

La atención hospitalaria es costosa, especialmente cuando los pacientes deben ser readmitidos. Este artículo describe una empresa que utiliza ML para predecir la probabilidad de reingreso mediante algoritmos de [agrupamiento](../../5-Clustering/README.md). Estos grupos ayudan a los analistas a «descubrir grupos de reingresos que podrían compartir una causa común».
[Referencia](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Gestión de enfermedades

La reciente pandemia ha puesto de relieve las formas en que el aprendizaje automático puede ayudar a detener la propagación de enfermedades. En este artículo, reconocerás el uso de ARIMA, curvas logísticas, regresión lineal y SARIMA. «Este trabajo intenta calcular la tasa de propagación de este virus y, por tanto, predecir las muertes, las recuperaciones y los casos confirmados, de modo que pueda ayudarnos a prepararnos mejor y sobrevivir».
[Referencia](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7979218/)

## 🌲 Ecología y tecnología ecológica

La naturaleza y la ecología comprenden muchos sistemas sensibles en los que cobran importancia las interacciones entre los animales y la naturaleza. Es importante poder medir estos sistemas con precisión y actuar adecuadamente si ocurre algo, como un incendio forestal o una disminución de la población animal.

### Gestión forestal

Aprendiste sobre [aprendizaje por refuerzo](../../8-Reinforcement/README.md) en lecciones anteriores. Puede ser muy útil para intentar predecir patrones en la naturaleza. En particular, puede usarse para hacer seguimiento de problemas ecológicos como los incendios forestales y la propagación de especies invasoras. En Canadá, un grupo de investigadores utilizó el aprendizaje por refuerzo para crear modelos de la dinámica de los incendios forestales a partir de imágenes satelitales. Mediante un innovador «proceso de propagación espacial (SSP)», imaginaron un incendio forestal como «el agente en cualquier celda del paisaje». «El conjunto de acciones que el fuego puede realizar desde una ubicación en cualquier momento incluye propagarse hacia el norte, sur, este u oeste, o no propagarse.

Este enfoque invierte la configuración habitual de RL, ya que la dinámica del proceso de decisión de Markov (MDP) correspondiente es una función conocida para la propagación inmediata de los incendios forestales». Lee más sobre los algoritmos clásicos que utilizó este grupo en el enlace siguiente.
[Referencia](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Detección del movimiento de animales

Aunque el aprendizaje profundo ha revolucionado el seguimiento visual de los movimientos de los animales (aquí puedes crear tu propio [rastreador de osos polares](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott)), el ML clásico aún tiene cabida en esta tarea.

Los sensores para rastrear los movimientos de los animales de granja y el IoT utilizan este tipo de procesamiento visual, pero las técnicas más básicas de ML son útiles para preprocesar los datos. Por ejemplo, en este artículo se monitorearon y analizaron las posturas de las ovejas mediante varios algoritmos de clasificación. Quizás reconozcas la curva ROC en la página 335.
[Referencia](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Gestión energética
  
En nuestras lecciones sobre [predicción de series temporales](../../7-TimeSeries/README.md), mencionamos el concepto de parquímetros inteligentes para generar ingresos para una ciudad a partir de la comprensión de la oferta y la demanda. Este artículo analiza en detalle cómo la combinación de agrupamiento, regresión y predicción de series temporales ayudó a predecir el consumo energético futuro en Irlanda a partir de la medición inteligente.
[Referencia](https://www-cdn.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Seguros

El sector de los seguros es otro sector que utiliza ML para construir y optimizar modelos financieros y actuariales viables. 

### Gestión de la volatilidad

MetLife, una aseguradora de vida, explica abiertamente cómo analiza y mitiga la volatilidad en sus modelos financieros. En este artículo notarás visualizaciones de clasificación binaria y ordinal. También descubrirás visualizaciones de predicción.
[Referencia](https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf)

## 🎨 Artes, cultura y literatura

En las artes, por ejemplo en el periodismo, hay muchos problemas interesantes. Detectar noticias falsas es un problema enorme, pues se ha demostrado que estas influyen en la opinión de las personas e incluso pueden derrocar democracias. Los museos también pueden beneficiarse del uso de ML para todo, desde encontrar vínculos entre artefactos hasta planificar recursos.

### Detección de noticias falsas

Detectar noticias falsas se ha convertido en un juego del gato y el ratón en los medios actuales. En este artículo, los investigadores proponen que se puede probar un sistema que combine varias de las técnicas de ML que hemos estudiado y desplegar el mejor modelo: «Este sistema se basa en el procesamiento del lenguaje natural para extraer características de los datos y luego utiliza estas características para entrenar clasificadores de aprendizaje automático, como Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD) y Logistic Regression (LR)».
[Referencia](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Este artículo muestra cómo combinar distintos ámbitos del ML puede producir resultados interesantes que ayuden a detener la propagación de noticias falsas y evitar que causen daños reales; en este caso, el impulso inicial fue la propagación de rumores sobre tratamientos contra la COVID que incitaron a la violencia colectiva.

### ML en museos

Los museos están en el umbral de una revolución de la IA en la que catalogar y digitalizar colecciones y encontrar vínculos entre artefactos resulta cada vez más fácil a medida que avanza la tecnología. Proyectos como [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) ayudan a desentrañar los misterios de colecciones inaccesibles, como los Archivos Vaticanos. Sin embargo, los modelos de ML también benefician el aspecto empresarial de los museos.

Por ejemplo, el Art Institute of Chicago creó modelos para predecir qué interesa al público y cuándo asistirá a las exposiciones. El objetivo es crear experiencias personalizadas y optimizadas para cada visitante cada vez que visita el museo. «Durante el año fiscal 2017, el modelo predijo la asistencia y las entradas con una precisión del 1 por ciento», afirma Andrew Simnick, vicepresidente sénior del Art Institute.
[Referencia](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentación de clientes

Las estrategias de marketing más eficaces se dirigen a los clientes de distintas maneras según diversas agrupaciones. En este artículo se analiza el uso de algoritmos de agrupamiento para respaldar el marketing diferenciado. El marketing diferenciado ayuda a las empresas a mejorar el reconocimiento de marca, llegar a más clientes y ganar más dinero.
[Referencia](https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/)

## 🚀 Desafío

Identifica otro sector que se beneficie de algunas de las técnicas que aprendiste en este currículo y descubre cómo utiliza ML.

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Repaso y estudio autónomo

El equipo de ciencia de datos de Wayfair tiene varios videos interesantes sobre cómo utilizan ML en su empresa. ¡Vale la pena [echarles un vistazo](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Tarea

[Una búsqueda del tesoro de ML](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->