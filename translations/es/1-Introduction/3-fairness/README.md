# Creación de soluciones de aprendizaje automático con IA responsable
 
![Resumen de la IA responsable en el aprendizaje automático en una nota visual](../../../../translated_images/es/ml-fairness.ef296ebec6afc98a.webp)
> Nota visual de [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Introducción

En este plan de estudios, empezarás a descubrir cómo el aprendizaje automático influye y puede influir en nuestra vida cotidiana. Incluso ahora, los sistemas y modelos intervienen en las decisiones que se toman a diario, como los diagnósticos médicos, la aprobación de préstamos o la detección de fraudes. Por eso, es importante que estos modelos funcionen bien y ofrezcan resultados fiables. Como cualquier aplicación de software, los sistemas de IA pueden no cumplir las expectativas o producir resultados indeseables. Por eso es esencial poder comprender y explicar el comportamiento de un modelo de IA. 

Piensa en lo que podría pasar si los datos que utilizas para crear estos modelos carecen de representación de ciertos grupos demográficos, como los definidos por raza, género, opinión política o religión, o si estos grupos están representados de forma desproporcionada. ¿Qué ocurre si se interpreta que los resultados del modelo favorecen a determinados grupos demográficos? ¿Qué consecuencias tiene esto para la aplicación? Además, ¿qué pasa cuando el modelo produce un resultado adverso y perjudica a las personas? ¿Quién es responsable del comportamiento de los sistemas de IA? Estas son algunas de las preguntas que exploraremos en este plan de estudios. 

En esta lección: 

- Tomarás conciencia de la importancia de la equidad en el aprendizaje automático y de los daños relacionados con la falta de equidad.
- Te familiarizarás con la práctica de explorar valores atípicos y situaciones inusuales para garantizar la fiabilidad y la seguridad.
- Comprenderás la necesidad de empoderar a todas las personas mediante el diseño de sistemas inclusivos.
- Explorarás la importancia de proteger la privacidad y la seguridad de los datos y las personas.
- Verás la importancia de adoptar un enfoque de caja de cristal para explicar el comportamiento de los modelos de IA.
- Tendrás presente que la rendición de cuentas es esencial para generar confianza en los sistemas de IA.

## Requisito previo

Como requisito previo, sigue la ruta de aprendizaje «Principios de IA responsable» y mira el siguiente video sobre el tema:

Obtén más información sobre la IA responsable siguiendo esta [ruta de aprendizaje](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![El enfoque de Microsoft para la IA responsable](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Haz clic en la imagen de arriba para ver un video: El enfoque de Microsoft para la IA responsable

## Equidad

Los sistemas de IA deben tratar a todas las personas de manera justa y evitar afectar de forma distinta a grupos de personas similares. Por ejemplo, cuando los sistemas de IA ofrecen recomendaciones sobre tratamientos médicos, solicitudes de préstamos o empleo, deben hacer las mismas recomendaciones a todas las personas con síntomas, circunstancias financieras o cualificaciones profesionales similares. Como seres humanos, todos arrastramos sesgos heredados que influyen en nuestras decisiones y acciones. Estos sesgos pueden estar presentes en los datos que usamos para entrenar sistemas de IA. A veces, esta manipulación puede ocurrir sin intención. A menudo es difícil darse cuenta de forma consciente de que se está introduciendo sesgo en los datos. 

**“La falta de equidad”** abarca los impactos negativos, o «daños», que afectan a un grupo de personas, por ejemplo, uno definido por la raza, el género, la edad o la discapacidad. Los principales daños relacionados con la equidad se pueden clasificar así: 

- **Asignación**, si, por ejemplo, se favorece un género o una etnia por encima de otro.
- **Calidad del servicio**. Si entrenas el modelo con datos de una situación específica, pero la realidad es mucho más compleja, el servicio tendrá un rendimiento deficiente. Por ejemplo, un dispensador de jabón que no parecía poder detectar a las personas de piel oscura. [Referencia](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Denigración**. Criticar y etiquetar injustamente algo o a alguien. Por ejemplo, una tecnología de etiquetado de imágenes etiquetó tristemente, de forma incorrecta, imágenes de personas de piel oscura como si fueran gorilas.
- **Representación excesiva o insuficiente**. La idea es que no se vea a cierto grupo en una profesión determinada, y cualquier servicio o función que siga promoviendo esto contribuye al daño.
- **Estereotipos**. Asociar un grupo determinado con atributos preasignados. Por ejemplo, un sistema de traducción entre inglés y turco puede tener imprecisiones debido a palabras con asociaciones estereotipadas relacionadas con el género.

![traducción al turco](../../../../translated_images/es/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> traducción al turco

![traducción de vuelta al inglés](../../../../translated_images/es/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> traducción de vuelta al inglés

Al diseñar y probar sistemas de IA, debemos asegurarnos de que sean equitativos y no estén programados para tomar decisiones sesgadas o discriminatorias, algo que también está prohibido para los seres humanos. Garantizar la equidad en la IA y el aprendizaje automático sigue siendo un complejo desafío sociotécnico. 

### Fiabilidad y seguridad

Para generar confianza, los sistemas de IA deben ser fiables, seguros y coherentes en condiciones normales e inesperadas. Es importante saber cómo se comportarán los sistemas de IA en diversas situaciones, sobre todo ante valores atípicos. Al crear soluciones de IA, es necesario centrarse considerablemente en cómo manejar una amplia variedad de circunstancias que podrían presentarse. Por ejemplo, un automóvil autónomo debe priorizar la seguridad de las personas. Por lo tanto, la IA que controla el automóvil debe tener en cuenta todos los escenarios posibles, como la noche, las tormentas eléctricas o las ventiscas, los niños que cruzan corriendo la calle, las mascotas, las obras viales, etc. La capacidad de un sistema de IA para manejar de manera fiable y segura una amplia variedad de condiciones refleja cuánto previó el científico de datos o desarrollador de IA durante el diseño o las pruebas del sistema.  

> [🎥 Haz clic aquí para ver un video: Fiabilidad y seguridad en la IA](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inclusividad

Los sistemas de IA deben diseñarse para involucrar y empoderar a todas las personas. Al diseñar e implementar sistemas de IA, los científicos de datos y desarrolladores de IA identifican y eliminan las posibles barreras del sistema que podrían excluir involuntariamente a algunas personas. Por ejemplo, hay 1000 millones de personas con discapacidad en todo el mundo. Gracias a los avances de la IA, pueden acceder con mayor facilidad a una amplia variedad de información y oportunidades en su vida cotidiana. Al eliminar las barreras, se crean oportunidades para innovar y desarrollar productos de IA que ofrecen mejores experiencias y benefician a todos. 

> [🎥 Haz clic aquí para ver un video: Inclusividad en la IA](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Seguridad y privacidad 

Los sistemas de IA deben ser seguros y respetar la privacidad de las personas. La gente confía menos en los sistemas que ponen en riesgo su privacidad, su información o su vida. Al entrenar modelos de aprendizaje automático, dependemos de los datos para obtener los mejores resultados. Para ello, debemos tener en cuenta el origen y la integridad de los datos. Por ejemplo, ¿los datos los proporcionaron los usuarios o estaban disponibles públicamente? Además, al trabajar con los datos, es fundamental desarrollar sistemas de IA que protejan la información confidencial y resistan los ataques. A medida que la IA se generaliza, proteger la privacidad y garantizar la seguridad de la información personal y empresarial importante se vuelve cada vez más crucial y complejo. Los problemas de privacidad y seguridad de los datos requieren una atención especialmente cuidadosa en el caso de la IA, porque el acceso a los datos es esencial para que los sistemas de IA hagan predicciones y tomen decisiones precisas e informadas sobre las personas. 

> [🎥 Haz clic aquí para ver un video: Seguridad en la IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Como sector, hemos logrado avances importantes en privacidad y seguridad, impulsados en gran medida por normativas como el RGPD (Reglamento General de Protección de Datos). 
- Sin embargo, con los sistemas de IA debemos reconocer la tensión entre la necesidad de disponer de más datos personales para que los sistemas sean más personalizados y eficaces, y la privacidad. 
- Al igual que ocurrió con la llegada de las computadoras conectadas a Internet, también estamos viendo un enorme aumento de los problemas de seguridad relacionados con la IA. 
- Al mismo tiempo, hemos visto que se utiliza la IA para mejorar la seguridad. Por ejemplo, hoy en día la mayoría de los antivirus modernos se basan en heurísticas de IA. 
- Debemos asegurarnos de que nuestros procesos de ciencia de datos se integren armoniosamente con las prácticas más recientes de privacidad y seguridad. 


### Transparencia
Los sistemas de IA deben ser comprensibles. Una parte fundamental de la transparencia consiste en explicar el comportamiento de los sistemas de IA y sus componentes. Para comprender mejor los sistemas de IA, es necesario que las partes interesadas entiendan cómo y por qué funcionan, de modo que puedan identificar posibles problemas de rendimiento, cuestiones de seguridad y privacidad, sesgos, prácticas excluyentes o resultados imprevistos. También creemos que quienes utilizan sistemas de IA deben ser sinceros y transparentes sobre cuándo, por qué y cómo deciden implementarlos, así como sobre las limitaciones de los sistemas que utilizan. Por ejemplo, si un banco utiliza un sistema de IA para respaldar sus decisiones sobre préstamos a consumidores, es importante examinar los resultados y entender qué datos influyen en las recomendaciones del sistema. Los gobiernos están empezando a regular la IA en distintos sectores, por lo que los científicos de datos y las organizaciones deben explicar si un sistema de IA cumple los requisitos normativos, sobre todo cuando se produce un resultado indeseable. 

> [🎥 Haz clic aquí para ver un video: Transparencia en la IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Como los sistemas de IA son tan complejos, es difícil entender cómo funcionan e interpretar los resultados. 
- Esta falta de comprensión afecta a la forma en que se gestionan, ponen en funcionamiento y documentan estos sistemas. 
- Y, lo que es más importante, esta falta de comprensión afecta a las decisiones que se toman a partir de los resultados que producen estos sistemas. 

### Rendición de cuentas 
 
Las personas que diseñan e implementan sistemas de IA deben rendir cuentas por el funcionamiento de dichos sistemas. La rendición de cuentas es especialmente crucial en tecnologías de uso sensible, como el reconocimiento facial. Recientemente, ha aumentado la demanda de tecnología de reconocimiento facial, en especial por parte de las fuerzas del orden, que ven el potencial de esta tecnología en aplicaciones como la búsqueda de niños desaparecidos. Sin embargo, los gobiernos podrían utilizar estas tecnologías para poner en riesgo las libertades fundamentales de sus ciudadanos, por ejemplo, permitiendo la vigilancia continua de personas concretas. Por lo tanto, los científicos de datos y las organizaciones deben responsabilizarse del impacto de sus sistemas de IA en las personas y la sociedad.

[![Un destacado investigador de IA advierte sobre la vigilancia masiva mediante el reconocimiento facial](../../../../translated_images/es/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Haz clic en la imagen de arriba para ver un video: Advertencias sobre la vigilancia masiva mediante el reconocimiento facial 

En definitiva, una de las preguntas más importantes para nuestra generación —la primera que está incorporando la IA a la sociedad— es cómo garantizar que las computadoras sigan rindiendo cuentas ante las personas y que quienes las diseñan rindan cuentas ante los demás.

## Evaluación del impacto 

Antes de entrenar un modelo de aprendizaje automático, es importante realizar una evaluación del impacto para comprender el propósito del sistema de IA, cuál es el uso previsto, dónde se implementará y quiénes interactuarán con el sistema. Esto ayuda a los revisor(es) o evaluadores del sistema a saber qué factores deben tener en cuenta al identificar posibles riesgos y consecuencias previstas.

Las siguientes son áreas que se deben tener en cuenta al realizar una evaluación del impacto:

* **Impacto adverso en las personas**.  Es fundamental tener presentes las restricciones o los requisitos, los usos no admitidos y las limitaciones conocidas que dificultan el rendimiento del sistema, para garantizar que no se utilice de una manera que pueda perjudicar a las personas.
* **Requisitos de datos**.  Comprender cómo y dónde utilizará los datos el sistema permite a los revisores explorar los requisitos de datos que deben tener en cuenta, (por ejemplo, las normativas de datos del RGPD o HIPAA). Además, examina si el origen o la cantidad de datos son suficientes para el entrenamiento.
* **Resumen del impacto**.  Recopila una lista de los posibles daños que podrían derivarse del uso del sistema. A lo largo del ciclo de vida del aprendizaje automático, revisa si los problemas identificados se han mitigado o abordado.
* **Objetivos aplicables** para cada uno de los seis principios fundamentales. Evalúa si se cumplen los objetivos de cada principio y si existe alguna deficiencia.


## Depuración con IA responsable  

Al igual que la depuración de una aplicación de software, depurar un sistema de IA es un proceso necesario para identificar y resolver problemas en el sistema. Hay muchos factores que pueden hacer que un modelo no funcione como se esperaba o de manera responsable. La mayoría de las métricas tradicionales de rendimiento de modelos son agregados cuantitativos del rendimiento de un modelo, que no bastan para analizar cómo un modelo infringe los principios de IA responsable. Además, un modelo de aprendizaje automático es una caja negra, lo que dificulta entender qué determina sus resultados o explicarlos cuando se equivoca. Más adelante en este curso aprenderemos a usar el panel de IA responsable para ayudar a depurar sistemas de IA. El panel ofrece una herramienta integral para que los científicos de datos y desarrolladores de IA realicen lo siguiente:

* **Análisis de errores**.  Identificar la distribución de errores del modelo que puede afectar a la equidad o fiabilidad del sistema.
* **Resumen del modelo**. Descubrir dónde existen disparidades en el rendimiento del modelo entre cohortes de datos.
* **Análisis de datos**.  Comprender la distribución de los datos e identificar posibles sesgos que puedan provocar problemas de equidad, inclusividad y fiabilidad.
* **Interpretabilidad del modelo**. Entender qué afecta o influye en las predicciones del modelo. Esto ayuda a explicar el comportamiento del modelo, algo importante para la transparencia y la rendición de cuentas.


## 🚀 Desafío 
 
Para evitar que se produzcan daños desde el principio, debemos: 

- contar con personas de diversos orígenes y perspectivas entre quienes trabajan en los sistemas 
- invertir en conjuntos de datos que reflejen la diversidad de nuestra sociedad 
- desarrollar mejores métodos a lo largo del ciclo de vida del aprendizaje automático para detectar y corregir la IA irresponsable cuando se produzca 

Piensa en situaciones de la vida real en las que se evidencie la falta de fiabilidad de un modelo durante su creación y uso. ¿Qué más debemos tener en cuenta? 

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Repaso y estudio autónomo 
 
En esta lección, has aprendido algunos conceptos básicos sobre la equidad y la falta de equidad en el aprendizaje automático.  
 
Mira este taller para profundizar en los temas: 

- En busca de una IA responsable: de los principios a la práctica, de Besmira Nushi, Mehrnoosh Sameki y Amit Sharma

[![Caja de herramientas de IA responsable: un marco de código abierto para crear IA responsable](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Haz clic en la imagen de arriba para ver un video: Caja de herramientas de IA responsable: un marco de código abierto para crear IA responsable, de Besmira Nushi, Mehrnoosh Sameki y Amit Sharma

Además, lee: 

- Centro de recursos de IA responsable de Microsoft: [Recursos de IA responsable – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grupo de investigación FATE de Microsoft: [FATE: equidad, rendición de cuentas, transparencia y ética en la IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Repositorio de Responsible AI Toolbox en GitHub](https://github.com/microsoft/responsible-ai-toolbox)

Lee sobre las herramientas de Azure Machine Learning para garantizar la equidad:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Tarea

[Explora RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->