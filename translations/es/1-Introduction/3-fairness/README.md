# Creación de soluciones de aprendizaje automático con IA responsable
 
![Resumen de la IA responsable en el aprendizaje automático en una ilustración tipo sketchnote](../../../../translated_images/es/ml-fairness.ef296ebec6afc98a.webp)
> Ilustración tipo sketchnote de [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Introducción

En este plan de estudios, empezarás a descubrir cómo el aprendizaje automático puede influir, y de hecho influye, en nuestra vida cotidiana. Incluso ahora, los sistemas y modelos participan en las decisiones diarias, como los diagnósticos médicos, la aprobación de préstamos o la detección de fraudes. Por eso, es importante que estos modelos funcionen bien para ofrecer resultados confiables. Al igual que cualquier aplicación de software, los sistemas de IA pueden no cumplir las expectativas o producir resultados no deseados. Por eso es esencial poder comprender y explicar el comportamiento de un modelo de IA.

Imagina lo que puede ocurrir cuando los datos que usas para crear estos modelos carecen de determinados grupos demográficos, como los definidos por raza, género, opinión política o religión, o representan de forma desproporcionada a dichos grupos. ¿Qué ocurre cuando se interpreta que el resultado del modelo favorece a algún grupo demográfico? ¿Qué consecuencias tiene para la aplicación? Además, ¿qué ocurre cuando el modelo produce un resultado adverso y perjudica a las personas? ¿Quién es responsable del comportamiento de los sistemas de IA? Estas son algunas de las preguntas que exploraremos en este plan de estudios.

En esta lección:

- Tomarás conciencia de la importancia de la equidad en el aprendizaje automático y de los daños relacionados con la falta de equidad.
- Te familiarizarás con la práctica de explorar valores atípicos y escenarios inusuales para garantizar la confiabilidad y la seguridad.
- Comprenderás la necesidad de empoderar a todas las personas mediante el diseño de sistemas inclusivos.
- Explorarás la importancia de proteger la privacidad y la seguridad de los datos y las personas.
- Verás la importancia de adoptar un enfoque de caja transparente para explicar el comportamiento de los modelos de IA.
- Tendrás presente que la rendición de cuentas es esencial para generar confianza en los sistemas de IA.

## Requisito previo

Como requisito previo, completa la ruta de aprendizaje «Principios de IA responsable» y mira el siguiente video sobre el tema:

Obtén más información sobre la IA responsable siguiendo esta [ruta de aprendizaje](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![El enfoque de Microsoft sobre la IA responsable](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "El enfoque de Microsoft sobre la IA responsable")

> 🎥 Haz clic en la imagen de arriba para ver un video: El enfoque de Microsoft sobre la IA responsable

## Equidad

Los sistemas de IA deben tratar a todas las personas de manera justa y evitar afectar de distintas formas a grupos de personas en situaciones similares. Por ejemplo, cuando los sistemas de IA ofrecen orientación sobre tratamientos médicos, solicitudes de préstamos o empleo, deben hacer las mismas recomendaciones a todas las personas con síntomas, circunstancias financieras o cualificaciones profesionales similares. Como seres humanos, todos arrastramos sesgos heredados que influyen en nuestras decisiones y acciones. Estos sesgos pueden estar presentes en los datos que usamos para entrenar sistemas de IA. A veces, esta manipulación puede ocurrir sin intención. A menudo es difícil saber conscientemente cuándo estamos introduciendo sesgos en los datos.

**La «falta de equidad»** abarca los impactos negativos, o «daños», para un grupo de personas, como los definidos por raza, género, edad o discapacidad. Los principales daños relacionados con la falta de equidad se pueden clasificar así:

- **Asignación**, por ejemplo, cuando se favorece a un género o grupo étnico por encima de otro.
- **Calidad del servicio**. Si entrenas los datos para un escenario específico, pero la realidad es mucho más compleja, el servicio tendrá un rendimiento deficiente. Por ejemplo, un dispensador de jabón que parecía no poder detectar a las personas de piel oscura. [Referencia](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Denigración**. Criticar y etiquetar algo o a alguien de forma injusta. Por ejemplo, una tecnología de etiquetado de imágenes etiquetó notoriamente por error imágenes de personas de piel oscura como si fueran gorilas.
- **Representación excesiva o insuficiente**. La idea es que cierto grupo no esté presente en una profesión determinada, y cualquier servicio o función que siga promoviendo esto contribuye al daño.
- **Estereotipos**. Asociar un grupo determinado con atributos preasignados. Por ejemplo, un sistema de traducción entre inglés y turco puede presentar imprecisiones debido a palabras con asociaciones estereotipadas con el género.

![traducción al turco](../../../../translated_images/es/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> traducción al turco

![traducción de vuelta al inglés](../../../../translated_images/es/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> traducción de vuelta al inglés

Al diseñar y probar sistemas de IA, debemos asegurarnos de que la IA sea equitativa y no esté programada para tomar decisiones sesgadas o discriminatorias, algo que también se prohíbe a los seres humanos. Garantizar la equidad en la IA y el aprendizaje automático sigue siendo un reto sociotécnico complejo.

### Confiabilidad y seguridad

Para generar confianza, los sistemas de IA deben ser confiables, seguros y coherentes en condiciones normales e inesperadas. Es importante saber cómo se comportarán los sistemas de IA en diversas situaciones, especialmente cuando se trate de valores atípicos. Al crear soluciones de IA, es necesario centrarse ampliamente en cómo manejar una gran variedad de circunstancias que estas soluciones podrían encontrar. Por ejemplo, un automóvil autónomo debe priorizar la seguridad de las personas. Por consiguiente, la IA que lo controla debe tener en cuenta todos los escenarios posibles que el automóvil podría encontrar, como la noche, las tormentas eléctricas o de nieve, los niños que corren por la calle, las mascotas, las obras viales, etc. La capacidad de un sistema de IA para manejar de forma confiable y segura una amplia gama de condiciones refleja cuánto anticipó el científico de datos o desarrollador de IA durante el diseño o las pruebas del sistema.

> [🎥 Haz clic aquí para ver un video: Confiabilidad y seguridad en la IA](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inclusividad

Los sistemas de IA deben diseñarse para involucrar y empoderar a todas las personas. Al diseñar e implementar sistemas de IA, los científicos de datos y desarrolladores de IA identifican y abordan posibles barreras en el sistema que podrían excluir involuntariamente a algunas personas. Por ejemplo, hay mil millones de personas con discapacidades en todo el mundo. Gracias a los avances de la IA, pueden acceder con más facilidad a una amplia gama de información y oportunidades en su vida diaria. Al abordar las barreras, se crean oportunidades para innovar y desarrollar productos de IA con mejores experiencias que beneficien a todas las personas.

> [🎥 Haz clic aquí para ver un video: Inclusividad en la IA](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Seguridad y privacidad

Los sistemas de IA deben ser seguros y respetar la privacidad de las personas. La gente confía menos en los sistemas que ponen en riesgo su privacidad, su información o su vida. Al entrenar modelos de aprendizaje automático, dependemos de los datos para obtener los mejores resultados. Para ello, debemos tener en cuenta el origen y la integridad de los datos. Por ejemplo, ¿los datos los proporcionó un usuario o estaban disponibles públicamente? Además, al trabajar con los datos, es crucial desarrollar sistemas de IA que protejan la información confidencial y resistan los ataques. A medida que la IA se generaliza, proteger la privacidad y asegurar la información personal y empresarial importante se vuelve cada vez más crítico y complejo. Las cuestiones de privacidad y seguridad de los datos requieren una atención especialmente cuidadosa en la IA, porque el acceso a los datos es esencial para que los sistemas de IA hagan predicciones y tomen decisiones precisas e informadas sobre las personas.

> [🎥 Haz clic aquí para ver un video: Seguridad en la IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Como sector, hemos logrado avances significativos en materia de privacidad y seguridad, impulsados en gran medida por normativas como el RGPD (Reglamento General de Protección de Datos).
- Sin embargo, con los sistemas de IA debemos reconocer la tensión entre la necesidad de más datos personales para que los sistemas sean más personalizados y eficaces, y la privacidad.
- Al igual que ocurrió con la aparición de las computadoras conectadas a Internet, también estamos viendo un gran aumento de los problemas de seguridad relacionados con la IA.
- Al mismo tiempo, hemos visto cómo se utiliza la IA para mejorar la seguridad. Por ejemplo, actualmente la mayoría de los analizadores antivirus modernos funcionan con heurísticas de IA.
- Debemos asegurarnos de que nuestros procesos de ciencia de datos se armonicen con las prácticas más recientes de privacidad y seguridad.


### Transparencia
Los sistemas de IA deben ser comprensibles. Una parte fundamental de la transparencia consiste en explicar el comportamiento de los sistemas de IA y sus componentes. Para mejorar la comprensión de los sistemas de IA, las partes interesadas deben entender cómo y por qué funcionan, de modo que puedan identificar posibles problemas de rendimiento, inquietudes sobre seguridad y privacidad, sesgos, prácticas excluyentes o resultados imprevistos. También creemos que quienes usan sistemas de IA deben ser sinceros y comunicar cuándo, por qué y cómo deciden implementarlos, así como las limitaciones de los sistemas que utilizan. Por ejemplo, si un banco usa un sistema de IA para respaldar sus decisiones sobre préstamos a consumidores, es importante examinar los resultados y entender qué datos influyen en las recomendaciones del sistema. Los gobiernos están empezando a regular la IA en distintos sectores, por lo que los científicos de datos y las organizaciones deben explicar si un sistema de IA cumple los requisitos normativos, especialmente cuando se produce un resultado no deseado.

> [🎥 Haz clic aquí para ver un video: Transparencia en la IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Como los sistemas de IA son tan complejos, es difícil entender cómo funcionan e interpretar sus resultados.
- Esta falta de comprensión afecta la forma en que se administran, se ponen en funcionamiento y se documentan estos sistemas.
- Más importante aún, esta falta de comprensión afecta las decisiones que se toman usando los resultados que producen estos sistemas.

### Rendición de cuentas
 
Las personas que diseñan e implementan sistemas de IA deben rendir cuentas por el funcionamiento de sus sistemas. La rendición de cuentas es particularmente crucial en el caso de tecnologías de uso delicado, como el reconocimiento facial. Recientemente, ha aumentado la demanda de tecnología de reconocimiento facial, especialmente por parte de los organismos policiales, que ven su potencial en usos como la búsqueda de niños desaparecidos. Sin embargo, un gobierno podría utilizar estas tecnologías para poner en riesgo las libertades fundamentales de sus ciudadanos, por ejemplo, al permitir la vigilancia continua de personas específicas. Por lo tanto, los científicos de datos y las organizaciones deben responsabilizarse del impacto de sus sistemas de IA en las personas y la sociedad.

[![Un destacado investigador de IA advierte sobre la vigilancia masiva mediante el reconocimiento facial](../../../../translated_images/es/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "El enfoque de Microsoft sobre la IA responsable")

> 🎥 Haz clic en la imagen de arriba para ver un video: Advertencias sobre la vigilancia masiva mediante el reconocimiento facial

En definitiva, una de las preguntas más importantes para nuestra generación, la primera que está incorporando la IA a la sociedad, es cómo garantizar que las computadoras sigan rindiendo cuentas a las personas y que quienes las diseñan rindan cuentas a todas las demás.

## Evaluación de impacto

Antes de entrenar un modelo de aprendizaje automático, es importante realizar una evaluación de impacto para comprender el propósito del sistema de IA; cuál es el uso previsto; dónde se implementará; y quiénes interactuarán con el sistema. Esto ayuda a quienes revisan o prueban el sistema a saber qué factores deben tener en cuenta al identificar posibles riesgos y consecuencias previstas.

Las siguientes son áreas que deben tenerse en cuenta al realizar una evaluación de impacto:

* **Impacto adverso en las personas**. Tener en cuenta cualquier restricción o requisito, uso no admitido o limitación conocida que obstaculice el rendimiento del sistema es fundamental para garantizar que no se utilice de una manera que pueda perjudicar a las personas.
* **Requisitos de datos**. Comprender cómo y dónde usará los datos el sistema permite a quienes lo revisan explorar los requisitos de datos que deben tenerse en cuenta (por ejemplo, las normativas de datos del RGPD o la HIPAA). Además, hay que examinar si el origen o la cantidad de datos son suficientes para el entrenamiento.
* **Resumen del impacto**. Recopilar una lista de los posibles daños que podrían surgir del uso del sistema. A lo largo del ciclo de vida del aprendizaje automático, revisar si se mitigan o abordan los problemas identificados.
* **Objetivos aplicables** a cada uno de los seis principios básicos. Evaluar si se cumplen los objetivos de cada principio y si existen deficiencias.


## Depuración con IA responsable

Al igual que la depuración de una aplicación de software, depurar un sistema de IA es un proceso necesario para identificar y resolver problemas del sistema. Hay muchos factores que pueden hacer que un modelo no funcione como se esperaba o de forma responsable. La mayoría de las métricas tradicionales de rendimiento de modelos son agregados cuantitativos de su rendimiento, que no bastan para analizar cómo un modelo infringe los principios de IA responsable. Además, un modelo de aprendizaje automático es una caja negra, lo que dificulta comprender qué determina sus resultados o explicar por qué comete un error. Más adelante en este curso, aprenderemos a usar el panel de IA responsable para ayudar a depurar sistemas de IA. El panel ofrece una herramienta integral para que los científicos de datos y los desarrolladores de IA realicen lo siguiente:

* **Análisis de errores**. Identificar la distribución de los errores del modelo que puede afectar la equidad o la confiabilidad del sistema.
* **Descripción general del modelo**. Descubrir dónde existen disparidades en el rendimiento del modelo entre los grupos de datos.
* **Análisis de datos**. Comprender la distribución de los datos e identificar posibles sesgos en ellos que podrían ocasionar problemas de equidad, inclusividad y confiabilidad.
* **Interpretabilidad del modelo**. Comprender qué afecta o influye en las predicciones del modelo. Esto ayuda a explicar el comportamiento del modelo, lo cual es importante para la transparencia y la rendición de cuentas.


## 🚀 Desafío
 
Para evitar que se produzcan daños desde el principio, debemos:

- procurar que las personas que trabajan en los sistemas aporten diversos antecedentes y perspectivas
- invertir en conjuntos de datos que reflejen la diversidad de nuestra sociedad
- desarrollar mejores métodos a lo largo del ciclo de vida del aprendizaje automático para detectar y corregir la IA irresponsable cuando se produzca

Piensa en situaciones de la vida real en las que la falta de confiabilidad de un modelo se manifieste claramente durante su creación y uso. ¿Qué más deberíamos tener en cuenta?

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Repaso y estudio autónomo
 
En esta lección, aprendiste algunos conceptos básicos sobre la equidad y la falta de equidad en el aprendizaje automático.
 
Mira este taller para profundizar en los temas:

- En busca de una IA responsable: llevar los principios a la práctica, por Besmira Nushi, Mehrnoosh Sameki y Amit Sharma

[![Caja de herramientas de IA responsable: un marco de código abierto para crear IA responsable](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "Caja de herramientas de IA responsable: un marco de código abierto para crear IA responsable")

> 🎥 Haz clic en la imagen de arriba para ver un video: Caja de herramientas de IA responsable: un marco de código abierto para crear IA responsable, de Besmira Nushi, Mehrnoosh Sameki y Amit Sharma

Además, lee: 

- Centro de recursos de IA responsable de Microsoft: [Recursos de IA responsable – Microsoft AI](https://www.microsoft.com/ai/responsible-ai-resources?activetab=pivot1%3aprimaryr4) 

- Grupo de investigación FATE de Microsoft: [FATE: Equidad, rendición de cuentas, transparencia y ética en la IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

Caja de herramientas RAI: 

- [Repositorio de GitHub de Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Lee sobre las herramientas de Azure Machine Learning para garantizar la equidad:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Tarea

[Explora RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->