# Crear soluciones de aprendizaje automático con IA responsable
 
![Resumen de la IA responsable en el aprendizaje automático, en una nota visual](../../../../translated_images/es/ml-fairness.ef296ebec6afc98a.webp)
> Nota visual de [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Introducción

En este currículo, empezarás a descubrir cómo el aprendizaje automático influye y puede influir en nuestra vida cotidiana. Incluso ahora, los sistemas y modelos participan en tareas diarias de toma de decisiones, como diagnósticos médicos, aprobaciones de préstamos o detección de fraudes. Por eso, es importante que estos modelos funcionen bien para ofrecer resultados confiables. Al igual que cualquier aplicación de software, los sistemas de IA pueden no cumplir las expectativas o producir resultados no deseados. Por eso es esencial poder comprender y explicar el comportamiento de un modelo de IA. 

Imagina qué puede ocurrir cuando los datos que utilizas para crear estos modelos carecen de ciertos grupos demográficos, como los definidos por raza, género, opinión política o religión, o representan desproporcionadamente a dichos grupos. ¿Qué sucede cuando los resultados del modelo se interpretan de manera que favorecen a algún grupo demográfico? ¿Qué consecuencias tiene esto para la aplicación? Además, ¿qué ocurre cuando el modelo produce un resultado adverso y perjudica a las personas? ¿Quién es responsable del comportamiento de los sistemas de IA? Estas son algunas de las preguntas que exploraremos en este currículo. 

En esta lección, harás lo siguiente: 

- Tomarás conciencia de la importancia de la equidad en el aprendizaje automático y de los daños relacionados con la falta de equidad.
- Te familiarizarás con la práctica de explorar valores atípicos y situaciones inusuales para garantizar la confiabilidad y la seguridad.
- Comprenderás la necesidad de empoderar a todas las personas mediante el diseño de sistemas inclusivos.
- Explorarás la importancia vital de proteger la privacidad y la seguridad de los datos y las personas.
- Verás la importancia de adoptar un enfoque de caja transparente para explicar el comportamiento de los modelos de IA.
- Tendrás presente que la rendición de cuentas es esencial para generar confianza en los sistemas de IA.

## Requisito previo

Como requisito previo, realiza la ruta de aprendizaje «Principios de IA responsable» y mira el siguiente video sobre el tema:

Obtén más información sobre la IA responsable siguiendo esta [ruta de aprendizaje](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![El enfoque de Microsoft respecto a la IA responsable](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Haz clic en la imagen de arriba para ver un video: El enfoque de Microsoft respecto a la IA responsable

## Equidad

Los sistemas de IA deben tratar a todas las personas de manera equitativa y evitar afectar de forma distinta a grupos de personas en situaciones similares. Por ejemplo, cuando los sistemas de IA ofrecen orientación sobre tratamientos médicos, solicitudes de préstamos o empleo, deben hacer las mismas recomendaciones a todas las personas con síntomas, circunstancias económicas o cualificaciones profesionales similares. Todas las personas tenemos sesgos heredados que afectan nuestras decisiones y acciones. Estos sesgos pueden estar presentes en los datos que usamos para entrenar los sistemas de IA. A veces, esta manipulación puede ocurrir sin intención. A menudo es difícil darse cuenta conscientemente de cuándo se está introduciendo un sesgo en los datos. 

**“La falta de equidad”** abarca los impactos negativos, o «daños», que afectan a un grupo de personas, por ejemplo, a quienes se define por su raza, género, edad o discapacidad. Los principales daños relacionados con la falta de equidad se pueden clasificar de la siguiente manera: 

- **Asignación**, por ejemplo, si se favorece un género o grupo étnico por encima de otro.
- **Calidad del servicio**. Si entrenas el modelo con datos de una situación específica, pero la realidad es mucho más compleja, el servicio tendrá un rendimiento deficiente. Por ejemplo, un dispensador de jabón que parecía no poder detectar a las personas de piel oscura. [Referencia](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Denigración**. Criticar y etiquetar injustamente algo o a alguien. Por ejemplo, una tecnología de etiquetado de imágenes etiquetó notoriamente y de forma errónea imágenes de personas de piel oscura como si fueran gorilas.
- **Representación excesiva o insuficiente**. La idea es que un grupo determinado no se ve en cierta profesión, y cualquier servicio o función que siga fomentándolo contribuye al daño.
- **Estereotipos**. Asociar a un grupo determinado con atributos preasignados. Por ejemplo, un sistema de traducción entre inglés y turco puede contener imprecisiones debido a palabras con asociaciones estereotípicas de género.

![traducción al turco](../../../../translated_images/es/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> traducción al turco

![traducción de vuelta al inglés](../../../../translated_images/es/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> traducción de vuelta al inglés

Al diseñar y probar sistemas de IA, debemos asegurarnos de que sean equitativos y no estén programados para tomar decisiones sesgadas o discriminatorias, algo que también está prohibido para las personas. Garantizar la equidad en la IA y el aprendizaje automático sigue siendo un desafío sociotécnico complejo. 

### Confiabilidad y seguridad

Para generar confianza, los sistemas de IA deben ser confiables, seguros y coherentes en condiciones normales e inesperadas. Es importante saber cómo se comportarán los sistemas de IA en diversas situaciones, especialmente en casos atípicos. Al crear soluciones de IA, es necesario centrarse considerablemente en cómo manejar una amplia variedad de circunstancias con las que podrían encontrarse. Por ejemplo, un automóvil autónomo debe dar prioridad absoluta a la seguridad de las personas. Por consiguiente, la IA que controla el automóvil debe tener en cuenta todos los escenarios posibles, como la noche, las tormentas eléctricas o las ventiscas, los niños que cruzan la calle corriendo, las mascotas, las obras viales, etc. La capacidad de un sistema de IA para manejar de forma confiable y segura una amplia gama de condiciones refleja el grado de previsión que el científico de datos o desarrollador de IA tuvo en cuenta durante el diseño o las pruebas del sistema.  

> [🎥 Haz clic aquí para ver un video: Confiabilidad y seguridad en la IA](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inclusión

Los sistemas de IA deben diseñarse para involucrar y empoderar a todas las personas. Al diseñar e implementar sistemas de IA, los científicos de datos y desarrolladores de IA identifican y abordan las posibles barreras del sistema que podrían excluir involuntariamente a algunas personas. Por ejemplo, hay mil millones de personas con discapacidad en todo el mundo. Gracias a los avances de la IA, pueden acceder con mayor facilidad a una amplia variedad de información y oportunidades en su vida diaria. Al abordar las barreras, se crean oportunidades para innovar y desarrollar productos de IA que ofrezcan mejores experiencias y beneficien a todas las personas. 

> [🎥 Haz clic aquí para ver un video: Inclusión en la IA](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Seguridad y privacidad 

Los sistemas de IA deben ser seguros y respetar la privacidad de las personas. Las personas confían menos en los sistemas que ponen en riesgo su privacidad, su información o su vida. Al entrenar modelos de aprendizaje automático, dependemos de los datos para obtener los mejores resultados. Para ello, es necesario tener en cuenta el origen y la integridad de los datos. Por ejemplo, ¿los datos los proporcionaron los usuarios o estaban disponibles públicamente? Además, al trabajar con los datos, es fundamental desarrollar sistemas de IA que puedan proteger la información confidencial y resistir ataques. A medida que la IA se vuelve más común, la protección de la privacidad y la seguridad de la información personal y empresarial importante se vuelve más crítica y compleja. Las cuestiones de privacidad y seguridad de los datos requieren especial atención en la IA, porque el acceso a los datos es esencial para que los sistemas de IA hagan predicciones y tomen decisiones precisas e informadas sobre las personas. 

> [🎥 Haz clic aquí para ver un video: Seguridad en la IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Como sector, hemos logrado avances importantes en privacidad y seguridad, impulsados en gran medida por normativas como el RGPD (Reglamento General de Protección de Datos). 
- Sin embargo, con los sistemas de IA debemos reconocer la tensión entre la necesidad de contar con más datos personales para que los sistemas sean más personalizados y eficaces y la privacidad. 
- Al igual que ocurrió con la aparición de las computadoras conectadas a Internet, también estamos viendo un enorme aumento de los problemas de seguridad relacionados con la IA. 
- Al mismo tiempo, hemos visto que la IA se utiliza para mejorar la seguridad. Por ejemplo, hoy en día la mayoría de los antivirus modernos se basan en heurísticas de IA. 
- Debemos asegurarnos de que nuestros procesos de ciencia de datos se integren armoniosamente con las prácticas más recientes de privacidad y seguridad. 


### Transparencia
Los sistemas de IA deben ser comprensibles. Una parte esencial de la transparencia consiste en explicar el comportamiento de los sistemas de IA y sus componentes. Para comprender mejor los sistemas de IA, las partes interesadas deben entender cómo funcionan y por qué, de modo que puedan identificar posibles problemas de rendimiento, preocupaciones sobre seguridad y privacidad, sesgos, prácticas excluyentes o resultados imprevistos. También creemos que quienes utilizan sistemas de IA deben ser sinceros y transparentes sobre cuándo, por qué y cómo deciden implementarlos, así como sobre las limitaciones de los sistemas que utilizan. Por ejemplo, si un banco usa un sistema de IA para respaldar sus decisiones sobre préstamos a consumidores, es importante examinar los resultados y comprender qué datos influyen en las recomendaciones del sistema. Los gobiernos están empezando a regular la IA en distintos sectores, por lo que los científicos de datos y las organizaciones deben explicar si un sistema de IA cumple los requisitos normativos, especialmente cuando se produce un resultado no deseado. 

> [🎥 Haz clic aquí para ver un video: Transparencia en la IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Como los sistemas de IA son tan complejos, es difícil entender cómo funcionan e interpretar sus resultados. 
- Esta falta de comprensión afecta la manera en que se gestionan, ponen en funcionamiento y documentan estos sistemas. 
- Y, lo que es más importante, esta falta de comprensión afecta las decisiones que se toman a partir de los resultados que producen estos sistemas. 

### Rendición de cuentas 
 
Las personas que diseñan e implementan sistemas de IA deben rendir cuentas por su funcionamiento. La rendición de cuentas es especialmente crucial en tecnologías de uso delicado, como el reconocimiento facial. Recientemente, ha aumentado la demanda de tecnología de reconocimiento facial, sobre todo por parte de organismos encargados de hacer cumplir la ley, que ven su potencial en usos como encontrar a niños desaparecidos. Sin embargo, los gobiernos podrían usar estas tecnologías para poner en riesgo las libertades fundamentales de sus ciudadanos, por ejemplo, al permitir la vigilancia continua de personas específicas. Por lo tanto, los científicos de datos y las organizaciones deben asumir la responsabilidad del impacto de sus sistemas de IA en las personas o la sociedad.

[![Un destacado investigador de IA advierte sobre la vigilancia masiva mediante el reconocimiento facial](../../../../translated_images/es/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Haz clic en la imagen de arriba para ver un video: Advertencias sobre la vigilancia masiva mediante el reconocimiento facial 

En última instancia, una de las preguntas más importantes para nuestra generación —la primera que está llevando la IA a la sociedad— es cómo garantizar que las computadoras sigan rindiendo cuentas a las personas y que quienes las diseñan rindan cuentas ante los demás.

## Evaluación del impacto 

Antes de entrenar un modelo de aprendizaje automático, es importante realizar una evaluación del impacto para comprender el propósito del sistema de IA, el uso previsto, dónde se implementará y quiénes interactuarán con él. Estos aspectos ayudan a los analista(s) o evaluadores del sistema a saber qué factores deben tener en cuenta al identificar posibles riesgos y consecuencias previstas.

A continuación se indican algunos aspectos que se deben considerar al realizar una evaluación del impacto:

* **Impacto adverso en las personas**.  Es fundamental tener en cuenta cualquier restricción o requisito, uso no admitido o limitación conocida que obstaculice el rendimiento del sistema, para garantizar que no se utilice de una manera que pueda perjudicar a las personas.
* **Requisitos de datos**.  Comprender cómo y dónde utilizará los datos el sistema permite a los revisores analizar los requisitos de datos que deberán tener en cuenta, (por ejemplo, las normativas de datos del RGPD o de HIPAA). Además, examina si el origen o la cantidad de datos son suficientes para el entrenamiento.
* **Resumen del impacto**.  Elabora una lista de los posibles daños que podrían derivarse del uso del sistema. A lo largo del ciclo de vida del aprendizaje automático, revisa si los problemas identificados se mitigan o se abordan.
* **Objetivos aplicables** para cada uno de los seis principios fundamentales. Evalúa si se cumplen los objetivos de cada principio y si existen brechas.


## Depuración con IA responsable  

Al igual que la depuración de una aplicación de software, depurar un sistema de IA es un proceso necesario para identificar y resolver problemas en el sistema. Hay muchos factores que pueden hacer que un modelo no funcione como se esperaba o de manera responsable. La mayoría de las métricas tradicionales de rendimiento de modelos son agregados cuantitativos de su rendimiento, que no bastan para analizar cómo un modelo infringe los principios de IA responsable. Además, un modelo de aprendizaje automático es una caja negra, lo que dificulta comprender qué determina sus resultados o explicar por qué comete un error. Más adelante en este curso, aprenderemos a usar el panel de IA responsable para ayudar a depurar sistemas de IA. El panel ofrece a los científicos de datos y desarrolladores de IA una herramienta integral para realizar lo siguiente:

* **Análisis de errores**.  Identificar la distribución de errores del modelo que puede afectar la equidad o la confiabilidad del sistema.
* **Descripción general del modelo**. Descubrir dónde existen disparidades en el rendimiento del modelo entre distintos grupos de datos.
* **Análisis de datos**.  Comprender la distribución de los datos e identificar posibles sesgos en ellos que puedan generar problemas de equidad, inclusión y confiabilidad.
* **Interpretabilidad del modelo**. Comprender qué afecta o influye en las predicciones del modelo. Esto ayuda a explicar su comportamiento, algo importante para la transparencia y la rendición de cuentas.


## 🚀 Desafío 
 
Para evitar que se produzcan daños desde el principio, debemos: 

- contar con personas de distintos orígenes y perspectivas en los equipos que trabajan en los sistemas 
- invertir en conjuntos de datos que reflejen la diversidad de nuestra sociedad 
- desarrollar mejores métodos a lo largo del ciclo de vida del aprendizaje automático para detectar y corregir la IA irresponsable cuando aparezca 

Piensa en situaciones de la vida real en las que la falta de confiabilidad de un modelo sea evidente durante su creación y uso. ¿Qué más deberíamos tener en cuenta? 

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Repaso y estudio autónomo 
 
En esta lección, has aprendido algunos conceptos básicos sobre la equidad y la falta de equidad en el aprendizaje automático.  
 
Mira este taller para profundizar en los temas: 

- En busca de una IA responsable: llevar los principios a la práctica, por Besmira Nushi, Mehrnoosh Sameki y Amit Sharma

[![Responsible AI Toolbox: un marco de código abierto para crear IA responsable](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Haz clic en la imagen de arriba para ver un video: RAI Toolbox: un marco de código abierto para crear IA responsable, a cargo de Besmira Nushi, Mehrnoosh Sameki y Amit Sharma

Además, lee: 

- Centro de recursos de IA responsable de Microsoft: [Recursos de IA responsable – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grupo de investigación FATE de Microsoft: [FATE: equidad, responsabilidad, transparencia y ética en IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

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