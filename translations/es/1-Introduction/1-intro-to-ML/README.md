# Introducción al aprendizaje automático

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![Aprendizaje automático para principiantes: introducción al aprendizaje automático para principiantes](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Haz clic en la imagen de arriba para ver un breve video en el que se explica esta lección.

Te damos la bienvenida a este curso de aprendizaje automático clásico para principiantes! Tanto si eres completamente nuevo en este tema como si tienes experiencia en aprendizaje automático y quieres repasar algún área, nos alegra que te unas! Queremos crear un punto de partida acogedor para tus estudios de aprendizaje automático y nos encantaría evaluar, responder e incorporar tus [comentarios](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Introducción al aprendizaje automático](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Haz clic en la imagen de arriba para ver un video: John Guttag, del MIT, presenta el aprendizaje automático

---
## Primeros pasos con el aprendizaje automático

Antes de comenzar este plan de estudios, debes configurar tu computadora para poder ejecutar cuadernos localmente.

- **Configura tu equipo con estos videos**. Usa los siguientes enlaces para aprender [a instalar Python](https://youtu.be/CXZYvNRIAKM) en tu sistema y [a configurar un editor de texto](https://youtu.be/EU8eayHWoZg) para el desarrollo.
- **Aprende Python**. También se recomienda tener conocimientos básicos de [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), un lenguaje de programación útil para los científicos de datos que usamos en este curso.
- **Aprende Node.js y JavaScript**. También usamos JavaScript algunas veces en este curso para crear aplicaciones web, así que tendrás que tener [node](https://nodejs.org) y [npm](https://www.npmjs.com/) instalados, además de tener [Visual Studio Code](https://code.visualstudio.com/) disponible para el desarrollo con Python y JavaScript.
- **Crea una cuenta de GitHub**. Como nos encontraste aquí en [GitHub](https://github.com), quizá ya tengas una cuenta; si no, crea una y luego haz un fork de este plan de estudios para usarlo por tu cuenta. (También puedes regalarnos una estrella 😊)
- **Explora Scikit-learn**. Familiarízate con [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), un conjunto de bibliotecas de aprendizaje automático que mencionamos en estas lecciones.

---
## ¿Qué es el aprendizaje automático?

El término «aprendizaje automático» es uno de los más populares y utilizados en la actualidad. Es muy probable que hayas oído este término al menos una vez si tienes cierta familiaridad con la tecnología, sin importar en qué ámbito trabajes. Sin embargo, para la mayoría de las personas, los mecanismos del aprendizaje automático son un misterio. Para quienes se inician en el aprendizaje automático, el tema puede resultar abrumador. Por eso, es importante entender qué es realmente el aprendizaje automático y aprender sobre él paso a paso, mediante ejemplos prácticos.

---
## La curva de popularidad

![curva de popularidad del aprendizaje automático](../../../../translated_images/es/hype.07183d711a17aafe.webp)

> Google Trends muestra la reciente «curva de popularidad» del término «aprendizaje automático»

---
## Un universo misterioso

Vivimos en un universo lleno de misterios fascinantes. Grandes científicos como Stephen Hawking, Albert Einstein y muchos otros han dedicado su vida a buscar información significativa que revele los misterios del mundo que nos rodea. Esta es la condición humana del aprendizaje: un niño aprende cosas nuevas y descubre la estructura de su mundo año tras año, mientras crece hasta llegar a la edad adulta.

---
## El cerebro del niño

El cerebro y los sentidos de un niño perciben los hechos de su entorno y aprenden gradualmente los patrones ocultos de la vida, que le ayudan a elaborar reglas lógicas para identificar los patrones aprendidos. El proceso de aprendizaje del cerebro humano hace de los seres humanos las criaturas vivas más sofisticadas de este mundo. Aprender continuamente descubriendo patrones ocultos e innovando a partir de ellos nos permite mejorar cada vez más a lo largo de nuestra vida. Esta capacidad de aprender y evolucionar está relacionada con un concepto llamado [plasticidad cerebral](https://www.simplypsychology.org/brain-plasticity.html). A grandes rasgos, podemos trazar algunas analogías motivadoras entre el proceso de aprendizaje del cerebro humano y los conceptos del aprendizaje automático.

---
## El cerebro humano

El [cerebro humano](https://www.livescience.com/29365-human-brain.html) percibe cosas del mundo real, procesa la información percibida, toma decisiones racionales y realiza ciertas acciones según las circunstancias. A esto lo llamamos comportamiento inteligente. Cuando programamos en una máquina una réplica del proceso de comportamiento inteligente, se denomina inteligencia artificial (IA).

---
## Algo de terminología

Aunque los términos pueden confundirse, el aprendizaje automático (AA) es un subconjunto importante de la inteligencia artificial. **El aprendizaje automático consiste en usar algoritmos especializados para descubrir información significativa y encontrar patrones ocultos en los datos percibidos, a fin de respaldar el proceso racional de toma de decisiones**.

---
## IA, aprendizaje automático y aprendizaje profundo

![IA, aprendizaje automático, aprendizaje profundo, ciencia de datos](../../../../translated_images/es/ai-ml-ds.537ea441b124ebf6.webp)

> Diagrama que muestra las relaciones entre la IA, el aprendizaje automático, el aprendizaje profundo y la ciencia de datos. Infografía de [Jen Looper](https://twitter.com/jenlooper) inspirada en [este gráfico](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Conceptos que veremos

En este plan de estudios, veremos únicamente los conceptos fundamentales del aprendizaje automático que debe conocer quien se inicia en este campo. Abordaremos lo que llamamos «aprendizaje automático clásico», principalmente con Scikit-learn, una excelente biblioteca que muchos estudiantes usan para aprender los conceptos básicos. Para comprender conceptos más amplios de inteligencia artificial o aprendizaje profundo, es indispensable tener sólidos conocimientos fundamentales de aprendizaje automático, y por eso queremos ofrecerlos aquí.

---
## En este curso aprenderás:

- conceptos fundamentales del aprendizaje automático
- la historia del aprendizaje automático
- el aprendizaje automático y la equidad
- técnicas de regresión en aprendizaje automático
- técnicas de clasificación en aprendizaje automático
- técnicas de agrupamiento en aprendizaje automático
- técnicas de procesamiento del lenguaje natural en aprendizaje automático
- técnicas de pronóstico de series temporales en aprendizaje automático
- aprendizaje por refuerzo
- aplicaciones del aprendizaje automático en el mundo real

---
## Lo que no veremos

- aprendizaje profundo
- redes neuronales
- IA

Para que la experiencia de aprendizaje sea mejor, evitaremos las complejidades de las redes neuronales, el «aprendizaje profundo» —la creación de modelos con muchas capas mediante redes neuronales— y la IA, que abordaremos en otro plan de estudios. También ofreceremos próximamente un plan de estudios de ciencia de datos centrado en ese aspecto de este campo más amplio.

---
## ¿Por qué estudiar aprendizaje automático?

Desde la perspectiva de los sistemas, el aprendizaje automático se define como la creación de sistemas automatizados capaces de aprender patrones ocultos a partir de datos para ayudar a tomar decisiones inteligentes.

Esta motivación se inspira, a grandes rasgos, en cómo el cerebro humano aprende ciertas cosas a partir de los datos que percibe del mundo exterior.

✅ Piensa un momento por qué una empresa querría probar estrategias de aprendizaje automático en lugar de crear un motor basado en reglas codificadas de forma fija.

---
## Por qué importa la calidad de los datos

Los datos de alta calidad mejoran el rendimiento del modelo. Los datos deficientes o ruidosos pueden generar predicciones inexactas, incluso al usar algoritmos avanzados de aprendizaje automático.

---
## Aplicaciones del aprendizaje automático

Hoy en día, las aplicaciones del aprendizaje automático están prácticamente en todas partes y son tan omnipresentes como los datos que circulan por nuestras sociedades, generados por nuestros teléfonos inteligentes, dispositivos conectados y otros sistemas. Dado el enorme potencial de los algoritmos de aprendizaje automático más avanzados, los investigadores han explorado su capacidad para resolver problemas de la vida real multidimensionales y multidisciplinarios, con resultados muy positivos.

---
## Ejemplos de aprendizaje automático aplicado

**Puedes usar el aprendizaje automático de muchas maneras**:

- Para predecir la probabilidad de una enfermedad a partir de la historia clínica o los informes médicos de un paciente.
- Para aprovechar los datos meteorológicos y predecir fenómenos climáticos.
- Para comprender el sentimiento expresado en un texto.
- Para detectar noticias falsas y detener la propagación de propaganda.

Las finanzas, la economía, las ciencias de la Tierra, la exploración espacial, la ingeniería biomédica, la ciencia cognitiva e incluso las humanidades han adoptado el aprendizaje automático para resolver los arduos problemas de sus respectivos campos, que requieren procesar grandes cantidades de datos.

---
## Conclusión

El aprendizaje automático automatiza el proceso de descubrimiento de patrones al encontrar información significativa en datos reales o generados. Ha demostrado ser muy valioso, entre otras cosas, en aplicaciones empresariales, sanitarias y financieras.

En un futuro cercano, comprender los fundamentos del aprendizaje automático será imprescindible para las personas de cualquier ámbito, debido a su amplia adopción.

---
# 🚀 Desafío

Dibuja, en papel o con una aplicación en línea como [Excalidraw](https://excalidraw.com/), lo que entiendes sobre las diferencias entre la IA, el aprendizaje automático, el aprendizaje profundo y la ciencia de datos. Añade algunas ideas de problemas que cada una de estas técnicas puede resolver bien.

# [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Repaso y estudio autónomo

Para aprender más sobre cómo trabajar con algoritmos de aprendizaje automático en la nube, sigue esta [ruta de aprendizaje](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Sigue una [ruta de aprendizaje](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) sobre los fundamentos del aprendizaje automático.

---
# Tarea

[Ponte en marcha](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->