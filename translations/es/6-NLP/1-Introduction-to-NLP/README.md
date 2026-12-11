# Introducción al procesamiento del lenguaje natural

Esta lección abarca una breve historia y conceptos importantes de *procesamiento del lenguaje natural*, un subcampo de *lingüística computacional*.

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Introducción

El PLN, como se conoce comúnmente, es una de las áreas más conocidas en las que el aprendizaje automático se ha aplicado y utilizado en software de producción.

✅ ¿Se te ocurre algún software que uses a diario y que probablemente tenga alguna funcionalidad de PLN integrada? ¿Qué hay de tus programas de procesamiento de texto o aplicaciones móviles que usas habitualmente?

Aprenderás sobre:

- **La idea de los idiomas**. Cómo se desarrollaron los idiomas y cuáles han sido las principales áreas de estudio.
- **Definición y conceptos**. También aprenderás definiciones y conceptos sobre cómo las computadoras procesan texto, incluidos el análisis sintáctico, la gramática y la identificación de sustantivos y verbos. Hay algunas tareas de programación en esta lección y se presentan varios conceptos importantes que aprenderás a programar más adelante, en las próximas lecciones.

## Lingüística computacional

La lingüística computacional es un área de investigación y desarrollo de varias décadas que estudia cómo las computadoras pueden trabajar con los idiomas e incluso comprenderlos, traducirlos y comunicarse en ellos. El procesamiento del lenguaje natural (PLN) es un campo relacionado que se centra en cómo las computadoras pueden procesar idiomas «naturales» o humanos.

### Ejemplo: dictado en el teléfono

Si alguna vez has dictado algo a tu teléfono en lugar de escribirlo o le has hecho una pregunta a un asistente virtual, tu voz se convirtió a formato de texto y luego se procesó o *analizó* a partir del idioma que hablaste. Luego, las palabras clave detectadas se procesaron en un formato que el teléfono o el asistente pudiera entender y con el que pudiera actuar.

![comprensión](../../../../translated_images/es/comprehension.619708fc5959b0f6.webp)
> La comprensión lingüística real es difícil! Imagen de [Jen Looper](https://twitter.com/jenlooper)

### ¿Cómo se hace posible esta tecnología?

Esto es posible porque alguien escribió un programa informático para hacerlo. Hace unas décadas, algunos escritores de ciencia ficción predijeron que la gente hablaría principalmente con sus computadoras y que estas siempre entenderían exactamente lo que querían decir. Lamentablemente, resultó ser un problema más difícil de lo que muchos imaginaban y, aunque hoy se comprende mucho mejor, existen desafíos importantes para lograr un procesamiento «perfecto» del lenguaje natural cuando se trata de entender el significado de una oración. Es un problema particularmente difícil comprender el humor o detectar emociones como el sarcasmo en una oración.

A estas alturas, quizá recuerdes las clases de la escuela en las que el profesor explicaba las partes de la gramática de una oración. En algunos países, se enseña gramática y lingüística como una asignatura específica, pero en muchos estos temas forman parte del aprendizaje de un idioma: ya sea tu primera lengua en la escuela primaria (aprender a leer y escribir) y quizá un segundo idioma en secundaria o bachillerato. No te preocupes si no eres experto en distinguir sustantivos de verbos o adverbios de adjetivos!

Si te cuesta distinguir entre el *presente simple* y el *presente progresivo*, no estás solo. Esto es algo difícil para muchas personas, incluso para hablantes nativos de un idioma. La buena noticia es que las computadoras son muy buenas aplicando reglas formales, y aprenderás a escribir código que pueda *analizar sintácticamente* una oración tan bien como una persona. El mayor desafío que examinarás más adelante es comprender el *significado*, y el *sentimiento*, de una oración.

## Requisitos previos

Para esta lección, el principal requisito previo es poder leer y comprender el idioma de esta lección. No hay problemas matemáticos ni ecuaciones que resolver. Aunque el autor original escribió esta lección en inglés, también está traducida a otros idiomas, así que podrías estar leyendo una traducción. Hay ejemplos en los que se utilizan varios idiomas diferentes (para comparar las distintas reglas gramaticales de los idiomas). Estos *no* se traducen, pero sí el texto explicativo, por lo que el significado debería quedar claro.

Para las tareas de programación, usarás Python y los ejemplos utilizan Python 3.8.

En esta sección, necesitarás y utilizarás:

- **Comprensión de Python 3**.  Comprensión del lenguaje de programación Python 3; en esta lección se utilizan entradas, bucles, lectura de archivos y matrices.
- **Visual Studio Code + extensión**. Usaremos Visual Studio Code y su extensión de Python. También puedes usar el IDE de Python que prefieras.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) es una biblioteca simplificada de procesamiento de texto para Python. Sigue las instrucciones del sitio de TextBlob para instalarla en tu sistema (instalar también los corpus, como se muestra a continuación):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Consejo: Puedes ejecutar Python directamente en los entornos de VS Code. Consulta la [documentación](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) para obtener más información.

## Hablar con máquinas

La historia de los intentos por hacer que las computadoras comprendan el lenguaje humano se remonta a décadas atrás, y uno de los primeros científicos en considerar el procesamiento del lenguaje natural fue *Alan Turing*.

### La «prueba de Turing»

Cuando Turing investigaba *inteligencia artificial* en la década de 1950, se planteó si se podía someter a un humano y a una computadora a una prueba conversacional (mediante correspondencia escrita) en la que el humano que participaba en la conversación no supiera si estaba conversando con otra persona o con una computadora.

Si, después de una conversación de cierta duración, el humano no podía determinar si las respuestas procedían o no de una computadora, ¿podría decirse entonces que la computadora estaba *pensando*?

### La inspiración: «el juego de imitación»

La idea surgió de un juego de salón llamado *El juego de imitación* en el que un interrogador está solo en una habitación y tiene la tarea de determinar cuál de dos personas (en otra habitación) son hombre y mujer, respectivamente. El interrogador puede enviar notas y debe intentar pensar en preguntas cuyas respuestas escritas revelen el género de la persona misteriosa. Por supuesto, los participantes de la otra habitación intentan engañar al interrogador respondiendo de manera que lo induzcan a error o lo confundan, y al mismo tiempo aparenten contestar con sinceridad.

### Desarrollo de Eliza

En la década de 1960, un científico del MIT llamado *Joseph Weizenbaum* desarrolló [*Eliza*](https://wikipedia.org/wiki/ELIZA), una «terapeuta» informática que hacía preguntas a la persona y daba la impresión de comprender sus respuestas. Sin embargo, aunque Eliza podía analizar sintácticamente una oración e identificar ciertas estructuras gramaticales y palabras clave para dar una respuesta razonable, no se podía decir que *comprendiera* la oración. Si a Eliza se le presentaba una oración con el formato "**Estoy** <u>triste</u>», podría reorganizar y sustituir palabras de la oración para formar la respuesta «¿Cuánto tiempo llevas **sintiéndote** <u>triste</u>". 

Esto daba la impresión de que Eliza había entendido la afirmación y hacía una pregunta de seguimiento, cuando en realidad cambiaba el tiempo verbal y añadía algunas palabras. Si Eliza no podía identificar una palabra clave para la que tuviera una respuesta, en su lugar daba una respuesta aleatoria que podía aplicarse a muchas afirmaciones diferentes. Era fácil engañar a Eliza; por ejemplo, si un usuario escribía "**Eres** una <u>bicicleta</u>», podría responder «¿Cuánto tiempo llevo **siendo** una <u>bicicleta</u>?», en lugar de dar una respuesta más razonada.

[![Conversando con Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Haz clic en la imagen de arriba para ver un video sobre el programa ELIZA original

> Nota: Puedes leer la descripción original de [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) publicada en 1966 si tienes una cuenta de ACM. Como alternativa, lee sobre Eliza en [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Ejercicio: programar un bot conversacional básico

Un bot conversacional, como Eliza, es un programa que solicita información al usuario y parece comprenderla y responder de forma inteligente. A diferencia de Eliza, nuestro bot no tendrá varias reglas que le den la apariencia de mantener una conversación inteligente. En cambio, nuestro bot solo tendrá una capacidad: mantener la conversación con respuestas aleatorias que podrían funcionar en casi cualquier conversación trivial.

### El plan

Los pasos para crear un bot conversacional:

1. Imprime instrucciones para indicarle al usuario cómo interactuar con el bot
2. Inicia un bucle
   1. Acepta la entrada del usuario
   2. Si el usuario ha pedido salir, sal
   3. Procesa la entrada del usuario y determina la respuesta (en este caso, la respuesta es una opción aleatoria de una lista de posibles respuestas genéricas)
   4. Imprime la respuesta
3. vuelve al paso 2

### Crear el bot

Ahora creemos el bot. Empezaremos definiendo algunas frases.

1. Crea este bot tú mismo en Python con las siguientes respuestas aleatorias:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Aquí tienes un ejemplo de salida para orientarte (la entrada del usuario aparece en las líneas que empiezan con `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    Una posible solución a la tarea es [aquí](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Desafío

Elige uno de los elementos anteriores de «detente y reflexiona» e intenta implementarlo en código o escribe una solución en papel usando pseudocódigo.

En la próxima lección, aprenderás otros enfoques para analizar el lenguaje natural y el aprendizaje automático.

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Repaso y estudio autónomo

Echa un vistazo a las referencias siguientes para ampliar la lectura.

### Referencias

1. Schubert, Lenhart, «Lingüística computacional», *The Stanford Encyclopedia of Philosophy* (Edición de primavera de 2020), Edward N. Zalta (ed.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Universidad de Princeton, «Acerca de WordNet». [WordNet](https://wordnet.princeton.edu/). Universidad de Princeton. 2010. 

## Tarea 

[Busca un bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->