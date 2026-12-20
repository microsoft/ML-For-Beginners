# Introducción al procesamiento del lenguaje natural

En esta lección se ofrece una breve historia y se presentan conceptos importantes del *procesamiento del lenguaje natural*, un subcampo de la *lingüística computacional*.

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Introducción

El PLN, como se conoce comúnmente, es una de las áreas más conocidas en las que se ha aplicado el aprendizaje automático y se ha utilizado en software de producción.

✅ ¿Se te ocurre algún software que uses a diario y que probablemente incorpore PLN? ¿Y tus programas de procesamiento de texto o las aplicaciones móviles que usas habitualmente?

Aprenderás sobre:

- **La idea de los idiomas**. Cómo se desarrollaron los idiomas y cuáles han sido las principales áreas de estudio.
- **Definiciones y conceptos**. También aprenderás definiciones y conceptos sobre cómo procesan texto las computadoras, incluidos el análisis sintáctico, la gramática y la identificación de sustantivos y verbos. En esta lección hay algunas tareas de programación y se presentan varios conceptos importantes que aprenderás a codificar en las próximas lecciones.

## Lingüística computacional

La lingüística computacional es un campo de investigación y desarrollo que lleva muchas décadas estudiando cómo las computadoras pueden trabajar con los idiomas e incluso comprenderlos, traducirlos y comunicarse en ellos. El procesamiento del lenguaje natural (PLN) es un campo relacionado que se centra en cómo las computadoras pueden procesar los idiomas «naturales», es decir, los humanos.

### Ejemplo: dictado en el teléfono

Si alguna vez has dictado algo en tu teléfono en lugar de escribirlo, o le has hecho una pregunta a un asistente virtual, tu voz se convirtió en texto y luego se procesó o se *analizó sintácticamente* a partir del idioma que hablaste. Después, las palabras clave detectadas se procesaron para convertirlas en un formato que el teléfono o el asistente pudiera entender y con el que pudiera actuar.

![comprensión](../../../../translated_images/es/comprehension.619708fc5959b0f6.webp)
> La comprensión lingüística real es difícil! Imagen de [Jen Looper](https://twitter.com/jenlooper)

### ¿Cómo se hace posible esta tecnología?

Esto es posible porque alguien escribió un programa informático para hacerlo. Hace unas décadas, algunos escritores de ciencia ficción predijeron que la gente hablaría principalmente con sus computadoras y que estas siempre entenderían exactamente lo que querían decir. Lamentablemente, resultó ser un problema más difícil de lo que muchos imaginaban y, aunque hoy se entiende mucho mejor, lograr un procesamiento «perfecto» del lenguaje natural sigue planteando importantes desafíos a la hora de comprender el significado de una oración. Es un problema especialmente difícil cuando se trata de entender el humor o detectar emociones como el sarcasmo en una oración.

En este punto, quizá recuerdes las clases de la escuela en las que el profesor explicaba las partes de la gramática de una oración. En algunos países, se enseña gramática y lingüística como una asignatura específica, pero en muchos otros estos temas forman parte del aprendizaje de un idioma: ya sea tu lengua materna en la escuela primaria, donde aprendes (a leer y escribir) y quizá un segundo idioma en la enseñanza secundaria o el instituto. No te preocupes si no eres experto en distinguir los sustantivos de los verbos o los adverbios de los adjetivos!

Si te cuesta entender la diferencia entre el *presente simple* y el *presente progresivo*, no eres el único. A muchas personas les resulta difícil, incluso a quienes hablan un idioma como lengua materna. La buena noticia es que las computadoras son muy buenas para aplicar reglas formales, y aprenderás a escribir código que pueda *analizar sintácticamente* una oración tan bien como una persona. El mayor desafío que abordarás más adelante es comprender el *significado*, y el *sentimiento*, de una oración.

## Requisitos previos

El principal requisito previo para esta lección es poder leer y comprender el idioma en que está escrita. No hay problemas matemáticos ni ecuaciones que resolver. Aunque el autor original escribió esta lección en inglés, también se ha traducido a otros idiomas, así que quizá estés leyendo una traducción. Hay ejemplos que utilizan varios idiomas (para comparar las distintas reglas gramaticales de cada uno). Estos ejemplos *no están* traducidos, pero sí lo está el texto explicativo, por lo que el significado debería quedar claro.

Para las tareas de programación, usarás Python y los ejemplos están escritos en Python 3.8.

En esta sección necesitarás y utilizarás:

- **Conocimientos de Python 3**.  Conocimientos de programación en Python 3; en esta lección se usan entradas, bucles, lectura de archivos y matrices.
- **Visual Studio Code + extensión**. Usaremos Visual Studio Code y su extensión de Python. También puedes utilizar el IDE de Python que prefieras.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) es una biblioteca simplificada de procesamiento de texto para Python. Sigue las instrucciones del sitio de TextBlob para instalarla en tu sistema (e instala también los corpus, como se muestra a continuación):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Consejo: Puedes ejecutar Python directamente en los entornos de VS Code. Consulta la [documentación](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) para obtener más información.

## Hablar con las máquinas

La historia de los intentos por hacer que las computadoras comprendan el lenguaje humano se remonta a varias décadas, y uno de los primeros científicos en considerar el procesamiento del lenguaje natural fue *Alan Turing*.

### La «prueba de Turing»

Cuando Turing investigaba la *inteligencia artificial* en la década de 1950, se planteó si se podía hacer una prueba conversacional entre una persona y una computadora (mediante correspondencia escrita) en la que la persona que participara en la conversación no supiera si estaba conversando con otra persona o con una computadora.

Si, después de conversar durante cierto tiempo, la persona no pudiera determinar si las respuestas provenían de una computadora, ¿podría decirse entonces que la computadora estaba *pensando*?

### La inspiración: «el juego de la imitación»

La idea surgió de un juego de salón llamado *El juego de la imitación* en el que una persona que interroga está sola en una habitación y debe determinar cuál de dos personas (que están en otra habitación) es hombre y cuál es mujer. La persona que interroga puede enviar notas y debe intentar formular preguntas cuyas respuestas escritas revelen el género de la persona misteriosa. Por supuesto, quienes están en la otra habitación intentan engañar a quien interroga respondiendo de forma que lo induzca a error o lo confunda, mientras aparentan contestar con sinceridad.

### Desarrollo de Eliza

En la década de 1960, un científico del MIT llamado *Joseph Weizenbaum* desarrolló [*Eliza*](https://wikipedia.org/wiki/ELIZA), una «terapeuta» informática que hacía preguntas a las personas y daba la impresión de comprender sus respuestas. Sin embargo, aunque Eliza podía analizar sintácticamente una oración e identificar ciertas construcciones gramaticales y palabras clave para ofrecer una respuesta razonable, no podía decirse que *entendiera* la oración. Si se le presentaba a Eliza una oración con el formato "**Estoy** <u>triste</u>», podría reorganizar y sustituir palabras de la oración para formar la respuesta «¿Cuánto tiempo llevas **estando** <u>triste?»</u>". 

Esto daba la impresión de que Eliza había entendido la afirmación y hacía una pregunta relacionada, cuando en realidad cambiaba el tiempo verbal y añadía algunas palabras. Si Eliza no podía identificar una palabra clave para la que tuviera una respuesta, ofrecía en su lugar una respuesta aleatoria que podía servir para muchas afirmaciones distintas. Era fácil engañar a Eliza; por ejemplo, si un usuario escribía: "**Eres** una <u>bicicleta</u>», podría responder: «¿Cuánto tiempo **llevo siendo** una <u>bicicleta</u>?», en vez de dar una respuesta más razonada.

[![Conversando con Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Haz clic en la imagen de arriba para ver un video sobre el programa ELIZA original

> Nota: Puedes leer la descripción original de [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) publicada en 1966 si tienes una cuenta de ACM. También puedes leer sobre Eliza en [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Ejercicio: programar un bot conversacional básico

Un bot conversacional, como Eliza, es un programa que solicita información al usuario y parece entenderla y responder de forma inteligente. A diferencia de Eliza, nuestro bot no tendrá varias reglas que le den la apariencia de mantener una conversación inteligente. En cambio, solo tendrá una capacidad: mantener la conversación en marcha con respuestas aleatorias que podrían servir en casi cualquier conversación sencilla.

### El plan

Pasos para crear un bot conversacional:

1. Imprime instrucciones que expliquen al usuario cómo interactuar con el bot
2. Inicia un bucle
   1. Acepta la entrada del usuario
   2. Si el usuario ha solicitado salir, termina el programa
   3. Procesa la entrada del usuario y determina la respuesta (en este caso, la respuesta se elige al azar de una lista de posibles respuestas genéricas)
   4. Imprime la respuesta
3. vuelve al paso 2

### Crear el bot

Ahora vamos a crear el bot. Empezaremos por definir algunas frases.

1. Crea este bot en Python por tu cuenta con las siguientes respuestas aleatorias:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Aquí tienes un ejemplo de salida que puede servirte de guía (la entrada del usuario aparece en las líneas que empiezan con `>`):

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

    Una posible solución para la tarea es [aquí](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Desafío

Elige uno de los elementos anteriores de «Detente y reflexiona» e intenta implementarlo en código o escribe una solución en papel usando pseudocódigo.

En la próxima lección aprenderás otros métodos para analizar el lenguaje natural y utilizar el aprendizaje automático.

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Repaso y estudio autónomo

Echa un vistazo a las referencias siguientes para ampliar tus conocimientos.

### Referencias

1. Schubert, Lenhart, «Lingüística computacional», *Enciclopedia de Filosofía de Stanford* (Edición de primavera de 2020), Edward N. Zalta (ed.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Universidad de Princeton, «Acerca de WordNet». [WordNet](https://wordnet.princeton.edu/). Universidad de Princeton. 2010. 

## Tarea 

[Busca un bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->