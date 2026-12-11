# Tareas y técnicas comunes del procesamiento del lenguaje natural

Para la mayoría de las tareas de *procesamiento del lenguaje natural*, el texto que se va a procesar debe dividirse, examinarse y sus resultados almacenarse o cotejarse con reglas y conjuntos de datos. Estas tareas permiten al programador deducir el _significado_, la _intención_ o únicamente la _frecuencia_ de términos y palabras en un texto.

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Descubramos las técnicas comunes que se usan para procesar texto. Combinadas con el aprendizaje automático, estas técnicas te ayudan a analizar grandes cantidades de texto de manera eficiente. Sin embargo, antes de aplicar el aprendizaje automático a estas tareas, entendamos los problemas a los que se enfrenta un especialista en PLN.

## Tareas comunes del PLN

Hay distintas maneras de analizar un texto con el que estás trabajando. Puedes realizar ciertas tareas y, mediante ellas, comprender el texto y sacar conclusiones. Normalmente llevas a cabo estas tareas en secuencia.

### Tokenización

Probablemente, lo primero que deben hacer la mayoría de los algoritmos de PLN es dividir el texto en tokens o palabras. Aunque parezca sencillo, tener en cuenta la puntuación y los delimitadores de palabras y oraciones de distintos idiomas puede complicarlo. Quizá tengas que usar varios métodos para determinar las delimitaciones.

![tokenización](../../../../translated_images/es/tokenization.1641a160c66cd2d9.webp)
> Tokenización de una oración de **Orgullo y prejuicio**. Infografía de [Jen Looper](https://twitter.com/jenlooper)

### Representaciones vectoriales

Las [representaciones vectoriales de palabras](https://wikipedia.org/wiki/Word_embedding) son una forma de convertir tus datos de texto a valores numéricos. Las representaciones vectoriales se crean de modo que las palabras con un significado similar, o las palabras que se usan juntas, se agrupen.

![representaciones vectoriales de palabras](../../../../translated_images/es/embedding.2cf8953c4b3101d1.webp)
> «Siento el mayor respeto por sus nervios, son viejos amigos míos». - Representaciones vectoriales de una oración de **Orgullo y prejuicio**. Infografía de [Jen Looper](https://twitter.com/jenlooper)

✅ Prueba [esta interesante herramienta](https://projector.tensorflow.org/) para experimentar con representaciones vectoriales de palabras. Al hacer clic en una palabra se muestran grupos de palabras similares: «toy» se agrupa con «disney», «lego», «playstation» y «console».

### Análisis sintáctico y etiquetado de categorías gramaticales

A cada palabra tokenizada se le puede asignar una categoría gramatical: sustantivo, verbo o adjetivo. La oración `the quick red fox jumped over the lazy brown dog` podría etiquetarse con categorías gramaticales así: fox = sustantivo, jumped = verbo.

![análisis sintáctico](../../../../translated_images/es/parse.d0c5bbe1106eae8f.webp)

> Análisis sintáctico de una oración de **Orgullo y prejuicio**. Infografía de [Jen Looper](https://twitter.com/jenlooper)

El análisis sintáctico consiste en reconocer qué palabras están relacionadas entre sí en una oración; por ejemplo, `the quick red fox jumped` es una secuencia de adjetivo-sustantivo-verbo, separada de la secuencia `lazy brown dog`.  

### Frecuencias de palabras y frases

Un procedimiento útil al analizar un texto extenso consiste en crear un diccionario de cada palabra o frase de interés y registrar con qué frecuencia aparece. La frase `the quick red fox jumped over the lazy brown dog` tiene una frecuencia de palabra de 2 para «the».

Veamos un ejemplo de texto en el que contamos la frecuencia de las palabras. El poema The Winners, de Rudyard Kipling, contiene el siguiente verso:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Como las frecuencias de frases pueden distinguir entre mayúsculas y minúsculas o no, según se requiera, la frase `a friend` tiene una frecuencia de 2, `the` tiene una frecuencia de 6 y `travels` tiene una frecuencia de 2.

### N-gramas

Un texto se puede dividir en secuencias de palabras de una longitud determinada: una palabra (unigrama), dos palabras (bigrama), tres palabras (trigrama) o cualquier cantidad de palabras (n-grama).

Por ejemplo, `the quick red fox jumped over the lazy brown dog` con una puntuación de n-grama de 2 produce los siguientes n-gramas:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Puede ser más fácil visualizarlo como una caja deslizándose sobre la oración. Aquí tienes el ejemplo para n-gramas de 3 palabras; el n-grama aparece en negrita en cada oración:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![ventana deslizante de n-gramas](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Valor del n-grama: 3. Infografía de [Jen Looper](https://twitter.com/jenlooper)

### Extracción de sintagmas nominales

En la mayoría de las oraciones, hay un sustantivo que es el sujeto o el objeto de la oración. En inglés, suele identificarse porque va precedido por «a», «an» o «the». Identificar el sujeto o el objeto de una oración mediante la «extracción del sintagma nominal» es una tarea habitual en el PLN cuando se intenta comprender el significado de una oración.

✅ En la oración «No puedo precisar la hora, ni el lugar, ni la mirada ni las palabras que sentaron las bases. Fue hace demasiado tiempo. Ya estaba en medio de todo antes de darme cuenta de que había empezado», ¿puedes identificar los sintagmas nominales?

En la oración `the quick red fox jumped over the lazy brown dog` hay 2 sintagmas nominales: **quick red fox** y **lazy brown dog**.

### Análisis de sentimientos

Se puede analizar una oración o un texto para determinar su sentimiento, es decir, cuán *positivo* o *negativo* es. El sentimiento se mide según la *polaridad* y la *objetividad/subjetividad*. La polaridad se mide de -1.0 a 1.0 (de negativo a positivo) y de 0.0 a 1.0 (de más objetivo a más subjetivo).

✅ Más adelante aprenderás que hay distintas maneras de determinar el sentimiento mediante aprendizaje automático, pero una forma consiste en tener una lista de palabras y frases clasificadas como positivas o negativas por un experto humano y aplicar ese modelo al texto para calcular una puntuación de polaridad. ¿Ves cómo podría funcionar en algunos casos y no tan bien en otros?

### Flexión

La flexión te permite obtener el singular o el plural de una palabra.

### Lematización

Un *lema* es la raíz o entrada de un conjunto de palabras; por ejemplo, *flew*, *flies* y *flying* tienen como lema el verbo *fly*.

También hay bases de datos útiles a disposición de quienes investigan el PLN, en particular:

### WordNet

[WordNet](https://wordnet.princeton.edu/) es una base de datos de palabras, sinónimos, antónimos y muchos otros detalles de cada palabra en varios idiomas. Es increíblemente útil para crear traducciones, correctores ortográficos o herramientas lingüísticas de cualquier tipo.

## Bibliotecas de PLN

Por suerte, no tienes que crear todas estas técnicas por tu cuenta, ya que hay excelentes bibliotecas de Python disponibles que las hacen mucho más accesibles para los desarrolladores que no se especializan en procesamiento del lenguaje natural o aprendizaje automático. Las próximas lecciones incluyen más ejemplos de estas bibliotecas, pero aquí aprenderás algunos ejemplos útiles que te ayudarán con la siguiente tarea.

### Ejercicio: uso de la biblioteca `TextBlob`

Usemos una biblioteca llamada TextBlob, ya que contiene API útiles para abordar este tipo de tareas. TextBlob «se apoya en los hombros de gigantes de [NLTK](https://nltk.org) y [pattern](https://github.com/clips/pattern), y funciona bien con ambas». Incluye una cantidad considerable de aprendizaje automático en su API.

> Nota: Hay disponible una [guía de inicio rápido](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) útil para TextBlob, recomendada para desarrolladores de Python con experiencia 

Para identificar *sintagmas nominales*, TextBlob ofrece varias opciones de extractores que permiten encontrarlos. 

1. Echa un vistazo a `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > ¿Qué está pasando aquí? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) es «un extractor de sintagmas nominales que usa análisis de constituyentes entrenado con el corpus de entrenamiento ConLL-2000». ConLL-2000 se refiere a la Conferencia sobre Aprendizaje Computacional del Lenguaje Natural de 2000. Cada año, la conferencia organizaba un taller para abordar un problema complejo de PLN y, en 2000, se trató la identificación de grupos nominales. Se entrenó un modelo con el Wall Street Journal, usando «las secciones 15-18 como datos de entrenamiento (211727 tokens) y la sección 20 como datos de prueba (47377 tokens)». Puedes consultar [aquí](https://www.clips.uantwerpen.be/conll2000/chunking/) los procedimientos utilizados y los [resultados](https://ifarm.nl/erikt/research/np-chunking.html).

### Desafío: mejora tu bot con PLN

En la lección anterior, creaste un bot de preguntas y respuestas muy sencillo. Ahora harás que Marvin sea un poco más comprensivo analizando el sentimiento de lo que escribes y mostrando una respuesta que concuerde con ese sentimiento. También tendrás que identificar un `noun_phrase` y preguntar sobre él.

Pasos para crear un bot conversacional mejor:

1. Mostrar instrucciones que indiquen al usuario cómo interactuar con el bot
2. Iniciar un bucle 
   1. Aceptar la entrada del usuario
   2. Si el usuario ha pedido salir, salir
   3. Procesar la entrada del usuario y determinar una respuesta adecuada según el sentimiento
   4. Si se detecta un sintagma nominal en el sentimiento, convertirlo al plural y pedir más información sobre ese tema
   5. Mostrar la respuesta
3. volver al paso 2

Aquí tienes el fragmento de código para determinar el sentimiento usando TextBlob. Ten en cuenta que solo hay cuatro *niveles* de respuesta según el sentimiento (puedes añadir más si quieres):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

Aquí tienes algunos ejemplos de salida para guiarte (la entrada del usuario aparece en las líneas que empiezan con >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

Una posible solución para la tarea está [aquí](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Comprobación de conocimientos

1. ¿Crees que las respuestas comprensivas «engañarían» a alguien y le harían pensar que el bot realmente lo entendió?
2. ¿Hace que el bot sea más «creíble» identificar el sintagma nominal?
3. ¿Por qué sería útil extraer un «sintagma nominal» de una oración?

---

Implementa el bot en la comprobación de conocimientos anterior y pruébalo con un amigo. ¿Puede engañarlo? ¿Puedes hacer que tu bot sea más «creíble»?

## 🚀Desafío

Elige una tarea de la comprobación de conocimientos anterior e intenta implementarla. Prueba el bot con un amigo. ¿Puede engañarlo? ¿Puedes hacer que tu bot sea más «creíble»?

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Repaso y estudio autónomo

En las próximas lecciones aprenderás más sobre el análisis de sentimientos. Investiga esta interesante técnica en artículos como estos de [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Tarea 

[Haz que un bot te responda](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->