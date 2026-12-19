# Tareas y técnicas comunes de procesamiento del lenguaje natural

Para la mayoría de las *tareas de procesamiento del lenguaje natural* el texto que se va a procesar debe desglosarse, examinarse y almacenarse en los resultados o contrastarse con reglas y conjuntos de datos. Estas tareas permiten al programador deducir el _significado_ o la _intención_ o solo la _frecuencia_ de los términos y las palabras de un texto.

## [Cuestionario previo a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Descubramos algunas técnicas comunes que se utilizan para procesar texto. Combinadas con el aprendizaje automático, estas técnicas te ayudan a analizar grandes cantidades de texto de manera eficiente. Sin embargo, antes de aplicar el aprendizaje automático a estas tareas, entendamos los problemas a los que se enfrenta un especialista en PLN.

## Tareas comunes del PLN

Hay distintas maneras de analizar un texto con el que estés trabajando. Puedes realizar varias tareas que te permiten comprender el texto y sacar conclusiones. Por lo general, las llevas a cabo en una secuencia.

### Tokenización

Probablemente, lo primero que deben hacer la mayoría de los algoritmos de PLN es dividir el texto en tokens o palabras. Aunque parezca sencillo, tener en cuenta los signos de puntuación y los delimitadores de palabras y oraciones de distintos idiomas puede complicarlo. Quizás tengas que utilizar varios métodos para determinar las separaciones.

![tokenización](../../../../translated_images/es/tokenization.1641a160c66cd2d9.webp)
> Tokenización de una oración de **Orgullo y prejuicio**. Infografía de [Jen Looper](https://twitter.com/jenlooper)

### Incrustaciones

[Las incrustaciones de palabras](https://wikipedia.org/wiki/Word_embedding) son una manera de convertir numéricamente los datos de texto. Se crean de tal modo que las palabras con significados similares, o las que se utilizan juntas, queden agrupadas.

![incrustaciones de palabras](../../../../translated_images/es/embedding.2cf8953c4b3101d1.webp)
> «Siento el mayor respeto por sus nervios, son mis viejos amigos». — Incrustaciones de palabras para una oración de **Orgullo y prejuicio**. Infografía de [Jen Looper](https://twitter.com/jenlooper)

✅ Prueba [esta interesante herramienta](https://projector.tensorflow.org/) para experimentar con las incrustaciones de palabras. Al hacer clic en una palabra, se muestran grupos de palabras similares: «juguete» se agrupa con «Disney», «Lego», «PlayStation» y «consola».

### Análisis sintáctico y etiquetado gramatical

A cada palabra tokenizada se le puede asignar una categoría gramatical: sustantivo, verbo o adjetivo. La oración `the quick red fox jumped over the lazy brown dog` podría etiquetarse gramaticalmente así: zorro = sustantivo, saltó = verbo.

![análisis sintáctico](../../../../translated_images/es/parse.d0c5bbe1106eae8f.webp)

> Análisis sintáctico de una oración de **Orgullo y prejuicio**. Infografía de [Jen Looper](https://twitter.com/jenlooper)

El análisis sintáctico consiste en reconocer qué palabras están relacionadas entre sí en una oración; por ejemplo, `the quick red fox jumped` es una secuencia de adjetivo, sustantivo y verbo, distinta de la `lazy brown dog` secuencia.  

### Frecuencias de palabras y frases

Un procedimiento útil para analizar un corpus extenso consiste en crear un diccionario de todas las palabras o frases de interés y registrar con qué frecuencia aparecen. La frase `the quick red fox jumped over the lazy brown dog` tiene una frecuencia de 2 para «la».

Veamos un ejemplo de texto en el que contamos la frecuencia de las palabras. El poema The Winners, de Rudyard Kipling, contiene la siguiente estrofa:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Como las frecuencias de las frases pueden distinguir entre mayúsculas y minúsculas o no, según se requiera, la frase `a friend` tiene una frecuencia de 2 y `the` tiene una frecuencia de 6, y `travels` tiene una frecuencia de 2.

### N-gramas

Un texto puede dividirse en secuencias de palabras de una longitud determinada: una sola palabra, (unigrama), dos palabras, (bigramas), tres palabras, (trigramas) o cualquier cantidad de palabras, (n-gramas).

Por ejemplo, `the quick red fox jumped over the lazy brown dog` con una puntuación de n-grama de 2 se obtienen los siguientes n-gramas:

1. el zorro 
2. zorro rojo 
3. rojo rápido
4. rápido saltó 
5. saltó sobre 
6. sobre el 
7. el perro 
8. perro marrón 
9. marrón perezoso

Puede resultar más fácil visualizarlo como una ventana deslizante sobre la oración. Aquí se muestra para n-gramas de 3 palabras; el n-grama aparece en negrita en cada oración:

1.   <u>**el zorro rojo**</u> rápido saltó sobre el perro marrón perezoso
2.   el **<u>zorro rojo rápido</u>** saltó sobre el perro marrón perezoso
3.   el zorro **<u>rojo rápido saltó</u>** sobre el perro marrón perezoso
4.   el zorro rojo **<u>rápido saltó sobre</u>** el perro marrón perezoso
5.   el zorro rojo rápido **<u>saltó sobre el</u>** perro marrón perezoso
6.   el zorro rojo rápido saltó **<u>sobre el perro</u>** marrón perezoso
7.   el zorro rojo rápido saltó sobre <u>**el perro marrón**</u> perezoso
8.   el zorro rojo rápido saltó sobre el **<u>perro marrón perezoso</u>**

![ventana deslizante de n-gramas](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Valor de n-grama de 3: infografía de [Jen Looper](https://twitter.com/jenlooper)

### Extracción de sintagmas nominales

En la mayoría de las oraciones hay un sustantivo que funciona como sujeto u objeto. En inglés, a menudo se identifica porque va precedido por «a», «an» o «the». Identificar el sujeto o el objeto de una oración mediante la «extracción del sintagma nominal» es una tarea común en el PLN cuando se intenta comprender el significado de una oración.

✅ En la oración «No puedo precisar la hora, ni el lugar, ni la mirada ni las palabras que sentaron las bases. Fue hace tanto tiempo. Ya estaba en medio de todo antes de darme cuenta de que había empezado», ¿puedes identificar los sintagmas nominales?

En la oración `the quick red fox jumped over the lazy brown dog` hay 2 sintagmas nominales: **zorro rojo rápido** y **perro marrón perezoso**.

### Análisis de sentimientos

Se puede analizar una oración o un texto para determinar el sentimiento, es decir, qué tan *positivo* o *negativo* es. El sentimiento se mide en términos de *polaridad* y *objetividad/subjetividad*. La polaridad se mide de -1,0 a 1,0 (de negativo a positivo) y de 0,0 a 1,0 (de lo más objetivo a lo más subjetivo).

✅ Más adelante aprenderás que hay distintas maneras de determinar el sentimiento mediante el aprendizaje automático. Una de ellas consiste en disponer de una lista de palabras y frases que un experto humano haya clasificado como positivas o negativas y aplicar ese modelo al texto para calcular una puntuación de polaridad. ¿Ves en qué circunstancias funcionaría y en cuáles no tanto?

Las herramientas de PLN aprenden patrones del texto utilizado para crearlas, por lo que pueden funcionar de manera diferente según el idioma, el dialecto y el contexto cultural. Una puntuación de sentimiento puede pasar por alto el sarcasmo, las expresiones idiomáticas, la negación o el contexto de la conversación. Tómala como una pista que conviene explorar, no como un juicio sobre una persona.

### Flexión

La flexión permite tomar una palabra y obtener su forma singular o plural.

### Lematización

Un *lema* es la raíz o palabra principal de un conjunto de palabras; por ejemplo, *voló*, *vuela*, *volando* tienen como lema el verbo *volar*.

También hay bases de datos útiles para quienes investigan el PLN, en particular:

### WordNet

[WordNet](https://wordnet.princeton.edu/) es una base de datos de palabras, sinónimos, antónimos y muchos otros datos sobre palabras de numerosos idiomas. Es increíblemente útil para crear traducciones, correctores ortográficos o herramientas lingüísticas de cualquier tipo.

## Bibliotecas de PLN

Por suerte, no tienes que crear todas estas técnicas por tu cuenta: hay excelentes bibliotecas de Python que las hacen mucho más accesibles para quienes desarrollan software sin especializarse en procesamiento del lenguaje natural ni en aprendizaje automático. En las próximas lecciones encontrarás más ejemplos, pero aquí aprenderás algunos ejemplos útiles que te ayudarán con la siguiente tarea.

### Ejercicio: usar la biblioteca `TextBlob` biblioteca

Utilicemos una biblioteca llamada TextBlob, que incluye API útiles para abordar este tipo de tareas. TextBlob «se apoya en los gigantes [NLTK](https://nltk.org) y [pattern](https://github.com/clips/pattern), y funciona muy bien con ambas». Su API incorpora una cantidad considerable de aprendizaje automático.

> Nota: hay una útil [Guía de inicio rápido](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) de TextBlob, recomendada para desarrolladores de Python con experiencia 

Al intentar identificar *sintagmas nominales*, TextBlob ofrece varias opciones de extractores para encontrar sintagmas nominales. 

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

    > ¿Qué está pasando aquí? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) es «un extractor de sintagmas nominales que utiliza análisis de constituyentes entrenado con el corpus de entrenamiento ConLL-2000». ConLL-2000 se refiere a la Conferencia de 2000 sobre Aprendizaje Computacional del Lenguaje Natural. Cada año, la conferencia organizaba un taller para abordar un problema complejo del PLN; en 2000, el tema era la identificación de grupos nominales. Se entrenó un modelo con el Wall Street Journal, utilizando «las secciones 15-18 como datos de entrenamiento (211727 tokens) y la sección 20 como datos de prueba (47377 tokens)». Puedes leer el [artículo de la tarea compartida](https://aclanthology.org/W00-0726/) y los [resultados](https://ifarm.nl/erikt/research/np-chunking.html).

### Desafío: mejorar tu bot con PLN

En la lección anterior creaste un bot muy sencillo de preguntas y respuestas. Ahora harás que Marvin sea un poco más comprensivo: analizarás el sentimiento de lo que escriba el usuario e imprimirás una respuesta acorde. También tendrás que identificar un `noun_phrase` y preguntarle al respecto.

Estos son los pasos para crear un bot conversacional mejor:

1. Imprime instrucciones para indicarle al usuario cómo interactuar con el bot
2. Inicia un bucle 
   1. Acepta la entrada del usuario
   2. Si el usuario solicita salir, termina el programa
   3. Procesa la entrada del usuario y determina una respuesta adecuada según el sentimiento
   4. Si se detecta un sintagma nominal en el sentimiento, conviértelo al plural y pide más información sobre ese tema
   5. Imprime la respuesta
3. vuelve al paso 2

Aquí tienes el fragmento de código para determinar el sentimiento mediante TextBlob. Ten en cuenta que solo hay cuatro *grados* de respuesta según el sentimiento (aunque puedes añadir más si quieres):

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

Aquí tienes un ejemplo de salida para orientarte (la entrada del usuario aparece en las líneas que empiezan con >):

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

Una posible solución para la tarea es [aquí](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Comprobación de conocimientos

1. ¿Crees que las respuestas comprensivas «engañarían» a alguien haciéndole pensar que el bot realmente lo entendió?
2. ¿Hacer que el bot identifique el sintagma nominal lo vuelve más «creíble»?
3. ¿Por qué sería útil extraer un «sintagma nominal» de una oración?

---

Implementa el bot de la comprobación de conocimientos anterior y pruébalo con un amigo. ¿Puede engañarlo? ¿Puedes hacer que tu bot sea más «creíble»?

## 🚀 Desafío

Elige una tarea de la comprobación de conocimientos anterior e intenta implementarla. Prueba el bot con un amigo. ¿Puede engañarlo? ¿Puedes hacer que tu bot sea más «creíble»?

## [Cuestionario posterior a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Repaso y estudio independiente

En las próximas lecciones aprenderás más sobre el análisis de sentimientos. Investiga esta interesante técnica en artículos como estos de [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Tarea 

[Haz que un bot responda](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->