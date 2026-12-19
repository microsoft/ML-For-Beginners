# Traducción y análisis de sentimientos con ML

En las lecciones anteriores aprendiste a crear un bot básico usando `TextBlob`, una biblioteca que integra ML entre bastidores para realizar tareas básicas de PLN, como la extracción de sintagmas nominales. Otro desafío importante en la lingüística computacional es la traducción precisa _traducción_ de una oración de un idioma hablado o escrito a otro.

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/35)

La traducción es un problema muy difícil, agravado por el hecho de que existen miles de idiomas y cada uno puede tener reglas gramaticales muy diferentes. Un enfoque consiste en convertir las reglas gramaticales formales de un idioma, como el inglés, en una estructura independiente del idioma y luego traducirla convirtiéndola a otro idioma. Este enfoque implica seguir estos pasos:

1. **Identificación**. Identifica o etiqueta las palabras del idioma de entrada como sustantivos, verbos, etc.
2. **Crear la traducción**. Genera una traducción directa de cada palabra en el formato del idioma de destino.

### Ejemplo de oración: del inglés al irlandés

En inglés, la oración _Me siento feliz_ tiene tres palabras en este orden:

- **sujeto** (yo)
- **verbo** (siento)
- **adjetivo** (feliz)

Sin embargo, en irlandés, la misma oración tiene una estructura gramatical muy diferente: emociones como "*feliz*" o "*triste*" se expresan como algo que está *sobre* ti.

La frase inglesa `I feel happy` en irlandés sería `Tá athas orm`. Una *literal* traducción sería `Happy is upon me`.

Un hablante de irlandés que tradujera al inglés diría `I feel happy`, no `Happy is upon me`, porque entiende el significado de la oración, aunque las palabras y la estructura de la oración sean diferentes.

El orden formal de la oración en irlandés es:

- **verbo** (Tá o is)
- **adjetivo** (áthas, o feliz)
- **sujeto** (orm, o sobre mí)

## Traducción

Un programa de traducción ingenuo podría traducir solo las palabras e ignorar la estructura de la oración.

✅ Si aprendiste un segundo (o tercer idioma, o incluso más) idiomas de adulto, quizá empezaste pensando en tu lengua materna, traduciendo mentalmente un concepto palabra por palabra al segundo idioma y luego diciendo en voz alta la traducción. Esto es parecido a lo que hacen los programas informáticos de traducción ingenuos. Es importante superar esta etapa para alcanzar la fluidez!

La traducción ingenua conduce a traducciones erróneas (y a veces hilarantes) : `I feel happy` se traduce literalmente como `Mise bhraitheann athas` en irlandés. Eso significa (literalmente) `me feel happy` y no es una oración válida en irlandés. Aunque el inglés y el irlandés son idiomas hablados en dos islas vecinas, son muy diferentes y tienen estructuras gramaticales distintas.

> Puedes ver algunos videos sobre las tradiciones lingüísticas irlandesas, como [este](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Enfoques de aprendizaje automático

Hasta ahora, aprendiste el enfoque del procesamiento del lenguaje natural basado en reglas formales. Otro enfoque consiste en ignorar el significado de las palabras y _usar el aprendizaje automático para detectar patrones_. Esto puede funcionar en la traducción si tienes mucho texto: (un *corpus*) o textos (*corpus*) tanto en el idioma de origen como en el de destino.

Por ejemplo, considera el caso de *Orgullo y prejuicio*, una conocida novela inglesa escrita por Jane Austen en 1813. Si consultas el libro en inglés y una traducción humana al *francés*, puedes detectar frases de una versión que se han traducido _de forma idiomática_ a la otra. Lo harás dentro de un momento.

Por ejemplo, cuando una frase inglesa como `I have no money` se traduce literalmente al francés, podría convertirse en `Je n'ai pas de monnaie`. «Monnaie» es un falso amigo complicado en francés, ya que «money» y «monnaie» no son sinónimos. Una traducción mejor, como la que podría hacer una persona, sería `Je n'ai pas d'argent`, porque transmite mejor la idea de que no tienes dinero (en lugar de «calderilla», que es el significado de «monnaie»).

![monnaie](../../../../translated_images/es/monnaie.606c5fa8369d5c3b.webp)

> Imagen de [Jen Looper](https://twitter.com/jenlooper)

Si un modelo de ML cuenta con suficientes traducciones humanas para entrenarse, puede mejorar la precisión de las traducciones al identificar patrones comunes en textos traducidos previamente por hablantes expertos de ambos idiomas.

### Ejercicio opcional: traducción automática

`TextBlob.translate()` se eliminó en TextBlob 0.18.0. Los ejercicios locales de análisis de sentimientos que aparecen a continuación usan `TextBlob` y no necesitan un servicio de traducción. Si quieres explorar la traducción automática, puedes usar opcionalmente `GoogleTranslator` de la biblioteca `deep-translator` .

La traducción en directo es opcional. Si tienes acceso a internet y Google Translate está disponible, instala las bibliotecas en tu entorno de Python activo:

```bash
python -m pip install deep-translator textblob
```

Prueba la famosa primera línea de **Orgullo y prejuicio**. Al ejecutar este ejemplo, se envía la oración al servicio externo de traducción de Google; por lo tanto, usa únicamente este texto publicado de Jane Austen, nunca texto personal, privado o confidencial:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate puede producir una traducción como esta: «C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!». Este es un ejemplo ilustrativo, no el resultado de tu ejecución actual; el resultado exacto puede cambiar a medida que se actualice el servicio.

Compárala con la traducción francesa del libro de 1932, realizada por V. Leconte y Ch. Pressoir:

«C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.»

La versión de 1932 incluye detalles que van más allá de la oración original. Usa los ejemplos para considerar cómo las decisiones de traducción pueden afectar el significado y el contexto; ni la traducción automática ni la humana es siempre mejor.

> ¿Qué está pasando aquí? Entre bastidores, `GoogleTranslator` usa Google Translate, una IA sofisticada capaz de analizar millones de frases para predecir las mejores cadenas de texto para cada tarea. Este ejemplo requiere conexión a internet, pero no una clave de API. Envía el texto a un servicio externo, así que no uses textos confidenciales ni privados. La disponibilidad del servicio y los límites de uso pueden afectar el ejercicio.

Si no puedes acceder a Google Translate, no está disponible o tiene límites de uso, omite el ejemplo en directo y usa los dos ejemplos anteriores. No necesitas saber francés ni instalar una biblioteca: la oración en inglés dice que se espera que un hombre rico y soltero quiera una esposa. El pasaje de 1932 continúa describiendo cómo los vecinos lo consideran un posible esposo para sus hijas. Este contexto te ayuda a hablar del significado, pero la longitud por sí sola no demuestra precisión ni tono. Luego, considera lo siguiente:

- ¿Qué ideas de la oración en inglés aparecen en cada ejemplo? ¿Qué idea adicional aparece en el pasaje de 1932?
- ¿Cómo afecta ese contexto añadido al significado y a la precisión?
- ¿Qué puedes observar sobre la longitud y la redacción? ¿Qué juicios sobre el significado exacto o el tono requerirían saber francés?
- ¿Añadir detalles hace que una traducción sea automáticamente mejor? ¿Por qué sí o por qué no?

✅ Si la traducción en directo está disponible, prueba algunas oraciones más. Compara los resultados con los ejemplos proporcionados y comenta en qué casos podrían ser útiles distintas opciones de traducción.

## Análisis de sentimientos

Otra área en la que el aprendizaje automático puede funcionar muy bien es el análisis de sentimientos. Un enfoque del análisis de sentimientos sin ML consiste en identificar palabras y frases «positivas» y «negativas». Luego, dado un texto nuevo, se calcula el valor total de las palabras positivas, negativas y neutras para identificar el sentimiento general. 

Este enfoque se deja engañar fácilmente, como quizá viste en la tarea de Marvin: la oración `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` expresa sarcasmo y un sentimiento negativo, pero el algoritmo sencillo detecta «genial», «maravilloso» y «me alegro» como positivos, y «desperdicio», «perdido» y «oscuro» como negativos. El sentimiento general queda influido por estas palabras contradictorias.

✅ Detente un momento y piensa en cómo expresamos el sarcasmo al hablar. La entonación desempeña un papel importante. Intenta decir la frase «Bueno, esa película estuvo genial» de distintas maneras para descubrir cómo tu voz transmite el significado.

### Enfoques de ML

El enfoque de ML consistiría en recopilar manualmente textos positivos y negativos: tuits, reseñas de películas u otros textos a los que una persona haya asignado una puntuación *y* una opinión por escrito. Luego pueden aplicarse técnicas de PLN a las opiniones y las puntuaciones para que surjan patrones (por ejemplo, las reseñas positivas de películas suelen incluir la frase «digna de un Óscar» más que las negativas, o las reseñas positivas de restaurantes dicen «gourmet» mucho más que «repugnante»).

> ⚖️ **Ejemplo**: Si trabajaras en la oficina de un político y se estuviera debatiendo una nueva ley, los electores podrían escribir a la oficina para apoyarla o para oponerse a ella. Supongamos que te encargan leer los correos y separarlos en dos grupos: *a favor* y *en contra*. Si hubiera muchos correos, quizá te resultaría abrumador intentar leerlos todos. ¿No sería estupendo que un bot pudiera leerlos por ti, entenderlos y decirte en qué grupo corresponde colocar cada correo? 
> 
> Una forma de lograrlo es usar aprendizaje automático. Entrenarías el modelo con una parte de los correos *en contra* y una parte de los correos *a favor* . El modelo tendería a asociar frases y palabras con la postura en contra y con la postura a favor, *pero no entendería el contenido*, solo sabría que ciertas palabras y patrones tenían más probabilidades de aparecer en un correo *en contra* o *a favor* . Podrías probarlo con algunos correos que no hubieras usado para entrenar el modelo y comprobar si llegaba a la misma conclusión que tú. Después, cuando estuvieras conforme con la precisión del modelo, podrías procesar los correos futuros sin tener que leerlos uno por uno.

✅ ¿Te parece que este proceso se asemeja a otros que has usado en lecciones anteriores?

## Ejercicio: oraciones para analizar sentimientos

El sentimiento se mide con una *polaridad* de -1 a 1, donde -1 representa el sentimiento más negativo y 1 el más positivo. El sentimiento también se mide con una puntuación de objetividad de 0 a 1 (0) y de subjetividad (1).

Vuelve a echar un vistazo a *Orgullo y prejuicio*. El texto está disponible aquí, en [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). El ejemplo siguiente muestra un programa breve que analiza el sentimiento de las primeras y últimas oraciones del libro, y muestra su polaridad y subjetividad/y puntuación de objetividad.

Este ejercicio se ejecuta localmente con TextBlob, incluido en los [requisitos del curso](../../../../requirements.txt). Si solo vas a hacer este ejercicio, instálalo con `python -m pip install textblob` en tu entorno activo. No necesitas descargar el libro ni `deep-translator` calcular la puntuación de estas dos oraciones.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Lee los valores de `polarity` y `subjectivity` que aparecen junto a cada oración. ¿Cuál considera TextBlob más positiva? Compara su elección con tu interpretación de las palabras *buena fortuna* y *más cálido agradecimiento*.

## Desafío: comprobar la polaridad del sentimiento

Tu tarea consiste en determinar, usando la polaridad del sentimiento, si *Orgullo y prejuicio* contiene más oraciones absolutamente positivas que absolutamente negativas. Para esta tarea, puedes suponer que una puntuación de polaridad de 1 o -1 representa un sentimiento absolutamente positivo o negativo, respectivamente.

**Pasos:**

1. Elige **Texto sin formato UTF-8** en la [página del libro en Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Guárdalo como `pride.txt` junto al cuaderno que vas a ejecutar. Elimina los metadatos del principio y del final para dejar solo el texto del libro. Para este ejercicio con el libro completo, TextBlob también necesita el tokenizador de oraciones en inglés de NLTK: ejecútalo `python -m nltk.downloader punkt_tab` una vez en tu entorno activo.
2. Abre el archivo en Python y extrae su contenido como una cadena
3. Crea un TextBlob usando la cadena del libro
4. Analiza cada oración del libro con un bucle
   1. Si la polaridad es 1 o -1, guarda la oración en una matriz o lista de mensajes positivos o negativos
5. Al final, imprime todas las oraciones positivas y negativas (por separado) y la cantidad de cada tipo.

Aquí tienes una [solución](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Comprobación de conocimientos

1. El sentimiento se basa en las palabras usadas en la oración, pero ¿el código *entiende* las palabras?
2. ¿Crees que la polaridad del sentimiento es precisa o, dicho de otro modo, *estás de acuerdo* con las puntuaciones?
   1. En particular, ¿estás de acuerdo o en desacuerdo con que la polaridad de las siguientes oraciones sea absolutamente **positiva** ?
      * «¡Qué padre tan excelente tienen, niñas!!», dijo ella cuando se cerró la puerta.
      * «Supongo que ya terminó su análisis del señor Darcy», dijo la señorita Bingley; «y dígame, ¿cuál es el resultado?». «Estoy perfectamente convencida de que el señor Darcy no tiene ningún defecto».
      * ¡Qué maravillosamente ocurren estas cosas!!
      * Detesto profundamente ese tipo de cosas.
      * Charlotte es una administradora excelente, diría yo.
      * «Esto sí que es delicioso»!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Las siguientes 3 oraciones recibieron una puntuación de sentimiento absolutamente positivo, pero, al leerlas detenidamente, no son positivas. ¿Por qué el análisis de sentimiento las consideró positivas?
      * Seré feliz cuando termine su estancia en Netherfield!” “Ojalá pudiera decir algo para consolarte —respondió Elizabeth—, pero está completamente fuera de mi alcance.
      * Si tan solo pudiera verte feliz!
      * Nuestra angustia, querida Lizzy, es muy grande.
   3. ¿Estás de acuerdo o en desacuerdo con la polaridad absolutamente **negativa** de las siguientes oraciones?
      - A todo el mundo le repugna su orgullo.
      - «Me gustaría saber cómo se comporta entre desconocidos». «Ya lo sabrás, pero prepárate para algo muy desagradable».
      - La espera fue espantosa para Elizabeth.
      - Sería espantoso!

✅ Cualquier admirador de Jane Austen entenderá que a menudo utiliza sus libros para criticar los aspectos más ridículos de la sociedad inglesa de la Regencia. Elizabeth Bennett, la protagonista de *Orgullo y prejuicio*, es una aguda observadora social (como la autora) y su lenguaje suele estar muy matizado. Incluso el señor Darcy (el interés amoroso de la historia) comenta el uso juguetón y burlón que hace Elizabeth del lenguaje: «Llevo suficiente tiempo disfrutando de tu compañía para saber que te divierte mucho expresar de vez en cuando opiniones que, en realidad, no son tuyas».

---

## 🚀Reto

¿Puedes mejorar aún más a Marvin extrayendo otras características de la entrada del usuario?

## [Cuestionario posterior a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Repaso y estudio autónomo

Hay muchas formas de estimar el sentimiento a partir de un texto. Piensa en aplicaciones empresariales que podrían usar esta técnica y en cómo podrían fallar. Vuelve a consultar los ejemplos de *Orgullo y prejuicio* anteriores: ¿qué contexto o matiz pasa por alto una puntuación basada en palabras?

## Tarea 

[Licencia poética](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->