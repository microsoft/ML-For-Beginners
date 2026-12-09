# Traducción y análisis de sentimientos con ML

En las lecciones anteriores aprendiste a crear un bot básico usando `TextBlob`, una biblioteca que incorpora ML entre bastidores para realizar tareas básicas de PLN, como la extracción de frases nominales. Otro desafío importante en lingüística computacional es la _traducción_ precisa de una oración de un idioma hablado o escrito a otro.

## [Cuestionario previo a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/35)

La traducción es un problema muy difícil, agravado por el hecho de que hay miles de idiomas y cada uno puede tener reglas gramaticales muy diferentes. Un método consiste en convertir las reglas gramaticales formales de un idioma, como el inglés, en una estructura independiente del idioma y, luego, traducirla convirtiéndola a otro idioma. Este método significa que seguirías estos pasos:

1. **Identificación**. Identificar o etiquetar las palabras del idioma de entrada como sustantivos, verbos, etc.
2. **Crear la traducción**. Producir una traducción directa de cada palabra con el formato del idioma de destino.

### Oración de ejemplo, del inglés al irlandés

En «inglés», la oración _I feel happy_ consta de tres palabras en el siguiente orden:

- **sujeto** (I)
- **verbo** (feel)
- **adjetivo** (happy)

Sin embargo, en el idioma «irlandés», la misma oración tiene una estructura gramatical muy diferente: las emociones como «*feliz*» o «*triste*» se expresan como algo que está *sobre* ti.

La frase inglesa `I feel happy` en irlandés sería `Tá athas orm`. Una traducción *literal* sería `Happy is upon me`.

Un hablante de irlandés que tradujera al inglés diría `I feel happy`, no `Happy is upon me`, porque entiende el significado de la oración, aunque las palabras y la estructura de la oración sean diferentes.

El orden formal de la oración en irlandés es:

- **verbo** (Tá o is)
- **adjetivo** (athas, o feliz)
- **sujeto** (orm, o sobre mí)

## Traducción

Un programa de traducción ingenuo podría traducir solo las palabras e ignorar la estructura de la oración.

✅ Si aprendiste un segundo idioma (o un tercero o más) de adulto, quizá empezaste pensando en tu lengua materna, traduciendo mentalmente un concepto palabra por palabra al segundo idioma y, después, diciendo en voz alta la traducción. Esto es parecido a lo que hacen los programas informáticos de traducción ingenuos. ¡Es importante superar esta fase para alcanzar la fluidez!

La traducción ingenua produce traducciones incorrectas (y a veces hilarantes): `I feel happy` se traduce literalmente como `Mise bhraitheann athas` en irlandés. Eso significa (literalmente) `me feel happy` y no es una oración válida en irlandés. Aunque el inglés y el irlandés son idiomas que se hablan en dos islas muy cercanas, son idiomas muy diferentes y tienen estructuras gramaticales distintas.

> Puedes ver algunos videos sobre las tradiciones lingüísticas irlandesas, como [este](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Enfoques de aprendizaje automático

Hasta ahora, aprendiste sobre el enfoque de reglas formales para el procesamiento del lenguaje natural. Otro enfoque consiste en ignorar el significado de las palabras y, _en su lugar, usar el aprendizaje automático para detectar patrones_. Esto puede funcionar para la traducción si tienes muchos textos (un *corpus* o *corpora*) tanto en el idioma de origen como en el de destino.

Por ejemplo, piensa en el caso de *Orgullo y prejuicio*, una conocida novela inglesa escrita por Jane Austen en 1813. Si consultas el libro en inglés y una traducción humana del libro al *francés*, podrías detectar frases de un idioma que se traducen _idiomáticamente_ al otro. Lo harás dentro de un momento.

Por ejemplo, cuando una frase inglesa como `I have no money` se traduce literalmente al francés, podría convertirse en `Je n'ai pas de monnaie`. «Monnaie» es un falso cognado francés complicado, ya que «money» y «monnaie» no son sinónimos. Una traducción mejor, que podría hacer una persona, sería `Je n'ai pas d'argent`, porque transmite mejor la idea de que no tienes dinero (en lugar de «calderilla», que es el significado de «monnaie»).

![monnaie](../../../../translated_images/es/monnaie.606c5fa8369d5c3b.webp)

> Imagen de [Jen Looper](https://twitter.com/jenlooper)

Si un modelo de ML tiene suficientes traducciones humanas para entrenarse, puede mejorar la precisión de las traducciones identificando patrones comunes en textos que hayan sido traducidos previamente por hablantes expertos de ambos idiomas.

### Ejercicio: traducción

Puedes usar `TextBlob` para traducir oraciones. Prueba la famosa primera línea de **Orgullo y prejuicio**:

```python
from textblob import TextBlob

blob = TextBlob(
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(blob.translate(to="fr"))

```

`TextBlob` hace un buen trabajo con la traducción: «Es una verdad universalmente reconocida que un hombre soltero en posesión de una buena fortuna debe necesitar una esposa».

Se podría argumentar que la traducción de TextBlob es mucho más exacta, de hecho, que la traducción francesa del libro de 1932, hecha por V. Leconte y Ch. Pressoir:

«Es una verdad universal que un soltero con una gran fortuna debe tener ganas de casarse y, por poco que se sepa de sus sentimientos al respecto, cuando llega a una nueva residencia, esta idea está tan arraigada en la mente de sus vecinos que lo consideran de inmediato como propiedad legítima de una u otra de sus hijas».

En este caso, la traducción basada en ML hace un mejor trabajo que el traductor humano, que añade innecesariamente palabras a lo que dijo la autora original en nombre de la «claridad».

> ¿Qué está pasando aquí? ¿Y por qué TextBlob traduce tan bien? Pues bien, entre bastidores usa el Traductor de Google, una IA sofisticada capaz de analizar millones de frases para predecir las mejores cadenas para la tarea en cuestión. Aquí no hay nada manual y necesitas una conexión a Internet para usar `blob.translate`.

✅ Prueba algunas oraciones más. ¿Qué es mejor: la traducción automática o la humana? ¿En qué casos?

## Análisis de sentimientos

Otra área en la que el aprendizaje automático puede funcionar muy bien es el análisis de sentimientos. Un enfoque del análisis de sentimientos que no usa ML consiste en identificar palabras y frases «positivas» y «negativas». Después, dado un nuevo texto, se calcula el valor total de las palabras positivas, negativas y neutras para identificar el sentimiento general.

Este enfoque se puede engañar fácilmente, como quizá hayas visto en la tarea de Marvin: la oración `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` expresa un sentimiento sarcástico y negativo, pero el algoritmo simple detecta «genial», «maravilloso» y «me alegro» como palabras positivas, y «desperdicio», «perdido» y «oscuro» como negativas. El sentimiento general se ve afectado por estas palabras contradictorias.

✅ Detente un momento y piensa en cómo transmitimos el sarcasmo al hablar. La entonación desempeña un papel importante. Intenta decir la frase «Bueno, esa película estuvo genial» de distintas maneras para descubrir cómo tu voz transmite el significado.

### Enfoques de ML

El enfoque de ML consistiría en recopilar manualmente textos negativos y positivos: tuits, reseñas de películas o cualquier texto en el que una persona haya dado una puntuación *y* una opinión escrita. Después se pueden aplicar técnicas de PLN a las opiniones y puntuaciones para que surjan patrones (por ejemplo, las reseñas positivas de películas suelen contener la frase «digna de un Óscar» más que las reseñas negativas, o las reseñas positivas de restaurantes dicen «gourmet» mucho más que «repugnante»).

> ⚖️ **Ejemplo**: Si trabajaras en la oficina de un político y se estuviera debatiendo una nueva ley, los electores podrían enviar correos electrónicos a la oficina para apoyar o rechazar esa ley. Supongamos que te encargan leer los correos y clasificarlos en dos grupos: *a favor* y *en contra*. Si hubiera muchos correos, quizá te agobiarías al intentar leerlos todos. ¿No sería genial que un bot pudiera leerlos todos por ti, entenderlos y decirte a qué grupo pertenece cada correo?
>
> Una forma de lograrlo es usar el aprendizaje automático. Entrenarías el modelo con una parte de los correos *en contra* y una parte de los correos *a favor*. El modelo tendería a asociar frases y palabras con la postura en contra y con la postura a favor, *pero no entendería nada del contenido*: solo que es más probable que ciertas palabras y patrones aparezcan en un correo *en contra* o *a favor*. Podrías probarlo con algunos correos que no hubieras usado para entrenar el modelo y comprobar si llegaba a la misma conclusión que tú. Luego, cuando estuvieras satisfecho con la precisión del modelo, podrías procesar los futuros correos sin tener que leerlos uno por uno.

✅ ¿Te suena este proceso a otros que hayas usado en lecciones anteriores?

## Ejercicio: oraciones con sentimiento

El sentimiento se mide mediante una *polaridad* de -1 a 1; -1 representa el sentimiento más negativo y 1, el más positivo. El sentimiento también se mide con una puntuación de 0 a 1 para la objetividad (0) y la subjetividad (1).

Vuelve a echar un vistazo a *Orgullo y prejuicio* de Jane Austen. El texto está disponible aquí, en [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). El ejemplo siguiente muestra un programa corto que analiza el sentimiento de la primera y la última oración del libro, y muestra su polaridad y puntuación de subjetividad/objetividad.

Debes usar la biblioteca `TextBlob` (descrita anteriormente) para determinar `sentiment` (no tienes que escribir tu propio calculador de sentimientos) en la siguiente tarea.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Verás el siguiente resultado:

```output
It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want # of a wife. has a sentiment of Sentiment(polarity=0.20952380952380953, subjectivity=0.27142857142857146)

Darcy, as well as Elizabeth, really loved them; and they were
     both ever sensible of the warmest gratitude towards the persons
      who, by bringing her into Derbyshire, had been the means of
      uniting them. has a sentiment of Sentiment(polarity=0.7, subjectivity=0.8)
```

## Desafío: comprobar la polaridad del sentimiento

Tu tarea consiste en determinar, usando la polaridad del sentimiento, si *Orgullo y prejuicio* tiene más oraciones absolutamente positivas que absolutamente negativas. Para esta tarea, puedes suponer que una puntuación de polaridad de 1 o -1 es absolutamente positiva o negativa, respectivamente.

**Pasos:**

1. Descarga una [copia de Orgullo y prejuicio](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm) de Project Gutenberg como archivo .txt. Elimina los metadatos del principio y del final del archivo y deja únicamente el texto original
2. Abre el archivo en Python y extrae su contenido como una cadena
3. Crea un TextBlob usando la cadena del libro
4. Analiza cada oración del libro mediante un bucle
   1. Si la polaridad es 1 o -1, guarda la oración en una matriz o lista de mensajes positivos o negativos
5. Al final, imprime todas las oraciones positivas y negativas (por separado) y la cantidad de cada tipo.

Aquí tienes una [solución](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb) de ejemplo.

✅ Comprobación de conocimientos

1. El sentimiento se basa en las palabras usadas en la oración, pero ¿el código *entiende* las palabras?
2. ¿Crees que la polaridad del sentimiento es precisa o, en otras palabras, *estás de acuerdo* con las puntuaciones?
   1. En particular, ¿estás de acuerdo o en desacuerdo con la polaridad absolutamente **positiva** de las siguientes oraciones?
      * «¡Qué padre tan excelente tienes, chicas!», dijo ella cuando se cerró la puerta.
      * «Supongo que ya ha terminado de examinar al señor Darcy», dijo la señorita Bingley; «y, dígame, ¿cuál es el resultado?». «Estoy perfectamente convencida de que el señor Darcy no tiene ningún defecto.
      * ¡Qué maravillosamente ocurren estas cosas!
      * Siento la mayor aversión del mundo por ese tipo de cosas.
      * Charlotte es una administradora excelente, me atrevo a decirlo.
      * «¡Esto es realmente encantador!
      * ¡Estoy tan feliz!
      * Tu idea de los ponis es encantadora.
   2. A las siguientes tres oraciones se les asignó un sentimiento absolutamente positivo, pero al leerlas detenidamente, no son positivas. ¿Por qué el análisis de sentimientos pensó que eran oraciones positivas?
      * ¡Qué feliz seré cuando termine su estancia en Netherfield! «Ojalá pudiera decir algo para consolarte», respondió Elizabeth, «pero está completamente fuera de mi alcance».
      * ¡Si tan solo pudiera verte feliz!
      * Nuestra angustia, querida Lizzy, es muy grande.
   3. ¿Estás de acuerdo o en desacuerdo con la polaridad absolutamente **negativa** de las siguientes oraciones?
      - Todo el mundo está disgustado con su orgullo.
      - «Me gustaría saber cómo se comporta entre desconocidos». «Entonces lo sabrá, pero prepárese para algo terrible».
      - La pausa fue terrible para los sentimientos de Elizabeth.
      - ¡Sería terrible!

✅ Cualquier aficionado a Jane Austen entenderá que a menudo usa sus libros para criticar los aspectos más ridículos de la sociedad inglesa de la Regencia. Elizabeth Bennett, la protagonista de *Orgullo y prejuicio*, es una perspicaz observadora social (como la autora) y su lenguaje suele tener muchos matices. Incluso el señor Darcy (el interés amoroso de la historia) señala el uso juguetón y burlón que hace Elizabeth del lenguaje: «He tenido el placer de conocerla lo suficiente como para saber que disfruta mucho expresando de vez en cuando opiniones que, en realidad, no son las suyas».

---

## 🚀Desafío

¿Puedes mejorar aún más a Marvin extrayendo otras características de la entrada del usuario?

## [Cuestionario posterior a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Repaso y estudio autónomo

Hay muchas formas de extraer el sentimiento de un texto. Piensa en las aplicaciones empresariales que podrían aprovechar esta técnica. Piensa en cómo puede salir mal. Lee más sobre sistemas sofisticados, listos para empresas, que analizan el sentimiento, como [Análisis de texto de Azure](https://docs.microsoft.com/azure/cognitive-services/Text-Analytics/how-tos/text-analytics-how-to-sentiment-analysis?tabs=version-3-1?WT.mc_id=academic-77952-leestott). Prueba algunas de las frases anteriores de Orgullo y prejuicio y comprueba si puede detectar los matices.

## Tarea 

[Licencia poética](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->