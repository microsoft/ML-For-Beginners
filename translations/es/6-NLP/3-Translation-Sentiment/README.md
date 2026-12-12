# Traducción y análisis de sentimientos con ML

En las lecciones anteriores aprendiste a crear un bot básico usando `TextBlob`, una biblioteca que incorpora ML entre bastidores para realizar tareas básicas de PLN, como la extracción de sintagmas nominales. Otro desafío importante de la lingüística computacional es la precisión de la _traducción_ de una oración de un idioma hablado o escrito a otro.

## [Cuestionario previo a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/35)

La traducción es un problema muy difícil, agravado por el hecho de que hay miles de idiomas y cada uno puede tener reglas gramaticales muy distintas. Un enfoque consiste en convertir las reglas gramaticales formales de un idioma, como el inglés, en una estructura independiente del idioma y, luego, traducirla convirtiéndola a otro idioma. Este enfoque implica seguir estos pasos:

1. **Identificación**. Identificar o etiquetar las palabras del idioma de origen como sustantivos, verbos, etc.
2. **Crear la traducción**. Producir una traducción directa de cada palabra con el formato del idioma de destino.

### Ejemplo de oración, del inglés al irlandés

En inglés, la oración _Me siento feliz_ tiene tres palabras en este orden:

- **sujeto** (yo)
- **verbo** (siento)
- **adjetivo** (feliz)

Sin embargo, en irlandés la misma oración tiene una estructura gramatical muy diferente: emociones como "*feliz*" o "*triste*" se expresan como algo que está *sobre* ti.

La frase en inglés `I feel happy` en irlandés sería `Tá athas orm`. Una *literal* traducción sería `Happy is upon me`.

Un hablante de irlandés que tradujera al inglés diría `I feel happy`, no `Happy is upon me`, porque entiende el significado de la oración, aunque las palabras y la estructura sean diferentes.

El orden formal de la oración en irlandés es:

- **verbo** (Tá o es)
- **adjetivo** (áthas, o feliz)
- **sujeto** (orm, o sobre mí)

## Traducción

Un programa de traducción ingenuo podría traducir únicamente las palabras, ignorando la estructura de la oración.

✅ Si has aprendido un segundo (o incluso un tercer idioma o más) idioma de adulto, quizá empezaste pensando en tu lengua materna, traduciendo mentalmente un concepto palabra por palabra al segundo idioma y luego pronunciando la traducción. Esto es parecido a lo que hacen los programas informáticos de traducción ingenuos. Es importante superar esta etapa para alcanzar la fluidez!

La traducción ingenua lleva a traducciones erróneas (y a veces hilarantes) : `I feel happy` se traduce literalmente como `Mise bhraitheann athas` en irlandés. Eso significa (literalmente) `me feel happy` y no es una oración válida en irlandés. Aunque el inglés y el irlandés se hablan en dos islas muy cercanas, son idiomas muy diferentes, con estructuras gramaticales distintas.

> Puedes ver algunos videos sobre las tradiciones lingüísticas irlandesas, como [este](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Enfoques de aprendizaje automático

Hasta ahora, has aprendido el enfoque del procesamiento del lenguaje natural basado en reglas formales. Otro enfoque consiste en ignorar el significado de las palabras y _usar, en cambio, el aprendizaje automático para detectar patrones_. Esto puede funcionar en la traducción si tienes muchos textos (un *corpus*) o textos (*corpora*) tanto en el idioma de origen como en el de destino.

Por ejemplo, considera el caso de *Orgullo y prejuicio*, una conocida novela inglesa escrita por Jane Austen en 1813. Si consultas el libro en inglés y una traducción humana del libro al *francés*, podrías detectar frases de una versión que se han _traducido idiomáticamente_ a la otra. Lo harás en un momento.

Por ejemplo, cuando una frase en inglés como `I have no money` se traduce literalmente al francés, podría convertirse en `Je n'ai pas de monnaie`. «Monnaie» es un falso amigo complicado en francés, ya que «money» y «monnaie» no son sinónimos. Una traducción mejor, que quizá haría una persona, sería `Je n'ai pas d'argent`, porque transmite mejor la idea de que no tienes dinero (en lugar de «monedas sueltas», que es el significado de «monnaie»).

![monnaie](../../../../translated_images/es/monnaie.606c5fa8369d5c3b.webp)

> Imagen de [Jen Looper](https://twitter.com/jenlooper)

Si un modelo de ML tiene suficientes traducciones humanas para entrenarse, puede mejorar la precisión de las traducciones al identificar patrones comunes en textos traducidos previamente por hablantes expertos de ambos idiomas.

### Ejercicio: traducción

`TextBlob.translate()` se eliminó en TextBlob 0.18.0. Usa `GoogleTranslator` de la biblioteca `deep-translator` para traducir oraciones. Conserva `TextBlob` para el siguiente ejercicio de análisis de sentimientos.

Instala las bibliotecas en tu entorno activo de Python:

```bash
python -m pip install deep-translator textblob
```

Prueba la famosa primera línea de **Orgullo y prejuicio**:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate puede producir una traducción como: «C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!». El resultado exacto puede cambiar a medida que se actualiza el servicio.

Se podría argumentar que esta traducción automática es, de hecho, mucho más exacta que la traducción francesa del libro de 1932, realizada por V. Leconte y Ch. Pressoir:

«C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.»

En este caso, la traducción basada en ML funciona mejor que la traducción humana, que añade innecesariamente palabras que no aparecen en el original para aportar «claridad».

> ¿Qué está pasando aquí? Entre bastidores, `GoogleTranslator` usa Google Translate, una IA sofisticada capaz de analizar millones de frases para predecir las mejores cadenas de texto para la tarea. Este ejemplo requiere conexión a Internet, pero no una clave de API. Envía el texto a un servicio externo, así que no uses texto sensible o privado. La disponibilidad del servicio y los límites de uso pueden afectar al ejercicio.

✅ Prueba algunas oraciones más. ¿Qué es mejor, la traducción automática o la humana? ¿En qué casos?

## Análisis de sentimientos

Otra área en la que el aprendizaje automático puede funcionar muy bien es el análisis de sentimientos. Un enfoque no basado en ML consiste en identificar palabras y frases «positivas» y «negativas». Luego, dado un nuevo texto, se calcula el valor total de las palabras positivas, negativas y neutras para identificar el sentimiento general. 

Este enfoque se deja engañar fácilmente, como quizá viste en la tarea de Marvin: la oración `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` expresa sarcasmo y un sentimiento negativo, pero el algoritmo sencillo detecta «genial», «maravilloso» y «me alegro» como positivos, y «desperdicio», «perdido» y «oscuro» como negativos. El sentimiento general se ve influido por estas palabras contradictorias.

✅ Detente un momento y piensa en cómo expresamos el sarcasmo al hablar. La entonación desempeña un papel importante. Intenta decir la frase «Bueno, esa película estuvo genial» de distintas maneras para descubrir cómo tu voz transmite significado.

### Enfoques de ML

El enfoque de ML consistiría en recopilar manualmente textos negativos y positivos —tuits, reseñas de películas o cualquier texto al que una persona haya asignado una puntuación— *y* una opinión escrita. Luego se pueden aplicar técnicas de PLN a las opiniones y las puntuaciones para que surjan patrones (por ejemplo, las reseñas positivas de películas suelen incluir la frase «digna de un Óscar» más que las negativas, y las reseñas positivas de restaurantes dicen «gourmet» mucho más que «repugnante»).

> ⚖️ **Ejemplo**: Si trabajaras en la oficina de un político y se estuviera debatiendo una nueva ley, los electores podrían escribir a la oficina correos electrónicos a favor o en contra de esa ley. Supongamos que te encargan leer los correos y clasificarlos en dos grupos: *a favor* y *en contra*. Si hubiera muchos correos electrónicos, quizá te resultaría abrumador intentar leerlos todos. ¿No sería estupendo que un bot pudiera leerlos todos por ti, entenderlos e indicarte en qué grupo debería ir cada correo? 
> 
> Una forma de lograrlo es usar aprendizaje automático. Entrenarías el modelo con una parte de los correos *en contra* y una parte de los correos *a favor* . El modelo tendería a asociar frases y palabras con la postura en contra y con la postura a favor, *pero no entendería el contenido*, ; solo sabría que ciertas palabras y patrones tienen más probabilidades de aparecer en un correo *en contra* o *a favor* . Podrías probarlo con correos que no hubieras usado para entrenar el modelo y comprobar si llegaba a la misma conclusión que tú. Después, cuando estuvieras conforme con la precisión del modelo, podrías procesar los correos futuros sin tener que leerlos todos.

✅ ¿Te suena este proceso a otros que hayas usado en lecciones anteriores?

## Ejercicio: oraciones con sentimiento

El sentimiento se mide con una *polaridad* de -1 a 1; -1 representa el sentimiento más negativo y 1 el más positivo. El sentimiento también se mide con una puntuación de objetividad de 0 a 1 (0) y de subjetividad (1).

Vuelve a echar un vistazo a *Orgullo y prejuicio*. El texto está disponible aquí, en [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). El ejemplo siguiente muestra un programa corto que analiza el sentimiento de la primera y la última oración del libro y muestra su polaridad y subjetividad/y la puntuación de objetividad.

Debes usar la `TextBlob` biblioteca (descrita anteriormente) para determinar `sentiment` (no tienes que escribir tu propio calculador de sentimientos) en la siguiente tarea.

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

Tu tarea consiste en determinar, usando la polaridad del sentimiento, si *Orgullo y prejuicio* tiene más oraciones absolutamente positivas que absolutamente negativas. Para esta tarea, puedes suponer que una puntuación de polaridad de 1 o -1 representa, respectivamente, un sentimiento absolutamente positivo o negativo.

**Pasos:**

1. Descarga una [copia de Orgullo y prejuicio](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm) de Project Gutenberg como archivo .txt. Elimina los metadatos del principio y del final del archivo y deja solo el texto original
2. Abre el archivo en Python y extrae su contenido como una cadena
3. Crea un TextBlob a partir de la cadena del libro
4. Analiza cada oración del libro en un bucle
   1. Si la polaridad es 1 o -1, guarda la oración en una matriz o lista de mensajes positivos o negativos
5. Al final, imprime todas las oraciones positivas y negativas (por separado) y la cantidad de cada tipo.

Aquí tienes una solución [de ejemplo](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Comprobación de conocimientos

1. El sentimiento se basa en las palabras que se usan en la oración, pero ¿el código *entiende* las palabras?
2. ¿Crees que la polaridad del sentimiento es precisa o, dicho de otro modo, estás *de acuerdo* con las puntuaciones?
   1. En particular, ¿estás de acuerdo o en desacuerdo con la polaridad absolutamente **positiva** de las siguientes oraciones?
      * «¡Qué padre tan excelente tienen, chicas!!», dijo ella cuando se cerró la puerta.
      * «Supongo que ya ha terminado de examinar al señor Darcy», dijo la señorita Bingley; «y dígame, ¿cuál es el resultado?». «Estoy totalmente convencida de que el señor Darcy no tiene ningún defecto».
      * ¡Qué maravillosamente suceden estas cosas!!
      * Siento el mayor rechazo del mundo por ese tipo de cosas.
      * Charlotte es una administradora excelente, me atrevo a decir.
      * «¡Esto es realmente delicioso!
      * Estoy tan feliz!
      * Tu idea de los ponis es encantadora.
   2. Las siguientes tres oraciones recibieron una puntuación de sentimiento absolutamente positivo, pero al leerlas con atención, no son oraciones positivas. ¿Por qué el análisis de sentimientos las consideró positivas?
      * Seré feliz cuando termine su estancia en Netherfield!». «Ojalá pudiera decir algo para consolarla», respondió Elizabeth; «pero está completamente fuera de mi alcance».
      * Si tan solo pudiera verte feliz!
      * Nuestra angustia, querida Lizzy, es muy grande.
   3. ¿Estás de acuerdo o en desacuerdo con la polaridad absolutamente **negativa** de las siguientes oraciones?
      - Todo el mundo está disgustado con su orgullo.
      - «Me gustaría saber cómo se comporta entre desconocidos». «Entonces se enterará, pero prepárese para algo muy espantoso».
      - La pausa fue espantosa para los sentimientos de Elizabeth.
      - Sería espantoso!

✅ Cualquier aficionado a Jane Austen entenderá que suele usar sus libros para criticar los aspectos más ridículos de la sociedad inglesa de la Regencia. Elizabeth Bennett, la protagonista de *Orgullo y prejuicio*, es una observadora social perspicaz (como la autora) y su lenguaje suele estar muy matizado. Incluso el señor Darcy (el interés amoroso de la historia) observa el uso juguetón y burlón que Elizabeth hace del lenguaje: «He tenido el placer de conocerla el tiempo suficiente para saber que disfruta mucho expresando ocasionalmente opiniones que, de hecho, no son las suyas».

---

## 🚀Desafío

¿Puedes mejorar aún más a Marvin extrayendo otras características de las entradas de los usuarios?

## [Cuestionario posterior a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Repaso y estudio autónomo

Hay muchas maneras de extraer el sentimiento de un texto. Piensa en las aplicaciones empresariales que podrían aprovechar esta técnica. Piensa en cómo puede fallar. Lee más sobre sistemas sofisticados y listos para empresas que analizan el sentimiento, como [Azure Text Analysis](https://docs.microsoft.com/azure/cognitive-services/Text-Analytics/how-tos/text-analytics-how-to-sentiment-analysis?tabs=version-3-1?WT.mc_id=academic-77952-leestott). Prueba algunas de las oraciones de Orgullo y prejuicio anteriores y comprueba si puede detectar los matices.

## Tarea 

[Licencia poética](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->