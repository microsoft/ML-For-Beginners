# Análisis de sentimiento de reseñas de hoteles

Ahora que has explorado el conjunto de datos en detalle, es hora de filtrar las columnas y luego usar técnicas de NLP en el conjunto de datos para obtener nuevos conocimientos sobre los hoteles.

## [Cuestionario previo a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Operaciones de filtrado y análisis de sentimiento

Como probablemente habrás notado, el conjunto de datos tiene algunos problemas. Algunas columnas están llenas de información inútil y otras parecen incorrectas. Si son correctas, no queda claro cómo se calcularon, y no es posible verificar las respuestas de forma independiente con tus propios cálculos.

## Ejercicio: un poco más de procesamiento de datos

Limpia un poco más los datos. Añade columnas que serán útiles más adelante, cambia los valores de otras columnas y elimina por completo ciertas columnas.

1. Procesamiento inicial de columnas

   1. Eliminar `lat` y `lng`

   2. Reemplazar `Hotel_Address` los valores por los siguientes valores (si la dirección contiene el nombre de la ciudad y del país, cambiarla para que solo contenga la ciudad y el país).

      Estas son las únicas ciudades y países del conjunto de datos:

      Ámsterdam, Países Bajos

      Barcelona, España

      Londres, Reino Unido

      Milán, Italia

      París, Francia

      Viena, Austria 

      ```python
      def replace_address(row):
          if "Netherlands" in row["Hotel_Address"]:
              return "Amsterdam, Netherlands"
          elif "Barcelona" in row["Hotel_Address"]:
              return "Barcelona, Spain"
          elif "United Kingdom" in row["Hotel_Address"]:
              return "London, United Kingdom"
          elif "Milan" in row["Hotel_Address"]:        
              return "Milan, Italy"
          elif "France" in row["Hotel_Address"]:
              return "Paris, France"
          elif "Vienna" in row["Hotel_Address"]:
              return "Vienna, Austria" 
      
      # Replace all the addresses with a shortened, more useful form
      df["Hotel_Address"] = df.apply(replace_address, axis = 1)
      # The sum of the value_counts() should add up to the total number of reviews
      print(df["Hotel_Address"].value_counts())
      ```

      Ahora puedes consultar los datos a nivel de país:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Ámsterdam, Países Bajos |    105     |
      | Barcelona, España       |    211     |
      | Londres, Reino Unido |    400     |
      | Milán, Italia           |    162     |
      | París, Francia          |    458     |
      | Viena, Austria        |    158     |

2. Procesar las columnas de metarreseñas de hoteles

  1. Eliminar `Additional_Number_of_Scoring`

  1. Reemplazar `Total_Number_of_Reviews` por el número total de reseñas de ese hotel que realmente están en el conjunto de datos 

  1. Reemplazar `Average_Score` por nuestra puntuación calculada

  ```python
  # Drop `Additional_Number_of_Scoring`
  df.drop(["Additional_Number_of_Scoring"], axis = 1, inplace=True)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Procesar las columnas de reseñas

   1. Eliminar `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` y `days_since_review`

   2. Conservar `Reviewer_Score`, `Negative_Review`, y `Positive_Review` tal como están,
     
   3. Conservar `Tags` por ahora

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Procesar las columnas de reseñadores

  1. Eliminar `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Conservar `Reviewer_Nationality`

### Columnas de etiquetas

La `Tag` columna es problemática porque es una lista (en formato de texto) almacenada en la columna. Lamentablemente, el orden y el número de subsecciones de esta columna no siempre son iguales. A una persona le resulta difícil identificar las frases correctas que le interesan, porque hay 515 000 filas y 1427 hoteles, y cada uno tiene opciones ligeramente distintas entre las que puede elegir un reseñador. Aquí es donde destaca el NLP. Puedes analizar el texto, encontrar las frases más comunes y contarlas.

Lamentablemente, no nos interesan las palabras sueltas, sino las frases de varias palabras (por ejemplo, *Viaje de negocios*). Ejecutar un algoritmo de distribución de frecuencias de frases de varias palabras con tantos datos (6 762 646 palabras) podría llevar muchísimo tiempo, pero, sin examinar los datos, parecería un gasto necesario. Aquí es donde resulta útil el análisis exploratorio de datos, porque ya has visto una muestra de las etiquetas, como `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , puedes empezar a preguntarte si es posible reducir considerablemente el procesamiento que tienes que hacer. Por suerte, sí lo es; pero primero tienes que seguir algunos pasos para determinar qué etiquetas son de interés.

### Filtrado de etiquetas

Recuerda que el objetivo del conjunto de datos es añadir el sentimiento y columnas que te ayuden a elegir el mejor hotel (para ti o, quizá, para un cliente que te haya encargado crear un bot que recomiende hoteles). Debes preguntarte si las etiquetas son útiles o no en el conjunto de datos final. Esta es una interpretación (si necesitaras el conjunto de datos para otros fines, podrían incluirse etiquetas distintas/entre las seleccionadas):

1. El tipo de viaje es pertinente y debe conservarse
2. El tipo de grupo de huéspedes es importante y debe conservarse
3. El tipo de habitación, suite o estudio en que se alojó el huésped no es pertinente (básicamente, todos los hoteles tienen las mismas habitaciones)
4. El dispositivo desde el que se envió la reseña no es pertinente
5. El número de noches que se alojó el reseñador *podría* ser pertinente si asociaras las estancias más largas con una mayor satisfacción con el hotel, pero es una suposición forzada y probablemente no sea pertinente

En resumen, **conserva 2 tipos de etiquetas y elimina las demás**.

En primer lugar, no querrás contar las etiquetas hasta que tengan un formato mejor, lo que significa quitar los corchetes y las comillas. Puedes hacerlo de varias maneras, pero te conviene elegir la más rápida, ya que procesar muchos datos puede llevar mucho tiempo. Por suerte, pandas ofrece una forma sencilla de realizar cada uno de estos pasos.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Cada etiqueta queda más o menos así: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

A continuación encontramos un problema. Algunas reseñas, o filas, tienen 5 columnas; otras, 3 o 6. Esto se debe a cómo se creó el conjunto de datos y es difícil de corregir. Quieres obtener un recuento de frecuencia de cada frase, pero aparecen en distinto orden en cada reseña, por lo que el recuento podría ser incorrecto y un hotel podría no recibir una etiqueta que merece.

En su lugar, aprovecharás el distinto orden, ya que cada etiqueta consta de varias palabras y, además, está separada por una coma! La forma más sencilla de hacerlo es crear 6 columnas temporales, colocando cada etiqueta en la columna correspondiente a su posición. Luego puedes combinar las 6 columnas en una sola columna grande y ejecutar el `value_counts()` método en la columna resultante. Al imprimirla, verás que había 2428 etiquetas únicas. Aquí tienes una pequeña muestra:

| Etiqueta                            | Recuento  |
| ------------------------------ | ------ |
| Viaje de ocio                   | 417778 |
| Enviado desde un dispositivo móvil | 307640 |
| Pareja                         | 252294 |
| Se alojó 1 noche                 | 193645 |
| Se alojó 2 noches                | 133937 |
| Viajero solo                  | 108545 |
| Se alojó 3 noches                | 95821  |
| Viaje de negocios                  | 82939  |
| Grupo                          | 65392  |
| Familia con niños pequeños     | 61015  |
| Se alojó 4 noches                | 47817  |
| Habitación doble                    | 35207  |
| Habitación doble estándar           | 32248  |
| Habitación doble superior           | 31393  |
| Familia con hijos mayores     | 26349  |
| Habitación doble deluxe             | 24823  |
| Habitación doble o con dos camas individuales            | 22393  |
| Se alojó 5 noches                | 20845  |
| Habitación doble estándar o con dos camas individuales   | 17483  |
| Habitación doble clásica            | 16989  |
| Habitación doble superior o con dos camas individuales   | 13570  |
| 2 habitaciones                        | 12393  |

Algunas de las etiquetas comunes, como `Submitted from a mobile device` no nos sirven, así que quizá convendría eliminarlas antes de contar la frecuencia de las frases; sin embargo, es una operación tan rápida que puedes dejarlas y simplemente ignorarlas.

### Eliminar las etiquetas de duración de la estancia

Eliminar estas etiquetas es el primer paso; reduce ligeramente la cantidad total de etiquetas que hay que considerar. Ten en cuenta que no las eliminas del conjunto de datos, sino que simplemente decides no tenerlas en cuenta al contar los valores que/se conservan en el conjunto de datos de reseñas.

| Duración de la estancia   | Recuento  |
| ---------------- | ------ |
| Se alojó 1 noche   | 193645 |
| Se alojó 2 noches | 133937 |
| Se alojó 3 noches  | 95821  |
| Se alojó 4 noches | 47817  |
| Se alojó 5 noches  | 20845  |
| Se alojó 6 noches | 9776   |
| Se alojó 7 noches  | 7399   |
| Se alojó 8 noches | 2502   |
| Se alojó 9 noches  | 1293   |
| ...              | ...    |

Hay una gran variedad de habitaciones, suites, estudios, apartamentos y demás. En general, todos significan más o menos lo mismo y no son pertinentes para ti, así que elimínalos de la selección.

| Tipo de habitación                  | Recuento |
| ----------------------------- | ----- |
| Habitación doble                   | 35207 |
| Habitación doble estándar         | 32248 |
| Habitación doble superior          | 31393 |
| Habitación doble deluxe           | 24823 |
| Habitación doble o con dos camas individuales           | 22393 |
| Habitación doble estándar o con dos camas individuales | 17483 |
| Habitación doble clásica           | 16989 |
| Habitación doble superior o con dos camas individuales | 13570 |

Por último, y esto es estupendo (porque apenas requirió procesamiento), te quedarás con las siguientes *útiles* etiquetas:

| Etiqueta                                           | Recuento  |
| --------------------------------------------- | ------ |
| Viaje de ocio                                  | 417778 |
| Pareja                                        | 252294 |
| Viajero solo                                | 108545 |
| Viaje de negocios                                 | 82939  |
| Grupo (combinado con «Viajeros con amigos») | 67535  |
| Familia con niños pequeños                    | 61015  |
| Familia con hijos mayores                   | 26349  |
| Con una mascota                                   | 1405   |

Se podría argumentar que `Travellers with friends` es lo mismo que `Group` más o menos, y sería razonable combinar ambas, como se muestra arriba. El código para identificar las etiquetas correctas está en [el cuaderno Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

El último paso es crear nuevas columnas para cada una de estas etiquetas. Luego, en cada fila de reseña, si la `Tag` columna coincide con una de las nuevas columnas, añade un 1; si no, añade un 0. El resultado final será un recuento de cuántos reseñadores eligieron este hotel (en total) por ejemplo, para viajes de negocios frente a viajes de ocio, o para llevar una mascota; esta información es útil al recomendar un hotel.

```python
# Process the Tags into new columns
# The file Hotel_Reviews_Tags.py, identifies the most important tags
# Leisure trip, Couple, Solo traveler, Business trip, Group combined with Travelers with friends, 
# Family with young children, Family with older children, With a pet
df["Leisure_trip"] = df.Tags.apply(lambda tag: 1 if "Leisure trip" in tag else 0)
df["Couple"] = df.Tags.apply(lambda tag: 1 if "Couple" in tag else 0)
df["Solo_traveler"] = df.Tags.apply(lambda tag: 1 if "Solo traveler" in tag else 0)
df["Business_trip"] = df.Tags.apply(lambda tag: 1 if "Business trip" in tag else 0)
df["Group"] = df.Tags.apply(lambda tag: 1 if "Group" in tag or "Travelers with friends" in tag else 0)
df["Family_with_young_children"] = df.Tags.apply(lambda tag: 1 if "Family with young children" in tag else 0)
df["Family_with_older_children"] = df.Tags.apply(lambda tag: 1 if "Family with older children" in tag else 0)
df["With_a_pet"] = df.Tags.apply(lambda tag: 1 if "With a pet" in tag else 0)

```

### Guarda tu archivo

Por último, guarda el conjunto de datos tal como está ahora con un nombre nuevo.

```python
df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1, inplace=True)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operaciones de análisis de sentimiento

En esta última sección, aplicarás el análisis de sentimiento a las columnas de reseñas y guardarás los resultados en un conjunto de datos.

## Ejercicio: cargar y guardar los datos filtrados

Ten en cuenta que ahora estás cargando el conjunto de datos filtrado que se guardó en la sección anterior, **no** el conjunto de datos original.

```python
import time
import pandas as pd
import nltk as nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
nltk.download('vader_lexicon')

# Load the filtered hotel reviews from CSV
df = pd.read_csv('../../data/Hotel_Reviews_Filtered.csv')

# You code will be added here


# Finally remember to save the hotel reviews with new NLP data added
print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r'../data/Hotel_Reviews_NLP.csv', index = False)
```

### Eliminar las palabras vacías

Si ejecutaras el análisis de sentimiento en las columnas de reseñas negativas y positivas, podría tardar mucho. En las pruebas con una laptop potente y una CPU rápida, tardó entre 12 y 14 minutos, según la biblioteca de análisis de sentimiento utilizada. Es un tiempo (relativamente) largo, así que vale la pena investigar si se puede acelerar. 

Eliminar las palabras vacías, es decir, las palabras comunes en inglés que no cambian el sentimiento de una oración, es el primer paso. Al eliminarlas, el análisis de sentimiento debería ejecutarse más rápido, sin perder precisión (ya que las palabras vacías no afectan al sentimiento, pero sí ralentizan el análisis). 

La reseña negativa más larga tenía 395 palabras, pero, tras eliminar las palabras vacías, se queda en 195 palabras.

Eliminar las palabras vacías también es una operación rápida: quitarlas de 2 columnas de reseñas con más de 515 000 filas tardó 3,3 segundos en el dispositivo de prueba. En tu caso, podría tardar un poco más o menos, según la velocidad de la CPU de tu dispositivo, la RAM, si tienes o no un SSD y otros factores. Como la operación es relativamente breve, vale la pena realizarla si mejora el tiempo del análisis de sentimiento.

```python
from nltk.corpus import stopwords

# Load the hotel reviews from CSV
df = pd.read_csv("../../data/Hotel_Reviews_Filtered.csv")

# Remove stop words - can be slow for a lot of text!
# Ryan Han (ryanxjhan on Kaggle) has a great post measuring performance of different stop words removal approaches
# https://www.kaggle.com/ryanxjhan/fast-stop-words-removal # using the approach that Ryan recommends
start = time.time()
cache = set(stopwords.words("english"))
def remove_stopwords(review):
    text = " ".join([word for word in review.split() if word not in cache])
    return text

# Remove the stop words from both columns
df.Negative_Review = df.Negative_Review.apply(remove_stopwords)   
df.Positive_Review = df.Positive_Review.apply(remove_stopwords)
```

### Realizar el análisis de sentimiento

Ahora debes calcular el análisis de sentimiento para las columnas de reseñas negativas y positivas y almacenar el resultado en 2 columnas nuevas. Para evaluar el sentimiento, lo compararás con la puntuación que el reseñador asignó a la misma reseña. Por ejemplo, si el análisis de sentimiento determina que la reseña negativa tenía un sentimiento de 1 (sentimiento extremadamente positivo) y que la reseña positiva tenía un sentimiento de 1, pero el reseñador asignó al hotel la puntuación más baja posible, entonces el texto de la reseña no coincide con la puntuación o el analizador de sentimiento no pudo reconocer correctamente el sentimiento. Es de esperar que algunas puntuaciones de sentimiento sean completamente incorrectas, y a menudo esto tendrá una explicación; por ejemplo, la reseña podría ser extremadamente sarcástica («Por supuesto que ME ENCANTÓ dormir en una habitación sin calefacción») y el analizador de sentimiento podría interpretarla como positiva, aunque cualquier persona que la leyera se daría cuenta de que es sarcasmo. 

NLTK ofrece distintos analizadores de sentimiento para aprender a usarlos; puedes intercambiarlos y comprobar si el análisis de sentimiento es más o menos preciso. Aquí se utiliza el análisis de sentimiento VADER.

> Hutto, C.J. y Gilbert, E.E. (2014). VADER: Un modelo parsimonioso basado en reglas para el análisis de sentimientos de textos de redes sociales. Octava Conferencia Internacional sobre Weblogs y Redes Sociales (ICWSM-14). Ann Arbor, MI, junio de 2014.

```python
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Create the vader sentiment analyser (there are others in NLTK you can try too)
vader_sentiment = SentimentIntensityAnalyzer()
# Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. Eighth International Conference on Weblogs and Social Media (ICWSM-14). Ann Arbor, MI, June 2014.

# There are 3 possibilities of input for a review:
# It could be "No Negative", in which case, return 0
# It could be "No Positive", in which case, return 0
# It could be a review, in which case calculate the sentiment
def calc_sentiment(review):    
    if review == "No Negative" or review == "No Positive":
        return 0
    return vader_sentiment.polarity_scores(review)["compound"]    
```

Más adelante, cuando estés listo para calcular el sentimiento, puedes aplicarlo a cada reseña de la siguiente manera:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Esto tarda aproximadamente 120 segundos en mi computadora, pero el tiempo variará según la computadora. Si quieres imprimir los resultados y comprobar si el sentimiento coincide con la reseña:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Lo último que debes hacer con el archivo antes de usarlo en el desafío es guardarlo! También deberías considerar reordenar todas tus columnas nuevas para que sea más fácil trabajar con ellas (para una persona, es un cambio cosmético).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Deberías ejecutar todo el código de [el cuaderno de análisis](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (después de haber ejecutado [tu cuaderno de filtrado](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) para generar el archivo Hotel_Reviews_Filtered.csv).

A modo de repaso, los pasos son:

1. Archivo del conjunto de datos original **Hotel_Reviews.csv** se explora en la lección anterior con [el cuaderno explorador](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv se filtra con [el cuaderno de filtrado](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) y da como resultado **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv se procesa con [el cuaderno de análisis de sentimientos](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) y da como resultado **Hotel_Reviews_NLP.csv**
4. Usa Hotel_Reviews_NLP.csv en el desafío de NLP que aparece a continuación

### Conclusión

Al comenzar, tenías un conjunto de datos con columnas y datos, pero no todo podía verificarse ni utilizarse. Has explorado los datos, filtrado lo que no necesitas, convertido las etiquetas en algo útil, calculado tus propios promedios y agregado algunas columnas de sentimiento. Y, con suerte, has aprendido cosas interesantes sobre el procesamiento del lenguaje natural.

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Desafío

Ahora que has analizado el sentimiento de tu conjunto de datos, comprueba si puedes usar estrategias que hayas aprendido en este plan de estudios (¿quizás agrupamiento?) para determinar patrones relacionados con el sentimiento. 

## Repaso y estudio autónomo

Realiza [este módulo de Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) para aprender más y utilizar distintas herramientas para explorar el sentimiento en los textos.
## Tarea 

[Prueba con un conjunto de datos diferente](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->