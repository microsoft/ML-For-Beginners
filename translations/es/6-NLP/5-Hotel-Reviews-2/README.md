# Análisis de sentimiento de reseñas de hoteles

Ahora que has explorado el conjunto de datos en detalle, es hora de filtrar las columnas y, después, usar técnicas de PLN en el conjunto de datos para obtener nuevos conocimientos sobre los hoteles.

## [Cuestionario previo a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Operaciones de filtrado y análisis de sentimiento

Como probablemente habrás notado, el conjunto de datos tiene algunos problemas. Algunas columnas están llenas de información inútil y otras parecen incorrectas. Si son correctas, no queda claro cómo se calcularon, y no es posible verificar las respuestas de forma independiente con tus propios cálculos.

## Ejercicio: un poco más de procesamiento de datos

Limpia un poco más los datos. Añade columnas que serán útiles más adelante, cambia los valores de otras columnas y elimina por completo algunas columnas.

1. Procesamiento inicial de las columnas

   1. Elimina `lat` y `lng`

   2. Sustituye `Hotel_Address` los valores por los siguientes (si la dirección contiene el nombre de la ciudad y el país, cámbiala para que solo indique la ciudad y el país).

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

      Ahora puedes consultar datos a nivel de país:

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

2. Procesamiento de las columnas de metarreseñas de hoteles

  1. Elimina `Additional_Number_of_Scoring`

  1. Sustituye `Total_Number_of_Reviews` por el número total de reseñas de ese hotel que realmente están en el conjunto de datos 

  1. Sustituye `Average_Score` por la puntuación que hemos calculado

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Procesamiento de las columnas de reseñas

   1. Elimina `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` y `days_since_review`

   2. Conserva `Reviewer_Score`, `Negative_Review`, y `Positive_Review` tal como están,
     
   3. Conserva `Tags` por ahora

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Procesamiento de las columnas de los reseñadores

  1. Elimina `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Conserva `Reviewer_Nationality`

### Columnas de etiquetas

La `Tag` columna es problemática porque es una lista (en formato de texto) almacenada en la columna. Lamentablemente, el orden y la cantidad de subsecciones de esta columna no siempre son iguales. A una persona le resulta difícil identificar las frases correctas que le interesan, porque hay 515 000 filas y 1427 hoteles, y cada uno tiene opciones ligeramente diferentes entre las que el reseñador puede elegir. Aquí es donde destaca el PLN. Puedes analizar el texto, encontrar las frases más comunes y contarlas.

Lamentablemente, no nos interesan las palabras sueltas, sino las frases de varias palabras (por ejemplo, *Viaje de negocios*). Ejecutar un algoritmo de distribución de frecuencias de frases de varias palabras sobre tantos datos (6 762 646 palabras) podría llevar muchísimo tiempo, pero, sin examinar los datos, parecería un gasto necesario. Aquí es donde resulta útil el análisis exploratorio de datos, porque ya has visto una muestra de las etiquetas, como `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , puedes empezar a preguntarte si es posible reducir considerablemente el procesamiento necesario. Por suerte, sí se puede, pero primero debes seguir algunos pasos para determinar qué etiquetas te interesan.

### Filtrado de etiquetas

Recuerda que el objetivo del conjunto de datos es añadir el sentimiento y columnas que te ayuden a elegir el mejor hotel (para ti o, quizá, para un cliente que te encargue crear un bot que recomiende hoteles). Debes preguntarte si las etiquetas son útiles o no en el conjunto de datos final. Esta es una interpretación posible (si necesitaras el conjunto de datos por otros motivos, podrían conservarse etiquetas diferentes/fuera de la selección):

1. El tipo de viaje es pertinente y debe conservarse
2. El tipo de grupo de huéspedes es importante y debe conservarse
3. El tipo de habitación, suite o estudio en el que se alojó el huésped no es pertinente (todos los hoteles tienen básicamente las mismas habitaciones)
4. El dispositivo desde el que se envió la reseña no es pertinente
5. La cantidad de noches que se alojó el reseñador *podría* ser pertinente si se relacionara una estancia más larga con una mayor satisfacción con el hotel, pero es una suposición algo forzada y probablemente no sea pertinente

En resumen, **conserva 2 tipos de etiquetas y elimina las demás**.

Primero, no quieres contar las etiquetas hasta que tengan un formato más adecuado, lo que significa eliminar los corchetes y las comillas. Puedes hacerlo de varias maneras, pero debes elegir la más rápida, ya que procesar muchos datos podría llevar bastante tiempo. Por suerte, pandas ofrece una forma sencilla de realizar cada uno de estos pasos.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Cada etiqueta se convierte en algo como: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

A continuación, encontramos un problema. Algunas reseñas, o filas, tienen 5 columnas, otras 3 y otras 6. Esto se debe a la forma en que se creó el conjunto de datos y es difícil de corregir. Quieres obtener un recuento de frecuencia de cada frase, pero aparecen en distinto orden en cada reseña, así que el recuento podría ser incorrecto y quizá no se asigne a un hotel una etiqueta que debería tener.

En cambio, aprovecharás el distinto orden a nuestro favor, porque cada etiqueta tiene varias palabras y, además, está separada por una coma! La forma más sencilla de hacerlo es crear 6 columnas temporales e insertar cada etiqueta en la columna correspondiente a su posición. Después, puedes combinar las 6 columnas en una sola columna grande y ejecutar el `value_counts()` método en la columna resultante. Al imprimirla, verás que había 2428 etiquetas únicas. Aquí tienes una pequeña muestra:

| Etiqueta                            | Recuento  |
| ------------------------------ | ------ |
| Viaje de ocio                   | 417778 |
| Enviado desde un dispositivo móvil | 307640 |
| Pareja                         | 252294 |
| Estancia de 1 noche                 | 193645 |
| Estancia de 2 noches                | 133937 |
| Viajero solo                  | 108545 |
| Estancia de 3 noches                | 95821  |
| Viaje de negocios                  | 82939  |
| Grupo                          | 65392  |
| Familia con niños pequeños     | 61015  |
| Estancia de 4 noches                | 47817  |
| Habitación doble                    | 35207  |
| Habitación doble estándar           | 32248  |
| Habitación doble superior           | 31393  |
| Familia con niños mayores     | 26349  |
| Habitación doble de lujo             | 24823  |
| Habitación doble o con dos camas individuales            | 22393  |
| Estancia de 5 noches                | 20845  |
| Habitación doble estándar o con dos camas individuales   | 17483  |
| Habitación doble clásica            | 16989  |
| Habitación doble superior o con dos camas individuales   | 13570  |
| 2 habitaciones                        | 12393  |

Algunas etiquetas comunes, como `Submitted from a mobile device` , no nos sirven, así que quizá convenga eliminarlas antes de contar la frecuencia de las frases; sin embargo, es una operación tan rápida que puedes dejarlas y simplemente ignorarlas.

### Eliminación de las etiquetas de duración de la estancia

Eliminar estas etiquetas es el primer paso y reduce ligeramente la cantidad total de etiquetas que se deben considerar. Ten en cuenta que no las eliminas del conjunto de datos, sino que solo decides no considerarlas como valores que se deben contar y/conservar en el conjunto de datos de reseñas.

| Duración de la estancia   | Recuento  |
| ---------------- | ------ |
| Estancia de 1 noche   | 193645 |
| Estancia de 2 noches | 133937 |
| Estancia de 3 noches  | 95821  |
| Estancia de 4 noches | 47817  |
| Estancia de 5 noches  | 20845  |
| Estancia de 6 noches | 9776   |
| Estancia de 7 noches  | 7399   |
| Estancia de 8 noches | 2502   |
| Estancia de 9 noches  | 1293   |
| ...              | ...    |

Hay una enorme variedad de habitaciones, suites, estudios, apartamentos, etc. Todas significan más o menos lo mismo y no son relevantes para ti, así que no las incluyas en el análisis.

| Tipo de habitación                  | Recuento |
| ----------------------------- | ----- |
| Habitación doble                   | 35207 |
| Habitación doble estándar         | 32248 |
| Habitación doble superior          | 31393 |
| Habitación doble de lujo           | 24823 |
| Habitación doble o con dos camas individuales           | 22393 |
| Habitación doble estándar o con dos camas individuales | 17483 |
| Habitación doble clásica           | 16989 |
| Habitación doble superior o con dos camas individuales | 13570 |

Por último, y esto es estupendo, (porque no requirió mucho procesamiento), te quedarán las siguientes etiquetas *útiles* :

| Etiqueta                                           | Recuento  |
| --------------------------------------------- | ------ |
| Viaje de ocio                                  | 417778 |
| Pareja                                        | 252294 |
| Viajero solo                                | 108545 |
| Viaje de negocios                                 | 82939  |
| Grupo (combinado con Viajeros con amigos) | 67535  |
| Familia con niños pequeños                    | 61015  |
| Familia con niños mayores                   | 26349  |
| Con una mascota                                   | 1405   |

Podrías argumentar que `Travellers with friends` es lo mismo que `Group` más o menos, y sería razonable combinar ambas etiquetas como se indica arriba. El código para identificar las etiquetas correctas está en [el cuaderno Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

El último paso consiste en crear nuevas columnas para cada una de estas etiquetas. Después, para cada fila de reseña, si la columna `Tag` coincide con una de las nuevas columnas, añade un 1; si no, añade un 0. El resultado final será un recuento de cuántos reseñadores eligieron este hotel (en conjunto) por ejemplo, para viajes de negocios frente a viajes de ocio, o para llevar una mascota; esta es información útil al recomendar un hotel.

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
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operaciones de análisis de sentimiento

En esta sección final, aplicarás el análisis de sentimiento a las columnas de reseñas y guardarás los resultados en un conjunto de datos.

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

### Eliminación de palabras vacías

Si ejecutaras el análisis de sentimiento en las columnas de reseñas negativas y positivas, podría llevar mucho tiempo. En una computadora portátil de prueba potente con una CPU rápida, las pruebas tardaron entre 12 y 14 minutos, según la biblioteca de análisis de sentimiento utilizada. Es un tiempo (relativamente) largo, así que vale la pena investigar si se puede acelerar. 

Eliminar las palabras vacías, es decir, las palabras comunes del inglés que no cambian el sentimiento de una oración, es el primer paso. Al eliminarlas, el análisis de sentimiento debería ejecutarse más rápido sin perder precisión (ya que las palabras vacías no afectan al sentimiento, pero sí ralentizan el análisis). 

La reseña negativa más larga tenía 395 palabras, pero, tras eliminar las palabras vacías, se queda en 195 palabras.

Eliminar las palabras vacías también es una operación rápida: quitar las palabras vacías de 2 columnas de reseñas en 515 000 filas tardó 3,3 segundos en el dispositivo de prueba. En tu caso, podría tardar un poco más o menos, según la velocidad de la CPU del dispositivo, la RAM, si tiene una unidad SSD y otros factores. Como la operación es relativamente breve, merece la pena hacerla si mejora el tiempo del análisis de sentimiento.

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

### Realización del análisis de sentimiento

Ahora debes calcular el análisis de sentimiento para las columnas de reseñas negativas y positivas, y guardar el resultado en 2 columnas nuevas. La prueba consistirá en compararlo con la puntuación que el reseñador dio a esa misma reseña. Por ejemplo, si el análisis de sentimiento determina que la reseña negativa tiene un sentimiento de 1, es decir, un sentimiento (extremadamente positivo) y la reseña positiva tiene un sentimiento de 1, pero el reseñador otorgó al hotel la puntuación más baja posible, entonces el texto de la reseña no coincide con la puntuación o el analizador de sentimiento no pudo reconocer correctamente el sentimiento. Es de esperar que algunas puntuaciones de sentimiento sean completamente erróneas, y a menudo habrá una explicación; por ejemplo, la reseña podría ser extremadamente sarcástica: «Por supuesto que ME ENCANTÓ dormir en una habitación sin calefacción», y el analizador de sentimiento podría interpretarla como positiva, aunque cualquier persona que la leyera entendería el sarcasmo. 

NLTK proporciona distintos analizadores de sentimiento para que aprendas a usarlos; puedes sustituirlos y comprobar si el análisis de sentimiento es más o menos preciso. Aquí se utiliza el análisis de sentimiento VADER.

> Hutto, C.J. y Gilbert, E.E. (2014). VADER: Un modelo parsimonioso basado en reglas para el análisis de sentimientos de textos de redes sociales. Octava Conferencia Internacional sobre Blogs y Redes Sociales (ICWSM-14). Ann Arbor, MI, junio de 2014.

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

Más adelante en tu programa, cuando estés listo para calcular el sentimiento, puedes aplicarlo a cada reseña de la siguiente manera:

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

Lo último que debes hacer con el archivo antes de usarlo en el desafío es guardarlo! También deberías considerar reordenar todas tus columnas nuevas para que sean fáciles de usar (para una persona; es un cambio estético).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Debes ejecutar todo el código de [el cuaderno de análisis](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (después de ejecutar [tu cuaderno de filtrado](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) para generar el archivo Hotel_Reviews_Filtered.csv).

A modo de repaso, estos son los pasos:

1. Archivo del conjunto de datos original **Hotel_Reviews.csv** se explora en la lección anterior con [el cuaderno de exploración](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv se filtra mediante [el cuaderno de filtrado](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) lo que da como resultado **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv se procesa mediante [el cuaderno de análisis de sentimientos](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) lo que da como resultado **Hotel_Reviews_NLP.csv**
4. Usa Hotel_Reviews_NLP.csv en el desafío de NLP que aparece a continuación

### Conclusión

Al empezar, tenías un conjunto de datos con columnas y datos, pero no todo se podía verificar o utilizar. Has explorado los datos, filtrado lo que no necesitas, convertido las etiquetas en algo útil, calculado tus propios promedios y añadido algunas columnas de sentimientos. Esperamos que hayas aprendido cosas interesantes sobre el procesamiento de texto natural.

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Desafío

Ahora que has analizado el sentimiento de tu conjunto de datos, comprueba si puedes usar las estrategias que has aprendido en este plan de estudios (¿quizás la agrupación en clústeres?) para determinar patrones relacionados con el sentimiento. 

## Repaso y estudio autodidacta

Completa [este módulo de Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) para aprender más y usar diferentes herramientas para explorar el sentimiento en el texto.
## Tarea 

[Prueba con otro conjunto de datos](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->