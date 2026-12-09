# Análisis de sentimientos con reseñas de hoteles: procesamiento de los datos

En esta sección, usarás las técnicas de las lecciones anteriores para realizar un análisis exploratorio de datos de un conjunto de datos grande. Una vez que comprendas bien la utilidad de las distintas columnas, aprenderás:

- cómo eliminar las columnas innecesarias
- cómo calcular nuevos datos a partir de las columnas existentes
- cómo guardar el conjunto de datos resultante para usarlo en el desafío final

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Introducción

Hasta ahora has aprendido que los datos de texto son bastante distintos de los datos numéricos. Si se trata de texto escrito o hablado por una persona, se puede analizar para encontrar patrones y frecuencias, sentimientos y significados. Esta lección te presenta un conjunto de datos real con un desafío real: **[515K reseñas de hoteles en Europa](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** e incluye una [licencia CC0: dominio público](https://creativecommons.org/publicdomain/zero/1.0/). Se extrajo de Booking.com a partir de fuentes públicas. El creador del conjunto de datos fue Jiashen Liu.

### Preparación

Necesitarás:

* Poder ejecutar notebooks .ipynb con Python 3
* pandas
* NLTK, [que deberías instalar localmente](https://www.nltk.org/install.html)
* El conjunto de datos disponible en Kaggle [515K reseñas de hoteles en Europa](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Descomprimido, ocupa aproximadamente 230 MB. Descárgalo en la carpeta raíz `/data` asociada a estas lecciones de PLN.

## Análisis exploratorio de datos

Este desafío supone que estás creando un bot para recomendar hoteles mediante el análisis de sentimientos y las puntuaciones de las reseñas de los huéspedes. El conjunto de datos que usarás incluye reseñas de 1493 hoteles distintos en 6 ciudades.

Con Python, un conjunto de datos de reseñas de hoteles y el análisis de sentimientos de NLTK, podrías averiguar:

* ¿Cuáles son las palabras y frases más frecuentes en las reseñas?
* ¿Se correlacionan las *etiquetas* oficiales que describen un hotel con las puntuaciones de las reseñas (por ejemplo, ¿hay más reseñas negativas de un hotel concreto de *Familias con niños pequeños* que de *Viajeros solos*, lo que quizá indique que es mejor para *Viajeros solos*?)
* ¿«Coinciden» las puntuaciones de sentimiento de NLTK con la puntuación numérica del reseñador del hotel?

#### Conjunto de datos

Exploremos el conjunto de datos que has descargado y guardado localmente. Abre el archivo en un editor como VS Code o incluso en Excel.

Los encabezados del conjunto de datos son los siguientes:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Aquí están agrupados de una manera que podría resultar más fácil de examinar:
##### Columnas del hotel

* `Hotel_Name`, `Hotel_Address`, `lat` (latitud), `lng` (longitud)
  * Con *lat* y *lng* podrías crear un mapa con Python que muestre las ubicaciones de los hoteles (quizá con colores distintos para las reseñas negativas y positivas)
  * Hotel_Address no nos resulta obviamente útil, y probablemente lo reemplazaremos por un país para facilitar la clasificación y la búsqueda

**Columnas de metarreseñas del hotel**

* `Average_Score`
  * Según el creador del conjunto de datos, esta columna contiene la *puntuación promedio del hotel, calculada a partir del comentario más reciente del último año*. Parece una forma inusual de calcular la puntuación, pero esos son los datos extraídos, así que por ahora podemos aceptarlos tal cual.

  * ✅ A partir de las otras columnas de estos datos, ¿se te ocurre otra manera de calcular la puntuación promedio?

* `Total_Number_of_Reviews`
  * El número total de reseñas que ha recibido este hotel; no queda claro (sin escribir algo de código) si se refiere a las reseñas del conjunto de datos.
* `Additional_Number_of_Scoring`
  * Esto significa que se dio una puntuación, pero el reseñador no escribió ninguna reseña positiva ni negativa

**Columnas de las reseñas**

- `Reviewer_Score`
  - Es un valor numérico con un máximo de 1 decimal, entre los valores mínimo y máximo de 2.5 y 10
  - No se explica por qué 2.5 es la puntuación más baja posible
- `Negative_Review`
  - Si un reseñador no escribió nada, este campo tendrá el valor «Sin aspectos negativos»
  - Ten en cuenta que un reseñador puede escribir una reseña positiva en la columna de reseñas negativas (por ejemplo, «no hay nada malo en este hotel»)
- `Review_Total_Negative_Word_Counts`
  - Un recuento mayor de palabras negativas indica una puntuación más baja (sin comprobar el sentimiento)
- `Positive_Review`
  - Si un reseñador no escribió nada, este campo tendrá el valor «Sin aspectos positivos»
  - Ten en cuenta que un reseñador puede escribir una reseña negativa en la columna de reseñas positivas (por ejemplo, «este hotel no tiene nada bueno en absoluto»)
- `Review_Total_Positive_Word_Counts`
  - Un recuento mayor de palabras positivas indica una puntuación más alta (sin comprobar el sentimiento)
- `Review_Date` y `days_since_review`
  - A una reseña se le podría aplicar una medida de actualidad o antigüedad (las reseñas más antiguas quizá no sean tan precisas como las más recientes porque cambió la administración del hotel, se hicieron renovaciones, se añadió una piscina, etc.)
- `Tags`
  - Son descripciones breves que un reseñador puede seleccionar para indicar qué tipo de huésped era (por ejemplo, viajaba solo o en familia), qué tipo de habitación tenía, la duración de la estancia y cómo envió la reseña.
  - Por desgracia, usar estas etiquetas es problemático. Consulta la sección siguiente, donde se analiza su utilidad

**Columnas de los reseñadores**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Podría ser un factor en un modelo de recomendación, por ejemplo, si pudieras determinar que los reseñadores más prolíficos, con cientos de reseñas, tendían más a escribir reseñas negativas que positivas. Sin embargo, el reseñador de cada reseña en particular no está identificado con un código único y, por lo tanto, no se puede vincular a un conjunto de reseñas. Hay 30 reseñadores con 100 reseñas o más, pero es difícil ver cómo esto podría ayudar al modelo de recomendación.
- `Reviewer_Nationality`
  - Algunas personas podrían pensar que ciertas nacionalidades tienden más a escribir reseñas positivas o negativas debido a una inclinación nacional. Ten cuidado de incorporar este tipo de ideas anecdóticas en tus modelos. Son estereotipos nacionales (y a veces raciales), y cada reseñador era una persona que escribió una reseña basada en su experiencia. Esta pudo haber estado influida por muchos factores, como sus estancias anteriores en hoteles, la distancia recorrida y su temperamento personal. Es difícil justificar que su nacionalidad fuera la razón de la puntuación de una reseña.

##### Ejemplos

| Puntuación promedio | Número total de reseñas | Puntuación del reseñador | Reseña negativa <br />                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Reseña positiva                 | Etiquetas                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Actualmente esto no es un hotel, sino una obra en construcción Me aterrorizaron desde temprano por la mañana y durante todo el día con un ruido de construcción inaceptable mientras descansaba después de un largo viaje y trabajaba en la habitación La gente trabajó todo el día, por ejemplo, con martillos neumáticos en las habitaciones contiguas Pedí que me cambiaran de habitación, pero no había ninguna habitación silenciosa disponible Para empeorar las cosas, me cobraron de más Me fui por la tarde porque tenía que tomar un vuelo muy temprano y recibí una factura correcta Un día después, el hotel volvió a cobrarme sin mi consentimiento, por encima del precio de la reserva Es un lugar terrible No te castigues reservando aquí | Nada Lugar terrible Aléjate | Viaje de negocios                                Pareja Habitación doble estándar Estancia de 2 noches |

Como puedes ver, este huésped no tuvo una estancia agradable en este hotel. El hotel tiene una buena puntuación promedio de 7.8 y 1945 reseñas, pero este reseñador le dio un 2.5 y escribió 115 palabras sobre lo negativa que fue su estancia. Si no hubiera escrito nada en la columna Positive_Review, podrías suponer que no hubo nada positivo, pero, por desgracia, escribió 7 palabras de advertencia. Si solo contáramos palabras en lugar de su significado o del sentimiento que expresan, podríamos hacernos una idea distorsionada de la intención del reseñador. Curiosamente, su puntuación de 2.5 resulta desconcertante, porque si esa estancia en el hotel fue tan mala, ¿por qué darle algún punto? Si examinas de cerca el conjunto de datos, verás que la puntuación más baja posible es 2.5, no 0. La puntuación más alta posible es 10.

##### Etiquetas

Como se mencionó anteriormente, a primera vista parece lógico usar `Tags` para categorizar los datos. Por desgracia, estas etiquetas no están estandarizadas, lo que significa que en un hotel determinado las opciones podrían ser *Habitación individual*, *Habitación con dos camas individuales* y *Habitación doble*, mientras que en el siguiente hotel podrían ser *Habitación individual de lujo*, *Habitación queen clásica* y *Habitación king ejecutiva*. Puede que sean lo mismo, pero hay tantas variaciones que las opciones son:

1. Intentar cambiar todos los términos a un único estándar, lo cual es muy difícil, porque no queda claro cuál sería la equivalencia en cada caso (por ejemplo, *habitación individual clásica* corresponde a *habitación individual*, pero es mucho más difícil encontrar una equivalencia para *Habitación queen superior con jardín interior o vistas a la ciudad*)

1. Podemos adoptar un enfoque de PLN y medir la frecuencia de ciertos términos como *Viaja solo*, *Viajero de negocios* o *Familia con niños pequeños* en cada hotel, e incluirla en la recomendación

Las etiquetas suelen ser (aunque no siempre) un único campo que contiene una lista de 5 o 6 valores separados por comas, que corresponden al *Tipo de viaje*, *Tipo de huéspedes*, *Tipo de habitación*, *Número de noches* y *Tipo de dispositivo desde el que se envió la reseña*. Sin embargo, como algunos reseñadores no rellenan todos los campos (pueden dejar alguno en blanco), los valores no siempre aparecen en el mismo orden.

Por ejemplo, tomemos *Tipo de grupo*. Hay 1025 posibilidades únicas para este campo en la columna `Tags` y, por desgracia, solo algunas se refieren a un grupo (otras indican el tipo de habitación, etc.). Si filtras únicamente las que mencionan a la familia, los resultados incluyen muchos del tipo *Habitación familiar*. Si incluyes el término *con*, es decir, cuentas los valores *Familia con*, los resultados son mejores: más de 80 000 de los 515 000 resultados contienen la frase «Familia con niños pequeños» o «Familia con niños mayores».

Esto significa que la columna de etiquetas no es completamente inútil para nosotros, pero hará falta algo de trabajo para que sea útil.

##### Puntuación promedio del hotel

Hay varias peculiaridades o discrepancias en el conjunto de datos que no logro explicar, pero aquí las señalo para que las tengas en cuenta al crear tus modelos. Si descubres a qué se deben, ¡cuéntanoslo en la sección de debate!

El conjunto de datos tiene las siguientes columnas relacionadas con la puntuación promedio y el número de reseñas:

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score

El hotel con más reseñas en este conjunto de datos es *Britannia International Hotel Canary Wharf*, con 4789 reseñas de un total de 515 000. Pero si consultamos el valor de `Total_Number_of_Reviews` para este hotel, es 9086. Podrías suponer que hay muchas más puntuaciones sin reseñas, así que quizá deberíamos sumar el valor de la columna `Additional_Number_of_Scoring`. Ese valor es 2682 y, al sumarlo a 4789, obtenemos 7471, que sigue siendo 1615 menos que el valor de `Total_Number_of_Reviews`.

Si consideras las columnas `Average_Score`, podrías suponer que se trata del promedio de las reseñas del conjunto de datos, pero la descripción de Kaggle dice: «*Puntuación promedio del hotel, calculada a partir del comentario más reciente del último año*». Eso no parece muy útil, pero podemos calcular nuestro propio promedio a partir de las puntuaciones de las reseñas del conjunto de datos. Tomando como ejemplo el mismo hotel, la puntuación promedio del hotel es 7.1, pero la puntuación calculada (el promedio de las puntuaciones de los reseñadores *del* conjunto de datos) es 6.8. Es un valor cercano, pero no igual, y solo podemos suponer que las puntuaciones de las reseñas de `Additional_Number_of_Scoring` hicieron subir el promedio a 7.1. Por desgracia, sin forma de comprobar o demostrar esa afirmación, resulta difícil usar o confiar en `Average_Score`, `Additional_Number_of_Scoring` y `Total_Number_of_Reviews` cuando se basan en datos que no tenemos, o hacen referencia a ellos.

Para complicar aún más las cosas, el hotel con el segundo mayor número de reseñas tiene una puntuación promedio calculada de 8.12, y el valor de `Average_Score` en el conjunto de datos es 8.1. ¿Es una coincidencia que la puntuación sea correcta, o hay una discrepancia con el primer hotel?

Como cabe la posibilidad de que estos hoteles sean valores atípicos y de que quizá la mayoría de los valores coincidan (aunque algunos no lo hagan por algún motivo), a continuación escribiremos un programa breve para explorar los valores del conjunto de datos y determinar el uso correcto (o la falta de uso) de estos valores.

> 🚨 Una nota de precaución
>
> Al trabajar con este conjunto de datos, escribirás código que calcula algo a partir del texto sin tener que leerlo ni analizarlo tú mismo. Esta es la esencia del PLN: interpretar el significado o el sentimiento sin que tenga que hacerlo una persona. Sin embargo, es posible que leas algunas de las reseñas negativas. Te recomendaría que no lo hicieras, porque no es necesario. Algunas son absurdas o son reseñas negativas irrelevantes sobre hoteles, como «El tiempo no estuvo muy bien», algo que escapa al control del hotel o, de hecho, de cualquier persona. Pero algunas reseñas también tienen un lado oscuro. A veces, las reseñas negativas son racistas, sexistas o discriminatorias por edad. Esto es lamentable, pero esperable en un conjunto de datos extraído de un sitio web público. Algunos usuarios dejan reseñas que podrías encontrar desagradables, incómodas o perturbadoras. Es mejor dejar que el código mida el sentimiento que leerlas tú mismo y sentirte mal. Dicho esto, son una minoría quienes escriben ese tipo de cosas, pero existen. 

## Ejercicio - Exploración de datos
### Cargar los datos

Ya basta de examinar los datos visualmente; ahora escribirás código y obtendrás algunas respuestas. Esta sección usa la biblioteca pandas. Tu primera tarea es asegurarte de poder cargar y leer los datos CSV. La biblioteca pandas cuenta con un cargador CSV rápido, y el resultado se coloca en un dataframe, como en lecciones anteriores. El CSV que vamos a cargar tiene más de medio millón de filas, pero solo 17 columnas. Pandas ofrece muchas formas potentes de interactuar con un dataframe, incluida la posibilidad de realizar operaciones en cada fila. 

A partir de aquí, en esta lección habrá fragmentos de código, algunas explicaciones del código y un análisis de lo que significan los resultados. Usa el archivo _notebook.ipynb_ incluido para escribir tu código.

Empecemos por cargar el archivo de datos que usarás:

```python
# Load the hotel reviews from CSV
import pandas as pd
import time
# importing time so the start and end time can be used to calculate file loading time
print("Loading data file now, this could take a while depending on file size")
start = time.time()
# df is 'DataFrame' - make sure you downloaded the file to the data folder
df = pd.read_csv('../../data/Hotel_Reviews.csv')
end = time.time()
print("Loading took " + str(round(end - start, 2)) + " seconds")
```

Ahora que los datos están cargados, podemos realizar algunas operaciones con ellos. Mantén este código al principio de tu programa para la siguiente parte.

## Explorar los datos

En este caso, los datos ya están *limpios*, lo que significa que están listos para usarse y no contienen caracteres de otros idiomas que puedan confundir a los algoritmos que esperan únicamente caracteres en inglés. 

✅ Puede que tengas que trabajar con datos que requieran un procesamiento inicial para darles formato antes de aplicar técnicas de PLN, pero esta vez no. Si tuvieras que hacerlo, ¿cómo tratarías los caracteres que no son del inglés?

Tómate un momento para asegurarte de que, una vez cargados los datos, puedes explorarlos con código. Es muy fácil querer centrarte en las columnas `Negative_Review` y `Positive_Review`. Están llenas de texto natural para que lo procesen tus algoritmos de PLN. ¡Pero espera! Antes de pasar al PLN y al análisis de sentimiento, debes seguir el código siguiente para comprobar si los valores indicados en el conjunto de datos coinciden con los valores que calculas con pandas.

## Operaciones con dataframes

La primera tarea de esta lección es comprobar si las siguientes afirmaciones son correctas escribiendo código que examine el dataframe (sin modificarlo).

> Como ocurre con muchas tareas de programación, hay varias formas de hacerlo, pero un buen consejo es optar por la manera más sencilla que puedas, sobre todo si así te resultará más fácil entender el código cuando vuelvas a él en el futuro. Con los dataframes, hay una API completa que suele ofrecer una forma eficiente de hacer lo que quieres.

Considera las siguientes preguntas como tareas de programación e intenta responderlas sin mirar la solución. 

1. Imprime la *forma* del dataframe que acabas de cargar (la forma es el número de filas y columnas)
2. Calcula la frecuencia de las nacionalidades de los usuarios:
   1. ¿Cuántos valores distintos hay en la columna `Reviewer_Nationality` y cuáles son?
   2. ¿Cuál es la nacionalidad de usuario más común en el conjunto de datos (imprime el país y el número de reseñas)?
   3. ¿Cuáles son las siguientes 10 nacionalidades más frecuentes y cuál es su frecuencia?
3. ¿Cuál fue el hotel con más reseñas para cada una de las 10 nacionalidades de usuarios más frecuentes?
4. ¿Cuántas reseñas hay por hotel (frecuencia de cada hotel) en el conjunto de datos?
5. Aunque el conjunto de datos incluye una columna `Average_Score` para cada hotel, también puedes calcular una puntuación media (obteniendo la media de todas las puntuaciones de los usuarios del conjunto de datos para cada hotel). Añade a tu dataframe una nueva columna con el encabezado `Calc_Average_Score` que contenga esa media calculada. 
6. ¿Hay hoteles que tengan los mismos valores (redondeados a 1 decimal) de `Average_Score` y `Calc_Average_Score`?
   1. Intenta escribir una función de Python que reciba una Serie (fila) como argumento y compare los valores, e imprima un mensaje cuando no sean iguales. Luego, usa el método `.apply()` para procesar cada fila con la función.
7. Calcula e imprime cuántas filas tienen el valor "No Negative" en la columna `Negative_Review`
8. Calcula e imprime cuántas filas tienen el valor "No Positive" en la columna `Positive_Review`
9. Calcula e imprime cuántas filas tienen el valor "No Positive" en la columna `Positive_Review` **y** el valor "No Negative" en la columna `Negative_Review`
### Respuestas de código

1. Imprime la *forma* del dataframe que acabas de cargar (la forma es el número de filas y columnas)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Calcula la frecuencia de las nacionalidades de los usuarios:

   1. ¿Cuántos valores distintos hay en la columna `Reviewer_Nationality` y cuáles son?
   2. ¿Cuál es la nacionalidad de usuario más común en el conjunto de datos (imprime el país y el número de reseñas)?

   ```python
   # value_counts() creates a Series object that has index and values in this case, the country and the frequency they occur in reviewer nationality
   nationality_freq = df["Reviewer_Nationality"].value_counts()
   print("There are " + str(nationality_freq.size) + " different nationalities")
   # print first and last rows of the Series. Change to nationality_freq.to_string() to print all of the data
   print(nationality_freq) 
   
   There are 227 different nationalities
    United Kingdom               245246
    United States of America      35437
    Australia                     21686
    Ireland                       14827
    United Arab Emirates          10235
                                  ...  
    Comoros                           1
    Palau                             1
    Northern Mariana Islands          1
    Cape Verde                        1
    Guinea                            1
   Name: Reviewer_Nationality, Length: 227, dtype: int64
   ```

   3. ¿Cuáles son las siguientes 10 nacionalidades más frecuentes y cuál es su frecuencia?

      ```python
      print("The highest frequency reviewer nationality is " + str(nationality_freq.index[0]).strip() + " with " + str(nationality_freq[0]) + " reviews.")
      # Notice there is a leading space on the values, strip() removes that for printing
      # What is the top 10 most common nationalities and their frequencies?
      print("The next 10 highest frequency reviewer nationalities are:")
      print(nationality_freq[1:11].to_string())
      
      The highest frequency reviewer nationality is United Kingdom with 245246 reviews.
      The next 10 highest frequency reviewer nationalities are:
       United States of America     35437
       Australia                    21686
       Ireland                      14827
       United Arab Emirates         10235
       Saudi Arabia                  8951
       Netherlands                   8772
       Switzerland                   8678
       Germany                       7941
       Canada                        7894
       France                        7296
      ```

3. ¿Cuál fue el hotel con más reseñas para cada una de las 10 nacionalidades de usuarios más frecuentes?

   ```python
   # What was the most frequently reviewed hotel for the top 10 nationalities
   # Normally with pandas you will avoid an explicit loop, but wanted to show creating a new dataframe using criteria (don't do this with large amounts of data because it could be very slow)
   for nat in nationality_freq[:10].index:
      # First, extract all the rows that match the criteria into a new dataframe
      nat_df = df[df["Reviewer_Nationality"] == nat]   
      # Now get the hotel freq
      freq = nat_df["Hotel_Name"].value_counts()
      print("The most reviewed hotel for " + str(nat).strip() + " was " + str(freq.index[0]) + " with " + str(freq[0]) + " reviews.") 
      
   The most reviewed hotel for United Kingdom was Britannia International Hotel Canary Wharf with 3833 reviews.
   The most reviewed hotel for United States of America was Hotel Esther a with 423 reviews.
   The most reviewed hotel for Australia was Park Plaza Westminster Bridge London with 167 reviews.
   The most reviewed hotel for Ireland was Copthorne Tara Hotel London Kensington with 239 reviews.
   The most reviewed hotel for United Arab Emirates was Millennium Hotel London Knightsbridge with 129 reviews.
   The most reviewed hotel for Saudi Arabia was The Cumberland A Guoman Hotel with 142 reviews.
   The most reviewed hotel for Netherlands was Jaz Amsterdam with 97 reviews.
   The most reviewed hotel for Switzerland was Hotel Da Vinci with 97 reviews.
   The most reviewed hotel for Germany was Hotel Da Vinci with 86 reviews.
   The most reviewed hotel for Canada was St James Court A Taj Hotel London with 61 reviews.
   ```

4. ¿Cuántas reseñas hay por hotel (frecuencia de cada hotel) en el conjunto de datos?

   ```python
   # First create a new dataframe based on the old one, removing the uneeded columns
   hotel_freq_df = df.drop(["Hotel_Address", "Additional_Number_of_Scoring", "Review_Date", "Average_Score", "Reviewer_Nationality", "Negative_Review", "Review_Total_Negative_Word_Counts", "Positive_Review", "Review_Total_Positive_Word_Counts", "Total_Number_of_Reviews_Reviewer_Has_Given", "Reviewer_Score", "Tags", "days_since_review", "lat", "lng"], axis = 1)
   
   # Group the rows by Hotel_Name, count them and put the result in a new column Total_Reviews_Found
   hotel_freq_df['Total_Reviews_Found'] = hotel_freq_df.groupby('Hotel_Name').transform('count')
   
   # Get rid of all the duplicated rows
   hotel_freq_df = hotel_freq_df.drop_duplicates(subset = ["Hotel_Name"])
   display(hotel_freq_df) 
   ```
   |                 Hotel_Name                 | Total_Number_of_Reviews | Total_Reviews_Found |
   | :----------------------------------------: | :---------------------: | :-----------------: |
   | Britannia International Hotel Canary Wharf |          9086           |        4789         |
   |    Park Plaza Westminster Bridge London    |          12158          |        4169         |
   |   Copthorne Tara Hotel London Kensington   |          7105           |        3578         |
   |                    ...                     |           ...           |         ...         |
   |       Mercure Paris Porte d Orleans        |           110           |         10          |
   |                Hotel Wagner                |          135           |         10          |
   |            Hotel Gallitzinberg             |          173           |          8          |
   
   Puede que notes que los resultados *contados en el conjunto de datos* no coinciden con el valor de `Total_Number_of_Reviews`. No está claro si este valor del conjunto de datos representa el número total de reseñas que tenía el hotel, aunque no se hayan extraído todas, o si corresponde a algún otro cálculo. `Total_Number_of_Reviews` no se usa en el modelo debido a esta falta de claridad.

5. Aunque el conjunto de datos incluye una columna `Average_Score` para cada hotel, también puedes calcular una puntuación media (obteniendo la media de todas las puntuaciones de los usuarios del conjunto de datos para cada hotel). Añade a tu dataframe una nueva columna con el encabezado `Calc_Average_Score` que contenga esa media calculada. Imprime las columnas `Hotel_Name`, `Average_Score` y `Calc_Average_Score`.

   ```python
   # define a function that takes a row and performs some calculation with it
   def get_difference_review_avg(row):
     return row["Average_Score"] - row["Calc_Average_Score"]
   
   # 'mean' is mathematical word for 'average'
   df['Calc_Average_Score'] = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
   
   # Add a new column with the difference between the two average scores
   df["Average_Score_Difference"] = df.apply(get_difference_review_avg, axis = 1)
   
   # Create a df without all the duplicates of Hotel_Name (so only 1 row per hotel)
   review_scores_df = df.drop_duplicates(subset = ["Hotel_Name"])
   
   # Sort the dataframe to find the lowest and highest average score difference
   review_scores_df = review_scores_df.sort_values(by=["Average_Score_Difference"])
   
   display(review_scores_df[["Average_Score_Difference", "Average_Score", "Calc_Average_Score", "Hotel_Name"]])
   ```

   También puede que te preguntes por el valor `Average_Score` y por qué a veces difiere de la puntuación media calculada. Como no podemos saber por qué algunos valores coinciden y otros presentan una diferencia, en este caso lo más seguro es usar las puntuaciones de las reseñas disponibles para calcular nosotros mismos la media. Dicho esto, las diferencias suelen ser muy pequeñas. Estos son los hoteles con la mayor desviación entre la media del conjunto de datos y la media calculada:

   | Average_Score_Difference | Average_Score | Calc_Average_Score |                                  Hotel_Name |
   | :----------------------: | :-----------: | :----------------: | ------------------------------------------: |
   |           -0.8           |      7.7      |        8.5         |                  Best Western Hotel Astoria |
   |           -0.7           |      8.8      |        9.5         | Hotel Stendhal Place Vend me Paris MGallery |
   |           -0.7           |      7.5      |        8.2         |               Mercure Paris Porte d Orleans |
   |           -0.7           |      7.9      |        8.6         |             Renaissance Paris Vendome Hotel |
   |           -0.5           |      7.0      |        7.5         |                         Hotel Royal Elys es |
   |           ...            |      ...      |        ...         |                                         ... |
   |           0.7            |      7.5      |        6.8         |     Mercure Paris Op ra Faubourg Montmartre |
   |           0.8            |      7.1      |        6.3         |      Holiday Inn Paris Montparnasse Pasteur |
   |           0.9            |      6.8      |        5.9         |                               Villa Eugenie |
   |           0.9            |      8.6      |        7.7         |   MARQUIS Faubourg St Honor Relais Ch teaux |
   |           1.3            |      7.2      |        5.9         |                          Kube Hotel Ice Bar |

   Como solo hay 1 hotel con una diferencia de puntuación superior a 1, probablemente podamos ignorar la diferencia y usar la puntuación media calculada.

6. Calcula e imprime cuántas filas tienen el valor "No Negative" en la columna `Negative_Review` 

7. Calcula e imprime cuántas filas tienen el valor "No Positive" en la columna `Positive_Review`

8. Calcula e imprime cuántas filas tienen el valor "No Positive" en la columna `Positive_Review` **y** el valor "No Negative" en la columna `Negative_Review`

   ```python
   # with lambdas:
   start = time.time()
   no_negative_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" else False , axis=1)
   print("Number of No Negative reviews: " + str(len(no_negative_reviews[no_negative_reviews == True].index)))
   
   no_positive_reviews = df.apply(lambda x: True if x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of No Positive reviews: " + str(len(no_positive_reviews[no_positive_reviews == True].index)))
   
   both_no_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" and x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of both No Negative and No Positive reviews: " + str(len(both_no_reviews[both_no_reviews == True].index)))
   end = time.time()
   print("Lambdas took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Lambdas took 9.64 seconds
   ```

## Otra forma

Otra forma de contar elementos sin usar lambdas y emplear sum para contar las filas:

   ```python
   # without lambdas (using a mixture of notations to show you can use both)
   start = time.time()
   no_negative_reviews = sum(df.Negative_Review == "No Negative")
   print("Number of No Negative reviews: " + str(no_negative_reviews))
   
   no_positive_reviews = sum(df["Positive_Review"] == "No Positive")
   print("Number of No Positive reviews: " + str(no_positive_reviews))
   
   both_no_reviews = sum((df.Negative_Review == "No Negative") & (df.Positive_Review == "No Positive"))
   print("Number of both No Negative and No Positive reviews: " + str(both_no_reviews))
   
   end = time.time()
   print("Sum took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Sum took 0.19 seconds
   ```

   Puede que hayas notado que hay 127 filas que tienen los valores "No Negative" y "No Positive" en las columnas `Negative_Review` y `Positive_Review`, respectivamente. Esto significa que el usuario dio al hotel una puntuación numérica, pero decidió no escribir una reseña positiva ni negativa. Por suerte, son pocas filas (127 de 515738, o el 0.02%), así que probablemente no distorsionarán nuestro modelo ni los resultados en ninguna dirección en particular. Aun así, quizá no esperabas que un conjunto de datos de reseñas incluyera filas sin reseñas, por lo que merece la pena explorar los datos para descubrir casos como este.

Ahora que ya has explorado el conjunto de datos, en la próxima lección filtrarás los datos y añadirás algo de análisis de sentimiento.

---
## 🚀Desafío

Esta lección demuestra, como vimos en lecciones anteriores, lo fundamental que es comprender los datos y sus peculiaridades antes de realizar operaciones con ellos. En particular, los datos basados en texto requieren un examen cuidadoso. Investiga varios conjuntos de datos con mucho texto y comprueba si puedes descubrir aspectos que podrían introducir sesgos o distorsionar el sentimiento de un modelo. 

## [Cuestionario posterior a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Repaso y estudio autónomo

Sigue [esta ruta de aprendizaje sobre PLN](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) para descubrir herramientas que puedes probar al crear modelos basados en voz y texto.

## Tarea 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->