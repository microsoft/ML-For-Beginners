# Crear un modelo de regresión con Scikit-learn: preparar y visualizar datos

![Infografía sobre visualización de datos](../../../../translated_images/es/data-visualization.54e56dded7c1a804.webp)

Infografía de [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Cuestionario previo a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Esta lección está disponible en R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Introducción

Ahora que ya tienes las herramientas necesarias para empezar a crear modelos de aprendizaje automático con Scikit-learn, puedes empezar a plantear preguntas sobre tus datos. Cuando trabajas con datos y aplicas soluciones de aprendizaje automático, es muy importante saber cómo plantear la pregunta adecuada para aprovechar al máximo el potencial de tu conjunto de datos.

En esta lección aprenderás a:

- Preparar tus datos para crear modelos.
- Usar Matplotlib para visualizar datos.
- Usar Seaborn para visualizar datos de forma más expresiva.

## Plantear la pregunta adecuada sobre tus datos

La pregunta que necesitas responder determinará qué tipo de algoritmos de aprendizaje automático utilizarás. Y la calidad de la respuesta que obtengas dependerá en gran medida de la naturaleza de tus datos.

Echa un vistazo a los [datos](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) proporcionados para esta lección. Puedes abrir este archivo .csv en VS Code. Basta con echarle un vistazo para ver que hay campos vacíos y una mezcla de cadenas y datos numéricos. También hay una columna extraña llamada 'Package', cuyos datos son una mezcla de 'sacks', 'bins' y otros valores. De hecho, los datos están un poco desordenados.

[![Aprendizaje automático para principiantes: cómo analizar y limpiar un conjunto de datos](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Haz clic en la imagen de arriba para ver un breve video en el que se prepara el conjunto de datos para esta lección.

De hecho, no es muy común que te den un conjunto de datos completamente listo para crear un modelo de aprendizaje automático. En esta lección aprenderás a preparar un conjunto de datos sin procesar usando bibliotecas estándar de Python. También aprenderás varias técnicas para visualizar los datos.

## Estudio de caso: «el mercado de calabazas»

En esta carpeta encontrarás un archivo .csv en la carpeta raíz `data` carpeta llamada [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) que contiene 1757 líneas de datos sobre el mercado de calabazas, organizadas por ciudad. Estos datos sin procesar se extrajeron de los [Informes estándar de mercados terminales de cultivos especializados](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) distribuidos por el Departamento de Agricultura de los Estados Unidos.

### Preparar los datos

Estos datos son de dominio público. Se pueden descargar en muchos archivos separados, uno por ciudad, desde el sitio web del USDA. Para evitar tener demasiados archivos separados, hemos concatenado todos los datos de las ciudades en una sola hoja de cálculo; así que ya hemos _preparado_ un poco los datos. A continuación, vamos a examinarlos más detenidamente.

### Los datos de las calabazas: primeras conclusiones

¿Qué observas en estos datos? Ya has visto que hay una mezcla de cadenas, números, campos vacíos y valores extraños que tienes que interpretar.

¿Qué pregunta puedes plantear sobre estos datos usando una técnica de regresión? ¿Qué tal «Predecir el precio de una calabaza a la venta durante un mes determinado»? Si volvemos a examinar los datos, veremos que hay que hacer algunos cambios para crear la estructura de datos necesaria para esta tarea.
## Ejercicio: analizar los datos de las calabazas

Vamos a usar [Pandas](https://pandas.pydata.org/), (su nombre significa `Python Data Analysis`) una herramienta muy útil para organizar datos, analizar estos datos de calabazas y prepararlos.

### Primero, comprueba si faltan fechas

Primero tendrás que tomar medidas para comprobar si faltan fechas:

1. Convierte las fechas al formato de mes (son fechas de EE. UU., así que el formato es `MM/DD/YYYY`).
2. Extrae el mes en una nueva columna.

Abre el archivo _notebook.ipynb_ en Visual Studio Code e importa la hoja de cálculo a un nuevo DataFrame de Pandas.

1. Usa la `head()` función para ver las primeras cinco filas.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ ¿Qué función usarías para ver las últimas cinco filas?

1. Comprueba si faltan datos en el DataFrame actual:

    ```python
    pumpkins.isnull().sum()
    ```

    Faltan datos, pero quizá no importe para la tarea que nos ocupa.

1. Para que sea más fácil trabajar con tu DataFrame, selecciona solo las columnas que necesitas usando la `loc` función, que extrae del DataFrame original un grupo de filas (pasadas como primer parámetro) y columnas (pasadas como segundo parámetro). La expresión `:` del siguiente ejemplo significa «todas las filas».

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Segundo, determina el precio promedio de las calabazas

Piensa en cómo determinar el precio promedio de una calabaza en un mes determinado. ¿Qué columnas elegirías para esta tarea? Pista: necesitarás 3 columnas.

Solución: calcula el promedio de las columnas `Low Price` y `High Price` para completar la nueva columna Price, y convierte la columna Date para que muestre solo el mes. Por suerte, según la comprobación anterior, no faltan datos de fechas ni de precios.

1. Para calcular el promedio, añade el siguiente código:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Puedes imprimir cualquier dato que quieras comprobar usando `print(month)`.

2. Ahora, copia los datos convertidos en un DataFrame nuevo de Pandas:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Al imprimir tu DataFrame, verás un conjunto de datos limpio y ordenado sobre el que podrás crear tu nuevo modelo de regresión.

### Pero espera! Aquí hay algo extraño

Si miras la columna `Package` verás que las calabazas se venden en muchas presentaciones distintas. Algunas se venden en medidas de '1 1/9 bushel', y otras en medidas de '1/2 bushel'; algunas se venden por unidad, otras por libra y otras en cajas grandes de distintos tamaños.

> Parece muy difícil pesar las calabazas de forma uniforme

Al investigar los datos originales, resulta interesante que todo lo que tiene `Unit of Sale` igual a 'EACH' o 'PER BIN' también tiene el tipo `Package` por pulgada, por recipiente o 'cada una'. Parece muy difícil pesar las calabazas de forma uniforme, así que vamos a filtrarlas seleccionando solo las que tengan la cadena 'bushel' en su columna `Package` .

1. Añade un filtro al principio del archivo, debajo de la importación inicial del .csv:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Si imprimes los datos ahora, verás que solo obtienes unas 415 filas con datos de calabazas vendidas por bushel.

### Pero espera! Hay una cosa más que hacer

¿Te diste cuenta de que la cantidad de bushels varía de una fila a otra? Tienes que normalizar los precios para mostrarlos por bushel; para ello, haz unos cálculos que los estandaricen.

1. Añade estas líneas después del bloque que crea el new_pumpkins DataFrame:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Según [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), el peso de un bushel depende del tipo de producto, ya que es una medida de volumen. «Se supone que un bushel de tomates, por ejemplo, pesa 56 libras... Las hojas y las verduras ocupan más espacio y pesan menos, así que un bushel de espinacas pesa solo 20 libras». Todo es bastante complicado! No nos compliquemos con la conversión de bushels a libras; usemos el precio por bushel. Sin embargo, todo este análisis de los bushels de calabazas demuestra lo importante que es comprender la naturaleza de tus datos!

Ahora puedes analizar el precio por unidad basándote en la medida de bushel. Si vuelves a imprimir los datos, verás cómo se han estandarizado.

✅ ¿Te diste cuenta de que las calabazas que se venden por medio bushel son muy caras? ¿Puedes averiguar por qué? Pista: las calabazas pequeñas son mucho más caras que las grandes, probablemente porque caben muchas más por bushel, dado el espacio que ocupa una gran calabaza hueca para tarta.

## Estrategias de visualización

Parte del trabajo de un científico de datos consiste en demostrar la calidad y la naturaleza de los datos con los que trabaja. Para ello, a menudo crea visualizaciones interesantes, como gráficos y diagramas, que muestran distintos aspectos de los datos. De esta manera, puede mostrar visualmente relaciones y vacíos que, de otro modo, serían difíciles de detectar.

[![Aprendizaje automático para principiantes: cómo visualizar datos con Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Haz clic en la imagen de arriba para ver un breve video sobre cómo visualizar los datos de esta lección.

Las visualizaciones también pueden ayudar a determinar qué técnica de aprendizaje automático es la más adecuada para los datos. Por ejemplo, un diagrama de dispersión que parece seguir una línea indica que los datos son buenos candidatos para un ejercicio de regresión lineal.

Una biblioteca de visualización de datos que funciona bien en los notebooks de Jupyter es [Matplotlib](https://matplotlib.org/) (que también viste en la lección anterior).

> Obtén más experiencia en visualización de datos con [estos tutoriales](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Ejercicio: experimentar con Matplotlib

Prueba a crear algunos gráficos básicos para mostrar el nuevo DataFrame que acabas de crear. ¿Qué mostraría un gráfico de líneas básico?

1. Importa Matplotlib al principio del archivo, debajo de la importación de Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Vuelve a ejecutar todo el notebook para actualizarlo.
1. Al final del notebook, añade una celda para representar los datos en un gráfico de caja:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Un diagrama de dispersión que muestra la relación entre el precio y el mes](../../../../translated_images/es/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Hazlo útil

Para que los gráficos muestren datos útiles, normalmente hay que agrupar los datos de alguna manera. Vamos a crear un gráfico donde el eje y muestre los meses y los datos representen la distribución.

1. Añade una celda para crear un gráfico de barras agrupadas:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Un gráfico de barras que muestra la relación entre el precio y el mes](../../../../translated_images/es/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Ejercicio: experimentar con Seaborn

Matplotlib es una herramienta potente, pero puede requerir mucho código para producir un gráfico pulido. [Seaborn](https://seaborn.pydata.org/) es una biblioteca creada _sobre_ Matplotlib y diseñada para la visualización estadística de datos. Funciona directamente con los DataFrame de Pandas, aplica estilos predeterminados atractivos y permite crear gráficos informativos con mucho menos código. Como Seaborn devuelve objetos de Matplotlib, puedes seguir usando todo lo que ya sabes sobre Matplotlib para ajustar el resultado.

> Si aún no tienes Seaborn instalado, instálalo con `pip install seaborn`.

1. Importa Seaborn al principio del notebook, debajo de las demás importaciones. Por convención, se importa como `sns`:

    ```python
    import seaborn as sns
    ```

### Diagramas de dispersión para mostrar relaciones

Una parte importante de explorar los datos antes de crear un modelo es buscar _relaciones_ entre las variables. Un [diagrama de dispersión](https://en.wikipedia.org/wiki/Scatter_plot) es una de las mejores herramientas para ello: si los puntos parecen seguir una línea, las dos variables pueden estar correlacionadas, lo cual es buena señal de que podría funcionar un modelo de regresión lineal.

1. Vuelve a crear el diagrama de dispersión de precio frente a mes de antes, esta vez usando el gráfico [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (relacional)de Seaborn, que funciona directamente con las columnas de tu DataFrame:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Un diagrama de dispersión de Seaborn que muestra la relación entre el precio y el mes](../../../../translated_images/es/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Puedes cambiar a un gráfico de líneas pasando `kind="line"`. Seaborn incluso dibuja una banda sombreada que muestra el intervalo de confianza alrededor de la línea:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Un gráfico de líneas de Seaborn que muestra la relación entre el precio y el mes](../../../../translated_images/es/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Gráficos de barras para mostrar distribuciones

Antes agrupaste los datos manualmente para crear un gráfico de barras con Matplotlib. Seaborn también ofrece un [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (gráfico categórico) que puede encargarse de la agrupación y la agregación por ti. De forma predeterminada, `kind="bar"` muestra la media de cada categoría junto con una línea negra que indica el intervalo de confianza.

1. Crea un gráfico de barras del precio promedio por mes:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Un gráfico de barras de Seaborn que muestra la distribución de precios por mes](../../../../translated_images/es/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Mapas de calor para mostrar correlaciones

Los gráficos de dispersión comparan dos variables a la vez. Cuando tienes varias columnas numéricas, un [mapa de calor](https://en.wikipedia.org/wiki/Heat_map) te permite ver la intensidad de la relación entre _cada_ par de columnas a la vez. Es una forma habitual de detectar qué características están más correlacionadas antes de elegir cuáles pasar a un modelo (y más adelante se usa el mismo tipo de gráfico para mostrar matrices de confusión en clasificación).

1. Crea una matriz de correlación con Pandas y luego represéntala con [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). La `annot=True` opción muestra los valores de correlación en cada celda:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Un mapa de calor de Seaborn que muestra las correlaciones entre las columnas numéricas](../../../../translated_images/es/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### ¿Matplotlib o Seaborn?

Vale la pena conocer ambas bibliotecas:

- **Matplotlib** te da un control detallado sobre cada elemento de un gráfico y es la base sobre la que se construyen casi todas las demás bibliotecas de gráficos de Python.
- **Seaborn** ofrece funciones de más alto nivel y valores predeterminados atractivos para gráficos estadísticos, funciona directamente con marcos de datos y suele ser más rápida para el análisis exploratorio de datos.

Un flujo de trabajo habitual consiste en recurrir a Seaborn para explorar los datos rápidamente y luego usar Matplotlib cuando necesitas personalizar los detalles.

---

## 🚀Desafío

Explora los distintos tipos de visualización que ofrecen Matplotlib y Seaborn. ¿Qué tipos son más apropiados para problemas de regresión?

## [Cuestionario posterior a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Repaso y estudio autónomo

Echa un vistazo a las muchas formas de visualizar datos. Haz una lista de las distintas bibliotecas disponibles y anota cuáles son las más adecuadas para cada tipo de tarea, por ejemplo, visualizaciones 2D frente a visualizaciones 3D. ¿Qué descubres?

## Tarea

[Explorar la visualización](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->