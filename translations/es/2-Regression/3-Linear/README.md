# Crear un modelo de regresión con Scikit-learn: cuatro formas de regresión

## Nota para principiantes

La regresión lineal se usa cuando queremos predecir un **valor numérico** (por ejemplo, el precio de una casa, la temperatura o las ventas).
Funciona al encontrar una línea recta que representa mejor la relación entre las características de entrada y la salida.

En esta lección, nos centramos en comprender el concepto antes de explorar técnicas de regresión más avanzadas.
![Infografía sobre regresión lineal frente a regresión polinómica](../../../../translated_images/es/linear-polynomial.5523c7cb6576ccab.webp)
> Infografía de [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Cuestionario previo a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Esta lección está disponible en R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Introducción 

Hasta ahora has explorado qué es la regresión con datos de muestra recopilados del conjunto de datos de precios de calabazas que usaremos durante toda esta lección. También los has visualizado con Matplotlib.

Ahora estás listo para profundizar en la regresión para ML. Aunque la visualización permite comprender los datos, el verdadero poder del aprendizaje automático proviene del _entrenamiento de modelos_. Los modelos se entrenan con datos históricos para captar automáticamente las dependencias de los datos y permiten predecir resultados para datos nuevos que el modelo no ha visto antes.

En esta lección, aprenderás más sobre dos tipos de regresión: _la regresión lineal básica_ y _la regresión polinómica_, además de algunas de las matemáticas en las que se basan estas técnicas. Estos modelos nos permitirán predecir los precios de las calabazas en función de distintos datos de entrada. 

[![ML para principiantes: comprensión de la regresión lineal](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Haz clic en la imagen de arriba para ver un breve resumen en video de la regresión lineal.

> A lo largo de este plan de estudios, suponemos que se tienen conocimientos mínimos de matemáticas y procuramos que el contenido sea accesible para estudiantes de otros campos. Por eso, presta atención a las notas, los recuadros 🧮, los diagramas y otras herramientas didácticas que te ayudarán a comprender.

### Requisitos previos

A estas alturas, ya deberías estar familiarizado con la estructura de los datos de calabazas que estamos examinando. Los encontrarás precargados y depurados en el archivo _notebook.ipynb_ . En el archivo, el precio de la calabaza se muestra por bushel en un nuevo marco de datos. Asegúrate de poder ejecutar estos notebooks en kernels de Visual Studio Code.

### Preparación

Como recordatorio, estás cargando estos datos para plantearles preguntas. 

- ¿Cuándo es el mejor momento para comprar calabazas? 
- ¿Qué precio puedo esperar por una caja de calabazas miniatura?
- ¿Debería comprarlas en cestas de medio bushel o en una caja de 1 1/9 bushel?
Sigamos profundizando en estos datos.

En la lección anterior, creaste un marco de datos de Pandas y lo rellenaste con parte del conjunto de datos original, estandarizando los precios por bushel. Sin embargo, al hacerlo, solo pudiste recopilar unos 400 puntos de datos y únicamente de los meses de otoño. 

Echa un vistazo a los datos precargados en el notebook que acompaña esta lección. Los datos están precargados y se ha creado un gráfico de dispersión inicial para mostrar los datos por mes. Quizás podamos conocer mejor la naturaleza de los datos si los depuramos un poco más.

## Una línea de regresión lineal

Como aprendiste en la Lección 1, el objetivo de un ejercicio de regresión lineal es poder trazar una línea para:

- **Mostrar las relaciones entre variables**. Mostrar la relación entre variables
- **Hacer predicciones**. Hacer predicciones precisas sobre dónde se situaría un nuevo punto de datos en relación con esa línea. 
 
Es habitual que la **regresión por mínimos cuadrados** trace este tipo de línea. El término «mínimos cuadrados» se refiere al proceso de minimizar el error total de nuestro modelo. Para cada punto de datos, medimos la distancia vertical (llamada residuo) entre el punto real y nuestra línea de regresión.  

Elevamos al cuadrado estas distancias por dos razones principales:  

1. **Magnitud en lugar de dirección:** Queremos tratar un error de -5 igual que uno de +5. Al elevarlos al cuadrado, todos los valores se vuelven positivos.  

2. **Penalización de los valores atípicos:** Elevar al cuadrado da más peso a los errores grandes, lo que obliga a la línea a mantenerse más cerca de los puntos que están lejos.  

Luego sumamos todos estos valores elevados al cuadrado. Nuestro objetivo es encontrar la línea concreta para la que esta suma final sea la menor (el valor más pequeño posible)—de ahí el nombre «mínimos cuadrados».  

> **🧮 Muéstrame las matemáticas** 
> 
> Esta línea, llamada _línea de mejor ajuste_ se puede expresar mediante [una ecuación](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` es la «variable explicativa». `Y` es la «variable dependiente». La pendiente de la línea es `b` y `a` es la intersección con el eje y, que se refiere al valor de `Y` cuando `X = 0`. 
>
>![calcular la pendiente](../../../../translated_images/es/slope.f3c9d5910ddbfcf9.webp)
>
> Primero, calcula la pendiente `b`. Infografía de [Jen Looper](https://twitter.com/jenlooper)
>
> En otras palabras, y en referencia a la pregunta original sobre nuestros datos de calabazas: «predecir el precio de una calabaza por bushel según el mes», `X` se referiría al precio y `Y` se referiría al mes de venta. 
>
>![completar la ecuación](../../../../translated_images/es/calculation.a209813050a1ddb1.webp)
>
> Calcula el valor de Y. Si pagas alrededor de $4, debe de ser abril! Infografía de [Jen Looper](https://twitter.com/jenlooper)
>
> Las matemáticas que calculan la línea deben mostrar la pendiente de esta, que también depende de la intersección, es decir, del punto donde `Y` se encuentra cuando `X = 0`.
>
> Puedes observar el método de cálculo de estos valores en el sitio web [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Visita también [esta calculadora de mínimos cuadrados](https://www.mathsisfun.com/data/least-squares-calculator.html) para ver cómo los valores numéricos afectan a la línea.

## Correlación

Otro término que debemos comprender es el **coeficiente de correlación** entre las variables X e Y dadas. Con un gráfico de dispersión, puedes visualizar rápidamente este coeficiente. Un gráfico con puntos de datos distribuidos formando una línea ordenada tiene una correlación alta, mientras que uno con puntos de datos dispersos por todas partes entre X e Y tiene una correlación baja.

Un buen modelo de regresión lineal tendrá un (más cercano a 1 que a 0) coeficiente de correlación con el método de regresión por mínimos cuadrados y una línea de regresión.

✅ Ejecuta el notebook que acompaña esta lección y observa el gráfico de dispersión de Mes y Precio. Según tu interpretación visual del gráfico, ¿parece haber una correlación alta o baja entre el mes y el precio de venta de las calabazas? ¿Cambia esto si utilizas una medida más detallada en lugar de `Month`, por ejemplo, *el día del año* (es decir, el número de días desde el comienzo del año)?

En el código siguiente, supondremos que hemos depurado los datos y obtenido un marco de datos llamado `new_pumpkins`, similar al siguiente:

ID | Mes | DíaDelAño | Variedad | Ciudad | Paquete | Precio mínimo | Precio máximo | Precio
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364

> El código para depurar los datos está disponible en [`notebook.ipynb`](notebook.ipynb). Hemos realizado los mismos pasos de depuración que en la lección anterior y hemos calculado la `DayOfYear` columna mediante la siguiente expresión: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Ahora que comprendes las matemáticas que hay detrás de la regresión lineal, creemos un modelo de regresión para ver si podemos predecir qué paquete de calabazas tendrá los mejores precios. Alguien que compre calabazas para un huerto festivo quizá quiera esta información para optimizar la compra de paquetes de calabazas para el huerto.

## En busca de correlación

[![ML para principiantes: en busca de correlación, la clave de la regresión lineal](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Haz clic en la imagen de arriba para ver un breve resumen en video de la correlación.

En la lección anterior, probablemente viste que el precio promedio de los distintos meses tiene este aspecto:

<img alt="Average price by month" src="../../../../translated_images/es/barchart.a833ea9194346d76.webp" width="50%"/>

Esto sugiere que debería haber cierta correlación, y podemos intentar entrenar un modelo de regresión lineal para predecir la relación entre `Month` y `Price`, o entre `DayOfYear` y `Price`. Este es el gráfico de dispersión que muestra esta última relación:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/es/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Veamos si existe una correlación con la función `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Parece que la correlación es bastante baja: -0,15 según `Month` y -0,17 según `DayOfYear`, pero podría haber otra relación importante. Parece que hay distintos grupos de precios correspondientes a diferentes variedades de calabaza. Para confirmar esta hipótesis, tracemos cada categoría de calabaza con un color distinto. Al pasar un parámetro `ax` a la función `scatter` de trazado, podemos representar todos los puntos en el mismo gráfico:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/es/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Nuestra investigación sugiere que la variedad influye más en el precio general que la fecha de venta. Podemos verlo con un gráfico de barras:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/es/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Por ahora, centrémonos únicamente en una variedad de calabaza, la «pie type», y veamos qué efecto tiene la fecha en el precio:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/es/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Si ahora calculamos la correlación entre `Price` y `DayOfYear` con la función `corr` , obtendremos algo parecido a `-0.27` , lo que significa que tiene sentido entrenar un modelo predictivo.

> Antes de entrenar un modelo de regresión lineal, es importante asegurarnos de que nuestros datos estén limpios. La regresión lineal no funciona bien con valores faltantes, por lo que conviene eliminar todas las celdas vacías:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Otra opción sería rellenar esos valores vacíos con los valores medios de la columna correspondiente.

## Regresión lineal simple

[![ML para principiantes: regresión lineal y polinómica con Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Haz clic en la imagen de arriba para ver un breve resumen en video de la regresión lineal y polinómica.

Para entrenar nuestro modelo de regresión lineal, usaremos la biblioteca **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Empezamos separando los valores de entrada (características) y la salida esperada (etiqueta) en matrices numpy separadas:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Ten en cuenta que tuvimos que aplicar `reshape` a los datos de entrada para que el paquete de regresión lineal pudiera interpretarlos correctamente. La regresión lineal espera una matriz 2D como entrada, donde cada fila de la matriz corresponde a un vector de características de entrada. En nuestro caso, como solo tenemos una entrada, necesitamos una matriz con forma N&times;1, donde N es el tamaño del conjunto de datos.

Luego, tenemos que dividir los datos en conjuntos de entrenamiento y de prueba para poder validar nuestro modelo después de entrenarlo:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Por último, entrenar el modelo de regresión lineal en sí requiere solo dos líneas de código. Definimos el objeto `LinearRegression` y lo ajustamos a nuestros datos con el método `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

El `LinearRegression` objeto después de `fit`contiene todos los coeficientes de la regresión, a los que se puede acceder mediante la `.coef_` propiedad. En nuestro caso, solo hay un coeficiente, que debería ser aproximadamente `-0.017`. Esto significa que los precios parecen bajar un poco con el tiempo, pero no demasiado: alrededor de 2 centavos al día. También podemos acceder al punto de intersección de la regresión con el eje Y mediante `lin_reg.intercept_` ; en nuestro caso, será aproximadamente `21` , lo que indica el precio al comienzo del año.

Para ver qué tan preciso es nuestro modelo, podemos predecir los precios de un conjunto de datos de prueba y luego medir qué tan cerca están nuestras predicciones de los valores esperados. Esto se puede hacer con la métrica del error cuadrático medio de la raíz (RMSE) , que es la raíz del promedio de todas las diferencias al cuadrado entre los valores esperados y los predichos.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Nuestro error parece ser de unos 2 puntos, es decir, ~17 %. No es muy bueno. Otro indicador de la calidad del modelo es el **coeficiente de determinación**, , que se puede obtener así:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Si el valor es 0, significa que el modelo no tiene en cuenta los datos de entrada y actúa como el *peor predictor lineal*, , que simplemente devuelve el valor medio del resultado. Un valor de 1 significa que podemos predecir perfectamente todos los resultados esperados. En nuestro caso, el coeficiente es de aproximadamente 0,06, que es bastante bajo.

También podemos representar los datos de prueba junto con la línea de regresión para ver mejor cómo funciona la regresión en nuestro caso:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/es/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Regresión polinómica

Otro tipo de regresión lineal es la regresión polinómica. Aunque a veces hay una relación lineal entre las variables —cuanto más grande es la calabaza en volumen, más alto es el precio—, a veces estas relaciones no se pueden representar con un plano o una línea recta. 

✅ Aquí hay [algunos ejemplos más](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) de datos que podrían usar regresión polinómica

Vuelve a observar la relación entre la fecha y el precio. ¿Te parece que este diagrama de dispersión necesariamente debería analizarse con una línea recta? ¿No pueden fluctuar los precios? En este caso, puedes probar la regresión polinómica.

✅ Los polinomios son expresiones matemáticas que pueden constar de una o más variables y coeficientes

La regresión polinómica crea una línea curva que se ajusta mejor a los datos no lineales. En nuestro caso, si incluimos una variable `DayOfYear` al cuadrado en los datos de entrada, deberíamos poder ajustar nuestros datos con una curva parabólica, que tendrá un mínimo en un punto determinado del año.

Scikit-learn incluye una API útil de [canalización](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) para combinar diferentes pasos del procesamiento de datos. Una **canalización** es una cadena de **estimadores**. En nuestro caso, crearemos una canalización que primero agrega características polinómicas a nuestro modelo y luego entrena la regresión:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Usar `PolynomialFeatures(2)` significa que incluiremos todos los polinomios de segundo grado de los datos de entrada. En nuestro caso, esto solo significará `DayOfYear`<sup>2</sup>, pero, dados dos variables de entrada X e Y, esto agregará X<sup>2</sup>, XY e Y<sup>2</sup>. También podemos usar polinomios de mayor grado si queremos.

Las canalizaciones se pueden usar de la misma manera que el objeto `LinearRegression` original; es decir, podemos `fit` la canalización y luego usar `predict` para obtener los resultados de la predicción:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Para representar la curva de aproximación suave, usamos `np.linspace` para crear un rango uniforme de valores de entrada, en lugar de representarlos directamente sobre los datos de prueba desordenados (que producirían una línea en zigzag):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Este es el gráfico que muestra los datos de prueba y la curva de aproximación:

<img alt="Polynomial regression" src="../../../../translated_images/es/poly-results.ee587348f0f1f60b.webp" width="50%" />

Con la regresión polinómica, podemos obtener un RMSE ligeramente menor y un coeficiente de determinación más alto, pero la mejora no es significativa. Debemos tener en cuenta otras características!

> Puedes ver que los precios mínimos de las calabazas se observan cerca de Halloween. ¿Cómo puedes explicar esto? 

🎃 ¡Enhorabuena! Acabas de crear un modelo que puede ayudar a predecir el precio de las calabazas para pastel. Probablemente podrías repetir el mismo procedimiento para todos los tipos de calabaza, pero sería tedioso. Ahora aprendamos a tener en cuenta la variedad de calabaza en nuestro modelo!

## Características categóricas

En un mundo ideal, podríamos predecir los precios de diferentes variedades de calabaza usando el mismo modelo. Sin embargo, la `Variety` columna es algo distinta de columnas como `Month`, porque contiene valores no numéricos. Estas columnas se llaman **categóricas**.

[![Aprendizaje automático para principiantes: predicciones de características categóricas con regresión lineal](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Haz clic en la imagen de arriba para ver un breve resumen en video sobre el uso de características categóricas.

Aquí puedes ver cómo depende el precio promedio de la variedad:

<img alt="Average price by variety" src="../../../../translated_images/es/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Para tener en cuenta la variedad, primero debemos convertirla a un formato numérico, es decir, **codificarla** . Hay varias formas de hacerlo:

* La **codificación numérica** simple crea una tabla con las distintas variedades y luego reemplaza el nombre de cada variedad por un índice de esa tabla. Esta no es la mejor idea para la regresión lineal, porque esta toma el valor numérico real del índice y lo suma al resultado, multiplicándolo por algún coeficiente. En nuestro caso, la relación entre el número de índice y el precio es claramente no lineal, incluso si nos aseguramos de que los índices estén ordenados de una forma específica.
* **La codificación one-hot** reemplaza la columna `Variety` por 4 columnas distintas, una para cada variedad. Cada columna contendrá `1` si la fila correspondiente es de una variedad determinada, y `0` en caso contrario. Esto significa que habrá cuatro coeficientes en la regresión lineal, uno por cada variedad de calabaza, que representarán el «precio inicial» (o, más bien, el «precio adicional») de esa variedad en particular.

El código siguiente muestra cómo podemos aplicar la codificación one-hot a una variedad:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | FAIRYTALE | MINIATURE | MIXED HEIRLOOM VARIETIES | PIE TYPE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Para entrenar la regresión lineal usando como entrada la variedad codificada con one-hot, solo tenemos que inicializar `X` y `y` los datos correctamente:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

El resto del código es igual al que usamos arriba para entrenar la regresión lineal. Si lo pruebas, verás que el error cuadrático medio es prácticamente el mismo, pero obtenemos un coeficiente de determinación mucho mayor (~77%). Para obtener predicciones aún más precisas, podemos tener en cuenta más características categóricas, así como características numéricas, como `Month` o `DayOfYear`. Para obtener una gran matriz de características, podemos usar `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Aquí también tenemos en cuenta `City` y `Package` el tipo, con lo que obtenemos un RMSE de 2,84 (10.5%)y un coeficiente de determinación de 0,94!

## Uniéndolo todo

Para crear el mejor modelo, podemos combinar los datos (categóricos codificados con one-hot y numéricos) del ejemplo anterior con la regresión polinómica. Aquí tienes el código completo para mayor comodidad:

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Esto debería darnos el mejor coeficiente de determinación, de casi el 97 %, y un RMSE = 2,23 (~de error de predicción del 8 %).

| Modelo | RMSE | Coeficiente de determinación |
|-------|-----|---------------|
| `DayOfYear` Lineal | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polinómico | 2.73 (17.0%) | 0.08 |
| `Variety` Lineal | 5.24 (19.7%) | 0.77 |
| Lineal con todas las características | 2.84 (10.5%) | 0.94 |
| Polinómico con todas las características | 2.23 (8.25%) | 0.97 |

🏆 ¡Bien hecho!! Has creado cuatro modelos de regresión en una sola lección y mejorado la calidad del modelo hasta el 97 %. En la sección final sobre regresión, aprenderás sobre la regresión logística para determinar categorías. 

---
## 🚀Desafío

Prueba varias variables distintas en este cuaderno para ver cómo se relaciona la correlación con la precisión del modelo.

## [Cuestionario posterior a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Repaso y estudio autónomo

En esta lección aprendimos sobre la regresión lineal. Hay otros tipos importantes de regresión. Lee sobre las técnicas Stepwise, Ridge, Lasso y Elasticnet. Un buen curso para aprender más es el [curso de aprendizaje estadístico de Stanford](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Tarea 

[Crear un modelo](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->