# Regresión logística para predecir categorías

![Infografía sobre regresión logística y lineal](../../../../translated_images/es/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Esta lección está disponible en R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Introducción

En esta última lección sobre regresión, una de las técnicas básicas _clásicas_ de aprendizaje automático, echaremos un vistazo a la regresión logística. Usarías esta técnica para descubrir patrones y predecir categorías binarias. ¿Este dulce es de chocolate o no? ¿Esta enfermedad es contagiosa o no? ¿Elegirá este cliente este producto o no? 

En esta lección aprenderás:

- Una nueva biblioteca de visualización de datos
- Técnicas de regresión logística

✅ Profundiza tu comprensión del trabajo con este tipo de regresión en este [módulo de aprendizaje](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Requisitos previos

Después de trabajar con los datos de calabazas, ya estamos lo bastante familiarizados con ellos como para darnos cuenta de que hay una categoría binaria con la que podemos trabajar: `Color`.

Construyamos un modelo de regresión logística para predecir, a partir de algunas variables, _de qué color es probable que sea una calabaza determinada_ (naranja 🎃 o blanca 👻).

> ¿Por qué hablamos de clasificación binaria en una lección agrupada con las de regresión? Solo por comodidad lingüística, ya que la regresión logística es [en realidad un método de clasificación](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), aunque se basa en un modelo lineal. En el siguiente grupo de lecciones aprenderás otras formas de clasificar datos.

## Define la pregunta

Para nuestros propósitos, lo expresaremos como una variable binaria: «Blanca» o «No blanca». En nuestro conjunto de datos también hay una categoría «rayada», pero tiene muy pocos casos, así que no la usaremos. De todos modos, desaparece cuando eliminamos los valores nulos del conjunto de datos.

> 🎃 Dato curioso: a veces llamamos «fantasma» a las calabazas blancas. No son muy fáciles de tallar, así que no son tan populares como las naranjas, pero tienen un aspecto genial! Así que también podríamos reformular la pregunta como: «Fantasma» o «No fantasma». 👻

## Acerca de la regresión logística

La regresión logística se diferencia de la regresión lineal que aprendiste anteriormente en algunos aspectos importantes.

[![Aprendizaje automático para principiantes: cómo entender la regresión logística para la clasificación en aprendizaje automático](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Haz clic en la imagen de arriba para ver un breve resumen en video de la regresión logística.

### Clasificación binaria

La regresión logística no ofrece las mismas características que la regresión lineal. La primera predice una categoría binaria («blanca o no blanca») mientras que la segunda puede predecir valores continuos; por ejemplo, dado el origen de una calabaza y la fecha de cosecha, _cuánto subirá su precio_.

![Modelo de clasificación de calabazas](../../../../translated_images/es/pumpkin-classifier.562771f104ad5436.webp)
> Infografía de [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Otras clasificaciones

Hay otros tipos de regresión logística, como la multinomial y la ordinal:

- **Multinomial**, que implica tener más de una categoría: «Naranja, Blanca y Rayada».
- **Ordinal**, que implica categorías ordenadas; es útil si queremos ordenar los resultados de forma lógica, como nuestras calabazas, que están ordenadas según un número finito de tamaños (mini, pequeña, mediana, grande, extragrande y gigante).

![Regresión multinomial frente a ordinal](../../../../translated_images/es/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Las variables NO tienen que estar correlacionadas

¿Recuerdas que la regresión lineal funcionaba mejor con variables más correlacionadas? La regresión logística es lo contrario: las variables no tienen que estar alineadas. Esto funciona con estos datos, que tienen correlaciones algo débiles.

### Necesitas muchos datos limpios

La regresión logística dará resultados más precisos si usas más datos; nuestro pequeño conjunto de datos no es óptimo para esta tarea, así que tenlo en cuenta.

[![Aprendizaje automático para principiantes: análisis y preparación de datos para la regresión logística](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Haz clic en la imagen de arriba para ver un breve resumen en video sobre cómo preparar los datos para la regresión lineal

✅ Piensa en los tipos de datos que serían adecuados para la regresión logística

## Ejercicio: ordenar los datos

Primero, limpiaremos un poco los datos, eliminando los valores nulos y seleccionando solo algunas columnas:

1. Añade el siguiente código:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Siempre puedes echar un vistazo a tu nuevo marco de datos:

    ```python
    pumpkins.info
    ```

### Visualización: gráfico categórico

A estas alturas, ya has cargado el [cuaderno inicial](./notebook.ipynb) con los datos de calabazas una vez más y los has limpiado para conservar un conjunto de datos con algunas variables, incluida `Color`. Vamos a visualizar el marco de datos en el cuaderno con otra biblioteca: [Seaborn](https://seaborn.pydata.org/index.html), que está basada en Matplotlib, que usamos anteriormente. 

Seaborn ofrece algunas formas ingeniosas de visualizar tus datos. Por ejemplo, puedes comparar las distribuciones de los datos para cada `Variety` y `Color` en un gráfico categórico.

1. Crea un gráfico de este tipo usando la `catplot` función y nuestros datos de calabazas `pumpkins`, y especifica una asignación de colores para cada categoría de calabaza (naranja o blanca):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![Una cuadrícula de datos visualizados](../../../../translated_images/es/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Preprocesamiento de datos: codificación de características y etiquetas
Nuestro conjunto de datos de calabazas contiene valores de tipo cadena en todas sus columnas. Trabajar con datos categóricos es intuitivo para las personas, pero no para las máquinas. Los algoritmos de aprendizaje automático funcionan bien con números. Por eso, la codificación es un paso muy importante en la fase de preprocesamiento de datos, ya que nos permite convertir datos categóricos en datos numéricos sin perder información. Una buena codificación permite crear un buen modelo.

Para codificar las características, existen dos tipos principales de codificadores:

1. Codificador ordinal: es adecuado para variables ordinales, que son variables categóricas cuyos datos siguen un orden lógico, como la columna `Item Size` de nuestro conjunto de datos. Crea una correspondencia en la que cada categoría se representa con un número, que indica el orden de la categoría en la columna.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Codificador categórico: es adecuado para variables nominales, que son variables categóricas cuyos datos no siguen un orden lógico, como todas las características distintas de `Item Size` en nuestro conjunto de datos. Utiliza una codificación one-hot, lo que significa que cada categoría se representa mediante una columna binaria: la variable codificada vale 1 si la calabaza pertenece a esa variedad y 0 en caso contrario.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Luego, `ColumnTransformer` se usa para combinar varios codificadores en un solo paso y aplicarlos a las columnas correspondientes.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Por otro lado, para codificar la etiqueta, usamos la clase de scikit-learn `LabelEncoder` que es una clase de utilidad que ayuda a normalizar las etiquetas para que solo contengan valores entre 0 y n_classes-1 (en este caso, 0 y 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Una vez codificadas las características y la etiqueta, podemos combinarlas en un nuevo marco de datos `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ ¿Cuáles son las ventajas de usar un codificador ordinal para la columna `Item Size` ?

### Analiza las relaciones entre las variables

Ahora que hemos preprocesado los datos, podemos analizar las relaciones entre las características y la etiqueta para hacernos una idea de qué tan bien podrá predecir el modelo la etiqueta a partir de las características.
La mejor manera de realizar este tipo de análisis es graficar los datos. Volveremos a usar la función de Seaborn `catplot` para visualizar las relaciones entre `Item Size`,  `Variety` y `Color` en un gráfico categórico. Para graficar mejor los datos, usaremos la columna codificada `Item Size` y la columna sin codificar `Variety` .

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![Un catplot de datos visualizados](../../../../translated_images/es/pumpkins_catplot_2.87a354447880b388.webp)

### Usa un gráfico de enjambre

Como Color es una categoría binaria (Blanca o no blanca), necesita «un [enfoque especializado](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) para su visualización». Hay otras formas de visualizar la relación de esta categoría con otras variables. 

Puedes visualizar variables una al lado de la otra mediante gráficos de Seaborn.

1. Prueba un gráfico de «enjambre» para mostrar la distribución de los valores:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Un enjambre de datos visualizados](../../../../translated_images/es/swarm_2.efeacfca536c2b57.webp)

**Atención**: el código anterior podría generar una advertencia, ya que seaborn no logra representar tantos puntos de datos en un gráfico de enjambre. Una posible solución es reducir el tamaño del marcador usando el parámetro «size». Sin embargo, ten en cuenta que esto afecta la legibilidad del gráfico.


> **🧮 La matemática explicada**
>
> La regresión logística se basa en el concepto de «máxima verosimilitud» y usa [funciones sigmoides](https://wikipedia.org/wiki/Sigmoid_function). Una «función sigmoide» tiene forma de «S» en un gráfico. Toma un valor y lo transforma en otro entre 0 y 1. Su curva también se denomina «curva logística». Su fórmula es la siguiente:
>
> ![función logística](../../../../translated_images/es/sigmoid.8b7ba9d095c789cf.webp)
>
> donde el punto medio de la sigmoide se encuentra en x = 0, L es el valor máximo de la curva y k indica su pendiente. Si el resultado de la función es mayor que 0,5, la etiqueta en cuestión recibirá la clase «1» de la elección binaria. De lo contrario, se clasificará como «0».

## Construye tu modelo

Construir un modelo para encontrar estas clasificaciones binarias es sorprendentemente sencillo en Scikit-learn.

[![Aprendizaje automático para principiantes: regresión logística para la clasificación de datos](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Haz clic en la imagen de arriba para ver un breve resumen en video sobre cómo construir un modelo de regresión lineal

1. Selecciona las variables que quieres usar en tu modelo de clasificación y divide los conjuntos de entrenamiento y prueba llamando a `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Ahora puedes entrenar tu modelo llamando a `fit()` con tus datos de entrenamiento e imprimir el resultado:

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    Echa un vistazo al marcador de tu modelo. No está mal, teniendo en cuenta que solo tienes unas 1000 filas de datos:

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## Mejor comprensión mediante una matriz de confusión

Aunque puedes obtener un informe con el marcador [de términos](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) imprimiendo los elementos anteriores, quizá entiendas el modelo más fácilmente si usas una [matriz de confusión](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) para comprender cómo está funcionando el modelo.

> 🎓 Una «[matriz de confusión](https://wikipedia.org/wiki/Confusion_matrix)' (o «matriz de errores») es una tabla que muestra los verdaderos y falsos positivos y negativos de tu modelo, lo que permite evaluar la precisión de las predicciones.

1. Para usar una matriz de confusión, llama a `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Echa un vistazo a la matriz de confusión de tu modelo:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

En Scikit-learn, las filas de las matrices de confusión (del eje 0) son las etiquetas reales y las columnas del (eje 1) son las etiquetas predichas.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  VN   |  FP   |
|   1   |  FN   |  VP   |

¿Qué está pasando aquí? Supongamos que se pide a nuestro modelo que clasifique calabazas en dos categorías binarias: «blanca» y «no blanca».

- Si el modelo predice que una calabaza no es blanca y en realidad pertenece a la categoría «no blanca», lo llamamos verdadero negativo, representado por el número de la esquina superior izquierda.
- Si el modelo predice que una calabaza es blanca y en realidad pertenece a la categoría «no blanca», lo llamamos falso negativo, representado por el número de la esquina inferior izquierda. 
- Si el modelo predice que una calabaza no es blanca y en realidad pertenece a la categoría «blanca», lo llamamos falso positivo, representado por el número de la esquina superior derecha. 
- Si el modelo predice que una calabaza es blanca y en realidad pertenece a la categoría «blanca», lo llamamos verdadero positivo, representado por el número de la esquina inferior derecha.

Como quizá hayas deducido, es preferible tener más verdaderos positivos y verdaderos negativos, y menos falsos positivos y falsos negativos, lo cual indica que el modelo funciona mejor.

¿Qué relación hay entre la matriz de confusión y la precisión y la exhaustividad? Recuerda que el informe de clasificación impreso anteriormente mostraba la precisión (0.85) y la exhaustividad (0.67).

Precisión = vp / (vp + fp) = 22 / (22 + 4) = 0.8461538461538461

Exhaustividad = vp / (vp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ P: Según la matriz de confusión, ¿cómo le fue al modelo? R: No está mal; hay una buena cantidad de verdaderos negativos, pero también algunos falsos negativos. 

Repasemos los términos que vimos antes con ayuda de la correspondencia de la matriz de confusión para TP/TN y FP/FN:

🎓 Precisión: TP/(TP + FP) La fracción de instancias relevantes entre las instancias recuperadas (p. ej., qué etiquetas se clasificaron correctamente)

🎓 Exhaustividad: TP/(TP + FN) La fracción de instancias relevantes que se recuperaron, independientemente de si se clasificaron correctamente o no

🎓 puntuación f1: (2 * precisión * exhaustividad)/(precisión + exhaustividad) Media ponderada de la precisión y la exhaustividad; el mejor valor es 1 y el peor es 0

🎓 Soporte: El número de apariciones de cada etiqueta recuperada

🎓 Exactitud: (TP + TN)/(TP + TN + FP + FN) El porcentaje de etiquetas predichas correctamente para una muestra.

🎓 Promedio macro: El cálculo de las métricas medias no ponderadas para cada etiqueta, sin tener en cuenta el desequilibrio entre etiquetas.

🎓 Promedio ponderado: El cálculo de las métricas medias para cada etiqueta, teniendo en cuenta el desequilibrio entre etiquetas al ponderarlas según su soporte (el número de instancias reales de cada etiqueta).

✅ ¿Puedes pensar qué métrica deberías vigilar si quieres que tu modelo reduzca el número de falsos negativos?

## Visualiza la curva ROC de este modelo

[![Aprendizaje automático para principiantes: análisis del rendimiento de la regresión logística con curvas ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Haz clic en la imagen de arriba para ver un breve resumen en video de las curvas ROC

Hagamos una visualización más para ver la llamada curva «ROC»:

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

Con Matplotlib, representa la [Característica Operativa del Receptor](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) o ROC. Las curvas ROC suelen utilizarse para observar los resultados de un clasificador en términos de sus verdaderos positivos y falsos positivos. «Las curvas ROC suelen mostrar la tasa de verdaderos positivos en el eje Y y la tasa de falsos positivos en el eje X». Por lo tanto, la inclinación de la curva y el espacio entre la línea del punto medio y la curva son importantes: se busca una curva que suba rápidamente y sobrepase la línea. En nuestro caso, al principio hay falsos positivos y luego la línea sube y sobrepasa la línea correctamente:

![ROC](../../../../translated_images/es/ROC_2.777f20cdfc4988ca.webp)

Por último, usa la [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) de Scikit-learn para calcular el «área bajo la curva» real (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
El resultado es `0.9749908725812341`. Dado que el AUC va de 0 a 1, conviene obtener una puntuación alta, ya que un modelo que acierta el 100 % de sus predicciones tendrá un AUC de 1; en este caso, el modelo está _bastante bien_. 

En futuras lecciones sobre clasificación, aprenderás a iterar para mejorar las puntuaciones de tu modelo. Pero por ahora, ¡felicitaciones! Has completado estas lecciones sobre regresión!

---
## 🚀Desafío

Hay mucho más que explorar sobre la regresión logística! Pero la mejor manera de aprender es experimentar. Encuentra un conjunto de datos adecuado para este tipo de análisis y crea un modelo con él. ¿Qué aprendes? Consejo: prueba [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) para encontrar conjuntos de datos interesantes.

## [Cuestionario posterior a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Repaso y estudio autónomo

Lee las primeras páginas de [este artículo de Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) sobre algunos usos prácticos de la regresión logística. Piensa en qué tareas se adaptan mejor a uno u otro tipo de regresión de los que hemos estudiado hasta ahora. ¿Cuál funcionaría mejor?

## Tarea 

[Reintento de esta regresión](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->