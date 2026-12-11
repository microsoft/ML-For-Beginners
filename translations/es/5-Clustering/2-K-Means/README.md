# Agrupamiento K-Means

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/29)

En esta lección aprenderás a crear clústeres con Scikit-learn y el conjunto de datos de música nigeriana que importaste anteriormente. Veremos los conceptos básicos del agrupamiento K-Means. Ten en cuenta que, como aprendiste en la lección anterior, hay muchas formas de trabajar con clústeres y el método que uses depende de tus datos. Probaremos K-Means, ya que es la técnica de agrupamiento más común. ¡Empecemos!!

Términos que aprenderás:

- Puntuación de silueta
- Método del codo
- Inercia
- Varianza

## Introducción

[Agrupamiento K-Means](https://wikipedia.org/wiki/K-means_clustering) es un método derivado del ámbito del procesamiento de señales. Se usa para dividir y particionar grupos de datos en «k» clústeres mediante una serie de observaciones. Cada observación sirve para agrupar un punto de datos determinado con la «media» más cercana, es decir, el punto central de un clúster.

Los clústeres se pueden visualizar como [diagramas de Voronoi](https://wikipedia.org/wiki/Voronoi_diagram), que incluyen un punto (o «semilla») y su región correspondiente. 

![diagrama de Voronoi](../../../../translated_images/es/voronoi.1dc1613fb0439b95.webp)

> infografía de [Jen Looper](https://twitter.com/jenlooper)

El proceso de agrupamiento K-Means [se lleva a cabo en tres pasos](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. El algoritmo selecciona k puntos centrales tomando muestras del conjunto de datos. Después, repite lo siguiente:
    1. Asigna cada muestra al centroide más cercano.
    2. Crea nuevos centroides calculando el valor medio de todas las muestras asignadas a los centroides anteriores.
    3. Luego, calcula la diferencia entre los centroides nuevos y los anteriores, y repite el proceso hasta que los centroides se estabilicen.

Una desventaja de K-Means es que tendrás que establecer «k», es decir, el número de centroides. Afortunadamente, el «método del codo» ayuda a estimar un buen valor inicial para «k». Lo probarás enseguida.

## Requisito previo

En esta lección trabajarás con el archivo [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) que incluye la importación de datos y la limpieza preliminar que realizaste en la lección anterior.

## Ejercicio: preparación

Empieza por volver a examinar los datos de las canciones.

1. Crea un diagrama de caja, llamando a `boxplot()` para cada columna:

    ```python
    plt.figure(figsize=(20,20), dpi=200)
    
    plt.subplot(4,3,1)
    sns.boxplot(x = 'popularity', data = df)
    
    plt.subplot(4,3,2)
    sns.boxplot(x = 'acousticness', data = df)
    
    plt.subplot(4,3,3)
    sns.boxplot(x = 'energy', data = df)
    
    plt.subplot(4,3,4)
    sns.boxplot(x = 'instrumentalness', data = df)
    
    plt.subplot(4,3,5)
    sns.boxplot(x = 'liveness', data = df)
    
    plt.subplot(4,3,6)
    sns.boxplot(x = 'loudness', data = df)
    
    plt.subplot(4,3,7)
    sns.boxplot(x = 'speechiness', data = df)
    
    plt.subplot(4,3,8)
    sns.boxplot(x = 'tempo', data = df)
    
    plt.subplot(4,3,9)
    sns.boxplot(x = 'time_signature', data = df)
    
    plt.subplot(4,3,10)
    sns.boxplot(x = 'danceability', data = df)
    
    plt.subplot(4,3,11)
    sns.boxplot(x = 'length', data = df)
    
    plt.subplot(4,3,12)
    sns.boxplot(x = 'release_date', data = df)
    ```

    Estos datos tienen algo de ruido: al observar cada columna en un diagrama de caja, puedes ver valores atípicos.

    ![outliers](../../../../translated_images/es/boxplots.8228c29dabd0f292.webp)

Podrías recorrer el conjunto de datos y eliminar estos valores atípicos, pero eso reduciría bastante los datos.

1. Por ahora, elige las columnas que usarás para el ejercicio de agrupamiento. Escoge las que tengan rangos similares y codifica la columna `artist_top_genre` como datos numéricos:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Ahora tienes que elegir cuántos clústeres quieres obtener. Sabes que hay 3 géneros de canciones que separamos del conjunto de datos, así que probemos con 3:

    ```python
    from sklearn.cluster import KMeans
    
    nclusters = 3 
    seed = 0
    
    km = KMeans(n_clusters=nclusters, random_state=seed)
    km.fit(X)
    
    # Predict the cluster for each data point
    
    y_cluster_kmeans = km.predict(X)
    y_cluster_kmeans
    ```

Verás una matriz con los clústeres predichos (0, 1 o 2) para cada fila del dataframe.

1. Usa esta matriz para calcular una «puntuación de silueta»:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Puntuación de silueta

Busca una puntuación de silueta más cercana a 1. Esta puntuación varía entre -1 y 1; si es 1, el clúster es denso y está bien separado de los demás. Un valor cercano a 0 representa clústeres superpuestos, con muestras muy cerca del límite de decisión de los clústeres vecinos. [(Fuente)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Nuestra puntuación es **.53**, así que está justo en el medio. Esto indica que nuestros datos no son especialmente adecuados para este tipo de agrupamiento, pero sigamos adelante.

### Ejercicio: crear un modelo

1. Importa `KMeans` y empieza el proceso de agrupamiento.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Hay algunas partes que conviene explicar.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Método del codo

Antes dedujiste que, como has seleccionado 3 géneros de canciones, deberías elegir 3 clústeres. Pero ¿es así?

1. Usa el «método del codo» para asegurarte.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Usa la `wcss` variable que creaste en el paso anterior para crear un gráfico que muestre dónde está la «curva» del codo, que indica el número óptimo de clústeres. Quizás **sea** 3!

    ![elbow method](../../../../translated_images/es/elbow.72676169eed744ff.webp)

## Ejercicio: mostrar los clústeres

1. Prueba de nuevo el proceso, esta vez estableciendo tres clústeres, y muéstralos en un gráfico de dispersión:

    ```python
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters = 3)
    kmeans.fit(X)
    labels = kmeans.predict(X)
    plt.scatter(df['popularity'],df['danceability'],c = labels)
    plt.xlabel('popularity')
    plt.ylabel('danceability')
    plt.show()
    ```

1. Comprueba la precisión del modelo:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    La precisión de este modelo no es muy buena, y la forma de los clústeres te da una pista del motivo. 

    ![clusters](../../../../translated_images/es/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/es/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Varianza

La varianza se define como «el promedio de las diferencias al cuadrado respecto a la media» [(Fuente)](https://www.mathsisfun.com/data/standard-deviation.html). En el contexto de este problema de agrupamiento, se refiere a que los valores de nuestro conjunto de datos tienden a desviarse demasiado de la media. 

✅ Es un buen momento para pensar en todas las formas en que podrías corregir este problema. ¿Modificar un poco más los datos? ¿Usar columnas diferentes? ¿Usar otro algoritmo? Pista: prueba a [escalar tus datos](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) para normalizarlos y probar otras columnas.

> Prueba esta «[calculadora de varianza](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)» para entender un poco mejor el concepto.

---

## 🚀Desafío

Dedica algo de tiempo a este cuaderno y modifica los parámetros. ¿Puedes mejorar la precisión del modelo limpiando más los datos ((eliminando valores atípicos, por ejemplo))? Puedes usar pesos para dar más peso a determinadas muestras de datos. ¿Qué más puedes hacer para crear mejores clústeres?

Pista: prueba a escalar tus datos. En el cuaderno hay código comentado que aplica un escalado estándar para que los rangos de las columnas de datos se parezcan más. Verás que, aunque la puntuación de silueta disminuye, la «curva» del gráfico del codo se suaviza. Esto se debe a que dejar los datos sin escalar hace que los datos con menor varianza tengan más peso. Lee un poco más sobre este problema [aquí](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Repaso y estudio autónomo

Echa un vistazo a un simulador de K-Means [como este](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Puedes usar esta herramienta para visualizar puntos de datos de muestra y determinar sus centroides. Puedes modificar la aleatoriedad de los datos, el número de clústeres y el número de centroides. ¿Te ayuda esto a hacerte una idea de cómo se pueden agrupar los datos?

Además, echa un vistazo a [este folleto sobre K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) de Stanford.

## Tarea

[Prueba distintos métodos de agrupamiento](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->