# Кластеризация методом K-средних

## [Тест перед занятием](https://ff-quizzes.netlify.app/en/ml/quiz/29)

На этом уроке вы узнаете, как создавать кластеры с помощью Scikit-learn и набора данных о нигерийской музыке, который вы импортировали ранее. Мы рассмотрим основы кластеризации методом K-средних. Помните, что, как вы узнали на предыдущем уроке, работать с кластерами можно по-разному, а выбор метода зависит от ваших данных. Мы попробуем метод K-средних, поскольку это наиболее распространённый метод кластеризации. Начнём!!

Вы познакомитесь со следующими терминами:

- Оценка силуэта
- Метод локтя
- Инерция
- Дисперсия

## Введение

[Кластеризация методом K-средних](https://wikipedia.org/wiki/K-means_clustering) — это метод, возникший в области обработки сигналов. Его используют для разделения и распределения групп данных по «k» кластерам на основе ряда наблюдений. Каждое наблюдение помогает отнести заданную точку данных к ближайшему «среднему значению», то есть к центру кластера.

Кластеры можно визуализировать в виде [диаграмм Вороного](https://wikipedia.org/wiki/Voronoi_diagram), которые включают точку (или «начальное значение») и соответствующую ей область. 

![диаграмма Вороного](../../../../translated_images/ru/voronoi.1dc1613fb0439b95.webp)

> инфографика от [Jen Looper](https://twitter.com/jenlooper)

Процесс кластеризации методом K-средних [выполняется в три этапа](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Алгоритм выбирает k центральных точек, случайно выбирая их из набора данных. Затем он повторяет следующие действия:
    1. Каждый образец относится к ближайшему центроиду.
    2. Создаются новые центроиды, координаты которых задаются средним значением всех образцов, отнесённых к предыдущим центроидам.
    3. Затем вычисляется разница между новыми и старыми центроидами, и процесс повторяется, пока положение центроидов не стабилизируется.

Один из недостатков метода K-средних заключается в том, что число «k», то есть количество центроидов, нужно задать заранее. К счастью, «метод локтя» помогает оценить подходящее начальное значение «k». Сейчас вы попробуете его применить.

## Подготовка

В этом уроке вы будете работать с файлом [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) в котором находятся импортированные данные и их предварительная очистка, выполненная на прошлом уроке.

## Упражнение — подготовка

Для начала ещё раз взгляните на данные о песнях.

1. Создайте диаграмму размаха, вызвав `boxplot()` для каждого столбца:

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

    Эти данные немного зашумлены: если представить каждый столбец в виде диаграммы размаха, вы увидите выбросы.

    ![outliers](../../../../translated_images/ru/boxplots.8228c29dabd0f292.webp)

Можно пройтись по набору данных и удалить эти выбросы, но тогда данных останется совсем мало.

1. Пока выберите столбцы, которые будете использовать для кластеризации. Выберите столбцы с похожими диапазонами значений и преобразуйте `artist_top_genre` столбец в числовые данные:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Теперь нужно выбрать количество кластеров. Вы знаете, что в наборе данных выделены 3 жанра песен, поэтому попробуем взять 3 кластера:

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

Вы увидите выведенный массив с предсказанными кластерами (0, 1 или 2) для каждой строки фрейма данных.

1. Используйте этот массив, чтобы вычислить «оценку силуэта»:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Оценка силуэта

Стремитесь получить оценку силуэта, близкую к 1. Она находится в диапазоне от -1 до 1. Если оценка равна 1, кластер плотный и хорошо отделён от других кластеров. Значение, близкое к 0, означает, что кластеры перекрываются, а образцы находятся очень близко к границе между соседними кластерами. [(Источник)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Наша оценка — **.53**, то есть ровно посередине. Это указывает на то, что наши данные не очень хорошо подходят для такого типа кластеризации, но продолжим.

### Упражнение — создание модели

1. Импортируйте `KMeans` и запустите процесс кластеризации.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Некоторые части этого кода требуют пояснений.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Метод локтя

Ранее вы предположили, что раз вы выделили 3 жанра песен, то следует выбрать 3 кластера. Но так ли это?

1. Проверьте это с помощью «метода локтя».

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Используйте `wcss` переменную, созданную на предыдущем шаге, чтобы построить график и определить, где находится «изгиб» локтя, указывающий на оптимальное число кластеров. Возможно, это **и есть** 3!

    ![elbow method](../../../../translated_images/ru/elbow.72676169eed744ff.webp)

## Упражнение — визуализация кластеров

1. Повторите процесс, на этот раз задав три кластера, и выведите их в виде диаграммы рассеяния:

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

1. Проверьте точность модели:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Точность этой модели довольно низкая, и форма кластеров подсказывает, почему. 

    ![clusters](../../../../translated_images/ru/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/ru/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Дисперсия

Дисперсия определяется как «среднее значение квадратов отклонений от среднего» [(Источник)](https://www.mathsisfun.com/data/standard-deviation.html). В контексте этой задачи кластеризации это означает, что значения в нашем наборе данных слишком сильно отклоняются от среднего. 

✅ Сейчас самое время подумать, как можно исправить эту проблему. Ещё немного изменить данные? Использовать другие столбцы? Взять другой алгоритм? Подсказка: попробуйте [масштабировать данные](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) для их нормализации и протестируйте другие столбцы.

> Попробуйте этот «[калькулятор дисперсии](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)», чтобы лучше понять эту концепцию.

---

## 🚀Задача

Поэкспериментируйте с этим ноутбуком, меняя параметры. Сможете ли вы повысить точность модели, тщательнее очистив данные (например, удалив выбросы)? Можно использовать веса, чтобы придавать определённым образцам данных большее значение. Что ещё можно сделать, чтобы получить более качественные кластеры?

Подсказка: попробуйте масштабировать данные. В ноутбуке есть закомментированный код, который добавляет стандартизацию, чтобы диапазоны значений в столбцах данных стали более похожими. Вы заметите, что оценка силуэта снижается, а «изгиб» на графике локтя становится более плавным. Это происходит потому, что немасштабированные данные позволяют данным с меньшей дисперсией иметь больший вес. Подробнее об этой проблеме можно прочитать [здесь](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Тест после занятия](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Повторение и самостоятельное изучение

Попробуйте симулятор K-средних [например, этот](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). С помощью этого инструмента можно визуализировать образцы данных и определять центроиды. Вы можете менять случайность данных, количество кластеров и количество центроидов. Поможет ли это понять, как можно группировать данные?

Также взгляните на [этот материал о методе K-средних](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) от Стэнфордского университета.

## Задание

[Попробуйте разные методы кластеризации](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от ответственности**:
Этот документ был переведен с использованием сервиса машинного перевода [Co-op Translator](https://github.com/Azure/co-op-translator). Несмотря на наши усилия по обеспечению точности, имейте в виду, что автоматический перевод может содержать ошибки или неточности. Оригинальный документ на его исходном языке следует считать авторитетным источником. Для получения критически важной информации рекомендуется обратиться к профессиональному человеческому переводу. Мы не несем ответственности за любые недоразумения или неправильные толкования, возникшие в результате использования этого перевода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->