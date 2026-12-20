# Кластеризація методом K-Means

## [Тест перед уроком](https://ff-quizzes.netlify.app/en/ml/quiz/29)

На цьому уроці ви дізнаєтеся, як створювати кластери за допомогою Scikit-learn і набору даних про нігерійську музику, який ви імпортували раніше. Ми розглянемо основи кластеризації методом K-Means. Пам’ятайте, що, як ви дізналися на попередньому уроці, працювати з кластерами можна різними способами, а вибір методу залежить від ваших даних. Ми спробуємо K-Means, оскільки це найпоширеніша техніка кластеризації. Почнімо!

Терміни, про які ви дізнаєтеся:

- Оцінювання за коефіцієнтом силуету
- Метод ліктя
- Інерція
- Дисперсія

## Вступ

[Кластеризація методом K-Means](https://wikipedia.org/wiki/K-means_clustering) — це метод, що походить із галузі обробки сигналів. Його використовують для поділу та розподілу груп даних на «k» кластерів на основі послідовності спостережень. Кожне спостереження допомагає віднести певну точку даних до найближчого «середнього значення», або центральної точки кластера.

Кластери можна візуалізувати за допомогою [діаграм Вороного](https://wikipedia.org/wiki/Voronoi_diagram), які містять точку (або «початкову точку») та відповідну їй область. 

![діаграма Вороного](../../../../translated_images/uk/voronoi.1dc1613fb0439b95.webp)

> інфографіка від [Jen Looper](https://twitter.com/jenlooper)

Процес кластеризації методом K-Means [відбувається у три етапи](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Алгоритм вибирає k центральних точок із набору даних. Потім він повторює такі кроки:
    1. Він призначає кожен зразок найближчому центроїду.
    2. Він створює нові центроїди, обчислюючи середнє значення всіх зразків, призначених попереднім центроїдам.
    3. Потім він обчислює різницю між новими та старими центроїдами й повторює процес, доки центроїди не стабілізуються.

Один із недоліків K-Means полягає в тому, що потрібно задати «k», тобто кількість центроїдів. На щастя, «метод ліктя» допомагає оцінити хороше початкове значення «k». Ви спробуєте його за хвилину.

## Необхідна підготовка

На цьому уроці ви працюватимете з файлом [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) який містить імпорт даних і попереднє очищення, виконане на попередньому уроці.

## Вправа — підготовка

Для початку ще раз перегляньте дані про пісні.

1. Створіть діаграму розмаху, викликавши `boxplot()` для кожного стовпця:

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

    Ці дані дещо зашумлені: якщо переглянути діаграму розмаху для кожного стовпця, можна побачити викиди.

    ![outliers](../../../../translated_images/uk/boxplots.8228c29dabd0f292.webp)

Можна переглянути набір даних і видалити ці викиди, але тоді даних залишиться зовсім мало.

1. Поки що виберіть стовпці, які використовуватимете для вправи з кластеризації. Виберіть стовпці зі схожими діапазонами та закодуйте `artist_top_genre` стовпець як числові дані:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Тепер потрібно вибрати кількість кластерів. Ви знаєте, що в наборі даних є 3 жанри пісень, тож спробуймо 3:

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

Ви побачите виведений масив із передбаченими кластерами (0, 1 або 2) для кожного рядка фрейму даних.

1. Використайте цей масив, щоб обчислити «коефіцієнт силуету»:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Коефіцієнт силуету

Прагніть отримати коефіцієнт силуету, ближчий до 1. Це значення змінюється від -1 до 1. Якщо воно дорівнює 1, кластер є щільним і добре відокремленим від інших кластерів. Значення, близьке до 0, свідчить про кластери, що перекриваються, а їхні зразки розташовані дуже близько до межі рішень сусідніх кластерів. [(Джерело)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Наш результат — **.53**, тобто майже посередині. Це свідчить про те, що наші дані не надто добре підходять для такого типу кластеризації, але продовжмо.

### Вправа — створення моделі

1. Імпортуйте `KMeans` та розпочніть процес кластеризації.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Деякі моменти варто пояснити.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Метод ліктя

Раніше ви припустили, що, оскільки ви вибрали 3 жанри пісень, слід обрати 3 кластери. Але чи справді це так?

1. Переконайтеся в цьому за допомогою «методу ліктя».

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Використайте `wcss` змінну, створену на попередньому кроці, щоб побудувати графік і побачити, де розташований «згин» ліктя, який вказує на оптимальну кількість кластерів. Можливо, це **буде** 3!

    ![elbow method](../../../../translated_images/uk/elbow.72676169eed744ff.webp)

## Вправа — відображення кластерів

1. Повторіть процес, цього разу задавши три кластери, і відобразіть їх на діаграмі розсіювання:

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

1. Перевірте точність моделі:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Точність цієї моделі невисока, і форма кластерів підказує чому. 

    ![clusters](../../../../translated_images/uk/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/uk/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Дисперсія

Дисперсія визначається як «середнє значення квадратів різниць від середнього» [(Джерело)](https://www.mathsisfun.com/data/standard-deviation.html). У контексті цієї задачі кластеризації це означає, що значення в нашому наборі даних надто сильно відхиляються від середнього. 

✅ Саме час подумати про способи виправити цю проблему. Ще трохи змінити дані? Використати інші стовпці? Спробувати інший алгоритм? Підказка: спробуйте [масштабувати дані](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) для їх нормалізації та протестуйте інші стовпці.

> Спробуйте цей «[калькулятор дисперсії](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)», щоб краще зрозуміти цю концепцію.

---

## 🚀Завдання-виклик

Попрацюйте з цим ноутбуком, змінюючи параметри. Чи зможете ви підвищити точність моделі, ретельніше очистивши дані (наприклад, видаливши викиди)? Ви можете використовувати ваги, щоб надати певним зразкам даних більшої ваги. Що ще можна зробити, щоб створити кращі кластери?

Підказка: спробуйте масштабувати дані. У ноутбуці є закоментований код, який додає стандартне масштабування, щоб діапазони значень у стовпцях даних були більш схожими. Ви побачите, що коефіцієнт силуету зменшиться, а «згин» на графіку ліктя стане плавнішим. Це відбувається тому, що без масштабування дані з меншою дисперсією мають більшу вагу. Докладніше про цю проблему можна прочитати [тут](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Тест після уроку](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Повторення та самостійне навчання

Перегляньте симулятор K-Means [наприклад, цей](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). За допомогою цього інструмента можна візуалізувати зразки даних і визначити їхні центроїди. Ви можете змінювати випадковість даних, кількість кластерів і кількість центроїдів. Чи допоможе це зрозуміти, як можна групувати дані?

Також перегляньте [цей матеріал про K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) від Стенфордського університету.

## Завдання

[Спробуйте різні методи кластеризації](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Відмова від відповідальності**:
Цей документ було перекладено за допомогою сервісу штучного інтелекту для перекладу [Co-op Translator](https://github.com/Azure/co-op-translator). Хоча ми прагнемо до точності, будь ласка, майте на увазі, що автоматичні переклади можуть містити помилки або неточності. Оригінальний документ рідною мовою слід вважати авторитетним джерелом. Для критично важливої інформації рекомендується професійний людський переклад. Ми не несемо відповідальності за будь-які непорозуміння або неправильні тлумачення, що виникли внаслідок використання цього перекладу.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->