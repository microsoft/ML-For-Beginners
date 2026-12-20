# Клъстеризация с K-Means

## [Тест преди урока](https://ff-quizzes.netlify.app/en/ml/quiz/29)

В този урок ще научите как да създавате клъстери със Scikit-learn и набора от данни за нигерийска музика, който импортирахте по-рано. Ще разгледаме основите на клъстеризацията с K-Means. Имайте предвид, че както научихте в предишния урок, има много начини за работа с клъстери, а използваният метод зависи от данните ви. Ще опитаме K-Means, тъй като това е най-разпространената техника за клъстеризация. Да започваме!

Термини, които ще научите:

- Оценка по силуета
- Метод на лакътя
- Инерция
- Дисперсия

## Въведение

[Клъстеризация с K-Means](https://wikipedia.org/wiki/K-means_clustering) е метод, произхождащ от областта на обработката на сигнали. Използва се за разделяне и групиране на набори от данни в „k“ клъстера чрез поредица от наблюдения. Всяко наблюдение служи за групиране на дадена точка от данните към най-близката ѝ „средна стойност“, или централната точка на клъстер.

Клъстерите могат да се визуализират като [диаграми на Вороной](https://wikipedia.org/wiki/Voronoi_diagram), които включват точка (или „начална точка“) и съответната ѝ област. 

![диаграма на Вороной](../../../../translated_images/bg/voronoi.1dc1613fb0439b95.webp)

> инфографика от [Jen Looper](https://twitter.com/jenlooper)

Процесът на клъстеризация с K-Means [се изпълнява в три стъпки](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Алгоритъмът избира k централни точки чрез извадка от набора от данни. След това повтаря следните стъпки:
    1. Присвоява всяка извадка към най-близкия центроид.
    2. Създава нови центроиди, като изчислява средната стойност на всички извадки, присвоени към предишните центроиди.
    3. След това изчислява разликата между новите и старите центроиди и повтаря процеса, докато центроидите се стабилизират.

Един от недостатъците на K-Means е, че трябва да зададете „k“, тоест броя на центроидите. За щастие „методът на лакътя“ помага да се изчисли подходяща начална стойност за „k“. Ще го изпробвате след малко.

## Предварителни знания

В този урок ще работите с файла [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) който съдържа импортирането на данните и първоначалното им почистване, извършени в предишния урок.

## Упражнение – подготовка

Започнете, като разгледате отново данните за песните.

1. Създайте диаграма тип boxplot, като извикате `boxplot()` за всяка колона:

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

    Тези данни са малко шумни: като разгледате всяка колона като диаграма тип boxplot, ще забележите отклоняващи се стойности.

    ![outliers](../../../../translated_images/bg/boxplots.8228c29dabd0f292.webp)

Можете да прегледате набора от данни и да премахнете тези отклоняващи се стойности, но така данните ще станат доста оскъдни.

1. Засега изберете кои колони ще използвате в упражнението за клъстеризация. Изберете такива с подобни диапазони и кодирайте колоната `artist_top_genre` като числови данни:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Сега трябва да изберете към колко клъстера да се стремите. Знаете, че от набора от данни отделихме 3 музикални жанра, затова нека опитаме с 3:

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

Ще видите отпечатан масив с прогнозирани клъстери (0, 1 или 2) за всеки ред от рамката с данни.

1. Използвайте този масив, за да изчислите „коефициент на силуета“:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Коефициент на силуета

Стремете се към коефициент на силуета, близък до 1. Този коефициент варира от -1 до 1. Ако е равен на 1, клъстерът е плътен и добре отделен от останалите клъстери. Стойност близо до 0 показва припокриващи се клъстери, чиито извадки са много близо до границата на решението със съседните клъстери. [(Източник)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Нашият коефициент е **.53**, тоест е точно по средата. Това показва, че данните ни не са особено подходящи за този тип клъстеризация, но нека продължим.

### Упражнение – създаване на модел

1. Импортирайте `KMeans` и започнете процеса на клъстеризация.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Има няколко части тук, които заслужават обяснение.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Метод на лакътя

По-рано преценихте, че тъй като сте избрали 3 музикални жанра, трябва да изберете 3 клъстера. Но дали наистина е така?

1. Използвайте „метода на лакътя“, за да се уверите.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Използвайте `wcss` променливата, която създадохте в предишната стъпка, за да направите диаграма, показваща къде се намира „пречупването“ на лакътя, което указва оптималния брой клъстери. Може би той **е** 3!

    ![elbow method](../../../../translated_images/bg/elbow.72676169eed744ff.webp)

## Упражнение – визуализиране на клъстерите

1. Опитайте отново, като този път зададете три клъстера и ги покажете в точкова диаграма:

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

1. Проверете точността на модела:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Точността на този модел не е много добра, а формата на клъстерите подсказва защо. 

    ![clusters](../../../../translated_images/bg/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/bg/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Дисперсия

Дисперсията се определя като „средната стойност на квадратите на разликите спрямо средната стойност“ [(Източник)](https://www.mathsisfun.com/data/standard-deviation.html). В контекста на този проблем с клъстеризацията това се отнася до факта, че стойностите в набора ни от данни обикновено се отклоняват твърде много от средната стойност. 

✅ Това е чудесен момент да помислите за всички начини, по които бихте могли да поправите този проблем. Да промените още малко данните? Да използвате други колони? Да използвате друг алгоритъм? Подсказка: Опитайте да [мащабирате данните си](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) за да ги нормализирате и да изпробвате други колони.

> Опитайте този „[калкулатор за дисперсия](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)“, за да разберете малко по-добре понятието.

---

## 🚀Предизвикателство

Отделете малко време за този бележник и експериментирайте с параметрите. Можете ли да подобрите точността на модела, като почистите данните допълнително (например като премахнете отклоняващите се стойности)? Можете да използвате тегла, за да придадете по-голяма тежест на определени извадки от данните. Какво друго можете да направите, за да създадете по-добри клъстери?

Подсказка: Опитайте да мащабирате данните си. В бележника има коментиран код, който добавя стандартизиране, за да направи диапазоните на колоните с данни по-близки един до друг. Ще забележите, че макар коефициентът на силуета да намалява, „пречупването“ на графиката на лакътя се заглажда. Това е така, защото ако оставите данните немащабирани, данните с по-малка дисперсия получават по-голяма тежест. Прочетете още по този въпрос [тук](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Тест след урока](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Преговор и самостоятелно учене

Разгледайте симулатор на K-Means [като този](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Можете да използвате този инструмент, за да визуализирате примерни точки от данни и да определите техните центроиди. Можете да променяте случайността на данните, броя на клъстерите и броя на центроидите. Помага ли ви това да разберете как могат да се групират данните?

Също така разгледайте [този материал за K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) от Stanford.

## Задание

[Опитайте различни методи за клъстеризация](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от отговорност**:
Този документ е преведен с помощта на AI преводачески услуга [Co-op Translator](https://github.com/Azure/co-op-translator). Въпреки че се стремим към точност, моля имайте предвид, че автоматизираните преводи могат да съдържат грешки или неточности. Оригиналният документ на неговия роден език трябва да се счита за авторитетен източник. За критична информация се препоръчва професионален човешки превод. Ние не носим отговорност за каквито и да е недоразумения или неправилни тълкувания, произтичащи от използването на този превод.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->