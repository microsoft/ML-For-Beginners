# Кластерисање помоћу алгоритма K-Means

## [Квиз пре лекције](https://ff-quizzes.netlify.app/en/ml/quiz/29)

У овој лекцији научићете како да направите кластере помоћу библиотеке Scikit-learn и скупа података о нигеријској музици који сте увезли раније. Обрадићемо основе кластерисања помоћу алгоритма K-Means. Имајте на уму да, као што сте научили у претходној лекцији, постоји много начина за рад са кластерима, а метода коју користите зависи од ваших података. Испробаћемо K-Means, јер је то најчешћа техника кластерисања. Почнимо!

Појмови које ћете научити:

- Силуетно оцењивање
- Метода лакта
- Инерција
- Варијанса

## Увод

[Кластерисање помоћу алгоритма K-Means](https://wikipedia.org/wiki/K-means_clustering) је метода изведена из области обраде сигнала. Користи се за дељење и партиционисање група података на „k“ кластера применом низа посматрања. Свако посматрање служи за груписање дате тачке података уз њену најближу „средњу вредност“, односно централну тачку кластера.

Кластери се могу приказати као [Воронојеви дијаграми](https://wikipedia.org/wiki/Voronoi_diagram), који укључују тачку (или „семе“) и одговарајућу област. 

![Воронојев дијаграм](../../../../translated_images/sr/voronoi.1dc1613fb0439b95.webp)

> инфографика аутора [Jen Looper](https://twitter.com/jenlooper)

Процес кластерисања помоћу алгоритма K-Means [одвија се у три корака](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Алгоритам бира k централних тачака узорковањем из скупа података. Затим понавља следеће кораке:
    1. Сваком узорку додељује најближи центроид.
    2. Прави нове центроиде тако што израчунава средњу вредност свих узорака додељених претходним центроидима.
    3. Затим израчунава разлику између нових и старих центроида и понавља поступак док се центроиди не стабилизују.

Једна мана коришћења алгоритма K-Means јесте то што морате да одредите „k“, односно број центроида. Срећом, „метода лакта“ помаже да се процени добра почетна вредност за „k“. Ускоро ћете је испробати.

## Предуслов

У овој лекцији радићете у датотеци [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) која садржи увоз података и прелиминарно чишћење које сте обавили у претходној лекцији.

## Вежба — припрема

За почетак поново погледајте податке о песмама.

1. Направите дијаграм кутије и бркова, позивајући `boxplot()` за сваку колону:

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

    Ови подаци су помало шумовити: ако сваку колону посматрате помоћу дијаграма кутије и бркова, видећете екстремне вредности.

    ![outliers](../../../../translated_images/sr/boxplots.8228c29dabd0f292.webp)

Могли бисте да прегледате скуп података и уклоните ове екстремне вредности, али би тада остало врло мало података.

1. За сада изаберите колоне које ћете користити у вежби кластерисања. Изаберите оне са сличним опсезима и кодирајте колону `artist_top_genre` као нумеричке податке:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Сада треба да изаберете број кластера. Знате да постоје 3 жанра песама која смо издвојили из скупа података, па испробајмо 3:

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

Видећете исписан низ са предвиђеним кластерима (0, 1 или 2) за сваки ред оквира података.

1. Помоћу овог низа израчунајте „силуетни резултат“:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Силуетни резултат

Потрудите се да силуетни резултат буде што ближи вредности 1. Овај резултат се креће од -1 до 1. Ако је резултат 1, кластер је густ и добро одвојен од других кластера. Вредност близу 0 означава преклапање кластера, при чему су узорци врло близу границе одлучивања суседних кластера. [(Извор)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Наш резултат је **.53**, дакле, тачно на средини. То показује да наши подаци нису нарочито погодни за ову врсту кластерисања, али наставимо.

### Вежба — направите модел

1. Увезите `KMeans` и започните процес кластерисања.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Потребно је објаснити неколико делова овог кода.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Метода лакта

Претходно сте закључили да, пошто сте издвојили 3 жанра песама, треба да изаберете 3 кластера. Али да ли је то заиста тако?

1. Уверите се помоћу „методе лакта“.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Користите `wcss` променљиву коју сте направили у претходном кораку да бисте направили графикон који показује где се налази „прелом“ лакта, који означава оптималан број кластера. Можда је то **заиста** 3!

    ![elbow method](../../../../translated_images/sr/elbow.72676169eed744ff.webp)

## Вежба — прикажите кластере

1. Поновите поступак, овог пута поставите број кластера на три и прикажите кластере као дијаграм расејања:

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

1. Проверите тачност модела:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Тачност овог модела није баш добра, а облик кластера наговештава и зашто. 

    ![clusters](../../../../translated_images/sr/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/sr/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Варијанса

Варијанса се дефинише као „просек квадрата одступања од средње вредности“ [(Извор)](https://www.mathsisfun.com/data/standard-deviation.html). У контексту овог проблема кластерисања, то значи да вредности у нашем скупу података превише одступају од средње вредности. 

✅ Ово је одличан тренутак да размислите о свим начинима на које бисте могли да решите овај проблем. Још мало прилагодите податке? Користите друге колоне? Испробате други алгоритам? Савет: покушајте да [скалирате податке](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) да бисте их нормализовали и тестирајте друге колоне.

> Испробајте овај „[калкулатор варијансе](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)“ да бисте боље разумели овај појам.

---

## 🚀Изазов

Посветите мало времена овој бележници и мењајте параметре. Можете ли да побољшате тачност модела додатним чишћењем података (на пример, уклањањем екстремних вредности)? Можете да користите пондере како бисте појединим узорцима података дали већу тежину. Шта још можете да урадите да бисте направили боље кластере?

Савет: покушајте да скалирате податке. У бележници постоји коментарисан код који додаје стандардно скалирање како би опсези вредности у колонама података били што сличнији. Видећете да се силуетни резултат смањује, али се „прелом“ на графикону лакта ублажава. То је зато што нескалирани подаци дају већу тежину подацима са мањом варијансом. Прочитајте нешто више о овом проблему [овде](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Квиз после лекције](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Понављање и самостално учење

Погледајте симулатор алгоритма K-Means [као што је овај](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Помоћу овог алата можете да прикажете узорке података и одредите њихове центроиде. Можете да мењате случајност података, број кластера и број центроида. Да ли вам ово помаже да разумете како подаци могу да се групишу?

Такође погледајте [овај материјал о алгоритму K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) са Универзитета Станфорд.

## Задатак

[Испробајте различите методе кластерисања](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Изјава о одрицању одговорности**:
Овај документ је преведен коришћењем услуге за аутоматски превод [Co-op Translator](https://github.com/Azure/co-op-translator). Иако тежимо тачности, имајте у виду да аутоматски преводи могу садржати грешке или нетачности. Оригинални документ на његовом изворном језику треба сматрати ауторитативним извором. За критичне информације препоручује се професионални људски превод. Нисмо одговорни за било каква неспоразума или погрешна тумачења која произилазе из коришћења овог превода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->