# K-평균 군집화

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/29)

이번 단원에서는 Scikit-learn과 앞서 가져온 나이지리아 음악 데이터셋을 사용해 군집을 만드는 방법을 배웁니다. 군집화를 위한 K-평균의 기본 사항을 살펴보겠습니다. 이전 단원에서 배운 것처럼 군집을 다루는 방법은 여러 가지이며, 사용할 방법은 데이터에 따라 달라진다는 점을 기억하세요. 가장 일반적인 군집화 기법인 K-평균을 사용해 보겠습니다. 시작해 봅시다!

배우게 될 용어:

- 실루엣 점수
- 엘보 방법
- 관성
- 분산

## 소개

[K-평균 군집화](https://wikipedia.org/wiki/K-means_clustering) 은 신호 처리 분야에서 비롯된 방법입니다. 일련의 관측값을 사용해 데이터 그룹을 'k'개의 군집으로 나누고 분할하는 데 사용됩니다. 각 관측값은 주어진 데이터 포인트를 가장 가까운 '평균', 즉 군집의 중심점에 가까운 그룹에 배정하는 역할을 합니다.

군집은 다음과 같이 시각화할 수 있습니다 [보로노이 다이어그램](https://wikipedia.org/wiki/Voronoi_diagram)에는 한 점 (또는 '씨앗') 과 그에 해당하는 영역이 포함됩니다. 

![보로노이 다이어그램](../../../../translated_images/ko/voronoi.1dc1613fb0439b95.webp)

> 인포그래픽 제작: [Jen Looper](https://twitter.com/jenlooper)

K-평균 군집화 과정 [은 세 단계로 실행됩니다](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. 알고리즘은 데이터셋에서 표본을 추출해 k개의 중심점을 선택합니다. 그런 다음 다음 과정을 반복합니다:
    1. 각 표본을 가장 가까운 중심점에 배정합니다.
    2. 이전 중심점에 배정된 모든 표본의 평균값을 구해 새로운 중심점을 만듭니다.
    3. 그런 다음 새 중심점과 기존 중심점의 차이를 계산하고, 중심점이 안정될 때까지 반복합니다.

K-평균 사용의 한 가지 단점은 'k', 즉 중심점의 개수를 정해야 한다는 것입니다. 다행히 '엘보 방법'을 사용하면 적절한 'k'의 시작값을 추정할 수 있습니다. 잠시 후 직접 해 보겠습니다.

## 사전 준비

이번 단원에서는 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) 파일을 사용합니다. 이 파일에는 지난 단원에서 수행한 데이터 가져오기와 기본적인 정리 작업이 포함되어 있습니다.

## 연습 - 준비

먼저 노래 데이터를 다시 살펴보세요.

1. 각 열에 대해 다음을 호출해 상자 그림을 만드세요: `boxplot()` 열마다:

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

    이 데이터에는 약간의 잡음이 있습니다. 각 열을 상자 그림으로 살펴보면 이상치를 확인할 수 있습니다.

    ![outliers](../../../../translated_images/ko/boxplots.8228c29dabd0f292.webp)

데이터셋을 훑어보며 이러한 이상치를 제거할 수도 있지만, 그러면 데이터가 상당히 줄어들게 됩니다.

1. 우선 군집화 연습에 사용할 열을 선택하세요. 범위가 비슷한 열을 고르고, `artist_top_genre` 열을 숫자 데이터로 인코딩하세요:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. 이제 목표로 삼을 군집의 개수를 정해야 합니다. 데이터셋에서 분류해 둔 노래 장르가 3개이므로 3개로 시도해 봅시다:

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

각 데이터프레임 행에 대해 예측된 군집이 출력된 배열을 볼 수 있습니다 (0, 1 또는 2) 입니다.

1. 이 배열을 사용해 '실루엣 점수'를 계산하세요:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## 실루엣 점수

실루엣 점수가 1에 가까운지 확인하세요. 이 점수는 -1에서 1까지이며, 점수가 1이면 군집이 조밀하고 다른 군집과 잘 분리되어 있습니다. 0에 가까운 값은 군집이 겹쳐 있고 표본이 이웃 군집의 결정 경계에 매우 가깝다는 뜻입니다. [(출처)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

우리의 점수는 **.53**, 중간 정도입니다. 이는 이 데이터가 이런 유형의 군집화에 특별히 적합하지 않다는 것을 보여 주지만, 계속 진행해 봅시다.

### 연습 - 모델 만들기

1. 가져온 다음 `KMeans` 군집화 과정을 시작하세요.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    여기서 설명할 만한 부분이 몇 가지 있습니다.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### 엘보 방법

앞서 노래 장르가 3개이므로 군집도 3개를 선택해야 한다고 판단했습니다. 하지만 정말 그럴까요?

1. '엘보 방법'을 사용해 확인해 보세요.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    이전 단계에서 만든 `wcss` 변수를 사용해 엘보의 '꺾이는' 지점이 어디인지 보여 주는 차트를 만드세요. 이 지점은 최적의 군집 수를 나타냅니다. 어쩌면 **일 수도 있습니다** 3!

    ![elbow method](../../../../translated_images/ko/elbow.72676169eed744ff.webp)

## 연습 - 군집 표시하기

1. 이번에는 군집을 세 개로 설정해 과정을 다시 수행하고, 군집을 산점도로 표시해 보세요:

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

1. 모델의 정확도를 확인하세요:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    이 모델의 정확도는 그다지 높지 않습니다. 군집의 모양을 보면 그 이유를 알 수 있습니다. 

    ![clusters](../../../../translated_images/ko/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/ko/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## 분산

분산은 "평균으로부터의 제곱 차이의 평균"으로 정의됩니다 [(출처)](https://www.mathsisfun.com/data/standard-deviation.html). 이 군집화 문제에서는 데이터셋의 값이 평균에서 다소 크게 벗어나는 경향을 가리킵니다. 

✅ 이 문제를 해결할 방법을 생각해 보기 좋은 순간입니다. 데이터를 조금 더 조정해 볼까요? 다른 열을 사용해 볼까요? 다른 알고리즘을 사용해 볼까요? 힌트: [데이터를 스케일링](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) 해 정규화하고 다른 열도 테스트해 보세요.

> 이 '[분산 계산기](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)'를 사용해 개념을 좀 더 이해해 보세요.

---

## 🚀도전 과제

이 노트북에서 매개변수를 조정하며 시간을 보내 보세요. 데이터를 더 정리해 모델의 정확도를 높일 수 있을까요 (예를 들어 이상치를 제거하는 방식으로)? 특정 데이터 표본에 더 큰 가중치를 주도록 가중치를 사용할 수도 있습니다. 더 나은 군집을 만들기 위해 무엇을 더 할 수 있을까요?

힌트: 데이터를 스케일링해 보세요. 노트북에는 열의 범위가 서로 더 비슷해지도록 표준 스케일링을 적용하는 주석 처리된 코드가 있습니다. 실루엣 점수는 낮아지지만 엘보 그래프의 '꺾이는 지점'은 완만해지는 것을 확인할 수 있습니다. 데이터를 스케일링하지 않으면 분산이 더 작은 데이터에 더 큰 가중치가 실리기 때문입니다. 이 문제에 관해 더 알아보려면 [여기](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## 복습 및 자기 학습

K-평균 시뮬레이터를 살펴보세요 [예를 들면 이 시뮬레이터](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/)입니다. 이 도구를 사용하면 표본 데이터 포인트를 시각화하고 중심점을 확인할 수 있습니다. 데이터의 무작위성, 군집 수, 중심점 수를 수정할 수 있습니다. 이를 통해 데이터를 어떻게 그룹화할 수 있는지 감을 잡을 수 있나요?

또한 [이 K-평균 자료](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) 도 살펴보세요. Stanford에서 제공한 자료입니다.

## 과제

[다양한 군집화 방법을 시도해 보세요](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->