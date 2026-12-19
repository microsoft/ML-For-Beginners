# 클러스터링 소개

클러스터링은 다음과 같은 유형의 [비지도 학습](https://wikipedia.org/wiki/Unsupervised_learning) 으로, 데이터 세트에 레이블이 없거나 입력값이 미리 정의된 출력값과 짝지어져 있지 않다고 가정합니다. 다양한 알고리즘을 사용해 레이블이 없는 데이터를 살펴보고 데이터에서 감지한 패턴에 따라 그룹을 만듭니다. 

[![PSquare의 No One Like You](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 동영상을 보려면 위 이미지를 클릭하세요. 클러스터링을 활용한 머신러닝을 공부하면서 나이지리아 댄스홀 음악도 즐겨 보세요. 이 곡은 2014년에 발표된 PSquare의 인기곡입니다.

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### 소개

[클러스터링](https://doi.org/10.1007/978-0-387-30164-8_124) 은 데이터를 탐색하는 데 매우 유용합니다. 나이지리아 청중이 음악을 소비하는 방식에서 추세와 패턴을 찾아내는 데 클러스터링이 도움이 되는지 알아보겠습니다.

✅ 클러스터링의 용도를 잠시 생각해 보세요. 일상에서는 빨래 더미에서 가족들의 옷을 분류해야 할 때마다 클러스터링이 일어납니다 🧦👕👖🩲. 데이터 과학에서는 사용자의 선호도를 분석하거나 레이블이 없는 데이터 세트의 특성을 파악하려 할 때 클러스터링을 사용합니다. 클러스터링은 양말 서랍처럼 어지러운 것을 정리해 상황을 이해하는 데 도움을 줍니다.

[![머신러닝 소개](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 동영상을 보려면 위 이미지를 클릭하세요. MIT의 John Guttag이 클러스터링을 소개합니다.

실무에서는 클러스터링을 시장 세분화, 예를 들어 연령대별로 어떤 상품을 구매하는지 파악하는 데 사용할 수 있습니다. 또 다른 용도로는 이상 탐지가 있는데, 신용 카드 거래 데이터에서 사기를 찾아낼 수도 있습니다. 또는 의료 영상 묶음에서 종양을 식별하는 데 클러스터링을 사용할 수도 있습니다. 

✅ 은행, 전자상거래 또는 비즈니스 환경에서 실제로 클러스터링을 접한 적이 있는지 잠시 생각해 보세요.

> 🎓 흥미롭게도 군집 분석은 1930년대 인류학과 심리학 분야에서 시작되었습니다. 어떻게 활용되었을지 상상해 볼 수 있나요?

또는 검색 결과를 쇼핑 링크, 이미지, 리뷰 등으로 그룹화하는 데 사용할 수도 있습니다. 클러스터링은 줄이고 더 세밀하게 분석하려는 대규모 데이터 세트가 있을 때 유용하므로, 다른 모델을 구축하기 전에 데이터를 이해하는 데 활용할 수 있습니다.

✅ 데이터를 클러스터로 정리한 뒤에는 클러스터 ID를 할당합니다. 이 기법은 데이터 세트의 개인정보를 보호할 때 유용할 수 있습니다. 식별이 가능한 정보를 더 많이 드러내는 대신 데이터 포인트를 클러스터 ID로 지칭할 수 있기 때문입니다. 클러스터 안의 다른 요소가 아니라 클러스터 ID로 식별할 만한 또 다른 이유가 있을까요?

다음에서 클러스터링 기법에 대한 이해를 넓혀 보세요: [학습 모듈](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## 클러스터링 시작하기

[Scikit-learn은 다양한](https://scikit-learn.org/stable/modules/clustering.html) 클러스터링 방법을 제공합니다. 선택하는 방법은 사용 사례에 따라 달라집니다. 문서에 따르면 각 방법에는 여러 장점이 있습니다. 다음은 Scikit-learn에서 지원하는 방법과 적절한 사용 사례를 간략히 정리한 표입니다.

| 방법 이름                  | 사용 사례                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | 범용, 귀납적                                             |
| Affinity propagation         | 다수의 불균등한 클러스터, 귀납적                                       |
| Mean-shift                   | 다수의 불균등한 클러스터, 귀납적                                       |
| Spectral clustering          | 소수의 균등한 클러스터, 전이적                                       |
| Ward hierarchical clustering | 다수의 제약된 클러스터, 전이적                               |
| Agglomerative clustering     | 다수의 제약된 클러스터, 비유클리드 거리, 전이적               |
| DBSCAN                       | 비평면 기하, 불균등한 클러스터, 전이적                       |
| OPTICS                       | 비평면 기하, 밀도가 다양한 불균등한 클러스터, 전이적 |
| Gaussian mixtures            | 평면 기하, 귀납적                                               |
| BIRCH                        | 이상치가 있는 대규모 데이터 세트, 귀납적                                 |

> 🎓 클러스터를 만드는 방법은 데이터 포인트를 어떻게 모아 그룹으로 구성하느냐와 밀접한 관련이 있습니다. 몇 가지 용어를 살펴보겠습니다:
>
> 🎓 ['전이적'과 '귀납적'](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> 전이적 추론은 특정 테스트 사례에 대응하는 관찰된 학습 사례에서 도출됩니다. 귀납적 추론은 일반 규칙에 대응하는 학습 사례에서 도출되며, 그런 다음에야 이 규칙을 테스트 사례에 적용합니다. 
> 
> 예를 들어, 일부에만 레이블이 붙은 데이터 세트가 있다고 상상해 보세요. 일부 항목은 '레코드판', 일부는 'CD', 나머지는 레이블이 없습니다. 여러분의 임무는 레이블이 없는 항목에 레이블을 붙이는 것입니다. 귀납적 접근 방식을 선택한다면 '레코드판'과 'CD'를 찾아내는 모델을 학습시킨 다음, 레이블이 없는 데이터에 해당 레이블을 적용합니다. 하지만 실제로는 '카세트테이프'인 항목을 분류하는 데 어려움을 겪을 수 있습니다. 반면 전이적 접근 방식은 유사한 항목을 그룹화한 다음 그룹에 레이블을 붙이므로 이러한 미지의 데이터를 더 효과적으로 처리합니다. 이 경우 클러스터는 '둥근 음악 매체'와 '네모난 음악 매체'로 나뉠 수 있습니다. 
> 
> 🎓 ['비평면'과 '평면' 기하](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> 수학 용어에서 유래한 비평면 기하와 평면 기하는 점 사이의 거리를 측정하는 방식이 각각 '평면' ([유클리드](https://wikipedia.org/wiki/Euclidean_geometry)) 또는 '비평면' (비유클리드) 기하학적 방법을 뜻합니다. 
>
>이 맥락에서 '평면'은 유클리드 기하를 가리킵니다 (그 일부는 '평면' 기하로 배우며)비평면은 비유클리드 기하를 가리킵니다. 기하학이 머신러닝과 어떤 관련이 있을까요? 수학에 뿌리를 둔 두 분야인 만큼 클러스터의 점 사이 거리를 측정하는 공통된 방법이 필요합니다. 데이터의 특성에 따라 '평면' 방식이나 '비평면' 방식으로 측정할 수 있습니다. [유클리드 거리는](https://wikipedia.org/wiki/Euclidean_distance) 두 점 사이의 선분 길이로 측정합니다. [비유클리드 거리는](https://wikipedia.org/wiki/Non-Euclidean_geometry) 곡선을 따라 측정합니다. 시각화한 데이터가 평면 위에 존재하지 않는 것처럼 보인다면 이를 처리하기 위해 특수 알고리즘을 사용해야 할 수 있습니다.
>
![평면 및 비평면 기하 인포그래픽](../../../../translated_images/ko/flat-nonflat.d1c8c6e2a96110c1.webp)
> 인포그래픽 제작: [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 ['거리'](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> 클러스터는 거리 행렬, 즉 점 사이의 거리를 기준으로 정의됩니다. 이 거리는 몇 가지 방식으로 측정할 수 있습니다. 유클리드 클러스터는 점 값의 평균으로 정의되며, '중심점' 또는 중심을 포함합니다. 따라서 거리는 해당 중심점까지의 거리로 측정합니다. 비유클리드 거리는 다른 점들과 가장 가까운 점인 '클러스트로이드'를 기준으로 합니다. 클러스트로이드는 다양한 방식으로 정의할 수 있습니다.
> 
> 🎓 ['제약'](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [제약 클러스터링](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) 은 이 비지도 방식에 '준지도' 학습을 도입합니다. 점들 간의 관계를 '연결 금지' 또는 '연결 필수'로 표시하여 데이터 세트에 특정 규칙을 적용합니다.
>
>예를 들어 레이블이 없거나 일부에만 레이블이 있는 데이터 묶음에 알고리즘을 제한 없이 적용하면 품질이 낮은 클러스터가 생성될 수 있습니다. 위의 예에서는 클러스터가 '둥근 음악 매체', '네모난 음악 매체', '삼각형 물건', '쿠키'로 묶일 수도 있습니다. 몇 가지 제약이나 따라야 할 규칙을 제공하면 ("물건은 플라스틱으로 만들어져야 한다", "물건은 음악을 재생할 수 있어야 한다") 알고리즘의 선택 범위를 '제한'하여 더 나은 결과를 얻는 데 도움이 됩니다.
> 
> 🎓 '밀도'
> 
> '노이즈'가 있는 데이터는 '밀집'된 것으로 간주합니다. 각 클러스터의 점 사이 거리를 살펴보면 밀도가 높거나 낮을 수 있으며, 즉 '빽빽할' 수 있습니다. 따라서 이 데이터를 분석할 때는 적절한 클러스터링 방법을 사용해야 합니다. [이 글에서는](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) 밀도가 고르지 않은 노이즈 데이터 세트를 탐색할 때 K-Means 클러스터링과 HDBSCAN 알고리즘을 사용하는 것의 차이를 보여 줍니다.

## 클러스터링 알고리즘

클러스터링 알고리즘은 100가지가 넘으며, 어떤 알고리즘을 사용할지는 주어진 데이터의 특성에 따라 달라집니다. 주요 알고리즘 몇 가지를 살펴보겠습니다:

- **계층적 클러스터링**. 객체가 더 멀리 있는 객체보다 가까운 객체와의 근접성으로 분류되면, 다른 객체와의 거리를 기준으로 구성원들을 묶어 클러스터를 형성합니다. Scikit-learn의 응집 클러스터링은 계층적 방식입니다.

   ![계층적 클러스터링 인포그래픽](../../../../translated_images/ko/hierarchical.bf59403aa43c8c47.webp)
   > 인포그래픽 제작: [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **중심점 클러스터링**. 이 인기 있는 알고리즘에서는 먼저 형성할 클러스터의 개수인 'k'를 선택해야 합니다. 그런 다음 알고리즘이 클러스터의 중심점을 정하고 그 주변에 데이터를 모읍니다. [K-means 클러스터링](https://wikipedia.org/wiki/K-means_clustering) 은 중심점 클러스터링의 인기 있는 한 종류입니다. 가장 가까운 평균을 기준으로 중심을 정하므로 이러한 이름이 붙었습니다. 클러스터로부터의 제곱 거리를 최소화합니다.

   ![중심점 클러스터링 인포그래픽](../../../../translated_images/ko/centroid.097fde836cf6c918.webp)
   > 인포그래픽 제작: [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **분포 기반 클러스터링**. 통계 모델링에 기반한 분포 기반 클러스터링은 데이터 포인트가 특정 클러스터에 속할 확률을 구한 뒤 그에 따라 포인트를 할당합니다. Gaussian mixture 방법이 이 유형에 속합니다.

- **밀도 기반 클러스터링**. 데이터 포인트는 밀도, 즉 서로 얼마나 모여 있는지를 기준으로 클러스터에 할당됩니다. 그룹에서 멀리 떨어진 데이터 포인트는 이상치 또는 노이즈로 간주합니다. DBSCAN, Mean-shift, OPTICS가 이 유형에 속합니다.

- **그리드 기반 클러스터링**. 다차원 데이터 세트의 경우 그리드를 만들고 데이터를 그리드의 셀에 나누어 담아 클러스터를 형성합니다.

## 연습 - 데이터 클러스터링

클러스터링 기법은 적절한 시각화를 활용하면 훨씬 효과적이므로, 먼저 음악 데이터를 시각화해 보겠습니다. 이 연습에서는 데이터의 특성에 가장 적합한 클러스터링 방법을 결정하는 데 도움이 될 것입니다.

1. 다음 파일을 엽니다: [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) 이 폴더에 있는 파일.

1. 다음 `Seaborn` 데이터를 보기 좋게 시각화하는 패키지를 가져옵니다.

    ```python
    !pip install seaborn
    ```

1. 다음 파일에서 노래 데이터를 추가합니다: [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv)노래에 관한 데이터가 포함된 데이터프레임을 불러옵니다. 라이브러리를 가져오고 데이터를 출력하여 탐색을 준비하세요:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    데이터의 처음 몇 줄을 확인합니다:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. 데이터프레임에 대한 정보를 확인합니다. 다음을 호출하세요 `info()`:

    ```python
    df.info()
    ```

   출력은 다음과 같습니다:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 530 entries, 0 to 529
    Data columns (total 16 columns):
     #   Column            Non-Null Count  Dtype  
    ---  ------            --------------  -----  
     0   name              530 non-null    object 
     1   album             530 non-null    object 
     2   artist            530 non-null    object 
     3   artist_top_genre  530 non-null    object 
     4   release_date      530 non-null    int64  
     5   length            530 non-null    int64  
     6   popularity        530 non-null    int64  
     7   danceability      530 non-null    float64
     8   acousticness      530 non-null    float64
     9   energy            530 non-null    float64
     10  instrumentalness  530 non-null    float64
     11  liveness          530 non-null    float64
     12  loudness          530 non-null    float64
     13  speechiness       530 non-null    float64
     14  tempo             530 non-null    float64
     15  time_signature    530 non-null    int64  
    dtypes: float64(8), int64(4), object(4)
    memory usage: 66.4+ KB
    ```

1. 다음을 호출하여 null 값이 있는지 다시 확인하고 `isnull()` 합계가 0인지 확인합니다:

    ```python
    df.isnull().sum()
    ```

    문제없어 보입니다:

    ```output
    name                0
    album               0
    artist              0
    artist_top_genre    0
    release_date        0
    length              0
    popularity          0
    danceability        0
    acousticness        0
    energy              0
    instrumentalness    0
    liveness            0
    loudness            0
    speechiness         0
    tempo               0
    time_signature      0
    dtype: int64
    ```

1. 데이터를 요약합니다:

    ```python
    df.describe()
    ```

    |       | release_date | length      | popularity | danceability | acousticness | energy   | instrumentalness | liveness | loudness  | speechiness | tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | count | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | mean  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | std   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | min   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | max   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 라벨이 지정된 데이터가 필요 없는 비지도 방식인 클러스터링을 사용하는데, 왜 라벨이 있는 데이터로 이 내용을 보여 줄까요? 데이터 탐색 단계에서는 라벨이 유용하지만 클러스터링 알고리즘을 실행하는 데 꼭 필요한 것은 아닙니다. 열 머리글을 제거하고 열 번호로 데이터를 참조해도 됩니다. 

데이터의 전반적인 값을 살펴보세요. 인기도가 '0'일 수 있는데, 이는 순위가 없는 곡을 나타냅니다. 잠시 후 이런 곡을 제거하겠습니다.

1. 막대 그래프를 사용해 가장 인기 있는 장르를 확인합니다:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![가장 인기 있는 장르](../../../../translated_images/ko/popular.9c48d84b3386705f.webp)

✅ 상위 값을 더 많이 보려면 top을 `[:5]` 더 큰 값으로 설정하거나 전체를 보려면 이를 제거하세요.

최상위 장르가 'Missing'으로 표시되면 Spotify가 해당 장르를 분류하지 않았다는 뜻입니다. 그러니 이를 제거하겠습니다.

1. 누락된 데이터를 필터링하여 제거합니다

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    이제 장르를 다시 확인합니다:

    ![most popular](../../../../translated_images/ko/all-genres.1d56ef06cefbfcd6.webp)

1. 압도적으로 상위 세 장르가 이 데이터셋의 대부분을 차지합니다. 다음에 집중해 보겠습니다: `afro dancehall`, `afropop`, 그리고 `nigerian pop`, 여기에 인기도 값이 0인 항목을 제외하도록 데이터셋을 추가로 필터링합니다 (데이터셋에서 인기도로 분류되지 않았다는 뜻이며, 이 분석에서는 잡음으로 간주할 수 있습니다):

    ```python
    # value_counts() lists genres from most to least common; keep the names of the top three
    top_genres = df['artist_top_genre'].value_counts().index[:3]
    # Keep rows in one of those genres (isin) that also have a popularity above 0
    df = df[df['artist_top_genre'].isin(top_genres) & (df['popularity'] > 0)]
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

1. 데이터 사이에 특별히 강한 상관관계가 있는지 간단히 확인합니다:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![상관관계](../../../../translated_images/ko/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

이 데이터셋에서 곡의 인기도와 춤추기 적합성에 대한 인식이 특정 지점으로 수렴하나요? FacetGrid를 보면 장르와 관계없이 동심원이 나란히 나타납니다. 이 장르에서는 나이지리아 사람들의 취향이 특정 수준의 춤추기 적합성으로 수렴하는 것일까요?  

✅ 다른 데이터 포인트를 시도해 보세요 (에너지, 음량, 발화성) 그리고 다른 음악 장르도 시도해 보세요. 무엇을 발견할 수 있나요? 데이터 포인트가 전반적으로 어떻게 분포하는지 보려면 `df.describe()` 표를 살펴보세요.

### 연습 문제 - 데이터 분포

인기도를 기준으로 볼 때, 이 세 장르의 춤추기 적합성에 대한 인식은 서로 상당히 다른가요?

1. x축과 y축을 정해 상위 세 장르의 인기도와 춤추기 적합성 데이터 분포를 살펴보세요.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    전반적인 수렴 지점을 둘러싼 동심원을 통해 데이터 포인트의 분포를 확인할 수 있습니다.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/ko/distribution.9be11df42356ca95.webp)

1. 산점도를 만듭니다:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    같은 축으로 그린 산점도에서도 비슷한 수렴 패턴이 나타납니다

    ![Facetgrid](../../../../translated_images/ko/facetgrid.9b2e65ce707eba1f.webp)

일반적으로 클러스터링에서는 산점도를 사용해 데이터 클러스터를 보여 줄 수 있으므로, 이러한 유형의 시각화를 익혀 두면 매우 유용합니다. 다음 강의에서는 이 필터링된 데이터를 사용해 k-means 클러스터링을 수행하고, 흥미로운 방식으로 서로 겹치는 것처럼 보이는 데이터 그룹을 찾아보겠습니다.

---

## 🚀 도전 과제

다음 강의를 준비하며 프로덕션 환경에서 접하고 사용할 수 있는 다양한 클러스터링 알고리즘을 나타내는 차트를 만들어 보세요. 클러스터링은 어떤 문제를 해결하려고 하나요?

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## 복습 및 자기 학습

앞서 배운 것처럼 클러스터링 알고리즘을 적용하기 전에 데이터셋의 특성을 이해하는 것이 좋습니다. 이 주제에 관해 자세히 알아보려면 [여기](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[유용한 이 글에서는](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) 데이터 형태에 따라 다양한 클러스터링 알고리즘이 어떻게 작동하는지 여러 방식으로 안내합니다.

## 과제

[클러스터링을 위한 다른 시각화 방법을 조사해 보세요](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->