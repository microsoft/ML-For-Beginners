# 범주를 예측하는 로지스틱 회귀

![로지스틱 회귀와 선형 회귀 인포그래픽](../../../../translated_images/ko/linear-vs-logistic.ba180bf95e7ee667.webp)

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [이 강의는 R로도 제공됩니다!!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## 소개

회귀에 관한 마지막 강의인 이번 강의에서는 기본적인 _전통적인_ 머신러닝 기법 중 하나인 로지스틱 회귀를 살펴봅니다. 이 기법을 사용하면 패턴을 찾아 이진 범주를 예측할 수 있습니다. 이 사탕은 초콜릿일까요, 아닐까요? 이 질병은 전염성이 있을까요, 없을까요? 이 고객은 이 제품을 선택할까요, 아닐까요? 

이번 강의에서는 다음을 배웁니다.

- 새로운 데이터 시각화 라이브러리
- 로지스틱 회귀 기법

이 유형의 회귀를 활용하는 방법에 대한 이해를 이 [학습 모듈에서](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## 선수 지식

호박 데이터를 다뤄 보면서 이제 데이터에 익숙해졌으므로, 함께 사용할 수 있는 이진 범주가 하나 있다는 것을 알 수 있습니다. `Color`.

일부 변수를 바탕으로 _주어진 호박이 어떤 색일 가능성이 높은지_ (주황색 🎃 또는 흰색 👻).

> 회귀를 다루는 강의에서 이진 분류를 언급하는 이유는 무엇일까요? 표현상의 편의 때문일 뿐입니다. 로지스틱 회귀는 [실제로는 분류 방법이며](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)선형 기반 방법입니다. 다음 강의 모음에서 데이터를 분류하는 다른 방법을 알아보세요.

## 질문 정의하기

여기서는 이를 이진 범주인 '흰색' 또는 '흰색 아님'으로 표현하겠습니다. 데이터 세트에는 '줄무늬' 범주도 있지만 사례가 거의 없으므로 사용하지 않겠습니다. 어차피 데이터 세트에서 결측값을 제거하면 이 범주는 사라집니다.

> 🎃 재미있는 사실: 흰색 호박은 때때로 '유령' 호박이라고 부릅니다. 조각하기가 그리 쉽지 않아 주황색 호박만큼 인기가 있지는 않지만, 멋지게 생겼습니다! 따라서 질문을 '유령' 또는 '유령 아님'으로 바꿔 표현할 수도 있습니다. 👻

## 로지스틱 회귀 소개

로지스틱 회귀는 앞서 배운 선형 회귀와 몇 가지 중요한 점에서 다릅니다.

[![초보자를 위한 머신러닝 - 머신러닝 분류를 위한 로지스틱 회귀 이해하기](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 위 이미지를 클릭하면 로지스틱 회귀에 대한 짧은 개요 동영상을 볼 수 있습니다.

### 이진 분류

로지스틱 회귀는 선형 회귀와 같은 기능을 제공하지 않습니다. 전자는 이진 범주에 대한 예측을 제공합니다 ("흰색 또는 흰색 아님") 반면 후자는 연속값을 예측할 수 있습니다. 예를 들어 호박의 원산지와 수확 시점이 주어졌을 때 _가격이 얼마나 오를지_.

![호박 분류 모델](../../../../translated_images/ko/pumpkin-classifier.562771f104ad5436.webp)
> 인포그래픽 제작: [Dasani Madipalli](https://twitter.com/dasani_decoded)

### 다른 분류 방식

다항 로지스틱 회귀와 순서형 로지스틱 회귀를 비롯한 다른 유형의 로지스틱 회귀도 있습니다.

- <strong>다항</strong>, 두 개 이상의 범주("주황색, 흰색, 줄무늬")를 다룹니다.
- <strong>순서형</strong>, 순서가 있는 범주를 다룹니다. 호박을 한정된 크기별로 정렬하는 것처럼 결과를 논리적으로 정렬하고자 할 때 유용합니다 (미니, 소형, 중형, 대형, 특대형, 초특대형).

![다항 회귀와 순서형 회귀](../../../../translated_images/ko/multinomial-vs-ordinal.36701b4850e37d86.webp)

### 변수 간 상관관계는 필수가 아닙니다

선형 회귀는 상관관계가 높은 변수를 사용할 때 더 잘 작동했던 것을 기억하시나요? 로지스틱 회귀는 반대입니다. 변수들이 서로 일치할 필요가 없습니다. 상관관계가 다소 약한 이 데이터에는 오히려 적합합니다.

### 정제된 데이터가 많이 필요합니다

로지스틱 회귀는 더 많은 데이터를 사용하면 더 정확한 결과를 제공합니다. 이 작업에는 작은 데이터 세트가 적합하지 않으므로 이 점을 염두에 두세요.

[![초보자를 위한 머신러닝 - 로지스틱 회귀를 위한 데이터 분석 및 준비](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 위 이미지를 클릭하면 선형 회귀를 위한 데이터 준비에 대한 짧은 개요 동영상을 볼 수 있습니다

✅ 로지스틱 회귀에 적합한 데이터 유형을 생각해 보세요

## 연습 - 데이터 정리하기

먼저 결측값을 삭제하고 일부 열만 선택해 데이터를 조금 정리합니다.

1. 다음 코드를 추가하세요.

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    새 데이터 프레임을 언제든지 살펴볼 수 있습니다.

    ```python
    pumpkins.info
    ```

### 시각화 - 범주형 플롯

이제 호박 데이터가 들어 있는 [시작 노트북을](./notebook.ipynb) 다시 불러와 몇 가지 변수가 포함된 데이터 세트가 유지되도록 정리했습니다. 여기에는 `Color`도 포함됩니다. 다른 라이브러리를 사용해 노트북에서 데이터 프레임을 시각화해 봅시다. [Seaborn](https://seaborn.pydata.org/index.html)은 앞서 사용한 Matplotlib을 기반으로 합니다. 

Seaborn은 데이터를 시각화하는 몇 가지 편리한 방법을 제공합니다. 예를 들어, 각 `Variety` 및 `Color` 에 대한 데이터 분포를 범주형 플롯으로 비교할 수 있습니다.

1. 다음 함수를 사용해 이런 플롯을 만들고, 호박 데이터와 `catplot` 함수를 사용해 호박 데이터를 불러온 다음 `pumpkins`각 호박 범주에 색상 매핑을 지정합니다 (주황색 또는 흰색):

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

    ![시각화한 데이터 그리드](../../../../translated_images/ko/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### 데이터 전처리: 특성 및 레이블 인코딩
호박 데이터 세트의 모든 열에는 문자열 값이 들어 있습니다. 범주형 데이터는 사람에게는 직관적이지만 기계에는 그렇지 않습니다. 머신러닝 알고리즘은 숫자를 잘 처리합니다. 따라서 인코딩은 데이터 전처리 단계에서 매우 중요한 과정입니다. 범주형 데이터를 정보 손실 없이 숫자 데이터로 바꿀 수 있기 때문입니다. 인코딩을 잘하면 좋은 모델을 만들 수 있습니다.

특성 인코딩에는 크게 두 가지 유형의 인코더가 있습니다.

1. 순서형 인코더: 데이터가 논리적인 순서를 따르는 범주형 변수에 적합합니다. 예를 들어 데이터 세트의 `Item Size` 열이 여기에 해당합니다. 이 인코더는 각 범주를 열에서 해당 범주의 순서를 나타내는 숫자에 대응시킵니다.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. 범주형 인코더: 데이터가 논리적인 순서를 따르지 않는 범주형 변수에 적합합니다. 데이터 세트에서 `Item Size` 을 제외한 모든 특성이 여기에 해당합니다. 원-핫 인코딩을 적용하므로 각 범주는 이진 열로 표현됩니다. 호박이 해당 품종에 속하면 인코딩된 변수는 1이고, 그렇지 않으면 0입니다.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
그다음 `ColumnTransformer` 을 사용해 여러 인코더를 하나의 단계로 결합하고 해당 열에 적용합니다.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
반면 레이블을 인코딩할 때는 scikit-learn의 `LabelEncoder` 클래스를 사용합니다. 이 유틸리티 클래스는 레이블을 0부터 n_classes-1 (여기서는 0과 1입니다).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
사이의 값으로만 구성되도록 정규화하는 데 도움을 줍니다. 특성과 레이블을 인코딩한 뒤에는 이들을 새 데이터 프레임으로 병합할 수 있습니다 `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ 다음에 순서형 인코더를 사용하면 어떤 장점이 있을까요? `Item Size` 열에 대해

### 변수 간 관계 분석하기

이제 데이터를 전처리했으므로 특성과 레이블 간의 관계를 분석해, 특성을 바탕으로 모델이 레이블을 얼마나 잘 예측할 수 있을지 파악해 보겠습니다.
이런 분석을 수행하는 가장 좋은 방법은 데이터를 플롯으로 그리는 것입니다. 다시 Seaborn의 `catplot` 함수를 사용해 `Item Size`,  `Variety` 및 `Color` 간의 관계를 범주형 플롯으로 시각화하겠습니다. 데이터를 더 잘 그리기 위해 인코딩된 `Item Size` 열과 인코딩되지 않은 `Variety` 열을 사용하겠습니다.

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
![시각화된 데이터의 catplot](../../../../translated_images/ko/pumpkins_catplot_2.87a354447880b388.webp)

### 스웜 플롯 사용하기

Color는 이진 범주이고 (흰색 또는 흰색 아님)이므로 시각화에는 [특별한 방법이](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) 필요합니다. 이 범주와 다른 변수 간의 관계를 시각화하는 방법은 여러 가지가 있습니다. 

Seaborn 플롯을 사용하면 변수를 나란히 시각화할 수 있습니다.

1. 값의 분포를 보여주는 '스웜' 플롯을 그려 보세요.

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![시각화된 데이터의 스웜](../../../../translated_images/ko/swarm_2.efeacfca536c2b57.webp)

<strong>주의</strong>: seaborn이 스웜 플롯에 많은 데이터 포인트를 표현하지 못하므로 위 코드에서 경고가 발생할 수 있습니다. 가능한 해결 방법은 'size' 매개변수를 사용해 마커 크기를 줄이는 것입니다. 다만 이 경우 플롯의 가독성이 낮아진다는 점에 유의하세요.


> **🧮 수학 알아보기**
>
> 로지스틱 회귀는 [시그모이드 함수](https://wikipedia.org/wiki/Sigmoid_function)를 사용하는 '최대 가능도' 개념에 기반합니다. 그래프에서 '시그모이드 함수'는 'S'자 모양입니다. 이 함수는 값을 입력받아 0과 1 사이의 값으로 대응시킵니다. 이 곡선은 '로지스틱 곡선'이라고도 합니다. 공식은 다음과 같습니다.
>
> ![로지스틱 함수](../../../../translated_images/ko/sigmoid.8b7ba9d095c789cf.webp)
>
> 시그모이드 함수의 중간점은 x가 0인 지점이고, L은 곡선의 최댓값이며, k는 곡선의 가파른 정도입니다. 함수의 결과가 0.5보다 크면 해당 레이블은 이진 선택지 중 '1' 클래스로 지정됩니다. 그렇지 않으면 '0'으로 분류됩니다.

## 모델 구축하기

이진 분류를 위한 모델을 Scikit-learn으로 구축하는 일은 놀라울 정도로 간단합니다.

[![초보자를 위한 머신러닝 - 데이터 분류를 위한 로지스틱 회귀](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 위 이미지를 클릭하면 선형 회귀 모델 구축에 대한 짧은 개요 동영상을 볼 수 있습니다

1. 분류 모델에 사용할 변수를 선택하고 다음을 호출해 학습 및 테스트 세트를 분할합니다 `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. 이제 다음을 호출해 모델을 학습시킬 수 있습니다 `fit()` 학습 데이터와 함께 실행하고 결과를 출력합니다.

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

    모델의 성적표를 살펴보세요. 데이터가 약 1,000행뿐인 점을 고려하면 나쁘지 않습니다.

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

## 혼동 행렬로 더 잘 이해하기

성적표 보고서를 확인할 수도 있지만 [항목을](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) 위 항목을 출력해 확인할 수도 있지만, [혼동 행렬을](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) 사용하면 모델의 성능을 더 쉽게 이해할 수 있습니다.

> 🎓 '[혼동 행렬](https://wikipedia.org/wiki/Confusion_matrix)' (' 또는 '오류 행렬') 은 모델의 참양성, 거짓양성, 참음성, 거짓음성을 나타내는 표로, 예측의 정확도를 가늠하게 해 줍니다.

1. 혼동 행렬을 사용하려면 다음을 호출합니다 `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    모델의 혼동 행렬을 살펴보세요.

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

Scikit-learn의 혼동 행렬에서 행은 (축 0) 실제 레이블을 나타내고, 열은 (축 1) 예측 레이블을 나타냅니다.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  참음성   |  거짓양성   |
|   1   |  거짓음성   |  참양성   |

여기서 어떤 일이 일어나고 있을까요? 모델이 호박을 '흰색'과 '흰색 아님'이라는 두 이진 범주 중 하나로 분류한다고 해 봅시다.

- 모델이 호박을 흰색이 아니라고 예측하고 실제로도 '흰색 아님' 범주에 속하면 이를 참음성이라고 하며, 왼쪽 위 숫자로 표시됩니다.
- 모델이 호박을 흰색이라고 예측했지만 실제로는 '흰색 아님' 범주에 속하면 이를 거짓음성이라고 하며, 왼쪽 아래 숫자로 표시됩니다. 
- 모델이 호박을 흰색이 아니라고 예측했지만 실제로는 '흰색' 범주에 속하면 이를 거짓양성이라고 하며, 오른쪽 위 숫자로 표시됩니다. 
- 모델이 호박을 흰색이라고 예측하고 실제로도 '흰색' 범주에 속하면 이를 참양성이라고 하며, 오른쪽 아래 숫자로 표시됩니다.

짐작했겠지만 참양성과 참음성은 많고 거짓양성과 거짓음성은 적은 편이 바람직합니다. 이는 모델의 성능이 더 좋다는 뜻입니다.

혼동 행렬은 정밀도 및 재현율과 어떤 관계가 있을까요? 위에서 출력한 분류 보고서에 정밀도가 (0.85) 그리고 재현율이 (0.67).

정밀도 = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

재현율 = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ Q: 혼동 행렬에 따르면 모델의 성능은 어땠나요? A: 나쁘지 않았습니다. 진음성이 꽤 많지만, 거짓음성도 몇 개 있습니다. 

혼동 행렬의 TP 대응 관계를 통해 앞서 살펴본 용어를 다시 확인해 보겠습니다./TN과 FP/FN:

🎓 정밀도: TP/(TP + FP) 검색된 인스턴스 중 관련 인스턴스의 비율 (예: 올바르게 분류된 레이블의 비율)

🎓 재현율: TP/(TP + FN) 올바르게 분류되었는지 여부와 관계없이 검색된 관련 인스턴스의 비율

🎓 f1-score: (2 * precision * recall)/(precision + recall) 정밀도와 재현율의 가중 평균으로, 최댓값은 1이고 최솟값은 0입니다.

🎓 지원도: 검색된 각 레이블의 발생 횟수

🎓 정확도: (TP + TN)/(TP + TN + FP + FN) 샘플에서 정확하게 예측된 레이블의 비율입니다.

🎓 매크로 평균: 레이블 불균형을 고려하지 않고 각 레이블의 지표를 동일한 가중치로 평균한 값입니다.

🎓 가중 평균: 각 레이블의 지표를 평균한 값으로, 지원도를 가중치로 사용해 레이블 불균형을 고려합니다 (각 레이블의 실제 인스턴스 수).

✅ 모델이 거짓음성 수를 줄이도록 하려면 어떤 지표를 살펴봐야 할까요?

## 이 모델의 ROC 곡선 시각화하기

[![초보자를 위한 ML - ROC 곡선으로 로지스틱 회귀 성능 분석하기](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 ROC 곡선에 대한 짧은 동영상을 보려면 위 이미지를 클릭하세요

이른바 'ROC' 곡선을 확인할 수 있도록 시각화를 하나 더 해 보겠습니다:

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

Matplotlib을 사용해 모델의 [수신자 조작 특성](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) 또는 ROC를 그려 보세요. ROC 곡선은 분류기의 출력을 진양성 및 거짓양성 측면에서 파악하는 데 자주 사용됩니다. “ROC 곡선은 일반적으로 Y축에 진양성률을, X축에 거짓양성률을 표시합니다.” 따라서 곡선의 가파른 정도와 중간선과 곡선 사이의 공간이 중요합니다. 곡선이 빠르게 위로 올라가 중간선을 넘어야 합니다. 이 경우 처음에는 거짓양성이 있지만, 이후 선이 제대로 위로 올라가 중간선을 넘어갑니다:

![ROC](../../../../translated_images/ko/ROC_2.777f20cdfc4988ca.webp)

마지막으로 Scikit-learn의 [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) 를 사용해 실제 '곡선 아래 면적'을 계산해 보세요 (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
결과는 `0.9749908725812341`입니다. AUC의 범위는 0에서 1까지이므로 점수가 높을수록 좋습니다. 예측이 100% 정확한 모델의 AUC는 1입니다. 이 경우 모델은 _꽤 우수합니다_. 

분류에 관한 다음 강의에서는 모델 점수를 높이기 위해 반복적으로 개선하는 방법을 배우게 됩니다. 하지만 우선 축하합니다! 회귀 강의를 모두 완료했습니다!

---
## 🚀 도전 과제

로지스틱 회귀와 관련해 더 살펴볼 내용이 많습니다! 하지만 가장 좋은 학습 방법은 직접 실험해 보는 것입니다. 이런 유형의 분석에 적합한 데이터 세트를 찾아 모델을 만들어 보세요. 무엇을 알게 되었나요? 팁: 흥미로운 데이터 세트를 찾으려면 [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) 을 살펴보세요.

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## 복습 및 자기 학습

첫 몇 페이지를 읽어 보세요: [스탠퍼드의 이 논문](https://web.stanford.edu/~jurafsky/slp3/5.pdf) 에는 로지스틱 회귀의 실제 활용 사례가 나와 있습니다. 지금까지 배운 회귀 유형 중 어느 하나가 더 적합한 작업을 생각해 보세요. 어떤 유형이 가장 적합할까요?

## 과제 

[회귀 다시 시도하기](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->