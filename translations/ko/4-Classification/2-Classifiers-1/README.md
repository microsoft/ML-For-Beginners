# 요리 분류기 1

이번 강의에서는 지난 강의에서 저장한, 요리에 관한 정제된 불균형 데이터로 가득한 데이터 세트를 사용합니다.

이 데이터 세트를 다양한 분류기와 함께 사용하여 _재료 목록을 바탕으로 특정 국가의 요리를 예측합니다_. 이 과정에서 분류 작업에 알고리즘을 활용하는 몇 가지 방법도 알아봅니다.

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# 준비

완료했다고 가정하고 [레슨 1](../1-Introduction/README.md), 루트 폴더에 정제된 _정제된_cuisines.csv_ 파일이 있는지 확인하세요 `/data` 이 네 개 강의의 폴더에 있어야 합니다.

## 실습 - 국가별 요리 예측

1. 이 강의의 _notebook.ipynb_ 폴더에서 해당 파일과 Pandas 라이브러리를 가져옵니다:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    데이터는 다음과 같습니다:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. 이제 라이브러리를 몇 개 더 가져옵니다:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. 학습을 위해 X와 y 좌표를 두 개의 데이터프레임으로 나눕니다. `cuisine` 레이블 데이터프레임으로 사용할 수 있습니다:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    다음과 같은 형태입니다:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. 해당 `Unnamed: 0` 열과 `cuisine` 열을 삭제하고, 이름을 `drop()`으로 지정합니다. 나머지 데이터는 학습 가능한 특성으로 저장합니다:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    특성은 다음과 같습니다:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

이제 모델을 학습할 준비가 되었습니다!

## 분류기 선택

데이터가 정제되어 학습할 준비가 되었으니, 어떤 알고리즘을 사용할지 결정해야 합니다. 

Scikit-learn에서는 분류를 지도 학습으로 분류하며, 이 범주에는 분류를 수행하는 여러 방법이 있습니다. [다양한 선택지는](https://scikit-learn.org/stable/supervised_learning.html) 처음 보면 상당히 복잡해 보입니다. 다음 방법은 모두 분류 기법을 포함합니다:

- 선형 모델
- 서포트 벡터 머신
- 확률적 경사 하강법
- 최근접 이웃
- 가우시안 프로세스
- 의사결정 트리
- 앙상블 방법 (투표 분류기)
- 다중 클래스 및 다중 출력 알고리즘 (다중 클래스 및 다중 레이블 분류, 다중 클래스-다중 출력 분류)

> 다음도 사용할 수 있습니다 [데이터를 분류하는 신경망](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), 하지만 이는 이 강의의 범위를 벗어납니다.

### 어떤 분류기를 선택할까요?

그렇다면 어떤 분류기를 선택해야 할까요? 여러 분류기를 실행해 보고 좋은 결과를 찾는 것도 좋은 시험 방법입니다. Scikit-learn은 생성한 데이터 세트에서 KNeighbors, SVC 두 가지 방식, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB, QuadraticDiscrinationAnalysis를 비교하고 결과를 시각화한 [분류기 나란히 비교](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) 기능을 제공합니다: 

![분류기 비교](../../../../translated_images/ko/comparison.edfab56193a85e7f.webp)
> Scikit-learn 문서에서 생성된 그래프

> AutoML은 클라우드에서 이러한 비교를 실행하여 이 문제를 간편하게 해결하므로, 데이터에 가장 적합한 알고리즘을 선택할 수 있습니다. 여기서 [확인해 보세요](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### 더 나은 접근법

그러나 무작정 추측하는 것보다 더 나은 방법은 다운로드할 수 있는 다음 자료의 지침을 따르는 것입니다: [ML 참고 치트 시트](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). 여기에서 다중 클래스 문제에 사용할 수 있는 방법을 확인할 수 있습니다:

![다중 클래스 문제용 치트 시트](../../../../translated_images/ko/cheatsheet.07a475ea444d2223.webp)
> 다중 클래스 분류 옵션을 설명하는 Microsoft 알고리즘 치트 시트의 일부

✅ 이 치트 시트를 다운로드하고, 인쇄해서 벽에 붙여 두세요!

### 추론

주어진 제약 조건을 바탕으로 여러 접근 방식을 추론해 봅시다:

- **신경망은 너무 부담이 큽니다**. 데이터 세트가 정제되었지만 규모가 작고, 노트북을 통해 로컬에서 학습을 실행하므로 이 작업에는 신경망이 지나치게 무겁습니다.
- **이진 분류기에는 다중 클래스 전략이 필요합니다**. 원-대-나머지 방식을 사용하면 각 요리를 나머지 모든 요리와 구분하는 이진 분류기를 학습할 수 있습니다.
- **의사결정 트리나 로지스틱 회귀를 사용할 수 있습니다**. 의사결정 트리를 사용하거나 다중 클래스 데이터에 로지스틱 회귀를 사용할 수 있습니다. 
- **다중 클래스 부스티드 의사결정 트리는 다른 문제를 해결합니다**. 다중 클래스 부스티드 의사결정 트리는 순위 산출을 위해 설계된 작업과 같은 비모수 작업에 가장 적합하므로, 이 경우에는 유용하지 않습니다.

### Scikit-learn 사용하기 

데이터 분석에는 Scikit-learn을 사용합니다. 다만 Scikit-learn에서 로지스틱 회귀를 사용하는 방법은 다양합니다. 다음을 살펴보세요 [전달할 매개변수](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

다중 클래스 전략과 다음 매개변수를 선택해야 합니다 `solver` Scikit-learn에 로지스틱 회귀를 수행하도록 요청할 때 사용합니다. 솔버는 모델을 적합하는 데 사용할 알고리즘을 결정합니다. 이 `multi_class` 매개변수는 Scikit-learn 1.5에서 더 이상 사용되지 않게 되었고 이후 제거되었으므로, 다음을 사용합니다 `OneVsRestClassifier` 원-대-나머지 전략을 명시적으로 선택합니다.

문서에 따르면 다중 클래스의 경우 학습 알고리즘은 다음과 같습니다:

- **원-대-나머지 (OvR) 방식을 사용합니다** 다음 경우에 `LogisticRegression` 가 래퍼로 감싸지면 [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). 이렇게 하면 클래스마다 하나의 이진 분류기를 학습하므로, 이진 분류만 지원하는 `liblinear` 솔버를 사용할 수 있습니다.
- **다항 교차 엔트로피 손실을 사용합니다** 다음 경우에 `LogisticRegression` 다중 클래스 분류를 지원하는 솔버와 함께 직접 사용하는 경우입니다. 예를 들면 `lbfgs`, `sag`, `saga`또는 `newton-cg`.

> 🎓 여기서 '방식'은 'ovr' (원-대-나머지) 또는 'multinomial'일 수 있습니다. 로지스틱 회귀는 실제로 이진 분류를 지원하도록 설계되었으므로, 이 방식을 통해 다중 클래스 분류 작업도 더 잘 처리할 수 있습니다. [출처](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 '솔버'는 "최적화 문제에서 사용할 알고리즘"으로 정의됩니다. [출처](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn은 다음 표를 통해 데이터 구조의 종류에 따라 솔버가 서로 다른 문제를 처리하는 방식을 설명합니다:

![솔버](../../../../translated_images/ko/solvers.5fc648618529e627.webp)

## 실습 - 데이터 분할

이전 강의에서 로지스틱 회귀를 최근에 배웠으므로, 첫 번째 학습 시도에서는 로지스틱 회귀에 집중할 수 있습니다.
다음을 호출하여 데이터를 학습 그룹과 테스트 그룹으로 나눕니다 `train_test_split()`, 클래스 비율을 유지하려면 다음을 사용합니다 `stratify`. 그런 다음 SMOTE를 학습 데이터에만 적용합니다:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

테스트 세트는 다시 샘플링하지 마세요. 테스트 세트에는 자연적인 클래스 분포를 따르는 원본 레시피만 포함되어야 합니다. 분할 전에 SMOTE를 적용하면 학습 세트와 테스트 세트 사이에 정보가 누출되어 평가 점수가 부풀려질 수 있습니다.

## 실습 - 로지스틱 회귀 적용

다중 클래스 문제를 사용하므로 어떤 _방식_ 과 어떤 _솔버_ 를 설정할지 선택해야 합니다. LogisticRegression을 OneVsRestClassifier로 감싸고 **liblinear** 솔버를 사용하여 학습합니다.

1. 솔버를 다음으로 설정한 원-대-나머지 로지스틱 회귀를 만듭니다 `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ 다음과 같이 다른 솔버를 사용해 보세요 `lbfgs`, 기본값으로 설정되는 경우가 많습니다.

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. 데이터의 한 행을 테스트해 이 모델이 작동하는 모습을 확인할 수 있습니다 (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    결과가 출력됩니다:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ 다른 행 번호를 시도하고 결과를 확인해 보세요

1. 더 자세히 살펴보려면 이 예측의 정확도를 확인할 수 있습니다:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    결과가 출력됩니다. 한국 요리가 가장 가능성이 높은 추측이며, 확률도 높습니다:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. 회귀 단원에서 했던 것처럼 분류 보고서를 출력해 더 자세히 살펴보세요:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | 정밀도 | 재현율 | F1 점수 | 표본 수 |
    | ------------ | --------- | ------ | -------- | ------- |
    | 중국 요리      | 0.72      | 0.71   | 0.72     | 133     |
    | 인도 요리       | 0.92      | 0.95   | 0.94     | 179     |
    | 일본 요리     | 0.62      | 0.68   | 0.65     | 96      |
    | 한국 요리       | 0.85      | 0.77   | 0.81     | 240     |
    | 태국 요리         | 0.70      | 0.77   | 0.73     | 87      |
    | 정확도     |           |        | 0.79     | 735     |
    | 매크로 평균    | 0.76      | 0.78   | 0.77     | 735     |
    | 가중 평균 | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 도전 과제

이번 단원에서는 정제한 데이터를 사용해 여러 재료를 바탕으로 국가별 요리를 예측할 수 있는 머신러닝 모델을 만들었습니다. Scikit-learn에서 데이터를 분류하는 데 제공하는 다양한 옵션을 읽어보세요. 'solver' 개념을 더 깊이 살펴보고 내부에서 어떤 일이 일어나는지 알아보세요.

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## 복습 및 자기 주도 학습

로지스틱 회귀의 수학적 원리를 조금 더 알아보세요 [이 강의](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## 과제 

[솔버 알아보기](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->