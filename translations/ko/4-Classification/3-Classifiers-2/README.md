# 요리 분류기 2

두 번째 분류 강의에서는 숫자 데이터를 분류하는 더 많은 방법을 살펴봅니다. 또한 여러 분류기 중 하나를 선택할 때 어떤 결과가 따르는지도 알아봅니다.

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### 필수 사전 지식

이전 강의를 완료했으며 다음 위치에 정리된 데이터 세트가 있다고 가정합니다: `data` 폴더에 있는 _cleaned_cuisines.csv_ 이 4강 과정 폴더의 루트에 있습니다.

### 준비

다음 파일을 불러왔습니다: _notebook.ipynb_ 파일에는 정리된 데이터 세트가 있으며, 모델 구축 과정에 사용할 수 있도록 X와 y 데이터프레임으로 나누었습니다.

## 분류 지도

이전에는 Microsoft의 치트 시트를 사용해 데이터를 분류할 때 선택할 수 있는 여러 옵션을 알아보았습니다. Scikit-learn에도 비슷하지만 더 세분화된 치트 시트가 있어, 사용할 추정기를 좁히는 데 도움이 됩니다. (분류기를 가리키는 또 다른 용어):

![Scikit-learn의 ML 지도](../../../../translated_images/ko/map.e963a6a51349425a.webp)
> 팁: [이 지도를 온라인으로 방문해](https://scikit-learn.org/stable/tutorial/machine_learning_map/) 경로를 따라 클릭하며 문서를 읽어 보세요.

### 계획

데이터를 명확히 파악하고 나면 이 지도가 매우 유용합니다. 경로를 따라가며 결정을 내릴 수 있습니다:

- 데이터가 >50개 있습니다
- 범주를 예측하려고 합니다
- 레이블이 지정된 데이터가 있습니다
- 샘플이 100K개 미만입니다
- ✨ Linear SVC를 선택할 수 있습니다
- 잘 작동하지 않는다면, 숫자 데이터가 있으므로
    - ✨ KNeighbors 분류기를 시도해 볼 수 있습니다 
      - 그래도 잘 작동하지 않으면 ✨ SVC와 ✨ 앙상블 분류기를 시도해 보세요

따라가기에 매우 유용한 경로입니다.

## 연습 - 데이터 분할

이 경로를 따라 먼저 사용할 라이브러리를 가져옵니다.

1. 필요한 라이브러리를 가져오세요:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. 훈련 데이터와 테스트 데이터를 분할하세요:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

테스트 세트는 리샘플링하지 않아 원래 레시피만 자연적인 클래스 분포 그대로 포함하도록 하세요. 평가 데이터가 학습에 새어 들어가는 것을 방지하려면 SMOTE는 분할 후 훈련 데이터에만 적용해야 합니다. 아래 결과는 예시이며, 라이브러리 버전과 분류기의 무작위성에 따라 점수가 달라질 수 있습니다.

## Linear SVC 분류기

서포트 벡터 군집화 (SVC) 는 ML 기법인 서포트 벡터 머신 계열에 속합니다 (아래에서 자세히 알아보세요). 이 방법에서는 레이블을 군집화하는 방식을 결정하는 '커널'을 선택할 수 있습니다. 'C' 매개변수는 매개변수의 영향력을 조절하는 '정규화'를 의미합니다. 커널은 다음 중 하나일 수 있습니다: [여러 가지](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); 여기서는 선형 SVC를 활용하기 위해 'linear'로 설정합니다. Probability의 기본값은 'false'이지만, 여기서는 확률 추정치를 얻기 위해 'true'로 설정합니다. 확률을 얻기 위해 데이터를 섞도록 random state는 '0'으로 설정합니다.

### 연습 - 선형 SVC 적용

분류기 배열을 만드는 것으로 시작하세요. 테스트를 진행하면서 이 배열에 항목을 차례로 추가합니다. 

1. Linear SVC로 시작하세요:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Linear SVC를 사용해 모델을 훈련하고 보고서를 출력하세요:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    결과가 꽤 좋습니다:

    ```output
    Accuracy (test) for Linear SVC: 74.0%
                  precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

## K-Neighbors 분류기

K-Neighbors는 지도 학습과 비지도 학습 모두에 사용할 수 있는 ML 방법인 "neighbors" 계열에 속합니다. 이 방법에서는 미리 정해진 수의 점을 만들고, 그 점 주변에 데이터를 모아 일반화된 레이블을 예측할 수 있도록 합니다.

### 연습 - K-Neighbors 분류기 적용

이전 분류기는 성능이 좋았고 데이터에도 잘 맞았지만, 정확도를 더 높일 수 있을지도 모릅니다. K-Neighbors 분류기를 시도해 보세요.

1. 분류기 배열에 한 줄을 추가하세요 (Linear SVC 항목 뒤에 쉼표를 추가하세요):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    결과가 조금 더 나빠졌습니다:

    ```output
    Accuracy (test) for KNN classifier: 66.0%
                  precision    recall  f1-score   support
    
         chinese       0.57      0.69      0.63       133
          indian       0.86      0.82      0.84       179
        japanese       0.41      0.73      0.53        96
          korean       0.86      0.53      0.66       240
            thai       0.56      0.56      0.56        87
    
        accuracy                           0.66       735
       macro avg       0.65      0.67      0.64       735
    weighted avg       0.72      0.66      0.67       735
    ```

    ✅ 다음에 대해 알아보기 [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## 서포트 벡터 분류기

서포트 벡터 분류기는 다음 계열에 속합니다: [서포트 벡터 머신](https://wikipedia.org/wiki/Support-vector_machine) 분류와 회귀 작업에 사용되는 ML 방법 계열입니다. SVM은 "두 범주 사이의 거리를 최대화하도록 훈련 예제를 공간상의 점으로 매핑"합니다. 이후 데이터도 이 공간에 매핑되므로 범주를 예측할 수 있습니다.

### 연습 - 서포트 벡터 분류기 적용

서포트 벡터 분류기를 사용해 정확도를 조금 더 높여 보겠습니다.

1. K-Neighbors 항목 뒤에 쉼표를 추가한 다음, 이 줄을 추가하세요:

    ```python
    'SVC': SVC(),
    ```

    결과가 꽤 좋습니다!

    ```output
    Accuracy (test) for SVC: 77.4%
                  precision    recall  f1-score   support
    
         chinese       0.68      0.71      0.69       133
          indian       0.91      0.93      0.92       179
        japanese       0.61      0.70      0.65        96
          korean       0.85      0.75      0.80       240
            thai       0.67      0.69      0.68        87
    
        accuracy                           0.77       735
       macro avg       0.74      0.76      0.75       735
    weighted avg       0.78      0.77      0.78       735
    ```

    ✅ 다음에 대해 알아보기 [서포트 벡터](https://scikit-learn.org/stable/modules/svm.html#svm)

## 앙상블 분류기

이전 테스트 결과가 꽤 좋았지만, 마지막까지 경로를 따라가 보겠습니다. '앙상블 분류기' 중에서도 특히 Random Forest와 AdaBoost를 시도해 보겠습니다:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

결과를 통해 동일한 원본 테스트 레시피에 대한 Random Forest와 AdaBoost의 성능을 비교할 수 있습니다:

```output
Accuracy (test) for RFST: 77.3%
              precision    recall  f1-score   support

     chinese       0.69      0.65      0.67       133
      indian       0.91      0.93      0.92       179
    japanese       0.61      0.68      0.64        96
      korean       0.81      0.79      0.80       240
        thai       0.70      0.70      0.70        87

    accuracy                           0.77       735
   macro avg       0.74      0.75      0.75       735
weighted avg       0.77      0.77      0.77       735

Accuracy (test) for ADA: 70.7%
              precision    recall  f1-score   support

     chinese       0.61      0.42      0.50       133
      indian       0.92      0.88      0.90       179
    japanese       0.52      0.60      0.56        96
      korean       0.73      0.79      0.76       240
        thai       0.59      0.68      0.63        87

    accuracy                           0.71       735
   macro avg       0.67      0.67      0.67       735
weighted avg       0.71      0.71      0.70       735
```

✅ 다음에 대해 알아보기 [앙상블 분류기](https://scikit-learn.org/stable/modules/ensemble.html)

이 머신 러닝 방법은 "여러 기본 추정기의 예측을 결합"하여 모델의 품질을 높입니다. 예제에서는 Random Trees와 AdaBoost를 사용했습니다. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest)는 과적합을 방지하기 위해 무작위성을 더한 '결정 트리'의 '숲'을 구성하는 평균화 방법입니다. n_estimators 매개변수는 트리의 수로 설정됩니다.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) 는 데이터 세트에 분류기를 적용한 다음, 동일한 데이터 세트에 해당 분류기의 복사본을 적용합니다. 오분류된 항목의 가중치에 초점을 맞추고 다음 분류기의 적합도를 조정해 오류를 바로잡습니다.

---

## 🚀도전 과제

각 기법에는 조정할 수 있는 매개변수가 매우 많습니다. 각 기법의 기본 매개변수를 조사하고, 이 매개변수들을 조정하면 모델의 품질이 어떻게 달라질지 생각해 보세요.

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## 복습 및 자기 학습

이 강의에는 전문 용어가 많이 나오므로 잠시 시간을 내어 다음을 복습하세요: [이 목록](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) 유용한 용어!

## 과제 

[매개변수 조정](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->