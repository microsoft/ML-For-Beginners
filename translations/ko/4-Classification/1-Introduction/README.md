# 분류 소개

이 네 개의 강의에서는 고전적인 머신러닝의 핵심 주제인 _분류_. 를 살펴봅니다. 아시아와 인도의 멋진 음식 데이터 세트를 사용해 다양한 분류 알고리즘을 적용하는 방법을 알아보겠습니다. 배고플 준비하세요!

![한 꼬집만!](../../../../translated_images/ko/pinch.1b035ec9ba7e0d40.webp)

> 이 강의에서 범아시아 음식 문화를 기념해 보세요! 이미지 출처: [Jen Looper](https://twitter.com/jenlooper)

분류는 [지도 학습](https://wikipedia.org/wiki/Supervised_learning) 의 한 형태로, 회귀 기법과 많은 공통점이 있습니다. 머신러닝이 데이터 세트를 사용해 사물의 값이나 이름을 예측하는 것이라면, 분류는 일반적으로 두 가지 범주로 나뉩니다. _이진 분류_ 와 _다중 클래스 분류_.

[![분류 소개](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 위 이미지를 클릭해 동영상을 시청하세요. MIT의 John Guttag가 분류를 소개합니다

기억하세요:

- **선형 회귀는** 변수 간의 관계를 예측하고 새로운 데이터 포인트가 해당 선을 기준으로 어디에 놓일지 정확히 예측하는 데 도움이 되었습니다. 예를 들어 _9월과 12월의 호박 가격이 얼마일지_, 예측할 수 있었습니다.
- **로지스틱 회귀는** “이진 범주”를 알아내는 데 도움이 되었습니다. 이 가격대에서 _이 호박은 주황색인가요, 아니면 주황색이 아닌가요_?

분류는 데이터 포인트의 레이블이나 클래스를 결정하는 다양한 방법을 찾기 위해 여러 알고리즘을 사용합니다. 이 음식 데이터로 작업하며, 재료 그룹을 관찰해 그 음식이 어느 요리 문화에서 유래했는지 알아낼 수 있는지 살펴보겠습니다.

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [이 강의는 R로 제공됩니다!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### 소개

분류는 머신러닝 연구자와 데이터 과학자의 핵심 활동 중 하나입니다. 기본적인 이진 값 분류부터 (“이 이메일은 스팸인가요, 아닌가요?”)컴퓨터 비전을 이용한 복잡한 이미지 분류 및 분할에 이르기까지, 데이터를 클래스로 분류하고 질문을 던질 수 있으면 언제나 유용합니다.

좀 더 과학적으로 표현하자면, 분류 방법은 입력 변수와 출력 변수 간의 관계를 매핑할 수 있는 예측 모델을 만듭니다.

![이진 분류와 다중 클래스 분류](../../../../translated_images/ko/binary-multiclass.b56d0c86c81105a6.webp)

> 분류 알고리즘이 처리할 이진 분류 문제와 다중 클래스 분류 문제. 인포그래픽 제작: [Jen Looper](https://twitter.com/jenlooper)

데이터를 정리하고 시각화한 뒤 ML 작업에 맞게 준비하기 전에, 머신러닝을 활용해 데이터를 분류하는 여러 방법을 조금 알아보겠습니다.

에서 파생된 [통계](https://wikipedia.org/wiki/Statistical_classification)고전적인 머신러닝을 이용한 분류에서는 다음과 같은 특징을 사용합니다. `smoker`, `weight`및 `age` 을 사용해 _X 질병에 걸릴 가능성_. 앞서 수행한 회귀 연습과 비슷한 지도 학습 기법으로, 데이터에는 레이블이 지정되어 있으며 ML 알고리즘은 해당 레이블을 사용해 클래스를 분류하고 예측합니다. (또는 ‘특징’) 을 데이터 세트에서 추출해 그룹이나 결과에 할당합니다.

✅ 잠시 음식 데이터 세트를 떠올려 보세요. 다중 클래스 모델로 무엇을 알아낼 수 있을까요? 이진 모델로는 무엇을 알아낼 수 있을까요? 어떤 음식에 호로파가 들어갈 가능성이 있는지 알아내고 싶다면 어떨까요? 팔각, 아티초크, 콜리플라워, 서양고추냉이가 가득 든 장바구니를 받았을 때 전형적인 인도 요리를 만들 수 있는지 알아보고 싶다면 어떨까요?

[![정체불명의 기묘한 바구니](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 위 이미지를 클릭해 동영상을 시청하세요. 프로그램 ‘Chopped’의 핵심은 ‘미스터리 바구니’입니다. 셰프들은 무작위로 선택된 재료로 요리를 만들어야 합니다. 분명 ML 모델이 도움이 되었을 것입니다!

## 안녕, ‘분류기’

이 음식 데이터 세트에 대해 우리가 던지고 싶은 질문은 실제로 **다중 클래스 질문입니다**, 다룰 수 있는 국가별 요리 문화가 여러 가지이기 때문입니다. 여러 재료가 주어졌을 때 데이터는 이 여러 클래스 중 어디에 속할까요?

Scikit-learn은 해결하려는 문제의 종류에 따라 데이터를 분류하는 데 사용할 수 있는 여러 알고리즘을 제공합니다. 다음 두 강의에서는 그중 몇 가지 알고리즘을 알아보겠습니다.

## 연습 - 데이터 정리 및 균형 조정

이 프로젝트를 시작하기 전에 먼저 해야 할 일은 데이터를 정리하고 살펴보며 데이터의 **균형을 조정하는** 것입니다. 이 폴더의 루트에 있는 빈 _notebook.ipynb_ 파일부터 시작하세요.

먼저 설치할 것은 [imblearn](https://imbalanced-learn.org/stable/)입니다. 데이터 균형을 더 잘 조정할 수 있게 해주는 Scikit-learn 패키지입니다 (이 작업에 대해서는 잠시 후 더 알아보겠습니다).

1. 설치하려면 `imblearn`다음과 같이 실행합니다 `pip install`예를 들면 다음과 같습니다:

    ```python
    pip install imblearn
    ```

1. 데이터를 가져오고 시각화하는 데 필요한 패키지를 가져오고, 다음도 가져옵니다 `SMOTE` 에서 `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    이제 다음 단계에서 데이터를 가져와 읽을 준비가 되었습니다.

1. 다음 작업은 데이터를 가져오는 것입니다:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   를 사용하면 `read_csv()` csv 파일의 내용을 읽어 _cusines.csv_ 변수에 저장합니다 `df`.

1. 데이터의 형태를 확인하세요:

    ```python
    df.head()
    ```

   처음 다섯 행은 다음과 같습니다:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. 다음을 호출해 이 데이터에 대한 정보를 가져오세요 `info()`:

    ```python
    df.info()
    ```

    출력은 다음과 비슷합니다:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## 연습 - 음식 문화 알아보기

이제부터 작업이 더 흥미로워집니다. 음식 문화별 데이터 분포를 살펴보겠습니다 

1. 다음을 호출해 데이터를 막대 그래프로 그려 보세요 `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![음식 문화별 데이터 분포](../../../../translated_images/ko/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. 음식 문화별 데이터가 얼마나 있는지 알아보고 출력하세요:

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    출력은 다음과 같습니다:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## 재료 알아보기

이제 데이터를 더 깊이 살펴보고 각 음식 문화의 대표적인 재료를 알아볼 수 있습니다. 음식 문화 간 혼동을 일으키는 반복 데이터를 정리해야 하므로, 이 문제를 살펴보겠습니다.

1. 함수를 만들어 `create_ingredient()` Python에서 재료 데이터프레임을 생성하세요. 이 함수는 도움이 되지 않는 열을 삭제하고 재료를 개수별로 정렬하는 작업부터 시작합니다:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   이제 이 함수를 사용해 음식 문화별로 가장 많이 사용되는 재료 10가지를 알아볼 수 있습니다.

1. 다음을 호출한 다음 `create_ingredient()` 다음을 호출해 그래프로 그리세요 `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![태국 요리](../../../../translated_images/ko/thai.0269dbab2e78bd38.webp)

1. 일본 요리 데이터에도 같은 작업을 하세요:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![일본 요리](../../../../translated_images/ko/japanese.30260486f2a05c46.webp)

1. 이제 중국 요리 재료를 살펴보세요:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![중국 요리](../../../../translated_images/ko/chinese.e62cafa5309f111a.webp)

1. 인도 요리 재료를 그래프로 그리세요:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![인도 요리](../../../../translated_images/ko/indian.2c4292002af1a1f9.webp)

1. 마지막으로 한국 요리 재료를 그래프로 그리세요:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![한국 요리](../../../../translated_images/ko/korean.4a4f0274f3d9805a.webp)

1. 마지막으로, 서로 다른 음식 문화 간 혼동을 일으키는 가장 흔한 재료를 다음을 호출해 삭제하세요 `drop()`: 

   누구나 쌀, 마늘, 생강을 좋아하죠!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## 데이터 세트 균형 조정

이제 데이터를 정리했으니 다음을 사용해 [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) — “Synthetic Minority Over-sampling Technique”(합성 소수 클래스 오버샘플링 기법) — 데이터 균형을 조정하세요.

이는 시연용일 뿐입니다. 여기서는 정리된 원본 데이터만 저장하고 합성 샘플은 저장하지 않습니다. 다음 강의에서는 먼저 데이터를 분할한 다음 SMOTE를 학습 세트에만 적용합니다. 분할 전에 리샘플링하면 학습 샘플과 테스트 샘플 간에 정보가 누출되어 평가 점수가 부풀려질 수 있습니다. 테스트 세트에는 자연적인 클래스 분포를 유지하는 원본 샘플만 포함해야 합니다. 교차 검증에는 다음을 사용하세요: `imblearn` 파이프라인을 사용하면 SMOTE가 각 학습 폴드 내부에서만 실행됩니다.

1. 다음을 호출하세요 `fit_resample()`, 이 전략은 보간을 통해 새 샘플을 생성합니다.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    데이터 균형을 조정하면 분류 결과가 더 좋아집니다. 이진 분류를 생각해 보세요. 데이터 대부분이 한 클래스에 속한다면, ML 모델은 해당 클래스의 데이터가 더 많다는 이유만으로 그 클래스를 더 자주 예측하게 됩니다. 데이터 균형을 조정하면 치우친 데이터를 바로잡아 이런 불균형을 완화할 수 있습니다. 

1. 이제 재료별 레이블 수를 확인할 수 있습니다:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    출력은 다음과 같습니다:

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    데이터가 깔끔하게 정리되고 균형도 맞춰졌습니다. 아주 맛있겠네요! 

1. 마지막 단계는 원래 레이블과 정리된 특징을 결합하는 것입니다. 이후 강의에서 사용하도록 불균형 상태의 데이터를 보존하세요:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. 다음을 사용해 데이터를 한 번 더 살펴볼 수 있습니다 `cleaned_df.head()` 그리고 `cleaned_df.info()`도 사용해 보세요. 이후 강의에서 사용할 수 있도록 이 데이터의 사본을 저장하세요:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    이 새 CSV 파일은 이제 루트 데이터 폴더에서 찾을 수 있습니다.

---

## 🚀 도전 과제

이 교육 과정에는 흥미로운 데이터 세트가 여러 개 있습니다. `data` 폴더를 살펴보고 이진 분류 또는 다중 클래스 분류에 적합한 데이터 세트가 있는지 확인하세요. 이 데이터 세트에 어떤 질문을 던지겠습니까?

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## 복습 및 자기 주도 학습

SMOTE의 API를 살펴보세요. 어떤 사용 사례에 가장 적합할까요? 어떤 문제를 해결하나요?

## 과제 

[분류 방법 알아보기](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->