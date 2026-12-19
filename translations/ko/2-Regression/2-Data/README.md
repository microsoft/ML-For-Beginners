# Scikit-learn으로 회귀 모델 만들기: 데이터 준비 및 시각화

![데이터 시각화 인포그래픽](../../../../translated_images/ko/data-visualization.54e56dded7c1a804.webp)

인포그래픽 제작: [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [이 강의는 R로도 제공됩니다!!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## 소개

이제 Scikit-learn으로 머신러닝 모델을 구축하기 시작하는 데 필요한 도구를 갖추었으니, 데이터에 대해 질문을 던질 준비가 되었습니다. 데이터를 다루고 ML 솔루션을 적용할 때는 데이터셋의 잠재력을 제대로 끌어내기 위해 올바른 질문을 하는 방법을 이해하는 것이 매우 중요합니다.

이 강의에서는 다음 내용을 배웁니다.

- 모델 구축을 위해 데이터를 준비하는 방법
- 데이터 시각화에 Matplotlib을 사용하는 방법
- 더 풍부한 데이터 시각화에 Seaborn을 사용하는 방법

## 데이터에 올바른 질문 던지기

답을 얻고자 하는 질문에 따라 활용할 ML 알고리즘의 유형이 결정됩니다. 그리고 얻는 답의 품질은 데이터의 특성에 크게 좌우됩니다.

다음을 살펴보세요. [데이터](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) 는 이 강의에 제공된 것입니다. 이 .csv 파일은 VS Code에서 열 수 있습니다. 빠르게 훑어보기만 해도 빈칸과 문자열 및 숫자 데이터가 섞여 있음을 알 수 있습니다. 'Package'라는 이상한 열도 있는데, 데이터에 'sacks', 'bins' 등의 값이 섞여 있습니다. 실제로 데이터는 조금 엉망입니다.

[![초보자를 위한 ML - 데이터셋 분석 및 정리 방법](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 위 이미지를 클릭하면 이 강의에 사용할 데이터를 준비하는 과정을 다루는 짧은 동영상을 볼 수 있습니다.

실제로 ML 모델을 바로 만들 수 있도록 완벽하게 준비된 데이터셋을 받는 일은 흔치 않습니다. 이 강의에서는 표준 Python 라이브러리를 사용해 원시 데이터셋을 준비하는 방법을 배웁니다. 또한 데이터를 시각화하는 다양한 기법도 알아봅니다.

## 사례 연구: '호박 시장'

이 폴더의 최상위 폴더에는 .csv 파일이 있습니다. `data` 라는 파일로, [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) 여기에는 도시별로 분류된 호박 시장 데이터 1757행이 들어 있습니다. 이 원시 데이터는 [특용 작물 터미널 시장 표준 보고서](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) 에서 가져온 것으로, 미국 농무부가 배포한 자료입니다.

### 데이터 준비

이 데이터는 공개 도메인에 속합니다. USDA 웹사이트에서 도시별로 나뉜 여러 파일로 다운로드할 수 있습니다. 파일이 너무 많아지는 것을 피하기 위해 모든 도시의 데이터를 하나의 스프레드시트로 합쳤으므로, 이미 데이터를 조금 _정리해_ 두었습니다. 이제 데이터를 자세히 살펴보겠습니다.

### 호박 데이터 - 초기 결론

이 데이터에서 무엇이 눈에 띄나요? 문자열, 숫자, 빈칸, 그리고 의미를 파악해야 하는 이상한 값들이 섞여 있다는 점은 이미 확인했습니다.

회귀 기법을 사용해 이 데이터에서 어떤 질문을 할 수 있을까요? 예를 들어 "특정 월에 판매되는 호박의 가격 예측하기"는 어떨까요? 데이터를 다시 살펴보면, 이 작업에 필요한 데이터 구조를 만들기 위해 몇 가지 변경을 해야 합니다.
## 실습 - 호박 데이터 분석

를 사용해 보겠습니다. [Pandas](https://pandas.pydata.org/), (라는 이름은 `Python Data Analysis`) 데이터를 다루는 데 매우 유용한 도구로, 이 호박 데이터를 분석하고 준비하는 데 사용합니다.

### 먼저 날짜가 누락되었는지 확인하기

먼저 날짜가 누락되었는지 확인하는 단계를 수행해야 합니다.

1. 날짜를 월 형식으로 변환합니다. (미국식 날짜이므로 형식은 `MM/DD/YYYY`).
2. 월을 새 열로 추출합니다.

파일 _notebook.ipynb_ 을 Visual Studio Code에서 열고 스프레드시트를 새 Pandas 데이터프레임으로 가져옵니다.

1. 를 사용해 `head()` 처음 다섯 행을 확인합니다.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ 마지막 다섯 행을 확인하려면 어떤 함수를 사용하면 될까요?

1. 현재 데이터프레임에 누락된 데이터가 있는지 확인합니다.

    ```python
    pumpkins.isnull().sum()
    ```

    누락된 데이터가 있지만, 지금 하려는 작업에는 문제가 되지 않을 수도 있습니다.

1. 데이터프레임을 다루기 쉽도록 필요한 열만 선택하세요. 다음 함수를 사용하면 원본 데이터프레임에서 행 그룹을 추출할 수 있습니다. `loc` 첫 번째 매개변수로 전달되는 (행과) 열을 (두 번째 매개변수로 전달합니다). 아래 예에서 표현식 `:` 은 "모든 행"을 의미합니다.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### 둘째, 호박의 평균 가격을 구하기

특정 월의 호박 평균 가격을 어떻게 구할지 생각해 보세요. 이 작업에는 어떤 열을 선택해야 할까요? 힌트: 열 3개가 필요합니다.

해결 방법: 다음 열의 평균을 구하고 `Low Price` 와 `High Price` 열을 사용해 새 Price 열을 채운 다음, Date 열을 월만 표시하도록 변환합니다. 다행히 앞서 확인한 결과 날짜나 가격 데이터는 누락되지 않았습니다.

1. 평균을 계산하려면 다음 코드를 추가하세요.

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ 확인하고 싶은 데이터는 무엇이든 자유롭게 출력하세요. 다음을 사용하면 됩니다. `print(month)`.

2. 이제 변환한 데이터를 새 Pandas 데이터프레임에 복사합니다.

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    데이터프레임을 출력하면 새 회귀 모델을 만들 때 사용할 수 있는 깔끔하고 정돈된 데이터셋을 확인할 수 있습니다.

### 잠깐만요! 여기에 뭔가 이상한 점이 있습니다

열을 `Package` 보면 호박은 여러 가지 방식으로 판매됩니다. 일부는 '1 1/부셸' 단위로, 일부는 '1/2 부셸' 단위로 판매되며, 호박 한 개 단위나 파운드 단위로 판매되는 경우도 있고 너비가 제각각인 큰 상자에 담아 판매되는 경우도 있습니다.

> 호박은 일관된 기준으로 무게를 재기가 매우 어려워 보입니다.

원본 데이터를 자세히 살펴보면, 값이 `Unit of Sale` 'EACH' 또는 'PER BIN'인 경우에도 `Package` 단위가 인치당, 빈당 또는 '개당'으로 표시되는 것이 흥미롭습니다. 호박은 일관된 기준으로 무게를 재기가 매우 어려워 보입니다. 따라서 `Package` 열에 'bushel'이라는 문자열이 포함된 호박만 선택해 필터링해 보겠습니다.

1. 초기 .csv 가져오기 코드 아래, 파일 상단에 필터를 추가합니다.

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    이제 데이터를 출력하면 부셸 단위로 판매되는 호박이 포함된 약 415개 행만 가져오는 것을 확인할 수 있습니다.

### 잠깐만요! 한 가지 더 해야 합니다

행마다 부셸 양이 다르다는 것을 알아차렸나요? 부셸당 가격을 표시하도록 가격을 정규화해야 하므로, 계산을 통해 표준화해 봅시다.

1. 다음 데이터프레임을 만드는 코드 블록 뒤에 다음 줄을 추가합니다. new_pumpkins 데이터프레임:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ 에 따르면 [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), 부셸의 무게는 부피 단위인 부셸에 담는 농산물의 종류에 따라 다릅니다. "예를 들어 토마토 한 부셸은 56파운드여야 합니다... 잎채소는 더 많은 공간을 차지하면서 무게는 덜 나가므로 시금치 한 부셸은 20파운드에 불과합니다." 꽤 복잡하죠.! 부셸을 파운드로 환산하는 것은 생략하고, 부셸당 가격을 계산해 봅시다. 하지만 호박 부셸을 자세히 살펴보면 데이터의 특성을 이해하는 일이 얼마나 중요한지 알 수 있습니다.!

이제 부셸 측정값을 기준으로 단위당 가격을 분석할 수 있습니다. 데이터를 한 번 더 출력하면 표준화된 모습을 확인할 수 있습니다.

✅ 반 부셸 단위로 판매되는 호박이 매우 비싸다는 걸 알아차렸나요? 이유를 생각해 볼 수 있나요? 힌트: 작은 호박은 큰 호박보다 훨씬 비싼데, 커다란 속 빈 파이용 호박 하나가 차지하는 빈 공간 때문에 부셸당 작은 호박이 훨씬 더 많이 들어가기 때문일 수 있습니다.

## 시각화 전략

데이터 과학자의 역할 중 하나는 다루고 있는 데이터의 품질과 특성을 보여 주는 것입니다. 이를 위해 다양한 데이터 측면을 나타내는 흥미로운 시각화, 즉 플롯, 그래프, 차트를 만드는 경우가 많습니다. 이렇게 하면 그렇지 않을 경우 찾아내기 어려운 관계와 차이를 시각적으로 보여 줄 수 있습니다.

[![초보자를 위한 ML - Matplotlib으로 데이터 시각화하기](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 위 이미지를 클릭하면 이 강의의 데이터를 시각화하는 과정을 다루는 짧은 동영상을 볼 수 있습니다.

시각화는 데이터에 가장 적합한 머신러닝 기법을 결정하는 데도 도움이 됩니다. 예를 들어 직선을 따르는 것처럼 보이는 산점도는 해당 데이터가 선형 회귀 작업에 적합한 후보임을 나타냅니다.

Jupyter 노트북에서 잘 작동하는 데이터 시각화 라이브러리 중 하나는 [Matplotlib](https://matplotlib.org/) (이며, 이전 강의에서도 살펴봤습니다).

> 다음 자료에서 데이터 시각화를 더 연습해 보세요. [튜토리얼](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## 실습 - Matplotlib으로 실험하기

방금 만든 새 데이터프레임을 표시하는 기본 플롯을 만들어 보세요. 기본 선 그래프에는 무엇이 나타날까요?

1. 파일 상단의 Pandas 가져오기 아래에 Matplotlib을 가져옵니다.

    ```python
    import matplotlib.pyplot as plt
    ```

1. 노트북 전체를 다시 실행해 새로 고칩니다.
1. 노트북 맨 아래에 데이터를 상자 그림으로 그리는 셀을 추가합니다.

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![가격과 월의 관계를 보여 주는 산점도](../../../../translated_images/ko/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### 유용하게 만들기

차트에 유용한 데이터가 표시되도록 하려면 보통 데이터를 어떤 식으로든 그룹화해야 합니다. y축에 월을 표시하고 데이터 분포를 보여 주는 플롯을 만들어 봅시다.

1. 그룹화된 막대 차트를 만드는 셀을 추가합니다.

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![가격과 월의 관계를 보여 주는 막대 차트](../../../../translated_images/ko/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## 실습 - Seaborn으로 실험하기

Matplotlib은 강력하지만, 세련된 차트를 만들려면 코드가 많이 필요할 수 있습니다. [Seaborn](https://seaborn.pydata.org/) 은 _기반으로 구축된_ Matplotlib 라이브러리로, 통계 데이터 시각화를 위해 설계되었습니다. Pandas 데이터프레임과 직접 연동되고 보기 좋은 기본 스타일을 적용하며, 훨씬 적은 코드로 유익한 플롯을 만들 수 있습니다. Seaborn은 Matplotlib 객체를 반환하므로, 이미 알고 있는 Matplotlib의 기능을 모두 사용해 결과를 세밀하게 조정할 수도 있습니다.

> Seaborn이 아직 설치되어 있지 않다면 다음 명령으로 설치합니다. `pip install seaborn`.

1. 노트북 상단의 다른 가져오기 구문 아래에 Seaborn을 가져옵니다. 일반적으로 다음 이름으로 가져옵니다. `sns`:

    ```python
    import seaborn as sns
    ```

### 관계를 보여 주는 산점도

모델을 만들기 전에 데이터를 탐색할 때 중요한 일은 _관계를_ 찾는 것입니다. 변수 사이의 [산점도](https://en.wikipedia.org/wiki/Scatter_plot) 는 이를 위한 가장 좋은 도구 중 하나입니다. 점들이 직선을 따라가는 것처럼 보인다면 두 변수는 상관관계가 있을 수 있으며, 이는 선형 회귀 모델이 잘 작동할 수 있다는 좋은 신호입니다.

1. 이번에는 Seaborn의 다음 기능을 사용해 앞서 만든 가격과 월의 산점도를 다시 그려 보세요. [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (관계형 플롯)은 데이터프레임의 열과 직접 연동됩니다.

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![가격과 월의 관계를 보여 주는 Seaborn 산점도](../../../../translated_images/ko/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. 를 전달하면 선 그래프로 바꿀 수 있습니다. `kind="line"`Seaborn은 선 주변의 신뢰 구간을 보여 주는 음영 띠도 그려 줍니다.

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![가격과 월의 관계를 보여 주는 Seaborn 선 그래프](../../../../translated_images/ko/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### 분포를 보여 주는 막대 차트

앞서 Matplotlib을 사용해 데이터를 직접 그룹화하여 막대 차트를 만들었습니다. Seaborn의 [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (범주형 플롯) 은 그룹화와 집계를 대신 수행해 줍니다. 기본적으로 `kind="bar"` 각 범주의 평균과 신뢰구간을 나타내는 검은색 선을 보여 줍니다.

1. 월별 평균 가격을 막대 차트로 나타내세요:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![월별 가격 분포를 보여 주는 Seaborn 막대 차트](../../../../translated_images/ko/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### 상관관계를 보여 주는 히트맵

산점도는 한 번에 두 변수를 비교합니다. 숫자형 열이 여러 개 있을 때는 [히트맵](https://en.wikipedia.org/wiki/Heat_map) 다음 사이의 관계 강도를 _모든_ 열 쌍에 대해 한 번에 확인할 수 있습니다. 이는 모델에 입력할 특성을 선택하기 전에 어떤 특성들이 가장 높은 상관관계를 보이는지 파악할 때 흔히 사용하는 방법이며 (분류에서 혼동 행렬을 표시할 때도 나중에 같은 종류의 차트를 사용합니다).

1. Pandas로 상관 행렬을 만든 다음 Seaborn의 [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). `annot=True` 옵션을 사용하면 각 셀에 상관관계 값이 표시됩니다:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![숫자형 열 간의 상관관계를 보여 주는 Seaborn 히트맵](../../../../translated_images/ko/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib과 Seaborn 중 무엇을 사용할까요?

두 라이브러리 모두 알아 둘 가치가 있습니다:

- **Matplotlib은** 차트의 모든 요소를 세밀하게 제어할 수 있으며, 거의 모든 다른 Python 시각화 라이브러리의 기반이 됩니다.
- **Seaborn은** 통계 차트에 적합한 고수준 함수와 보기 좋은 기본 스타일을 제공하고, 데이터프레임에서 바로 작동하며, 탐색적 데이터 분석을 할 때 더 빠른 경우가 많습니다.

일반적인 작업 흐름은 Seaborn으로 데이터를 빠르게 탐색한 다음, 세부 사항을 맞춤 설정해야 할 때 Matplotlib을 사용하는 것입니다.

---

## 🚀도전 과제

Matplotlib과 Seaborn이 제공하는 다양한 시각화 유형을 살펴보세요. 회귀 문제에는 어떤 유형이 가장 적합할까요?

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## 복습 및 자기 학습

데이터를 시각화하는 다양한 방법을 살펴보세요. 사용할 수 있는 여러 라이브러리를 목록으로 만들고, 2D 시각화와 3D 시각화처럼 각 작업 유형에 어떤 라이브러리가 가장 적합한지 기록해 보세요. 무엇을 알게 되었나요?

## 과제

[시각화 살펴보기](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->