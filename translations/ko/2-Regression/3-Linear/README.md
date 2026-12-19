# Scikit-learn을 사용한 회귀 모델 구축: 네 가지 회귀 방법

## 초보자 참고 사항

회귀는 다음을 예측하려 할 때 사용합니다. <strong>수치</strong> (예를 들어 집값, 온도 또는 매출).
입력 특성과 출력 간의 관계를 가장 잘 나타내는 직선을 찾는 방식으로 작동합니다.

이 강의에서는 더 고급 회귀 기법을 살펴보기 전에 개념을 이해하는 데 중점을 둡니다.
![선형 회귀와 다항 회귀 인포그래픽](../../../../translated_images/ko/linear-polynomial.5523c7cb6576ccab.webp)
> 인포그래픽 제작: [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [이 강의는 R에서도 이용할 수 있습니다!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### 소개 

지금까지 이 강의에서 사용할 호박 가격 데이터 세트의 샘플 데이터로 회귀가 무엇인지 살펴보았습니다. 또한 Matplotlib을 사용해 시각화했습니다.

이제 머신러닝 회귀를 더 자세히 알아볼 준비가 되었습니다. 시각화를 통해 데이터를 이해할 수 있지만, 머신러닝의 진정한 힘은 _모델 학습_. 모델은 과거 데이터로 학습되어 데이터의 종속성을 자동으로 파악하며, 모델이 이전에 본 적 없는 새로운 데이터의 결과를 예측할 수 있게 해줍니다.

이 강의에서는 두 가지 회귀 유형을 더 알아봅니다. _기본 선형 회귀_ 및 _다항 회귀_, 이와 함께 이러한 기법의 바탕이 되는 수학도 살펴봅니다. 이 모델들을 사용하면 서로 다른 입력 데이터에 따라 호박 가격을 예측할 수 있습니다. 

[![초보자를 위한 머신러닝 - 선형 회귀 이해하기](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 선형 회귀를 간략히 소개하는 동영상을 보려면 위 이미지를 클릭하세요.

> 이 교육과정에서는 수학 지식이 거의 없는 학습자도 다른 분야에서 와서 쉽게 배울 수 있도록 내용을 구성했습니다. 이해를 돕는 참고 사항, 🧮 설명 상자, 다이어그램 및 기타 학습 자료를 살펴보세요.

### 선수 학습

이제 분석할 호박 데이터의 구조에 익숙해졌을 것입니다. 이 강의의 _notebook.ipynb_ 파일에서 미리 불러오고 정리한 데이터를 확인할 수 있습니다. 파일에는 부셸당 호박 가격이 새로운 데이터 프레임으로 표시되어 있습니다. Visual Studio Code의 커널에서 이 노트북을 실행할 수 있는지 확인하세요.

### 준비

다시 말씀드리지만, 이 데이터를 불러오는 이유는 데이터에 질문을 던지기 위해서입니다. 

- 호박을 사기에 가장 좋은 시기는 언제인가요? 
- 미니어처 호박 한 상자에 얼마를 예상할 수 있나요?
- 호박을 반 부셸 바구니로 사야 할까요, 아니면 1 1/9부셸 상자로 사야 할까요?
이 데이터를 더 자세히 살펴보겠습니다.

이전 강의에서는 Pandas 데이터 프레임을 만들고 원본 데이터 세트의 일부를 넣어 부셸 기준으로 가격을 표준화했습니다. 하지만 이렇게 해서 얻은 데이터 포인트는 약 400개에 불과했고 가을철 데이터만 포함했습니다. 

이 강의에 함께 제공되는 노트북에서 미리 불러온 데이터를 살펴보세요. 데이터가 미리 로드되어 있으며, 월별 데이터를 보여주는 초기 산점도도 그려져 있습니다. 데이터를 더 정리하면 데이터의 특성을 좀 더 자세히 파악할 수 있을지도 모릅니다.

## 선형 회귀선

1강에서 배웠듯이 선형 회귀의 목표는 다음을 위해 선을 그리는 것입니다.

- **변수 간 관계 표시**. 변수 간의 관계 표시
- <strong>예측하기</strong>. 새 데이터 포인트가 해당 선을 기준으로 어디에 위치할지 정확하게 예측하기. 
 
일반적으로 **최소제곱 회귀** 는 이런 유형의 선을 그리는 데 사용됩니다. "최소제곱"이란 모델의 전체 오차를 최소화하는 과정을 말합니다. 각 데이터 포인트에 대해 실제 점과 회귀선 사이의 수직 거리를 측정합니다. (잔차라고 하는) 이 거리를 측정합니다.  

두 가지 주된 이유로 이 거리들을 제곱합니다.  

1. **방향보다 크기:** -5의 오차와 +5의 오차를 동일하게 취급해야 합니다. 제곱하면 모든 값이 양수가 됩니다.  

2. **이상치에 더 큰 페널티 부여:** 제곱하면 큰 오차에 더 큰 가중치가 부여되어 선이 멀리 떨어진 점들에 더 가까이 놓이게 됩니다.  

그런 다음 이 제곱한 값들을 모두 더합니다. 우리의 목표는 최종 합계가 가장 작아지는 특정 선을 찾는 것입니다. (가능한 가장 작은 값)—그래서 "최소제곱"이라는 이름이 붙었습니다.  

> **🧮 수학을 보여 주세요** 
> 
> 이 선은 _최적 적합선_ 다음과 같이 표현할 수 있습니다. [방정식](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` 는 '설명 변수'입니다. `Y` 는 '종속 변수'입니다. 직선의 기울기는 `b` 이고 `a` 는 y절편으로, 다음의 값을 의미합니다. `Y` 일 때 `X = 0`. 
>
>![기울기 계산하기](../../../../translated_images/ko/slope.f3c9d5910ddbfcf9.webp)
>
> 먼저 기울기를 계산합니다. `b`. 인포그래픽 제작: [Jen Looper](https://twitter.com/jenlooper)
>
> 다시 말해, 호박 데이터의 원래 질문인 "월별 부셸당 호박 가격 예측"을 기준으로 하면, `X` 는 가격을 나타내고 `Y` 는 판매 월을 나타냅니다. 
>
>![방정식 완성하기](../../../../translated_images/ko/calculation.a209813050a1ddb1.webp)
>
> Y 값을 계산합니다. 가격이 대략 $4라면 4월임에 틀림없습니다! 인포그래픽 제작: [Jen Looper](https://twitter.com/jenlooper)
>
> 선을 계산하는 수학은 선의 기울기를 나타내야 합니다. 기울기는 절편에도 좌우되며, 절편은 `Y` 가 어디에 위치하는지를 나타냅니다. `X = 0`.
>
> 이 값들을 계산하는 방법은 다음에서 확인할 수 있습니다. [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) 웹사이트를 방문해 보세요. 또한 [이 최소제곱 계산기](https://www.mathsisfun.com/data/least-squares-calculator.html) 를 사용해 숫자 값이 선에 어떤 영향을 주는지 확인해 보세요.

## 상관관계

이해해야 할 용어가 하나 더 있습니다. **상관 계수** 는 주어진 X 변수와 Y 변수 사이의 관계를 나타냅니다. 산점도를 사용하면 이 계수를 빠르게 시각화할 수 있습니다. 데이터 포인트가 가지런한 선을 따라 흩어져 있는 그래프는 상관관계가 높지만, X와 Y 사이에 데이터 포인트가 사방으로 흩어진 그래프는 상관관계가 낮습니다.

좋은 선형 회귀 모델은 높은 (0보다 1에 더 가까운) 회귀선을 이용한 최소제곱 회귀 방식의 상관 계수입니다.

✅ 이 강의에 딸린 노트북을 실행하고 Month와 Price의 산점도를 살펴보세요. 산점도를 눈으로 해석했을 때 호박 판매의 Month와 Price 데이터는 상관관계가 높아 보이나요, 낮아 보이나요? `Month`대신 *연중 일수* (즉, 연초부터 지난 일수)?

아래 코드에서는 데이터를 정리하여 다음과 같은 데이터 프레임을 얻었다고 가정하겠습니다. `new_pumpkins`와 비슷합니다.

ID | Month | DayOfYear | Variety | City | Package | Low Price | High Price | Price
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364

> 데이터를 정리하는 코드는 다음에서 확인할 수 있습니다. [`notebook.ipynb`](notebook.ipynb). 이전 강의와 같은 정리 단계를 수행하고 다음 식을 사용해 `DayOfYear` 열을 계산했습니다. 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

이제 선형 회귀의 수학적 원리를 이해했으니, 어떤 호박 포장 단위의 가격이 가장 저렴할지 예측할 수 있는지 회귀 모델을 만들어 보겠습니다. 명절 호박 밭을 위해 호박을 구매하는 사람이라면 밭에 필요한 호박 포장 단위를 최적화할 수 있도록 이 정보를 활용하고 싶을 것입니다.

## 상관관계 살펴보기

[![초보자를 위한 머신러닝 - 상관관계 살펴보기: 선형 회귀의 핵심](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 상관관계를 간략히 소개하는 동영상을 보려면 위 이미지를 클릭하세요.

이전 강의에서 월별 평균 가격이 다음과 같이 나타나는 것을 보았을 것입니다.

<img alt="Average price by month" src="../../../../translated_images/ko/barchart.a833ea9194346d76.webp" width="50%"/>

이는 상관관계가 있을 수 있음을 시사하며, 다음 사이의 관계를 예측하는 선형 회귀 모델을 학습해 볼 수 있습니다. `Month` 및 `Price`, 또는 다음 사이의 관계 `DayOfYear` 및 `Price`를 나타내는 산점도는 다음과 같습니다.

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/ko/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

다음 함수를 사용해 상관관계가 있는지 확인해 보겠습니다. `corr` 함수:

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

상관관계는 꽤 낮아 보입니다. `Month` 기준으로 -0.15이고 `DayOfYear`기준으로는 -0.17이지만, 다른 중요한 관계가 있을 수 있습니다. 호박 품종에 따라 가격대가 서로 다른 군집을 이루는 것처럼 보입니다. 이 가설을 확인하기 위해 각 호박 품종을 다른 색으로 표시해 보겠습니다. 다음 매개변수를 전달하면 `ax` 매개변수를 `scatter` 플로팅 함수에 전달하여 모든 점을 하나의 그래프에 표시할 수 있습니다.

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/ko/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

조사 결과 품종이 실제 판매일보다 전체 가격에 더 큰 영향을 미치는 것으로 보입니다. 막대 그래프를 통해 이를 확인할 수 있습니다.

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/ko/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

잠시 동안 '파이용' 품종 하나에만 집중하여 날짜가 가격에 어떤 영향을 미치는지 살펴보겠습니다.

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/ko/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

이제 다음 사이의 상관관계를 계산하면 `Price` 및 `DayOfYear` 함수를 사용하여 `corr` 다음과 같은 결과를 얻게 됩니다. `-0.27` —이는 예측 모델을 학습하는 것이 타당하다는 뜻입니다.

> 선형 회귀 모델을 학습하기 전에 데이터가 깨끗한지 확인하는 것이 중요합니다. 선형 회귀는 결측값이 있으면 잘 작동하지 않으므로 모든 빈 셀을 제거하는 것이 좋습니다.

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

또 다른 방법으로 해당 열의 평균값을 사용해 빈 값을 채울 수도 있습니다.

## 단순 선형 회귀

[![초보자를 위한 머신러닝 - Scikit-learn을 사용한 선형 회귀 및 다항 회귀](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 선형 회귀와 다항 회귀를 간략히 소개하는 동영상을 보려면 위 이미지를 클릭하세요.

선형 회귀 모델을 학습하기 위해 **Scikit-learn** 라이브러리를 사용하겠습니다.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

먼저 입력값을 (특성) 예상 출력값인 (레이블) 과 별도의 numpy 배열로 분리합니다.

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> 다음을 수행해야 했다는 점에 유의하세요. `reshape` 선형 회귀 패키지가 입력 데이터를 올바르게 이해할 수 있도록 입력 데이터에 적용해야 합니다. 선형 회귀는 각 행이 입력 특성 벡터에 해당하는 2D 배열을 입력으로 받습니다. 이 경우 입력이 하나뿐이므로 배열의 모양은 N&times;1이어야 하며, 여기서 N은 데이터 세트의 크기입니다.

그런 다음 학습 후 모델을 검증할 수 있도록 데이터를 학습 데이터 세트와 테스트 데이터 세트로 나눠야 합니다.

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

마지막으로 실제 선형 회귀 모델을 학습하는 데는 코드 두 줄이면 됩니다. 먼저 `LinearRegression` 객체를 정의하고 `fit` 메서드를 사용해 데이터에 적합시킵니다.

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

회귀의 `LinearRegression` 객체는 `fit`회귀 계수를 모두 포함하며, 다음 속성을 사용해 접근할 수 있습니다 `.coef_` 속성입니다. 이 경우 계수는 하나뿐이며, 값은 대략 `-0.017`Y축과 회귀선이 만나는 점도 다음을 사용해 구할 수 있습니다 `lin_reg.intercept_` 를 사용하면 약 `21` 이 됩니다. 이는 연초의 가격을 나타냅니다.

모델이 얼마나 정확한지 확인하려면 테스트 데이터셋의 가격을 예측한 다음, 예측값이 실제 값에 얼마나 가까운지 측정할 수 있습니다. 이는 평균 제곱근 오차 (RMSE) 지표를 사용해 측정할 수 있으며, 이는 실제 값과 예측값 간 차이의 제곱을 모두 평균한 뒤 제곱근을 구한 값입니다.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

오차는 약 2포인트로 보이며, 이는 ~17%입니다. 그리 좋지 않습니다. 모델 품질을 나타내는 또 다른 지표는 <strong>결정계수</strong>, 이며, 다음과 같이 구할 수 있습니다.

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
값이 0이면 모델이 입력 데이터를 고려하지 않고 *가장 성능이 낮은 선형 예측기*, 처럼 작동한다는 뜻입니다. 이는 결과의 평균값일 뿐입니다. 값이 1이면 모든 실제 출력을 완벽하게 예측할 수 있다는 의미입니다. 이 경우 결정계수는 약 0.06으로 상당히 낮습니다.

회귀가 이 경우에 어떻게 작동하는지 더 잘 살펴보기 위해 테스트 데이터와 회귀선을 함께 그려볼 수도 있습니다.

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/ko/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## 다항 회귀

선형 회귀의 또 다른 유형은 다항 회귀입니다. 변수 간에 선형 관계가 있는 경우도 있습니다. 예를 들어 호박의 부피가 클수록 가격이 높아지는 경우입니다. 하지만 이러한 관계를 평면이나 직선으로 나타낼 수 없는 경우도 있습니다. 

✅ 다음은 [몇 가지 추가 예시](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) 로, 다항 회귀를 적용할 수 있는 데이터입니다

날짜와 가격 간의 관계를 다시 살펴보세요. 이 산점도를 꼭 직선으로 분석해야 할 것처럼 보이나요? 가격은 변동할 수 있지 않을까요? 이 경우 다항 회귀를 시도해 볼 수 있습니다.

✅ 다항식은 하나 이상의 변수와 계수로 이루어진 수학적 표현식입니다

다항 회귀는 비선형 데이터에 더 잘 맞도록 곡선을 만듭니다. 이 경우 제곱된 `DayOfYear` 변수를 입력 데이터에 포함하면 포물선 곡선으로 데이터에 맞출 수 있습니다. 이 곡선은 연중 특정 시점에 최솟값을 갖게 됩니다.

Scikit-learn에는 서로 다른 데이터 처리 단계를 결합하는 데 유용한 [파이프라인 API](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) 가 포함되어 있습니다. <strong>파이프라인</strong> 은 다음과 같은 단계의 연쇄입니다. <strong>추정기</strong>. 이 경우 먼저 모델에 다항 특성을 추가한 다음 회귀 모델을 학습하는 파이프라인을 만들겠습니다.

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

사용하는 `PolynomialFeatures(2)` 은 입력 데이터에서 2차 다항식을 모두 포함한다는 의미입니다. 이 경우에는 `DayOfYear`<sup>2</sup>만 해당하지만, 입력 변수가 X와 Y 두 개라면 X<sup>2</sup>, XY, Y<sup>2</sup>가 추가됩니다. 원한다면 더 높은 차수의 다항식도 사용할 수 있습니다.

파이프라인은 기존 `LinearRegression` 객체와 같은 방식으로 사용할 수 있습니다. 즉, 파이프라인을 `fit` 학습한 다음 `predict` 을 사용해 예측 결과를 얻을 수 있습니다.

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

부드러운 근사 곡선을 그리려면 `np.linspace` 정렬되지 않은 테스트 데이터에 직접 그리는 대신, 균일한 입력값 범위를 만들기 위해 사용합니다 (그러면 선이 지그재그로 그려집니다):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

다음은 테스트 데이터와 근사 곡선을 나타낸 그래프입니다.

<img alt="Polynomial regression" src="../../../../translated_images/ko/poly-results.ee587348f0f1f60b.webp" width="50%" />

다항 회귀를 사용하면 RMSE를 조금 낮추고 결정계수를 높일 수 있지만, 개선 폭은 크지 않습니다. 다른 특성도 고려해야 합니다!

> 최소 호박 가격은 핼러윈 무렵에 관찰되는 것을 볼 수 있습니다. 이를 어떻게 설명할 수 있을까요? 

🎃 축하합니다. 파이 호박 가격을 예측하는 데 도움이 되는 모델을 만들었습니다. 모든 호박 품종에 같은 절차를 적용할 수도 있지만, 번거로울 수 있습니다. 이제 모델에 호박 품종을 반영하는 방법을 알아보겠습니다.!

## 범주형 특성

이상적인 상황이라면 하나의 모델로 다양한 호박 품종의 가격을 예측하고 싶습니다. 하지만 `Variety` 열은 `Month`같은 열과 다소 다릅니다. 숫자가 아닌 값이 들어 있기 때문입니다. 이러한 열을 <strong>범주형</strong>.

[![초보자를 위한 머신러닝 - 선형 회귀를 사용한 범주형 특성 예측](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 범주형 특성을 사용하는 방법을 간단히 설명한 동영상을 보려면 위 이미지를 클릭하세요.

여기에서 품종에 따라 평균 가격이 어떻게 달라지는지 확인할 수 있습니다.

<img alt="Average price by variety" src="../../../../translated_images/ko/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

품종을 반영하려면 먼저 이를 숫자 형식으로 변환하거나 <strong>인코딩</strong> 해야 합니다. 몇 가지 방법이 있습니다.

* 단순 **숫자 인코딩** 은 여러 품종을 표로 만든 다음 품종 이름을 해당 표의 인덱스로 바꿉니다. 선형 회귀는 인덱스의 실제 숫자 값을 사용해 계수를 곱한 뒤 결과에 더하므로 이 방법은 선형 회귀에 적합하지 않습니다. 이 경우 인덱스를 특정 순서로 정렬하더라도 인덱스 번호와 가격의 관계는 분명히 비선형입니다.
* **원-핫 인코딩** 은 `Variety` 열을 품종별로 하나씩 총 4개의 열로 바꿉니다. 각 열에는 해당 행이 특정 품종인 경우 `1` 가 들어가고, 그렇지 않으면 `0` 가 들어갑니다. 따라서 선형 회귀에는 호박 품종별로 하나씩 총 네 개의 계수가 생기며, 각 계수는 해당 품종의 ‘기본 가격’ (또는 ‘추가 가격’) 을 나타냅니다.

아래 코드는 품종을 원-핫 인코딩하는 방법을 보여줍니다.

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | FAIRYTALE | MINIATURE | MIXED HEIRLOOM VARIETIES | PIE TYPE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

원-핫 인코딩된 품종을 입력으로 사용해 선형 회귀를 학습하려면 다음을 초기화하고 `X` 및 `y` 데이터를 올바르게 설정하기만 하면 됩니다.

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

나머지 코드는 앞에서 선형 회귀를 학습하는 데 사용한 코드와 같습니다. 실행해 보면 평균 제곱 오차는 비슷하지만 결정계수는 훨씬 높아진 것을 확인할 수 있습니다 (~77%). 더 정확하게 예측하려면 `Month` 또는 `DayOfYear`같은 숫자 특성뿐 아니라 범주형 특성도 더 많이 고려할 수 있습니다. 특성을 하나의 큰 배열로 만들려면 `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

여기서는 다음도 고려합니다. `City` 및 `Package` 유형을 포함하면 RMSE는 2.84가 되며 (10.5%), 결정계수는 0.94입니다!

## 모두 종합하기

최상의 모델을 만들려면 다음을 결합할 수 있습니다. (원-핫 인코딩된 범주형 데이터와 숫자 데이터) 위 예제의 데이터와 다항 회귀를 함께 사용하면 됩니다. 편의를 위해 전체 코드를 제시합니다.

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

이렇게 하면 결정계수는 거의 97%, RMSE는 2.23이 됩니다 (~예측 오차 8%).

| 모델 | RMSE | 결정계수 |
|-------|-----|---------------|
| `DayOfYear` 선형 | 2.77 (17.2%) | 0.07 |
| `DayOfYear` 다항 | 2.73 (17.0%) | 0.08 |
| `Variety` 선형 | 5.24 (19.7%) | 0.77 |
| 모든 특성 선형 | 2.84 (10.5%) | 0.94 |
| 모든 특성 다항 | 2.23 (8.25%) | 0.97 |

🏆 잘했습니다! 한 강의에서 회귀 모델 네 개를 만들고 모델 품질을 97%까지 높였습니다. 회귀의 마지막 섹션에서는 범주를 판별하는 로지스틱 회귀를 배웁니다. 

---
## 🚀도전 과제

이 노트북에서 여러 변수를 시험해 보고 상관관계가 모델 정확도와 어떤 관련이 있는지 확인하세요.

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## 복습 및 자기 주도 학습

이번 강의에서는 선형 회귀를 배웠습니다. 그 밖에도 중요한 회귀 유형이 있습니다. Stepwise, Ridge, Lasso, Elasticnet 기법을 읽어보세요. 더 자세히 배우기 좋은 강좌는 [Stanford 통계 학습 강좌](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## 과제 

[모델 만들기](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->