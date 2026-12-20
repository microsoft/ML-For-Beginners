# 시계열 예측 소개

![스케치노트로 살펴보는 시계열 요약](../../../../translated_images/ko/ml-timeseries.fb98d25f1013fc0c.webp)

> 스케치노트 제작: [Tomomi Imura](https://www.twitter.com/girlie_mac)

이번 강의와 다음 강의에서는 머신러닝 과학자가 알아두면 유용하지만 다른 주제에 비해 덜 알려진 흥미롭고 가치 있는 분야인 시계열 예측에 대해 조금 알아봅니다. 시계열 예측은 일종의 '수정 구슬'과 같습니다. 가격과 같은 변수의 과거 성과를 바탕으로 미래의 잠재적 값을 예측할 수 있습니다.

[![시계열 예측 소개](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 시계열 예측 동영상을 보려면 위 이미지를 클릭하세요

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/41)

가격 책정, 재고 관리, 공급망 문제에 직접 적용할 수 있어 비즈니스에 실질적인 가치를 제공하는 유용하고 흥미로운 분야입니다. 미래 성과를 더 잘 예측하기 위해 더 많은 통찰을 얻는 데 딥러닝 기법이 사용되기 시작했지만, 시계열 예측은 여전히 고전적인 머신러닝 기법의 영향을 크게 받는 분야입니다.

> Penn State의 유용한 시계열 교육과정은 [여기에서](https://online.stat.psu.edu/stat510/Lesson01)

## 소개

시간이 지남에 따라 스마트 주차 미터기가 얼마나 자주, 얼마나 오래 사용되는지에 관한 데이터를 제공한다고 가정해 봅시다.

> 미터기의 과거 성과를 바탕으로 수요와 공급의 법칙에 따라 미래 가치를 예측할 수 있다면 어떨까요?

목표를 달성하기 위해 언제 조치를 취해야 할지 정확히 예측하는 것은 시계열 예측으로 해결할 수 있는 과제입니다. 주차 공간을 찾는 사람이 많은 시간대에 더 높은 요금을 부과하면 사람들이 달가워하지 않겠지만, 거리를 청소할 수익을 확실히 창출하는 방법이 될 수 있습니다!

몇 가지 시계열 알고리즘 유형을 살펴보고 데이터를 정리하고 준비할 노트북을 시작해 봅시다. 분석할 데이터는 GEFCom2014 예측 대회에서 가져온 것입니다. 이 데이터는 2012년부터 2014년까지 3년간의 시간별 전력 부하량과 온도 값으로 구성됩니다. 전력 부하량과 온도의 과거 패턴을 바탕으로 미래의 전력 부하량을 예측할 수 있습니다.

이번 강의에서는 예측을 수행하는 대신 과거 부하량을 그래프로 그려봅니다. 한 시간 후를 간단히 예측하려면 이번 시간의 부하량을 다음 시간의 예측값으로 사용할 수 있습니다. 이를 통해 모델과 비교할 수 있는 <strong>기준선</strong>: 즉, 모델과 비교할 간단한 예측값을 얻습니다.

## 몇 가지 정의

'시계열'이라는 용어를 접하면 여러 맥락에서 어떻게 사용되는지 이해해야 합니다.

🎓 <strong>시계열</strong>

수학에서 "시계열은 시간 순서에 따라 인덱스가 지정된 (또는 나열되거나 그래프로 표시된) 데이터 포인트의 연속입니다. 가장 흔히 시계열은 시간상 연속적이고 동일한 간격으로 떨어진 시점에서 얻은 값들의 시퀀스입니다." 시계열의 한 예로 [다우존스 산업평균지수](https://wikipedia.org/wiki/Time_series)의 일일 종가가 있습니다. 시계열 그래프와 통계적 모델링은 신호 처리, 일기 예보, 지진 예측 등 사건이 발생하고 데이터 포인트를 시간의 흐름에 따라 표시할 수 있는 여러 분야에서 자주 활용됩니다.

🎓 **시계열 분석**

시계열 분석은 앞서 언급한 시계열 데이터를 분석하는 것입니다. 시계열 데이터는 다양한 형태를 취할 수 있으며, 그중에는 중단 사건 전후의 시계열 변화 패턴을 감지하는 '중단 시계열'도 있습니다. 시계열에 필요한 분석 유형은 데이터의 특성에 따라 다릅니다. 시계열 데이터 자체는 숫자나 문자의 연속 형태일 수 있습니다.

수행할 분석에는 주파수 영역과 시간 영역, 선형 및 비선형 방법 등을 비롯한 다양한 방법이 사용됩니다. [자세히 알아보기](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) 이러한 유형의 데이터를 분석하는 여러 방법에 대해 알아보세요.

🎓 **시계열 예측**

시계열 예측은 과거에 수집된 데이터에 나타난 패턴을 바탕으로 미래 값을 예측하는 모델을 사용하는 것입니다. 그래프에서 시간 인덱스를 x 변수로 사용하여 회귀 모델로 시계열 데이터를 탐색할 수도 있지만, 이러한 데이터는 특수한 유형의 모델을 사용해 분석하는 것이 가장 적합합니다.

시계열 데이터는 순서가 있는 관측값의 목록으로, 선형 회귀로 분석할 수 있는 데이터와는 다릅니다. 가장 널리 쓰이는 방법은 ARIMA이며, 이는 "Autoregressive Integrated Moving Average"의 약자입니다.

[ARIMA 모델은](https://online.stat.psu.edu/stat510/Lesson01) "시계열의 현재 값을 과거 값 및 과거 예측 오차와 연관시킵니다." 시간에 따라 데이터가 정렬되는 시간 영역 데이터를 분석하는 데 가장 적합합니다.

> 여러 유형의 ARIMA 모델에 대해 알아볼 수 있습니다. [여기에서](https://people.duke.edu/~rnau/411arim.htm) 자세히 알아보고 다음 강의에서 다뤄보겠습니다.

다음 강의에서는 다음을 사용해 ARIMA 모델을 구축합니다. [단변량 시계열](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm)은 시간이 흐르면서 값이 변하는 하나의 변수에 초점을 맞춥니다. 이러한 데이터의 예로는 [이 데이터셋](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) 이 있으며, Mauna Loa 관측소에서 측정한 월별 CO2 농도를 기록합니다.

|  CO2   | 연월 | 연도  | 월 |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ 이 데이터셋에서 시간에 따라 변하는 변수를 확인하세요

## 고려해야 할 시계열 데이터의 특성

시계열 데이터를 살펴볼 때 다음과 같은 [몇 가지 특성](https://online.stat.psu.edu/stat510/Lesson01) 을 발견할 수 있습니다. 패턴을 더 잘 이해하려면 이러한 특성을 고려하고 완화해야 합니다. 시계열 데이터를 분석하려는 '신호'로 본다면, 이러한 특성은 '잡음'으로 생각할 수 있습니다. 통계 기법을 사용해 일부 특성의 영향을 상쇄하여 이 '잡음'을 줄여야 하는 경우가 많습니다.

시계열 데이터를 다룰 때 알아야 할 개념은 다음과 같습니다.

🎓 <strong>추세</strong>

추세는 시간이 지나면서 측정 가능한 증가 또는 감소가 나타나는 현상입니다. [자세히 읽기](https://machinelearningmastery.com/time-series-trends-in-python)시계열의 맥락에서는 시계열의 추세를 활용하고 필요한 경우 제거하는 방법에 관한 내용입니다.

🎓 **[계절성](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

계절성은 주기적으로 나타나는 변동을 의미합니다. 예를 들어 명절 특수로 인해 매출이 달라질 수 있습니다. [살펴보세요](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) 다양한 유형의 그래프가 데이터의 계절성을 어떻게 보여주는지 살펴보세요.

🎓 <strong>이상치</strong>

이상치는 일반적인 데이터 변동 범위에서 크게 벗어난 값입니다.

🎓 **장기 주기**

계절성과는 별개로, 데이터에는 1년 넘게 지속되는 경기 침체와 같은 장기 주기가 나타날 수 있습니다.

🎓 **일정한 분산**

시간이 지나도 일부 데이터는 낮과 밤의 에너지 사용량처럼 일정한 변동을 보입니다.

🎓 **급격한 변화**

데이터에 추가 분석이 필요한 급격한 변화가 나타날 수 있습니다. 예를 들어 COVID로 인해 사업체가 갑자기 문을 닫으면서 데이터에 변화가 생겼습니다.

✅ 다음은 [시계열 그래프의 예시](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) 로, 몇 년간 매일 게임 내 화폐를 소비한 양을 보여줍니다. 이 데이터에서 위에 나열된 특성을 찾아낼 수 있나요?

![게임 내 화폐 소비량](../../../../translated_images/ko/currency.e7429812bfc8c608.webp)

## 실습 - 전력 사용량 데이터 시작하기

과거 전력 사용량에서 미래 사용량을 예측하는 데 도움이 될 만한 패턴을 찾아봅시다.

> 이 예시의 데이터는 GEFCom2014 예측 대회에서 가져온 것입니다. 2012년부터 2014년까지 3년간의 시간별 전력 부하량과 온도 값으로 구성됩니다.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli 및 Rob J. Hyndman, "Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond", International Journal of Forecasting, vol.32, no.3, pp 896-913, July-September, 2016.

1. 이 강의의 `working` 폴더에서 _notebook.ipynb_ 파일을 여세요. 데이터를 불러오고 시각화하는 데 도움이 되는 라이브러리를 추가하는 것부터 시작하세요.

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    참고: 포함된 `common` 폴더의 파일을 사용합니다. 이 파일들은 환경을 설정하고 데이터 다운로드를 처리합니다.

2. 다음으로, 다음을 호출해 데이터를 데이터프레임으로 살펴보세요. `load_data()` 그리고 `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    날짜와 부하량을 나타내는 두 개의 열이 있음을 확인할 수 있습니다.

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. 이제 다음을 호출해 데이터를 그래프로 그려보세요. `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![에너지 그래프](../../../../translated_images/ko/energy-plot.5fdac3f397a910bc.webp)

4. 이제 2014년 7월 첫째 주를 다음에 입력하여 그래프로 그려보세요. `energy` 의 `[from date]: [to date]` 패턴으로:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![7월](../../../../translated_images/ko/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

다음 강의에서는 예측을 수행할 ARIMA 모델을 만들겠습니다.

---

## 🚀도전 과제

시계열 예측의 혜택을 누릴 수 있는 산업과 탐구 분야를 생각나는 대로 모두 나열해 보세요. 예술 분야에서 이러한 기법을 적용할 방법을 떠올릴 수 있나요? 계량경제학은 어떤가요? 생태학, 소매업, 산업, 금융은 어떤가요? 또 다른 분야는 무엇일까요?

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## 복습 및 자기 주도 학습

여기서 다루지는 않지만, 신경망은 때때로 시계열 예측의 고전적 방법을 개선하는 데 사용됩니다. 신경망에 대한 자세한 내용은 다음을 읽어보세요. [이 글에서](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## 과제

[시계열을 더 시각화해 보기](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->