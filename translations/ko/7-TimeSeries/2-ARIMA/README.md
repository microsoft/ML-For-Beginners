# ARIMA를 이용한 시계열 예측

지난 강의에서는 시계열 예측에 대해 조금 알아보고, 일정 기간 동안 전력 부하의 변동을 보여 주는 데이터 세트를 불러왔습니다.

[![ARIMA 소개](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 위 이미지를 클릭해 동영상을 시청하세요: ARIMA 모델에 대한 간략한 소개입니다. 예제는 R로 작성되었지만, 개념은 어디서나 적용할 수 있습니다.

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## 소개

이번 강의에서는 다음을 활용해 모델을 구축하는 구체적인 방법을 알아봅니다: [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA 모델은 특히 다음과 같은 데이터에 적합합니다. [비정상성](https://wikipedia.org/wiki/Stationary_process).

## 일반 개념

ARIMA를 사용하려면 몇 가지 개념을 알아야 합니다:

- 🎓 <strong>정상성</strong>. 통계학에서 정상성이란 시간에 따라 이동하더라도 분포가 변하지 않는 데이터의 특성을 말합니다. 따라서 비정상 데이터는 분석할 수 있도록 변환해야 하는 추세로 인한 변동을 보입니다. 예를 들어 계절성은 데이터에 변동을 일으킬 수 있으며, '계절 차분' 과정을 통해 제거할 수 있습니다.

- 🎓 **[차분](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. 통계학에서 차분은 비정상 데이터의 일정하지 않은 추세를 제거해 정상 데이터로 변환하는 과정을 말합니다. “차분은 시계열의 수준 변화를 제거해 추세와 계절성을 없애고, 그 결과 시계열의 평균을 안정화합니다.” [Shixiong 외의 논문](https://arxiv.org/abs/1904.07632)

## 시계열에서의 ARIMA

ARIMA의 각 요소를 살펴보고 시계열 모델링과 예측에 어떻게 도움이 되는지 알아보겠습니다.

- **AR - 자기회귀(AutoRegressive)**. 이름에서 알 수 있듯이 자기회귀 모델은 데이터의 과거 값을 분석하고 그 값에 대한 가정을 세우기 위해 시간상 '뒤로' 거슬러 올라갑니다. 이러한 과거 값을 '시차'라고 합니다. 예를 들어 연필의 월별 판매량을 보여 주는 데이터가 있다고 해 보겠습니다. 매월 총판매량은 데이터 세트에서 '변화하는 변수'로 간주됩니다. 이 모델은 “관심 있는 변화 변수를 자체 시차 값에 대해 회귀시켜 구성합니다 (즉, 이전) 값입니다.” [위키백과](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I - 적분(Integrated)**. 비슷한 'ARMA' 모델과 달리, ARIMA의 'I'는 *[적분된](https://wikipedia.org/wiki/Order_of_integration)* 부분을 나타냅니다. 차분 단계를 적용해 비정상성을 제거하면 데이터가 '적분'된 상태가 됩니다.

- **MA - 이동 평균(Moving Average)**. 이 모델의 [이동 평균](https://wikipedia.org/wiki/Moving-average_model) 부분은 현재 값과 과거 시차 값을 관찰해 결정되는 출력 변수를 가리킵니다.

요컨대 ARIMA는 특수한 형태의 시계열 데이터에 가능한 한 잘 맞는 모델을 만드는 데 사용됩니다.

## 실습 - ARIMA 모델 만들기

이 강의의 [_/작업_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) 폴더를 열고 다음 파일을 찾으세요: [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) 파일입니다.

1. 노트북을 실행해 다음을 불러오세요: `statsmodels` Python 라이브러리입니다. ARIMA 모델에 필요합니다.

1. 필요한 라이브러리 불러오기

1. 이제 데이터 시각화에 유용한 라이브러리를 몇 가지 더 불러오세요:

    ```python
    import os
    import warnings
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import datetime as dt
    import math

    from pandas.plotting import autocorrelation_plot
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.preprocessing import MinMaxScaler
    from common.utils import load_data, mape
    from IPython.display import Image

    %matplotlib inline
    pd.options.display.float_format = '{:,.2f}'.format
    np.set_printoptions(precision=2)
    warnings.filterwarnings("ignore") # specify to ignore warning messages
    ```

1. 다음 파일에서 데이터를 불러오세요: `/data/energy.csv` 파일의 데이터를 Pandas 데이터프레임으로 불러온 다음 살펴보세요:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. 2012년 1월부터 2014년 12월까지 이용 가능한 에너지 데이터를 모두 표시하세요. 지난 강의에서 이 데이터를 살펴봤으므로 예상과 다르지 않을 것입니다:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    이제 모델을 만들어 보겠습니다!

### 훈련 및 테스트 데이터 세트 만들기

시간별 측정값을 섞지 말고 시간 순서대로 나눕니다. 먼저 과거 측정값으로 훈련한 다음, 각 예측을 수행할 당시에는 아직 사용할 수 없었던 이후 측정값을 대상으로 예측을 확인합니다.

1. 2014년 11월 1일부터 12월 29일까지를 훈련에 사용하세요. 마지막 48시간인 12월 30일과 31일은 테스트용으로 남겨 둡니다:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. 차이를 시각화하세요:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![훈련 및 테스트 데이터](../../../../translated_images/ko/train-test.8928d14e5b91fc94.webp)

### 훈련 데이터 준비하기

이제 데이터를 필터링하고 스케일링해 훈련에 사용할 수 있도록 준비해야 합니다. 필요한 기간과 열만 포함하도록 데이터 세트를 필터링하고, 데이터가 0과 1 사이의 구간에 놓이도록 스케일링하세요.

1. 원본 데이터 세트를 필터링해 앞서 언급한 각 세트의 기간만 포함하고, 필요한 'load' 열과 날짜만 남기세요:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    데이터의 형태를 확인할 수 있습니다:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. 데이터를 다음 범위로 스케일링하세요: (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. 원본 데이터와 스케일링된 데이터를 시각화하세요:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![원본](../../../../translated_images/ko/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/ko/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. 스케일링된 데이터를 조정했으니 이제 테스트 데이터도 스케일링할 수 있습니다:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMA 구현하기

이제 ARIMA를 구현해 보겠습니다! 이제 `statsmodels` 앞서 설치한 라이브러리를 사용합니다.

이제 몇 단계를 따라야 합니다

   1. 다음을 호출해 모델을 정의하세요: `SARIMAX()` 모델 매개변수인 p, d, q와 P, D, Q 값을 전달합니다.
   2. fit을 호출해 훈련 데이터에 사용할 모델을 준비합니다() 함수입니다.
   3. 다음 함수를 호출해 예측을 수행하고 `forecast()` 단계 수를 지정합니다 (예측할 `horizon`) 값입니다.

> 🎓 이 모든 매개변수는 무엇을 위한 것일까요? ARIMA 모델에는 시계열의 주요 특성인 계절성, 추세, 잡음을 모델링하는 데 도움이 되는 매개변수가 3개 있습니다. 다음과 같습니다:

`p`: 모델의 자기회귀 부분과 관련된 매개변수이며, 여기에 포함되는 것은 <em>과거</em> 값입니다.
`d`: 모델의 적분 부분과 관련된 매개변수이며, 적용할 <em>차분</em> (🎓 차분을 기억하시나요 👆?) 의 양에 영향을 줍니다.
`q`: 모델의 이동 평균 부분과 관련된 매개변수입니다.

> 참고: 이 데이터처럼 계절성이 있는 데이터에는 계절 ARIMA 모델을 사용합니다 (SARIMA). 이 경우 다음과 같은 매개변수 집합을 추가로 사용해야 합니다: `P`, `D`, 그리고 `Q` 이 매개변수들은 다음과 같은 관계를 설명합니다: `p`, `d`, 그리고 `q`. 단, 모델의 계절 구성 요소에 해당합니다.

1. 먼저 원하는 예측 범위 값을 설정하세요. 3시간으로 해 보겠습니다:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMA 모델의 매개변수에 가장 적합한 값을 선택하는 일은 다소 주관적이고 시간이 많이 걸려 어려울 수 있습니다. 다음을 사용하는 방법을 고려해 볼 수 있습니다: `auto_arima()` 함수( [`pyramid` 라이브러리의](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. 일단은 직접 몇 가지 값을 선택해 좋은 모델을 찾아보세요.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    결과 테이블이 출력됩니다.

첫 번째 모델을 만들었습니다! 이제 모델을 평가할 방법을 찾아야 합니다.

### 모델 평가하기

위 요약은 훈련 데이터에 대한 적합 결과를 보여 줍니다. 모델이 이후 시간대의 값을 얼마나 잘 예측하는지 확인하려면 다음을 사용하세요: **순차 예측 평가**. 아래 반복문은 최근 시간별 측정값 720개에 모델을 적합하고, 해당 부하를 확인하기 전에 다음 3시간을 예측합니다.

각 예측 후 새로 관측된 부하 중 첫 번째 값만 추가하고 가장 오래된 측정값을 제거합니다. 다음 예측은 3시간이 아니라 한 시간 뒤부터 시작합니다. 이렇게 하면 훈련 구간의 크기는 동일하게 유지되지만, 매 단계마다 모델을 다시 적합하는 데 시간이 걸립니다.

1. 먼저 HORIZON의 각 단계에 해당하는 테스트 데이터 포인트를 만듭니다.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | 부하 | 부하+1 | 부하+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. 테스트 데이터 길이만큼 반복하는 슬라이딩 윈도우 방식으로 테스트 데이터를 예측하세요:

    ```python
    %%time
    training_window = 720 # dedicate 30 days (720 hours) for training

    train_ts = train['load']
    test_ts = test_shifted

    history = [x for x in train_ts]
    history = history[(-training_window):]

    predictions = list()

    order = (2, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    for t in range(test_ts.shape[0]):
        model = SARIMAX(endog=history, order=order, seasonal_order=seasonal_order)
        model_fit = model.fit()
        yhat = model_fit.forecast(steps = HORIZON)
        predictions.append(yhat)
        obs = list(test_ts.iloc[t])
        # move the training window
        history.append(obs[0])
        history.pop(0)
        print(test_ts.index[t])
        print(t+1, ': predicted =', yhat, 'expected =', obs)
    ```

    훈련이 진행되는 모습을 확인할 수 있습니다:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. 예측값을 실제 부하와 비교하세요:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    출력
    |     |            | 타임스탬프 | 시간   | 예측값 | 실제값   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### 모델 정확도 확인하기

모든 예측값에 대한 평균 절대 백분율 오차를 계산해 모델의 정확도를 확인하세요 (MAPE) 입니다.

> **🧮 수식 보기**
>
> ![MAPE](../../../../translated_images/ko/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) 는 위 수식에서 정의한 비율로 예측 정확도를 나타내는 데 사용됩니다. 실제<sub>t</sub> 값과 예측된<sub>t</sub> 값의 차이를 실제<sub>t</sub>값으로 나눕니다. “이 계산에서 절댓값을 취한 값을 예측 시점마다 합산한 다음, 적합된 포인트 수 n으로 나눕니다.” [위키백과](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. 수식을 코드로 표현하세요:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. 한 단계의 MAPE를 계산하세요:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    한 단계 예측 MAPE: 0.5570581332313952 %

1. 다단계 예측 MAPE를 출력하세요:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPE가 낮을수록 좋습니다. 기준값으로 각 예측에서 세 시간 모두에 대해 마지막으로 관측한 부하를 예측해 보세요. 동일한 테스트 시간대의 모델 오차와 예측 범위별로 비교하세요.

1. 하지만 언제나 그렇듯, 이런 정확도 측정값은 시각화하면 더 쉽게 이해할 수 있으므로 그래프로 그려 보겠습니다:

    ```python
    if(HORIZON == 1):
        ## Plotting single step forecast
        eval_df.plot(x='timestamp', y=['actual', 'prediction'], style=['r', 'b'], figsize=(15, 8))

    else:
        ## Plotting multi step forecast
        plot_df = eval_df[(eval_df.h=='t+1')][['timestamp', 'actual']]
        for t in range(1, HORIZON+1):
            plot_df['t+'+str(t)] = eval_df[(eval_df.h=='t+'+str(t))]['prediction'].values

        fig = plt.figure(figsize=(15, 8))
        ax = fig.add_subplot(111)
        ax.plot(plot_df['timestamp'], plot_df['actual'], color='red', linewidth=4.0)
        for t in range(1, HORIZON+1):
            x = plot_df['timestamp'][(t-1):]
            y = plot_df['t+'+str(t)][0:len(x)]
            ax.plot(x, y, color='blue', linewidth=4*math.pow(.9,t), alpha=math.pow(0.8,t))

        ax.legend(loc='best')

    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![시계열 모델](../../../../translated_images/ko/accuracy.2c47fe1bf15f44b3.webp)

예측값은 어느 구간에서 부하를 잘 따라가며, 어느 구간에서 최고점을 놓치나요?

---

## 🚀도전 과제

시계열 모델의 정확도를 테스트하는 방법을 자세히 알아보세요. 이 강의에서는 MAPE를 다루었지만, 다른 방법도 사용할 수 있을까요? 조사해 주석을 달아 보세요. 도움이 되는 문서를 다음에서 확인할 수 있습니다: [여기](https://otexts.com/fpp2/accuracy.html)

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## 복습 및 자기 주도 학습

이 강의에서는 ARIMA를 사용한 시계열 예측의 기본적인 내용만 다룹니다. 지식을 더 깊이 쌓으려면 시간을 내어 [이 저장소](https://microsoft.github.io/forecasting/) 와 다양한 모델 유형을 살펴보며 시계열 모델을 구축하는 다른 방법을 알아보세요.

## 과제

[새로운 ARIMA 모델](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->