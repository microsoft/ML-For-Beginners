# 서포트 벡터 회귀기를 이용한 시계열 예측

이전 수업에서는 ARIMA 모델을 사용해 시계열을 예측하는 방법을 배웠습니다. 이제 연속형 데이터를 예측하는 회귀 모델인 서포트 벡터 회귀기 모델을 살펴보겠습니다.

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## 소개

이번 수업에서는 다음을 사용해 모델을 구축하는 구체적인 방법을 알아봅니다 [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) 회귀에 사용하는, 즉 **SVR: 서포트 벡터 회귀기**. 

### 시계열에서의 SVR [^1]

시계열 예측에서 SVR이 중요한 이유를 이해하기 전에 알아야 할 중요한 개념을 살펴보겠습니다.

- **회귀:** 주어진 입력값으로부터 연속적인 값을 예측하는 지도 학습 기법입니다. 핵심은 곡선을 맞추는 것입니다 (또는 직선을) 특성 공간의 가능한 한 많은 데이터 포인트를 포함하도록 맞춥니다. [여기를 클릭하세요](https://en.wikipedia.org/wiki/Regression_analysis) 자세한 내용을 확인할 수 있습니다.
- **서포트 벡터 머신 (SVM):** 분류, 회귀 및 이상치 탐지에 사용되는 지도 머신러닝 모델의 한 유형입니다. 이 모델은 특성 공간의 초평면입니다. 분류에서는 경계로, 회귀에서는 최적 적합선으로 작동합니다. SVM에서는 일반적으로 커널 함수를 사용해 데이터 세트를 더 높은 차원의 공간으로 변환하므로 데이터를 쉽게 분리할 수 있습니다. [여기를 클릭하세요](https://en.wikipedia.org/wiki/Support-vector_machine) SVM에 대한 자세한 내용을 확인할 수 있습니다.
- **서포트 벡터 회귀기 (SVR):** 최적 적합선을 찾는 SVM의 한 유형입니다 (SVM에서 초평면에 해당하는 선으로) 가능한 한 많은 데이터 포인트를 포함합니다.

### 왜 SVR인가요? [^1]

지난 수업에서는 시계열 데이터를 예측하는 데 매우 효과적인 통계적 선형 방법인 ARIMA를 배웠습니다. 하지만 많은 경우 시계열 데이터에는 <em>비선형성</em>, 이 있어 선형 모델로는 표현할 수 없습니다. 이러한 경우 회귀 작업에서 데이터의 비선형성을 고려하는 SVM의 능력 덕분에 SVR은 시계열 예측에 효과적입니다.

## 실습 - SVR 모델 구축하기

데이터 준비의 처음 몇 단계는 이전 수업에서 다룬 [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

이번 수업의 [_/작업_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) 폴더를 열고 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) 파일을 찾으세요.[^2]

1. 노트북을 실행하고 필요한 라이브러리를 가져옵니다:  [^2]

   ```python
   import sys
   sys.path.append('../../')
   ```

   ```python
   import os
   import warnings
   import matplotlib.pyplot as plt
   import numpy as np
   import pandas as pd
   import datetime as dt
   import math
   
   from sklearn.svm import SVR
   from sklearn.preprocessing import MinMaxScaler
   from common.utils import load_data, mape
   ```

2. 다음에서 데이터를 불러와 `/data/energy.csv` 파일을 Pandas 데이터프레임에 저장하고 살펴봅니다:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. 2012년 1월부터 2014년 12월까지 사용 가능한 에너지 데이터를 모두 그래프로 표시합니다: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![전체 데이터](../../../../translated_images/ko/full-data.a82ec9957e580e97.webp)

   이제 SVR 모델을 구축해 보겠습니다.

### 학습 및 테스트 데이터 세트 만들기

입력 윈도우를 만들기 전에 시간 순서에 따라 시간별 측정값을 나눕니다. 앞선 측정값으로 학습하고 이후 측정값으로 테스트합니다. 분할 전에 측정값을 섞으면 예측을 수행했을 시점에는 아직 미래였던 날짜의 데이터까지 모델이 학습할 수 있습니다. [^2]

1. 2014년 11월 1일부터 12월 29일까지를 학습에 사용합니다. 마지막 48시간인 12월 30일과 31일은 테스트용으로 남겨 둡니다: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. 차이를 시각화합니다: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![학습 및 테스트 데이터](../../../../translated_images/ko/train-test.ead0cecbfc341921.webp)



### 학습용 데이터 준비하기

이제 데이터를 필터링하고 스케일링하여 학습용으로 준비해야 합니다. 필요한 기간과 열만 포함하도록 데이터 세트를 필터링하고, 데이터가 0과 1 사이의 범위에 놓이도록 스케일링합니다.

1. 원본 데이터 세트에서 앞서 언급한 각 세트의 기간만 포함하고, 필요한 'load' 열과 날짜만 남깁니다: [^2]

   ```python
   train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
   test = energy.copy()[energy.index >= test_start_dt][['load']]
   
   print('Training data shape: ', train.shape)
   print('Test data shape: ', test.shape)
   ```

   ```output
   Training data shape:  (1416, 1)
   Test data shape:  (48, 1)
   ```
   
2. 학습 데이터를 다음 범위로 스케일링합니다 (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. 이제 테스트 데이터를 스케일링합니다: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### 타임스텝이 있는 데이터 만들기 [^1]

SVR에서는 입력 데이터의 형태를 다음과 같이 변환합니다 `[batch, timesteps]`. 따라서 기존 데이터를 다음과 같이 재구성합니다 `train_data` 그리고 `test_data` 타임스텝을 나타내는 새로운 차원이 있도록 합니다. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

이 예시에서는 다음을 사용합니다 `timesteps = 5`. 따라서 모델의 입력은 처음 4개 타임스텝의 데이터이고, 출력은 5번째 타임스텝의 데이터입니다.

```python
timesteps=5
```

중첩된 리스트 컴프리헨션을 사용해 학습 데이터를 2D 텐서로 변환합니다:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

테스트 데이터를 2D 텐서로 변환합니다:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 학습 및 테스트 데이터에서 입력과 출력을 선택합니다:

```python
x_train, y_train = train_data_timesteps[:,:timesteps-1],train_data_timesteps[:,[timesteps-1]]
x_test, y_test = test_data_timesteps[:,:timesteps-1],test_data_timesteps[:,[timesteps-1]]

print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)
```

```output
(1412, 4) (1412, 1)
(44, 4) (44, 1)
```

### SVR 구현하기 [^1]

이제 SVR을 구현할 차례입니다. 이 구현에 대해 자세히 알아보려면 다음을 참조하세요 [이 문서](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). 구현은 다음 단계를 따릅니다:

  1. 다음을 호출해 모델을 정의합니다 `SVR()` 그리고 모델 하이퍼파라미터인 kernel, gamma, c, epsilon을 전달합니다
  2. 다음을 호출해 학습 데이터에 맞게 모델을 준비합니다 `fit()` 함수
  3. 다음을 호출해 예측을 수행합니다 `predict()` 함수

이제 SVR 모델을 만듭니다. 여기서는 다음을 사용합니다 [RBF 커널](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), 하이퍼파라미터 gamma, C, epsilon은 각각 0.5, 10, 0.05로 설정합니다.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### 학습 데이터로 모델 학습하기 [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### 모델 예측 수행하기 [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` 에는 적합값, 즉 모델이 학습한 것과 동일한 윈도우에 대한 예측값이 들어 있습니다. `y_test_pred` 에는 서로 다른 44개의 1시간 앞 예측값이 들어 있습니다. 각 예측은 앞선 4개의 <strong>관측된</strong> 부하값을 사용하므로, 하나의 44시간 예측이 아닙니다.

### 모델 평가하기 [^1]

평가를 위해 먼저 데이터를 원래 스케일로 되돌립니다. 그런 다음 원본 및 예측 시계열을 그래프로 그리고 MAPE 결과도 출력해 성능을 확인합니다.

예측 출력값과 원본 출력값을 스케일링합니다:

```python
# Scaling the predictions
y_train_pred = scaler.inverse_transform(y_train_pred)
y_test_pred = scaler.inverse_transform(y_test_pred)

print(len(y_train_pred), len(y_test_pred))
```

```python
# Scaling the original values
y_train = scaler.inverse_transform(y_train)
y_test = scaler.inverse_transform(y_test)

print(len(y_train), len(y_test))
```

#### 학습 및 테스트 데이터에서 모델 성능 확인하기 [^1]

그래프의 x축에 표시할 타임스탬프를 데이터 세트에서 가져옵니다. 첫 번째 출력값의 입력으로 처음 ```timesteps-1``` 개 값을 사용하므로, 출력값의 타임스탬프는 그 이후부터 시작합니다.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

학습 데이터의 예측값을 그래프로 표시합니다:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![학습 데이터 예측값](../../../../translated_images/ko/train-data-predict.3c4ef4e78553104f.webp)

학습 데이터의 MAPE 출력

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

테스트 데이터의 예측값을 그래프로 표시합니다

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![테스트 데이터 예측값](../../../../translated_images/ko/test-data-predict.8afc47ee7e52874f.webp)

테스트 데이터의 MAPE 출력

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

가장 최근 부하값을 예측값으로 사용해도 성능이 같을까요? 각 테스트 윈도우에서 네 번째 부하값으로 다섯 번째 부하값을 예측합니다. 동일한 44개 테스트 시간에 대해 이 기준선의 MAPE와 SVR의 MAPE를 원래 부하 단위로 비교합니다.

### 전체 데이터 세트에서 모델 성능 확인하기 [^1]

```python
# Extracting load values as numpy array
data = energy.copy().values

# Scaling
data = scaler.transform(data)

# Transforming to 2D tensor as per model input requirement
data_timesteps=np.array([[j for j in data[i:i+timesteps]] for i in range(0,len(data)-timesteps+1)])[:,:,0]
print("Tensor shape: ", data_timesteps.shape)

# Selecting inputs and outputs from data
X, Y = data_timesteps[:,:timesteps-1],data_timesteps[:,[timesteps-1]]
print("X shape: ", X.shape,"\nY shape: ", Y.shape)
```

```output
Tensor shape:  (26300, 5)
X shape:  (26300, 4) 
Y shape:  (26300, 1)
```

```python
# Make model predictions
Y_pred = model.predict(X).reshape(-1,1)

# Inverse scale and reshape
Y_pred = scaler.inverse_transform(Y_pred)
Y = scaler.inverse_transform(Y)
```

```python
plt.figure(figsize=(30,8))
plt.plot(Y, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(Y_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![전체 데이터 예측값](../../../../translated_images/ko/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



전체 시계열 그래프를 보면 모델이 부하 변화를 놓치는 기간을 확인할 수 있습니다. MAPE에는 학습 데이터가 포함되므로, 이후 시간에 대한 예측 성능은 별도의 테스트 점수로 판단하세요.

---

## 🚀도전 과제

- 설정을 달리해 보려면 학습 기간의 마지막 부분을 검증용으로 따로 떼어 둡니다. 앞부분으로 학습한 뒤 검증 시간대를 사용해 gamma, C, epsilon을 선택합니다. 설정을 선택한 후 최종 확인을 위해 테스트 기간은 그대로 남겨 둡니다. [이 하이퍼파라미터에 대해 자세히 알아보기](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- 모델에 여러 커널 함수를 사용해 보고 데이터 세트에서의 성능을 분석해 보세요. 유용한 문서를 다음에서 확인할 수 있습니다 [여기](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- 다음의 값을 다양하게 설정해 보세요 `timesteps` 모델이 예측을 위해 과거 몇 개의 시점을 참고할지 정합니다.

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## 복습 및 자기 주도 학습

이번 수업에서는 시계열 예측에 SVR을 적용하는 방법을 소개했습니다. SVR에 대해 자세히 알아보려면 다음을 참조하세요 [이 블로그](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). 이 [scikit-learn 문서](https://scikit-learn.org/stable/modules/svm.html) 에서는 일반적인 SVM에 대해 더 자세히 설명하며, [SVR과](https://scikit-learn.org/stable/modules/svm.html#regression) 다음과 같은 기타 구현 세부 정보도 다룹니다. [커널 함수](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) 및 해당 함수의 매개변수를 확인할 수 있습니다.

## 과제

[새로운 SVR 모델](assignment.md)



## 크레딧


[^1]: 이 섹션의 텍스트, 코드 및 출력은 다음 기여자가 제공했습니다 [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: 이 섹션의 텍스트, 코드 및 출력은 다음에서 가져왔습니다 [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->