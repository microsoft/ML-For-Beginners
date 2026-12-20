# ARIMA ਨਾਲ ਟਾਈਮ ਸੀਰੀਜ਼ ਦੀ ਭਵਿੱਖਬਾਣੀ

ਪਿਛਲੇ ਪਾਠ ਵਿੱਚ, ਤੁਸੀਂ ਟਾਈਮ ਸੀਰੀਜ਼ ਦੀ ਭਵਿੱਖਬਾਣੀ ਬਾਰੇ ਕੁਝ ਸਿੱਖਿਆ ਸੀ ਅਤੇ ਇੱਕ ਡਾਟਾਸੈੱਟ ਲੋਡ ਕੀਤਾ ਸੀ, ਜੋ ਸਮੇਂ ਦੇ ਇੱਕ ਅਰਸੇ ਦੌਰਾਨ ਬਿਜਲੀ ਦੇ ਲੋਡ ਵਿੱਚ ਉਤਾਰ-ਚੜ੍ਹਾਅ ਦਿਖਾਉਂਦਾ ਹੈ।

[![ARIMA ਦੀ ਜਾਣ-ਪਛਾਣ](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 ਵੀਡੀਓ ਦੇਖਣ ਲਈ ਉੱਪਰ ਦਿੱਤੀ ਤਸਵੀਰ 'ਤੇ ਕਲਿੱਕ ਕਰੋ: ARIMA ਮਾਡਲਾਂ ਦੀ ਸੰਖੇਪ ਜਾਣ-ਪਛਾਣ। ਉਦਾਹਰਨ R ਵਿੱਚ ਕੀਤੀ ਗਈ ਹੈ, ਪਰ ਸੰਕਲਪ ਸਰਬਵਿਆਪੀ ਹਨ।

## [ਪਾਠ ਤੋਂ ਪਹਿਲਾਂ ਦੀ ਕਵਿਜ਼](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## ਜਾਣ-ਪਛਾਣ

ਇਸ ਪਾਠ ਵਿੱਚ, ਤੁਸੀਂ ਮਾਡਲ ਬਣਾਉਣ ਦਾ ਇੱਕ ਖ਼ਾਸ ਤਰੀਕਾ ਜਾਣੋਗੇ [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA ਮਾਡਲ ਖ਼ਾਸ ਤੌਰ 'ਤੇ ਉਹਨਾਂ ਡਾਟਾ ਨਾਲ ਫਿੱਟ ਕਰਨ ਲਈ ਢੁੱਕਵੇਂ ਹਨ ਜੋ [ਗੈਰ-ਸਟੇਸ਼ਨਰੀ](https://wikipedia.org/wiki/Stationary_process).

## ਆਮ ਧਾਰਨਾਵਾਂ

ARIMA ਨਾਲ ਕੰਮ ਕਰਨ ਲਈ ਤੁਹਾਨੂੰ ਕੁਝ ਧਾਰਨਾਵਾਂ ਬਾਰੇ ਜਾਣਨ ਦੀ ਲੋੜ ਹੈ:

- 🎓 **ਸਟੇਸ਼ਨੈਰਿਟੀ**. ਅੰਕੜਾ-ਵਿਗਿਆਨਕ ਸੰਦਰਭ ਵਿੱਚ, ਸਟੇਸ਼ਨੈਰਿਟੀ ਉਸ ਡਾਟਾ ਨੂੰ ਕਹਿੰਦੀ ਹੈ ਜਿਸਦੀ ਵੰਡ ਸਮੇਂ ਵਿੱਚ ਅੱਗੇ-ਪਿੱਛੇ ਕਰਨ ਨਾਲ ਨਹੀਂ ਬਦਲਦੀ। ਇਸ ਲਈ, ਗੈਰ-ਸਟੇਸ਼ਨਰੀ ਡਾਟਾ ਰੁਝਾਨਾਂ ਕਾਰਨ ਉਤਾਰ-ਚੜ੍ਹਾਅ ਦਿਖਾਉਂਦਾ ਹੈ, ਜਿਨ੍ਹਾਂ ਨੂੰ ਵਿਸ਼ਲੇਸ਼ਣ ਕਰਨ ਲਈ ਬਦਲਣਾ ਲਾਜ਼ਮੀ ਹੁੰਦਾ ਹੈ। ਉਦਾਹਰਨ ਲਈ, ਮੌਸਮੀਅਤ ਡਾਟਾ ਵਿੱਚ ਉਤਾਰ-ਚੜ੍ਹਾਅ ਲਿਆ ਸਕਦੀ ਹੈ ਅਤੇ ਇਸਨੂੰ 'ਮੌਸਮੀ ਅੰਤਰਕਰਨ' ਦੀ ਪ੍ਰਕਿਰਿਆ ਨਾਲ ਹਟਾਇਆ ਜਾ ਸਕਦਾ ਹੈ।

- 🎓 **[ਅੰਤਰਕਰਨ](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. ਅੰਕੜਾ-ਵਿਗਿਆਨਕ ਸੰਦਰਭ ਵਿੱਚ, ਡਾਟਾ ਦਾ ਅੰਤਰਕਰਨ ਗੈਰ-ਸਟੇਸ਼ਨਰੀ ਡਾਟਾ ਨੂੰ ਇਸਦੇ ਗੈਰ-ਸਥਿਰ ਰੁਝਾਨ ਨੂੰ ਹਟਾ ਕੇ ਸਟੇਸ਼ਨਰੀ ਬਣਾਉਣ ਦੀ ਪ੍ਰਕਿਰਿਆ ਹੈ। "ਅੰਤਰਕਰਨ ਟਾਈਮ ਸੀਰੀਜ਼ ਦੇ ਪੱਧਰ ਵਿੱਚ ਹੋਣ ਵਾਲੀਆਂ ਤਬਦੀਲੀਆਂ ਨੂੰ ਹਟਾਉਂਦਾ ਹੈ, ਰੁਝਾਨ ਅਤੇ ਮੌਸਮੀਅਤ ਨੂੰ ਖ਼ਤਮ ਕਰਦਾ ਹੈ ਅਤੇ ਇਸ ਤਰ੍ਹਾਂ ਟਾਈਮ ਸੀਰੀਜ਼ ਦੇ ਔਸਤ ਨੂੰ ਸਥਿਰ ਕਰਦਾ ਹੈ।" [Shixiong ਆਦਿ ਦਾ ਪੇਪਰ](https://arxiv.org/abs/1904.07632)

## ਟਾਈਮ ਸੀਰੀਜ਼ ਦੇ ਸੰਦਰਭ ਵਿੱਚ ARIMA

ਆਓ ARIMA ਦੇ ਹਿੱਸਿਆਂ ਨੂੰ ਸਮਝੀਏ, ਤਾਂ ਜੋ ਇਹ ਜਾਣ ਸਕੀਏ ਕਿ ਇਹ ਟਾਈਮ ਸੀਰੀਜ਼ ਦਾ ਮਾਡਲ ਬਣਾਉਣ ਅਤੇ ਇਸ ਬਾਰੇ ਭਵਿੱਖਬਾਣੀਆਂ ਕਰਨ ਵਿੱਚ ਕਿਵੇਂ ਮਦਦ ਕਰਦਾ ਹੈ।

- **AR - ਆਟੋਰੀਗ੍ਰੈਸਿਵ ਲਈ**. ਆਟੋਰੀਗ੍ਰੈਸਿਵ ਮਾਡਲ, ਜਿਵੇਂ ਕਿ ਨਾਮ ਤੋਂ ਪਤਾ ਲੱਗਦਾ ਹੈ, ਤੁਹਾਡੇ ਡਾਟਾ ਦੇ ਪਿਛਲੇ ਮੁੱਲਾਂ ਦਾ ਵਿਸ਼ਲੇਸ਼ਣ ਕਰਨ ਅਤੇ ਉਨ੍ਹਾਂ ਬਾਰੇ ਧਾਰਨਾਵਾਂ ਬਣਾਉਣ ਲਈ ਸਮੇਂ ਵਿੱਚ 'ਪਿੱਛੇ' ਵੇਖਦੇ ਹਨ। ਇਨ੍ਹਾਂ ਪਿਛਲੇ ਮੁੱਲਾਂ ਨੂੰ 'ਲੈਗ' ਕਿਹਾ ਜਾਂਦਾ ਹੈ। ਇਸਦੀ ਇੱਕ ਉਦਾਹਰਨ ਪੈਨਸਿਲਾਂ ਦੀ ਮਹੀਨਾਵਾਰ ਵਿਕਰੀ ਦਿਖਾਉਣ ਵਾਲਾ ਡਾਟਾ ਹੈ। ਹਰ ਮਹੀਨੇ ਦੀ ਕੁੱਲ ਵਿਕਰੀ ਨੂੰ ਡਾਟਾਸੈੱਟ ਵਿੱਚ ਇੱਕ 'ਬਦਲਦਾ ਚਲ' ਮੰਨਿਆ ਜਾਵੇਗਾ। ਇਹ ਮਾਡਲ ਇਸ ਤਰ੍ਹਾਂ ਬਣਾਇਆ ਜਾਂਦਾ ਹੈ ਕਿ "ਦਿਲਚਸਪੀ ਵਾਲੇ ਬਦਲਦੇ ਚਲ ਨੂੰ ਉਸਦੇ ਆਪਣੇ ਪਿਛਲੇ ਲੈਗ ਮੁੱਲਾਂ ਉੱਤੇ ਰਿਗ੍ਰੈੱਸ ਕੀਤਾ ਜਾਂਦਾ ਹੈ (ਅਰਥਾਤ, ਪਿਛਲੇ) ਮੁੱਲਾਂ ਉੱਤੇ।" [ਵਿਕੀਪੀਡੀਆ](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I - ਇੰਟੀਗ੍ਰੇਟਿਡ ਲਈ**. ਇਸੇ ਤਰ੍ਹਾਂ ਦੇ 'ARMA' ਮਾਡਲਾਂ ਦੇ ਉਲਟ, ARIMA ਵਿੱਚ 'I' ਇਸਦੇ *[ਇੰਟੀਗ੍ਰੇਟਿਡ](https://wikipedia.org/wiki/Order_of_integration)* ਪੱਖ ਨੂੰ ਦਰਸਾਉਂਦਾ ਹੈ। ਜਦੋਂ ਗੈਰ-ਸਟੇਸ਼ਨੈਰਿਟੀ ਨੂੰ ਖ਼ਤਮ ਕਰਨ ਲਈ ਅੰਤਰਕਰਨ ਦੇ ਕਦਮ ਲਾਗੂ ਕੀਤੇ ਜਾਂਦੇ ਹਨ, ਤਾਂ ਡਾਟਾ 'ਇੰਟੀਗ੍ਰੇਟਿਡ' ਹੁੰਦਾ ਹੈ।

- **MA - ਮੂਵਿੰਗ ਐਵਰੇਜ ਲਈ**. ਇਸ ਮਾਡਲ ਦਾ [ਮੂਵਿੰਗ ਐਵਰੇਜ](https://wikipedia.org/wiki/Moving-average_model) ਪੱਖ ਉਸ ਆਉਟਪੁੱਟ ਚਲ ਨੂੰ ਦਰਸਾਉਂਦਾ ਹੈ ਜੋ ਲੈਗਾਂ ਦੇ ਮੌਜੂਦਾ ਅਤੇ ਪਿਛਲੇ ਮੁੱਲਾਂ ਨੂੰ ਦੇਖ ਕੇ ਨਿਰਧਾਰਤ ਕੀਤਾ ਜਾਂਦਾ ਹੈ।

ਸੰਖੇਪ ਵਿੱਚ: ARIMA ਦੀ ਵਰਤੋਂ ਟਾਈਮ ਸੀਰੀਜ਼ ਡਾਟਾ ਦੇ ਵਿਸ਼ੇਸ਼ ਰੂਪ ਨਾਲ ਜਿੰਨਾ ਸੰਭਵ ਹੋ ਸਕੇ ਨੇੜਿਓਂ ਮੇਲ ਖਾਂਦਾ ਮਾਡਲ ਬਣਾਉਣ ਲਈ ਕੀਤੀ ਜਾਂਦੀ ਹੈ।

## ਅਭਿਆਸ - ARIMA ਮਾਡਲ ਬਣਾਓ

ਇਸ ਪਾਠ ਵਿੱਚ [_/ਵਰਕਿੰਗ_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) ਫੋਲਡਰ ਖੋਲ੍ਹੋ ਅਤੇ [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) ਫ਼ਾਈਲ ਲੱਭੋ।

1. ਨੋਟਬੁੱਕ ਚਲਾਓ ਤਾਂ ਜੋ `statsmodels` Python ਲਾਇਬ੍ਰੇਰੀ ਲੋਡ ਹੋ ਜਾਵੇ; ARIMA ਮਾਡਲਾਂ ਲਈ ਤੁਹਾਨੂੰ ਇਸਦੀ ਲੋੜ ਪਵੇਗੀ।

1. ਲੋੜੀਂਦੀਆਂ ਲਾਇਬ੍ਰੇਰੀਆਂ ਲੋਡ ਕਰੋ

1. ਹੁਣ, ਡਾਟਾ ਦੀ ਪਲਾਟਿੰਗ ਲਈ ਹੋਰ ਕਈ ਲਾਭਦਾਇਕ ਲਾਇਬ੍ਰੇਰੀਆਂ ਲੋਡ ਕਰੋ:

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

1. ਇਸ `/data/energy.csv` ਫ਼ਾਈਲ ਤੋਂ ਡਾਟਾ ਲੋਡ ਕਰਕੇ Pandas ਡਾਟਾਫ੍ਰੇਮ ਵਿੱਚ ਰੱਖੋ ਅਤੇ ਇਸਨੂੰ ਵੇਖੋ:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. ਜਨਵਰੀ 2012 ਤੋਂ ਦਸੰਬਰ 2014 ਤੱਕ ਦਾ ਸਾਰਾ ਉਪਲਬਧ ਊਰਜਾ ਡਾਟਾ ਪਲਾਟ ਕਰੋ। ਕੋਈ ਹੈਰਾਨੀ ਨਹੀਂ ਹੋਣੀ ਚਾਹੀਦੀ, ਕਿਉਂਕਿ ਅਸੀਂ ਇਹ ਡਾਟਾ ਪਿਛਲੇ ਪਾਠ ਵਿੱਚ ਵੇਖਿਆ ਸੀ:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ਹੁਣ, ਆਓ ਇੱਕ ਮਾਡਲ ਬਣਾਈਏ!

### ਸਿਖਲਾਈ ਅਤੇ ਜਾਂਚ ਡਾਟਾਸੈੱਟ ਬਣਾਓ

ਘੰਟਾਵਾਰ ਰੀਡਿੰਗਾਂ ਨੂੰ ਸਮੇਂ ਅਨੁਸਾਰ ਵੰਡੋ, ਬਿਨਾਂ ਉਨ੍ਹਾਂ ਨੂੰ ਸ਼ਫ਼ਲ ਕੀਤੇ। ਸਿਖਲਾਈ ਲਈ ਪਹਿਲਾਂ ਦੀਆਂ ਰੀਡਿੰਗਾਂ ਨਾਲ ਸ਼ੁਰੂ ਕਰੋ, ਫਿਰ ਭਵਿੱਖਬਾਣੀਆਂ ਦੀ ਤੁਲਨਾ ਬਾਅਦ ਦੀਆਂ ਉਨ੍ਹਾਂ ਰੀਡਿੰਗਾਂ ਨਾਲ ਕਰੋ ਜੋ ਹਰ ਭਵਿੱਖਬਾਣੀ ਕੀਤੇ ਜਾਣ ਵੇਲੇ ਹਾਲੇ ਉਪਲਬਧ ਨਹੀਂ ਸਨ।

1. ਸਿਖਲਾਈ ਲਈ 1 ਨਵੰਬਰ ਤੋਂ 29 ਦਸੰਬਰ 2014 ਤੱਕ ਦਾ ਡਾਟਾ ਵਰਤੋ। ਜਾਂਚ ਲਈ ਆਖ਼ਰੀ 48 ਘੰਟੇ, 30 ਅਤੇ 31 ਦਸੰਬਰ, ਰੱਖੋ:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. ਅੰਤਰਾਂ ਨੂੰ ਦ੍ਰਿਸ਼ਮਾਨ ਕਰੋ:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![ਸਿਖਲਾਈ ਅਤੇ ਜਾਂਚ ਡਾਟਾ](../../../../translated_images/pa/train-test.8928d14e5b91fc94.webp)

### ਸਿਖਲਾਈ ਲਈ ਡਾਟਾ ਤਿਆਰ ਕਰੋ

ਹੁਣ, ਤੁਹਾਨੂੰ ਡਾਟਾ ਦੀ ਫਿਲਟਰਿੰਗ ਅਤੇ ਸਕੇਲਿੰਗ ਕਰਕੇ ਸਿਖਲਾਈ ਲਈ ਇਸਨੂੰ ਤਿਆਰ ਕਰਨਾ ਹੈ। ਡਾਟਾਸੈੱਟ ਨੂੰ ਸਿਰਫ਼ ਲੋੜੀਂਦੇ ਸਮੇਂ-ਅੰਤਰਾਲਾਂ ਅਤੇ ਕਾਲਮਾਂ ਤੱਕ ਸੀਮਿਤ ਕਰਨ ਲਈ ਫਿਲਟਰ ਕਰੋ, ਅਤੇ ਇਹ ਯਕੀਨੀ ਬਣਾਉਣ ਲਈ ਸਕੇਲ ਕਰੋ ਕਿ ਡਾਟਾ 0,1 ਦੇ ਅੰਤਰਾਲ ਵਿੱਚ ਦਰਸਾਇਆ ਜਾਵੇ।

1. ਮੂਲ ਡਾਟਾਸੈੱਟ ਨੂੰ ਫਿਲਟਰ ਕਰਕੇ ਹਰ ਸੈੱਟ ਲਈ ਸਿਰਫ਼ ਉੱਪਰ ਦੱਸੇ ਸਮੇਂ-ਅੰਤਰਾਲ ਅਤੇ ਲੋੜੀਂਦਾ 'load' ਕਾਲਮ ਤੇ ਤਾਰੀਖ ਸ਼ਾਮਲ ਕਰੋ:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    ਤੁਸੀਂ ਡਾਟਾ ਦਾ ਆਕਾਰ ਵੇਖ ਸਕਦੇ ਹੋ:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. ਡਾਟਾ ਨੂੰ ਇਸ ਰੇਂਜ ਵਿੱਚ ਸਕੇਲ ਕਰੋ (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. ਮੂਲ ਅਤੇ ਸਕੇਲ ਕੀਤੇ ਡਾਟਾ ਨੂੰ ਦ੍ਰਿਸ਼ਮਾਨ ਕਰੋ:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![ਮੂਲ](../../../../translated_images/pa/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/pa/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. ਹੁਣ ਜਦੋਂ ਤੁਸੀਂ ਸਕੇਲ ਕੀਤੇ ਡਾਟਾ ਨੂੰ ਕੈਲੀਬਰੇਟ ਕਰ ਲਿਆ ਹੈ, ਤਾਂ ਤੁਸੀਂ ਜਾਂਚ ਡਾਟਾ ਸਕੇਲ ਕਰ ਸਕਦੇ ਹੋ:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMA ਲਾਗੂ ਕਰੋ

ਹੁਣ ARIMA ਲਾਗੂ ਕਰਨ ਦਾ ਸਮਾਂ ਹੈ! ਹੁਣ ਤੁਸੀਂ ਵਰਤੋਗੇ `statsmodels` ਉਹ ਲਾਇਬ੍ਰੇਰੀ ਜੋ ਤੁਸੀਂ ਪਹਿਲਾਂ ਇੰਸਟਾਲ ਕੀਤੀ ਸੀ।

ਹੁਣ ਤੁਹਾਨੂੰ ਕਈ ਕਦਮ ਅਪਣਾਉਣੇ ਹਨ

   1. ਕਾਲ ਕਰਕੇ ਮਾਡਲ ਪਰਿਭਾਸ਼ਿਤ ਕਰੋ `SARIMAX()` ਅਤੇ ਮਾਡਲ ਪੈਰਾਮੀਟਰ ਪਾਸ ਕਰੋ: p, d, ਅਤੇ q ਪੈਰਾਮੀਟਰ, ਅਤੇ P, D, ਅਤੇ Q ਪੈਰਾਮੀਟਰ।
   2. fit ਨੂੰ ਕਾਲ ਕਰਕੇ ਸਿਖਲਾਈ ਡਾਟਾ ਲਈ ਮਾਡਲ ਤਿਆਰ ਕਰੋ() ਫੰਕਸ਼ਨ।
   3. ਕਾਲ ਕਰਕੇ ਭਵਿੱਖਬਾਣੀਆਂ ਕਰੋ `forecast()` ਫੰਕਸ਼ਨ ਅਤੇ ਕਦਮਾਂ ਦੀ ਗਿਣਤੀ ਦੱਸੋ (ਜਿਨ੍ਹਾਂ ਦਾ `horizon`) ਭਵਿੱਖਬਾਣੀ ਕਰਨੀ ਹੈ।

> 🎓 ਇਹ ਸਾਰੇ ਪੈਰਾਮੀਟਰ ਕਿਸ ਲਈ ਹਨ? ARIMA ਮਾਡਲ ਵਿੱਚ 3 ਪੈਰਾਮੀਟਰ ਹੁੰਦੇ ਹਨ ਜੋ ਟਾਈਮ ਸੀਰੀਜ਼ ਦੇ ਮੁੱਖ ਪੱਖਾਂ—ਮੌਸਮੀਅਤ, ਰੁਝਾਨ ਅਤੇ ਸ਼ੋਰ—ਦਾ ਮਾਡਲ ਬਣਾਉਣ ਵਿੱਚ ਮਦਦ ਕਰਦੇ ਹਨ। ਇਹ ਪੈਰਾਮੀਟਰ ਹਨ:

`p`: ਮਾਡਲ ਦੇ ਆਟੋ-ਰੀਗ੍ਰੈਸਿਵ ਪੱਖ ਨਾਲ ਜੁੜਿਆ ਪੈਰਾਮੀਟਰ, ਜੋ ਸ਼ਾਮਲ ਕਰਦਾ ਹੈ *ਪਿਛਲੇ* ਮੁੱਲ।
`d`: ਮਾਡਲ ਦੇ ਇੰਟੀਗ੍ਰੇਟਿਡ ਹਿੱਸੇ ਨਾਲ ਜੁੜਿਆ ਪੈਰਾਮੀਟਰ, ਜੋ ਇਸ ਮਾਤਰਾ ਨੂੰ ਪ੍ਰਭਾਵਿਤ ਕਰਦਾ ਹੈ *ਅੰਤਰਕਰਨ ਦੀ* (🎓 ਅੰਤਰਕਰਨ ਯਾਦ ਹੈ 👆?) ਜੋ ਟਾਈਮ ਸੀਰੀਜ਼ 'ਤੇ ਲਾਗੂ ਕਰਨਾ ਹੈ।
`q`: ਮਾਡਲ ਦੇ ਮੂਵਿੰਗ-ਐਵਰੇਜ ਹਿੱਸੇ ਨਾਲ ਜੁੜਿਆ ਪੈਰਾਮੀਟਰ।

> ਨੋਟ: ਜੇ ਤੁਹਾਡੇ ਡਾਟਾ ਵਿੱਚ ਮੌਸਮੀ ਪੱਖ ਹੈ—ਜਿਵੇਂ ਇਸ ਡਾਟਾ ਵਿੱਚ ਹੈ—ਤਾਂ ਅਸੀਂ ਮੌਸਮੀ ARIMA ਮਾਡਲ ਵਰਤਦੇ ਹਾਂ (SARIMA). ਇਸ ਸਥਿਤੀ ਵਿੱਚ ਤੁਹਾਨੂੰ ਪੈਰਾਮੀਟਰਾਂ ਦਾ ਇੱਕ ਹੋਰ ਸੈੱਟ ਵਰਤਣਾ ਪਵੇਗਾ: `P`, `D`, ਅਤੇ `Q` ਜੋ ਉਹੀ ਸੰਬੰਧ ਦਰਸਾਉਂਦੇ ਹਨ ਜਿਵੇਂ `p`, `d`, ਅਤੇ `q`, ਪਰ ਮਾਡਲ ਦੇ ਮੌਸਮੀ ਹਿੱਸਿਆਂ ਨਾਲ ਸੰਬੰਧਿਤ ਹਨ।

1. ਪਹਿਲਾਂ ਆਪਣੀ ਪਸੰਦ ਦਾ ਹੋਰਾਈਜ਼ਨ ਮੁੱਲ ਨਿਰਧਾਰਤ ਕਰੋ। ਆਓ 3 ਘੰਟੇ ਅਜ਼ਮਾਈਏ:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMA ਮਾਡਲ ਦੇ ਪੈਰਾਮੀਟਰਾਂ ਲਈ ਸਭ ਤੋਂ ਵਧੀਆ ਮੁੱਲ ਚੁਣਨਾ ਔਖਾ ਹੋ ਸਕਦਾ ਹੈ, ਕਿਉਂਕਿ ਇਹ ਕੁਝ ਹੱਦ ਤੱਕ ਵਿਅਕਤੀਗਤ ਅਤੇ ਸਮਾਂ ਲੈਣ ਵਾਲਾ ਕੰਮ ਹੈ। ਤੁਸੀਂ ਵਰਤਣ ਬਾਰੇ ਸੋਚ ਸਕਦੇ ਹੋ `auto_arima()` ਇੱਕ ਫੰਕਸ਼ਨ, ਜੋ [`pyramid` ਲਾਇਬ੍ਰੇਰੀ ਤੋਂ ਹੈ](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. ਫਿਲਹਾਲ ਚੰਗਾ ਮਾਡਲ ਲੱਭਣ ਲਈ ਹੱਥੀਂ ਕੁਝ ਚੋਣਾਂ ਅਜ਼ਮਾਓ।

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    ਨਤੀਜਿਆਂ ਦੀ ਇੱਕ ਸਾਰਣੀ ਛਾਪੀ ਜਾਂਦੀ ਹੈ।

ਤੁਸੀਂ ਆਪਣਾ ਪਹਿਲਾ ਮਾਡਲ ਬਣਾ ਲਿਆ ਹੈ! ਹੁਣ ਸਾਨੂੰ ਇਸਦਾ ਮੁਲਾਂਕਣ ਕਰਨ ਦਾ ਤਰੀਕਾ ਲੱਭਣਾ ਹੈ।

### ਆਪਣੇ ਮਾਡਲ ਦਾ ਮੁਲਾਂਕਣ ਕਰੋ

ਉੱਪਰ ਦਿੱਤਾ ਸਾਰ ਸਿਖਲਾਈ ਡਾਟਾ ਨਾਲ ਫਿੱਟ ਕੀਤੇ ਮਾਡਲ ਦਾ ਵੇਰਵਾ ਦਿੰਦਾ ਹੈ। ਇਹ ਦੇਖਣ ਲਈ ਕਿ ਮਾਡਲ ਅਗਲੇ ਘੰਟਿਆਂ ਦੀ ਕਿੰਨੀ ਚੰਗੀ ਭਵਿੱਖਬਾਣੀ ਕਰਦਾ ਹੈ, ਵਰਤੋ **ਵਾਕ-ਫਾਰਵਰਡ ਮੁਲਾਂਕਣ**. ਹੇਠਾਂ ਦਿੱਤਾ ਲੂਪ ਸਭ ਤੋਂ ਤਾਜ਼ਾ 720 ਘੰਟਾਵਾਰ ਰੀਡਿੰਗਾਂ ਨਾਲ ਮਾਡਲ ਫਿੱਟ ਕਰਦਾ ਹੈ ਅਤੇ ਉਨ੍ਹਾਂ ਦਾ ਲੋਡ ਵੇਖਣ ਤੋਂ ਪਹਿਲਾਂ ਅਗਲੇ ਤਿੰਨ ਘੰਟਿਆਂ ਦੀ ਭਵਿੱਖਬਾਣੀ ਕਰਦਾ ਹੈ।

ਹਰ ਭਵਿੱਖਬਾਣੀ ਤੋਂ ਬਾਅਦ, ਸਿਰਫ਼ ਪਹਿਲਾ ਨਵਾਂ ਵੇਖਿਆ ਲੋਡ ਸ਼ਾਮਲ ਕਰੋ ਅਤੇ ਸਭ ਤੋਂ ਪੁਰਾਣੀ ਰੀਡਿੰਗ ਹਟਾਓ। ਅਗਲੀ ਭਵਿੱਖਬਾਣੀ ਤਿੰਨ ਘੰਟਿਆਂ ਦੀ ਬਜਾਏ ਇੱਕ ਘੰਟੇ ਬਾਅਦ ਸ਼ੁਰੂ ਹੁੰਦੀ ਹੈ। ਇਸ ਨਾਲ ਸਿਖਲਾਈ ਵਿੰਡੋ ਦਾ ਆਕਾਰ ਇੱਕੋ ਜਿਹਾ ਰਹਿੰਦਾ ਹੈ, ਹਾਲਾਂਕਿ ਹਰ ਕਦਮ 'ਤੇ ਮੁੜ ਫਿੱਟ ਕਰਨ ਵਿੱਚ ਸਮਾਂ ਲੱਗਦਾ ਹੈ।

1. ਪਹਿਲਾਂ, ਹਰ HORIZON ਕਦਮ ਲਈ ਇੱਕ ਜਾਂਚ ਡਾਟਾ ਬਿੰਦੂ ਬਣਾਓ।

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | ਲੋਡ | ਲੋਡ+1 | ਲੋਡ+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. ਜਾਂਚ ਡਾਟਾ 'ਤੇ ਇਸ ਸਲਾਈਡਿੰਗ ਵਿੰਡੋ ਤਰੀਕੇ ਨਾਲ, ਜਾਂਚ ਡਾਟਾ ਦੀ ਲੰਬਾਈ ਜਿੰਨੇ ਲੂਪ ਵਿੱਚ, ਭਵਿੱਖਬਾਣੀਆਂ ਕਰੋ:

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

    ਤੁਸੀਂ ਸਿਖਲਾਈ ਦੀ ਪ੍ਰਕਿਰਿਆ ਹੁੰਦੀ ਦੇਖ ਸਕਦੇ ਹੋ:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. ਭਵਿੱਖਬਾਣੀਆਂ ਦੀ ਅਸਲ ਲੋਡ ਨਾਲ ਤੁਲਨਾ ਕਰੋ:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    ਆਉਟਪੁੱਟ
    |     |            | ਟਾਈਮਸਟੈਂਪ | ਘੰਟਾ   | ਭਵਿੱਖਬਾਣੀ | ਅਸਲ   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### ਮਾਡਲ ਦੀ ਸ਼ੁੱਧਤਾ ਜਾਂਚੋ

ਆਪਣੇ ਮਾਡਲ ਦੀ ਔਸਤ ਅਸਲ ਪ੍ਰਤੀਸ਼ਤ ਗਲਤੀ ਦੀ ਜਾਂਚ ਕਰਕੇ ਇਸਦੀ ਸ਼ੁੱਧਤਾ ਪਰਖੋ (MAPE) ਸਾਰੀਆਂ ਭਵਿੱਖਬਾਣੀਆਂ ਉੱਤੇ।

> **🧮 ਗਣਿਤ ਸਮਝਾਓ**
>
> ![MAPE](../../../../translated_images/pa/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) ਨੂੰ ਉੱਪਰ ਦਿੱਤੇ ਫ਼ਾਰਮੂਲੇ ਅਨੁਸਾਰ ਨਿਰਧਾਰਤ ਅਨੁਪਾਤ ਵਜੋਂ ਭਵਿੱਖਬਾਣੀ ਦੀ ਸ਼ੁੱਧਤਾ ਦਿਖਾਉਣ ਲਈ ਵਰਤਿਆ ਜਾਂਦਾ ਹੈ। ਅਸਲ<sub>t</sub> ਅਤੇ ਭਵਿੱਖਬਾਣੀ ਕੀਤੇ<sub>t</sub> ਵਿਚਲਾ ਅੰਤਰ ਅਸਲ<sub>t</sub>ਨਾਲ ਭਾਗ ਕੀਤਾ ਜਾਂਦਾ ਹੈ। "ਇਸ ਗਣਨਾ ਵਿੱਚ ਇਸਦਾ ਨਿਰਪੇਖ ਮੁੱਲ ਹਰ ਭਵਿੱਖਬਾਣੀ ਕੀਤੇ ਸਮੇਂ-ਬਿੰਦੂ ਲਈ ਜੋੜਿਆ ਜਾਂਦਾ ਹੈ ਅਤੇ ਫਿੱਟ ਕੀਤੇ ਬਿੰਦੂਆਂ ਦੀ ਗਿਣਤੀ n ਨਾਲ ਭਾਗ ਕੀਤਾ ਜਾਂਦਾ ਹੈ।" [ਵਿਕੀਪੀਡੀਆ](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. ਸਮੀਕਰਨ ਨੂੰ ਕੋਡ ਵਿੱਚ ਲਿਖੋ:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. ਇੱਕ ਕਦਮ ਦਾ MAPE ਗਿਣੋ:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    ਇੱਕ ਕਦਮ ਦੀ ਭਵਿੱਖਬਾਣੀ ਦਾ MAPE:  0.5570581332313952 %

1. ਬਹੁ-ਕਦਮੀ ਭਵਿੱਖਬਾਣੀ ਦਾ MAPE ਛਾਪੋ:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    ਘੱਟ MAPE ਬਿਹਤਰ ਹੁੰਦਾ ਹੈ। ਤੁਲਨਾ ਲਈ, ਹਰ ਭਵਿੱਖਬਾਣੀ ਦੇ ਤਿੰਨਾਂ ਘੰਟਿਆਂ ਲਈ ਆਖ਼ਰੀ ਵੇਖਿਆ ਲੋਡ ਭਵਿੱਖਬਾਣੀ ਕਰਨ ਦੀ ਕੋਸ਼ਿਸ਼ ਕਰੋ। ਇੱਕ ਸਮੇਂ ਵਿੱਚ ਇੱਕ ਭਵਿੱਖਬਾਣੀ ਹੋਰਾਈਜ਼ਨ ਅਨੁਸਾਰ, ਉਸਦੀ ਗਲਤੀ ਦੀ ਤੁਲਨਾ ਮਾਡਲ ਦੀ ਉਸੇ ਜਾਂਚ ਘੰਟਿਆਂ ਲਈ ਗਲਤੀ ਨਾਲ ਕਰੋ।

1. ਪਰ ਹਮੇਸ਼ਾਂ ਵਾਂਗ, ਇਸ ਕਿਸਮ ਦੇ ਸ਼ੁੱਧਤਾ ਮਾਪ ਨੂੰ ਦ੍ਰਿਸ਼ਮਾਨ ਕਰਕੇ ਸਮਝਣਾ ਸੌਖਾ ਹੈ, ਇਸ ਲਈ ਆਓ ਇਸਨੂੰ ਪਲਾਟ ਕਰੀਏ:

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

    ![ਇੱਕ ਟਾਈਮ ਸੀਰੀਜ਼ ਮਾਡਲ](../../../../translated_images/pa/accuracy.2c47fe1bf15f44b3.webp)

ਭਵਿੱਖਬਾਣੀ ਕਿੱਥੇ ਲੋਡ ਦੇ ਨੇੜੇ-ਨੇੜੇ ਚੱਲਦੀ ਹੈ, ਅਤੇ ਕਿੱਥੇ ਇਹ ਚੋਟੀ ਦੇ ਮੁੱਲ ਤੋਂ ਖੁੰਝ ਜਾਂਦੀ ਹੈ?

---

## 🚀 ਚੁਣੌਤੀ

ਟਾਈਮ ਸੀਰੀਜ਼ ਮਾਡਲ ਦੀ ਸ਼ੁੱਧਤਾ ਜਾਂਚਣ ਦੇ ਤਰੀਕਿਆਂ ਬਾਰੇ ਹੋਰ ਜਾਣੋ। ਇਸ ਪਾਠ ਵਿੱਚ ਅਸੀਂ MAPE ਬਾਰੇ ਗੱਲ ਕੀਤੀ ਹੈ, ਪਰ ਕੀ ਹੋਰ ਤਰੀਕੇ ਵੀ ਹਨ ਜੋ ਤੁਸੀਂ ਵਰਤ ਸਕਦੇ ਹੋ? ਉਨ੍ਹਾਂ ਬਾਰੇ ਖੋਜ ਕਰੋ ਅਤੇ ਨੋਟ ਲਿਖੋ। ਇੱਕ ਲਾਭਦਾਇਕ ਦਸਤਾਵੇਜ਼ ਇੱਥੇ ਮਿਲ ਸਕਦਾ ਹੈ [ਇੱਥੇ](https://otexts.com/fpp2/accuracy.html)

## [ਪਾਠ ਤੋਂ ਬਾਅਦ ਦੀ ਕਵਿਜ਼](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## ਦੁਹਰਾਈ ਅਤੇ ਸਵੈ-ਅਧਿਐਨ

ਇਹ ਪਾਠ ARIMA ਨਾਲ ਸਮਾਂ-ਲੜੀ ਪੂਰਵ-ਅਨੁਮਾਨ ਦੇ ਸਿਰਫ਼ ਬੁਨਿਆਦੀ ਪੱਖਾਂ ਨੂੰ ਛੂਹਦਾ ਹੈ। ਆਪਣਾ ਗਿਆਨ ਵਧਾਉਣ ਲਈ ਕੁਝ ਸਮਾਂ ਕੱਢੋ ਅਤੇ ਖੋਜੋ [ਇਸ ਰਿਪੋਜ਼ਟਰੀ](https://microsoft.github.io/forecasting/) ਅਤੇ ਇਸ ਦੀਆਂ ਵੱਖ-ਵੱਖ ਮਾਡਲ ਕਿਸਮਾਂ, ਤਾਂ ਜੋ ਸਮਾਂ-ਲੜੀ ਮਾਡਲ ਬਣਾਉਣ ਦੇ ਹੋਰ ਤਰੀਕੇ ਸਿੱਖ ਸਕੋ।

## ਅਸਾਈਨਮੈਂਟ

[ਇੱਕ ਨਵਾਂ ARIMA ਮਾਡਲ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ਅਸਵੀਕਾਰੋਪਣ**:
ਇਸ ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਏਆਈ ਅਨੁਵਾਦ ਸੇਵਾ [Co-op Translator](https://github.com/Azure/co-op-translator) ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਕੀਤਾ ਗਿਆ ਹੈ। ਜਦੋਂ ਕਿ ਅਸੀਂ ਸਹੀਤਾਵਾਂ ਲਈ ਯਤਨਸ਼ੀਲ ਹਾਂ, ਕਿਰਪਾ ਕਰਕੇ ਧਿਆਨ ਰੱਖੋ ਕਿ ਸਵੈਚਾਲਿਤ ਅਨੁਵਾਦਾਂ ਵਿੱਚ ਗਲਤੀਆਂ ਜਾਂ ਅਸਮੱਤਿਆਵਾਂ ਹੋ ਸਕਦੀਆਂ ਹਨ। ਮੂਲ ਦਸਤਾਵੇਜ਼ ਆਪਣੀ ਮੂਲ ਭਾਸ਼ਾ ਵਿੱਚ ਅਧਿਕਾਰਕ ਸਰੋਤ ਮੰਨਿਆ ਜਾਣਾ ਚਾਹੀਦਾ ਹੈ। ਜਰੂਰੀ ਜਾਣਕਾਰੀ ਲਈ, ਪੇਸ਼ੇਵਰ ਮਨੁੱਖੀ ਅਨੁਵਾਦ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਅਸੀਂ ਇਸ ਅਨੁਵਾਦ ਦੇ ਉਪਯੋਗ ਤੋਂ ਪੈਦਾ ਹੋਣ ਵਾਲੀਆਂ ਕਿਸੇ ਵੀ ਗਲਤਫਹਿਮੀਆਂ ਜਾਂ ਗਲਤ ਵਿਆਖਿਆਵਾਂ ਲਈ ਜਵਾਬਦੇਹ ਨਹੀਂ ਹਾਂ।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->