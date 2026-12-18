# ARIMA ಬಳಸಿ ಕಾಲ ಸರಣಿಯ ಮುನ್ಸೂಚನೆ

ಹಿಂದಿನ ಪಾಠದಲ್ಲಿ, ಕಾಲ ಸರಣಿಯ ಮುನ್ಸೂಚನೆಯ ಕುರಿತು ಸ್ವಲ್ಪ ಕಲಿತಿರಿ ಮತ್ತು ಒಂದು ಕಾಲಾವಧಿಯಲ್ಲಿ ವಿದ್ಯುತ್ ಬೇಡಿಕೆಯ ಏರಿಳಿತಗಳನ್ನು ತೋರಿಸುವ ಡೇಟಾಸೆಟ್ ಅನ್ನು ಲೋಡ್ ಮಾಡಿದ್ದಿರಿ.

[![ARIMA ಪರಿಚಯ](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 ವೀಡಿಯೊವನ್ನು ವೀಕ್ಷಿಸಲು ಮೇಲಿನ ಚಿತ್ರವನ್ನು ಕ್ಲಿಕ್ ಮಾಡಿ: ARIMA ಮಾದರಿಗಳ ಸಂಕ್ಷಿಪ್ತ ಪರಿಚಯ. ಉದಾಹರಣೆಯನ್ನು R ನಲ್ಲಿ ಮಾಡಲಾಗಿದೆ, ಆದರೆ ಪರಿಕಲ್ಪನೆಗಳು ಎಲ್ಲೆಡೆ ಅನ್ವಯಿಸುತ್ತವೆ.

## [ಪಾಠಪೂರ್ವ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## ಪರಿಚಯ

ಈ ಪಾಠದಲ್ಲಿ, ಇದರೊಂದಿಗೆ ಮಾದರಿಗಳನ್ನು ನಿರ್ಮಿಸುವ ನಿರ್ದಿಷ್ಟ ವಿಧಾನವನ್ನು ನೀವು ತಿಳಿದುಕೊಳ್ಳುವಿರಿ [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA ಮಾದರಿಗಳು ವಿಶೇಷವಾಗಿ ಈ ಲಕ್ಷಣವಿರುವ ಡೇಟಾಗೆ ಹೊಂದಿಕೊಳ್ಳುತ್ತವೆ [ಸ್ಥಿರವಲ್ಲದಿರುವಿಕೆ](https://wikipedia.org/wiki/Stationary_process).

## ಸಾಮಾನ್ಯ ಪರಿಕಲ್ಪನೆಗಳು

ARIMA ಯೊಂದಿಗೆ ಕೆಲಸ ಮಾಡಲು, ನೀವು ತಿಳಿದಿರಬೇಕಾದ ಕೆಲವು ಪರಿಕಲ್ಪನೆಗಳಿವೆ:

- 🎓 **ಸ್ಥಿರತೆ**. ಸಂಖ್ಯಾಶಾಸ್ತ್ರೀಯ ದೃಷ್ಟಿಕೋನದಿಂದ, ಕಾಲದಲ್ಲಿ ಸ್ಥಳಾಂತರಿಸಿದಾಗ ವಿತರಣೆಯು ಬದಲಾಗದ ಡೇಟಾವನ್ನು ಸ್ಥಿರತೆ ಸೂಚಿಸುತ್ತದೆ. ಆದ್ದರಿಂದ, ಸ್ಥಿರವಲ್ಲದ ಡೇಟಾವು ವಿಶ್ಲೇಷಿಸಲು ರೂಪಾಂತರಿಸಬೇಕಾದ ಪ್ರವೃತ್ತಿಗಳಿಂದ ಉಂಟಾಗುವ ಏರಿಳಿತಗಳನ್ನು ತೋರಿಸುತ್ತದೆ. ಉದಾಹರಣೆಗೆ, ಋತುಮಾನವು ಡೇಟಾದಲ್ಲಿ ಏರಿಳಿತಗಳನ್ನು ಉಂಟುಮಾಡಬಹುದು; 'ಋತುಮಾನಿಕ ವ್ಯತ್ಯಾಸೀಕರಣ' ಪ್ರಕ್ರಿಯೆಯಿಂದ ಅವುಗಳನ್ನು ನಿವಾರಿಸಬಹುದು.

- 🎓 **[ವ್ಯತ್ಯಾಸೀಕರಣ](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. ಸಂಖ್ಯಾಶಾಸ್ತ್ರೀಯ ದೃಷ್ಟಿಕೋನದಿಂದ, ಡೇಟಾದ ವ್ಯತ್ಯಾಸೀಕರಣವೆಂದರೆ ಸ್ಥಿರವಲ್ಲದ ಡೇಟಾದ ಸ್ಥಿರವಲ್ಲದ ಪ್ರವೃತ್ತಿಯನ್ನು ತೆಗೆದುಹಾಕುವ ಮೂಲಕ ಅದನ್ನು ಸ್ಥಿರವಾಗಿಸುವ ರೂಪಾಂತರ ಪ್ರಕ್ರಿಯೆ. "ವ್ಯತ್ಯಾಸೀಕರಣವು ಕಾಲ ಸರಣಿಯ ಮಟ್ಟದಲ್ಲಿನ ಬದಲಾವಣೆಗಳನ್ನು ತೆಗೆದುಹಾಕಿ, ಪ್ರವೃತ್ತಿ ಮತ್ತು ಋತುಮಾನವನ್ನು ನಿವಾರಿಸುತ್ತದೆ ಹಾಗೂ ಪರಿಣಾಮವಾಗಿ ಕಾಲ ಸರಣಿಯ ಸರಾಸರಿಯನ್ನು ಸ್ಥಿರಗೊಳಿಸುತ್ತದೆ." [Shixiong ಮತ್ತು ಇತರರ ಪ್ರಬಂಧ](https://arxiv.org/abs/1904.07632)

## ಕಾಲ ಸರಣಿಯ ಸಂದರ್ಭದಲ್ಲಿ ARIMA

ಕಾಲ ಸರಣಿಗಳನ್ನು ಮಾದರಿಗೊಳಿಸಲು ಮತ್ತು ಅವುಗಳ ಮುನ್ಸೂಚನೆಗಳನ್ನು ಮಾಡಲು ARIMA ಹೇಗೆ ಸಹಾಯ ಮಾಡುತ್ತದೆ ಎಂಬುದನ್ನು ಚೆನ್ನಾಗಿ ಅರ್ಥಮಾಡಿಕೊಳ್ಳಲು ಅದರ ಭಾಗಗಳನ್ನು ಬಿಡಿಸಿ ನೋಡೋಣ.

- **AR — AutoRegressive ಗಾಗಿ**. ಹೆಸರೇ ಸೂಚಿಸುವಂತೆ, ಸ್ವಯಂಪ್ರತಿಗಾಮಿ ಮಾದರಿಗಳು ನಿಮ್ಮ ಡೇಟಾದ ಹಿಂದಿನ ಮೌಲ್ಯಗಳನ್ನು ವಿಶ್ಲೇಷಿಸಲು ಮತ್ತು ಅವುಗಳ ಬಗ್ಗೆ ಊಹೆಗಳನ್ನು ಮಾಡಲು ಕಾಲದಲ್ಲಿ 'ಹಿಂದಕ್ಕೆ' ನೋಡುತ್ತವೆ. ಈ ಹಿಂದಿನ ಮೌಲ್ಯಗಳನ್ನು 'ಲ್ಯಾಗ್‌ಗಳು' ಎಂದು ಕರೆಯಲಾಗುತ್ತದೆ. ಪೆನ್ಸಿಲ್‌ಗಳ ಮಾಸಿಕ ಮಾರಾಟವನ್ನು ತೋರಿಸುವ ಡೇಟಾ ಇದಕ್ಕೆ ಉದಾಹರಣೆ. ಪ್ರತಿ ತಿಂಗಳ ಒಟ್ಟು ಮಾರಾಟವನ್ನು ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿನ 'ವಿಕಸಿಸುತ್ತಿರುವ ಚರ' ಎಂದು ಪರಿಗಣಿಸಲಾಗುತ್ತದೆ. ಈ ಮಾದರಿಯನ್ನು "ಆಸಕ್ತಿಯ ವಿಕಸಿಸುತ್ತಿರುವ ಚರವನ್ನು ಅದರ ಸ್ವಂತ ಲ್ಯಾಗ್ ಮಾಡಿದ (ಅಂದರೆ, ಹಿಂದಿನ) ಮೌಲ್ಯಗಳ ಮೇಲೆ ಪ್ರತಿಗಮನ ಮಾಡಲಾಗುತ್ತದೆ." [ವಿಕಿಪೀಡಿಯಾ](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — Integrated ಗಾಗಿ**. ಇದೇ ರೀತಿಯ 'ARMA' ಮಾದರಿಗಳಿಗೆ ವಿರುದ್ಧವಾಗಿ, ARIMA ಯಲ್ಲಿನ 'I' ಅದರ *[ಸಂಯೋಜಿತ](https://wikipedia.org/wiki/Order_of_integration)* ಅಂಶವನ್ನು ಸೂಚಿಸುತ್ತದೆ. ಸ್ಥಿರವಲ್ಲದಿರುವಿಕೆಯನ್ನು ನಿವಾರಿಸಲು ವ್ಯತ್ಯಾಸೀಕರಣದ ಹಂತಗಳನ್ನು ಅನ್ವಯಿಸಿದಾಗ ಡೇಟಾ 'ಸಂಯೋಜಿತ'ವಾಗುತ್ತದೆ.

- **MA — Moving Average ಗಾಗಿ**. ಈ [ಚಲಿಸುವ ಸರಾಸರಿ](https://wikipedia.org/wiki/Moving-average_model) ಮಾದರಿಯ ಅಂಶವು, ಲ್ಯಾಗ್‌ಗಳ ಪ್ರಸ್ತುತ ಮತ್ತು ಹಿಂದಿನ ಮೌಲ್ಯಗಳನ್ನು ಗಮನಿಸುವುದರಿಂದ ನಿರ್ಧರಿಸಲಾಗುವ ಫಲಿತ ಚರವನ್ನು ಸೂಚಿಸುತ್ತದೆ.

ಒಟ್ಟಿನಲ್ಲಿ: ಕಾಲ ಸರಣಿಯ ಡೇಟಾದ ವಿಶೇಷ ರೂಪಕ್ಕೆ ಸಾಧ್ಯವಾದಷ್ಟು ನಿಕಟವಾಗಿ ಹೊಂದುವ ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸಲು ARIMA ಬಳಸಲಾಗುತ್ತದೆ.

## ಅಭ್ಯಾಸ — ARIMA ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸಿ

ಈ ಪಾಠದಲ್ಲಿರುವ [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) ಫೋಲ್ಡರ್ ತೆರೆಯಿರಿ ಮತ್ತು [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) ಫೈಲ್ ಅನ್ನು ಹುಡುಕಿ.

1. ಲೋಡ್ ಮಾಡಲು ನೋಟ್‌ಬುಕ್ ಅನ್ನು ಚಲಾಯಿಸಿ `statsmodels` ಲೈಬ್ರರಿ; ARIMA ಮಾದರಿಗಳಿಗೆ ಇದು ನಿಮಗೆ ಬೇಕಾಗುತ್ತದೆ.

1. ಅಗತ್ಯ ಲೈಬ್ರರಿಗಳನ್ನು ಲೋಡ್ ಮಾಡಿ

1. ಈಗ, ಡೇಟಾವನ್ನು ಚಿತ್ರಿಸಲು ಉಪಯುಕ್ತವಾದ ಇನ್ನೂ ಕೆಲವು ಲೈಬ್ರರಿಗಳನ್ನು ಲೋಡ್ ಮಾಡಿ:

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

1. ಇದರಿಂದ ಡೇಟಾವನ್ನು ಲೋಡ್ ಮಾಡಿ `/data/energy.csv` ಫೈಲ್ ಅನ್ನು Pandas ಡೇಟಾಫ್ರೇಮ್‌ಗೆ ಸೇರಿಸಿ, ನಂತರ ಪರಿಶೀಲಿಸಿ:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. 2012ರ ಜನವರಿಯಿಂದ 2014ರ ಡಿಸೆಂಬರ್‌ವರೆಗಿನ ಲಭ್ಯವಿರುವ ಎಲ್ಲಾ ಇಂಧನ ಡೇಟಾವನ್ನು ಚಿತ್ರಿಸಿ. ಆಶ್ಚರ್ಯವೇನೂ ಇರಬಾರದು; ಹಿಂದಿನ ಪಾಠದಲ್ಲಿ ಈ ಡೇಟಾವನ್ನು ನೋಡಿದ್ದೇವೆ:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ಈಗ, ಒಂದು ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸೋಣ!

### ತರಬೇತಿ ಮತ್ತು ಪರೀಕ್ಷಾ ಡೇಟಾಸೆಟ್‌ಗಳನ್ನು ರಚಿಸಿ

ಗಂಟೆಯ ವಾಚನಗಳನ್ನು ಕಾಲಾನುಕ್ರಮವಾಗಿ, ಅವುಗಳನ್ನು ಮಿಶ್ರಣ ಮಾಡದೆ ವಿಭಜಿಸಿ. ಹಿಂದಿನ ವಾಚನಗಳಿಂದ ತರಬೇತಿ ಪ್ರಾರಂಭಿಸಿ; ನಂತರ, ಪ್ರತಿ ಮುನ್ಸೂಚನೆ ಮಾಡಿದಾಗ ಇನ್ನೂ ಲಭ್ಯವಿರದಿದ್ದ ಮುಂದಿನ ವಾಚನಗಳ ವಿರುದ್ಧ ಮುನ್ಸೂಚನೆಗಳನ್ನು ಪರಿಶೀಲಿಸಿ.

1. 2014ರ ನವೆಂಬರ್ 1ರಿಂದ ಡಿಸೆಂಬರ್ 29ರವರೆಗಿನ ಡೇಟಾವನ್ನು ತರಬೇತಿಗೆ ಬಳಸಿ. ಕೊನೆಯ 48 ಗಂಟೆಗಳಾದ ಡಿಸೆಂಬರ್ 30 ಮತ್ತು 31 ಅನ್ನು ಪರೀಕ್ಷೆಗಾಗಿ ಉಳಿಸಿ:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. ವ್ಯತ್ಯಾಸಗಳನ್ನು ದೃಶ್ಯೀಕರಿಸಿ:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![ತರಬೇತಿ ಮತ್ತು ಪರೀಕ್ಷಾ ಡೇಟಾ](../../../../translated_images/kn/train-test.8928d14e5b91fc94.webp)

### ತರಬೇತಿಗಾಗಿ ಡೇಟಾವನ್ನು ಸಿದ್ಧಪಡಿಸಿ

ಈಗ, ನಿಮ್ಮ ಡೇಟಾವನ್ನು ಫಿಲ್ಟರ್ ಮಾಡಿ ಮತ್ತು ಸ್ಕೇಲ್ ಮಾಡುವ ಮೂಲಕ ತರಬೇತಿಗಾಗಿ ಸಿದ್ಧಪಡಿಸಬೇಕು. ನಿಮಗೆ ಅಗತ್ಯವಿರುವ ಕಾಲಾವಧಿಗಳು ಮತ್ತು ಕಾಲಮ್‌ಗಳನ್ನು ಮಾತ್ರ ಸೇರಿಸುವಂತೆ ಡೇಟಾಸೆಟ್ ಅನ್ನು ಫಿಲ್ಟರ್ ಮಾಡಿ; ಡೇಟಾ 0,1 ಮಧ್ಯಂತರದಲ್ಲಿ ಬರುವಂತೆ ಸ್ಕೇಲ್ ಮಾಡಿ.

1. ಪ್ರತಿ ಸೆಟ್‌ಗೆ ಮೇಲೆ ತಿಳಿಸಿದ ಕಾಲಾವಧಿಗಳನ್ನು ಮಾತ್ರ ಮತ್ತು ಅಗತ್ಯವಿರುವ 'load' ಕಾಲಮ್ ಹಾಗೂ ದಿನಾಂಕವನ್ನು ಮಾತ್ರ ಸೇರಿಸುವಂತೆ ಮೂಲ ಡೇಟಾಸೆಟ್ ಅನ್ನು ಫಿಲ್ಟರ್ ಮಾಡಿ:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    ಡೇಟಾದ ಆಕಾರವನ್ನು ನೀವು ನೋಡಬಹುದು:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. ಡೇಟಾವನ್ನು ಈ ವ್ಯಾಪ್ತಿಯೊಳಗೆ ಬರುವಂತೆ ಸ್ಕೇಲ್ ಮಾಡಿ (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. ಮೂಲ ಮತ್ತು ಸ್ಕೇಲ್ ಮಾಡಿದ ಡೇಟಾವನ್ನು ದೃಶ್ಯೀಕರಿಸಿ:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![ಮೂಲ](../../../../translated_images/kn/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/kn/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. ಈಗ ನೀವು ಸ್ಕೇಲ್ ಮಾಡಿದ ಡೇಟಾವನ್ನು ಮಾಪನಾಂಕಗೊಳಿಸಿರುವುದರಿಂದ, ಪರೀಕ್ಷಾ ಡೇಟಾವನ್ನೂ ಸ್ಕೇಲ್ ಮಾಡಬಹುದು:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMA ಅನ್ನು ಕಾರ್ಯಗತಗೊಳಿಸಿ

ARIMA ಅನ್ನು ಕಾರ್ಯಗತಗೊಳಿಸುವ ಸಮಯ ಬಂದಿದೆ! ಈಗ ನೀವು ಬಳಸುವಿರಿ `statsmodels` ನೀವು ಹಿಂದೆ ಸ್ಥಾಪಿಸಿದ ಲೈಬ್ರರಿ.

ಈಗ ನೀವು ಹಲವಾರು ಹಂತಗಳನ್ನು ಅನುಸರಿಸಬೇಕು

   1. ಇದನ್ನು ಕರೆದು ಮಾದರಿಯನ್ನು ವ್ಯಾಖ್ಯಾನಿಸಿ `SARIMAX()` ಮತ್ತು ಮಾದರಿ ಪ್ಯಾರಾಮೀಟರ್‌ಗಳಾದ p, d, q ಹಾಗೂ P, D, Q ಅನ್ನು ಅದಕ್ಕೆ ನೀಡಿ.
   2. fit ಅನ್ನು ಕರೆದು ತರಬೇತಿ ಡೇಟಾಕ್ಕಾಗಿ ಮಾದರಿಯನ್ನು ಸಿದ್ಧಪಡಿಸಿ() ಫಂಕ್ಷನ್.
   3. ಇದನ್ನು ಕರೆದು ಮುನ್ಸೂಚನೆಗಳನ್ನು ಮಾಡಿ `forecast()` ಫಂಕ್ಷನ್ ಮತ್ತು ಹಂತಗಳ ಸಂಖ್ಯೆಯನ್ನು ಸೂಚಿಸಿ (ಇದನ್ನು `horizon`) ಮುನ್ಸೂಚಿಸಲು.

> 🎓 ಈ ಎಲ್ಲಾ ಪ್ಯಾರಾಮೀಟರ್‌ಗಳು ಯಾವುದಕ್ಕಾಗಿ? ARIMA ಮಾದರಿಯಲ್ಲಿ, ಕಾಲ ಸರಣಿಯ ಪ್ರಮುಖ ಅಂಶಗಳಾದ ಋತುಮಾನ, ಪ್ರವೃತ್ತಿ ಮತ್ತು ಶಬ್ದವನ್ನು ಮಾದರಿಗೊಳಿಸಲು 3 ಪ್ಯಾರಾಮೀಟರ್‌ಗಳನ್ನು ಬಳಸಲಾಗುತ್ತದೆ. ಈ ಪ್ಯಾರಾಮೀಟರ್‌ಗಳು:

`p`: ಮಾದರಿಯ ಸ್ವಯಂಪ್ರತಿಗಾಮಿ ಅಂಶಕ್ಕೆ ಸಂಬಂಧಿಸಿದ ಪ್ಯಾರಾಮೀಟರ್; ಇದು *ಹಿಂದಿನ* ಮೌಲ್ಯಗಳನ್ನು ಒಳಗೊಳ್ಳುತ್ತದೆ.
`d`: ಮಾದರಿಯ ಸಂಯೋಜಿತ ಭಾಗಕ್ಕೆ ಸಂಬಂಧಿಸಿದ ಪ್ಯಾರಾಮೀಟರ್; ಇದು ಅನ್ವಯಿಸಬೇಕಾದ *ವ್ಯತ್ಯಾಸೀಕರಣದ* (🎓 ವ್ಯತ್ಯಾಸೀಕರಣ ನೆನಪಿದೆಯೇ 👆?) ಪ್ರಮಾಣದ ಮೇಲೆ ಪರಿಣಾಮ ಬೀರುತ್ತದೆ.
`q`: ಮಾದರಿಯ ಚಲಿಸುವ ಸರಾಸರಿ ಭಾಗಕ್ಕೆ ಸಂಬಂಧಿಸಿದ ಪ್ಯಾರಾಮೀಟರ್.

> ಗಮನಿಸಿ: ನಿಮ್ಮ ಡೇಟಾದಲ್ಲಿ ಋತುಮಾನದ ಅಂಶವಿದ್ದರೆ — ಈ ಡೇಟಾದಲ್ಲಿರುವಂತೆ — ನಾವು ಋತುಮಾನಿಕ ARIMA ಮಾದರಿಯನ್ನು ಬಳಸುತ್ತೇವೆ (SARIMA). ಆ ಸಂದರ್ಭದಲ್ಲಿ ನೀವು ಇನ್ನೊಂದು ಪ್ಯಾರಾಮೀಟರ್‌ಗಳ ಗುಂಪನ್ನು ಬಳಸಬೇಕು: `P`, `D`, ಮತ್ತು `Q` ಇವು `p`, `d`, ಮತ್ತು `q`ಇವುಗಳಂತೆಯೇ ಸಂಬಂಧಗಳನ್ನು ವಿವರಿಸುತ್ತವೆ; ಆದರೆ ಮಾದರಿಯ ಋತುಮಾನಿಕ ಘಟಕಗಳಿಗೆ ಸಂಬಂಧಿಸಿವೆ.

1. ನಿಮಗೆ ಬೇಕಾದ ಮುನ್ಸೂಚನಾ ಅವಧಿಯ ಮೌಲ್ಯವನ್ನು ಹೊಂದಿಸುವುದರಿಂದ ಪ್ರಾರಂಭಿಸಿ. 3 ಗಂಟೆಗಳನ್ನು ಪ್ರಯತ್ನಿಸೋಣ:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMA ಮಾದರಿಯ ಪ್ಯಾರಾಮೀಟರ್‌ಗಳಿಗೆ ಉತ್ತಮ ಮೌಲ್ಯಗಳನ್ನು ಆಯ್ಕೆ ಮಾಡುವುದು ಸವಾಲಾಗಬಹುದು; ಇದು ಸ್ವಲ್ಪ ವ್ಯಕ್ತಿನಿಷ್ಠವೂ ಹೆಚ್ಚು ಸಮಯ ತೆಗೆದುಕೊಳ್ಳುವುದೂ ಆಗಿದೆ. ನೀವು ಇದನ್ನು ಬಳಸುವುದನ್ನು ಪರಿಗಣಿಸಬಹುದು `auto_arima()` ನಲ್ಲಿರುವ ಫಂಕ್ಷನ್ [`pyramid` ಲೈಬ್ರರಿ](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. ಸದ್ಯಕ್ಕೆ, ಉತ್ತಮ ಮಾದರಿಯನ್ನು ಕಂಡುಕೊಳ್ಳಲು ಕೆಲವು ಮೌಲ್ಯಗಳನ್ನು ಕೈಯಾರೆ ಆಯ್ಕೆಮಾಡಿ.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    ಫಲಿತಾಂಶಗಳ ಕೋಷ್ಟಕವನ್ನು ಮುದ್ರಿಸಲಾಗುತ್ತದೆ.

ನಿಮ್ಮ ಮೊದಲ ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸಿದ್ದೀರಿ! ಈಗ ಅದನ್ನು ಮೌಲ್ಯಮಾಪನ ಮಾಡುವ ಮಾರ್ಗವನ್ನು ಕಂಡುಹಿಡಿಯಬೇಕು.

### ನಿಮ್ಮ ಮಾದರಿಯನ್ನು ಮೌಲ್ಯಮಾಪನ ಮಾಡಿ

ಮೇಲಿನ ಸಾರಾಂಶವು ತರಬೇತಿ ಡೇಟಾಗೆ ಮಾಡಿದ ಹೊಂದಾಣಿಕೆಯನ್ನು ವಿವರಿಸುತ್ತದೆ. ಮುಂದಿನ ಗಂಟೆಗಳ ಮುನ್ಸೂಚನೆ ಮಾದರಿಯು ಎಷ್ಟು ಚೆನ್ನಾಗಿದೆ ಎಂಬುದನ್ನು ನೋಡಲು, ಇದನ್ನು ಬಳಸಿ **ಮುಂದೆ ಸಾಗುತ್ತಾ ಮೌಲ್ಯಮಾಪನ**. ಕೆಳಗಿನ ಲೂಪ್, ಇತ್ತೀಚಿನ 720 ಗಂಟೆಯ ವಾಚನಗಳಿಗೆ ಮಾದರಿಯನ್ನು ಹೊಂದಿಸಿ, ಅವುಗಳ ಲೋಡ್‌ಗಳನ್ನು ನೋಡುವ ಮೊದಲು ಮುಂದಿನ ಮೂರು ಗಂಟೆಗಳ ಮುನ್ಸೂಚನೆ ಮಾಡುತ್ತದೆ.

ಪ್ರತಿ ಮುನ್ಸೂಚನೆಯ ನಂತರ, ಹೊಸದಾಗಿ ಗಮನಿಸಿದ ಮೊದಲ ಲೋಡ್ ಅನ್ನು ಮಾತ್ರ ಸೇರಿಸಿ ಮತ್ತು ಅತ್ಯಂತ ಹಳೆಯ ವಾಚನವನ್ನು ತೆಗೆದುಹಾಕಿ. ಮುಂದಿನ ಮುನ್ಸೂಚನೆ ಮೂರು ಗಂಟೆಗಳ ನಂತರವಲ್ಲ, ಒಂದು ಗಂಟೆಯ ನಂತರ ಪ್ರಾರಂಭವಾಗುತ್ತದೆ. ಇದರಿಂದ ತರಬೇತಿ ವಿಂಡೋದ ಗಾತ್ರ ಒಂದೇ ಆಗಿರುತ್ತದೆ; ಆದರೆ ಪ್ರತಿ ಹಂತದಲ್ಲೂ ಮಾದರಿಯನ್ನು ಮತ್ತೆ ಹೊಂದಿಸಲು ಸಮಯ ಬೇಕಾಗುತ್ತದೆ.

1. ಮೊದಲು, ಪ್ರತಿ HORIZON ಹಂತಕ್ಕೆ ಒಂದು ಪರೀಕ್ಷಾ ಡೇಟಾ ಬಿಂದುವನ್ನು ರಚಿಸಿ.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | ಲೋಡ್ | ಲೋಡ್+1 | ಲೋಡ್+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. ಪರೀಕ್ಷಾ ಡೇಟಾದ ಉದ್ದಕ್ಕೆ ಸಮಾನವಾದ ಲೂಪ್‌ನಲ್ಲಿ ಈ ಸ್ಲೈಡಿಂಗ್ ವಿಂಡೋ ವಿಧಾನವನ್ನು ಬಳಸಿ ಪರೀಕ್ಷಾ ಡೇಟಾದ ಮೇಲೆ ಮುನ್ಸೂಚನೆಗಳನ್ನು ಮಾಡಿ:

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

    ತರಬೇತಿ ನಡೆಯುವುದನ್ನು ನೀವು ಗಮನಿಸಬಹುದು:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. ಮುನ್ಸೂಚನೆಗಳನ್ನು ನಿಜವಾದ ಲೋಡ್‌ನೊಂದಿಗೆ ಹೋಲಿಸಿ:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    ಫಲಿತಾಂಶ
    |     |            | ಸಮಯಮುದ್ರೆ | ಗಂ   | ಮುನ್ಸೂಚನೆ | ನಿಜವಾದ ಮೌಲ್ಯ   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### ಮಾದರಿಯ ನಿಖರತೆಯನ್ನು ಪರಿಶೀಲಿಸಿ

ನಿಮ್ಮ ಮಾದರಿಯ ಸರಾಸರಿ ಸಂಪೂರ್ಣ ಶೇಕಡಾವಾರು ದೋಷವನ್ನು ಪರೀಕ್ಷಿಸುವ ಮೂಲಕ ಅದರ ನಿಖರತೆಯನ್ನು ಪರಿಶೀಲಿಸಿ (MAPE) ಎಲ್ಲಾ ಮುನ್ಸೂಚನೆಗಳ ಮೇಲೆ.

> **🧮 ಗಣಿತವನ್ನು ತೋರಿಸಿ**
>
> ![MAPE](../../../../translated_images/kn/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) ಮೇಲಿನ ಸೂತ್ರದಿಂದ ವ್ಯಾಖ್ಯಾನಿಸಲಾದ ಅನುಪಾತವಾಗಿ ಮುನ್ಸೂಚನೆಯ ನಿಖರತೆಯನ್ನು ತೋರಿಸಲು ಬಳಸಲಾಗುತ್ತದೆ. ನಿಜವಾದ<sub>t</sub> ಮತ್ತು ಮುನ್ಸೂಚಿಸಿದ<sub>t</sub> ಮೌಲ್ಯಗಳ ನಡುವಿನ ವ್ಯತ್ಯಾಸವನ್ನು ನಿಜವಾದ<sub>t</sub>ಮೌಲ್ಯದಿಂದ ಭಾಗಿಸಲಾಗುತ್ತದೆ. "ಈ ಲೆಕ್ಕಾಚಾರದಲ್ಲಿನ ಸಂಪೂರ್ಣ ಮೌಲ್ಯವನ್ನು ಮುನ್ಸೂಚನೆ ಮಾಡಿದ ಪ್ರತಿಯೊಂದು ಕಾಲಬಿಂದುವಿಗೂ ಕೂಡಿಸಿ, ಹೊಂದಿಸಿದ ಬಿಂದುಗಳ ಸಂಖ್ಯೆ n ನಿಂದ ಭಾಗಿಸಲಾಗುತ್ತದೆ." [ವಿಕಿಪೀಡಿಯಾ](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. ಸಮೀಕರಣವನ್ನು ಕೋಡ್‌ನಲ್ಲಿ ಬರೆಯಿರಿ:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. ಒಂದು ಹಂತದ MAPE ಲೆಕ್ಕಹಾಕಿ:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    ಒಂದು ಹಂತದ ಮುನ್ಸೂಚನೆಯ MAPE:  0.5570581332313952 %

1. ಬಹುಹಂತದ ಮುನ್ಸೂಚನೆಯ MAPE ಮುದ್ರಿಸಿ:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    ಕಡಿಮೆ MAPE ಉತ್ತಮ. ಮೂಲ ಮಾನದಂಡವಾಗಿ, ಪ್ರತಿ ಮುನ್ಸೂಚನೆಯ ಮೂರು ಗಂಟೆಗಳಿಗೂ ಕೊನೆಯದಾಗಿ ಗಮನಿಸಿದ ಲೋಡ್ ಅನ್ನು ಊಹಿಸಲು ಪ್ರಯತ್ನಿಸಿ. ಅದೇ ಪರೀಕ್ಷಾ ಗಂಟೆಗಳಿಗೆ, ಪ್ರತಿ ಮುನ್ಸೂಚನಾ ಅವಧಿಯನ್ನು ಪ್ರತ್ಯೇಕವಾಗಿ ಪರಿಗಣಿಸಿ, ಅದರ ದೋಷವನ್ನು ಮಾದರಿಯ ದೋಷದೊಂದಿಗೆ ಹೋಲಿಸಿ.

1. ಆದರೆ ಎಂದಿನಂತೆ, ಈ ರೀತಿಯ ನಿಖರತೆಯ ಅಳತೆಯನ್ನು ದೃಶ್ಯವಾಗಿ ನೋಡುವುದು ಸುಲಭ; ಆದ್ದರಿಂದ ಅದನ್ನು ಚಿತ್ರಿಸೋಣ:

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

    ![ಕಾಲ ಸರಣಿಯ ಮಾದರಿ](../../../../translated_images/kn/accuracy.2c47fe1bf15f44b3.webp)

ಮುನ್ಸೂಚನೆಯು ಯಾವೆಡೆ ಲೋಡ್‌ಗೆ ನಿಕಟವಾಗಿ ಹೊಂದಿಕೊಳ್ಳುತ್ತದೆ, ಮತ್ತು ಯಾವೆಡೆ ಗರಿಷ್ಠ ಮೌಲ್ಯವನ್ನು ತಪ್ಪಿಸುತ್ತದೆ?

---

## 🚀ಸವಾಲು

ಕಾಲ ಸರಣಿ ಮಾದರಿಯ ನಿಖರತೆಯನ್ನು ಪರೀಕ್ಷಿಸುವ ವಿಧಾನಗಳನ್ನು ಆಳವಾಗಿ ಅನ್ವೇಷಿಸಿ. ಈ ಪಾಠದಲ್ಲಿ ನಾವು MAPE ಕುರಿತು ನೋಡಿದ್ದೇವೆ; ಆದರೆ ಬಳಸಬಹುದಾದ ಇತರ ವಿಧಾನಗಳಿವೆಯೇ? ಅವುಗಳ ಬಗ್ಗೆ ಸಂಶೋಧಿಸಿ ಮತ್ತು ಟಿಪ್ಪಣಿಗಳನ್ನು ಸೇರಿಸಿ. ಉಪಯುಕ್ತವಾದ ದಾಖಲೆಯನ್ನು ಇಲ್ಲಿ ಕಾಣಬಹುದು [ಇಲ್ಲಿ](https://otexts.com/fpp2/accuracy.html)

## [ಪಾಠೋತ್ತರ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## ಪುನರವಲೋಕನ ಮತ್ತು ಸ್ವಯಂ ಅಧ್ಯಯನ

ಈ ಪಾಠವು ARIMA ಬಳಸಿ ಸಮಯ ಸರಣಿ ಮುನ್ಸೂಚನೆಯ ಮೂಲಭೂತ ವಿಷಯಗಳನ್ನು ಮಾತ್ರ ಒಳಗೊಂಡಿದೆ. ಇದರ ಬಗ್ಗೆ ಇನ್ನಷ್ಟು ತಿಳಿದುಕೊಳ್ಳಲು ಸ್ವಲ್ಪ ಸಮಯ ತೆಗೆದುಕೊಂಡು [ಈ ರೆಪೊಸಿಟರಿಯನ್ನು](https://microsoft.github.io/forecasting/) ಮತ್ತು ಅದರ ವಿವಿಧ ಮಾದರಿ ಪ್ರಕಾರಗಳನ್ನು ಅನ್ವೇಷಿಸಿ, ಸಮಯ ಸರಣಿ ಮಾದರಿಗಳನ್ನು ನಿರ್ಮಿಸುವ ಇತರ ವಿಧಾನಗಳನ್ನು ತಿಳಿಯಿರಿ.

## ಕಾರ್ಯಯೋಜನೆ

[ಹೊಸ ARIMA ಮಾದರಿ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ಅಸ್ವೀಕಾರ**:
ಈ ದಸ್ತಾವೇಜು AI ಅನುವಾದ ಸೇವೆ [Co-op Translator](https://github.com/Azure/co-op-translator) ಬಳಸಿ ಅನುವಾದಿಸಲಾಗಿದೆ. ನಾವು ನಿಖರತೆಯನ್ನು ಸಾಧಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತಿದ್ದರೂ, ದಯವಿಟ್ಟು ಗಮನಿಸಿ, ಸ್ವಯಂಚಾಲಿತ ಅನುವಾದಗಳಲ್ಲಿ ದೋಷಗಳು ಅಥವಾ ಅಸಡ್ಡೆಗಳು ಇರಬಹುದು. ಮೂಲ ಭಾಷೆಯಲ್ಲಿರುವ ಮೂಲ ದಸ್ತಾವೇಜು ಪ್ರಾಮಾಣಿಕ ಮೂಲವೆಂದು ಪರಿಗಣಿಸಬೇಕು. ಪ್ರಮುಖ ಮಾಹಿತಿಗಾಗಿ, ವೃತ್ತಿಪರ ಮಾನವ ಅನುವಾದವನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ. ಈ ಅನುವಾದವನ್ನು ಬಳಸುವ ಮೂಲಕ ಉಂಟಾಗುವ ಯಾವುದೇ ತಪ್ಪು ಅರ್ಥಗಳ ಅಥವಾ ತಪ್ಪು ವ್ಯಾಖ್ಯಾನಗಳ ಬಗ್ಗೆ ನಾವು ಹೊಣೆಗಾರರಲ್ಲ.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->