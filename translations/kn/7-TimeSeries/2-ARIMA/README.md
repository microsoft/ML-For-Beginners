# ARIMA ಬಳಸಿ ಕಾಲ ಸರಣಿಯ ಮುನ್ಸೂಚನೆ

ಹಿಂದಿನ ಪಾಠದಲ್ಲಿ, ಕಾಲ ಸರಣಿಯ ಮುನ್ಸೂಚನೆಯ ಬಗ್ಗೆ ಸ್ವಲ್ಪ ಕಲಿತಿರಿ ಮತ್ತು ಒಂದು ಕಾಲಾವಧಿಯಲ್ಲಿ ವಿದ್ಯುತ್ ಲೋಡ್‌ನ ಏರಿಳಿತಗಳನ್ನು ತೋರಿಸುವ ಡೇಟಾಸೆಟ್ ಅನ್ನು ಲೋಡ್ ಮಾಡಿದ್ದಿರಿ.

[![ARIMA ಪರಿಚಯ](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 ವೀಡಿಯೊ ವೀಕ್ಷಿಸಲು ಮೇಲಿನ ಚಿತ್ರವನ್ನು ಕ್ಲಿಕ್ ಮಾಡಿ: ARIMA ಮಾದರಿಗಳ ಸಂಕ್ಷಿಪ್ತ ಪರಿಚಯ. ಉದಾಹರಣೆಯನ್ನು R ನಲ್ಲಿ ಮಾಡಲಾಗಿದೆ, ಆದರೆ ಪರಿಕಲ್ಪನೆಗಳು ಸಾರ್ವತ್ರಿಕವಾಗಿವೆ.

## [ಉಪನ್ಯಾಸಪೂರ್ವ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## ಪರಿಚಯ

ಈ ಪಾಠದಲ್ಲಿ, ಮಾದರಿಗಳನ್ನು ನಿರ್ಮಿಸುವ ನಿರ್ದಿಷ್ಟ ವಿಧಾನವೊಂದನ್ನು ನೀವು ತಿಳಿದುಕೊಳ್ಳುವಿರಿ: [ARIMA: *A*ಸ್ವಯಂ*R*ಪ್ರತಿಗಾಮಿ *I*ಸಂಯೋಜಿತ *M*ಚಲಿಸುವ *A*ಸರಾಸರಿ](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ಸ್ಥಿರತೆಯಿಲ್ಲದಿರುವಿಕೆಯನ್ನು ತೋರಿಸುವ ಡೇಟಾಕ್ಕೆ ಹೊಂದುವಂತೆ ಮಾಡಲು ARIMA ಮಾದರಿಗಳು ವಿಶೇಷವಾಗಿ ಸೂಕ್ತವಾಗಿವೆ [ಸ್ಥಿರತೆಯಿಲ್ಲದಿರುವಿಕೆ](https://wikipedia.org/wiki/Stationary_process).

## ಸಾಮಾನ್ಯ ಪರಿಕಲ್ಪನೆಗಳು

ARIMA ಜೊತೆ ಕೆಲಸ ಮಾಡಲು, ನೀವು ತಿಳಿದಿರಬೇಕಾದ ಕೆಲವು ಪರಿಕಲ್ಪನೆಗಳಿವೆ:

- 🎓 **ಸ್ಥಿರತೆ**. ಅಂಕಿಅಂಶಗಳ ದೃಷ್ಟಿಕೋನದಿಂದ, ಕಾಲದಲ್ಲಿ ಸ್ಥಳಾಂತರಿಸಿದಾಗ ವಿತರಣೆಯು ಬದಲಾಗದ ಡೇಟಾವನ್ನು ಸ್ಥಿರತೆ ಎಂದು ಕರೆಯಲಾಗುತ್ತದೆ. ಹೀಗಾಗಿ, ಸ್ಥಿರವಲ್ಲದ ಡೇಟಾವು ವಿಶ್ಲೇಷಣೆಗಾಗಿ ಪರಿವರ್ತಿಸಬೇಕಾದ ಪ್ರವೃತ್ತಿಗಳಿಂದಾಗಿ ಏರಿಳಿತಗಳನ್ನು ತೋರಿಸುತ್ತದೆ. ಉದಾಹರಣೆಗೆ, ಋತುಮಾನವು ಡೇಟಾದಲ್ಲಿ ಏರಿಳಿತಗಳನ್ನು ಉಂಟುಮಾಡಬಹುದು ಮತ್ತು ಅದನ್ನು 'ಋತುಮಾನ ವ್ಯತ್ಯಾಸೀಕರಣ' ಪ್ರಕ್ರಿಯೆಯ ಮೂಲಕ ತೆಗೆದುಹಾಕಬಹುದು.

- 🎓 **[ವ್ಯತ್ಯಾಸೀಕರಣ](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. ಅಂಕಿಅಂಶಗಳ ದೃಷ್ಟಿಕೋನದಿಂದ, ಡೇಟಾ ವ್ಯತ್ಯಾಸೀಕರಣವೆಂದರೆ ಅದರ ಬದಲಾಗದ ಪ್ರವೃತ್ತಿಯನ್ನು ತೆಗೆದುಹಾಕುವ ಮೂಲಕ ಸ್ಥಿರವಲ್ಲದ ಡೇಟಾವನ್ನು ಸ್ಥಿರವಾಗಿಸಲು ಪರಿವರ್ತಿಸುವ ಪ್ರಕ್ರಿಯೆ. "ವ್ಯತ್ಯಾಸೀಕರಣವು ಕಾಲ ಸರಣಿಯ ಮಟ್ಟದಲ್ಲಿನ ಬದಲಾವಣೆಗಳನ್ನು ತೆಗೆದುಹಾಕಿ, ಪ್ರವೃತ್ತಿ ಮತ್ತು ಋತುಮಾನವನ್ನು ನಿವಾರಿಸುತ್ತದೆ ಮತ್ತು ಪರಿಣಾಮವಾಗಿ ಕಾಲ ಸರಣಿಯ ಸರಾಸರಿಯನ್ನು ಸ್ಥಿರಗೊಳಿಸುತ್ತದೆ." [Shixiong ಮತ್ತು ಇತರರ ಲೇಖನ](https://arxiv.org/abs/1904.07632)

## ಕಾಲ ಸರಣಿಯ ಸಂದರ್ಭದಲ್ಲಿ ARIMA

ಕಾಲ ಸರಣಿಗಳನ್ನು ರೂಪಿಸಲು ಮತ್ತು ಅವುಗಳ ಬಗ್ಗೆ ಮುನ್ಸೂಚನೆಗಳನ್ನು ನೀಡಲು ARIMA ಹೇಗೆ ಸಹಾಯ ಮಾಡುತ್ತದೆ ಎಂಬುದನ್ನು ಚೆನ್ನಾಗಿ ಅರ್ಥಮಾಡಿಕೊಳ್ಳಲು ಅದರ ಭಾಗಗಳನ್ನು ಬಿಡಿಸಿ ನೋಡೋಣ.

- **AR — ಆಟೋರೆಗ್ರೆಸಿವ್‌ಗಾಗಿ**. ಹೆಸರೇ ಸೂಚಿಸುವಂತೆ, ಆಟೋರೆಗ್ರೆಸಿವ್ ಮಾದರಿಗಳು ನಿಮ್ಮ ಡೇಟಾದ ಹಿಂದಿನ ಮೌಲ್ಯಗಳನ್ನು ವಿಶ್ಲೇಷಿಸಲು ಮತ್ತು ಅವುಗಳ ಬಗ್ಗೆ ಊಹೆಗಳನ್ನು ಮಾಡಲು ಕಾಲದಲ್ಲಿ 'ಹಿಂದಕ್ಕೆ' ನೋಡುತ್ತವೆ. ಈ ಹಿಂದಿನ ಮೌಲ್ಯಗಳನ್ನು 'ಲ್ಯಾಗ್‌ಗಳು' ಎಂದು ಕರೆಯಲಾಗುತ್ತದೆ. ಪೆನ್ಸಿಲ್‌ಗಳ ಮಾಸಿಕ ಮಾರಾಟವನ್ನು ತೋರಿಸುವ ಡೇಟಾ ಇದಕ್ಕೊಂದು ಉದಾಹರಣೆ. ಪ್ರತಿ ತಿಂಗಳ ಒಟ್ಟು ಮಾರಾಟವನ್ನು ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿನ 'ವಿಕಸಿಸುತ್ತಿರುವ ಚರ' ಎಂದು ಪರಿಗಣಿಸಲಾಗುತ್ತದೆ. ಈ ಮಾದರಿಯಲ್ಲಿ, "ಆಸಕ್ತಿಯ ವಿಕಸಿಸುತ್ತಿರುವ ಚರವನ್ನು ಅದರದೇ ಲ್ಯಾಗ್ ಆಗಿರುವ (ಅಂದರೆ, ಹಿಂದಿನ) ಮೌಲ್ಯಗಳ ಮೇಲೆ ಪ್ರತಿಗಮನ ಮಾಡಲಾಗುತ್ತದೆ." [ವಿಕಿಪೀಡಿಯಾ](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — ಇಂಟಿಗ್ರೇಟೆಡ್‌ಗಾಗಿ**. ಇದೇ ರೀತಿಯ 'ARMA' ಮಾದರಿಗಳಿಗೆ ವಿರುದ್ಧವಾಗಿ, ARIMA ಯಲ್ಲಿನ 'I' ಅದರ *[ಸಂಯೋಜಿತ](https://wikipedia.org/wiki/Order_of_integration)* ಅಂಶವನ್ನು ಸೂಚಿಸುತ್ತದೆ. ಸ್ಥಿರತೆಯಿಲ್ಲದಿರುವಿಕೆಯನ್ನು ನಿವಾರಿಸಲು ವ್ಯತ್ಯಾಸೀಕರಣದ ಹಂತಗಳನ್ನು ಅನ್ವಯಿಸಿದಾಗ ಡೇಟಾವನ್ನು 'ಸಂಯೋಜಿತ' ಎಂದು ಕರೆಯಲಾಗುತ್ತದೆ.

- **MA — ಚಲಿಸುವ ಸರಾಸರಿಗಾಗಿ**. ಈ ಮಾದರಿಯ [ಚಲಿಸುವ-ಸರಾಸರಿ](https://wikipedia.org/wiki/Moving-average_model) ಅಂಶವು, ಪ್ರಸ್ತುತ ಮತ್ತು ಹಿಂದಿನ ಲ್ಯಾಗ್ ಮೌಲ್ಯಗಳನ್ನು ಗಮನಿಸುವ ಮೂಲಕ ನಿರ್ಧರಿಸಲ್ಪಡುವ ಔಟ್‌ಪುಟ್ ಚರವನ್ನು ಸೂಚಿಸುತ್ತದೆ.

ಒಟ್ಟಿನಲ್ಲಿ: ಕಾಲ ಸರಣಿ ಡೇಟಾದ ವಿಶೇಷ ರೂಪಕ್ಕೆ ಸಾಧ್ಯವಾದಷ್ಟು ನಿಕಟವಾಗಿ ಹೊಂದುವ ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸಲು ARIMA ಅನ್ನು ಬಳಸಲಾಗುತ್ತದೆ.

## ಅಭ್ಯಾಸ — ARIMA ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸಿ

ಈ ಪಾಠದಲ್ಲಿನ [_/ಕಾರ್ಯನಿರ್ವಹಣೆಯ_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) ಫೋಲ್ಡರ್ ತೆರೆಯಿರಿ ಮತ್ತು [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) ಫೈಲ್ ಅನ್ನು ಹುಡುಕಿ.

1. ನೋಟ್‌ಬುಕ್ ಅನ್ನು ರನ್ ಮಾಡಿ, ARIMA ಮಾದರಿಗಳಿಗಾಗಿ ಅಗತ್ಯವಿರುವ `statsmodels` Python ಲೈಬ್ರರಿಯನ್ನು ಲೋಡ್ ಮಾಡಿ.

1. ಅಗತ್ಯವಿರುವ ಲೈಬ್ರರಿಗಳನ್ನು ಲೋಡ್ ಮಾಡಿ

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

1. ನಿಂದ ಡೇಟಾವನ್ನು ಲೋಡ್ ಮಾಡಿ `/data/energy.csv` ಫೈಲ್ ಅನ್ನು Pandas ಡೇಟಾಫ್ರೇಮ್‌ಗೆ ಸೇರಿಸಿ ಮತ್ತು ಅದನ್ನು ಪರಿಶೀಲಿಸಿ:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. ಜನವರಿ 2012ರಿಂದ ಡಿಸೆಂಬರ್ 2014ರವರೆಗಿನ ಲಭ್ಯವಿರುವ ಎಲ್ಲಾ ಇಂಧನ ಡೇಟಾವನ್ನು ಚಿತ್ರಿಸಿ. ಹಿಂದಿನ ಪಾಠದಲ್ಲಿ ಈ ಡೇಟಾವನ್ನು ನೋಡಿದ್ದರಿಂದ ಹೊಸದೇನೂ ಆಶ್ಚರ್ಯವಿರುವುದಿಲ್ಲ:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ಈಗ, ಒಂದು ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸೋಣ!

### ತರಬೇತಿ ಮತ್ತು ಪರೀಕ್ಷಾ ಡೇಟಾಸೆಟ್‌ಗಳನ್ನು ರಚಿಸಿ

ಈಗ ನಿಮ್ಮ ಡೇಟಾ ಲೋಡ್ ಆಗಿದೆ, ಆದ್ದರಿಂದ ಅದನ್ನು ತರಬೇತಿ ಮತ್ತು ಪರೀಕ್ಷಾ ಸೆಟ್‌ಗಳಾಗಿ ವಿಂಗಡಿಸಬಹುದು. ತರಬೇತಿ ಸೆಟ್ ಬಳಸಿ ನಿಮ್ಮ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡುವಿರಿ. ಎಂದಿನಂತೆ, ಮಾದರಿಯ ತರಬೇತಿ ಮುಗಿದ ನಂತರ ಪರೀಕ್ಷಾ ಸೆಟ್ ಬಳಸಿ ಅದರ ನಿಖರತೆಯನ್ನು ಮೌಲ್ಯಮಾಪನ ಮಾಡುವಿರಿ. ಭವಿಷ್ಯದ ಕಾಲಾವಧಿಗಳಿಂದ ಮಾದರಿಗೆ ಮಾಹಿತಿ ಸಿಗದಂತೆ, ಪರೀಕ್ಷಾ ಸೆಟ್ ತರಬೇತಿ ಸೆಟ್‌ಗಿಂತ ನಂತರದ ಕಾಲಾವಧಿಯನ್ನು ಒಳಗೊಂಡಿರುವುದನ್ನು ಖಚಿತಪಡಿಸಿಕೊಳ್ಳಿ.

1. 2014ರ ಸೆಪ್ಟೆಂಬರ್ 1ರಿಂದ ಅಕ್ಟೋಬರ್ 31ರವರೆಗಿನ ಎರಡು ತಿಂಗಳ ಅವಧಿಯನ್ನು ತರಬೇತಿ ಸೆಟ್‌ಗೆ ಮೀಸಲಿಡಿ. ಪರೀಕ್ಷಾ ಸೆಟ್‌ನಲ್ಲಿ 2014ರ ನವೆಂಬರ್ 1ರಿಂದ ಡಿಸೆಂಬರ್ 31ರವರೆಗಿನ ಎರಡು ತಿಂಗಳ ಅವಧಿ ಇರಲಿ:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

    ಈ ಡೇಟಾವು ದೈನಂದಿನ ಇಂಧನ ಬಳಕೆಯನ್ನು ತೋರಿಸುವುದರಿಂದ, ಇದರಲ್ಲಿ ಬಲವಾದ ಋತುಮಾನ ಮಾದರಿಯಿದೆ; ಆದರೆ ಬಳಕೆಯು ಇತ್ತೀಚಿನ ದಿನಗಳ ಬಳಕೆಗೆ ಹೆಚ್ಚು ಹೋಲುತ್ತದೆ.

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

    Therefore, using a relatively small window of time for training the data should be sufficient.

    > Note: Since the function we use to fit the ARIMA model uses in-sample validation during fitting, we will omit validation data.

### ತರಬೇತಿಗಾಗಿ ಡೇಟಾವನ್ನು ಸಿದ್ಧಪಡಿಸಿ

ಈಗ, ನಿಮ್ಮ ಡೇಟಾವನ್ನು ಫಿಲ್ಟರ್ ಮಾಡಿ ಮತ್ತು ಸ್ಕೇಲ್ ಮಾಡುವ ಮೂಲಕ ತರಬೇತಿಗಾಗಿ ಸಿದ್ಧಪಡಿಸಬೇಕು. ನಿಮಗೆ ಬೇಕಾದ ಕಾಲಾವಧಿಗಳು ಮತ್ತು ಕಾಲಮ್‌ಗಳನ್ನು ಮಾತ್ರ ಸೇರಿಸುವಂತೆ ಡೇಟಾಸೆಟ್ ಅನ್ನು ಫಿಲ್ಟರ್ ಮಾಡಿ; ಡೇಟಾವನ್ನು 0,1 ಮಧ್ಯಂತರದಲ್ಲಿ ತೋರಿಸುವಂತೆ ಸ್ಕೇಲ್ ಮಾಡಿ.

1. ಮೂಲ ಡೇಟಾಸೆಟ್‌ನಿಂದ ಪ್ರತಿ ಸೆಟ್‌ಗೆ ಮೇಲೆ ತಿಳಿಸಿದ ಕಾಲಾವಧಿಗಳು ಮತ್ತು 'load' ಎಂಬ ಅಗತ್ಯ ಕಾಲಮ್ ಹಾಗೂ ದಿನಾಂಕವನ್ನು ಮಾತ್ರ ಸೇರಿಸಿ:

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

1. ಡೇಟಾವನ್ನು ಈ ವ್ಯಾಪ್ತಿಯಲ್ಲಿರುವಂತೆ ಸ್ಕೇಲ್ ಮಾಡಿ (0, 1).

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

1. ಈಗ ನೀವು ಸ್ಕೇಲ್ ಮಾಡಿದ ಡೇಟಾವನ್ನು ಸರಿಹೊಂದಿಸಿದ್ದೀರಿ; ಪರೀಕ್ಷಾ ಡೇಟಾವನ್ನೂ ಸ್ಕೇಲ್ ಮಾಡಬಹುದು:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMA ಅನ್ನು ಕಾರ್ಯಗತಗೊಳಿಸಿ

ARIMA ಅನ್ನು ಕಾರ್ಯಗತಗೊಳಿಸುವ ಸಮಯ ಬಂದಿದೆ! ಈಗ ನೀವು `statsmodels` ಹಿಂದೆ ಸ್ಥಾಪಿಸಿದ ಲೈಬ್ರರಿಯನ್ನು ಬಳಸುವಿರಿ.

ಈಗ ನೀವು ಹಲವಾರು ಹಂತಗಳನ್ನು ಅನುಸರಿಸಬೇಕು

   1. ಕರೆ ಮಾಡುವ ಮೂಲಕ ಮಾದರಿಯನ್ನು ವ್ಯಾಖ್ಯಾನಿಸಿ `SARIMAX()` ಮತ್ತು ಮಾದರಿಯ ಪ್ಯಾರಾಮೀಟರ್‌ಗಳಾದ p, d, q ಹಾಗೂ P, D, Q ಅನ್ನು ಒದಗಿಸಿ.
   2. fit ಅನ್ನು ಕರೆ ಮಾಡುವ ಮೂಲಕ ತರಬೇತಿ ಡೇಟಾಗಾಗಿ ಮಾದರಿಯನ್ನು ಸಿದ್ಧಪಡಿಸಿ() ಫಂಕ್ಷನ್.
   3. ಇದನ್ನು ಕರೆ ಮಾಡಿ ಮುನ್ಸೂಚನೆಗಳನ್ನು ಮಾಡಿ `forecast()` ಫಂಕ್ಷನ್ ಮತ್ತು ಹಂತಗಳ ಸಂಖ್ಯೆಯನ್ನು ನಿರ್ದಿಷ್ಟಪಡಿಸಿ (ನೀವು `horizon`) ಮುನ್ಸೂಚನೆ ಮಾಡಲು.

> 🎓 ಈ ಎಲ್ಲಾ ಪ್ಯಾರಾಮೀಟರ್‌ಗಳು ಯಾವುದಕ್ಕಾಗಿ? ARIMA ಮಾದರಿಯಲ್ಲಿ, ಕಾಲ ಸರಣಿಯ ಪ್ರಮುಖ ಅಂಶಗಳಾದ ಋತುಮಾನ, ಪ್ರವೃತ್ತಿ ಮತ್ತು ಶಬ್ದವನ್ನು ಮಾದರಿಗೊಳಿಸಲು 3 ಪ್ಯಾರಾಮೀಟರ್‌ಗಳನ್ನು ಬಳಸಲಾಗುತ್ತದೆ. ಈ ಪ್ಯಾರಾಮೀಟರ್‌ಗಳು:

`p`: ಮಾದರಿಯ ಆಟೋರೆಗ್ರೆಸಿವ್ ಅಂಶಕ್ಕೆ ಸಂಬಂಧಿಸಿದ ಪ್ಯಾರಾಮೀಟರ್; ಇದು *ಹಿಂದಿನ* ಮೌಲ್ಯಗಳನ್ನು ಒಳಗೊಳ್ಳುತ್ತದೆ.
`d`: ಮಾದರಿಯ ಇಂಟಿಗ್ರೇಟೆಡ್ ಭಾಗಕ್ಕೆ ಸಂಬಂಧಿಸಿದ ಪ್ಯಾರಾಮೀಟರ್; ಇದು ಅನ್ವಯಿಸಬೇಕಾದ *ವ್ಯತ್ಯಾಸೀಕರಣದ* (🎓 ವ್ಯತ್ಯಾಸೀಕರಣ ನೆನಪಿದೆಯೇ 👆?) ಪ್ರಮಾಣದ ಮೇಲೆ ಪರಿಣಾಮ ಬೀರುತ್ತದೆ.
`q`: ಮಾದರಿಯ ಚಲಿಸುವ-ಸರಾಸರಿ ಭಾಗಕ್ಕೆ ಸಂಬಂಧಿಸಿದ ಪ್ಯಾರಾಮೀಟರ್.

> ಸೂಚನೆ: ನಿಮ್ಮ ಡೇಟಾದಲ್ಲಿ ಋತುಮಾನದ ಅಂಶವಿದ್ದರೆ — ಈ ಡೇಟಾದಲ್ಲಿ ಇರುವಂತೆ — ನಾವು ಋತುಮಾನದ ARIMA ಮಾದರಿಯನ್ನು ಬಳಸುತ್ತೇವೆ (SARIMA). ಆ ಸಂದರ್ಭದಲ್ಲಿ, ಮತ್ತೊಂದು ಪ್ಯಾರಾಮೀಟರ್‌ಗಳ ಗುಂಪನ್ನು ಬಳಸಬೇಕಾಗುತ್ತದೆ: `P`, `D`, ಮತ್ತು `Q` ಇವು `p`, `d`, ಮತ್ತು `q`ಗಳಂತೆಯೇ ಸಂಬಂಧಗಳನ್ನು ವಿವರಿಸುತ್ತವೆ, ಆದರೆ ಮಾದರಿಯ ಋತುಮಾನದ ಘಟಕಗಳಿಗೆ ಅನ್ವಯಿಸುತ್ತವೆ.

1. ಮೊದಲು, ನಿಮಗೆ ಬೇಕಾದ ಹಾರಿಜಾನ್ ಮೌಲ್ಯವನ್ನು ಹೊಂದಿಸಿ. 3 ಗಂಟೆಗಳನ್ನು ಪ್ರಯತ್ನಿಸೋಣ:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMA ಮಾದರಿಯ ಪ್ಯಾರಾಮೀಟರ್‌ಗಳಿಗೆ ಉತ್ತಮ ಮೌಲ್ಯಗಳನ್ನು ಆಯ್ಕೆ ಮಾಡುವುದು ಕಷ್ಟಕರವಾಗಬಹುದು; ಏಕೆಂದರೆ ಇದು ಸ್ವಲ್ಪಮಟ್ಟಿಗೆ ವ್ಯಕ್ತಿನಿಷ್ಠವೂ ಸಮಯ ತೆಗೆದುಕೊಳ್ಳುವಂಥದ್ದೂ ಆಗಿದೆ. ನೀವು `auto_arima()` ನಿಂದ ಒಂದು ಫಂಕ್ಷನ್ ಬಳಸುವುದನ್ನು ಪರಿಗಣಿಸಬಹುದು [`pyramid` ಲೈಬ್ರರಿ](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. ಸದ್ಯಕ್ಕೆ, ಉತ್ತಮ ಮಾದರಿಯನ್ನು ಕಂಡುಕೊಳ್ಳಲು ಕೆಲವು ಮೌಲ್ಯಗಳನ್ನು ಕೈಯಾರೆ ಆಯ್ಕೆಮಾಡಿ.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    ಫಲಿತಾಂಶಗಳ ಕೋಷ್ಟಕವನ್ನು ಮುದ್ರಿಸಲಾಗುತ್ತದೆ.

ನಿಮ್ಮ ಮೊದಲ ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸಿದ್ದೀರಿ! ಈಗ ಅದನ್ನು ಮೌಲ್ಯಮಾಪನ ಮಾಡುವ ವಿಧಾನವನ್ನು ಕಂಡುಹಿಡಿಯಬೇಕು.

### ನಿಮ್ಮ ಮಾದರಿಯನ್ನು ಮೌಲ್ಯಮಾಪನ ಮಾಡಿ

ನಿಮ್ಮ ಮಾದರಿಯನ್ನು ಮೌಲ್ಯಮಾಪನ ಮಾಡಲು, ಹೀಗೆ ಕರೆಯಲಾಗುವ `walk forward` ಮೌಲ್ಯೀಕರಣವನ್ನು ಮಾಡಬಹುದು. ಪ್ರಾಯೋಗಿಕವಾಗಿ, ಹೊಸ ಡೇಟಾ ಲಭ್ಯವಾದಾಗಲೆಲ್ಲಾ ಕಾಲ ಸರಣಿ ಮಾದರಿಗಳಿಗೆ ಮರುತರಬೇತಿ ನೀಡಲಾಗುತ್ತದೆ. ಇದರಿಂದ ಪ್ರತಿ ಕಾಲ ಹಂತದಲ್ಲೂ ಮಾದರಿಗೆ ಅತ್ಯುತ್ತಮ ಮುನ್ಸೂಚನೆ ಮಾಡಲು ಸಾಧ್ಯವಾಗುತ್ತದೆ.

ಈ ತಂತ್ರವನ್ನು ಬಳಸಿ ಕಾಲ ಸರಣಿಯ ಆರಂಭದಿಂದ ಪ್ರಾರಂಭಿಸಿ, ತರಬೇತಿ ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಿ. ನಂತರ ಮುಂದಿನ ಕಾಲ ಹಂತದ ಬಗ್ಗೆ ಮುನ್ಸೂಚನೆ ಮಾಡಿ. ತಿಳಿದಿರುವ ಮೌಲ್ಯದೊಂದಿಗೆ ಮುನ್ಸೂಚನೆಯನ್ನು ಹೋಲಿಸಿ ಮೌಲ್ಯಮಾಪನ ಮಾಡಲಾಗುತ್ತದೆ. ನಂತರ ತಿಳಿದಿರುವ ಮೌಲ್ಯವನ್ನು ಸೇರಿಸುವಂತೆ ತರಬೇತಿ ಸೆಟ್ ಅನ್ನು ವಿಸ್ತರಿಸಿ, ಪ್ರಕ್ರಿಯೆಯನ್ನು ಪುನರಾವರ್ತಿಸಲಾಗುತ್ತದೆ.

> ಸೂಚನೆ: ಹೆಚ್ಚು ದಕ್ಷ ತರಬೇತಿಗಾಗಿ ತರಬೇತಿ ಸೆಟ್‌ನ ವಿಂಡೋವನ್ನು ಸ್ಥಿರವಾಗಿರಿಸಿ. ಹೀಗಾಗಿ, ತರಬೇತಿ ಸೆಟ್‌ಗೆ ಹೊಸ ವೀಕ್ಷಣೆಯನ್ನು ಸೇರಿಸಿದಾಗಲೆಲ್ಲಾ ಸೆಟ್‌ನ ಆರಂಭದಲ್ಲಿರುವ ವೀಕ್ಷಣೆಯನ್ನು ತೆಗೆದುಹಾಕಿ.

ಈ ಪ್ರಕ್ರಿಯೆಯು ಮಾದರಿಯು ಪ್ರಾಯೋಗಿಕವಾಗಿ ಹೇಗೆ ಕಾರ್ಯನಿರ್ವಹಿಸುತ್ತದೆ ಎಂಬುದರ ಹೆಚ್ಚು ದೃಢವಾದ ಅಂದಾಜನ್ನು ಒದಗಿಸುತ್ತದೆ. ಆದರೆ, ಇಷ್ಟೊಂದು ಮಾದರಿಗಳನ್ನು ರಚಿಸುವುದರಿಂದ ಗಣನೆಯ ವೆಚ್ಚ ಹೆಚ್ಚಾಗುತ್ತದೆ. ಡೇಟಾ ಚಿಕ್ಕದಾಗಿದ್ದರೆ ಅಥವಾ ಮಾದರಿ ಸರಳವಾಗಿದ್ದರೆ ಇದು ಸ್ವೀಕಾರಾರ್ಹ; ಆದರೆ ದೊಡ್ಡ ಪ್ರಮಾಣದಲ್ಲಿ ಸಮಸ್ಯೆಯಾಗಬಹುದು.

ವಾಕ್-ಫಾರ್ವರ್ಡ್ ಮೌಲ್ಯೀಕರಣವು ಕಾಲ ಸರಣಿ ಮಾದರಿ ಮೌಲ್ಯಮಾಪನದ ಅತ್ಯುತ್ತಮ ಮಾನದಂಡವಾಗಿದೆ ಮತ್ತು ನಿಮ್ಮ ಸ್ವಂತ ಪ್ರಾಜೆಕ್ಟ್‌ಗಳಿಗೆ ಇದನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ.

1. ಮೊದಲು, ಪ್ರತಿ HORIZON ಹಂತಕ್ಕೂ ಒಂದು ಪರೀಕ್ಷಾ ಡೇಟಾ ಬಿಂದುವನ್ನು ರಚಿಸಿ.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON+1):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='h')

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

    The data is shifted horizontally according to its horizon point.

1. ಪರೀಕ್ಷಾ ಡೇಟಾದ ಉದ್ದಕ್ಕೆ ಸಮನಾದ ಪುನರಾವರ್ತನೆಗಳಿರುವ ಲೂಪ್‌ನಲ್ಲಿ ಈ ಸ್ಲೈಡಿಂಗ್ ವಿಂಡೋ ವಿಧಾನವನ್ನು ಬಳಸಿ ಪರೀಕ್ಷಾ ಡೇಟಾದ ಮೇಲೆ ಮುನ್ಸೂಚನೆಗಳನ್ನು ಮಾಡಿ:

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

    ತರಬೇತಿ ನಡೆಯುವುದನ್ನು ನೀವು ವೀಕ್ಷಿಸಬಹುದು:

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

    ಔಟ್‌ಪುಟ್
    |     |            | ಟೈಮ್‌ಸ್ಟ್ಯಾಂಪ್ | h   | ಮುನ್ಸೂಚನೆ | ನಿಜವಾದ ಮೌಲ್ಯ   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### ಮಾದರಿಯ ನಿಖರತೆಯನ್ನು ಪರಿಶೀಲಿಸಿ

ನಿಮ್ಮ ಮಾದರಿಯ ಸರಾಸರಿ ಸಂಪೂರ್ಣ ಶೇಕಡಾವಾರು ದೋಷವನ್ನು ಪರೀಕ್ಷಿಸುವ ಮೂಲಕ ಅದರ ನಿಖರತೆಯನ್ನು ಪರಿಶೀಲಿಸಿ (MAPE) ಎಲ್ಲಾ ಮುನ್ಸೂಚನೆಗಳಲ್ಲೂ.

> **🧮 ಗಣಿತವನ್ನು ತೋರಿಸಿ**
>
> ![MAPE](../../../../translated_images/kn/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) ಮೇಲಿನ ಸೂತ್ರದಿಂದ ವ್ಯಾಖ್ಯಾನಿಸಲಾದ ಅನುಪಾತದ ರೂಪದಲ್ಲಿ ಮುನ್ಸೂಚನೆಯ ನಿಖರತೆಯನ್ನು ತೋರಿಸಲು ಬಳಸಲಾಗುತ್ತದೆ. ನಿಜವಾದ<sub>t</sub> ಮತ್ತು ಮುನ್ಸೂಚಿಸಲಾದ<sub>t</sub> ಗಳ ನಡುವಿನ ವ್ಯತ್ಯಾಸವನ್ನು ನಿಜವಾದ<sub>t</sub>ರಿಂದ ಭಾಗಿಸಲಾಗುತ್ತದೆ. "ಈ ಲೆಕ್ಕಾಚಾರದಲ್ಲಿನ ಸಂಪೂರ್ಣ ಮೌಲ್ಯವನ್ನು ಮುನ್ಸೂಚಿಸಲಾದ ಪ್ರತಿಯೊಂದು ಕಾಲ ಬಿಂದುವಿಗೂ ಒಟ್ಟುಗೂಡಿಸಿ, ಹೊಂದಿಸಿದ ಬಿಂದುಗಳ ಸಂಖ್ಯೆ n ರಿಂದ ಭಾಗಿಸಲಾಗುತ್ತದೆ." [ವಿಕಿಪೀಡಿಯಾ](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. ಸಮೀಕರಣವನ್ನು ಕೋಡ್‌ನಲ್ಲಿ ಬರೆಯಿರಿ:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. ಒಂದು ಹಂತದ MAPE ಅನ್ನು ಲೆಕ್ಕಹಾಕಿ:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    ಒಂದು ಹಂತದ ಮುನ್ಸೂಚನೆಯ MAPE: 0.5570581332313952 %

1. ಬಹು-ಹಂತದ ಮುನ್ಸೂಚನೆಯ MAPE ಅನ್ನು ಮುದ್ರಿಸಿ:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    ಕಡಿಮೆ ಮೌಲ್ಯ ಉತ್ತಮ: MAPE 10 ಇರುವ ಮುನ್ಸೂಚನೆಯು 10% ತಪ್ಪಾಗಿದೆ ಎಂದು ಪರಿಗಣಿಸಿ.

1. ಆದರೆ ಎಂದಿನಂತೆ, ಈ ರೀತಿಯ ನಿಖರತೆಯ ಮಾಪನವನ್ನು ದೃಶ್ಯರೂಪದಲ್ಲಿ ನೋಡುವುದು ಸುಲಭ, ಆದ್ದರಿಂದ ಇದನ್ನು ಚಿತ್ರಿಸೋಣ:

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
        ax = plt.plot(plot_df['timestamp'], plot_df['actual'], color='red', linewidth=4.0)
        ax = fig.add_subplot(111)
        for t in range(1, HORIZON+1):
            x = plot_df['timestamp'][(t-1):]
            y = plot_df['t+'+str(t)][0:len(x)]
            ax.plot(x, y, color='blue', linewidth=4*math.pow(.9,t), alpha=math.pow(0.8,t))

        ax.legend(loc='best')

    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![ಕಾಲ ಸರಣಿ ಮಾದರಿ](../../../../translated_images/kn/accuracy.2c47fe1bf15f44b3.webp)

🏆 ಉತ್ತಮ ನಿಖರತೆಯಿರುವ ಮಾದರಿಯನ್ನು ತೋರಿಸುವ ಬಹಳ ಸುಂದರವಾದ ಚಿತ್ರ. ಚೆನ್ನಾಗಿದೆ!

---

## 🚀ಸವಾಲು

ಸಮಯ ಸರಣಿ ಮಾದರಿಯ ನಿಖರತೆಯನ್ನು ಪರೀಕ್ಷಿಸುವ ವಿಧಾನಗಳನ್ನು ಆಳವಾಗಿ ಅಧ್ಯಯನ ಮಾಡಿ. ಈ ಪಾಠದಲ್ಲಿ ನಾವು MAPE ಅನ್ನು ಸ್ಪರ್ಶಿಸಿದ್ದೇವೆ, ಆದರೆ ನೀವು ಬಳಸಬಹುದಾದ ಇತರ ವಿಧಾನಗಳಿವೆಯೇ? ಅವುಗಳನ್ನು ಸಂಶೋಧಿಸಿ ಮತ್ತು ಟಿಪ್ಪಣಿಗಳನ್ನು ಸೇರಿಸಿ. ಒಂದು ಉಪಯುಕ್ತ ದಾಖಲೆಯನ್ನು ಕಾಣಬಹುದು [ಇಲ್ಲಿ](https://otexts.com/fpp2/accuracy.html)

## [ಉಪನ್ಯಾಸದ ನಂತರದ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## ಪರಿಶೀಲನೆ ಮತ್ತು ಸ್ವಯಂ ಅಧ್ಯಯನ

ಈ ಪಾಠವು ARIMA ಬಳಸಿ ಸಮಯ ಸರಣಿ ಮುನ್ಸೂಚನೆಯ ಮೂಲಭೂತ ಅಂಶಗಳನ್ನು ಮಾತ್ರ ಒಳಗೊಂಡಿದೆ. ನಿಮ್ಮ ಜ್ಞಾನವನ್ನು ಗಾಢಗೊಳಿಸಲು ಸ್ವಲ್ಪ ಸಮಯ ತೆಗೆದುಕೊಂಡು [ಈ ರೆಪೊಸಿಟರಿಯನ್ನು](https://microsoft.github.io/forecasting/) ಮತ್ತು ಸಮಯ ಸರಣಿ ಮಾದರಿಗಳನ್ನು ನಿರ್ಮಿಸುವ ಇತರ ವಿಧಾನಗಳನ್ನು ತಿಳಿಯಲು ಅದರ ವಿವಿಧ ಮಾದರಿ ಪ್ರಕಾರಗಳನ್ನು ಅನ್ವೇಷಿಸಿ.

## ನಿಯೋಜನೆ

[ಹೊಸ ARIMA ಮಾದರಿ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ಅಸ್ವೀಕಾರ**:
ಈ ದಸ್ತಾವೇಜು AI ಅನುವಾದ ಸೇವೆ [Co-op Translator](https://github.com/Azure/co-op-translator) ಬಳಸಿ ಅನುವಾದಿಸಲಾಗಿದೆ. ನಾವು ನಿಖರತೆಯನ್ನು ಸಾಧಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತಿದ್ದರೂ, ದಯವಿಟ್ಟು ಗಮನಿಸಿ, ಸ್ವಯಂಚಾಲಿತ ಅನುವಾದಗಳಲ್ಲಿ ದೋಷಗಳು ಅಥವಾ ಅಸಡ್ಡೆಗಳು ಇರಬಹುದು. ಮೂಲ ಭಾಷೆಯಲ್ಲಿರುವ ಮೂಲ ದಸ್ತಾವೇಜು ಪ್ರಾಮಾಣಿಕ ಮೂಲವೆಂದು ಪರಿಗಣಿಸಬೇಕು. ಪ್ರಮುಖ ಮಾಹಿತಿಗಾಗಿ, ವೃತ್ತಿಪರ ಮಾನವ ಅನುವಾದವನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ. ಈ ಅನುವಾದವನ್ನು ಬಳಸುವ ಮೂಲಕ ಉಂಟಾಗುವ ಯಾವುದೇ ತಪ್ಪು ಅರ್ಥಗಳ ಅಥವಾ ತಪ್ಪು ವ್ಯಾಖ್ಯಾನಗಳ ಬಗ್ಗೆ ನಾವು ಹೊಣೆಗಾರರಲ್ಲ.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->