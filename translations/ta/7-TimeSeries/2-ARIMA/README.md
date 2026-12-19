# ARIMA மூலம் காலத் தொடர் முன்னறிவிப்பு

முந்தைய பாடத்தில், காலத் தொடர் முன்னறிவிப்பைப் பற்றி ஓரளவு கற்றுக்கொண்டீர்கள்; மேலும் ஒரு குறிப்பிட்ட காலப்பகுதியில் மின் சுமையின் ஏற்ற இறக்கங்களைக் காட்டும் தரவுத்தொகுப்பை ஏற்றினீர்கள்.

[![ARIMA அறிமுகம்](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 வீடியோவைக் காண மேலுள்ள படத்தைக் கிளிக் செய்யவும்: ARIMA மாதிரிகள் பற்றிய சுருக்கமான அறிமுகம். எடுத்துக்காட்டு R மொழியில் செய்யப்பட்டுள்ளது; ஆனால் கருத்துகள் எல்லாவற்றுக்கும் பொதுவானவை.

## [பாடத்திற்கு முந்தைய வினாடி வினா](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## அறிமுகம்

இந்தப் பாடத்தில், மாதிரிகளை உருவாக்குவதற்கான ஒரு குறிப்பிட்ட முறையைப் பற்றி அறிந்துகொள்வீர்கள் [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA மாதிரிகள், பின்வருவனவற்றைக் காட்டும் தரவுகளுக்குப் பொருத்தமாக அமையும் [நிலையற்ற தன்மை](https://wikipedia.org/wiki/Stationary_process).

## பொதுவான கருத்துகள்

ARIMA-வுடன் பணிபுரிய, நீங்கள் அறிந்திருக்க வேண்டிய சில கருத்துகள் உள்ளன:

- 🎓 **நிலைத்தன்மை**. புள்ளியியல் நோக்கில், காலத்தில் மாற்றம் செய்தாலும் தரவின் பரவல் மாறாமல் இருப்பதே நிலைத்தன்மை எனப்படுகிறது. எனவே, நிலையற்ற தரவுகள் போக்குகளால் ஏற்படும் ஏற்ற இறக்கங்களைக் காட்டுகின்றன; அவற்றைப் பகுப்பாய்வு செய்ய, அவற்றை மாற்ற வேண்டும். எடுத்துக்காட்டாக, பருவநிலைத் தன்மை தரவில் ஏற்ற இறக்கங்களை ஏற்படுத்தலாம்; 'பருவகால வேறுபடுத்தல்' செயல்முறையின் மூலம் அவற்றை நீக்கலாம்.

- 🎓 **[வேறுபடுத்தல்](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. புள்ளியியல் நோக்கில், தரவை வேறுபடுத்துதல் என்பது, மாறாத போக்கை நீக்கி நிலையற்ற தரவை நிலைத்ததாக மாற்றும் செயல்முறையைக் குறிக்கிறது. "காலத் தொடரின் மட்டத்தில் ஏற்படும் மாற்றங்களை வேறுபடுத்தல் நீக்குகிறது; இதனால் போக்கும் பருவநிலைத் தன்மையும் நீங்கி, அதன் சராசரி நிலைப்படுத்தப்படுகிறது." [Shixiong மற்றும் பிறர் எழுதிய ஆய்வுக் கட்டுரை](https://arxiv.org/abs/1904.07632)

## காலத் தொடர் சூழலில் ARIMA

காலத் தொடர் தரவை மாதிரியாக்கவும், அதன் அடிப்படையில் முன்னறிவிப்புகளைச் செய்யவும் ARIMA எவ்வாறு உதவுகிறது என்பதை நன்றாகப் புரிந்துகொள்ள, அதன் பகுதிகளைப் பிரித்துப் பார்ப்போம்.

- **AR - தன்னளிப்புக்கானது**. பெயர் குறிப்பிடுவது போல, தன்னளிப்பு மாதிரிகள் உங்கள் தரவிலுள்ள முந்தைய மதிப்புகளைப் பகுப்பாய்வு செய்து அவற்றைப் பற்றிய அனுமானங்களை உருவாக்கக் காலத்தில் 'பின்னோக்கிப்' பார்க்கின்றன. இந்த முந்தைய மதிப்புகள் 'பின்னடைவுகள்' எனப்படும். பென்சில்களின் மாதாந்திர விற்பனையைக் காட்டும் தரவு இதற்கு ஓர் எடுத்துக்காட்டு. ஒவ்வொரு மாதத்தின் மொத்த விற்பனையும் தரவுத்தொகுப்பில் 'மாறிவரும் மாறி' எனக் கருதப்படும். இந்த மாதிரி, "ஆர்வமுள்ள மாறிவரும் மாறி அதன் சொந்தப் பின்னடைவு மதிப்புகளின் அடிப்படையில் பின்னடைவு செய்யப்படுகிறது (அதாவது, முந்தைய) மதிப்புகள்." [விக்கிப்பீடியா](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I - ஒருங்கிணைப்புக்கானது**. இதேபோன்ற 'ARMA' மாதிரிகளிலிருந்து மாறுபட்டு, ARIMA-வில் உள்ள 'I' என்பது அதன் *[ஒருங்கிணைந்த](https://wikipedia.org/wiki/Order_of_integration)* தன்மையைக் குறிக்கிறது. நிலைத்தன்மையற்ற தன்மையை நீக்க, வேறுபடுத்தல் படிகள் பயன்படுத்தப்படும்போது தரவு 'ஒருங்கிணைக்கப்படுகிறது'.

- **MA - நகரும் சராசரிக்கானது**. இந்த மாதிரியின் [நகரும் சராசரி](https://wikipedia.org/wiki/Moving-average_model) தன்மை என்பது, பின்னடைவுகளின் தற்போதைய மற்றும் முந்தைய மதிப்புகளைக் கவனிப்பதன் மூலம் தீர்மானிக்கப்படும் வெளியீட்டு மாறியைக் குறிக்கிறது.

சுருக்கமாக: காலத் தொடர் தரவின் தனித்துவமான வடிவத்திற்குப் பொருந்தும் வகையில் மாதிரியை முடிந்தவரை துல்லியமாக உருவாக்க ARIMA பயன்படுகிறது.

## பயிற்சி - ARIMA மாதிரியை உருவாக்குதல்

இந்தப் பாடத்தின் [_/பணிக்_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) கோப்புறையைத் திறந்து, [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) கோப்பைக் கண்டறியவும்.

1. குறிப்பேட்டை இயக்கி, `statsmodels` நூலகத்தை ஏற்றவும்; ARIMA மாதிரிகளுக்கு இது தேவைப்படும்.

1. தேவையான நூலகங்களை ஏற்றவும்

1. அடுத்து, தரவை வரைபடமாக்கப் பயன்படும் மேலும் சில நூலகங்களை ஏற்றவும்:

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

1. தரவை `/data/energy.csv` கோப்பிலிருந்து Pandas தரவுச் சட்டகத்தில் ஏற்றி, அதைப் பாருங்கள்:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. ஜனவரி 2012 முதல் டிசம்பர் 2014 வரை கிடைக்கும் ஆற்றல் தரவு அனைத்தையும் வரைபடமாக்கவும். கடந்த பாடத்தில் இந்தத் தரவைப் பார்த்ததால், ஆச்சரியப்பட எதுவும் இருக்காது:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    இப்போது, ஒரு மாதிரியை உருவாக்குவோம்!

### பயிற்சி மற்றும் சோதனைத் தரவுத்தொகுப்புகளை உருவாக்குதல்

மணிநேர அளவீடுகளை நேர வரிசைப்படி பிரிக்கவும்; அவற்றைக் கலக்க வேண்டாம். முந்தைய அளவீடுகளைப் பயிற்சிக்குப் பயன்படுத்தி, ஒவ்வொரு முன்னறிவிப்பும் செய்யப்பட்டபோது கிடைக்காத பிந்தைய அளவீடுகளுடன் முன்னறிவிப்புகளைச் சரிபார்க்கவும்.

1. 2014 நவம்பர் 1 முதல் டிசம்பர் 29 வரை பயிற்சிக்குப் பயன்படுத்தவும். டிசம்பர் 30 மற்றும் 31 ஆகிய கடைசி 48 மணிநேரத்தைச் சோதனைக்காக வைத்திருக்கவும்:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. வேறுபாடுகளைப் படமாகக் காட்டவும்:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![பயிற்சி மற்றும் சோதனைத் தரவு](../../../../translated_images/ta/train-test.8928d14e5b91fc94.webp)

### பயிற்சிக்காகத் தரவைத் தயாரித்தல்

இப்போது, தரவை வடிகட்டி அளவிடுவதன் மூலம் பயிற்சிக்காகத் தயாரிக்க வேண்டும். உங்களுக்குத் தேவையான காலப்பகுதிகளையும் நெடுவரிசைகளையும் மட்டும் சேர்க்குமாறு தரவுத்தொகுப்பை வடிகட்டவும்; மேலும், தரவு 0 முதல் 1 வரையிலான இடைவெளியில் வருமாறு அளவிடவும்.

1. குறிப்பிட்ட காலப்பகுதிகளை மட்டும் சேர்க்கும் வகையில் அசல் தரவுத்தொகுப்பை வடிகட்டவும்; மேலும், தேவைப்படும் 'load' நெடுவரிசையையும் தேதியையும் மட்டும் சேர்க்கவும்:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    தரவின் வடிவத்தைப் பார்க்கலாம்:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. தரவை இந்த வரம்பிற்குள் அளவிடவும் (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. அசல் தரவையும் அளவிடப்பட்ட தரவையும் படமாகக் காட்டவும்:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![அசல்](../../../../translated_images/ta/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/ta/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. அளவிடப்பட்ட தரவைச் சரிசெய்துவிட்டதால், இப்போது சோதனைத் தரவையும் அளவிடலாம்:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMA-வைச் செயல்படுத்துதல்

ARIMA-வைச் செயல்படுத்துவதற்கான நேரம் இது! இப்போது நீங்கள் முன்பு நிறுவிய `statsmodels` நூலகத்தைப் பயன்படுத்துவீர்கள்.

இப்போது நீங்கள் சில படிகளைப் பின்பற்ற வேண்டும்

   1. அழைப்பதன் மூலம் மாதிரியை வரையறுக்கவும் `SARIMAX()` மாதிரி அளவுருக்களான p, d, q மற்றும் P, D, Q ஆகியவற்றை வழங்கவும்.
   2. fit-ஐ அழைப்பதன் மூலம் பயிற்சித் தரவுக்கான மாதிரியைத் தயாரிக்கவும்() செயல்பாடு.
   3. அழைத்து முன்னறிவிப்புகளை உருவாக்கவும் `forecast()` மேலும், படிகளின் எண்ணிக்கையைக் குறிப்பிடவும் (நீங்கள் `horizon`) முன்னறிவிக்க வேண்டும்.

> 🎓 இந்த அளவுருக்கள் எதற்காக? ARIMA மாதிரியில், காலத் தொடரின் முக்கிய அம்சங்களான பருவநிலைத் தன்மை, போக்கு மற்றும் இரைச்சல் ஆகியவற்றை மாதிரியாக்க 3 அளவுருக்கள் பயன்படுகின்றன. அவை:

`p`: மாதிரியின் தன்னளிப்புப் பகுதிக்குரிய அளவுரு; இது *முந்தைய* மதிப்புகளை உள்ளடக்குகிறது.
`d`: மாதிரியின் ஒருங்கிணைந்த பகுதிக்குரிய அளவுரு; இது *வேறுபடுத்தலின்* (🎓 வேறுபடுத்தலை நினைவில் கொள்ளுங்கள் 👆?) காலத் தொடரில் பயன்படுத்த வேண்டிய அளவைப் பாதிக்கிறது.
`q`: மாதிரியின் நகரும் சராசரிப் பகுதிக்குரிய அளவுரு.

> குறிப்பு: உங்கள் தரவில் பருவநிலைத் தன்மை இருந்தால் — இந்தத் தரவில் உள்ளது — பருவகால ARIMA மாதிரியைப் பயன்படுத்துவோம் (SARIMA). அப்படியானால், மற்றொரு தொகுதி அளவுருக்களைப் பயன்படுத்த வேண்டும்: `P`, `D`, மற்றும் `Q` இவை, `p`, `d`, மற்றும் `q`ஆகியவற்றைப் போன்ற தொடர்புகளைக் குறிக்கின்றன; ஆனால் மாதிரியின் பருவகாலக் கூறுகளுக்குப் பொருந்தும்.

1. உங்களுக்கு விருப்பமான முன்னறிவிப்பு கால அளவை முதலில் அமைக்கவும். 3 மணிநேரம் முயற்சிப்போம்:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMA மாதிரியின் அளவுருக்களுக்கு உகந்த மதிப்புகளைத் தேர்ந்தெடுப்பது சவாலானதாக இருக்கலாம்; ஏனெனில் இது ஓரளவு தனிப்பட்ட முடிவையும் அதிக நேரத்தையும் தேவைப்படுத்துகிறது. இதைப் பயன்படுத்தலாம் `auto_arima()` செயல்பாட்டை [`pyramid` நூலகத்திலிருந்து](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. இப்போதைக்கு, நல்ல மாதிரியைக் கண்டறிய சில மதிப்புகளை நீங்களே தேர்ந்தெடுத்துப் பாருங்கள்.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    முடிவுகளின் அட்டவணை அச்சிடப்படும்.

உங்கள் முதல் மாதிரியை உருவாக்கிவிட்டீர்கள்! இப்போது அதை மதிப்பிடுவதற்கான வழியைக் கண்டறிய வேண்டும்.

### உங்கள் மாதிரியை மதிப்பிடுங்கள்

மேலுள்ள சுருக்கம் பயிற்சித் தரவுக்கான பொருத்தத்தைக் காட்டுகிறது. பிந்தைய மணிநேரங்களை மாதிரி எவ்வளவு நன்றாக முன்னறிவிக்கிறது என்பதைப் பார்க்க, இதைப் பயன்படுத்தவும் **முன்னோக்கி நகர்த்திச் சோதித்தல்**. கீழுள்ள வளையம், மிக அண்மைய 720 மணிநேர அளவீடுகளுக்குப் பொருந்தும் மாதிரியை உருவாக்கி, அவற்றின் சுமை மதிப்புகள் கிடைக்கும் முன்பே அடுத்த மூன்று மணிநேரங்களைக் கணிக்கிறது.

ஒவ்வொரு முன்னறிவிப்புக்குப் பிறகும், புதிதாகக் கவனிக்கப்பட்ட முதல் சுமை மதிப்பை மட்டும் சேர்த்து, மிகப் பழைய அளவீட்டை நீக்கவும். அடுத்த முன்னறிவிப்பு மூன்று மணிநேரம் கழித்து அல்ல, ஒரு மணிநேரம் கழித்து தொடங்கும். இதனால் பயிற்சிச் சாளரத்தின் அளவு ஒரே மாதிரியாக இருக்கும்; ஆனால் ஒவ்வொரு படியிலும் மாதிரியை மீண்டும் பொருத்த நேரம் ஆகும்.

1. முதலில், ஒவ்வொரு HORIZON படிக்கும் ஒரு சோதனைத் தரவுப் புள்ளியை உருவாக்கவும்.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | சுமை | சுமை+1 | சுமை+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. சோதனைத் தரவின் நீளத்துக்குச் சமமான அளவில் வளையத்தைப் பயன்படுத்தி, இந்த நகரும் சாளர அணுகுமுறையால் முன்னறிவிப்புகளை உருவாக்கவும்:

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

    பயிற்சி நடைபெறுவதைப் பார்க்கலாம்:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. முன்னறிவிப்புகளை உண்மையான சுமையுடன் ஒப்பிடவும்:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    வெளியீடு
    |     |            | நேரமுத்திரை | மணிநேரம்   | முன்னறிவிப்பு | உண்மையான மதிப்பு   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### மாதிரியின் துல்லியத்தைச் சரிபார்க்கவும்

மாதிரியின் சராசரி முழுமையான சதவீதப் பிழையைச் சோதித்து அதன் துல்லியத்தைச் சரிபார்க்கவும் (MAPE) எல்லா முன்னறிவிப்புகளிலும்.

> **🧮 கணிதத்தைப் பாருங்கள்**
>
> ![MAPE](../../../../translated_images/ta/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) மேலுள்ள சூத்திரத்தால் வரையறுக்கப்படும் விகிதமாக முன்னறிவிப்பின் துல்லியத்தைக் காட்டப் பயன்படுகிறது. உண்மையான<sub>t</sub> மற்றும் முன்னறிவிக்கப்பட்ட<sub>t</sub> ஆகியவற்றுக்கிடையிலான வேறுபாடு, உண்மையான<sub>t</sub>ஆல் வகுக்கப்படுகிறது. "இந்தக் கணக்கீட்டில், முன்னறிவிக்கப்பட்ட ஒவ்வொரு நேரப் புள்ளிக்குமான முழுமையான மதிப்புகளைக் கூட்டி, பொருத்தப்பட்ட புள்ளிகளின் எண்ணிக்கையான n-ஆல் வகுக்க வேண்டும்." [விக்கிப்பீடியா](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. சமன்பாட்டை நிரலாக்கக் குறியீடாக எழுதவும்:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. ஒரு படிக்கான MAPE-ஐக் கணக்கிடவும்:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    ஒரு படி முன்னறிவிப்பு MAPE: 0.5570581332313952 %

1. பல படி முன்னறிவிப்புக்கான MAPE-ஐ அச்சிடவும்:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    குறைந்த MAPE சிறந்தது. ஒப்பீட்டுக்கான அடிப்படையாக, ஒவ்வொரு முன்னறிவிப்பின் மூன்று மணிநேரங்களுக்கும் கடைசியாகக் கவனிக்கப்பட்ட சுமையையே கணித்துப் பாருங்கள். ஒரே முன்னறிவிப்பு கால அளவிலுள்ள அதே சோதனை மணிநேரங்களுக்கு, அதன் பிழையை மாதிரியின் பிழையுடன் ஒப்பிடுங்கள்.

1. வழக்கம்போல, இந்த வகையான துல்லிய அளவீட்டை நேரடியாகப் பார்ப்பது எளிது; எனவே அதை வரைபடமாக்குவோம்:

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

    ![ஒரு காலத் தொடர் மாதிரி](../../../../translated_images/ta/accuracy.2c47fe1bf15f44b3.webp)

முன்னறிவிப்பு எங்கு சுமையை நெருக்கமாகப் பின்தொடர்கிறது, எங்கு உச்ச மதிப்பைத் தவறவிடுகிறது?

---

## 🚀சவால்

காலத் தொடர் மாதிரியின் துல்லியத்தைச் சோதிக்கும் வழிகளை ஆராயுங்கள். இந்தப் பாடத்தில் MAPE பற்றி அறிமுகப்படுத்தினோம்; இதற்கு வேறு முறைகளும் உள்ளனவா? அவற்றை ஆராய்ந்து குறிப்பெடுங்கள். உதவக்கூடிய ஆவணம் ஒன்று [இங்கே](https://otexts.com/fpp2/accuracy.html)

## [பாடத்திற்குப் பிந்தைய வினாடி வினா](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## மீளாய்வு மற்றும் சுயப் படிப்பு

இந்தப் பாடம் ARIMA மூலம் காலத் தொடர் முன்னறிவிப்பின் அடிப்படைகளை மட்டுமே எடுத்துரைக்கிறது. உங்கள் அறிவை மேலும் ஆழப்படுத்த, [இந்தக் களஞ்சியத்தை](https://microsoft.github.io/forecasting/) ஆராய்ந்து, அதன் பல்வேறு மாதிரி வகைகள் மூலம் காலத் தொடர் மாதிரிகளை உருவாக்குவதற்கான பிற வழிகளைக் கற்றுக்கொள்ளுங்கள்.

## பணி

[ஒரு புதிய ARIMA மாதிரி](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**மறுப்பு**:
இந்த ஆவணம் AI மொழிபெயர்ப்பு சேவை [Co-op Translator](https://github.com/Azure/co-op-translator) பயன்படுத்தி மொழிபெயர்க்கப்பட்டுள்ளது. நாங்கள் துல்லியத்திற்காக முயற்சி செய்துள்ளோம், ஆனால் தானாக செய்யப்படும் மொழிபெயர்ப்புகளில் பிழைகள் அல்லது தவறுகள் இருக்கலாம் என்பதை கவனத்தில் கொள்ளவும். அசல் ஆவணம் அதன் தாய்மொழியில் அதிகாரப்பூர்வ ஆதாரமாக கருதப்பட வேண்டும். முக்கியமான தகவல்களுக்கு, தொழில்நுட்பமான மனித மொழிபெயர்ப்பு பரிந்துரைக்கப்படுகிறது. இந்த மொழிபெயர்ப்பைப் பயன்படுத்துவதால் ஏற்படும் எந்த தவறான புரிதல்கள் அல்லது தவறான விளக்கத்திற்கும் நாங்கள் பொறுப்பில்வில்லை.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->