# ARIMA کے ذریعے ٹائم سیریز کی پیش گوئی

پچھلے سبق میں آپ نے ٹائم سیریز کی پیش گوئی کے بارے میں کچھ سیکھا اور ایک ایسا ڈیٹاسیٹ لوڈ کیا جو ایک مدت کے دوران بجلی کے بوجھ میں اتار چڑھاؤ دکھاتا ہے۔

[![ARIMA کا تعارف](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 ویڈیو دیکھنے کے لیے اوپر دی گئی تصویر پر کلک کریں: ARIMA ماڈلز کا مختصر تعارف۔ مثال R میں پیش کی گئی ہے، لیکن تصورات ہر جگہ یکساں ہیں۔

## [سبق سے پہلے کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## تعارف

اس سبق میں آپ ماڈل بنانے کا ایک مخصوص طریقہ دریافت کریں گے، جس میں [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)استعمال ہوتے ہیں۔ ARIMA ماڈلز خاص طور پر ایسے ڈیٹا کو فٹ کرنے کے لیے موزوں ہیں جو [غیر ساکن ہو](https://wikipedia.org/wiki/Stationary_process).

## عمومی تصورات

ARIMA کے ساتھ کام کرنے کے لیے آپ کو چند تصورات جاننے کی ضرورت ہے:

- 🎓 **ساکن ہونا**. شماریاتی تناظر میں، ساکنیت سے مراد ایسا ڈیٹا ہے جس کی تقسیم وقت میں آگے پیچھے منتقل کرنے پر تبدیل نہ ہو۔ اس کے برعکس، غیر ساکن ڈیٹا میں رجحانات کے باعث اتار چڑھاؤ ہوتا ہے، جنہیں تجزیے کے لیے تبدیل کرنا ضروری ہے۔ مثال کے طور پر، موسمی اثرات ڈیٹا میں اتار چڑھاؤ پیدا کر سکتے ہیں، جنہیں 'موسمی تفاضل' کے عمل سے ختم کیا جا سکتا ہے۔

- 🎓 **[تفاضل لینا](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. شماریاتی تناظر میں ڈیٹا کا تفاضل لینا، غیر ساکن ڈیٹا کو اس کے غیر مستقل رجحان کو ہٹا کر ساکن بنانے کا عمل ہے۔ "تفاضل لینے سے ٹائم سیریز کی سطح میں تبدیلیاں ختم ہو جاتی ہیں، رجحان اور موسمی اثرات نکل جاتے ہیں، اور نتیجتاً ٹائم سیریز کا اوسط مستحکم ہو جاتا ہے۔" [Shixiong اور ساتھیوں کا مقالہ](https://arxiv.org/abs/1904.07632)

## ٹائم سیریز کے تناظر میں ARIMA

آئیے ARIMA کے اجزا کو سمجھتے ہیں تاکہ یہ بہتر طور پر جان سکیں کہ یہ ٹائم سیریز کے ماڈل بنانے اور اس کی پیش گوئیاں کرنے میں ہماری مدد کیسے کرتا ہے۔

- **AR — آٹو ریگریسیو کے لیے**. جیسا کہ نام سے ظاہر ہے، آٹو ریگریسیو ماڈلز آپ کے ڈیٹا میں پچھلی قدروں کا تجزیہ کرنے اور ان کے بارے میں مفروضے قائم کرنے کے لیے وقت میں پیچھے دیکھتے ہیں۔ ان پچھلی قدروں کو 'وقفے' (lags) کہا جاتا ہے۔ مثال کے طور پر ایسا ڈیٹا جس میں پنسلوں کی ماہانہ فروخت دکھائی گئی ہو۔ ہر مہینے کی کل فروخت کو ڈیٹاسیٹ میں ایک 'ارتقا پذیر متغیر' سمجھا جائے گا۔ یہ ماڈل اس طرح بنایا جاتا ہے کہ "دلچسپی کے ارتقا پذیر متغیر کو اس کی اپنی تاخیری (یعنی پچھلی) قدروں پر ریگریس کیا جاتا ہے۔" [ویکیپیڈیا](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — انٹیگریٹڈ کے لیے**. اسی نوعیت کے 'ARMA' ماڈلز کے برعکس، ARIMA میں 'I' اس کے *[انٹیگریٹڈ](https://wikipedia.org/wiki/Order_of_integration)* پہلو کی طرف اشارہ کرتا ہے۔ جب غیر ساکنیت ختم کرنے کے لیے تفاضل کے مراحل لاگو کیے جاتے ہیں تو ڈیٹا 'انٹیگریٹڈ' ہو جاتا ہے۔

- **MA — موونگ ایوریج کے لیے**. اس ماڈل کا [موونگ ایوریج](https://wikipedia.org/wiki/Moving-average_model) پہلو آؤٹ پٹ متغیر سے متعلق ہے، جس کا تعین وقفوں کی موجودہ اور پچھلی قدروں کا مشاہدہ کرکے کیا جاتا ہے۔

خلاصہ: ARIMA کا استعمال ماڈل کو ٹائم سیریز ڈیٹا کی مخصوص شکل کے ساتھ حتی الامکان بہتر طور پر فٹ کرنے کے لیے کیا جاتا ہے۔

## مشق — ARIMA ماڈل بنائیں

اس سبق کے [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) فولڈر کو کھولیں اور یہ [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) فائل تلاش کریں۔

1. نوٹ بک چلائیں تاکہ `statsmodels` Python لائبریری لوڈ ہو جائے؛ ARIMA ماڈلز کے لیے آپ کو اس کی ضرورت ہوگی۔

1. ضروری لائبریریاں لوڈ کریں

1. اب ڈیٹا کی تصویری نمائندگی کے لیے مزید چند کارآمد لائبریریاں لوڈ کریں:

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

1. ڈیٹا اس `/data/energy.csv` فائل سے لوڈ کرکے Pandas dataframe میں رکھیں اور اسے دیکھیں:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. جنوری 2012 سے دسمبر 2014 تک توانائی کے تمام دستیاب ڈیٹا کا پلاٹ بنائیں۔ کوئی حیرت کی بات نہیں ہونی چاہیے، کیونکہ یہ ڈیٹا ہم نے پچھلے سبق میں دیکھا تھا:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    اب ایک ماڈل بناتے ہیں!

### تربیتی اور آزمائشی ڈیٹاسیٹس بنائیں

گھنٹہ وار ریڈنگز کو وقت کے لحاظ سے تقسیم کریں، انہیں شفل نہ کریں۔ پہلے کی ریڈنگز سے تربیت شروع کریں، پھر ان بعد کی ریڈنگز کے مقابل پیش گوئیوں کو جانچیں جو ہر پیش گوئی کے وقت دستیاب نہیں تھیں۔

1. تربیت کے لیے 1 نومبر سے 29 دسمبر 2014 تک کا ڈیٹا استعمال کریں۔ آخری 48 گھنٹے، یعنی 30 اور 31 دسمبر، جانچ کے لیے رکھیں:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. فرق کو بصری طور پر دیکھیں:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![تربیتی اور آزمائشی ڈیٹا](../../../../translated_images/ur/train-test.8928d14e5b91fc94.webp)

### تربیت کے لیے ڈیٹا تیار کریں

اب آپ کو ڈیٹا کو فلٹر اور اسکیل کرکے تربیت کے لیے تیار کرنا ہے۔ ڈیٹاسیٹ کو صرف مطلوبہ اوقات اور کالموں تک محدود کریں، اور اسکیل کریں تاکہ ڈیٹا 0 سے 1 کے وقفے میں آ جائے۔

1. اصل ڈیٹاسیٹ کو فلٹر کریں تاکہ ہر سیٹ کے لیے صرف اوپر بیان کردہ اوقات اور مطلوبہ 'load' کالم کے ساتھ تاریخ شامل ہو:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    آپ ڈیٹا کی شکل دیکھ سکتے ہیں:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. ڈیٹا کو اسکیل کرکے مقررہ حد میں لائیں (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. اصل اور اسکیل کیے گئے ڈیٹا کو بصری طور پر دیکھیں:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![اصل](../../../../translated_images/ur/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/ur/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. اب جب آپ اسکیل کیے گئے ڈیٹا کو ایڈجسٹ کر چکے ہیں، تو آزمائشی ڈیٹا کو بھی اسکیل کر سکتے ہیں:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMA نافذ کریں

اب ARIMA نافذ کرنے کا وقت ہے! اب آپ `statsmodels` لائبریری استعمال کریں گے جسے آپ نے پہلے انسٹال کیا تھا۔

اب آپ کو کئی مراحل پر عمل کرنا ہوگا

   1. ماڈل بنانے کے لیے `SARIMAX()` کو کال کریں اور ماڈل کے پیرامیٹرز: p، d، اور q، نیز P، D، اور Q کی قدریں دیں۔
   2. fit فنکشن کو کال کرکے تربیتی ڈیٹا کے لیے ماڈل تیار کریں() فنکشن۔
   3. پیش گوئیاں کرنے کے لیے `forecast()` فنکشن کو کال کریں اور مراحل کی تعداد بتائیں (جس کی `horizon`) پیش گوئی کرنی ہے۔

> 🎓 ان تمام پیرامیٹرز کا مقصد کیا ہے؟ ARIMA ماڈل میں ٹائم سیریز کے اہم پہلوؤں—موسمی اثرات، رجحان اور شور—کا ماڈل بنانے کے لیے 3 پیرامیٹرز استعمال ہوتے ہیں۔ یہ پیرامیٹرز ہیں:

`p`ماڈل کے آٹو ریگریسیو پہلو سے متعلق پیرامیٹر، جس میں *پچھلی* قدریں شامل ہوتی ہیں۔
`d`ماڈل کے انٹیگریٹڈ حصے سے متعلق پیرامیٹر، جو *تفاضل لینے* (🎓 تفاضل لینا یاد ہے 👆؟) کی مقدار طے کرتا ہے جو ٹائم سیریز پر لاگو کی جائے۔
`q`ماڈل کے موونگ ایوریج حصے سے متعلق پیرامیٹر۔

> نوٹ: اگر آپ کے ڈیٹا میں موسمی پہلو موجود ہو—جیسا کہ اس ڈیٹا میں ہے—تو ہم موسمی ARIMA ماڈل استعمال کرتے ہیں (SARIMA)۔ اس صورت میں آپ کو پیرامیٹرز کا ایک اور مجموعہ استعمال کرنا ہوگا: `P`, `D`، اور `Q` جو انہی تعلقات کو بیان کرتے ہیں جنہیں `p`, `d`، اور `q`بیان کرتے ہیں، لیکن یہ ماڈل کے موسمی اجزا سے مطابقت رکھتے ہیں۔

1. اپنی پسند کی افق کی قدر مقرر کرکے شروع کریں۔ آئیے 3 گھنٹے آزماتے ہیں:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMA ماڈل کے پیرامیٹرز کی بہترین قدریں منتخب کرنا مشکل ہو سکتا ہے، کیونکہ اس میں کچھ موضوعی فیصلہ درکار ہوتا ہے اور وقت بھی لگتا ہے۔ آپ `auto_arima()` لائبریری کا [`pyramid` فنکشن استعمال کرنے پر غور کر سکتے ہیں](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. فی الحال اچھا ماڈل تلاش کرنے کے لیے کچھ قدریں خود منتخب کرکے آزمائیں۔

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    نتائج کی ایک جدول دکھائی جاتی ہے۔

آپ نے اپنا پہلا ماڈل بنا لیا ہے! اب ہمیں اس کی جانچ کرنے کا طریقہ تلاش کرنا ہے۔

### اپنے ماڈل کی جانچ کریں

اوپر دیا گیا خلاصہ تربیتی ڈیٹا پر فٹ کیے گئے ماڈل کو بیان کرتا ہے۔ یہ دیکھنے کے لیے کہ ماڈل بعد کے گھنٹوں کی کتنی اچھی پیش گوئی کرتا ہے، **واک فارورڈ جانچ**. ذیل کا لوپ حالیہ ترین 720 گھنٹہ وار ریڈنگز پر ماڈل فٹ کرتا ہے اور اگلے تین گھنٹوں کی پیش گوئی کرتا ہے، اس سے پہلے کہ ان میں سے کسی کا لوڈ دیکھا جائے۔

ہر پیش گوئی کے بعد، صرف پہلی نئی مشاہدہ شدہ لوڈ ویلیو شامل کریں اور سب سے پرانی ریڈنگ ہٹا دیں۔ اگلی پیش گوئی تین گھنٹے بعد نہیں بلکہ ایک گھنٹے بعد شروع ہوتی ہے۔ اس طرح تربیتی ونڈو کا سائز یکساں رہتا ہے، اگرچہ ہر مرحلے پر دوبارہ فٹ کرنے میں وقت لگتا ہے۔

1. سب سے پہلے، ہر HORIZON مرحلے کے لیے ایک آزمائشی ڈیٹا پوائنٹ بنائیں۔

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | لوڈ | لوڈ+1 | لوڈ+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. آزمائشی ڈیٹا پر پیش گوئیاں کرنے کے لیے یہ سلائیڈنگ ونڈو طریقہ استعمال کریں اور آزمائشی ڈیٹا کی لمبائی کے برابر لوپ چلائیں:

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

    آپ تربیت کا عمل دیکھ سکتے ہیں:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. پیش گوئیوں کا اصل لوڈ سے موازنہ کریں:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    آؤٹ پٹ
    |     |            | ٹائم اسٹیمپ | گھنٹہ   | پیش گوئی | اصل   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### ماڈل کی درستگی جانچیں

اپنی پیش گوئیوں کے اوسط مطلق فیصدی خطا کی جانچ کرکے (MAPE) کے ذریعے اپنے ماڈل کی درستگی جانچیں۔

> **🧮 حساب دکھائیں**
>
> ![MAPE](../../../../translated_images/ur/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) اوپر دیے گئے فارمولے سے متعین تناسب کی صورت میں پیش گوئی کی درستگی دکھانے کے لیے استعمال ہوتا ہے۔ اصل<sub>t</sub> اور پیش گوئی شدہ<sub>t</sub> کے فرق کو اصل<sub>t</sub>پر تقسیم کیا جاتا ہے۔ "اس حساب میں مطلق قدر کو ہر پیش گوئی شدہ وقت کے لیے جمع کیا جاتا ہے اور فٹ کیے گئے پوائنٹس کی تعداد n سے تقسیم کیا جاتا ہے۔" [ویکیپیڈیا](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. مساوات کو کوڈ میں لکھیں:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. ایک مرحلے کا MAPE حساب کریں:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    ایک مرحلے کی پیش گوئی کا MAPE:  0.5570581332313952 %

1. کئی مراحل کی پیش گوئی کا MAPE دکھائیں:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPE جتنا کم ہو، اتنا بہتر ہے۔ بنیادی معیار کے طور پر ہر پیش گوئی کے تینوں گھنٹوں کے لیے آخری مشاہدہ شدہ لوڈ کی پیش گوئی کرنے کی کوشش کریں۔ ہر بار پیش گوئی کے افق کے مطابق انہی آزمائشی گھنٹوں کے لیے اس کی خطا کا ماڈل کی خطا سے موازنہ کریں۔

1. لیکن ہمیشہ کی طرح، اس طرح کی درستگی کی پیمائش کو بصری طور پر دیکھنا آسان ہے، تو آئیے اس کا پلاٹ بناتے ہیں:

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

    ![ایک ٹائم سیریز ماڈل](../../../../translated_images/ur/accuracy.2c47fe1bf15f44b3.webp)

پیش گوئی کہاں لوڈ کے قریب رہتی ہے، اور کہاں کسی بلند چوٹی کو نہیں پکڑ پاتی؟

---

## 🚀 چیلنج

ٹائم سیریز ماڈل کی درستگی جانچنے کے طریقوں پر تحقیق کریں۔ اس سبق میں ہم نے MAPE کا ذکر کیا، لیکن کیا دوسرے طریقے بھی ہیں جنہیں آپ استعمال کر سکتے ہیں؟ ان پر تحقیق کرکے نوٹس لکھیں۔ ایک مفید دستاویز [یہاں](https://otexts.com/fpp2/accuracy.html)

## [سبق کے بعد کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## جائزہ اور خود مطالعہ

یہ سبق ARIMA کے ساتھ ٹائم سیریز کی پیش گوئی کے صرف بنیادی پہلوؤں کا احاطہ کرتا ہے۔ اپنی معلومات کو مزید گہرا کرنے کے لیے، کھوج لگائیں [اس ذخیرے](https://microsoft.github.io/forecasting/) اور اس کی مختلف ماڈل اقسام کو، تاکہ ٹائم سیریز ماڈلز بنانے کے دوسرے طریقے سیکھ سکیں۔

## اسائنمنٹ

[ایک نیا ARIMA ماڈل](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ڈس کلیمر**:
یہ دستاویز AI ترجمہ سروس [Co-op Translator](https://github.com/Azure/co-op-translator) کے ذریعے ترجمہ کی گئی ہے۔ جبکہ ہم درستگی کے لیے کوشاں ہیں، براہ کرم اس بات سے آگاہ رہیں کہ خودکار ترجمے میں غلطیاں یا عدم درستیاں ہو سکتی ہیں۔ اصل دستاویز اپنے مادری زبان میں مستند ماخذ سمجھی جائے گی۔ حساس معلومات کے لیے پیشہ ور انسانی ترجمہ کی سفارش کی جاتی ہے۔ اس ترجمے کے استعمال سے پیدا ہونے والی کسی بھی غلط فہمی یا غلط تشریح کی ذمہ داری ہم قبول نہیں کرتے۔
<!-- CO-OP TRANSLATOR DISCLAIMER END -->