# پیش‌بینی سری‌های زمانی با ARIMA

در درس قبلی، کمی دربارهٔ پیش‌بینی سری‌های زمانی آموختید و مجموعه‌داده‌ای را بارگیری کردید که نوسان‌های بار الکتریکی را در یک بازهٔ زمانی نشان می‌داد.

[![مقدمه‌ای بر ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 برای دیدن ویدیو روی تصویر بالا کلیک کنید: مقدمه‌ای کوتاه بر مدل‌های ARIMA. مثال با R انجام شده است، اما مفاهیم آن همگانی هستند.

## [آزمون پیش از درس](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## مقدمه

در این درس، روش خاصی برای ساخت مدل با [ARIMA: *خود*کار*ر*گرسیو *یکپارچه*شده *میانگین*متحرک *میانگین*متحرک](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). مدل‌های ARIMA به‌ویژه برای برازش داده‌هایی مناسب‌اند که [ناایستا](https://wikipedia.org/wiki/Stationary_process).

## مفاهیم کلی

برای کار با ARIMA، باید با چند مفهوم آشنا باشید:

- 🎓 **ایستایی**. از دیدگاه آماری، ایستایی به داده‌هایی گفته می‌شود که توزیع آن‌ها با جابه‌جایی در زمان تغییر نمی‌کند. بنابراین، داده‌های ناایستا نوسان‌هایی را نشان می‌دهند که ناشی از روندها هستند و برای تحلیل باید تبدیل شوند. برای مثال، فصلی‌بودن می‌تواند نوسان‌هایی در داده‌ها ایجاد کند که با فرایند «تفاضل‌گیری فصلی» حذف می‌شوند.

- 🎓 **[تفاضل‌گیری](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. تفاضل‌گیری داده‌ها، از دیدگاه آماری، به فرایند تبدیل داده‌های ناایستا به داده‌های ایستا با حذف روند غیرثابت آن‌ها گفته می‌شود. «تفاضل‌گیری تغییرات سطح یک سری زمانی را حذف می‌کند و روند و فصلی‌بودن را از بین می‌برد؛ در نتیجه میانگین سری زمانی را تثبیت می‌کند.» [مقالهٔ Shixiong و همکاران](https://arxiv.org/abs/1904.07632)

## ARIMA در چارچوب سری‌های زمانی

بیایید اجزای ARIMA را باز کنیم تا بهتر بفهمیم چگونه به مدل‌سازی سری‌های زمانی و پیش‌بینی آن‌ها کمک می‌کند.

- **AR برای خودرگرسیو**. مدل‌های خودرگرسیو، همان‌طور که از نامشان پیداست، برای تحلیل مقادیر پیشین داده‌ها و برآورد دربارهٔ آن‌ها به گذشته «نگاه می‌کنند». این مقادیر پیشین «وقفه‌ها» نامیده می‌شوند. برای مثال، داده‌هایی را در نظر بگیرید که فروش ماهانهٔ مداد را نشان می‌دهند. مجموع فروش هر ماه در مجموعه‌داده یک «متغیر در حال تحول» به‌شمار می‌رود. این مدل به‌گونه‌ای ساخته می‌شود که «متغیر موردنظر در حال تحول بر وقفه‌دار خودش رگرسیون می‌شود؛ (یعنی مقادیر قبلی) .» [ویکی‌پدیا](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I برای یکپارچه‌شده**. برخلاف مدل‌های مشابه «ARMA»، حرف «I» در ARIMA به جنبهٔ *[یکپارچه‌شده](https://wikipedia.org/wiki/Order_of_integration)* آن اشاره دارد. داده‌ها زمانی «یکپارچه‌شده» هستند که برای حذف ناایستایی، مراحل تفاضل‌گیری روی آن‌ها اعمال شود.

- **MA برای میانگین متحرک**. جنبهٔ [میانگین متحرک](https://wikipedia.org/wiki/Moving-average_model) این مدل به متغیر خروجی اشاره دارد که با مشاهدهٔ مقادیر جاری و گذشتهٔ وقفه‌ها تعیین می‌شود.

خلاصه اینکه: از ARIMA برای برازش هرچه نزدیک‌تر مدل به شکل خاص داده‌های سری زمانی استفاده می‌شود.

## تمرین — ساخت مدل ARIMA

پوشهٔ [_/کاری_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) این درس را باز کنید و فایل [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) را پیدا کنید.

1. نوت‌بوک را اجرا کنید تا کتابخانهٔ `statsmodels` پایتون بارگیری شود؛ برای مدل‌های ARIMA به آن نیاز دارید.

1. کتابخانه‌های لازم را بارگیری کنید

1. حالا چند کتابخانهٔ دیگرِ مفید برای ترسیم داده‌ها را بارگیری کنید:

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

1. داده‌ها را از فایل `/data/energy.csv` بارگیری کنید، آن‌ها را در یک چارچوب دادهٔ Pandas قرار دهید و نگاهی به آن بیندازید:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. همهٔ داده‌های انرژی موجود را از ژانویهٔ ۲۰۱۲ تا دسامبر ۲۰۱۴ ترسیم کنید. نباید چیز غیرمنتظره‌ای ببینید، چون این داده‌ها را در درس قبل دیدیم:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    حالا بیایید یک مدل بسازیم!

### مجموعه‌داده‌های آموزش و آزمون را ایجاد کنید

خوانش‌های ساعتی را بر اساس زمان، بدون به‌هم‌زدن ترتیبشان، تقسیم کنید. برای آموزش از خوانش‌های قدیمی‌تر شروع کنید و سپس پیش‌بینی‌ها را با خوانش‌های بعدی بسنجید؛ خوانش‌هایی که هنگام هر پیش‌بینی هنوز در دسترس نبودند.

1. از ۱ نوامبر تا ۲۹ دسامبر ۲۰۱۴ را برای آموزش به کار ببرید. ۴۸ ساعت پایانی، یعنی ۳۰ و ۳۱ دسامبر، را برای آزمون نگه دارید:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. تفاوت‌ها را مصورسازی کنید:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![داده‌های آموزش و آزمون](../../../../translated_images/fa/train-test.8928d14e5b91fc94.webp)

### داده‌ها را برای آموزش آماده کنید

اکنون باید داده‌ها را با فیلترکردن و مقیاس‌بندی برای آموزش آماده کنید. مجموعه‌داده را طوری فیلتر کنید که فقط بازه‌های زمانی و ستون‌های موردنیاز را در بر بگیرد و آن را مقیاس‌بندی کنید تا مقادیر در بازهٔ ۰ تا ۱ قرار بگیرند.

1. مجموعه‌دادهٔ اصلی را فیلتر کنید تا فقط بازه‌های زمانی ذکرشده برای هر مجموعه و ستون موردنیاز یعنی «load» به‌علاوهٔ تاریخ را در بر بگیرد:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    شکل داده‌ها را می‌توانید ببینید:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. داده‌ها را طوری مقیاس‌بندی کنید که در بازهٔ (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. داده‌های اصلی را در برابر داده‌های مقیاس‌بندی‌شده مصورسازی کنید:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![اصلی](../../../../translated_images/fa/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/fa/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. حالا که داده‌ها را مقیاس‌بندی کرده‌اید، می‌توانید داده‌های آزمون را مقیاس‌بندی کنید:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### پیاده‌سازی ARIMA

زمان پیاده‌سازی ARIMA رسیده است! اکنون از کتابخانهٔ `statsmodels` که پیش‌تر نصب کردید استفاده می‌کنید.

حالا باید چند مرحله را دنبال کنید

   1. مدل را با فراخوانی `SARIMAX()` تعریف کنید و پارامترهای مدل را وارد کنید: پارامترهای p، d و q و نیز P، D و Q.
   2. با فراخوانی تابع fit، مدل را برای داده‌های آموزش آماده کنید() تابع.
   3. با فراخوانی تابع `forecast()` و مشخص‌کردن تعداد گام‌ها، پیش‌بینی‌ها را انجام دهید (که `horizon`) باید پیش‌بینی شوند.

> 🎓 این پارامترها چه کاربردی دارند؟ در مدل ARIMA از ۳ پارامتر برای مدل‌سازی جنبه‌های اصلی یک سری زمانی استفاده می‌شود: فصلی‌بودن، روند و نویز. این پارامترها عبارت‌اند از:

`p`: پارامتر مربوط به جنبهٔ خودرگرسیو مدل که شامل مقادیر *گذشته* می‌شود.
`d`: پارامتر مربوط به بخش یکپارچه‌شدهٔ مدل که بر میزان *تفاضل‌گیری* (🎓 یادتان هست تفاضل‌گیری چیست؟ 👆) اعمال‌شده بر سری زمانی اثر می‌گذارد.
`q`: پارامتر مربوط به بخش میانگین متحرک مدل.

> نکته: اگر داده‌های شما جنبه‌ای فصلی داشته باشند ــ که این داده‌ها دارند ــ از مدل فصلی ARIMA استفاده می‌کنیم (SARIMA). در این صورت باید از مجموعهٔ دیگری از پارامترها استفاده کنید: `P`, `D`، و `Q` که همان ارتباط‌های `p`, `d`، و `q`را توصیف می‌کنند، اما به مؤلفه‌های فصلی مدل مربوط‌اند.

1. ابتدا مقدار افق دلخواهتان را تعیین کنید. بیایید ۳ ساعت را امتحان کنیم:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    انتخاب بهترین مقادیر برای پارامترهای مدل ARIMA می‌تواند دشوار باشد، چون تا حدی سلیقه‌ای و زمان‌بر است. می‌توانید استفاده از یک تابع `auto_arima()` را از کتابخانهٔ [`pyramid` در نظر بگیرید](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. فعلاً چند انتخاب دستی را امتحان کنید تا مدل خوبی پیدا کنید.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    جدولی از نتایج چاپ می‌شود.

اولین مدل خود را ساختید! حالا باید راهی برای ارزیابی آن پیدا کنیم.

### مدل خود را ارزیابی کنید

خلاصهٔ بالا برازش مدل به داده‌های آموزش را توصیف می‌کند. برای بررسی اینکه مدل تا چه اندازه ساعت‌های بعدی را پیش‌بینی می‌کند، از **ارزیابی پیش‌رونده**. استفاده کنید. حلقهٔ زیر مدلی را با جدیدترین ۷۲۰ خوانش ساعتی برازش می‌دهد و پیش از مشاهدهٔ بار هر یک از سه ساعت بعدی، آن‌ها را پیش‌بینی می‌کند.

پس از هر پیش‌بینی، فقط اولین مقدار بارِ تازه‌مشاهده‌شده را اضافه کنید و قدیمی‌ترین خوانش را حذف کنید. پیش‌بینی بعدی یک ساعت جلوتر آغاز می‌شود، نه سه ساعت. به این ترتیب اندازهٔ پنجرهٔ آموزش ثابت می‌ماند، هرچند برازش دوباره در هر مرحله زمان‌بر است.

1. ابتدا برای هر گام از HORIZON یک نقطهٔ دادهٔ آزمون ایجاد کنید.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | بار | بار+۱ | بار+۲ |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. با استفاده از این روش پنجرهٔ لغزان، در حلقه‌ای به طول داده‌های آزمون پیش‌بینی‌هایی انجام دهید:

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

    می‌توانید فرایند آموزش را ببینید:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. پیش‌بینی‌ها را با بار واقعی مقایسه کنید:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    خروجی
    |     |            | مُهر زمانی | ساعت   | پیش‌بینی | واقعی   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### دقت مدل را بررسی کنید

دقت مدل را با محاسبهٔ میانگین درصد خطای مطلق آن بررسی کنید (MAPE) در همهٔ پیش‌بینی‌ها.

> **🧮 ریاضیات را نشان بده**
>
> ![MAPE](../../../../translated_images/fa/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) برای نشان‌دادن دقت پیش‌بینی به‌صورت نسبتی استفاده می‌شود که در فرمول بالا تعریف شده است. اختلاف میان مقدار واقعی<sub>t</sub> و مقدار پیش‌بینی‌شدهٔ<sub>t</sub> بر مقدار واقعی<sub>t</sub>تقسیم می‌شود. «مقدار مطلق این محاسبه برای هر نقطهٔ زمانیِ پیش‌بینی‌شده جمع می‌شود و بر تعداد نقاط برازش‌شده، یعنی n، تقسیم می‌شود.» [ویکی‌پدیا](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. معادله را به کد تبدیل کنید:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. MAPE یک گام را محاسبه کنید:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE پیش‌بینی یک‌گام: 0.5570581332313952 %

1. MAPE پیش‌بینی چندگامی را چاپ کنید:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPE کمتر بهتر است. برای مقایسه، بار مشاهده‌شدهٔ آخر را برای هر سه ساعتِ هر پیش‌بینی در نظر بگیرید. خطای آن را با خطای مدل برای همان ساعت‌های آزمون و در هر افق پیش‌بینی مقایسه کنید.

1. اما مثل همیشه، دیدن این نوع سنجش دقت در نمودار آسان‌تر است؛ پس بیایید آن را ترسیم کنیم:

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

    ![یک مدل سری زمانی](../../../../translated_images/fa/accuracy.2c47fe1bf15f44b3.webp)

پیش‌بینی در کجا با بار همخوانی نزدیکی دارد و در کجا اوج را از دست می‌دهد؟

---

## 🚀 چالش

روش‌های سنجش دقت یک مدل سری زمانی را بررسی کنید. در این درس به MAPE اشاره کردیم، اما آیا روش‌های دیگری هم می‌توانید به کار ببرید؟ دربارهٔ آن‌ها پژوهش کنید و توضیح دهید. سند مفیدی را می‌توانید [اینجا](https://otexts.com/fpp2/accuracy.html)

## [آزمون پس از درس](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## مرور و مطالعهٔ خودآموز

این درس تنها به مبانی پیش‌بینی سری‌های زمانی با ARIMA می‌پردازد. برای تعمیق دانش خود، کمی وقت بگذارید و با بررسی [این مخزن](https://microsoft.github.io/forecasting/) و انواع گوناگون مدل‌های آن، راه‌های دیگری برای ساخت مدل‌های سری زمانی بیاموزید.

## تکلیف

[یک مدل جدید ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**سلب مسئولیت**:
این سند با استفاده از سرویس ترجمه هوش مصنوعی [Co-op Translator](https://github.com/Azure/co-op-translator) ترجمه شده است. در حالی که ما در تلاش برای دقت هستیم، لطفاً توجه داشته باشید که ترجمه‌های خودکار ممکن است شامل خطاها یا نادرستی‌هایی باشند. سند اصلی به زبان مادری خود باید به عنوان منبع معتبر در نظر گرفته شود. برای اطلاعات حیاتی، ترجمه حرفه‌ای انسانی توصیه می‌شود. ما در قبال هرگونه سوء تفاهم یا برداشت نادرست ناشی از استفاده از این ترجمه مسئولیتی نداریم.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->