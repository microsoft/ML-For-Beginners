# ARIMA দিয়ে টাইম সিরিজের পূর্বাভাস

আগের পাঠে আপনি টাইম সিরিজের পূর্বাভাস সম্পর্কে কিছুটা শিখেছেন এবং একটি নির্দিষ্ট সময়কালে বৈদ্যুতিক লোডের ওঠানামা দেখানো ডেটাসেট লোড করেছেন।

[![ARIMA-এর পরিচিতি](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 ভিডিওটি দেখতে উপরের ছবিতে ক্লিক করুন: ARIMA মডেলের সংক্ষিপ্ত পরিচিতি। উদাহরণটি R-এ করা হয়েছে, তবে ধারণাগুলো সর্বজনীন।

## [পাঠ-পূর্ব কুইজ](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## ভূমিকা

এই পাঠে আপনি মডেল তৈরি করার একটি নির্দিষ্ট পদ্ধতি জানবেন [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)। ARIMA মডেল বিশেষভাবে উপযোগী এমন ডেটার সঙ্গে মানানসই করতে, যাতে [অ-স্থিতিশীলতা](https://wikipedia.org/wiki/Stationary_process).

## সাধারণ ধারণা

ARIMA নিয়ে কাজ করতে হলে কয়েকটি ধারণা সম্পর্কে জানা দরকার:

- 🎓 **স্থিতিশীলতা**. পরিসংখ্যানের প্রেক্ষাপটে, স্থিতিশীলতা বলতে এমন ডেটাকে বোঝায় যার বণ্টন সময়ের সঙ্গে স্থানান্তরিত হলেও বদলায় না। অস্থিতিশীল ডেটায় প্রবণতার কারণে ওঠানামা দেখা যায়, যা বিশ্লেষণের আগে রূপান্তর করতে হয়। উদাহরণস্বরূপ, ঋতুভিত্তিকতা ডেটায় ওঠানামা আনতে পারে এবং 'ঋতুভিত্তিক ডিফারেন্সিং' প্রক্রিয়ায় তা দূর করা যায়।

- 🎓 **[ডিফারেন্সিং](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. পরিসংখ্যানের প্রেক্ষাপটে, ডেটার ডিফারেন্সিং বলতে অ-স্থিতিশীল ডেটার পরিবর্তনশীল প্রবণতা দূর করে সেটিকে স্থিতিশীল করার প্রক্রিয়াকে বোঝায়। “ডিফারেন্সিং টাইম সিরিজের স্তরের পরিবর্তনগুলো সরিয়ে প্রবণতা ও ঋতুভিত্তিকতা দূর করে এবং এর ফলে টাইম সিরিজের গড়কে স্থিতিশীল করে।” [Shixiong প্রমুখের গবেষণাপত্র](https://arxiv.org/abs/1904.07632)

## টাইম সিরিজের প্রেক্ষাপটে ARIMA

টাইম সিরিজের মডেল তৈরি করতে এবং তার ভিত্তিতে পূর্বাভাস দিতে ARIMA কীভাবে সাহায্য করে, তা আরও ভালোভাবে বোঝার জন্য এর অংশগুলো বিশ্লেষণ করা যাক।

- **AR — AutoRegressive**. নাম থেকেই বোঝা যায়, অটোরিগ্রেসিভ মডেলগুলো আপনার ডেটার আগের মান বিশ্লেষণ করতে এবং সেগুলো সম্পর্কে ধারণা তৈরি করতে সময়ে 'পেছনে' তাকায়। এই আগের মানগুলোকে 'ল্যাগ' বলা হয়। একটি উদাহরণ হলো পেনসিলের মাসিক বিক্রির ডেটা। প্রতিটি মাসের মোট বিক্রিকে ডেটাসেটের একটি 'বিবর্তনশীল চলক' হিসেবে বিবেচনা করা হবে। এই মডেলটি তৈরি হয় এভাবে: “আগ্রহের বিবর্তনশীল চলকটির নিজস্ব ল্যাগড (অর্থাৎ, আগের) মানের ওপর রিগ্রেশন করা হয়।” [উইকিপিডিয়া](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — Integrated**. একই ধরনের 'ARMA' মডেলের বিপরীতে, ARIMA-র 'I' বলতে বোঝায় এর *[ইন্টিগ্রেটেড](https://wikipedia.org/wiki/Order_of_integration)* বৈশিষ্ট্য। ডিফারেন্সিংয়ের ধাপ প্রয়োগ করে অ-স্থিতিশীলতা দূর করা হলে ডেটাকে 'ইন্টিগ্রেটেড' বলা হয়।

- **MA — Moving Average**. এই মডেলের [মুভিং-অ্যাভারেজ](https://wikipedia.org/wiki/Moving-average_model) বৈশিষ্ট্য বলতে এমন আউটপুট চলককে বোঝায়, যা বর্তমান ও অতীতের ল্যাগের মান পর্যবেক্ষণ করে নির্ধারিত হয়।

সারকথা: টাইম সিরিজের ডেটার বিশেষ ধরনটির সঙ্গে যথাসম্ভব ভালোভাবে মানানসই একটি মডেল তৈরি করতে ARIMA ব্যবহার করা হয়।

## অনুশীলন — একটি ARIMA মডেল তৈরি করুন

এই পাঠের [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) ফোল্ডারটি খুলে খুঁজে নিন [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) ফাইলটি।

1. নোটবুকটি চালিয়ে `statsmodels` Python লাইব্রেরিটি লোড করুন; ARIMA মডেলের জন্য এটি লাগবে।

1. প্রয়োজনীয় লাইব্রেরিগুলো লোড করুন

1. এবার ডেটা প্লট করার জন্য আরও কয়েকটি লাইব্রেরি লোড করুন:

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

1. ডেটা লোড করুন `/data/energy.csv` ফাইলটি থেকে Pandas ডেটাফ্রেমে নিয়ে দেখে নিন:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. জানুয়ারি ২০১২ থেকে ডিসেম্বর ২০১৪ পর্যন্ত উপলভ্য সব শক্তি-ডেটা প্লট করুন। অবাক হওয়ার কিছু নেই—গত পাঠে আমরা এই ডেটা দেখেছি:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    এবার একটি মডেল তৈরি করি!

### প্রশিক্ষণ ও পরীক্ষার ডেটাসেট তৈরি করুন

ঘণ্টাভিত্তিক রিডিংগুলো সময় অনুসারে ভাগ করুন, এলোমেলোভাবে মেশাবেন না। আগের রিডিংগুলো দিয়ে প্রশিক্ষণ শুরু করুন, তারপর প্রতিটি পূর্বাভাস তৈরির সময় যেসব পরের রিডিং তখনও উপলভ্য ছিল না, সেগুলোর সঙ্গে পূর্বাভাস মিলিয়ে দেখুন।

1. প্রশিক্ষণের জন্য ২০১৪ সালের ১ নভেম্বর থেকে ২৯ ডিসেম্বর পর্যন্ত ডেটা ব্যবহার করুন। শেষ ৪৮ ঘণ্টা—৩০ ও ৩১ ডিসেম্বর—পরীক্ষার জন্য রাখুন:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. পার্থক্যগুলো দৃশ্যমান করুন:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![প্রশিক্ষণ ও পরীক্ষার ডেটা](../../../../translated_images/bn/train-test.8928d14e5b91fc94.webp)

### প্রশিক্ষণের জন্য ডেটা প্রস্তুত করুন

এখন ফিল্টার ও স্কেল করে প্রশিক্ষণের জন্য ডেটা প্রস্তুত করতে হবে। ডেটাসেট থেকে শুধু প্রয়োজনীয় সময়সীমা ও কলামগুলো রাখুন এবং ডেটাকে ০ থেকে ১ পরিসরে আনার জন্য স্কেল করুন।

1. মূল ডেটাসেট ফিল্টার করে প্রতিটি সেটের জন্য শুধু উল্লিখিত সময়সীমা এবং প্রয়োজনীয় 'load' কলাম ও তারিখ রাখুন:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    ডেটার আকৃতি দেখতে পাচ্ছেন:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. ডেটাকে এই পরিসরে স্কেল করুন (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. মূল ও স্কেল করা ডেটা দৃশ্যমান করুন:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![মূল](../../../../translated_images/bn/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/bn/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. স্কেল করা ডেটা ক্যালিব্রেট করার পর, পরীক্ষার ডেটাও স্কেল করতে পারেন:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMA প্রয়োগ করুন

এবার ARIMA প্রয়োগ করার সময়! এখন আপনি ব্যবহার করবেন `statsmodels` আগে ইনস্টল করা লাইব্রেরিটি।

এখন কয়েকটি ধাপ অনুসরণ করতে হবে

   1. কল করে মডেলটি সংজ্ঞায়িত করুন `SARIMAX()` এবং মডেলের প্যারামিটারগুলো দিন: p, d, q এবং P, D, Q।
   2. fit কল করে প্রশিক্ষণ ডেটার জন্য মডেলটি প্রস্তুত করুন() ফাংশনটি।
   3. কল করে পূর্বাভাস তৈরি করুন `forecast()` ফাংশনটি এবং ধাপের সংখ্যা নির্দিষ্ট করুন (যা `horizon`) পূর্বাভাস দেবে।

> 🎓 এই প্যারামিটারগুলো কী কাজে লাগে? ARIMA মডেলে টাইম সিরিজের প্রধান বৈশিষ্ট্যগুলো—ঋতুভিত্তিকতা, প্রবণতা ও নয়েজ—মডেল করতে ৩টি প্যারামিটার ব্যবহৃত হয়। প্যারামিটারগুলো হলো:

`p`: মডেলের অটোরিগ্রেসিভ বৈশিষ্ট্যের সঙ্গে যুক্ত প্যারামিটার, যা অন্তর্ভুক্ত করে *অতীতের* মানগুলো।
`d`: মডেলের ইন্টিগ্রেটেড অংশের সঙ্গে যুক্ত প্যারামিটার, যা প্রভাবিত করে *ডিফারেন্সিংয়ের* (🎓 ডিফারেন্সিং মনে আছে তো 👆?) টাইম সিরিজে কতটা প্রয়োগ করতে হবে।
`q`: মডেলের মুভিং-অ্যাভারেজ অংশের সঙ্গে যুক্ত প্যারামিটার।

> দ্রষ্টব্য: আপনার ডেটায় ঋতুভিত্তিক বৈশিষ্ট্য থাকলে—যেমন এই ডেটায় আছে—আমরা ঋতুভিত্তিক ARIMA মডেল ব্যবহার করি (SARIMA)। সে ক্ষেত্রে আরেক সেট প্যারামিটার ব্যবহার করতে হবে: `P`, `D`, এবং `Q` যেগুলো একই ধরনের সম্পর্ক বর্ণনা করে `p`, `d`, এবং `q`, তবে মডেলের ঋতুভিত্তিক উপাদানগুলোর জন্য প্রযোজ্য।

1. প্রথমে পছন্দের পূর্বাভাস-দিগন্ত নির্ধারণ করুন। ৩ ঘণ্টা দিয়ে চেষ্টা করা যাক:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMA মডেলের প্যারামিটারের সেরা মান নির্বাচন করা কঠিন হতে পারে, কারণ এটি কিছুটা বিষয়নির্ভর এবং সময়সাপেক্ষ। আপনি ব্যবহার করতে পারেন `auto_arima()` একটি ফাংশন [`pyramid` লাইব্রেরি থেকে](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. আপাতত ভালো মডেল খুঁজতে হাতে বেছে কয়েকটি মান চেষ্টা করুন।

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    ফলাফলের একটি টেবিল দেখানো হবে।

আপনি আপনার প্রথম মডেলটি তৈরি করেছেন! এখন এটি মূল্যায়নের একটি উপায় খুঁজে বের করতে হবে।

### আপনার মডেল মূল্যায়ন করুন

ওপরের সারাংশে প্রশিক্ষণ ডেটার সঙ্গে মডেলের মানানসই হওয়ার বিবরণ আছে। পরের ঘণ্টাগুলোর পূর্বাভাস মডেল কতটা ভালো করে তা দেখতে ব্যবহার করুন **ওয়াক-ফরোয়ার্ড মূল্যায়ন**. নিচের লুপটি সাম্প্রতিক ৭২০টি ঘণ্টাভিত্তিক রিডিং দিয়ে একটি মডেল ফিট করে এবং পরবর্তী তিন ঘণ্টার লোড না দেখেই সেগুলোর পূর্বাভাস দেয়।

প্রতিটি পূর্বাভাসের পর, সদ্য পর্যবেক্ষণ করা লোডগুলোর মধ্যে শুধু প্রথমটি যোগ করুন এবং সবচেয়ে পুরোনো রিডিংটি বাদ দিন। পরের পূর্বাভাস শুরু হবে এক ঘণ্টা পরে, তিন ঘণ্টা পরে নয়। এতে প্রশিক্ষণ উইন্ডোর আকার একই থাকে, তবে প্রতিটি ধাপে আবার ফিট করতে সময় লাগে।

1. প্রথমে, প্রতিটি HORIZON ধাপের জন্য একটি করে পরীক্ষামূলক ডেটা পয়েন্ট তৈরি করুন।

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | লোড | লোড+১ | লোড+২ |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. পরীক্ষার ডেটার দৈর্ঘ্য অনুযায়ী একটি লুপে এই স্লাইডিং-উইন্ডো পদ্ধতি ব্যবহার করে পরীক্ষার ডেটার পূর্বাভাস তৈরি করুন:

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

    প্রশিক্ষণ প্রক্রিয়াটি দেখতে পারেন:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. পূর্বাভাসের সঙ্গে প্রকৃত লোডের তুলনা করুন:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    আউটপুট
    |     |            | টাইমস্ট্যাম্প | ঘণ্টা   | পূর্বাভাস | প্রকৃত   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### মডেলের নির্ভুলতা যাচাই করুন

সব পূর্বাভাসের ওপর গড় পরম শতকরা ত্রুটি পরীক্ষা করে আপনার মডেলের নির্ভুলতা যাচাই করুন (MAPE) ।

> **🧮 গণিতটি দেখান**
>
> ![MAPE](../../../../translated_images/bn/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) ওপরের সূত্রে সংজ্ঞায়িত অনুপাত হিসেবে পূর্বাভাসের নির্ভুলতা দেখাতে ব্যবহৃত হয়। প্রকৃত<sub>t</sub> এবং পূর্বাভাসিত<sub>t</sub> এর পার্থক্যকে প্রকৃত<sub>t</sub>দিয়ে ভাগ করা হয়। “এই গণনার পরম মান প্রতিটি পূর্বাভাসিত সময়বিন্দুর জন্য যোগ করা হয় এবং ফিট করা পয়েন্টের সংখ্যা n দিয়ে ভাগ করা হয়।” [উইকিপিডিয়া](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. সমীকরণটি কোডে লিখুন:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. এক ধাপের MAPE গণনা করুন:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    এক ধাপের পূর্বাভাসের MAPE: 0.5570581332313952 %

1. বহু-ধাপের পূর্বাভাসের MAPE প্রিন্ট করুন:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPE যত কম, তত ভালো। একটি ভিত্তিমানের জন্য, প্রতিটি পূর্বাভাসের তিন ঘণ্টার সবকটির ক্ষেত্রে সর্বশেষ পর্যবেক্ষিত লোডের পূর্বাভাস দিন। একই পরীক্ষার ঘণ্টাগুলোর জন্য, প্রতিটি পূর্বাভাস-দিগন্ত ধরে এর ত্রুটির সঙ্গে মডেলের ত্রুটি তুলনা করুন।

1. তবে বরাবরের মতো, এ ধরনের নির্ভুলতার পরিমাপ দৃশ্যমানভাবে দেখাই সহজ—তাই প্লট করি:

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

    ![একটি টাইম সিরিজ মডেল](../../../../translated_images/bn/accuracy.2c47fe1bf15f44b3.webp)

কোথায় পূর্বাভাসটি লোডের সঙ্গে ভালোভাবে মেলে, আর কোথায় সর্বোচ্চ মানটি ধরতে পারে না?

---

## 🚀চ্যালেঞ্জ

টাইম সিরিজ মডেলের নির্ভুলতা যাচাইয়ের বিভিন্ন পদ্ধতি খুঁজে দেখুন। এই পাঠে আমরা MAPE নিয়ে আলোচনা করেছি, কিন্তু আর কী কী পদ্ধতি ব্যবহার করা যায়? সেগুলো খুঁজে বের করে টীকা লিখুন। একটি সহায়ক নথি পাওয়া যাবে [এখানে](https://otexts.com/fpp2/accuracy.html)

## [পাঠ-পরবর্তী কুইজ](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## পর্যালোচনা ও স্বশিক্ষা

এই পাঠে ARIMA দিয়ে টাইম সিরিজ পূর্বাভাসের কেবল প্রাথমিক বিষয়গুলোই আলোচনা করা হয়েছে। আপনার জ্ঞান আরও গভীর করতে ... ঘেঁটে দেখুন [এই রিপোজিটরিটি](https://microsoft.github.io/forecasting/) এবং এর বিভিন্ন মডেলের ধরন, যাতে টাইম সিরিজ মডেল তৈরির অন্যান্য উপায় শিখতে পারেন।

## অ্যাসাইনমেন্ট

[একটি নতুন ARIMA মডেল](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**অস্বীকৃতি**:
এই নথিটি AI অনুবাদ পরিষেবা [Co-op Translator](https://github.com/Azure/co-op-translator) ব্যবহার করে অনূদিত হয়েছে। যদিও আমরা শুদ্ধতার জন্য চেষ্টা করি, অনুগ্রহ করে মনে রাখবেন যে স্বয়ংক্রিয় অনুবাদে ত্রুটি বা অসঙ্গতি থাকতে পারে। মূল নথিটি তার স্বভাষায় কর্তৃত্বপূর্ণ উৎস হিসেবে বিবেচিত হওয়া উচিত। গুরুত্বপূর্ণ তথ্যের জন্য পেশাদার মানব অনুবাদ সুপারিশ করা হয়। এই অনুবাদের ব্যবহারে প্রয়োজনীয় ভুল বোঝাবুঝি বা ভুল ব্যাখ্যার জন্য আমরা দায়বদ্ধ নই।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->