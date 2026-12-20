# ARIMA ဖြင့် အချိန်စီးရီးခန့်မှန်းခြင်း

ယခင်သင်ခန်းစာတွင် အချိန်စီးရီးခန့်မှန်းခြင်းအကြောင်း အနည်းငယ်လေ့လာခဲ့ပြီး အချိန်ကာလတစ်ခုအတွင်း လျှပ်စစ်ဝန်အား အတက်အကျများကို ပြသသည့် ဒေတာအစုကို တင်သွင်းခဲ့သည်။

[![ARIMA မိတ်ဆက်](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 ဗီဒီယိုကြည့်ရန် အပေါ်ကပုံကို နှိပ်ပါ- ARIMA မော်ဒယ်များအကြောင်း အကျဉ်းမိတ်ဆက်။ ဥပမာကို R ဖြင့် ပြုလုပ်ထားသော်လည်း သဘောတရားများမှာ နေရာတိုင်းတွင် အသုံးဝင်သည်။

## [သင်ခန်းစာမတိုင်မီ မေးခွန်းတို](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## မိတ်ဆက်

ဤသင်ခန်းစာတွင် မော်ဒယ်များတည်ဆောက်ရန် သီးခြားနည်းလမ်းတစ်ခုကို လေ့လာရမည် [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA မော်ဒယ်များသည် အထူးသဖြင့် အောက်ပါလက္ခဏာရှိသော ဒေတာများနှင့် ကိုက်ညီသည် [မတည်ငြိမ်မှု](https://wikipedia.org/wiki/Stationary_process).

## အထွေထွေသဘောတရားများ

ARIMA ကို အသုံးပြုနိုင်ရန် သိထားသင့်သည့် သဘောတရားအချို့ ရှိသည်-

- 🎓 **တည်ငြိမ်မှု**. စာရင်းအင်းဆိုင်ရာ အဓိပ္ပာယ်အရ တည်ငြိမ်မှုဆိုသည်မှာ အချိန်အလိုက် ရွှေ့ကြည့်သော်လည်း ဖြန့်ဝေမှုပုံစံ မပြောင်းလဲသော ဒေတာကို ဆိုလိုသည်။ ထို့ကြောင့် မတည်ငြိမ်သော ဒေတာတွင် လမ်းကြောင်းပြောင်းလဲမှုများကြောင့် ဖြစ်ပေါ်သည့် အတက်အကျများ ရှိပြီး၊ ခွဲခြမ်းစိတ်ဖြာရန်အတွက် ၎င်းတို့ကို ပြောင်းလဲပေးရမည်။ ဥပမာ ရာသီအလိုက်ဖြစ်ပေါ်မှုသည် ဒေတာတွင် အတက်အကျများကို ဖြစ်စေနိုင်ပြီး 'ရာသီအလိုက် ခြားနားချက်ယူခြင်း' လုပ်ငန်းစဉ်ဖြင့် ဖယ်ရှားနိုင်သည်။

- 🎓 **[ခြားနားချက်ယူခြင်း](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. စာရင်းအင်းဆိုင်ရာ အဓိပ္ပာယ်အရ ဒေတာတွင် ခြားနားချက်ယူခြင်းဆိုသည်မှာ မတည်ငြိမ်သော ဒေတာ၏ အဆက်မပြတ်ပြောင်းလဲနေသည့် လမ်းကြောင်းကို ဖယ်ရှားပြီး တည်ငြိမ်စေရန် ပြောင်းလဲပေးသည့် လုပ်ငန်းစဉ်ဖြစ်သည်။ “ခြားနားချက်ယူခြင်းသည် အချိန်စီးရီး၏ အဆင့်ပြောင်းလဲမှုများကို ဖယ်ရှားကာ လမ်းကြောင်းနှင့် ရာသီအလိုက်ဖြစ်ပေါ်မှုတို့ကို ပယ်ဖျက်ပြီး အချိန်စီးရီး၏ ပျမ်းမျှတန်ဖိုးကို တည်ငြိမ်စေသည်။” [Shixiong နှင့် အဖွဲ့၏ စာတမ်း](https://arxiv.org/abs/1904.07632)

## အချိန်စီးရီးဆိုင်ရာ ARIMA

အချိန်စီးရီးကို မော်ဒယ်တည်ဆောက်ရာတွင် ARIMA က မည်သို့ကူညီပေးပြီး ခန့်မှန်းချက်များပြုလုပ်နိုင်စေသည်ကို ပိုမိုနားလည်ရန် ၎င်း၏ အစိတ်အပိုင်းများကို ခွဲကြည့်ကြပါစို့။

- **AR - AutoRegressive အတွက်**. အမည်အရ autoregressive မော်ဒယ်များသည် သင့်ဒေတာရှိ ယခင်တန်ဖိုးများကို ခွဲခြမ်းစိတ်ဖြာပြီး ၎င်းတို့အကြောင်း ခန့်မှန်းယူဆချက်များ ပြုလုပ်ရန် အချိန်ကို နောက်ပြန်ကြည့်သည်။ ဤယခင်တန်ဖိုးများကို 'lag' များဟု ခေါ်သည်။ ဥပမာအားဖြင့် ခဲတံများ၏ လစဉ်ရောင်းအားကို ပြသသည့် ဒေတာကို စဉ်းစားကြည့်ပါ။ လတိုင်း၏ စုစုပေါင်းရောင်းအားကို ဒေတာအစုရှိ 'ပြောင်းလဲနေသော ကိန်းရှင်' အဖြစ် သတ်မှတ်မည်ဖြစ်သည်။ ဤမော်ဒယ်ကို “စိတ်ဝင်စားသည့် ပြောင်းလဲနေသော ကိန်းရှင်ကို ၎င်း၏ နောက်ကျနေသော (ဆိုလိုသည်မှာ ယခင်) တန်ဖိုးများနှင့် ဆက်စပ်၍ ရီဂရက်ရှင်းလုပ်ထားသည်။” [ဝီကီပီးဒီးယား](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I - Integrated အတွက်**. ဆင်တူသော 'ARMA' မော်ဒယ်များနှင့် မတူဘဲ၊ ARIMA ရှိ 'I' သည် ၎င်း၏ *[ပေါင်းစည်းထားသော](https://wikipedia.org/wiki/Order_of_integration)* သွင်ပြင်လက္ခဏာကို ရည်ညွှန်းသည်။ မတည်ငြိမ်မှုကို ဖယ်ရှားရန် ခြားနားချက်ယူသည့် အဆင့်များကို အသုံးပြုသောအခါ ဒေတာကို 'ပေါင်းစည်းထားသည်' ဟု ဆိုသည်။

- **MA - Moving Average အတွက်**. ဤမော်ဒယ်၏ [ရွေ့လျားပျမ်းမျှ](https://wikipedia.org/wiki/Moving-average_model) သွင်ပြင်လက္ခဏာသည် လက်ရှိနှင့် ယခင် lag တန်ဖိုးများကို ကြည့်ရှုခြင်းဖြင့် သတ်မှတ်သည့် အထွက်ကိန်းရှင်ကို ရည်ညွှန်းသည်။

အတိုချုပ်ဆိုရလျှင် ARIMA ကို အချိန်စီးရီးဒေတာ၏ သီးခြားပုံစံနှင့် အနီးစပ်ဆုံးကိုက်ညီသော မော်ဒယ်တစ်ခု တည်ဆောက်ရန် အသုံးပြုသည်။

## လက်တွေ့လုပ်ဆောင်ချက် - ARIMA မော်ဒယ်တည်ဆောက်ခြင်း

ဤသင်ခန်းစာရှိ [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) ဖိုလ်ဒါကို ဖွင့်ပြီး [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) ဖိုင်ကို ရှာပါ။

1. notebook ကို ဖွင့်ပြီး `statsmodels` စာကြည့်တိုက်ကို တင်သွင်းပါ။ ARIMA မော်ဒယ်များအတွက် ၎င်းကို လိုအပ်မည်။

1. လိုအပ်သော စာကြည့်တိုက်များကို တင်သွင်းပါ

1. ယခု ဒေတာကို ပုံဖော်ရန် အသုံးဝင်သော စာကြည့်တိုက်များကို ထပ်မံတင်သွင်းပါ-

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

1. ဒေတာကို `/data/energy.csv` ဖိုင်မှ တင်သွင်းပြီး Pandas dataframe ထဲသို့ ထည့်ကာ ကြည့်ရှုပါ-

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. ရရှိနိုင်သော စွမ်းအင်ဒေတာအားလုံးကို 2012 ဇန်နဝါရီမှ 2014 ဒီဇင်ဘာအထိ ပုံဖော်ပါ။ ယခင်သင်ခန်းစာတွင် ဤဒေတာကို တွေ့ခဲ့ပြီးဖြစ်သောကြောင့် ထူးခြားတာမရှိသင့်ပါ-

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ယခု မော်ဒယ်တစ်ခု တည်ဆောက်ကြပါစို့!

### လေ့ကျင့်ရေးနှင့် စမ်းသပ်ရေး ဒေတာအစုများ ဖန်တီးခြင်း

နာရီအလိုက် ဖတ်ရှုချက်များကို အချိန်အလိုက် ခွဲပါ၊ အစီအစဉ်ကို မရောနှောပါနှင့်။ အစောပိုင်း ဖတ်ရှုချက်များဖြင့် စတင်လေ့ကျင့်ပြီးနောက် ခန့်မှန်းချက်တစ်ခုစီ ပြုလုပ်ချိန်တွင် မရရှိနိုင်သေးသည့် နောက်ပိုင်းဒေတာများနှင့် ခန့်မှန်းချက်များကို နှိုင်းယှဉ်ပါ။

1. 2014 နိုဝင်ဘာ 1 ရက်မှ ဒီဇင်ဘာ 29 ရက်အထိကို လေ့ကျင့်ရေးအတွက် အသုံးပြုပါ။ နောက်ဆုံး 48 နာရီဖြစ်သော ဒီဇင်ဘာ 30 နှင့် 31 ကို စမ်းသပ်ရေးအတွက် ချန်ထားပါ-

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. ကွာခြားချက်များကို မြင်သာအောင် ပြပါ-

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![လေ့ကျင့်ရေးနှင့် စမ်းသပ်ရေးဒေတာ](../../../../translated_images/my/train-test.8928d14e5b91fc94.webp)

### လေ့ကျင့်ရန် ဒေတာကို ပြင်ဆင်ခြင်း

ယခု ဒေတာကို စစ်ထုတ်ခြင်းနှင့် အတိုင်းအတာပြောင်းလဲခြင်းတို့ ပြုလုပ်ကာ လေ့ကျင့်ရန် ပြင်ဆင်ရမည်။ လိုအပ်သည့် အချိန်ကာလများနှင့် ကော်လံများသာ ပါဝင်စေရန် ဒေတာအစုကို စစ်ထုတ်ပြီး၊ ဒေတာကို 0 မှ 1 အတွင်း အတိုင်းအတာသတ်မှတ်ရန် ပြောင်းလဲပါ။

1. မူရင်းဒေတာအစုတွင် ဖော်ပြခဲ့သော အချိန်ကာလများကိုသာ ထည့်သွင်းပြီး လိုအပ်သည့် 'load' ကော်လံနှင့် ရက်စွဲကိုသာ ပါဝင်စေရန် စစ်ထုတ်ပါ-

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    ဒေတာ၏ အရွယ်အစားကို ကြည့်နိုင်သည်-

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. ဒေတာကို သတ်မှတ်ထားသော အပိုင်းအခြားအတွင်း ဖြစ်စေရန် အတိုင်းအတာပြောင်းပါ (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. မူရင်းဒေတာနှင့် အတိုင်းအတာပြောင်းထားသော ဒေတာကို မြင်သာအောင် ပြပါ-

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![မူရင်း](../../../../translated_images/my/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/my/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. အတိုင်းအတာပြောင်းထားသော ဒေတာကို ချိန်ညှိပြီးဖြစ်သောကြောင့် ယခု စမ်းသပ်ဒေတာကိုလည်း အတိုင်းအတာပြောင်းနိုင်သည်-

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMA ကို အကောင်အထည်ဖော်ခြင်း

ARIMA ကို အကောင်အထည်ဖော်ရန် အချိန်ရောက်ပါပြီ! ယခု သင်သည် ယခင်က ထည့်သွင်းခဲ့သော `statsmodels` စာကြည့်တိုက်ကို အသုံးပြုမည်။

ယခု အဆင့်အချို့ကို လိုက်နာရန် လိုအပ်သည်

   1. ခေါ်ဆိုခြင်းဖြင့် မော်ဒယ်ကို သတ်မှတ်ပါ `SARIMAX()` ပြီးလျှင် မော်ဒယ်ပါရာမီတာများဖြစ်သော p, d, q နှင့် P, D, Q တို့ကို ထည့်ပေးပါ။
   2. fit ကို ခေါ်ဆိုခြင်းဖြင့် လေ့ကျင့်ရေးဒေတာအတွက် မော်ဒယ်ကို ပြင်ဆင်ပါ() လုပ်ဆောင်ချက်။
   3. ခေါ်ဆို၍ ခန့်မှန်းချက်များ ပြုလုပ်ပါ `forecast()` လုပ်ဆောင်ချက်ကို ခေါ်ပြီး အဆင့်အရေအတွက်ကို သတ်မှတ်ပါ (ခန့်မှန်းမည့် `horizon`) ကို ဆိုလိုသည်။

> 🎓 ဤပါရာမီတာများအားလုံးက ဘာအတွက်လဲ။ ARIMA မော်ဒယ်တစ်ခုတွင် အချိန်စီးရီး၏ အဓိကသွင်ပြင်လက္ခဏာများဖြစ်သော ရာသီအလိုက်ဖြစ်ပေါ်မှု၊ လမ်းကြောင်းနှင့် ဆူညံသံတို့ကို မော်ဒယ်တည်ဆောက်ရာတွင် ကူညီပေးသည့် ပါရာမီတာ ၃ ခု ရှိသည်။ ၎င်းတို့မှာ-

`p`: မော်ဒယ်၏ auto-regressive သွင်ပြင်လက္ခဏာနှင့် ဆက်စပ်သော ပါရာမီတာဖြစ်ပြီး၊ ၎င်းတွင် *ယခင်* တန်ဖိုးများ ပါဝင်သည်။
`d`: မော်ဒယ်၏ integrated အစိတ်အပိုင်းနှင့် ဆက်စပ်သော ပါရာမီတာဖြစ်ပြီး၊ ၎င်းသည် အသုံးပြုမည့် *ခြားနားချက်ယူမှု* (🎓 ခြားနားချက်ယူခြင်းကို မှတ်မိသေးလား 👆?) ပမာဏအပေါ် သက်ရောက်မှုရှိသည်။
`q`: မော်ဒယ်၏ moving-average အစိတ်အပိုင်းနှင့် ဆက်စပ်သော ပါရာမီတာဖြစ်သည်။

> မှတ်ချက်- သင့်ဒေတာတွင် ရာသီအလိုက်သွင်ပြင်လက္ခဏာရှိလျှင် - ဤဒေတာတွင် ရှိသည် - ရာသီအလိုက် ARIMA မော်ဒယ်ကို အသုံးပြုသည် (SARIMA)။ ထိုအခြေအနေတွင် အခြားပါရာမီတာအစုတစ်ခုကို အသုံးပြုရမည်- `P`, `D`, နှင့် `Q` တို့သည် `p`, `d`, နှင့် `q`တို့ကဲ့သို့ တူညီသော ဆက်စပ်မှုများကို ဖော်ပြသော်လည်း မော်ဒယ်၏ ရာသီအလိုက် အစိတ်အပိုင်းများနှင့် သက်ဆိုင်သည်။

1. ဦးစွာ မိမိနှစ်သက်ရာ ခန့်မှန်းကာလတန်ဖိုးကို သတ်မှတ်ပါ။ ၃ နာရီ စမ်းကြည့်ကြပါစို့-

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMA မော်ဒယ်တစ်ခု၏ ပါရာမီတာများအတွက် အကောင်းဆုံးတန်ဖိုးများကို ရွေးချယ်ရန် ခက်ခဲနိုင်သည်။ အကြောင်းမှာ အနည်းငယ် ကိုယ်ပိုင်အမြင်ပေါ်မူတည်ပြီး အချိန်လည်း ကြာမြင့်သောကြောင့်ဖြစ်သည်။ အသုံးပြုရန် စဉ်းစားနိုင်သည့် `auto_arima()` လုပ်ဆောင်ချက်တစ်ခု ရှိသည် [`pyramid` စာကြည့်တိုက်မှ](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. ယခုအတွက် ကောင်းမွန်သော မော်ဒယ်တစ်ခု ရှာရန် ကိုယ်တိုင်တန်ဖိုးအချို့ ရွေးကြည့်ပါ။

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    ရလဒ်ဇယားတစ်ခုကို ပြသပေးသည်။

သင်၏ ပထမဆုံးမော်ဒယ်ကို တည်ဆောက်ပြီးပါပြီ! ယခု ၎င်းကို အကဲဖြတ်ရန် နည်းလမ်းတစ်ခု ရှာရမည်။

### မော်ဒယ်ကို အကဲဖြတ်ခြင်း

အထက်ပါ အကျဉ်းချုပ်တွင် လေ့ကျင့်ရေးဒေတာနှင့် ကိုက်ညီအောင် ပြုလုပ်ထားမှုကို ဖော်ပြထားသည်။ မော်ဒယ်က နောက်ပိုင်းနာရီများကို မည်မျှကောင်းစွာ ခန့်မှန်းနိုင်သည်ကို သိရန် **ရှေ့သို့ရွေ့လျား၍ အကဲဖြတ်ခြင်းကို အသုံးပြုပါ**. အောက်ပါ loop သည် မကြာသေးမီက နာရီအလိုက် ဖတ်ရှုချက် 720 ခုနှင့် မော်ဒယ်ကို ကိုက်ညီအောင် ပြုလုပ်ပြီး၊ load တန်ဖိုးများကို မမြင်ရသေးမီ နောက်သုံးနာရီကို ခန့်မှန်းသည်။

ခန့်မှန်းချက်တစ်ခုစီ ပြီးနောက် အသစ်ရရှိလာသော load တန်ဖိုးများထဲမှ ပထမတစ်ခုကိုသာ ထည့်ပြီး အဟောင်းဆုံးဖတ်ရှုချက်ကို ဖယ်ရှားပါ။ နောက်ခန့်မှန်းချက်သည် သုံးနာရီအကြာမဟုတ်ဘဲ တစ်နာရီအကြာမှ စတင်သည်။ ထိုသို့လုပ်ခြင်းက လေ့ကျင့်ရေးဝင်းဒိုးကို အရွယ်အစားတူညီစေသော်လည်း အဆင့်တိုင်းတွင် မော်ဒယ်ကို ပြန်လည်ကိုက်ညီအောင် ပြုလုပ်ရသဖြင့် အချိန်ယူနိုင်သည်။

1. ဦးစွာ HORIZON အဆင့်တစ်ခုစီအတွက် စမ်းသပ်ဒေတာအမှတ်တစ်ခု ဖန်တီးပါ။

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | ဝန်အား | ဝန်အား+1 | ဝန်အား+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. စမ်းသပ်ဒေတာအရှည်နှင့် တူညီသော အကြိမ်အရေအတွက်ဖြင့် loop တစ်ခုအတွင်း ဤလျှောပြတင်းပေါက်နည်းလမ်းကို အသုံးပြုပြီး စမ်းသပ်ဒေတာအပေါ် ခန့်မှန်းချက်များ ပြုလုပ်ပါ-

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

    လေ့ကျင့်နေသည်ကို ကြည့်ရှုနိုင်သည်-

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. ခန့်မှန်းချက်များကို အမှန်တကယ်ဝန်အားနှင့် နှိုင်းယှဉ်ပါ-

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    ရလဒ်
    |     |            | အချိန်တံဆိပ် | နာရီ   | ခန့်မှန်းချက် | အမှန်တကယ်   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### မော်ဒယ်၏ တိကျမှုကို စစ်ဆေးခြင်း

ခန့်မှန်းချက်အားလုံးအပေါ် ပျမ်းမျှအကြွင်းမဲ့ရာခိုင်နှုန်းအမှားကို စမ်းသပ်ခြင်းဖြင့် (MAPE) သင့်မော်ဒယ်၏ တိကျမှုကို စစ်ဆေးပါ။

> **🧮 သင်္ချာတွက်ချက်ပုံကို ပြပါ**
>
> ![MAPE](../../../../translated_images/my/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) ကို အထက်ပါဖော်မြူလာက သတ်မှတ်ပေးသည့် အချိုးအဖြစ် ခန့်မှန်းချက်တိကျမှုကို ဖော်ပြရန် အသုံးပြုသည်။ အမှန်တကယ်<sub>t</sub> နှင့် ခန့်မှန်းထားသော<sub>t</sub> တို့၏ ကွာခြားချက်ကို အမှန်တကယ်<sub>t</sub>ဖြင့် စားသည်။ “ဤတွက်ချက်မှုရှိ ပကတိတန်ဖိုးကို ခန့်မှန်းထားသော အချိန်မှတ်တစ်ခုစီအတွက် ပေါင်းပြီး ကိုက်ညီအောင် ပြုလုပ်ထားသော အမှတ်အရေအတွက် n ဖြင့် စားသည်။” [ဝီကီပီးဒီးယား](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. ညီမျှခြင်းကို ကုဒ်ဖြင့် ဖော်ပြပါ-

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. အဆင့်တစ်ဆင့်၏ MAPE ကို တွက်ချက်ပါ-

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    တစ်ဆင့်ကြိုတင်ခန့်မှန်းမှု MAPE:  0.5570581332313952 %

1. အဆင့်များစွာ ကြိုတင်ခန့်မှန်းမှု၏ MAPE ကို ပြပါ-

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPE နည်းလေလေ ပိုကောင်းလေလေဖြစ်သည်။ အခြေခံနှိုင်းယှဉ်ချက်အဖြစ် ခန့်မှန်းချက်တစ်ခုစီ၏ သုံးနာရီလုံးအတွက် နောက်ဆုံးတွေ့ရှိထားသော ဝန်အားကို ခန့်မှန်းကြည့်ပါ။ တူညီသော စမ်းသပ်နာရီများအတွက် ၎င်း၏အမှားကို မော်ဒယ်၏အမှားနှင့် ခန့်မှန်းကာလတစ်ခုစီအလိုက် နှိုင်းယှဉ်ပါ။

1. သို့သော် ထုံးစံအတိုင်း ဤကဲ့သို့သော တိကျမှုတိုင်းတာချက်ကို မြင်သာအောင် ကြည့်ရသည်က ပိုလွယ်သဖြင့် ပုံဖော်ကြည့်ကြပါစို့-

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

    ![အချိန်စီးရီးမော်ဒယ်](../../../../translated_images/my/accuracy.2c47fe1bf15f44b3.webp)

ခန့်မှန်းချက်သည် မည်သည့်နေရာတွင် ဝန်အားနှင့် နီးကပ်စွာ လိုက်လျောညီထွေဖြစ်သနည်း၊ မည်သည့်နေရာတွင် အမြင့်ဆုံးတန်ဖိုးကို လွဲချော်သနည်း။

---

## 🚀စိန်ခေါ်မှု

အချိန်စီးရီးမော်ဒယ်တစ်ခု၏ တိကျမှုကို စမ်းသပ်နိုင်သည့် နည်းလမ်းများကို အသေးစိတ်လေ့လာပါ။ ဤသင်ခန်းစာတွင် MAPE ကို အနည်းငယ် ဆွေးနွေးခဲ့သော်လည်း အသုံးပြုနိုင်သည့် အခြားနည်းလမ်းများ ရှိပါသလား။ ၎င်းတို့ကို ရှာဖွေလေ့လာပြီး မှတ်ချက်များရေးပါ။ အသုံးဝင်သော စာတမ်းတစ်ခုကို [ဤနေရာတွင်](https://otexts.com/fpp2/accuracy.html)

## [သင်ခန်းစာပြီးနောက် မေးခွန်းတို](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## ပြန်လည်သုံးသပ်ခြင်းနှင့် ကိုယ်တိုင်လေ့လာခြင်း

ဤသင်ခန်းစာတွင် ARIMA ဖြင့် အချိန်စဉ်ခန့်မှန်းခြင်း၏ အခြေခံများကိုသာ ဖော်ပြထားသည်။ သင့်အသိပညာကို ပိုမိုနက်ရှိုင်းစေရန် စူးစမ်းလေ့လာရန် အချိန်ယူပါ [ဤ repository](https://microsoft.github.io/forecasting/) နှင့် ၎င်းရှိ မော်ဒယ်အမျိုးအစားအမျိုးမျိုးကို လေ့လာကာ အချိန်စဉ်မော်ဒယ်များ တည်ဆောက်ရန် အခြားနည်းလမ်းများကို သိရှိပါ။

## တာဝန်

[ARIMA မော်ဒယ်အသစ်](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ပြောကြားချက်**
ဤစာတမ်းကို AI ဘာသာပြန်ဝန်ဆောင်မှု [Co-op Translator](https://github.com/Azure/co-op-translator) အသုံးပြု၍ ဘာသာပြန်ထားပါသည်။ ကျွန်ုပ်တို့သည် တိကျမှန်ကန်မှုအတွက် ကြိုးပမ်းနေသော်လည်း၊ စက်ကိရိယာဘာသာပြန်ခြင်းများတွင် အမှားများ သို့မဟုတ် မှားယွင်းချက်များ ပါဝင်နိုင်ကြောင်း သတိပြုပါရန် လိုအပ်ပါသည်။ မူလစာတမ်းကို မူရင်းဘာသာဖြင့်သာ ယုံကြည်စိတ်ချရသော အချက်အလက်အဖြစ် သတ်မှတ်သင့်သည်။ အရေးကြီးသည့် သတင်းအချက်အလက်များအတွက် ပရော်ဖက်ရှင်နယ် လူသားဘာသာပြန်သူဝန်ဆောင်မှုကို အကြံပြုပါသည်။ ဤဘာသာပြန်ချက်ကို အသုံးပြုခြင်းမှ ဖြစ်ပေါ်လာသော နားလည်မှုကွာခြားမှုများ သို့မဟုတ် မမှန်ကန်သော အသုံးပြုမှုများအတွက် ကျွန်ုပ်တို့ တာဝန်မခံပါ။
<!-- CO-OP TRANSLATOR DISCLAIMER END -->