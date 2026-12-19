# ARIMA ഉപയോഗിച്ചുള്ള സമയശ്രേണി പ്രവചനം

മുൻ പാഠത്തിൽ, സമയശ്രേണി പ്രവചനത്തെക്കുറിച്ച് കുറച്ചുകൂടി പഠിക്കുകയും ഒരു കാലയളവിലെ വൈദ്യുത ലോഡിലെ ഏറ്റക്കുറച്ചിലുകൾ കാണിക്കുന്ന ഡാറ്റാസെറ്റ് ലോഡ് ചെയ്യുകയും ചെയ്തു.

[![ARIMA-യിലേക്കുള്ള ആമുഖം](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 വീഡിയോ കാണാൻ മുകളിലെ ചിത്രത്തിൽ ക്ലിക്കുചെയ്യുക: ARIMA മോഡലുകളിലേക്കുള്ള ഒരു ഹ്രസ്വ ആമുഖം. ഉദാഹരണം R-ലാണ് ചെയ്തിരിക്കുന്നത്, എന്നാൽ ആശയങ്ങൾ സാർവത്രികമാണ്.

## [പാഠത്തിന് മുമ്പുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## ആമുഖം

ഈ പാഠത്തിൽ, മോഡലുകൾ നിർമ്മിക്കുന്നതിനുള്ള ഒരു പ്രത്യേക രീതി നിങ്ങൾ കണ്ടെത്തും [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ഇതുപോലുള്ള ഡാറ്റയ്ക്ക് ARIMA മോഡലുകൾ പ്രത്യേകിച്ചും അനുയോജ്യമാണ് [നിശ്ചലമല്ലാത്തത്](https://wikipedia.org/wiki/Stationary_process).

## പൊതുവായ ആശയങ്ങൾ

ARIMA-യിൽ പ്രവർത്തിക്കാൻ, നിങ്ങൾ അറിഞ്ഞിരിക്കേണ്ട ചില ആശയങ്ങളുണ്ട്:

- 🎓 **നിശ്ചലത**. സ്ഥിതിവിവരശാസ്ത്രപരമായി, സമയത്തിൽ മാറ്റി നോക്കുമ്പോഴും വിതരണം മാറാത്ത ഡാറ്റയെയാണ് നിശ്ചലത എന്നു പറയുന്നത്. അതിനാൽ, പ്രവണതകളാൽ ഉണ്ടാകുന്ന ഏറ്റക്കുറച്ചിലുകൾ കാണിക്കുന്ന നിശ്ചലമല്ലാത്ത ഡാറ്റ വിശകലനം ചെയ്യുന്നതിന് മുമ്പ് രൂപാന്തരപ്പെടുത്തണം. ഉദാഹരണത്തിന്, സീസണാലിറ്റി ഡാറ്റയിൽ ഏറ്റക്കുറച്ചിലുകൾ സൃഷ്ടിക്കാം; 'സീസണൽ ഡിഫറൻസിങ്' എന്ന പ്രക്രിയയിലൂടെ അവ ഒഴിവാക്കാം.

- 🎓 **[ഡിഫറൻസിങ്](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. സ്ഥിതിവിവരശാസ്ത്രപരമായ അർത്ഥത്തിൽ, ഡാറ്റയിലെ സ്ഥിരമല്ലാത്ത പ്രവണത നീക്കം ചെയ്ത് നിശ്ചലമല്ലാത്ത ഡാറ്റയെ നിശ്ചലമാക്കുന്നതിനായി അതിനെ രൂപാന്തരപ്പെടുത്തുന്ന പ്രക്രിയയാണ് ഡിഫറൻസിങ്. "സമയശ്രേണിയുടെ നിലയിലുള്ള മാറ്റങ്ങൾ നീക്കംചെയ്ത്, പ്രവണതയും സീസണാലിറ്റിയും ഒഴിവാക്കുകയും അതുവഴി സമയശ്രേണിയുടെ ശരാശരിയെ സ്ഥിരപ്പെടുത്തുകയും ചെയ്യുന്നു." [Shixiong തുടങ്ങിയവരുടെ പ്രബന്ധം](https://arxiv.org/abs/1904.07632)

## സമയശ്രേണിയുടെ പശ്ചാത്തലത്തിൽ ARIMA

സമയശ്രേണികൾ മാതൃകയാക്കാനും അവയെ അടിസ്ഥാനമാക്കി പ്രവചനങ്ങൾ നടത്താനും ARIMA എങ്ങനെ സഹായിക്കുന്നുവെന്ന് നന്നായി മനസ്സിലാക്കാൻ അതിന്റെ ഘടകങ്ങൾ പരിശോധിക്കാം.

- **AR — AutoRegressive എന്നതിന്റെ ചുരുക്കം**. പേര് സൂചിപ്പിക്കുന്നതുപോലെ, ഓട്ടോറിഗ്രസീവ് മോഡലുകൾ നിങ്ങളുടെ ഡാറ്റയിലെ മുൻമൂല്യങ്ങൾ വിശകലനം ചെയ്യാനും അവയെക്കുറിച്ച് അനുമാനങ്ങൾ രൂപപ്പെടുത്താനും കാലത്തിൽ 'പിന്നിലേക്ക്' നോക്കുന്നു. ഈ മുൻമൂല്യങ്ങളെ 'ലാഗുകൾ' എന്നു വിളിക്കുന്നു. പെൻസിലുകളുടെ പ്രതിമാസ വിൽപ്പന കാണിക്കുന്ന ഡാറ്റ ഇതിന് ഉദാഹരണമാണ്. ഓരോ മാസത്തെയും മൊത്തം വിൽപ്പന ഡാറ്റാസെറ്റിലെ ഒരു 'വികസിക്കുന്ന വേരിയബിൾ' ആയി കണക്കാക്കും. ഈ മോഡൽ നിർമ്മിക്കുന്നത് "താൽപ്പര്യമുള്ള വികസിക്കുന്ന വേരിയബിളിനെ അതിന്റെ സ്വന്തം മുൻകാല ലാഗുകളെ അടിസ്ഥാനമാക്കി റിഗ്രസ് ചെയ്യുന്നതിലൂടെയാണ് (അതായത്, മുമ്പത്തെ) മൂല്യങ്ങൾ." [വിക്കിപീഡിയ](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — Integrated എന്നതിന്റെ ചുരുക്കം**. സമാനമായ 'ARMA' മോഡലുകളിൽ നിന്ന് വ്യത്യസ്തമായി, ARIMA-യിലെ 'I' എന്നത് അതിന്റെ *[ഇന്റഗ്രേറ്റഡ്](https://wikipedia.org/wiki/Order_of_integration)* ഘടകത്തെ സൂചിപ്പിക്കുന്നു. നിശ്ചലമല്ലായ്മ ഇല്ലാതാക്കാൻ ഡിഫറൻസിങ് ഘട്ടങ്ങൾ പ്രയോഗിക്കുമ്പോൾ ഡാറ്റ 'ഇന്റഗ്രേറ്റഡ്' ആകുന്നു.

- **MA — Moving Average എന്നതിന്റെ ചുരുക്കം**. ഈ മോഡലിന്റെ [മൂവിങ്-ആവറേജ്](https://wikipedia.org/wiki/Moving-average_model) ഘടകം, ലാഗുകളുടെ നിലവിലുള്ളതും മുൻകാലത്തേതുമായ മൂല്യങ്ങൾ നിരീക്ഷിച്ച് നിർണ്ണയിക്കുന്ന ഔട്ട്പുട്ട് വേരിയബിളിനെയാണ് സൂചിപ്പിക്കുന്നത്.

ചുരുക്കത്തിൽ: സമയശ്രേണി ഡാറ്റയുടെ പ്രത്യേക രൂപത്തിന് കഴിയുന്നത്ര അനുയോജ്യമായ ഒരു മോഡൽ നിർമ്മിക്കാൻ ARIMA ഉപയോഗിക്കുന്നു.

## പരിശീലനം — ഒരു ARIMA മോഡൽ നിർമ്മിക്കുക

ഈ പാഠത്തിലെ [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) ഫോൾഡർ തുറന്ന് [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) ഫയൽ കണ്ടെത്തുക.

1. ലോഡ് ചെയ്യാൻ നോട്ട്ബുക്ക് പ്രവർത്തിപ്പിക്കുക `statsmodels` Python ലൈബ്രറി; ARIMA മോഡലുകൾക്കായി ഇത് ആവശ്യമാണ്.

1. ആവശ്യമായ ലൈബ്രറികൾ ലോഡ് ചെയ്യുക

1. ഡാറ്റ പ്ലോട്ട് ചെയ്യാൻ ഉപയോഗപ്രദമായ മറ്റു ചില ലൈബ്രറികളും ലോഡ് ചെയ്യുക:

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

1. ഡാറ്റ ലോഡ് ചെയ്യുക `/data/energy.csv` ഫയലിൽ നിന്ന് Pandas ഡാറ്റാഫ്രെയിമിലേക്ക് ലോഡ് ചെയ്ത് പരിശോധിക്കുക:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. 2012 ജനുവരി മുതൽ 2014 ഡിസംബർ വരെയുള്ള ലഭ്യമായ എല്ലാ ഊർജ്ജ ഡാറ്റയും പ്ലോട്ട് ചെയ്യുക. കഴിഞ്ഞ പാഠത്തിൽ ഈ ഡാറ്റ കണ്ടതിനാൽ അപ്രതീക്ഷിതമായി ഒന്നും ഉണ്ടാകില്ല:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ഇനി, ഒരു മോഡൽ നിർമ്മിക്കാം!

### പരിശീലന, പരിശോധന ഡാറ്റാസെറ്റുകൾ സൃഷ്ടിക്കുക

മണിക്കൂർ റീഡിങ്ങുകൾ ക്രമം മാറ്റാതെ സമയക്രമത്തിൽ വിഭജിക്കുക. ആദ്യകാല റീഡിങ്ങുകൾ ഉപയോഗിച്ച് പരിശീലനം ആരംഭിക്കുക; തുടർന്ന് ഓരോ പ്രവചനവും നടത്തിയ സമയത്ത് ലഭ്യമല്ലാതിരുന്ന പിന്നീടുള്ള റീഡിങ്ങുകളുമായി പ്രവചനങ്ങൾ താരതമ്യം ചെയ്യുക.

1. 2014 നവംബർ 1 മുതൽ ഡിസംബർ 29 വരെയുള്ള ഡാറ്റ പരിശീലനത്തിന് ഉപയോഗിക്കുക. അവസാന 48 മണിക്കൂറായ ഡിസംബർ 30, 31 പരിശോധനയ്ക്കായി മാറ്റിവയ്ക്കുക:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. വ്യത്യാസങ്ങൾ ദൃശ്യവൽക്കരിക്കുക:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![പരിശീലന, പരിശോധന ഡാറ്റ](../../../../translated_images/ml/train-test.8928d14e5b91fc94.webp)

### പരിശീലനത്തിനായി ഡാറ്റ തയ്യാറാക്കുക

ഇപ്പോൾ ഫിൽട്ടറിംഗും സ്കെയിലിങ്ങും നടത്തി പരിശീലനത്തിനായി ഡാറ്റ തയ്യാറാക്കണം. ആവശ്യമായ സമയപരിധികളും നിരകളും മാത്രം ഉൾപ്പെടുത്താൻ ഡാറ്റാസെറ്റ് ഫിൽട്ടർ ചെയ്യുക; ഡാറ്റ 0,1 ഇടവേളയിൽ വരുന്നതായി ഉറപ്പാക്കാൻ സ്കെയിൽ ചെയ്യുക.

1. യഥാർത്ഥ ഡാറ്റാസെറ്റിൽ ആവശ്യപ്പെട്ട സമയപരിധികൾ മാത്രം ഉൾപ്പെടുത്തുകയും 'load' എന്ന ആവശ്യമായ നിരയും തീയതിയും മാത്രം നിലനിർത്തുകയും ചെയ്യുക:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    ഡാറ്റയുടെ ആകൃതി കാണാം:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. ഡാറ്റയെ ഈ പരിധിയിലേക്ക് സ്കെയിൽ ചെയ്യുക (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. യഥാർത്ഥവും സ്കെയിൽ ചെയ്തതുമായ ഡാറ്റ ദൃശ്യവൽക്കരിക്കുക:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![യഥാർത്ഥം](../../../../translated_images/ml/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/ml/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. സ്കെയിൽ ചെയ്ത ഡാറ്റ ക്രമീകരിച്ചുകഴിഞ്ഞാൽ, പരിശോധന ഡാറ്റയും സ്കെയിൽ ചെയ്യാം:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMA നടപ്പിലാക്കുക

ARIMA നടപ്പിലാക്കാനുള്ള സമയമായി! ഇപ്പോൾ നിങ്ങൾ ഉപയോഗിക്കുന്നത് `statsmodels` നേരത്തെ ഇൻസ്റ്റാൾ ചെയ്ത ലൈബ്രറിയാണ്.

ഇനി നിങ്ങൾ നിരവധി ഘട്ടങ്ങൾ പിന്തുടരണം

   1. വിളിച്ച് മോഡൽ നിർവചിക്കുക `SARIMAX()` മോഡൽ പരാമീറ്ററുകൾ നൽകുക: p, d, q പരാമീറ്ററുകളും P, D, Q പരാമീറ്ററുകളും.
   2. fit വിളിച്ച് പരിശീലന ഡാറ്റയ്ക്കായി മോഡൽ തയ്യാറാക്കുക() ഫംഗ്ഷൻ.
   3. വിളിച്ച് പ്രവചനങ്ങൾ നടത്തുക `forecast()` ഫംഗ്ഷൻ, കൂടാതെ ഘട്ടങ്ങളുടെ എണ്ണം വ്യക്തമാക്കുക (പ്രവചിക്കേണ്ട `horizon`) .

> 🎓 ഈ പരാമീറ്ററുകൾ എന്തിനുള്ളതാണ്? ARIMA മോഡലിൽ സമയശ്രേണിയുടെ പ്രധാന ഘടകങ്ങളായ സീസണാലിറ്റി, പ്രവണത, ശബ്ദം എന്നിവ മാതൃകയാക്കാൻ 3 പരാമീറ്ററുകളുണ്ട്. അവ ഇവയാണ്:

`p`: മോഡലിന്റെ ഓട്ടോറിഗ്രസീവ് ഘടകവുമായി ബന്ധപ്പെട്ട പരാമീറ്റർ; ഇത് ഉൾക്കൊള്ളുന്നത് *മുൻകാല* മൂല്യങ്ങളാണ്.
`d`: മോഡലിന്റെ ഇന്റഗ്രേറ്റഡ് ഭാഗവുമായി ബന്ധപ്പെട്ട പരാമീറ്റർ; ഇത് ബാധിക്കുന്നത് *ഡിഫറൻസിങ്ങിന്റെ* (🎓 ഡിഫറൻസിങ് ഓർക്കുന്നുണ്ടോ 👆?) സമയശ്രേണിയിൽ എത്രത്തോളം പ്രയോഗിക്കണമെന്ന്.
`q`: മോഡലിന്റെ മൂവിങ്-ആവറേജ് ഭാഗവുമായി ബന്ധപ്പെട്ട പരാമീറ്റർ.

> കുറിപ്പ്: നിങ്ങളുടെ ഡാറ്റയ്ക്ക് സീസണൽ ഘടകമുണ്ടെങ്കിൽ — ഈ ഡാറ്റയ്ക്കുണ്ട് — സീസണൽ ARIMA മോഡൽ ഉപയോഗിക്കുന്നു (SARIMA). അങ്ങനെയെങ്കിൽ മറ്റൊരു കൂട്ടം പരാമീറ്ററുകൾ കൂടി ഉപയോഗിക്കണം: `P`, `D`, കൂടാതെ `Q` ഇവയുമായി ബന്ധപ്പെട്ട അതേ കാര്യങ്ങളെയാണ് വിവരിക്കുന്നത് `p`, `d`, കൂടാതെ `q`, എന്നാൽ മോഡലിന്റെ സീസണൽ ഘടകങ്ങളുമായി ബന്ധപ്പെട്ടവയാണ്.

1. ആദ്യം നിങ്ങൾക്ക് ഇഷ്ടമുള്ള പ്രവചന കാലപരിധി നിശ്ചയിക്കുക. 3 മണിക്കൂർ പരീക്ഷിക്കാം:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMA മോഡലിന്റെ പരാമീറ്ററുകൾക്ക് ഏറ്റവും നല്ല മൂല്യങ്ങൾ തിരഞ്ഞെടുക്കുന്നത് വെല്ലുവിളിയാണ്; കാരണം ഇത് കുറച്ചൊക്കെ വ്യക്തിനിഷ്ഠവും സമയമെടുക്കുന്നതുമാണ്. ഉപയോഗിക്കുന്നത് പരിഗണിക്കാം `auto_arima()` ഇതിൽ നിന്നുള്ള ഫംഗ്ഷൻ [`pyramid` ലൈബ്രറി](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. ഇപ്പോൾ, നല്ലൊരു മോഡൽ കണ്ടെത്താൻ ചില മൂല്യങ്ങൾ സ്വയം തിരഞ്ഞെടുത്ത് പരീക്ഷിക്കുക.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    ഫലങ്ങളുടെ ഒരു പട്ടിക പ്രദർശിപ്പിക്കും.

നിങ്ങളുടെ ആദ്യ മോഡൽ നിർമ്മിച്ചു! ഇനി അതിനെ വിലയിരുത്താനുള്ള ഒരു മാർഗം കണ്ടെത്തണം.

### നിങ്ങളുടെ മോഡൽ വിലയിരുത്തുക

മുകളിലെ സംഗ്രഹം പരിശീലന ഡാറ്റയിലേക്കുള്ള ഫിറ്റിനെ വിവരിക്കുന്നു. പിന്നീടുള്ള മണിക്കൂറുകൾ മോഡൽ എത്ര നന്നായി പ്രവചിക്കുന്നുവെന്ന് കാണാൻ ഉപയോഗിക്കുക **മുന്നോട്ട് നീങ്ങുന്ന മൂല്യനിർണ്ണയം**. താഴെയുള്ള ലൂപ്പ് ഏറ്റവും പുതിയ 720 മണിക്കൂർ റീഡിങ്ങുകൾ ഉപയോഗിച്ച് ഒരു മോഡൽ ഫിറ്റ് ചെയ്യുകയും, അവയിലെ ലോഡുകൾ കാണുന്നതിന് മുമ്പ് അടുത്ത മൂന്ന് മണിക്കൂറുകൾ പ്രവചിക്കുകയും ചെയ്യുന്നു.

ഓരോ പ്രവചനത്തിനും ശേഷം, പുതുതായി നിരീക്ഷിച്ച ആദ്യ ലോഡ് മാത്രം ചേർത്ത് ഏറ്റവും പഴയ റീഡിങ് നീക്കം ചെയ്യുക. അടുത്ത പ്രവചനം മൂന്ന് മണിക്കൂർ കഴിഞ്ഞല്ല, ഒരു മണിക്കൂർ കഴിഞ്ഞാണ് ആരംഭിക്കുന്നത്. ഇത് പരിശീലന വിൻഡോയുടെ വലുപ്പം ഒരേപോലെ നിലനിർത്തുന്നു; എന്നാൽ ഓരോ ഘട്ടത്തിലും വീണ്ടും ഫിറ്റ് ചെയ്യാൻ സമയമെടുക്കും.

1. ആദ്യം, ഓരോ HORIZON ഘട്ടത്തിനും ഒരു പരിശോധന ഡാറ്റാ പോയിന്റ് സൃഷ്ടിക്കുക.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | ലോഡ് | ലോഡ്+1 | ലോഡ്+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. പരിശോധന ഡാറ്റയുടെ ദൈർഘ്യത്തിനൊത്ത ലൂപ്പിൽ, ഈ സ്ലൈഡിങ് വിൻഡോ സമീപനം ഉപയോഗിച്ച് പരിശോധന ഡാറ്റയിൽ പ്രവചനങ്ങൾ നടത്തുക:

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

    പരിശീലനം നടക്കുന്നത് നിങ്ങൾക്ക് കാണാം:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. പ്രവചനങ്ങളെ യഥാർത്ഥ ലോഡുമായി താരതമ്യം ചെയ്യുക:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    ഔട്ട്പുട്ട്
    |     |            | ടൈംസ്റ്റാമ്പ് | മണിക്കൂർ   | പ്രവചനം | യഥാർത്ഥം   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### മോഡലിന്റെ കൃത്യത പരിശോധിക്കുക

മോഡലിന്റെ ശരാശരി സമ്പൂർണ്ണ ശതമാന പിശക് പരിശോധിച്ച് അതിന്റെ കൃത്യത വിലയിരുത്തുക (MAPE) എല്ലാ പ്രവചനങ്ങളിലും.

> **🧮 ഗണിതം കാണിച്ചുതരൂ**
>
> ![MAPE](../../../../translated_images/ml/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) മുകളിലെ സൂത്രവാക്യം നിർവചിക്കുന്ന അനുപാതമായി പ്രവചനത്തിന്റെ കൃത്യത കാണിക്കാൻ ഉപയോഗിക്കുന്നു. യഥാർത്ഥ<sub>t</sub> യും പ്രവചിച്ച<sub>t</sub> യും തമ്മിലുള്ള വ്യത്യാസത്തെ യഥാർത്ഥ<sub>t</sub>കൊണ്ട് ഹരിക്കുന്നു. "ഓരോ പ്രവചിച്ച സമയബിന്ദുവിനുമുള്ള ഈ കണക്കിന്റെ സമ്പൂർണ്ണ മൂല്യം കൂട്ടി, ഫിറ്റ് ചെയ്ത പോയിന്റുകളുടെ എണ്ണമായ n കൊണ്ട് ഹരിക്കുന്നു." [വിക്കിപീഡിയ](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. സമവാക്യം കോഡായി എഴുതുക:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. ഒരു ഘട്ടത്തിന്റെ MAPE കണക്കാക്കുക:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    ഒരു ഘട്ട പ്രവചനത്തിന്റെ MAPE: 0.5570581332313952 %

1. ബഹുഘട്ട പ്രവചനത്തിന്റെ MAPE പ്രിന്റ് ചെയ്യുക:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPE കുറവായിരിക്കുന്നതാണ് നല്ലത്. അടിസ്ഥാനമായി, ഓരോ പ്രവചനത്തിലെയും മൂന്ന് മണിക്കൂറുകൾക്കും അവസാനമായി നിരീക്ഷിച്ച ലോഡ് പ്രവചിച്ചുനോക്കുക. ഓരോ പ്രവചന കാലപരിധിയിലും അതേ പരിശോധന മണിക്കൂറുകളിലെ ഈ പിശകിനെ മോഡലിന്റെ പിശകുമായി താരതമ്യം ചെയ്യുക.

1. എന്നാൽ പതിവുപോലെ, ഇത്തരം കൃത്യതാ അളവുകൾ ദൃശ്യമായി കാണുന്നതാണ് എളുപ്പം; അതിനാൽ നമുക്കിത് പ്ലോട്ട് ചെയ്യാം:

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

    ![ഒരു സമയശ്രേണി മോഡൽ](../../../../translated_images/ml/accuracy.2c47fe1bf15f44b3.webp)

പ്രവചനം എവിടെയാണ് ലോഡിനോട് അടുത്തുപോകുന്നത്, എവിടെയാണ് ഒരു ഉച്ചസ്ഥാനം നഷ്ടപ്പെടുന്നത്?

---

## 🚀വെല്ലുവിളി

സമയശ്രേണി മോഡലിന്റെ കൃത്യത പരിശോധിക്കുന്ന മാർഗങ്ങൾ അന്വേഷിക്കുക. ഈ പാഠത്തിൽ MAPE പരിചയപ്പെടുത്തിയിട്ടുണ്ട്; എന്നാൽ നിങ്ങൾക്ക് ഉപയോഗിക്കാവുന്ന മറ്റു രീതികളുണ്ടോ? അവയെക്കുറിച്ച് ഗവേഷണം നടത്തി കുറിപ്പുകൾ ചേർക്കുക. സഹായകരമായ ഒരു രേഖ [ഇവിടെ](https://otexts.com/fpp2/accuracy.html)

## [പാഠത്തിനു ശേഷമുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## ആവർത്തനവും സ്വയംപഠനവും

ARIMA ഉപയോഗിച്ചുള്ള ടൈം സീരീസ് പ്രവചനത്തിന്റെ അടിസ്ഥാനകാര്യങ്ങൾ മാത്രമാണ് ഈ പാഠം പരിചയപ്പെടുത്തുന്നത്. കൂടുതൽ ആഴത്തിൽ പഠിക്കാൻ, ഇതിൽ വിശദമായി പരിശോധിക്കാൻ കുറച്ച് സമയം ചെലവഴിക്കൂ [ഈ റിപ്പോസിറ്ററി](https://microsoft.github.io/forecasting/) യും അതിലെ വിവിധ മോഡൽ തരങ്ങളും, ടൈം സീരീസ് മോഡലുകൾ നിർമ്മിക്കാനുള്ള മറ്റ് മാർഗങ്ങൾ അറിയാൻ.

## അസൈൻമെന്റ്

[ഒരു പുതിയ ARIMA മോഡൽ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**അറിയിപ്പ്**:
ഈ രേഖ AI പരിഭാഷാ സേവനം [Co-op Translator](https://github.com/Azure/co-op-translator) ഉപയോഗിച്ച് പരിഭാഷപ്പെടുത്തിയതാണ്. ഞങ്ങൾ കൃത്യതയ്ക്കായി ശ്രമിക്കുന്നുവെങ്കിലും, ഓട്ടോമേറ്റഡ് പരിഭാഷകളിൽ പിഴവുകൾ അല്ലെങ്കിൽ തെറ്റായ വിവരങ്ങൾ ഉണ്ടാകാൻ സാധ്യതയുണ്ട്. അതിന്റെ സ്വാഭാവിക ഭാഷയിലുള്ള അസൽ രേഖയാണ് പ്രാമാണികമായ ഉറവിടമായി പരിഗണിക്കേണ്ടത്. നിർണായകമായ വിവരങ്ങൾക്ക്, പ്രൊഫഷണൽ മനുഷ്യ പരിഭാഷ ശുപാർശ ചെയ്യുന്നു. ഈ പരിഭാഷ ഉപയോഗിച്ച് ഉണ്ടാകുന്ന തെറ്റിദ്ധാരണകൾ അല്ലെങ്കിൽ തെറ്റായ വ്യാഖ്യാനങ്ങൾക്കായി ഞങ്ങൾ ഉത്തരവാദികളല്ല.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->