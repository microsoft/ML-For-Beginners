# Pagtataya ng serye ng panahon gamit ang ARIMA

Sa nakaraang aralin, may natutuhan ka tungkol sa pagtataya ng serye ng panahon at nag-load ka ng dataset na nagpapakita ng mga pagbabago sa electrical load sa loob ng isang yugto ng panahon.

[![Panimula sa ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 I-click ang larawan sa itaas para sa video: Maikling panimula sa mga modelong ARIMA. Ginawa ang halimbawa sa R, pero pangkalahatan ang mga konsepto.

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Panimula

Sa araling ito, matutuklasan mo ang isang partikular na paraan ng pagbuo ng mga modelo gamit ang [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Ang mga modelong ARIMA ay partikular na angkop sa pag-aakma sa datos na nagpapakita ng [hindi-istasyonaryo](https://wikipedia.org/wiki/Stationary_process).

## Mga pangkalahatang konsepto

Para magamit ang ARIMA, may ilang konseptong kailangan mong malaman:

- 🎓 **Istasyonaryo**. Sa kontekstong estadistikal, tumutukoy ang pagiging istasyonaryo sa datos na hindi nagbabago ang distribusyon kapag inilipat sa panahon. Samakatuwid, nagpapakita ng mga pagbabago dahil sa mga trend ang hindi-istasyonaryong datos, at kailangang baguhin ito upang masuri. Halimbawa, maaaring magdulot ng mga pagbabago sa datos ang seasonality, na maaaring alisin sa pamamagitan ng prosesong tinatawag na “seasonal differencing.”

- 🎓 **[Differencing](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Sa kontekstong estadistikal, tumutukoy ang differencing ng datos sa prosesong binabago ang hindi-istasyonaryong datos upang maging istasyonaryo ito sa pamamagitan ng pag-aalis sa hindi palagiang trend nito. “Inaalis ng differencing ang mga pagbabago sa antas ng isang serye ng panahon, kaya nawawala ang trend at seasonality at nagiging matatag ang mean ng serye ng panahon.” [Papel nina Shixiong at mga kasama](https://arxiv.org/abs/1904.07632)

## Ang ARIMA sa konteksto ng serye ng panahon

Himayin natin ang mga bahagi ng ARIMA para mas maunawaan kung paano ito nakatutulong sa pagmomodelo ng serye ng panahon at paggawa ng mga prediksyon batay rito.

- **AR — para sa AutoRegressive**. Gaya ng ipinahihiwatig ng pangalan, tumitingin ang mga autoregressive model sa nakaraan upang suriin ang mga naunang value sa datos mo at gumawa ng mga palagay tungkol sa mga ito. Tinatawag na “lags” ang mga naunang value na ito. Halimbawa, maaaring datos ito na nagpapakita ng buwanang benta ng mga lapis. Ituturing na “nagbabagong baryabol” sa dataset ang kabuuang benta sa bawat buwan. Binubuo ang modelong ito sa pamamagitan ng pagregresa sa “nagbabagong baryabol na kinaiinteresan batay sa sarili nitong mga naantalang (ibig sabihin, mga nauna) value.” [wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — para sa Integrated**. Di-gaya ng kahawig na mga modelong “ARMA,” tumutukoy ang “I” sa ARIMA sa *[integrated](https://wikipedia.org/wiki/Order_of_integration)* na bahagi nito. “Integrated” ang datos kapag inilapat ang mga hakbang na differencing upang alisin ang pagiging hindi-istasyonaryo.

- **MA — para sa Moving Average**. Ang [moving average na](https://wikipedia.org/wiki/Moving-average_model) bahagi ng modelong ito ay tumutukoy sa output variable na tinutukoy sa pamamagitan ng pagmamasid sa kasalukuyan at mga nakaraang value ng mga lag.

Sa madaling salita: ginagamit ang ARIMA upang maiakma ang isang modelo hangga't maaari sa natatanging anyo ng datos ng serye ng panahon.

## Ehersisyo — bumuo ng modelong ARIMA

Buksan ang [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) folder sa araling ito at hanapin ang [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) file.

1. Patakbuhin ang notebook upang i-load ang `statsmodels` library ng Python; kakailanganin mo ito para sa mga modelong ARIMA.

1. I-load ang mga kinakailangang library

1. Ngayon, mag-load pa ng ilang library na kapaki-pakinabang sa pag-plot ng datos:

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

1. I-load ang datos mula sa `/data/energy.csv` file papunta sa isang Pandas dataframe at tingnan ito:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. I-plot ang lahat ng available na datos ng enerhiya mula Enero 2012 hanggang Disyembre 2014. Hindi ito dapat ikagulat dahil nakita na natin ang datos na ito sa nakaraang aralin:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Ngayon, bumuo tayo ng modelo!

### Gumawa ng mga dataset para sa training at testing

Hatiin ang mga orasang reading ayon sa oras, nang hindi pinagha-halo ang mga ito. Gamitin muna sa training ang mga naunang reading, saka ihambing ang mga forecast sa mga susunod na reading na hindi pa available noong ginawa ang bawat forecast.

1. Gamitin sa training ang datos mula Nobyembre 1 hanggang Disyembre 29, 2014. Itabi ang huling 48 oras—Disyembre 30 at 31—para sa testing:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. I-visualize ang mga pagkakaiba:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![datos para sa training at testing](../../../../translated_images/tl/train-test.8928d14e5b91fc94.webp)

### Ihanda ang datos para sa training

Ngayon, kailangan mong ihanda ang datos para sa training sa pamamagitan ng pag-filter at pag-scale nito. I-filter ang dataset para isama lamang ang mga panahong at column na kailangan mo, at i-scale ito upang matiyak na mailalagay ang datos sa pagitan ng 0 at 1.

1. I-filter ang orihinal na dataset para isama lamang ang mga nabanggit na panahon para sa bawat set, at ang kinakailangang column na “load” kasama ang petsa:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Makikita mo ang hugis ng datos:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. I-scale ang datos upang mapabilang ito sa saklaw na (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. I-visualize ang orihinal at naka-scale na datos:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![orihinal](../../../../translated_images/tl/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/tl/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Ngayong na-calibrate mo na ang naka-scale na datos, maaari mo nang i-scale ang datos para sa test:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Ipatupad ang ARIMA

Panahon na para ipatupad ang ARIMA! Gagamitin mo na ngayon ang `statsmodels` library na na-install mo kanina.

Ngayon, kailangan mong sundin ang ilang hakbang

   1. Tukuyin ang modelo sa pamamagitan ng pagtawag sa `SARIMAX()` at pagpasa rito ng mga parameter ng modelo: mga parameter na p, d, at q, at mga parameter na P, D, at Q.
   2. Ihanda ang modelo para sa datos ng training sa pamamagitan ng pagtawag sa function na fit() function.
   3. Gumawa ng mga prediksyon sa pamamagitan ng pagtawag sa `forecast()` function at pagtukoy sa bilang ng mga hakbang (na `horizon`) itataya.

> 🎓 Para saan ang lahat ng parameter na ito? Sa modelong ARIMA, may 3 parameter na ginagamit upang makatulong sa pagmomodelo ng mga pangunahing aspeto ng serye ng panahon: seasonality, trend, at ingay. Ang mga parameter na ito ay:

`p`: ang parameter na nauugnay sa autoregressive na bahagi ng modelo, na nagsasama ng *mga nakaraang* value.
`d`: ang parameter na nauugnay sa integrated na bahagi ng modelo, na nakaaapekto sa dami ng *differencing* (🎓 tandaan ang differencing 👆?) na ilalapat sa isang serye ng panahon.
`q`: ang parameter na nauugnay sa moving-average na bahagi ng modelo.

> Tandaan: Kung may seasonal na aspeto ang datos mo—gaya ng datos na ito—gumagamit tayo ng seasonal na modelong ARIMA (SARIMA). Kung gayon, kailangan mong gumamit ng isa pang hanay ng mga parameter: `P`, `D`, at `Q` na naglalarawan ng mga kaparehong ugnayan gaya ng `p`, `d`, at `q`, pero tumutugma sa mga seasonal na bahagi ng modelo.

1. Magsimula sa pagtatakda ng gusto mong halaga ng horizon. Subukan natin ang 3 oras:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Maaaring maging mahirap pumili ng pinakamahuhusay na halaga para sa mga parameter ng modelong ARIMA dahil medyo nakabatay ito sa pansariling pagpapasya at nangangailangan ng maraming oras. Maaari mong subukang gumamit ng `auto_arima()` function mula sa [`pyramid` library](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Sa ngayon, subukan ang ilang manu-manong pagpili upang makahanap ng mahusay na modelo.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    May ipi-print na talahanayan ng mga resulta.

Nabuo mo na ang una mong modelo! Ngayon, kailangan nating humanap ng paraan para suriin ito.

### Suriin ang iyong modelo

Inilalarawan ng buod sa itaas ang pag-aakma sa datos ng training. Para malaman kung gaano kahusay mag-forecast ang modelo para sa mga susunod na oras, gamitin ang **walk-forward evaluation**. Inaakma ng loop sa ibaba ang isang modelo sa pinakahuling 720 orasang reading at nagfo-forecast ng susunod na tatlong oras bago makita ang load ng mga oras na iyon.

Pagkatapos ng bawat forecast, idagdag lamang ang unang bagong naobserbahang load at alisin ang pinakalumang reading. Magsisimula ang susunod na forecast makalipas ang isang oras, hindi tatlong oras. Dahil dito, nananatiling magkakapareho ang laki ng training window, bagaman nangangailangan ng oras ang muling pag-aakma sa bawat hakbang.

1. Una, gumawa ng test data point para sa bawat hakbang ng HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | load | load+1 | load+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Gumawa ng mga prediksyon sa test data gamit ang paraang sliding window na ito, sa isang loop na kasinghaba ng test data:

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

    Mapapanood mo ang proseso ng training:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Ihambing ang mga prediksyon sa aktuwal na load:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Output
    |     |            | timestamp | h   | prediksyon | aktuwal   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Suriin ang katumpakan ng modelo

Suriin ang katumpakan ng modelo sa pamamagitan ng pagsubok sa mean absolute percentage error nito (MAPE) para sa lahat ng prediksyon.

> **🧮 Ipakita sa akin ang matematika**
>
> ![MAPE](../../../../translated_images/tl/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) ay ginagamit upang ipakita ang katumpakan ng prediksyon bilang ratio na inilalarawan ng pormula sa itaas. Hinahati ang pagkakaiba ng aktuwal na<sub>t</sub> at hinulaang<sub>t</sub> sa aktuwal na<sub>t</sub>. “Pinagsasama ang absolute value sa kalkulasyong ito para sa bawat oras na na-forecast at hinahati sa bilang ng mga naakmang punto na n.” [wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Isulat ang equation sa code:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Kalkulahin ang MAPE para sa isang hakbang:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE ng isang-hakbang na forecast:  0.5570581332313952 %

1. I-print ang MAPE ng multi-step na forecast:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Mas maganda ang mas mababang MAPE. Bilang baseline, subukang hulaan ang huling naobserbahang load para sa lahat ng tatlong oras sa bawat forecast. Ihambing ang error nito sa error ng modelo para sa magkakatulad na oras ng test, nang paisa-isa ayon sa forecast horizon.

1. Pero gaya ng dati, mas madaling makita ang ganitong sukat ng katumpakan kapag biswal, kaya i-plot natin ito:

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

    ![isang modelo ng serye ng panahon](../../../../translated_images/tl/accuracy.2c47fe1bf15f44b3.webp)

Saang bahagi malapit na sinusundan ng forecast ang load, at saang bahagi nito hindi natatantiyahan ang isang peak?

---

## 🚀Hamon

Magsaliksik tungkol sa mga paraan ng pagsubok sa katumpakan ng isang Modelong Serye ng Panahon. Tinalakay natin ang MAPE sa araling ito, pero may iba pa bang paraang magagamit mo? Magsaliksik at magdagdag ng mga paliwanag tungkol sa mga ito. Makakakita ka ng kapaki-pakinabang na dokumento [dito](https://otexts.com/fpp2/accuracy.html)

## [Pagsusulit pagkatapos ng aralin](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Pagbabalik-aral at sariling pag-aaral

Sinasaklaw lang ng araling ito ang mga pangunahing kaalaman sa Pagtataya ng Serye ng Panahon gamit ang ARIMA. Maglaan ng oras upang palalimin ang iyong kaalaman sa pamamagitan ng pagsisiyasat sa [repositoryong ito](https://microsoft.github.io/forecasting/) at sa iba't ibang uri ng modelo nito upang matutuhan ang iba pang paraan ng pagbuo ng mga modelo ng Serye ng Panahon.

## Takdang-aralin

[Isang bagong modelo ng ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->