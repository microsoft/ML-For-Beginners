# Utabiri wa mfululizo wa wakati kwa kutumia ARIMA

Katika somo lililopita, ulijifunza kidogo kuhusu utabiri wa mfululizo wa wakati na kupakia seti ya data inayoonyesha mabadiliko ya mzigo wa umeme katika kipindi fulani.

[![Utangulizi wa ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Bofya picha hapo juu kutazama video: Utangulizi mfupi wa miundo ya ARIMA. Mfano umetengenezwa kwa R, lakini dhana zake ni za jumla.

## [Jaribio kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Utangulizi

Katika somo hili, utajifunza njia mahususi ya kuunda miundo kwa kutumia [ARIMA: *A*utorejeshaji wa awali*R*urejeshaji *I*iliyounganishwa *M*wastani unaosogea *A*wastani](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Miundo ya ARIMA inafaa hasa kuoanisha data inayoonyesha [kutokuwa tulivu](https://wikipedia.org/wiki/Stationary_process).

## Dhana za jumla

Ili uweze kutumia ARIMA, kuna baadhi ya dhana unazohitaji kuzijua:

- 🎓 **Kutulia**. Katika muktadha wa takwimu, data tulivu ni data ambayo usambazaji wake haubadiliki inapohamishwa katika wakati. Kwa hiyo, data isiyotulia huonyesha mabadiliko yanayotokana na mielekeo ambayo lazima ibadilishwe ili iweze kuchanganuliwa. Kwa mfano, misimu inaweza kusababisha mabadiliko katika data na yanaweza kuondolewa kwa mchakato wa 'tofauti za misimu'.

- 🎓 **[Kupata tofauti](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Katika muktadha wa takwimu, kupata tofauti za data ni mchakato wa kubadilisha data isiyotulia ili iwe tulivu kwa kuondoa mwelekeo wake usiobadilika. "Kupata tofauti huondoa mabadiliko ya kiwango cha mfululizo wa wakati, na hivyo kuondoa mielekeo na misimu na, kwa matokeo, kufanya wastani wa mfululizo wa wakati kuwa thabiti." [Makala ya Shixiong na wenzake](https://arxiv.org/abs/1904.07632)

## ARIMA katika muktadha wa mfululizo wa wakati

Hebu tuchambue sehemu za ARIMA ili kuelewa vizuri jinsi inavyotusaidia kuunda miundo ya mfululizo wa wakati na kufanya utabiri.

- **AR - kwa AutoRegressive**. Miundo ya urejeshaji wa awali, kama jina linavyodokeza, hutazama nyuma katika wakati ili kuchanganua thamani za awali za data yako na kufanya makisio kuzihusu. Thamani hizi za awali huitwa 'ucheleweshaji'. Kwa mfano, data inaweza kuonyesha mauzo ya penseli ya kila mwezi. Jumla ya mauzo ya kila mwezi ingezingatiwa kuwa 'kigezo kinachobadilika' katika seti ya data. Muundo huu huundwa kwa kurejesha "kigezo kinachobadilika kinachohusika dhidi ya thamani zake zilizocheleweshwa (yaani, za awali) ". [wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I - kwa Integrated**. Tofauti na miundo inayofanana ya 'ARMA', 'I' katika ARIMA inarejelea kipengele chake cha *[kuunganishwa](https://wikipedia.org/wiki/Order_of_integration)* . Data 'huunganishwa' hatua za kupata tofauti zinapotumika ili kuondoa kutokuwa tulivu.

- **MA - kwa Moving Average**. Kipengele cha [wastani unaosogea](https://wikipedia.org/wiki/Moving-average_model) cha muundo huu kinarejelea kigezo cha matokeo kinachoamuliwa kwa kuchunguza thamani za sasa na za awali za ucheleweshaji.

Kwa kifupi: ARIMA hutumika kuoanisha muundo na aina mahususi ya data ya mfululizo wa wakati kwa ukaribu iwezekanavyo.

## Zoezi - unda muundo wa ARIMA

Fungua [_/kazi_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) folda katika somo hili na utafute faili ya [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Endesha daftari ili kupakia `statsmodels` maktaba ya Python; utaihitaji kwa miundo ya ARIMA.

1. Pakia maktaba zinazohitajika

1. Sasa, pakia maktaba nyingine kadhaa zinazofaa kwa kuchora grafu za data:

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

1. Pakia data kutoka kwenye `/data/energy.csv` faili kwenye fremu ya data ya Pandas kisha uitazame:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Chora grafu ya data yote ya nishati inayopatikana kuanzia Januari 2012 hadi Desemba 2014. Haipaswi kuwa na mshangao wowote kwa kuwa tuliona data hii katika somo lililopita:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Sasa, hebu tuunde muundo!

### Unda seti za data za mafunzo na majaribio

Sasa kwa kuwa data yako imepakiwa, unaweza kuitenganisha katika seti za mafunzo na majaribio. Utafunza muundo wako kwa kutumia seti ya mafunzo. Kama kawaida, baada ya muundo kukamilisha mafunzo, utatathmini usahihi wake kwa kutumia seti ya majaribio. Unahitaji kuhakikisha kuwa seti ya majaribio inahusu kipindi cha baadaye kuliko seti ya mafunzo, ili muundo usipate taarifa kutoka vipindi vya wakati vijavyo.

1. Tenga kipindi cha miezi miwili kuanzia Septemba 1 hadi Oktoba 31, 2014 kwa seti ya mafunzo. Seti ya majaribio itajumuisha kipindi cha miezi miwili kuanzia Novemba 1 hadi Desemba 31, 2014:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

    Kwa kuwa data hii inaonyesha matumizi ya nishati ya kila siku, ina mpangilio thabiti wa msimu, lakini matumizi yanafanana zaidi na yale ya siku za hivi karibuni.

1. Onyesha tofauti kwa grafu:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![data za mafunzo na majaribio](../../../../translated_images/sw/train-test.8928d14e5b91fc94.webp)

    Therefore, using a relatively small window of time for training the data should be sufficient.

    > Note: Since the function we use to fit the ARIMA model uses in-sample validation during fitting, we will omit validation data.

### Andaa data kwa ajili ya mafunzo

Sasa, unahitaji kuandaa data kwa ajili ya mafunzo kwa kuichuja na kuipima kwa kipimo sawa. Chuja seti yako ya data ili ijumuishe vipindi vya wakati na safu wima unazohitaji pekee, na uipime ili thamani zake ziwe katika masafa ya 0 hadi 1.

1. Chuja seti asili ya data ili ijumuishe vipindi vya wakati vilivyotajwa hapo juu kwa kila seti, na safu wima inayohitajika ya 'load' pamoja na tarehe pekee:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Unaweza kuona umbo la data:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Pima data ili iwe katika masafa ya (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Onyesha data asili na data iliyopimwa kwa grafu:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![asili](../../../../translated_images/sw/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/sw/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Sasa kwa kuwa umerekebisha data iliyopimwa, unaweza kupima data ya majaribio:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Tekeleza ARIMA

Ni wakati wa kutekeleza ARIMA! Sasa utatumia maktaba ya `statsmodels` uliyosakinisha awali.

Sasa unahitaji kufuata hatua kadhaa

   1. Fafanua muundo kwa kuita `SARIMAX()` na kutoa vigezo vya muundo: vigezo vya p, d, na q, pamoja na vigezo vya P, D, na Q.
   2. Andaa muundo kwa ajili ya data ya mafunzo kwa kuita() kazi.
   3. Fanya utabiri kwa kuita kazi ya `forecast()` na kubainisha idadi ya hatua (za `horizon`) kutabiri.

> 🎓 Vigezo hivi vyote ni vya nini? Katika muundo wa ARIMA kuna vigezo 3 vinavyotumika kusaidia kuunda muundo wa vipengele vikuu vya mfululizo wa wakati: misimu, mwelekeo na kelele. Vigezo hivi ni:

`p`: kigezo kinachohusishwa na kipengele cha urejeshaji wa awali wa muundo, ambacho hujumuisha thamani za *awali* .
`d`: kigezo kinachohusishwa na sehemu iliyounganishwa ya muundo, kinachoathiri kiasi cha *kupata tofauti* (🎓 unakumbuka kupata tofauti hapo juu?) kitakachotumika kwa mfululizo wa wakati.
`q`: kigezo kinachohusishwa na sehemu ya wastani unaosogea ya muundo.

> Dokezo: Ikiwa data yako ina kipengele cha msimu—kama ilivyo katika data hii—tunatumia muundo wa ARIMA wa msimu (SARIMA). Katika hali hiyo unahitaji kutumia seti nyingine ya vigezo: `P`, `D`, na `Q` vinavyoeleza mahusiano yale yale kama `p`, `d`, na `q`, lakini vinahusiana na vipengele vya msimu vya muundo.

1. Anza kwa kuweka thamani ya upeo wa utabiri unayopendelea. Hebu tujaribu saa 3:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Kuchagua thamani bora za vigezo vya muundo wa ARIMA kunaweza kuwa changamoto, kwa kuwa ni kazi inayotegemea uamuzi wa mtu na inayochukua muda. Unaweza kufikiria kutumia kazi ya `auto_arima()` kutoka kwenye maktaba ya [`pyramid` maktaba](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Kwa sasa, jaribu kuchagua baadhi ya thamani mwenyewe ili kupata muundo mzuri.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Jedwali la matokeo limechapishwa.

Umeunda muundo wako wa kwanza! Sasa tunahitaji kutafuta njia ya kuutathmini.

### Tathmini muundo wako

Ili kutathmini muundo wako, unaweza kufanya kile kinachoitwa `walk forward` uthibitishaji. Kwa vitendo, miundo ya mfululizo wa wakati hufunzwa upya kila mara data mpya inapopatikana. Hii huruhusu muundo kufanya utabiri bora zaidi katika kila hatua ya wakati.

Kuanzia mwanzo wa mfululizo wa wakati kwa kutumia mbinu hii, funza muundo kwa seti ya data ya mafunzo. Kisha tabiri hatua ya wakati inayofuata. Utabiri huo hutathminiwa kwa kulinganisha na thamani inayojulikana. Kisha seti ya mafunzo hupanuliwa ili kujumuisha thamani inayojulikana, na mchakato hurudiwa.

> Dokezo: Ili kufanya mafunzo yawe na ufanisi zaidi, weka dirisha la seti ya mafunzo katika ukubwa usiobadilika. Kwa hiyo, kila unapoongeza uchunguzi mpya kwenye seti ya mafunzo, ondoa uchunguzi kutoka mwanzo wa seti.

Mchakato huu hutoa makadirio ya kuaminika zaidi ya utendaji wa muundo katika matumizi halisi. Hata hivyo, gharama yake ni kufanya hesabu za miundo mingi. Hili linakubalika ikiwa data ni ndogo au muundo ni rahisi, lakini linaweza kuwa tatizo data inapokuwa kubwa.

Uthibitishaji wa hatua kwa hatua ndiyo kiwango bora zaidi cha kutathmini miundo ya mfululizo wa wakati na unapendekezwa kwa miradi yako mwenyewe.

1. Kwanza, unda kipengele kimoja cha data ya majaribio kwa kila hatua ya HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | mzigo | mzigo+1 | mzigo+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Fanya utabiri kwenye data yako ya majaribio kwa kutumia mbinu hii ya dirisha linalosogea katika kitanzi chenye marudio sawa na urefu wa data ya majaribio:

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

    Unaweza kuona mafunzo yakiendelea:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Linganisha utabiri na mzigo halisi:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Matokeo
    |     |            | muhuri wa wakati | h   | utabiri | halisi   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Angalia usahihi wa modeli

Angalia usahihi wa modeli yako kwa kupima wastani wa asilimia ya makosa kamili (MAPE) katika utabiri wote.

> **🧮 Nionyeshe hesabu**
>
> ![MAPE](../../../../translated_images/sw/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) hutumika kuonyesha usahihi wa utabiri kama uwiano unaofafanuliwa na fomula iliyo hapo juu. Tofauti kati ya thamani halisi<sub>t</sub> na thamani iliyotabiriwa<sub>t</sub> hugawanywa kwa thamani halisi ya<sub>t</sub>. "Thamani kamili katika hesabu hii hujumlishwa kwa kila nukta ya muda iliyotabiriwa na kugawanywa kwa idadi ya nukta zilizorekebishwa n." [Wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Andika mlinganyo katika msimbo:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Hesabu MAPE ya hatua moja:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE ya utabiri wa hatua moja:  0.5570581332313952 %

1. Chapisha MAPE ya utabiri wa hatua nyingi:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Nambari ndogo ni bora: kumbuka kuwa utabiri wenye MAPE ya 10 una kosa la 10%.

1. Lakini kama kawaida, ni rahisi kuona aina hii ya kipimo cha usahihi kwa macho, kwa hiyo tuchore grafu:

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

    ![modeli ya mfululizo wa muda](../../../../translated_images/sw/accuracy.2c47fe1bf15f44b3.webp)

🏆 Grafu nzuri sana, inayoonyesha modeli yenye usahihi mzuri. Hongera!

---

## 🚀Changamoto

Chunguza kwa kina njia za kupima usahihi wa Modeli ya Mfululizo wa Muda. Katika somo hili tunagusia MAPE, lakini kuna njia nyingine unazoweza kutumia? Zifanyie utafiti na uzieleze. Hati yenye manufaa inaweza kupatikana [hapa](https://otexts.com/fpp2/accuracy.html)

## [Jaribio baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Mapitio na Kujisomea

Somo hili linagusia tu misingi ya utabiri wa mfululizo wa muda kwa kutumia ARIMA. Tenga muda wa kukuza maarifa yako kwa kuchunguza [hazina hii](https://microsoft.github.io/forecasting/) na aina zake mbalimbali za modeli ili kujifunza njia nyingine za kuunda modeli za mfululizo wa muda.

## Kazi ya Nyumbani

[Modeli mpya ya ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->