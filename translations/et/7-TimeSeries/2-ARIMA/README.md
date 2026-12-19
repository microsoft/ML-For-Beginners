# Aegridade prognoosimine ARIMA abil

Eelmises õppetunnis õppisite veidi aegridade prognoosimise kohta ja laadisite andmestiku, mis näitab elektrikoormuse kõikumist teatud ajavahemikul.

[![ARIMA sissejuhatus](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Video vaatamiseks klõpsake ülaloleval pildil: lühike sissejuhatus ARIMA-mudelitesse. Näide on tehtud R-is, kuid mõisted on universaalsed.

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Sissejuhatus

Selles õppetunnis tutvute konkreetse viisiga luua mudeleid, kasutades [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA-mudelid sobivad eriti hästi selliste andmete sobitamiseks, millel esineb [mittestatsionaarsus](https://wikipedia.org/wiki/Stationary_process).

## Üldmõisted

ARIMA-ga töötamiseks peate tundma mõningaid mõisteid:

- 🎓 **Statsionaarsus**. Statistika kontekstis tähendab statsionaarsus andmeid, mille jaotus ajas nihutamisel ei muutu. Mittestatsionaarsed andmed kõiguvad trendide tõttu ning neid tuleb analüüsimiseks teisendada. Näiteks võib sesoonsus andmetes kõikumisi põhjustada ning selle saab kõrvaldada hooajalise diferentsimise abil.

- 🎓 **[Diferentsimine](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Statistika kontekstis tähendab andmete diferentsimine mittestatsionaarsete andmete teisendamist statsionaarseteks, eemaldades nende muutuva trendi. „Diferentsimine eemaldab aegridade taseme muutused, kõrvaldades trendi ja sesoonsuse ning stabiliseerides seeläbi aegridade keskmise.“ [Shixiong jt artikkel](https://arxiv.org/abs/1904.07632)

## ARIMA aegridade kontekstis

Vaatame ARIMA osad lähemalt üle, et paremini mõista, kuidas see aitab aegridasid modelleerida ja nende põhjal prognoose teha.

- **AR – autoregressiivne**. Autoregressiivsed mudelid vaatavad, nagu nimigi ütleb, ajas „tagasi“, et analüüsida teie andmete varasemaid väärtusi ja teha nende kohta oletusi. Neid varasemaid väärtusi nimetatakse viitaegadeks. Näiteks andmed, mis näitavad pliiatsite igakuist müüki. Iga kuu müügi kogusummat käsitletaks andmestikus „muutuva muutujana“. See mudel koostatakse nii, et „huvipakkuv muutuv muutuja regresseeritakse omaenda viitajaga (st varasema) väärtusega.“ [wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I – integreeritud**. Sarnaselt ARMA-mudelitele viitab ARIMA-tähis „I“ selle *[integreeritud](https://wikipedia.org/wiki/Order_of_integration)* aspektile. Andmed on „integreeritud“, kui mittestatsionaarsuse kõrvaldamiseks rakendatakse diferentsimise etappe.

- **MA – libisev keskmine**. Selle mudeli [libiseva keskmise](https://wikipedia.org/wiki/Moving-average_model) aspekt viitab väljundmuutujale, mis määratakse kindlaks praeguste ja varasemate viitaegade väärtuste vaatlemise teel.

Kokkuvõtteks: ARIMA abil sobitatakse mudel aegridade andmete erivormiga võimalikult hästi.

## Harjutus – ARIMA-mudeli loomine

Avage selle õppetunni [_/töökataloog_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) ja leidke sealt fail [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Käivitage märkmik, et laadida `statsmodels` Pythoni teek; seda läheb ARIMA-mudelite jaoks vaja.

1. Laadige vajalikud teegid

1. Nüüd laadige andmete visualiseerimiseks veel mõned kasulikud teegid:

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

1. Laadige andmed failist `/data/energy.csv` Pandas DataFrame'i ja vaadake neid:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Joonistage kogu saadaoleva energia andmed ajavahemikul jaanuarist 2012 kuni detsembrini 2014. Üllatusi ei tohiks olla, sest nägime neid andmeid eelmises õppetunnis:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Nüüd loome mudeli!

### Treening- ja testandmestike loomine

Jagage tunnipõhised näidud aja järgi, neid segamata. Alustage varasematest näitudest treeningu jaoks ning kontrollige seejärel prognoose hilisemate näitude põhjal, mis polnud iga prognoosi tegemise ajal veel kättesaadavad.

1. Kasutage treeninguks ajavahemikku 1. novembrist kuni 29. detsembrini 2014. Jätke viimased 48 tundi, 30. ja 31. detsember, testimiseks:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Visualiseerige erinevused:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![treening- ja testandmed](../../../../translated_images/et/train-test.8928d14e5b91fc94.webp)

### Andmete ettevalmistamine treeninguks

Nüüd peate andmed treeninguks ette valmistama, neid filtreerides ja skaleerides. Filtreerige andmestik nii, et alles jääksid ainult vajalikud ajavahemikud ja veerud, ning skaleerige andmed vahemikku 0–1.

1. Filtreerige algset andmestikku nii, et iga jaotuse jaoks jääks alles ainult eespool nimetatud ajavahemik ning vajalik veerg „load“ ja kuupäev:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Näete andmete kuju:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Skaleerige andmed vahemikku (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Visualiseerige algandmed ja skaleeritud andmed:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![algne](../../../../translated_images/et/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/et/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Nüüd, kui olete skaleeritud andmed kalibreerinud, saate skaleerida ka testandmed:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMA rakendamine

On aeg ARIMA rakendada! Nüüd kasutate teeki `statsmodels` mille varem installisite.

Nüüd tuleb järgida mitut sammu

   1. Määratlege mudel, kutsudes välja funktsiooni `SARIMAX()` ja edastades sellele mudeli parameetrid: p, d ja q ning P, D ja Q.
   2. Valmistage mudel treeningandmete jaoks ette, kutsudes välja fit() funktsiooni.
   3. Tehke prognoose, kutsudes välja funktsiooni `forecast()` ja määrates sammude arvu (mille kohta `horizon`) prognoosida.

> 🎓 Milleks kõik need parameetrid on? ARIMA-mudelis kasutatakse kolme parameetrit aegridade põhiaspektide modelleerimiseks: sesoonsus, trend ja müra. Need parameetrid on järgmised:

`p`: mudeli autoregressiivse aspektiga seotud parameeter, mis hõlmab *varasemaid* väärtusi.
`d`: mudeli integreeritud osaga seotud parameeter, mis mõjutab *diferentsimise* (🎓 mäletate diferentsimist 👆?) hulka, mida aegridadele rakendada.
`q`: mudeli libiseva keskmise osaga seotud parameeter.

> Märkus. Kui teie andmetel on sesoonne aspekt – nagu neil andmetel –, kasutame sesoonset ARIMA-mudelit (SARIMA). Sel juhul tuleb kasutada teist parameetrite komplekti: `P`, `D`, ja `Q` mis kirjeldavad samu seoseid mis `p`, `d`, ja `q`, kuid vastavad mudeli sesoonsetele komponentidele.

1. Alustage, määrates eelistatud prognoosihorisondi. Proovime kolme tundi:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMA-mudeli parameetrite parimate väärtuste valimine võib olla keeruline, sest see on mõnevõrra subjektiivne ja aeganõudev. Võiksite kasutada teegi `auto_arima()` funktsiooni [`pyramid` teegist](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Proovige praegu käsitsi väärtusi valida, et leida hea mudel.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Tulemused väljastatakse tabelina.

Olete loonud oma esimese mudeli! Nüüd peame leidma viisi selle hindamiseks.

### Mudeli hindamine

Ülaltoodud kokkuvõte kirjeldab sobitust treeningandmetele. Et näha, kui hästi mudel prognoosib hilisemaid tunde, kasutage **libiseva prognoosimise hindamist**. Allolev tsükkel sobitab mudeli viimase 720 tunninäidu põhjal ja prognoosib järgmised kolm tundi, enne kui nende tundide koormusväärtused teada on.

Lisage pärast iga prognoosi ainult esimene äsja vaadeldud koormusväärtus ja eemaldage vanim näit. Järgmine prognoos algab tund hiljem, mitte kolme tunni pärast. Nii püsib treeningaken sama suurusega, kuigi igas etapis uuesti sobitamine võtab aega.

1. Kõigepealt looge iga HORISONT-sammu kohta üks testandmepunkt.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | koormus | koormus+1 | koormus+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Tehke testandmete põhjal prognoose, kasutades libiseva akna lähenemist ja tsüklit, mille pikkus võrdub testandmete arvuga:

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

    Saate jälgida treeningu käiku:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Võrrelge prognoose tegeliku koormusega:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Väljund
    |     |            | ajatempel | h   | prognoos | tegelik   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Mudeli täpsuse kontrollimine

Kontrollige mudeli täpsust, arvutades keskmise absoluutse protsentuaalse vea (MAPE) kõigi prognooside põhjal.

> **🧮 Näita matemaatikat**
>
> ![MAPE](../../../../translated_images/et/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) kasutatakse prognoosi täpsuse näitamiseks suhtarvuna, mis on määratletud ülaltoodud valemiga. Tegeliku väärtuse<sub>t</sub> ja prognoositud väärtuse<sub>t</sub> vahe jagatakse tegeliku väärtusega<sub>t</sub>. „Selle arvutuse absoluutväärtused liidetakse kokku iga prognoositud ajahetke kohta ning jagatakse sobitatud punktide arvuga n.“ [wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Esitage võrrand koodina:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Arvutage ühe sammu MAPE:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    Ühe sammu prognoosi MAPE:  0.5570581332313952 %

1. Väljastage mitme sammu prognoosi MAPE:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Väiksem MAPE on parem. Võrdluseks proovige prognoosida iga prognoosi kõigi kolme tunni jaoks viimast vaadeldud koormusväärtust. Võrrelge selle viga mudeli veaga samade testtundide puhul, üks prognoosihorisont korraga.

1. Kuid nagu ikka, on sellist täpsusmõõtu lihtsam visuaalselt hinnata, seega joonistame selle:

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

    ![aegridade mudel](../../../../translated_images/et/accuracy.2c47fe1bf15f44b3.webp)

Millistes kohtades järgib prognoos koormust täpselt ja millistes ei taba see tippu?

---

## 🚀Väljakutse

Uurige, kuidas aegridade mudeli täpsust testida. Selles õppetunnis käsitleme MAPE-t, kuid kas on veel muid meetodeid, mida saaksite kasutada? Uurige neid ja tehke märkmeid. Abiks oleva dokumendi leiate [siit](https://otexts.com/fpp2/accuracy.html)

## [Loengujärgne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Kordamine ja iseseisev õpe

See õppetund käsitleb ainult ARIMA abil aegridade prognoosimise põhitõdesid. Süvenda oma teadmisi, uurides [seda hoidlat](https://microsoft.github.io/forecasting/) ja selle erinevaid mudelitüüpe, et õppida muid viise aegridade mudelite loomiseks.

## Ülesanne

[Uus ARIMA-mudel](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->