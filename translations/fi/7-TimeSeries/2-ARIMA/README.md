# Aikasarjojen ennustaminen ARIMA-menetelmällä

Edellisessä oppitunnissa tutustuit hieman aikasarjojen ennustamiseen ja latasit aineiston, joka näyttää sähkökuorman vaihtelut tietyn ajanjakson aikana.

[![Johdanto ARIMA-menetelmään](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Katso yllä olevaa kuvaa klikkaamalla video: lyhyt johdanto ARIMA-malleihin. Esimerkki tehdään R:llä, mutta käsitteet ovat yleispäteviä.

## [Ennakkokysely](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Johdanto

Tässä oppitunnissa tutustut tiettyyn tapaan rakentaa malleja käyttämällä menetelmää [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA-mallit soveltuvat erityisen hyvin aineistoon, jossa esiintyy [epästationaarisuutta](https://wikipedia.org/wiki/Stationary_process).

## Yleisiä käsitteitä

Jotta voit käyttää ARIMA-menetelmää, sinun on tunnettava muutamia käsitteitä:

- 🎓 **Stationaarisuus**. Tilastotieteessä stationaarisuus tarkoittaa aineistoa, jonka jakauma ei muutu, kun sitä siirretään ajassa. Epästationaarisessa aineistossa puolestaan esiintyy trendeistä johtuvia vaihteluita, jotka on muunnettava ennen analysointia. Esimerkiksi kausivaihtelu voi aiheuttaa aineistoon vaihteluita, jotka voidaan poistaa kausittaisen differoinnin avulla.

- 🎓 **[Differointi](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Tilastotieteessä aineiston differointi tarkoittaa epästationaarisen aineiston muuntamista stationaariseksi poistamalla siitä muuttumaton trendi. ”Differointi poistaa aikasarjan tason muutokset, jolloin trendi ja kausivaihtelu häviävät ja aikasarjan keskiarvo vakiintuu.” [Shixiongin ym. artikkeli](https://arxiv.org/abs/1904.07632)

## ARIMA aikasarjojen yhteydessä

Käydään ARIMA-menetelmän osat läpi, jotta ymmärrät paremmin, miten se auttaa mallintamaan aikasarjoja ja tekemään niistä ennusteita.

- **AR – autoregressiivinen**. Autoregressiiviset mallit tarkastelevat nimensä mukaisesti ajassa taaksepäin analysoidakseen aineiston aiempia arvoja ja tehdäkseen niistä oletuksia. Näitä aiempia arvoja kutsutaan viiveiksi. Esimerkkinä voisi olla aineisto, joka kuvaa lyijykynien kuukausittaista myyntiä. Kunkin kuukauden myynnin kokonaismäärää pidettäisiin aineiston ”kehittyvänä muuttujana”. Tämä malli muodostetaan niin, että ”kiinnostuksen kohteena oleva kehittyvä muuttuja regressioidaan omien viivästettyjen (eli aiempien) arvojensa suhteen”. [Wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I – integroitu**. Samankaltaisista ARMA-malleista poiketen ARIMA-mallin I viittaa sen *[integroituun](https://wikipedia.org/wiki/Order_of_integration)* ominaisuuteen. Aineisto on integroitu, kun siihen sovelletaan differointivaiheita epästationaarisuuden poistamiseksi.

- **MA – liukuva keskiarvo**. Tämän mallin [liukuvan keskiarvon](https://wikipedia.org/wiki/Moving-average_model) osassa tulosmuuttuja määräytyy nykyisten ja aiempien viivearvojen perusteella.

Yhteenvetona: ARIMA-menetelmällä malli sovitetaan mahdollisimman tarkasti aikasarja-aineiston erityiseen muotoon.

## Harjoitus – ARIMA-mallin rakentaminen

Avaa tämän oppitunnin [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) kansio ja etsi [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) tiedosto.

1. Suorita muistikirja ladataksesi `statsmodels` Python-kirjaston; tarvitset sitä ARIMA-malleihin.

1. Lataa tarvittavat kirjastot

1. Lataa seuraavaksi vielä muutamia kirjastoja, joista on hyötyä aineiston piirtämisessä:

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

1. Lataa aineisto `/data/energy.csv` tiedostosta Pandas-dataframeen ja tarkastele sitä:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Piirrä kaikki saatavilla olevat energiatiedot tammikuusta 2012 joulukuuhun 2014. Yllätyksiä ei pitäisi olla, sillä näimme nämä tiedot jo edellisessä oppitunnissa:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Rakennetaan nyt malli!

### Luo opetus- ja testiaineistot

Jaa tuntikohtaiset lukemat ajan perusteella sekoittamatta niitä. Käytä ensin varhaisempia lukemia opettamiseen ja tarkista sitten ennusteet myöhemmillä lukemilla, jotka eivät olleet vielä käytettävissä ennustetta tehtäessä.

1. Käytä opettamiseen aikaväliä 1. marraskuuta – 29. joulukuuta 2014. Jätä viimeiset 48 tuntia, 30. ja 31. joulukuuta, testaukseen:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Havainnollista eroja:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![opetus- ja testiaineisto](../../../../translated_images/fi/train-test.8928d14e5b91fc94.webp)

### Valmistele aineisto opettamista varten

Seuraavaksi sinun on valmisteltava aineisto opettamista varten suodattamalla ja skaalaamalla se. Suodata aineistosta mukaan vain tarvitsemasi ajanjaksot ja sarakkeet ja skaalaa arvot, jotta ne asettuvat välille 0–1.

1. Suodata alkuperäisestä aineistosta mukaan vain edellä mainitut ajanjaksot kullekin joukolle sekä tarvittava sarake ”load” ja päivämäärä:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Näet aineiston muodon:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Skaalaa aineisto välille (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Havainnollista alkuperäistä ja skaalattua aineistoa:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![alkuperäinen](../../../../translated_images/fi/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/fi/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Nyt kun olet skaalannut opetusdatan, voit skaalata testidatan:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Toteuta ARIMA

On aika toteuttaa ARIMA-menetelmä! Käytät nyt `statsmodels` kirjastoa, jonka asensit aiemmin.

Seuraavaksi sinun on tehtävä useita vaiheita

   1. Määritä malli kutsumalla `SARIMAX()` ja antamalla mallin parametrit: p, d ja q sekä P, D ja Q.
   2. Valmistele malli opetusdataa varten kutsumalla fit() funktiota.
   3. Tee ennusteita kutsumalla `forecast()` funktiota ja määrittämällä ennustettavien vaiheiden määrä (jonka `horizon`) ennustat.

> 🎓 Mitä nämä kaikki parametrit tarkoittavat? ARIMA-mallissa käytetään kolmea parametria aikasarjan tärkeimpien piirteiden mallintamiseen: kausivaihtelun, trendin ja kohinan. Nämä parametrit ovat:

`p`: mallin autoregressiiviseen osaan liittyvä parametri, joka ottaa huomioon *aiemmat* arvot.
`d`: mallin integroituun osaan liittyvä parametri, joka vaikuttaa käytettävän *differoinnin* (🎓 muistatko differoinnin 👆?) määrään aikasarjassa.
`q`: mallin liukuvan keskiarvon osaan liittyvä parametri.

> Huomaa: jos aineistossasi esiintyy kausivaihtelua – kuten tässä aineistossa – käytämme kausittaista ARIMA-mallia (SARIMA). Tällöin tarvitaan toinen parametrisarja: `P`, `D`, ja `Q` jotka kuvaavat samoja yhteyksiä kuin `p`, `d`, ja `q`, mutta vastaavat mallin kausittaisia osia.

1. Aloita valitsemalla haluamasi ennustehorisontti. Kokeillaan kolmea tuntia:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMA-mallin parametrien parhaiden arvojen valitseminen voi olla haastavaa, sillä se on jossain määrin subjektiivista ja aikaa vievää. Voit harkita `auto_arima()` funktion käyttämistä [`pyramid` kirjastosta](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Kokeile toistaiseksi valita arvoja manuaalisesti hyvän mallin löytämiseksi.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Tulostaulukko näytetään.

Olet rakentanut ensimmäisen mallisi! Nyt meidän on löydettävä tapa arvioida sitä.

### Arvioi malliasi

Yllä oleva yhteenveto kuvaa sovitusta opetusdataan. Voit tarkistaa, kuinka hyvin malli ennustaa myöhempiä tunteja, käyttämällä **liukuvaa ennustearviointia**. Alla oleva silmukka sovittaa mallin viimeisimpiin 720 tuntikohtaiseen lukemaan ja ennustaa seuraavat kolme tuntia ennen kuin niiden kuormitustiedot ovat tiedossa.

Lisää kunkin ennusteen jälkeen mukaan vain ensimmäinen uusi havaittu kuormitusarvo ja poista vanhin lukema. Seuraava ennuste alkaa tuntia myöhemmin, ei kolmea tuntia myöhemmin. Näin opetusikkunan koko pysyy samana, vaikka mallin sovittaminen uudelleen kullakin askeleella vie aikaa.

1. Luo ensin testidatapiste kullekin HORIZON-askeleelle.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | kuorma | kuorma+1 | kuorma+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Tee testidatasta ennusteita silmukassa, joka käyttää liukuvaa ikkunaa ja jonka pituus vastaa testidatan pituutta:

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

    Voit seurata opettamisen etenemistä:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Vertaa ennusteita todelliseen kuormitukseen:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Tuloste
    |     |            | aikaleima | h   | ennuste | todellinen   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Tarkista mallin tarkkuus

Tarkista mallisi tarkkuus laskemalla sen keskimääräinen absoluuttinen prosenttivirhe (MAPE) kaikista ennusteista.

> **🧮 Näytä matematiikka**
>
> ![MAPE](../../../../translated_images/fi/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) kuvaa ennusteen tarkkuutta suhteena, joka määritellään yllä olevalla kaavalla. Todellisen arvon<sub>t</sub> ja ennustetun arvon<sub>t</sub> erotus jaetaan todellisella arvolla<sub>t</sub>. ”Tässä laskutoimituksessa itseisarvot lasketaan yhteen jokaiselta ennustetulta ajankohdalta ja jaetaan sovitettujen pisteiden lukumäärällä n.” [Wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Kirjoita yhtälö koodiksi:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Laske yhden askeleen MAPE:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    Yhden askeleen ennusteen MAPE: 0.5570581332313952 %

1. Tulosta usean askeleen ennusteen MAPE:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Pienempi MAPE on parempi. Vertailutasona voit ennustaa kunkin ennusteen kaikille kolmelle tunnille viimeksi havaittua kuormitusarvoa. Vertaa sen virhettä mallin virheeseen samoilla testitunneilla, yksi ennustehorisontti kerrallaan.

1. Tällaista tarkkuusmittaria on kuitenkin aina helpompi tarkastella visuaalisesti, joten piirretään se:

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

    ![aikasarjamalli](../../../../translated_images/fi/accuracy.2c47fe1bf15f44b3.webp)

Missä ennuste seuraa kuormitusta tarkasti, ja missä se ei osu huippuun?

---

## 🚀 Haaste

Tutustu tapoihin testata aikasarjamallin tarkkuutta. Tässä oppitunnissa käsitellään MAPE-arvoa, mutta voisiko käyttää myös muita menetelmiä? Tutki niitä ja tee niistä muistiinpanoja. Hyödyllinen dokumentti löytyy [täältä](https://otexts.com/fpp2/accuracy.html)

## [Loppukysely](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Kertaus ja itsenäinen opiskelu

Tämä oppitunti käsittelee vain aikasarjojen ennustamisen perusteita ARIMA-menetelmällä. Syvennä osaamistasi tutustumalla [tähän repositorioon](https://microsoft.github.io/forecasting/) ja sen erilaisiin mallityyppeihin oppiaksesi muita tapoja rakentaa aikasarjamalleja.

## Tehtävä

[Uusi ARIMA-malli](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->