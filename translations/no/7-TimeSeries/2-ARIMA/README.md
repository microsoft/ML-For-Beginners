# Tidsserieprognoser med ARIMA

I forrige leksjon lærte du litt om tidsserieprognoser og lastet inn et datasett som viser svingningene i elektrisk belastning over en tidsperiode.

[![Introduksjon til ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Klikk på bildet ovenfor for å se en video: En kort introduksjon til ARIMA-modeller. Eksemplet er laget i R, men konseptene er universelle.

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Introduksjon

I denne leksjonen skal du lære om en bestemt måte å bygge modeller på med [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA-modeller egner seg spesielt godt til å tilpasse data som viser [ikke-stasjonaritet](https://wikipedia.org/wiki/Stationary_process).

## Generelle konsepter

For å kunne arbeide med ARIMA er det noen konsepter du må kjenne til:

- 🎓 **Stasjonaritet**. I statistisk sammenheng viser stasjonaritet til data der fordelingen ikke endres når dataene forskyves i tid. Ikke-stasjonære data viser dermed svingninger på grunn av trender som må transformeres før de kan analyseres. Sesongvariasjoner kan for eksempel føre til svingninger i dataene, og disse kan fjernes ved en prosess kalt «sesongdifferensiering».

- 🎓 **[Differensiering](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. I statistisk sammenheng viser differensiering av data til prosessen med å transformere ikke-stasjonære data slik at de blir stasjonære, ved å fjerne den ikke-konstante trenden. «Differensiering fjerner endringene i nivået til en tidsserie, eliminerer trender og sesongvariasjoner og stabiliserer dermed gjennomsnittet til tidsserien.» [Artikkel av Shixiong et al.](https://arxiv.org/abs/1904.07632)

## ARIMA i sammenheng med tidsserier

La oss se nærmere på delene av ARIMA for å forstå bedre hvordan metoden hjelper oss med å modellere tidsserier og lage prognoser for dem.

- **AR – for autoregressiv**. Autoregressive modeller ser, som navnet tilsier, «bakover» i tid for å analysere tidligere verdier i dataene dine og gjøre antakelser om dem. Disse tidligere verdiene kalles «lagger». Et eksempel kan være data som viser månedlig salg av blyanter. Salgssummen for hver måned regnes som en «variabel i utvikling» i datasettet. Denne modellen bygges ved at «variabelen vi er interessert i, blir regressert på sine egne forskjøvede ((dvs. tidligere)) verdier». [Wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I – for integrert**. I motsetning til de lignende «ARMA»-modellene viser «I» i ARIMA til det *[integrerte](https://wikipedia.org/wiki/Order_of_integration)* aspektet. Dataene er «integrert» når differensieringstrinn brukes for å eliminere ikke-stasjonaritet.

- **MA – for glidende gjennomsnitt**. Det [glidende gjennomsnitts](https://wikipedia.org/wiki/Moving-average_model) aspektet ved denne modellen viser til utgangsvariabelen, som bestemmes ved å observere gjeldende og tidligere verdier av laggene.

Kort sagt brukes ARIMA til å tilpasse en modell så godt som mulig til den spesielle formen til tidsseriedata.

## Øvelse – bygg en ARIMA-modell

Åpne [_/arbeids_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) mappen i denne leksjonen og finn [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) -filen.

1. Kjør notatboken for å laste inn `statsmodels` Python-biblioteket; du trenger dette for ARIMA-modeller.

1. Last inn nødvendige biblioteker

1. Last deretter inn noen flere biblioteker som er nyttige for å plotte data:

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

1. Last inn dataene fra `/data/energy.csv` -filen i en Pandas-dataframe, og ta en titt:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Plott alle tilgjengelige energidata fra januar 2012 til desember 2014. Det burde ikke være noen overraskelser, siden vi så disse dataene i forrige leksjon:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Nå skal vi bygge en modell!

### Opprett trenings- og testdatasett

Del opp timeavlesningene etter tid uten å stokke dem. Begynn med de tidligste avlesningene til trening, og kontroller deretter prognosene mot senere avlesninger som ennå ikke var tilgjengelige da hver prognose ble laget.

1. Bruk perioden fra 1. november til 29. desember 2014 til trening. Hold av de siste 48 timene, 30. og 31. desember, til testing:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Visualiser forskjellene:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![trenings- og testdata](../../../../translated_images/no/train-test.8928d14e5b91fc94.webp)

### Klargjør dataene for trening

Nå må du klargjøre dataene for trening ved å filtrere og skalere dem. Filtrer datasettet slik at det bare inneholder tidsperiodene og kolonnene du trenger, og skaler dataene slik at verdiene ligger i intervallet 0,1.

1. Filtrer det opprinnelige datasettet slik at det bare inneholder de nevnte tidsperiodene for hvert sett, og bare den nødvendige kolonnen «load» samt datoen:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Du kan se formen på dataene:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Skaler dataene slik at de ligger i området (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Visualiser de opprinnelige dataene sammenlignet med de skalerte dataene:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![opprinnelige](../../../../translated_images/no/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/no/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Nå som du har kalibrert de skalerte dataene, kan du skalere testdataene:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Implementer ARIMA

Det er på tide å implementere ARIMA! Nå skal du bruke `statsmodels` -biblioteket som du installerte tidligere.

Nå må du følge flere trinn

   1. Definer modellen ved å kalle `SARIMAX()` og sende inn modellparameterne: parameterne p, d og q samt parameterne P, D og Q.
   2. Klargjør modellen for treningsdataene ved å kalle fit() -funksjonen.
   3. Lag prognoser ved å kalle `forecast()` -funksjonen og angi antall trinn (som `horizon`) skal prognostiseres.

> 🎓 Hva brukes alle disse parameterne til? I en ARIMA-modell brukes det tre parametere til å modellere de viktigste aspektene ved en tidsserie: sesongvariasjoner, trend og støy. Disse parameterne er:

`p`: parameteren som er knyttet til modellens autoregressive aspekt, og som inkluderer *tidligere* verdier.
`d`: parameteren som er knyttet til modellens integrerte del, og som påvirker hvor mye *differensiering* (🎓 husker du differensiering 👆?) som skal brukes på en tidsserie.
`q`: parameteren som er knyttet til modellens glidende gjennomsnittsdel.

> Merk: Hvis dataene dine har et sesongmessig aspekt – noe disse dataene har – bruker vi en sesongbasert ARIMA-modell (SARIMA). Da må du bruke et annet sett med parametere: `P`, `D`, og `Q` som beskriver de samme sammenhengene som `p`, `d`, og `q`, men som svarer til modellens sesongkomponenter.

1. Begynn med å angi ønsket prognosehorisont. La oss prøve 3 timer:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Det kan være utfordrende å velge de beste verdiene for parameterne i en ARIMA-modell, siden det er nokså subjektivt og tidkrevende. Du kan vurdere å bruke en `auto_arima()` -funksjon fra [`pyramid` -biblioteket](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Prøv foreløpig noen manuelle valg for å finne en god modell.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    En resultattabell skrives ut.

Du har bygget din første modell! Nå må vi finne en måte å evaluere den på.

### Evaluer modellen

Sammendraget ovenfor beskriver en tilpasning til treningsdataene. For å se hvor godt modellen prognostiserer de neste timene, kan du bruke **rullerende evaluering**. Løkken nedenfor tilpasser en modell til de siste 720 timeavlesningene og prognostiserer de neste tre timene før belastningsverdiene for disse timene er kjent.

Etter hver prognose legger du bare til den første nylig observerte belastningsverdien og fjerner den eldste avlesningen. Den neste prognosen starter én time senere, ikke tre timer senere. Dette holder treningsvinduet like stort, selv om det tar tid å tilpasse modellen på nytt for hvert trinn.

1. Opprett først ett testdatapunkt for hvert HORIZON-trinn.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | belastning | belastning+1 | belastning+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Lag prognoser for testdataene ved hjelp av denne glidende vindu-tilnærmingen i en løkke som har samme lengde som testdataene:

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

    Du kan følge med på treningen:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Sammenlign prognosene med den faktiske belastningen:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Resultat
    |     |            | tidsstempel | t   | prognose | faktisk   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Kontroller modellens nøyaktighet

Kontroller modellens nøyaktighet ved å teste den gjennomsnittlige absolutte prosentfeilen (MAPE) for alle prognosene.

> **🧮 Vis meg matematikken**
>
> ![MAPE](../../../../translated_images/no/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) brukes til å vise prognosenøyaktighet som et forholdstall definert av formelen ovenfor. Forskjellen mellom faktisk<sub>t</sub> og prognostisert<sub>t</sub> deles på faktisk<sub>t</sub>. «Den absolutte verdien i denne beregningen summeres for hvert prognostiserte tidspunkt og deles på antallet tilpassede punkter n.» [Wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Skriv uttrykket i kode:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Beregn MAPE for ett trinn:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE for én trinns prognose: 0.5570581332313952 %

1. Skriv ut MAPE for prognosen over flere trinn:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Lavere MAPE er bedre. Som et sammenligningsgrunnlag kan du prøve å bruke den sist observerte belastningen som prognose for alle tre timene i hver prognose. Sammenlign feilen med modellens feil for de samme testtimene, én prognosehorisont om gangen.

1. Men som alltid er det enklere å se denne typen nøyaktighetsmåling visuelt, så la oss plotte den:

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

    ![en tidsseriemodell](../../../../translated_images/no/accuracy.2c47fe1bf15f44b3.webp)

Hvor følger prognosen belastningen godt, og hvor går den glipp av en topp?

---

## 🚀Utfordring

Undersøk ulike måter å teste nøyaktigheten til en tidsseriemodell på. Vi tar for oss MAPE i denne leksjonen, men finnes det andre metoder du kan bruke? Undersøk dem og skriv kommentarer om dem. Du finner et nyttig dokument [her](https://otexts.com/fpp2/accuracy.html)

## [Quiz etter leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Repetisjon og selvstudium

Denne leksjonen dekker bare det grunnleggende om tidsserieprognoser med ARIMA. Ta deg tid til å fordype kunnskapen din ved å utforske [dette repositoriet](https://microsoft.github.io/forecasting/) og de ulike modelltypene for å lære andre måter å bygge tidsseriemodeller på.

## Oppgave

[En ny ARIMA-modell](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->