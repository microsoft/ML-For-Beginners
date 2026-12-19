# Prognostisering av tidsserier med ARIMA

I föregående lektion lärde du dig lite om prognostisering av tidsserier och läste in en datamängd som visar variationer i den elektriska belastningen under en viss tidsperiod.

[![Introduktion till ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Klicka på bilden ovan för att se en video: En kort introduktion till ARIMA-modeller. Exemplet görs i R, men begreppen är universella.

## [Quiz före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Introduktion

I den här lektionen får du lära dig ett särskilt sätt att bygga modeller med [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA-modeller passar särskilt bra för att anpassa data som uppvisar [icke-stationaritet](https://wikipedia.org/wiki/Stationary_process).

## Allmänna begrepp

För att kunna arbeta med ARIMA behöver du känna till några begrepp:

- 🎓 **Stationaritet**. Ur ett statistiskt perspektiv avser stationaritet data vars fördelning inte förändras när den förskjuts i tiden. Icke-stationära data uppvisar alltså variationer på grund av trender som måste omvandlas för att kunna analyseras. Säsongsvariationer kan till exempel orsaka variationer i data och kan elimineras genom en process som kallas ”säsongsdifferentiering”.

- 🎓 **[Differentiering](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Ur ett statistiskt perspektiv avser differentiering av data processen att omvandla icke-stationära data till stationära data genom att ta bort den icke-konstanta trenden. ”Differentiering tar bort förändringarna i en tidsseries nivå, eliminerar trend och säsongsvariationer och stabiliserar därmed tidsseriens medelvärde.” [Artikel av Shixiong med flera](https://arxiv.org/abs/1904.07632)

## ARIMA i samband med tidsserier

Vi ska gå igenom ARIMA-delarna för att bättre förstå hur de hjälper oss att modellera tidsserier och göra prognoser utifrån dem.

- **AR – för AutoRegressive**. Autoregressiva modeller tittar, som namnet antyder, ”bakåt” i tiden för att analysera tidigare värden i dina data och göra antaganden om dem. Dessa tidigare värden kallas ”fördröjningar”. Ett exempel är data som visar den månatliga försäljningen av pennor. Den totala försäljningen för varje månad betraktas som en ”utvecklande variabel” i datamängden. Modellen byggs så att ”den utvecklande variabeln av intresse regresseras mot sina egna fördröjda (dvs. tidigare) värden.” [Wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I – för Integrated**. Till skillnad från de liknande ”ARMA”-modellerna avser ”I” i ARIMA dess *[integrerade](https://wikipedia.org/wiki/Order_of_integration)* aspekt. Data är ”integrerade” när differentieringssteg används för att eliminera icke-stationaritet.

- **MA – för Moving Average**. Modellens [glidande medelvärdes-](https://wikipedia.org/wiki/Moving-average_model) aspekt avser utdatavariabeln, som bestäms genom att observera det aktuella och tidigare värden av fördröjningarna.

Sammanfattningsvis används ARIMA för att anpassa en modell så nära som möjligt till den särskilda formen hos tidsseriedata.

## Övning – bygg en ARIMA-modell

Öppna [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) -mappen i den här lektionen och leta reda på filen [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Kör anteckningsboken för att läsa in `statsmodels` Python-biblioteket; du behöver det för ARIMA-modeller.

1. Läs in de bibliotek som behövs

1. Läs nu in ytterligare några bibliotek som är användbara för att rita upp data:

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

1. Läs in data från `/data/energy.csv` -filen i en Pandas-dataram och ta en titt:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Rita upp all tillgänglig energidata från januari 2012 till december 2014. Inget bör överraska oss, eftersom vi såg dessa data i föregående lektion:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Nu ska vi bygga en modell!

### Skapa tränings- och testdatamängder

Dela upp timavläsningarna kronologiskt utan att blanda dem. Börja med de tidigaste avläsningarna för träningen och jämför sedan prognoser med senare avläsningar som ännu inte fanns tillgängliga när respektive prognos gjordes.

1. Använd perioden 1 november till 29 december 2014 för träning. Spara de sista 48 timmarna, den 30 och 31 december, för testning:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Visualisera skillnaderna:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![tränings- och testdata](../../../../translated_images/sv/train-test.8928d14e5b91fc94.webp)

### Förbered data för träning

Nu behöver du förbereda data för träning genom att filtrera och skala dem. Filtrera datamängden så att den bara innehåller de tidsperioder och kolumner du behöver, och skala data för att säkerställa att värdena hamnar i intervallet 0,1.

1. Filtrera den ursprungliga datamängden så att den bara innehåller de tidigare nämnda tidsperioderna för varje mängd och endast den nödvändiga kolumnen ”load” samt datumet:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Du kan se datans form:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Skala data så att de hamnar i intervallet (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Visualisera ursprungliga data jämfört med skalade data:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![ursprungliga](../../../../translated_images/sv/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/sv/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Nu när du har skalat data kan du skala testdata:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Implementera ARIMA

Det är dags att implementera ARIMA! Nu ska du använda biblioteket `statsmodels` som du installerade tidigare.

Följ nu några steg

   1. Definiera modellen genom att anropa `SARIMAX()` och ange modellparametrarna: parametrarna p, d och q samt parametrarna P, D och Q.
   2. Förbered modellen för träningsdata genom att anropa fit() -funktionen.
   3. Gör prognoser genom att anropa funktionen `forecast()` och ange antalet steg (som `horizon`) ska prognostiseras.

> 🎓 Vad är alla dessa parametrar till för? I en ARIMA-modell används tre parametrar för att modellera de viktigaste aspekterna av en tidsserie: säsongsvariationer, trend och brus. Parametrarna är:

`p`: parametern som hör till modellens autoregressiva aspekt och som tar hänsyn till *tidigare* värden.
`d`: parametern som hör till modellens integrerade del och påverkar mängden *differentiering* (🎓 Kommer du ihåg differentiering 👆?) som ska tillämpas på en tidsserie.
`q`: parametern som hör till modellens glidande medelvärdesdel.

> Obs! Om dina data har säsongsvariationer – vilket de har här – använder vi en säsongsbaserad ARIMA-modell (SARIMA). Då behöver du använda en annan uppsättning parametrar: `P`, `D`, och `Q` som beskriver samma samband som `p`, `d`, och `q`, men motsvarar modellens säsongskomponenter.

1. Börja med att ange önskat prognosintervall. Vi provar tre timmar:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Det kan vara svårt att välja de bästa värdena för parametrarna i en ARIMA-modell, eftersom det är något subjektivt och tidskrävande. Du kan överväga att använda en `auto_arima()` funktion från biblioteket [`pyramid` library](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Prova tills vidare att välja några värden manuellt för att hitta en bra modell.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    En resultattabell skrivs ut.

Du har byggt din första modell! Nu behöver vi hitta ett sätt att utvärdera den.

### Utvärdera modellen

Sammanfattningen ovan beskriver en anpassning till träningsdata. Om du vill se hur väl modellen prognostiserar de kommande timmarna använder du **rullande utvärdering framåt**. Loopen nedan anpassar en modell till de 720 senaste timavläsningarna och prognostiserar de följande tre timmarna innan belastningen för någon av dem har observerats.

Efter varje prognos lägger du bara till den första nyobserverade belastningen och tar bort den äldsta avläsningen. Nästa prognos börjar en timme senare, inte tre timmar senare. Då behålls träningsfönstret av samma storlek, men det tar tid att anpassa modellen på nytt vid varje steg.

1. Skapa först en testdatapunkt för varje HORIZON-steg.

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

1. Gör prognoser för testdata med den här glidande fönstermetoden i en loop vars längd motsvarar testdatans längd:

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

    Du kan se hur träningen utförs:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Jämför prognoserna med den faktiska belastningen:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Resultat
    |     |            | tidsstämpel | h   | prognos | faktiskt värde   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Kontrollera modellens träffsäkerhet

Kontrollera modellens träffsäkerhet genom att beräkna dess medelabsoluta procentuella fel (MAPE) för alla prognoser.

> **🧮 Visa matematiken**
>
> ![MAPE](../../../../translated_images/sv/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) används för att visa prognosernas träffsäkerhet som ett förhållande enligt formeln ovan. Skillnaden mellan det faktiska värdet<sub>t</sub> och det prognostiserade värdet<sub>t</sub> divideras med det faktiska värdet<sub>t</sub>. ”Absolutbeloppet i den här beräkningen summeras för varje prognostiserad tidpunkt och divideras med antalet anpassade punkter n.” [Wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Skriv uttrycket som kod:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Beräkna MAPE för ett steg:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE för en prognos med ett steg:  0.5570581332313952 %

1. Skriv ut MAPE för prognosen med flera steg:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Lägre MAPE är bättre. Som jämförelse kan du prova att prognostisera den senast observerade belastningen för alla tre timmar i varje prognos. Jämför felet med modellens fel för samma testtimmar, ett prognosintervall i taget.

1. Men som alltid är det lättare att se den här typen av träffsäkerhetsmått visuellt, så låt oss rita upp det:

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

    ![en tidsseriemodell](../../../../translated_images/sv/accuracy.2c47fe1bf15f44b3.webp)

Var följer prognosen belastningen väl, och var missar den en topp?

---

## 🚀Utmaning

Undersök olika sätt att testa träffsäkerheten hos en tidsseriemodell. Vi tar upp MAPE i den här lektionen, men finns det andra metoder du kan använda? Undersök dem och gör anteckningar. Ett användbart dokument finns [här](https://otexts.com/fpp2/accuracy.html)

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Repetition och självstudier

Den här lektionen tar bara upp grunderna i tidsserieprognostisering med ARIMA. Ta dig tid att fördjupa dina kunskaper genom att utforska [det här kodförrådet](https://microsoft.github.io/forecasting/) och dess olika modelltyper för att lära dig andra sätt att skapa tidsseriemodeller.

## Uppgift

[En ny ARIMA-modell](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->