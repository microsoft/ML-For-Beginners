# Tidsserieprognoser med ARIMA

I den forrige lektion lærte du lidt om tidsserieprognoser og indlæste et datasæt, der viser udsvingene i den elektriske belastning over en periode.

[![Introduktion til ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Klik på billedet ovenfor for at se en video: En kort introduktion til ARIMA-modeller. Eksemplet er lavet i R, men begreberne er universelle.

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Introduktion

I denne lektion vil du opdage en bestemt måde at bygge modeller med [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA-modeller er særligt velegnede til at tilpasse data, der udviser [ikke-stationaritet](https://wikipedia.org/wiki/Stationary_process).

## Generelle begreber

For at kunne arbejde med ARIMA er der nogle begreber, du skal kende:

- 🎓 **Stationaritet**. I statistisk sammenhæng henviser stationaritet til data, hvis fordeling ikke ændres, når dataene forskydes i tid. Ikke-stationære data viser altså udsving på grund af tendenser, som skal transformeres for at kunne analyseres. Sæsonudsving kan for eksempel skabe udsving i dataene og kan fjernes ved hjælp af en proces kaldet 'sæsondifferensiering'.

- 🎓 **[Differensdannelse](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Differensdannelse af data henviser, igen i statistisk sammenhæng, til processen med at transformere ikke-stationære data til stationære data ved at fjerne den ikke-konstante tendens. "Differensdannelse fjerner ændringer i niveauet for en tidsserie, eliminerer tendens og sæsonudsving og stabiliserer dermed tidsseriens middelværdi." [Artikel af Shixiong m.fl.](https://arxiv.org/abs/1904.07632)

## ARIMA i forbindelse med tidsserier

Lad os gennemgå delene af ARIMA for bedre at forstå, hvordan modellen hjælper os med at modellere tidsserier og lave prognoser for dem.

- **AR – for AutoRegressive**. Autoregressive modeller ser, som navnet antyder, 'tilbage' i tiden for at analysere tidligere værdier i dine data og drage antagelser om dem. Disse tidligere værdier kaldes 'lag'. Et eksempel kunne være data, der viser det månedlige salg af blyanter. Hver måneds samlede salg betragtes som en 'udviklende variabel' i datasættet. Denne model bygges ved, at "den udviklende variabel af interesse regresseres på sine egne laggede (dvs. tidligere) værdier." [Wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I – for Integrated**. I modsætning til de lignende 'ARMA'-modeller henviser 'I'et' i ARIMA til modellens *[integrerede](https://wikipedia.org/wiki/Order_of_integration)* aspekt. Dataene er 'integrerede', når der anvendes differensdannelse for at eliminere ikke-stationaritet.

- **MA – for Moving Average**. Modellens [glidende gennemsnits](https://wikipedia.org/wiki/Moving-average_model) aspekt henviser til outputvariablen, der bestemmes ved at observere de aktuelle og tidligere lagværdier.

Kort sagt bruges ARIMA til at tilpasse en model så tæt som muligt til den særlige form for tidsseriedata.

## Øvelse – byg en ARIMA-model

Åbn mappen [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) i denne lektion, og find filen [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Kør notesbogen for at indlæse `statsmodels` Python-biblioteket; du skal bruge det til ARIMA-modeller.

1. Indlæs de nødvendige biblioteker

1. Indlæs nu flere biblioteker, der er nyttige til at plotte data:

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

1. Indlæs dataene fra `/data/energy.csv` filen i en Pandas-dataramme, og tag et kig:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Plot alle de tilgængelige energidata fra januar 2012 til december 2014. Der burde ikke være nogen overraskelser, da vi så disse data i den forrige lektion:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Lad os nu bygge en model!

### Opret trænings- og testdatasæt

Opdel timemålingerne efter tid uden at blande dem. Begynd med de tidligste målinger til træning, og sammenlign derefter prognoserne med senere målinger, som endnu ikke var tilgængelige, da hver prognose blev lavet.

1. Brug perioden fra 1. november til 29. december 2014 til træning. Gem de sidste 48 timer, den 30. og 31. december, til test:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Visualisér forskellene:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![trænings- og testdata](../../../../translated_images/da/train-test.8928d14e5b91fc94.webp)

### Forbered dataene til træning

Nu skal du forberede dataene til træning ved at filtrere og skalere dem. Filtrér datasættet, så det kun indeholder de tidsperioder og kolonner, du har brug for, og skalér dataene, så de afbildes i intervallet 0,1.

1. Filtrér det oprindelige datasæt, så det kun omfatter de ovennævnte tidsperioder for hvert sæt og kun den nødvendige kolonne 'load' samt datoen:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Du kan se dataenes form:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Skalér dataene, så de ligger i intervallet (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Visualisér de oprindelige data sammenlignet med de skalerede data:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![oprindelige](../../../../translated_images/da/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/da/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Nu, hvor du har kalibreret de skalerede data, kan du skalere testdataene:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Implementér ARIMA

Det er tid til at implementere ARIMA! Du skal nu bruge `statsmodels` biblioteket, som du installerede tidligere.

Nu skal du følge flere trin

   1. Definér modellen ved at kalde `SARIMAX()` og angive modelparametrene: parametrene p, d og q samt parametrene P, D og Q.
   2. Forbered modellen til træningsdataene ved at kalde funktionen fit() .
   3. Lav forudsigelser ved at kalde funktionen `forecast()` og angive antallet af trin (for `horizon`) prognosen.

> 🎓 Hvad bruges alle disse parametre til? I en ARIMA-model er der 3 parametre, som hjælper med at modellere de vigtigste aspekter af en tidsserie: sæsonudsving, tendens og støj. Parametrene er:

`p`: parameteren, der er knyttet til modellens autoregressive aspekt, og som inddrager *tidligere* værdier.
`d`: parameteren, der er knyttet til modellens integrerede del, og som påvirker omfanget af *differensdannelse* (🎓 Husk differensdannelse 👆?) der skal anvendes på en tidsserie.
`q`: parameteren, der er knyttet til modellens glidende gennemsnitsdel.

> Bemærk: Hvis dine data har et sæsonpræget aspekt – hvilket disse data har – bruger vi en sæsonbestemt ARIMA-model (SARIMA). I så fald skal du bruge et andet sæt parametre: `P`, `D`, og `Q` som beskriver de samme sammenhænge som `p`, `d`, og `q`, men svarer til modellens sæsonkomponenter.

1. Start med at angive din foretrukne prognosehorisont. Lad os prøve 3 timer:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Det kan være vanskeligt at vælge de bedste værdier for parametrene i en ARIMA-model, da det til en vis grad er subjektivt og tidskrævende. Du kan overveje at bruge en `auto_arima()` funktion fra [`pyramid` biblioteket](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Prøv indtil videre nogle manuelle valg for at finde en god model.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    En resultattabel udskrives.

Du har bygget din første model! Nu skal vi finde en måde at evaluere den på.

### Evaluér din model

Resuméet ovenfor beskriver et fit til træningsdataene. Brug **evaluering med fremadskridende vindue**. Løkken nedenfor tilpasser en model til de seneste 720 timemålinger og forudsiger de næste tre timer, før nogen af deres belastningsværdier er kendt.

Efter hver prognose tilføjes kun den først observerede nye belastningsværdi, og den ældste måling fjernes. Den næste prognose begynder en time senere, ikke tre timer senere. På den måde bevares træningsvinduets størrelse, selvom det tager tid at tilpasse modellen igen ved hvert trin.

1. Opret først et testdatapunkt for hvert HORIZON-trin.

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

1. Lav forudsigelser for dine testdata ved hjælp af denne tilgang med et glidende vindue i en løkke med samme længde som testdataene:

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

    Du kan følge med i træningen:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Sammenlign forudsigelserne med den faktiske belastning:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Output
    |     |            | tidsstempel | t   | forudsigelse | faktisk   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Kontrollér modellens nøjagtighed

Kontrollér modellens nøjagtighed ved at teste dens gennemsnitlige absolutte procentvise fejl (MAPE) for alle forudsigelserne.

> **🧮 Vis mig matematikken**
>
> ![MAPE](../../../../translated_images/da/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) bruges til at vise forudsigelsesnøjagtigheden som et forholdstal, der er defineret af formlen ovenfor. Forskellen mellem den faktiske<sub>t</sub> og den forudsagte<sub>t</sub> divideres med den faktiske<sub>t</sub>. "Den absolutte værdi i denne beregning summeres for hvert forudsagt tidspunkt og divideres med antallet af tilpassede punkter n." [Wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Skriv ligningen som kode:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Beregn MAPE for ét trin:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE for en et-trinsprognose: 0.5570581332313952 %

1. Udskriv MAPE for prognosen med flere trin:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    En lavere MAPE er bedre. Prøv som grundlinje at forudsige den senest observerede belastning for alle tre timer i hver prognose. Sammenlign dens fejl med modellens fejl for de samme testtimer, én prognosehorisont ad gangen.

1. Men som altid er det lettere at se denne type nøjagtighedsmåling visuelt, så lad os plotte den:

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

    ![en tidsseriemodel](../../../../translated_images/da/accuracy.2c47fe1bf15f44b3.webp)

Hvor følger prognosen belastningen tæt, og hvor overser den en top?

---

## 🚀Udfordring

Undersøg, hvordan man kan teste nøjagtigheden af en tidsseriemodel. Vi berører MAPE i denne lektion, men findes der andre metoder, du kan bruge? Undersøg dem, og skriv noter om dem. Du kan finde et nyttigt dokument [her](https://otexts.com/fpp2/accuracy.html)

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Gennemgang og selvstudium

Denne lektion berører kun det grundlæggende i tidsserieprognoser med ARIMA. Brug lidt tid på at uddybe din viden ved at dykke ned i [dette repository](https://microsoft.github.io/forecasting/) og dets forskellige modeltyper for at lære andre måder at opbygge tidsseriemodeller på.

## Opgave

[En ny ARIMA-model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->