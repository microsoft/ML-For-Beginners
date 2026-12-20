# Tijdreeksvoorspellingen met ARIMA

In de vorige les heb je iets geleerd over tijdreeksvoorspellingen en een dataset geladen die de schommelingen in de elektrische belasting over een bepaalde periode laat zien.

[![Inleiding tot ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Klik op de afbeelding hierboven voor een video: een korte inleiding tot ARIMA-modellen. Het voorbeeld is gemaakt in R, maar de concepten zijn universeel.

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Inleiding

In deze les ontdek je een specifieke manier om modellen te bouwen met [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA-modellen zijn bijzonder geschikt voor het modelleren van gegevens die [niet-stationair zijn](https://wikipedia.org/wiki/Stationary_process).

## Algemene concepten

Om met ARIMA te kunnen werken, moet je een aantal concepten kennen:

- 🎓 **Stationariteit**. In een statistische context verwijst stationariteit naar gegevens waarvan de verdeling niet verandert wanneer ze in de tijd worden verschoven. Niet-stationaire gegevens vertonen dus schommelingen als gevolg van trends, die moeten worden getransformeerd om ze te kunnen analyseren. Seizoensinvloeden kunnen bijvoorbeeld schommelingen in gegevens veroorzaken en kunnen worden verwijderd met een proces van 'seizoensdifferentiatie'.

- 🎓 **[Differentiatie](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. In een statistische context verwijst het differentiëren van gegevens naar het proces waarbij niet-stationaire gegevens worden getransformeerd zodat ze stationair worden, door de niet-constante trend te verwijderen. "Differentiatie verwijdert veranderingen in het niveau van een tijdreeks, waardoor trend en seizoensinvloeden verdwijnen en het gemiddelde van de tijdreeks stabiel wordt." [Artikel van Shixiong et al.](https://arxiv.org/abs/1904.07632)

## ARIMA in de context van tijdreeksen

Laten we de onderdelen van ARIMA nader bekijken om beter te begrijpen hoe het ons helpt tijdreeksen te modelleren en voorspellingen te doen.

- **AR - voor autoregressief**. Autoregressieve modellen kijken, zoals de naam al aangeeft, terug in de tijd om eerdere waarden in je gegevens te analyseren en daar aannames over te doen. Deze eerdere waarden worden 'vertragingen' genoemd. Een voorbeeld hiervan zijn gegevens die de maandelijkse verkoop van potloden weergeven. Het totale aantal verkopen van elke maand wordt beschouwd als een 'variabele in ontwikkeling' in de dataset. Dit model wordt opgebouwd doordat de "variabele in ontwikkeling waarin we geïnteresseerd zijn, wordt geregresseerd op haar eigen vertraagde (d.w.z. eerdere) waarden." [Wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I - voor geïntegreerd**. In tegenstelling tot vergelijkbare 'ARMA'-modellen verwijst de 'I' in ARIMA naar het *[geïntegreerde](https://wikipedia.org/wiki/Order_of_integration)* aspect. De gegevens zijn 'geïntegreerd' wanneer differentiestappen worden toegepast om niet-stationariteit te elimineren.

- **MA - voor voortschrijdend gemiddelde**. Het [voortschrijdend-gemiddelde](https://wikipedia.org/wiki/Moving-average_model) aspect van dit model verwijst naar de uitvoervariabele, die wordt bepaald door de huidige en eerdere waarden van de vertragingen te bekijken.

Kortom: ARIMA wordt gebruikt om een model zo goed mogelijk te laten aansluiten bij de specifieke vorm van tijdreeksgegevens.

## Oefening - bouw een ARIMA-model

Open de [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) map in deze les en zoek het bestand [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Voer het notebook uit om de `statsmodels` Python-bibliotheek te laden; die heb je nodig voor ARIMA-modellen.

1. Laad de benodigde bibliotheken

1. Laad nu nog enkele bibliotheken die handig zijn om gegevens te visualiseren:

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

1. Laad de gegevens uit het `/data/energy.csv` bestand in een Pandas-dataframe en bekijk ze:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Breng alle beschikbare energiegegevens van januari 2012 tot en met december 2014 in kaart. Dit zou geen verrassingen moeten opleveren, want we hebben deze gegevens in de vorige les al gezien:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Laten we nu een model bouwen!

### Maak trainings- en testdatasets

Splits de uurlijkse metingen op tijd op, zonder ze te schudden. Gebruik eerst de eerdere metingen om te trainen en controleer vervolgens de voorspellingen aan de hand van latere metingen die nog niet beschikbaar waren toen elke voorspelling werd gedaan.

1. Gebruik 1 november tot en met 29 december 2014 voor de training. Houd de laatste 48 uur, 30 en 31 december, apart voor de test:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Visualiseer de verschillen:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![trainings- en testgegevens](../../../../translated_images/nl/train-test.8928d14e5b91fc94.webp)

### Bereid de gegevens voor op de training

Vervolgens moet je de gegevens voorbereiden op de training door ze te filteren en te schalen. Filter je dataset zodat alleen de benodigde perioden en kolommen overblijven, en schaal de gegevens zodat ze binnen het interval 0,1 vallen.

1. Filter de oorspronkelijke dataset zodat deze alleen de eerder genoemde perioden per set bevat en alleen de benodigde kolom 'load' plus de datum:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Je kunt de vorm van de gegevens zien:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Schaal de gegevens naar het bereik (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Visualiseer de oorspronkelijke en geschaalde gegevens:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![oorspronkelijke](../../../../translated_images/nl/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/nl/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Nu je de gegevens hebt geschaald, kun je de testgegevens schalen:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMA implementeren

Tijd om ARIMA te implementeren! Je gaat nu de `statsmodels` bibliotheek gebruiken die je eerder hebt geïnstalleerd.

Nu moet je een aantal stappen volgen

   1. Definieer het model door `SARIMAX()` aan te roepen en de modelparameters door te geven: de parameters p, d en q, en de parameters P, D en Q.
   2. Bereid het model voor op de trainingsgegevens door de functie fit() aan te roepen.
   3. Doe voorspellingen door de functie `forecast()` aan te roepen en het aantal stappen op te geven (dat je `horizon`) wilt voorspellen.

> 🎓 Waar zijn al deze parameters voor? In een ARIMA-model worden 3 parameters gebruikt om de belangrijkste aspecten van een tijdreeks te modelleren: seizoensinvloeden, trend en ruis. Dit zijn de parameters:

`p`: de parameter die hoort bij het autoregressieve aspect van het model, dat rekening houdt met *eerdere* waarden.
`d`: de parameter die hoort bij het geïntegreerde deel van het model en die van invloed is op de hoeveelheid *differentiatie* (🎓 Weet je nog wat differentiatie is? 👆) die op een tijdreeks moet worden toegepast.
`q`: de parameter die hoort bij het voortschrijdend-gemiddeldegedeelte van het model.

> Opmerking: als je gegevens een seizoensgebonden aspect hebben — en dat is hier het geval — gebruiken we een seizoensgebonden ARIMA-model (SARIMA). In dat geval moet je een andere set parameters gebruiken: `P`, `D`, en `Q` die dezelfde verbanden beschrijven als `p`, `d`, en `q`, maar betrekking hebben op de seizoenscomponenten van het model.

1. Begin met het instellen van de gewenste voorspellingshorizon. Laten we 3 uur proberen:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    De beste waarden voor de parameters van een ARIMA-model kiezen kan lastig zijn, omdat dit enigszins subjectief en tijdrovend is. Je kunt overwegen een `auto_arima()` functie uit de [`pyramid` bibliotheek te gebruiken](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Probeer voorlopig handmatig enkele waarden te kiezen om een goed model te vinden.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Er wordt een tabel met resultaten weergegeven.

Je hebt je eerste model gebouwd! Nu moeten we een manier vinden om het te evalueren.

### Evalueer je model

De bovenstaande samenvatting beschrijft een fit op de trainingsgegevens. Gebruik een **voortschrijdende evaluatie**. De onderstaande lus fit een model op de meest recente 720 uurlijkse metingen en voorspelt de volgende drie uur, voordat de belasting voor die uren bekend is.

Voeg na elke voorspelling alleen de eerste nieuw waargenomen belasting toe en verwijder de oudste meting. De volgende voorspelling begint één uur later, niet drie uur later. Zo blijft het trainingsvenster even groot, al kost het tijd om het model bij elke stap opnieuw te fitten.

1. Maak eerst voor elke HORIZON-stap een testgegevenspunt.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | belasting | belasting+1 | belasting+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Doe voorspellingen voor je testgegevens met deze aanpak met een schuivend venster, in een lus die even lang is als de testgegevens:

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

    Je kunt de training zien plaatsvinden:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Vergelijk de voorspellingen met de werkelijke belasting:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Uitvoer
    |     |            | tijdstempel | u   | voorspelling | werkelijk   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Controleer de nauwkeurigheid van het model

Controleer de nauwkeurigheid van je model door de gemiddelde absolute procentuele fout te testen (MAPE) voor alle voorspellingen.

> **🧮 Toon me de wiskunde**
>
> ![MAPE](../../../../translated_images/nl/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) wordt gebruikt om de voorspellingsnauwkeurigheid weer te geven als een verhouding die wordt gedefinieerd door de bovenstaande formule. Het verschil tussen de werkelijke<sub>t</sub> en voorspelde<sub>t</sub> wordt gedeeld door de werkelijke<sub>t</sub>. "De absolute waarde in deze berekening wordt opgeteld voor elk voorspeld tijdstip en gedeeld door het aantal gefitte punten n." [Wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Schrijf de vergelijking in code uit:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Bereken de MAPE voor één stap:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE voor éénstapsvoorspelling: 0.5570581332313952 %

1. Druk de MAPE voor de meerstapsvoorspelling af:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Een lagere MAPE is beter. Probeer als referentie voor elk van de drie uren van elke voorspelling de laatst waargenomen belasting te voorspellen. Vergelijk de fout daarvan met de fout van het model voor dezelfde testuren, één voorspellingshorizon tegelijk.

1. Maar zoals altijd is dit soort nauwkeurigheidsmeting makkelijker te zien, dus laten we die visualiseren:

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

    ![een tijdreeksmodel](../../../../translated_images/nl/accuracy.2c47fe1bf15f44b3.webp)

Waar volgt de voorspelling de belasting nauwkeurig, en waar mist ze een piek?

---

## 🚀Uitdaging

Verdiep je in manieren om de nauwkeurigheid van een tijdreeksmodel te testen. In deze les bespreken we MAPE, maar zijn er andere methoden die je kunt gebruiken? Zoek ze op en beschrijf ze. Een nuttig document vind je [hier](https://otexts.com/fpp2/accuracy.html)

## [Quiz na afloop van de les](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Herhaling en zelfstudie

Deze les behandelt slechts de basisprincipes van tijdreeksvoorspellingen met ARIMA. Neem de tijd om je kennis te verdiepen door je te verdiepen in [deze repository](https://microsoft.github.io/forecasting/) en de verschillende modeltypen ervan om andere manieren te ontdekken om tijdreeksmodellen te bouwen.

## Opdracht

[Een nieuw ARIMA-model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->