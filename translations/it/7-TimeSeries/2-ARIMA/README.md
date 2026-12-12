# Previsione di serie temporali con ARIMA

Nella lezione precedente hai imparato qualcosa sulla previsione di serie temporali e hai caricato un set di dati che mostra le fluttuazioni del carico elettrico in un determinato periodo.

[![Introduzione ad ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Fai clic sull'immagine qui sopra per guardare un video: breve introduzione ai modelli ARIMA. L'esempio è realizzato in R, ma i concetti sono universali.

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Introduzione

In questa lezione scoprirai un metodo specifico per creare modelli con [ARIMA: *A*uto*R*egressivo *I*ntegrato *M*edia *M*obile](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). I modelli ARIMA sono particolarmente adatti a modellare dati che mostrano [non stazionarietà](https://wikipedia.org/wiki/Stationary_process).

## Concetti generali

Per poter lavorare con ARIMA, è necessario conoscere alcuni concetti:

- 🎓 **Stazionarietà**. In ambito statistico, la stazionarietà si riferisce a dati la cui distribuzione non cambia quando vengono traslati nel tempo. I dati non stazionari mostrano invece fluttuazioni dovute a tendenze, che devono essere trasformate per poter essere analizzate. La stagionalità, per esempio, può introdurre fluttuazioni nei dati e può essere eliminata tramite un processo di «differenziazione stagionale».

- 🎓 **[Differenziazione](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. In ambito statistico, la differenziazione dei dati è il processo che trasforma dati non stazionari in dati stazionari, rimuovendo la tendenza non costante. «La differenziazione elimina le variazioni del livello di una serie temporale, rimuovendo tendenza e stagionalità e stabilizzando di conseguenza la media della serie temporale.» [Articolo di Shixiong et al.](https://arxiv.org/abs/1904.07632)

## ARIMA nel contesto delle serie temporali

Esaminiamo le componenti di ARIMA per capire meglio come ci aiuta a modellare le serie temporali e a fare previsioni.

- **AR - per AutoRegressivo**. Come suggerisce il nome, i modelli autoregressivi guardano indietro nel tempo per analizzare i valori precedenti dei dati e formulare ipotesi su di essi. Questi valori precedenti sono chiamati «ritardi». Un esempio potrebbe essere un set di dati che mostra le vendite mensili di matite. Il totale delle vendite di ciascun mese sarebbe considerato una «variabile in evoluzione» nel set di dati. Questo modello si basa sul fatto che «la variabile in evoluzione di interesse viene regredita sui propri valori ritardati ((cioè, i valori precedenti) ).» [Wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I - per Integrato**. A differenza dei modelli simili «ARMA», la «I» di ARIMA si riferisce alla sua *[componente integrata](https://wikipedia.org/wiki/Order_of_integration)* . I dati sono «integrati» quando si applicano passaggi di differenziazione per eliminare la non stazionarietà.

- **MA - per Media Mobile**. La [componente della media mobile](https://wikipedia.org/wiki/Moving-average_model) di questo modello si riferisce alla variabile di output, determinata osservando i valori attuali e passati dei ritardi.

In sintesi: ARIMA viene usato per adattare un modello il più possibile alla forma particolare dei dati di una serie temporale.

## Esercizio: crea un modello ARIMA

Apri la [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) cartella di questa lezione e individua il file [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Esegui il notebook per caricare la libreria Python; `statsmodels` ti servirà per i modelli ARIMA.

1. Carica le librerie necessarie

1. Ora carica altre librerie utili per rappresentare graficamente i dati:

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

1. Carica i dati dal file `/data/energy.csv` in un dataframe Pandas e dai un'occhiata:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Rappresenta graficamente tutti i dati energetici disponibili da gennaio 2012 a dicembre 2014. Non dovrebbero esserci sorprese, dato che abbiamo già visto questi dati nella lezione precedente:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Ora creiamo un modello!

### Crea i set di dati di training e test

Ora che i dati sono stati caricati, puoi suddividerli in set di training e di test. Addestrerai il modello sul set di training. Come di consueto, una volta completato l'addestramento, ne valuterai l'accuratezza usando il set di test. Devi assicurarti che il set di test copra un periodo successivo a quello del set di training, così che il modello non acquisisca informazioni da periodi futuri.

1. Assegna al set di training un periodo di due mesi, dal 1° settembre al 31 ottobre 2014. Il set di test comprenderà il periodo di due mesi dal 1° novembre al 31 dicembre 2014:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

    Poiché questi dati rappresentano il consumo energetico giornaliero, presentano un forte andamento stagionale, ma il consumo è più simile a quello dei giorni più recenti.

1. Visualizza le differenze:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![dati di training e di test](../../../../translated_images/it/train-test.8928d14e5b91fc94.webp)

    Therefore, using a relatively small window of time for training the data should be sufficient.

    > Note: Since the function we use to fit the ARIMA model uses in-sample validation during fitting, we will omit validation data.

### Prepara i dati per il training

Ora devi preparare i dati per il training applicando filtri e ridimensionando i dati. Filtra il set di dati in modo da includere solo i periodi e le colonne necessari, quindi ridimensiona i dati affinché rientrino nell'intervallo 0,1.

1. Filtra il set di dati originale per includere solo i periodi menzionati per ciascun set e soltanto la colonna necessaria «load» oltre alla data:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Puoi vedere la forma dei dati:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Ridimensiona i dati per portarli nell'intervallo (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Visualizza i dati originali e quelli ridimensionati:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![originali](../../../../translated_images/it/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/it/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Ora che hai ridimensionato i dati, puoi ridimensionare i dati di test:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Implementa ARIMA

È il momento di implementare ARIMA! Ora userai la libreria `statsmodels` che hai installato in precedenza.

Ora devi seguire diversi passaggi

   1. Definisci il modello chiamando `SARIMAX()` e passandogli i parametri del modello: p, d e q, nonché P, D e Q.
   2. Prepara il modello per i dati di training chiamando la funzione fit() .
   3. Fai previsioni chiamando la funzione `forecast()` e specificando il numero di passaggi (da `horizon`) prevedere.

> 🎓 A cosa servono tutti questi parametri? In un modello ARIMA si usano 3 parametri per modellare gli aspetti principali di una serie temporale: stagionalità, tendenza e rumore. Questi parametri sono:

`p`: il parametro associato alla componente autoregressiva del modello, che include i valori *passati* .
`d`: il parametro associato alla componente integrata del modello, che determina la quantità di *differenziazione* (🎓 ricordi la differenziazione 👆?) da applicare a una serie temporale.
`q`: il parametro associato alla componente della media mobile del modello.

> Nota: se i dati hanno una componente stagionale, come in questo caso, usiamo un modello ARIMA stagionale (SARIMA). In tal caso, devi usare un altro insieme di parametri: `P`, `D`, e `Q` che descrivono le stesse relazioni di `p`, `d`, e `q`, ma corrispondono alle componenti stagionali del modello.

1. Inizia impostando l'orizzonte di previsione desiderato. Proviamo con 3 ore:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Scegliere i valori migliori per i parametri di un modello ARIMA può essere difficile, perché è in parte soggettivo e richiede tempo. Potresti valutare l'uso di una funzione `auto_arima()` della libreria [`pyramid` library](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Per ora, prova alcune selezioni manuali per individuare un buon modello.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Viene stampata una tabella dei risultati.

Hai creato il tuo primo modello! Ora dobbiamo trovare un modo per valutarlo.

### Valuta il modello

Per valutare il modello, puoi eseguire la cosiddetta `walk forward` validazione. In pratica, i modelli di serie temporali vengono riaddestrati ogni volta che diventano disponibili nuovi dati. Questo permette al modello di fare la previsione migliore a ogni passaggio temporale.

Partendo dall'inizio della serie temporale e usando questa tecnica, addestra il modello sul set di dati di training. Poi fai una previsione per il passaggio temporale successivo. Confronta la previsione con il valore noto. Il set di training viene quindi ampliato per includere il valore noto e il processo viene ripetuto.

> Nota: per rendere più efficiente l'addestramento, dovresti mantenere fissa la finestra del set di training, rimuovendo l'osservazione iniziale ogni volta che ne aggiungi una nuova al set.

Questo processo fornisce una stima più affidabile delle prestazioni pratiche del modello. Tuttavia, comporta il costo computazionale di creare molti modelli. È accettabile se i dati sono pochi o il modello è semplice, ma potrebbe essere un problema su larga scala.

La validazione walk-forward è il metodo di riferimento per valutare i modelli di serie temporali ed è consigliata per i tuoi progetti.

1. Per prima cosa, crea un punto dati di test per ogni passaggio HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | carico | carico+1 | carico+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Fai previsioni sui dati di test usando questo approccio a finestra mobile, in un ciclo lungo quanto il set di dati di test:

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

    Puoi osservare l'addestramento in corso:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Confronta le previsioni con il carico effettivo:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Output
    |     |            | timestamp | h   | previsione | effettivo   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Verifica l'accuratezza del modello

Verifica l'accuratezza del tuo modello calcolando l'errore percentuale assoluto medio (MAPE) su tutte le previsioni.

> **🧮 Mostrami i calcoli**
>
> ![MAPE](../../../../translated_images/it/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) viene usato per mostrare l'accuratezza delle previsioni come rapporto definito dalla formula sopra. La differenza tra il valore effettivo<sub>t</sub> e quello previsto<sub>t</sub> viene divisa per il valore effettivo<sub>t</sub>. «Il valore assoluto di questo calcolo viene sommato per ogni punto temporale previsto e diviso per il numero di punti adattati n.» [wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Esprimi l'equazione nel codice:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Calcola il MAPE per un singolo passaggio:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE della previsione a un passaggio:  0.5570581332313952 %

1. Stampa il MAPE della previsione a più passaggi:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Più il numero è basso, meglio è: considera che una previsione con un MAPE pari a 10 presenta un errore del 10%.

1. Ma, come sempre, è più facile valutare visivamente questo tipo di misura dell'accuratezza: tracciamola quindi in un grafico:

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

    ![un modello di serie temporali](../../../../translated_images/it/accuracy.2c47fe1bf15f44b3.webp)

🏆 Un grafico davvero molto bello, che mostra un modello accurato. Ben fatto!

---

## 🚀Sfida

Approfondisci i modi per verificare l'accuratezza di un modello di serie temporali. In questa lezione abbiamo parlato del MAPE, ma esistono altri metodi che potresti usare? Cercali e annotali. Puoi trovare un documento utile [qui](https://otexts.com/fpp2/accuracy.html)

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Ripasso e studio autonomo

In questa lezione abbiamo trattato solo le basi delle previsioni delle serie temporali con ARIMA. Dedica un po' di tempo ad approfondire l'argomento esplorando [questo repository](https://microsoft.github.io/forecasting/) e i suoi vari tipi di modello per scoprire altri modi di creare modelli per serie temporali.

## Compito

[Un nuovo modello ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->