# Introduzione alla previsione delle serie temporali

![Riepilogo delle serie temporali in uno sketchnote](../../../../translated_images/it/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnote di [Tomomi Imura](https://www.twitter.com/girlie_mac)

In questa lezione e nella successiva imparerai qualcosa sulla previsione delle serie temporali, un aspetto interessante e prezioso del bagaglio di competenze di uno scienziato del machine learning, ma meno noto di altri argomenti. La previsione delle serie temporali è una sorta di «sfera di cristallo»: in base all’andamento passato di una variabile, come il prezzo, puoi prevederne il potenziale valore futuro.

[![Introduzione alla previsione delle serie temporali](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Fai clic sull’immagine qui sopra per guardare un video sulla previsione delle serie temporali

## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/41)

È un campo utile e interessante, di grande valore per le aziende, date le sue applicazioni dirette ai problemi di determinazione dei prezzi, gestione delle scorte e catena di approvvigionamento. Sebbene si inizino a usare tecniche di deep learning per ottenere maggiori informazioni e prevedere meglio l’andamento futuro, la previsione delle serie temporali resta un campo fortemente influenzato dalle tecniche classiche di machine learning.

> Il prezioso programma di studi sulle serie temporali della Penn State è disponibile [qui](https://online.stat.psu.edu/stat510/Lesson01)

## Introduzione

Immagina di gestire una serie di parchimetri intelligenti che forniscono dati sulla frequenza e sulla durata del loro utilizzo nel tempo.

> E se potessi prevederne il valore futuro in base all’andamento passato del parchimetro e alle leggi della domanda e dell’offerta?

Prevedere con precisione quando intervenire per raggiungere il tuo obiettivo è una sfida che si può affrontare con la previsione delle serie temporali. Far pagare di più nei momenti di maggiore affluenza, quando le persone cercano un parcheggio, non le renderebbe felici, ma sarebbe un modo sicuro per generare entrate da destinare alla pulizia delle strade!

Esploriamo alcuni tipi di algoritmi per le serie temporali e iniziamo un notebook per ripulire e preparare alcuni dati. I dati che analizzerai provengono dalla competizione di previsione GEFCom2014. Comprendono 3 anni di valori orari del carico elettrico e della temperatura, dal 2012 al 2014. In base ai modelli storici del carico elettrico e della temperatura, puoi prevedere i valori futuri del carico elettrico.

In questa lezione rappresenterai graficamente il carico storico, invece di fare una previsione. Per una semplice previsione a un’ora di distanza, potresti usare il carico di quest’ora come previsione per l’ora successiva. Questo fornisce un **riferimento**: una previsione semplice con cui confrontare un modello.

## Alcune definizioni

Quando incontri il termine «serie temporale», devi comprenderne l’uso in diversi contesti.

🎓 **Serie temporale**

In matematica, «una serie temporale è una successione di punti dati indicizzati (o elencati o rappresentati graficamente) in ordine cronologico. Più comunemente, una serie temporale è una sequenza rilevata in istanti successivi e a intervalli regolari». Un esempio di serie temporale è il valore di chiusura giornaliero del [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). L’uso di grafici di serie temporali e di modelli statistici è frequente nell’elaborazione dei segnali, nelle previsioni meteorologiche, nella previsione dei terremoti e in altri campi in cui gli eventi si verificano e i punti dati possono essere rappresentati nel tempo.

🎓 **Analisi delle serie temporali**

L’analisi delle serie temporali è l’analisi dei dati di serie temporali menzionati sopra. I dati di serie temporali possono assumere forme diverse, tra cui le «serie temporali interrotte», che individuano i modelli nell’evoluzione di una serie prima e dopo un evento che la interrompe. Il tipo di analisi necessario dipende dalla natura dei dati. I dati di serie temporali possono essere costituiti da sequenze di numeri o caratteri.

L’analisi da svolgere utilizza diversi metodi, tra cui quelli nel dominio della frequenza e nel dominio del tempo, lineari e non lineari, e altri ancora. [Scopri di più](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) sui molti modi per analizzare questo tipo di dati.

🎓 **Previsione delle serie temporali**

La previsione delle serie temporali consiste nell’utilizzare un modello per prevedere valori futuri in base ai modelli mostrati dai dati raccolti in precedenza. Sebbene sia possibile usare modelli di regressione per esplorare i dati di serie temporali, utilizzando gli indici temporali come variabili x in un grafico, è preferibile analizzare tali dati con tipi di modelli specifici.

I dati di serie temporali sono un elenco di osservazioni ordinate, a differenza dei dati che si possono analizzare con la regressione lineare. Il metodo più comune è ARIMA, acronimo di «Autoregressive Integrated Moving Average» (media mobile integrata autoregressiva).

[I modelli ARIMA](https://online.stat.psu.edu/stat510/Lesson01) «mettono in relazione il valore presente di una serie con i valori passati e gli errori di previsione passati». Sono particolarmente adatti all’analisi dei dati nel dominio del tempo, in cui i dati sono ordinati cronologicamente.

> Esistono diversi tipi di modelli ARIMA, che puoi approfondire [qui](https://people.duke.edu/~rnau/411arim.htm) e che tratterai nella prossima lezione.

Nella prossima lezione costruirai un modello ARIMA usando [serie temporali univariate](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), che si concentra su una variabile il cui valore cambia nel tempo. Un esempio di questo tipo di dati è [questo set di dati](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) che registra la concentrazione mensile di C02 presso l’osservatorio di Mauna Loa:

|  CO2   | YearMonth | Year  | Month |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ Individua la variabile che cambia nel tempo in questo set di dati

## Caratteristiche dei dati di serie temporali da considerare

Quando esamini i dati di serie temporali, potresti notare che presentano [alcune caratteristiche](https://online.stat.psu.edu/stat510/Lesson01) di cui devi tenere conto e che devi mitigare per comprenderne meglio i modelli. Se consideri i dati di serie temporali come un possibile «segnale» da analizzare, queste caratteristiche possono essere viste come «rumore». Spesso dovrai ridurre questo «rumore» compensando alcune di queste caratteristiche con tecniche statistiche.

Ecco alcuni concetti da conoscere per lavorare con le serie temporali:

🎓 **Tendenze**

Le tendenze sono definite come aumenti e diminuzioni misurabili nel tempo. [Leggi di più](https://machinelearningmastery.com/time-series-trends-in-python). Nel contesto delle serie temporali, si tratta di capire come individuare e, se necessario, rimuovere le tendenze dalla serie.

🎓 **[Stagionalità](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

La stagionalità è definita come una fluttuazione periodica, per esempio i picchi di attività durante le festività, che possono influire sulle vendite. [Dai un’occhiata](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) a come diversi tipi di grafici mostrano la stagionalità nei dati.

🎓 **Valori anomali**

I valori anomali si discostano notevolmente dalla normale variabilità dei dati.

🎓 **Ciclo di lungo periodo**

Indipendentemente dalla stagionalità, i dati possono mostrare un ciclo di lungo periodo, come una crisi economica che dura più di un anno.

🎓 **Varianza costante**

Nel tempo, alcuni dati mostrano fluttuazioni costanti, come il consumo di energia durante il giorno e la notte.

🎓 **Cambiamenti improvvisi**

I dati possono mostrare un cambiamento improvviso che potrebbe richiedere ulteriori analisi. Per esempio, la chiusura improvvisa delle attività commerciali a causa del COVID ha provocato cambiamenti nei dati.

✅ Ecco un [grafico di esempio di una serie temporale](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) che mostra la valuta di gioco spesa ogni giorno nell’arco di alcuni anni. Riesci a individuare in questi dati una delle caratteristiche elencate sopra?

![Spesa di valuta di gioco](../../../../translated_images/it/currency.e7429812bfc8c608.webp)

## Esercizio: iniziare a lavorare con i dati sul consumo di energia

Cerchiamo nei dati sui consumi energetici passati dei modelli che possano aiutarci a prevedere i consumi futuri.

> I dati di questo esempio provengono dalla competizione di previsione GEFCom2014. Comprendono 3 anni di valori orari del carico elettrico e della temperatura, dal 2012 al 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli e Rob J. Hyndman, «Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond», International Journal of Forecasting, vol.32, n.3, pp 896-913, luglio-settembre 2016.

1. Nella `working` cartella di questa lezione, apri il _notebook.ipynb_ file. Inizia aggiungendo le librerie che ti aiuteranno a caricare e visualizzare i dati

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Nota: stai usando i file inclusi nella `common` cartella, che configurano l’ambiente e gestiscono il download dei dati.

2. Poi esamina i dati come dataframe chiamando `load_data()` e `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Puoi vedere che ci sono due colonne, che rappresentano la data e il carico:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Ora rappresenta graficamente i dati chiamando `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![grafico dell’energia](../../../../translated_images/it/energy-plot.5fdac3f397a910bc.webp)

4. Ora rappresenta graficamente la prima settimana di luglio 2014, passandola come input a `energy` con il `[from date]: [to date]` modello:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![luglio](../../../../translated_images/it/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

Nella prossima lezione creerai un modello ARIMA per fare alcune previsioni.

---

## 🚀Sfida

Fai un elenco di tutti i settori e ambiti di ricerca che ti vengono in mente e che potrebbero trarre vantaggio dalla previsione delle serie temporali. Ti viene in mente un’applicazione di queste tecniche nell’arte? Nell’econometria? Nell’ecologia? Nel commercio al dettaglio? Nell’industria? Nella finanza? In quale altro ambito?

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Ripasso e studio individuale

Anche se non ne parleremo qui, a volte si usano reti neurali per potenziare i metodi classici di previsione delle serie temporali. Scopri di più [in questo articolo](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Compito

[Visualizza altre serie temporali](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->