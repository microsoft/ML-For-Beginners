# Crea un modello di regressione con Scikit-learn: prepara e visualizza i dati

![Infografica sulla visualizzazione dei dati](../../../../translated_images/it/data-visualization.54e56dded7c1a804.webp)

Infografica di [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Questa lezione è disponibile in R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Introduzione

Ora che hai a disposizione gli strumenti necessari per iniziare a creare modelli di machine learning con Scikit-learn, sei pronto a porre domande ai tuoi dati. Quando lavori con i dati e applichi soluzioni di ML, è molto importante saper porre le domande giuste per sfruttare al meglio il potenziale del tuo dataset.

In questa lezione imparerai a:

- Preparare i dati per la creazione di modelli.
- Usare Matplotlib per visualizzare i dati.
- Usare Seaborn per visualizzare i dati in modo più espressivo.

## Porre ai dati le domande giuste

La domanda a cui vuoi rispondere determinerà il tipo di algoritmi di ML che utilizzerai. Inoltre, la qualità della risposta che otterrai dipenderà in larga misura dalla natura dei tuoi dati.

Dai un'occhiata ai [dati](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) forniti per questa lezione. Puoi aprire questo file .csv in VS Code. Basta una rapida occhiata per notare celle vuote e una combinazione di stringhe e dati numerici. C'è anche una colonna insolita chiamata 'Package', in cui i dati includono valori come 'sacks', 'bins' e altri. In effetti, i dati sono un po' disordinati.

[![ML per principianti - Come analizzare e ripulire un dataset](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Fai clic sull'immagine qui sopra per guardare un breve video sulla preparazione dei dati per questa lezione.

In effetti, è piuttosto raro ricevere un dataset completamente pronto all'uso per creare un modello di ML. In questa lezione imparerai a preparare un dataset grezzo usando le librerie Python standard. Imparerai anche varie tecniche per visualizzare i dati.

## Caso di studio: «il mercato delle zucche»

In questa cartella troverai nella cartella principale un file .csv `data` chiamato [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) che contiene 1757 righe di dati sul mercato delle zucche, suddivisi in gruppi per città. Si tratta di dati grezzi estratti dai [Specialty Crops Terminal Markets Standard Reports](https://www.marketnews.usda.gov/mnp/fv-report-config-step1?type=termPrice) distribuiti dal Dipartimento dell'Agricoltura degli Stati Uniti.

### Preparazione dei dati

Questi dati sono di pubblico dominio. Possono essere scaricati in molti file separati, uno per città, dal sito web dell'USDA. Per evitare di avere troppi file separati, abbiamo unito i dati di tutte le città in un unico foglio di calcolo; quindi, abbiamo già _preparato_ un po' i dati. Ora esaminiamoli più da vicino.

### I dati sulle zucche: prime conclusioni

Cosa noti in questi dati? Hai già visto che contengono stringhe, numeri, celle vuote e valori insoliti che devi interpretare.

A quale domanda puoi rispondere con questi dati usando una tecnica di regressione? Per esempio: «Prevedere il prezzo di una zucca venduta in un determinato mese». Esaminando di nuovo i dati, noterai che devi apportare alcune modifiche per creare la struttura necessaria all'attività.
## Esercizio: analizzare i dati sulle zucche

Usiamo [Pandas](https://pandas.pydata.org/), (il cui nome sta per `Python Data Analysis`) uno strumento molto utile per strutturare i dati, analizzare questi dati sulle zucche e prepararli.

### Per prima cosa, controlla la presenza di date mancanti

Per prima cosa, dovrai controllare che non manchino delle date:

1. Converti le date nel formato mese (si tratta di date statunitensi, quindi il formato è `MM/DD/YYYY`).
2. Estrai il mese in una nuova colonna.

Apri il file _notebook.ipynb_ in Visual Studio Code e importa il foglio di calcolo in un nuovo dataframe Pandas.

1. Usa la funzione `head()` per visualizzare le prime cinque righe.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Quale funzione useresti per visualizzare le ultime cinque righe?

1. Controlla se nel dataframe attuale mancano dei dati:

    ```python
    pumpkins.isnull().sum()
    ```

    Ci sono dati mancanti, ma forse non saranno un problema per l'attività in questione.

1. Per rendere più facile lavorare con il dataframe, seleziona solo le colonne necessarie usando la funzione `loc` che estrae dal dataframe originale un gruppo di righe (passate come primo parametro) e di colonne (passate come secondo parametro). L'espressione `:` nel caso seguente significa «tutte le righe».

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Secondo: determina il prezzo medio delle zucche

Pensa a come determinare il prezzo medio di una zucca in un dato mese. Quali colonne sceglieresti per questa attività? Suggerimento: te ne serviranno 3.

Soluzione: calcola la media delle `Low Price` e delle `High Price` colonne per popolare la nuova colonna Price e converti la colonna Date in modo che mostri solo il mese. Per fortuna, come risulta dal controllo precedente, non mancano date né prezzi.

1. Per calcolare la media, aggiungi il codice seguente:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Se vuoi, puoi stampare tutti i dati che desideri controllare usando `print(month)`.

2. Ora copia i dati convertiti in un nuovo dataframe Pandas:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Stampando il dataframe otterrai un dataset pulito e ordinato su cui potrai creare il tuo nuovo modello di regressione.

### Ma aspetta! C'è qualcosa di strano

Se guardi la colonna `Package` , le zucche vengono vendute in molte configurazioni diverse. Alcune sono vendute in unità da '1 1/staio', altre da '1/2 stai', alcune per zucca, altre per libbra e altre ancora in grandi casse di larghezza variabile.

> Sembra davvero difficile pesare le zucche in modo uniforme

Esaminando i dati originali, è interessante notare che qualsiasi valore con `Unit of Sale` uguale a 'EACH' o 'PER BIN' ha anche il `Package` tipo espresso in pollici, per cassa o 'each'. Sembra davvero difficile pesare le zucche in modo uniforme; filtriamole quindi selezionando solo quelle che hanno la stringa 'bushel' nella colonna `Package` .

1. Aggiungi un filtro all'inizio del file, sotto l'importazione iniziale del file .csv:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Se ora stampi i dati, vedrai che ottieni soltanto circa 415 righe contenenti zucche vendute a staio.

### Ma aspetta! C'è ancora un'altra cosa da fare

Hai notato che la quantità per staio varia da una riga all'altra? Devi normalizzare i prezzi, in modo da mostrare il prezzo per staio; fai quindi qualche calcolo per standardizzarli.

1. Aggiungi queste righe dopo il blocco che crea il dataframe new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Secondo [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), il peso di uno staio dipende dal tipo di prodotto, perché si tratta di una misura di volume. «Uno staio di pomodori, per esempio, dovrebbe pesare 56 libbre... Le foglie e le verdure occupano più spazio e pesano meno, quindi uno staio di spinaci pesa solo 20 libbre». È tutto piuttosto complicato! Non preoccupiamoci di convertire gli staia in libbre e calcoliamo invece il prezzo per staio. Tutto questo studio degli staia di zucche dimostra però quanto sia importante comprendere la natura dei propri dati!

Ora puoi analizzare il prezzo per unità in base alla misura in staia. Se stampi di nuovo i dati, vedrai che sono stati standardizzati.

✅ Hai notato che le zucche vendute a mezzo staio sono molto costose? Riesci a capire perché? Suggerimento: le zucche piccole sono molto più costose di quelle grandi, probabilmente perché ce ne sono molte di più in uno staio, dato lo spazio inutilizzato da una grande zucca cava da torta.

## Strategie di visualizzazione

Parte del lavoro di un data scientist consiste nel mostrare la qualità e la natura dei dati con cui lavora. Per farlo, spesso crea visualizzazioni interessanti, come diagrammi, grafici e tabelle, che mostrano diversi aspetti dei dati. In questo modo può rappresentare visivamente relazioni e lacune che altrimenti sarebbero difficili da individuare.

[![ML per principianti - Come visualizzare i dati con Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Fai clic sull'immagine qui sopra per guardare un breve video sulla visualizzazione dei dati per questa lezione.

Le visualizzazioni possono anche aiutare a determinare la tecnica di machine learning più adatta ai dati. Per esempio, un diagramma a dispersione che sembra seguire una linea indica che i dati sono adatti a un esercizio di regressione lineare.

Una libreria di visualizzazione dei dati che funziona bene nei notebook Jupyter è [Matplotlib](https://matplotlib.org/) (che hai già visto nella lezione precedente).

> Approfondisci la visualizzazione dei dati con [questi tutorial](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Esercizio: sperimentare con Matplotlib

Prova a creare alcuni grafici di base per rappresentare il nuovo dataframe che hai appena creato. Cosa mostrerebbe un semplice grafico a linee?

1. Importa Matplotlib all'inizio del file, sotto l'importazione di Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Esegui di nuovo l'intero notebook per aggiornarlo.
1. In fondo al notebook, aggiungi una cella per rappresentare i dati con un box plot:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Un diagramma a dispersione che mostra la relazione tra prezzo e mese](../../../../translated_images/it/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Rendilo utile

Per visualizzare dati utili nei grafici, di solito è necessario raggruppare i dati in qualche modo. Proviamo a creare un grafico in cui l'asse y mostra i mesi e i dati illustrano la distribuzione.

1. Aggiungi una cella per creare un grafico a barre raggruppato:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Un grafico a barre che mostra la relazione tra prezzo e mese](../../../../translated_images/it/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Esercizio: sperimentare con Seaborn

Matplotlib è potente, ma per creare un grafico rifinito può servire molto codice. [Seaborn](https://seaborn.pydata.org/) è una libreria basata _su_ Matplotlib e pensata per la visualizzazione statistica dei dati. Funziona direttamente con i dataframe Pandas, applica stili predefiniti accattivanti e consente di creare grafici informativi con molto meno codice. Poiché Seaborn restituisce oggetti Matplotlib, puoi comunque usare tutto ciò che già sai su Matplotlib per perfezionare il risultato.

> Se Seaborn non è già installato, installalo con `pip install seaborn`.

1. Importa Seaborn all'inizio del notebook, sotto le altre importazioni. Per convenzione, lo si importa come `sns`:

    ```python
    import seaborn as sns
    ```

### Diagrammi a dispersione per mostrare le relazioni

Una parte importante dell'esplorazione dei dati prima di creare un modello consiste nel cercare _relazioni_ tra le variabili. Un [diagramma a dispersione](https://en.wikipedia.org/wiki/Scatter_plot) è uno degli strumenti migliori per farlo: se i punti sembrano seguire una linea, le due variabili potrebbero essere correlate, il che è un buon segno che un modello di regressione lineare potrebbe funzionare.

1. Ricrea il diagramma a dispersione del prezzo in funzione del mese creato in precedenza, questa volta usando il [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (grafico relazionale)di Seaborn, che opera direttamente sulle colonne del dataframe:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Un diagramma a dispersione di Seaborn che mostra la relazione tra prezzo e mese](../../../../translated_images/it/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Puoi passare a un grafico a linee passando `kind="line"`. Seaborn disegna anche una banda ombreggiata che mostra l'intervallo di confidenza attorno alla linea:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Un grafico a linee di Seaborn che mostra la relazione tra prezzo e mese](../../../../translated_images/it/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Grafici a barre per mostrare le distribuzioni

In precedenza hai raggruppato manualmente i dati per creare un grafico a barre con Matplotlib. La funzione di Seaborn [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (grafico categorico) può occuparsi del raggruppamento e dell'aggregazione al posto tuo. Per impostazione predefinita `kind="bar"` mostra la media di ogni categoria insieme a una linea nera che indica l'intervallo di confidenza.

1. Crea un grafico a barre del prezzo medio per mese:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Un grafico a barre di Seaborn che mostra la distribuzione dei prezzi per mese](../../../../translated_images/it/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Mappe di calore per mostrare le correlazioni

I grafici a dispersione confrontano due variabili alla volta. Quando hai diverse colonne numeriche, una [mappa di calore](https://en.wikipedia.org/wiki/Heat_map) ti permette di visualizzare la forza della relazione tra _ogni_ coppia di colonne contemporaneamente. È un modo comune per individuare le caratteristiche più correlate prima di scegliere quali fornire a un modello (e lo stesso tipo di grafico viene usato in seguito per visualizzare le matrici di confusione nella classificazione).

1. Crea una matrice di correlazione con Pandas, quindi disegnala con [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). L'opzione `annot=True` visualizza i valori di correlazione in ogni cella:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Una mappa di calore di Seaborn che mostra le correlazioni tra le colonne numeriche](../../../../translated_images/it/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib o Seaborn?

Vale la pena conoscere entrambe le librerie:

- **Matplotlib** ti offre un controllo dettagliato su ogni elemento di un grafico ed è la base su cui si fonda quasi ogni altra libreria di grafici per Python.
- **Seaborn** offre funzioni di livello superiore e impostazioni predefinite accattivanti per i grafici statistici, opera direttamente sui DataFrame ed è spesso più rapido per l'analisi esplorativa dei dati.

Un flusso di lavoro comune consiste nell'usare Seaborn per esplorare rapidamente i dati, per poi passare a Matplotlib quando è necessario personalizzare i dettagli.

---

## 🚀Sfida

Esplora i diversi tipi di visualizzazione offerti da Matplotlib e Seaborn. Quali sono i più adatti ai problemi di regressione?

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Ripasso e studio autonomo

Esamina i numerosi modi per visualizzare i dati. Fai un elenco delle diverse librerie disponibili e annota quali sono più adatte ai vari tipi di attività, ad esempio visualizzazioni 2D rispetto a visualizzazioni 3D. Che cosa scopri?

## Compito

[Esplorare la visualizzazione](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->