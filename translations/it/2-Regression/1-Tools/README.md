# Inizia con Python e Scikit-learn per i modelli di regressione

![Riepilogo delle regressioni in uno sketchnote](../../../../translated_images/it/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote di [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Questa lezione è disponibile in R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Introduzione

In queste quattro lezioni scoprirai come creare modelli di regressione. Tra poco parleremo del loro scopo. Prima di iniziare, però, assicurati di avere gli strumenti giusti per cominciare!

In questa lezione imparerai a:

- Configurare il computer per le attività locali di machine learning.
- Lavorare con i notebook Jupyter.
- Usare Scikit-learn, inclusa l'installazione.
- Esplorare la regressione lineare con un esercizio pratico.

## Installazione e configurazione

[![ML per principianti - Configura gli strumenti necessari per creare modelli di Machine Learning](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Fai clic sull'immagine qui sopra per guardare un breve video che spiega come configurare il computer per il ML.

1. **Installa Python**. Assicurati che [Python](https://www.python.org/downloads/) sia installato sul tuo computer. Userai Python per molte attività di data science e machine learning. La maggior parte dei sistemi informatici include già un'installazione di Python. Sono disponibili anche utili [pacchetti di programmazione Python](https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott) che semplificano la configurazione per alcuni utenti.

   Alcuni utilizzi di Python, tuttavia, richiedono una versione del software, mentre altri ne richiedono una diversa. Per questo motivo, è utile lavorare in un [ambiente virtuale](https://docs.python.org/3/library/venv.html).

2. **Installa Visual Studio Code**. Assicurati di avere Visual Studio Code installato sul computer. Segui queste istruzioni per [installare Visual Studio Code](https://code.visualstudio.com/) con la configurazione di base. In questo corso userai Python in Visual Studio Code, quindi potrebbe esserti utile ripassare come [configurare Visual Studio Code](https://docs.microsoft.com/learn/modules/python-install-vscode?WT.mc_id=academic-77952-leestott) per lo sviluppo in Python.

   > Prendi confidenza con Python seguendo questa raccolta di [moduli didattici](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Configurare Python con Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Fai clic sull'immagine qui sopra per guardare un video sull'uso di Python in VS Code.

3. **Installa Scikit-learn**, seguendo [queste istruzioni](https://scikit-learn.org/stable/install.html). Poiché devi assicurarti di usare Python 3, ti consigliamo di utilizzare un ambiente virtuale. Nota: se installi questa libreria su un Mac M1, nella pagina collegata qui sopra trovi istruzioni specifiche.

1. **Installa Jupyter Notebook**. Dovrai [installare il pacchetto Jupyter](https://pypi.org/project/jupyter/).

## Il tuo ambiente di sviluppo per il ML

Userai i **notebook** per sviluppare il codice Python e creare modelli di machine learning. Questo tipo di file è uno strumento comune per i data scientist e si riconosce dal suffisso o dall'estensione `.ipynb`.

I notebook sono ambienti interattivi che consentono agli sviluppatori sia di scrivere codice, sia di aggiungere note e documentazione attorno al codice, una funzione molto utile per i progetti sperimentali o di ricerca.

[![ML per principianti - Configura i notebook Jupyter per iniziare a creare modelli di regressione](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Fai clic sull'immagine qui sopra per guardare un breve video che illustra questo esercizio.

### Esercizio - lavora con un notebook

In questa cartella troverai il file _notebook.ipynb_.

1. Apri _notebook.ipynb_ in Visual Studio Code.

   Si avvierà un server Jupyter con Python 3+ attivo. Nel notebook troverai aree che possono essere `run`, blocchi di codice. Puoi eseguire un blocco di codice selezionando l'icona a forma di pulsante di riproduzione.

1. Seleziona l' `md` icona e aggiungi un po' di Markdown, quindi inserisci il testo seguente **# Benvenuto nel tuo notebook**.

   Ora aggiungi del codice Python.

1. Digita **print('hello notebook')** nel blocco di codice.
1. Seleziona la freccia per eseguire il codice.

   Dovresti vedere l'istruzione stampata:

    ```output
    hello notebook
    ```

![VS Code con un notebook aperto](../../../../translated_images/it/notebook.4a3ee31f396b8832.webp)

Puoi intervallare il codice con commenti per documentare il notebook.

✅ Rifletti per un minuto su quanto sia diverso l'ambiente di lavoro di uno sviluppatore web da quello di un data scientist.

## Primi passi con Scikit-learn

Ora che Python è configurato nel tuo ambiente locale e hai preso confidenza con i notebook Jupyter, vediamo di acquisire la stessa familiarità con Scikit-learn (si pronuncia `sci` come in `science`). Scikit-learn offre un' [API completa](https://scikit-learn.org/stable/modules/classes.html#api-ref) per aiutarti a svolgere attività di ML.

Secondo il loro [sito web](https://scikit-learn.org/stable/getting_started.html), «Scikit-learn è una libreria open source di machine learning che supporta l'apprendimento supervisionato e non supervisionato. Offre inoltre diversi strumenti per l'adattamento dei modelli, la pre-elaborazione dei dati, la selezione e la valutazione dei modelli e molte altre utilità».

In questo corso userai Scikit-learn e altri strumenti per creare modelli di machine learning e svolgere quelle che chiamiamo attività di «machine learning tradizionale». Abbiamo deliberatamente tralasciato le reti neurali e il deep learning, argomenti trattati più approfonditamente nel nostro prossimo programma «AI for Beginners».

Scikit-learn semplifica la creazione e la valutazione dei modelli. Si concentra principalmente sull'uso di dati numerici e include diversi dataset già pronti, utili per l'apprendimento. Comprende anche modelli predefiniti che gli studenti possono provare. Esploriamo il processo di caricamento dei dati preconfezionati e l'uso di uno stimatore integrato per creare il tuo primo modello di ML con Scikit-learn, partendo da alcuni dati di base.

## Esercizio - il tuo primo notebook Scikit-learn

> Questo tutorial si ispira all' [esempio di regressione lineare](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) sul sito web di Scikit-learn.


[![ML per principianti - Il tuo primo progetto di regressione lineare in Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Fai clic sull'immagine qui sopra per guardare un breve video che illustra questo esercizio.

Nel file _notebook.ipynb_ associato a questa lezione, elimina tutte le celle facendo clic sull'icona del cestino.

In questa sezione lavorerai con un piccolo dataset sul diabete, incluso in Scikit-learn a scopo didattico. Immagina di voler sperimentare un trattamento per i pazienti diabetici. I modelli di Machine Learning potrebbero aiutarti a determinare quali pazienti risponderebbero meglio al trattamento, in base a una combinazione di variabili. Anche un modello di regressione molto semplice, se visualizzato, potrebbe evidenziare informazioni sulle variabili che ti aiuterebbero a organizzare le sperimentazioni cliniche teoriche.

✅ Esistono molti tipi di metodi di regressione e la scelta dipende dalla risposta che stai cercando. Se vuoi prevedere l'altezza probabile di una persona di una certa età, useresti la regressione lineare, poiché cerchi un **valore numerico**. Se vuoi scoprire se un tipo di cucina debba essere considerato vegano oppure no, cerchi un' **assegnazione a una categoria** e quindi useresti la regressione logistica. Approfondirai la regressione logistica più avanti. Rifletti su alcune domande che puoi porre ai dati e su quale di questi metodi sarebbe più adatto.

Cominciamo con questa attività.

### Importa le librerie

Per questa attività importeremo alcune librerie:

- **matplotlib**. È uno strumento utile per [creare grafici](https://matplotlib.org/) e lo useremo per creare un grafico a linee.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) è una libreria utile per gestire i dati numerici in Python.
- **sklearn**. Questa è la libreria [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Importa alcune librerie che ti aiuteranno nelle attività.

1. Aggiungi le importazioni digitando il codice seguente:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Qui sopra importi `matplotlib`, `numpy` e importi `datasets`, `linear_model` e `model_selection` da `sklearn`. `model_selection` si usa per suddividere i dati in insiemi di addestramento e di test.

### Il dataset sul diabete

Il dataset integrato [sul diabete](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) contiene 442 campioni di dati sul diabete e 10 variabili di caratteristiche, tra cui:

- age: età in anni
- bmi: indice di massa corporea
- bp: pressione sanguigna media
- s1 tc: cellule T (un tipo di globuli bianchi)

✅ Questo dataset include il concetto di «sesso» come variabile di caratteristica importante nella ricerca sul diabete. Molti dataset medici includono questo tipo di classificazione binaria. Rifletti su come classificazioni di questo tipo potrebbero escludere alcune fasce della popolazione dai trattamenti.

Ora carica i dati X e y.

> 🎓 Ricorda: si tratta di apprendimento supervisionato e serve un target denominato «y».

In una nuova cella di codice, carica il dataset sul diabete richiamando `load_diabetes()`. L'input `return_X_y=True` indica che `X` sarà una matrice di dati e `y` sarà il target di regressione.

1. Aggiungi alcuni comandi di stampa per mostrare la forma della matrice di dati e il suo primo elemento:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    La risposta che ottieni è una tupla. Quello che fai è assegnare i primi due valori della tupla a `X` e `y` rispettivamente. Scopri di più [sulle tuple](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Rifletti sul rapporto tra i dati e il target di regressione. La regressione lineare prevede le relazioni tra la caratteristica X e la variabile target y. Riesci a trovare il [target](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) del dataset sul diabete nella documentazione? Che cosa dimostra questo dataset, considerato quel target?

2. Poi seleziona una parte di questo dataset da rappresentare graficamente, scegliendo la terza colonna. Puoi farlo usando l' `:` operatore per selezionare tutte le righe e poi selezionare la terza colonna usando l'indice (2). Puoi anche rimodellare i dati in un array 2D, come richiesto per la rappresentazione grafica, usando `reshape(n_rows, n_columns)`. Se uno dei parametri è -1, la dimensione corrispondente viene calcolata automaticamente.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Puoi stampare i dati in qualsiasi momento per verificarne la forma.

3. Ora che hai i dati pronti da rappresentare graficamente, puoi verificare se una macchina è in grado di individuare una suddivisione logica tra i numeri di questo dataset. Per farlo, devi suddividere sia i dati (X) sia il target (y) in insiemi di test e di addestramento. Scikit-learn offre un modo semplice per farlo: puoi suddividere i dati di test in corrispondenza di un punto specifico.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Ora sei pronto per addestrare il modello! Carica il modello di regressione lineare e addestralo con gli insiemi di addestramento X e y usando `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` è una funzione che troverai in molte librerie di ML, come TensorFlow

5. Poi crea una previsione usando i dati di test e la funzione `predict()`. Questa servirà a tracciare la linea tra i gruppi di dati

    ```python
    y_pred = model.predict(X_test)
    ```

6. Ora è il momento di mostrare i dati in un grafico. Matplotlib è uno strumento molto utile a questo scopo. Crea un grafico a dispersione con tutti i dati X e y di test e usa la previsione per tracciare una linea nella posizione più appropriata, tra i gruppi di dati del modello.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![un grafico a dispersione con punti dati relativi al diabete](../../../../translated_images/it/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Rifletti su ciò che sta succedendo. Una linea retta attraversa molti piccoli punti dati, ma che cosa sta facendo esattamente? Riesci a capire come potresti usare questa linea per prevedere dove si collocherebbe un nuovo punto dati, mai visto prima, rispetto all'asse y del grafico? Prova a descrivere a parole l'utilità pratica di questo modello.

Congratulazioni, hai creato il tuo primo modello di regressione lineare, hai generato una previsione con esso e l'hai visualizzata in un grafico!

---
## 🚀Sfida

Rappresenta graficamente una variabile diversa di questo dataset. Suggerimento: modifica questa riga: `X = X[:,2]`. Considerando il target di questo dataset, che cosa puoi scoprire sull'evoluzione del diabete come malattia?
## [Quiz post-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Ripasso e studio autonomo

In questo tutorial hai lavorato con la regressione lineare semplice, anziché con la regressione lineare univariata o multipla. Leggi qualcosa sulle differenze tra questi metodi oppure dai un'occhiata a [questo video](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Leggi di più sul concetto di regressione e rifletti su quali tipi di domande possono trovare risposta con questa tecnica. Segui questo [tutorial](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) per approfondire la tua comprensione.

## Compito

[Un dataset diverso](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->