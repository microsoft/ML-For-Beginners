# Tecniche di apprendimento automatico

Il processo di creazione, utilizzo e manutenzione dei modelli di apprendimento automatico e dei dati che utilizzano è molto diverso da molti altri flussi di lavoro di sviluppo. In questa lezione faremo chiarezza sul processo e illustreremo le principali tecniche che devi conoscere. Imparerai a:

- Comprendere a grandi linee i processi alla base dell'apprendimento automatico.
- Esplorare concetti di base come «modelli», «previsioni» e «dati di addestramento».

## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Apprendimento automatico per principianti - Tecniche di apprendimento automatico](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Fai clic sull'immagine qui sopra per guardare un breve video che illustra questa lezione.

## Introduzione

A livello generale, l'attività di creazione di processi di apprendimento automatico (ML) si compone di una serie di passaggi:

1. **Decidere quale domanda porsi**. La maggior parte dei processi di ML inizia ponendo una domanda a cui non è possibile rispondere con un semplice programma condizionale o un motore basato su regole. Spesso queste domande riguardano previsioni basate su una raccolta di dati.
2. **Raccogliere e preparare i dati**. Per poter rispondere alla tua domanda, hai bisogno di dati. La qualità e, talvolta, la quantità dei dati determineranno quanto bene saprai rispondere alla domanda iniziale. Visualizzare i dati è un aspetto importante di questa fase, che include anche la suddivisione dei dati in un gruppo di addestramento e uno di test per creare un modello.
3. **Scegliere un metodo di addestramento**. In base alla tua domanda e alla natura dei dati, devi scegliere come addestrare un modello affinché rappresenti al meglio i tuoi dati e produca previsioni accurate. Questa è la parte del processo di ML che richiede competenze specifiche e spesso una considerevole quantità di sperimentazione.
4. **Addestrare il modello**. Con i dati di addestramento, userai vari algoritmi per addestrare un modello a riconoscere schemi nei dati. Il modello potrebbe sfruttare pesi interni regolabili per dare maggiore importanza ad alcune parti dei dati rispetto ad altre e creare così un modello migliore.
5. **Valutare il modello**. Utilizza dati mai visti prima (i dati di test) del tuo insieme di dati raccolti per verificare le prestazioni del modello.
6. **Regolare i parametri**. In base alle prestazioni del modello, puoi ripetere il processo utilizzando parametri o variabili diversi che controllano il comportamento degli algoritmi usati per addestrare il modello.
7. **Fare previsioni**. Utilizza nuovi input per verificare l'accuratezza del modello.

## Quale domanda porsi

I computer sono particolarmente abili nello scoprire schemi nascosti nei dati. Questa capacità è molto utile ai ricercatori che si pongono domande su un determinato ambito a cui non è facile rispondere creando un motore di regole condizionali. Per esempio, nel caso di un'attività attuariale, un data scientist potrebbe riuscire a formulare regole manuali sulla mortalità dei fumatori rispetto a quella dei non fumatori.

Tuttavia, quando entrano in gioco molte altre variabili, un modello di ML potrebbe rivelarsi più efficace nel prevedere i tassi di mortalità futuri in base ai dati sanitari passati. Un esempio più allegro potrebbe essere prevedere il tempo per il mese di aprile in una determinata località usando dati che includono latitudine, longitudine, cambiamento climatico, vicinanza all'oceano, andamenti della corrente a getto e altro ancora.

✅ Questa [presentazione](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) sui modelli meteorologici offre una prospettiva storica sull'uso del ML nell'analisi meteorologica.  

## Attività preliminari

Prima di iniziare a creare il modello, devi completare diverse attività. Per verificare la tua domanda e formulare un'ipotesi basata sulle previsioni di un modello, devi identificare e configurare diversi elementi.

### Dati

Per poter rispondere alla tua domanda con un certo grado di sicurezza, hai bisogno di una quantità adeguata di dati del tipo giusto. A questo punto devi fare due cose:

- **Raccogliere i dati**. Tenendo presente la lezione precedente sull'equità nell'analisi dei dati, raccogli i dati con attenzione. Tieni conto delle fonti, degli eventuali pregiudizi insiti in questi dati e documentane l'origine.
- **Preparare i dati**. La preparazione dei dati comprende diversi passaggi. Potresti dover riunire i dati e normalizzarli se provengono da fonti diverse. Puoi migliorarne la qualità e la quantità con vari metodi, ad esempio convertendo stringhe in numeri (come facciamo in [Clustering](../../5-Clustering/1-Visualize/README.md)). Potresti anche generare nuovi dati a partire da quelli originali (come facciamo in [Classificazione](../../4-Classification/1-Introduction/README.md)). Puoi ripulire e modificare i dati (come faremo prima della lezione su [Web App](../../3-Web-App/README.md) web). Infine, a seconda delle tecniche di addestramento, potresti anche doverli rendere casuali e rimescolarli.

✅ Dopo aver raccolto ed elaborato i dati, prenditi un momento per verificare se la loro struttura ti consentirà di affrontare la domanda che ti sei posto. È possibile che i dati non siano adatti al compito assegnato, come scopriamo nelle nostre lezioni di [Clustering](../../5-Clustering/1-Visualize/README.md) !!

### Caratteristiche e variabile obiettivo

Una [caratteristica](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) è una proprietà misurabile dei tuoi dati. In molti insiemi di dati è indicata come intestazione di colonna, ad esempio «data», «dimensione» o «colore». La variabile caratteristica, solitamente rappresentata come `X` nel codice, corrisponde alla variabile di input che verrà usata per addestrare un modello.

La variabile obiettivo è ciò che cerchi di prevedere. La variabile obiettivo, solitamente rappresentata come `y` nel codice, rappresenta la risposta alla domanda che vuoi porre ai tuoi dati: a dicembre, quali **zucche** saranno le più economiche? A San Francisco, in quali quartieri gli immobili avranno il miglior **prezzo**? A volte la variabile obiettivo è detta anche attributo etichetta.

### Selezionare la variabile caratteristica

🎓 **Selezione ed estrazione delle caratteristiche** Come si fa a sapere quale variabile scegliere quando si crea un modello? Probabilmente dovrai ricorrere alla selezione o all'estrazione delle caratteristiche per scegliere le variabili giuste e ottenere il modello con le prestazioni migliori. Tuttavia, non sono la stessa cosa: «L'estrazione delle caratteristiche crea nuove caratteristiche a partire da funzioni delle caratteristiche originali, mentre la selezione delle caratteristiche restituisce un sottoinsieme delle caratteristiche». ([fonte](https://wikipedia.org/wiki/Feature_selection))

### Visualizzare i dati

Uno strumento importante nel repertorio di un data scientist è la possibilità di visualizzare i dati con diverse librerie eccellenti, come Seaborn o MatPlotLib. Rappresentare visivamente i dati potrebbe aiutarti a scoprire correlazioni nascoste di cui avvalerti. Le visualizzazioni potrebbero anche aiutarti a individuare pregiudizi o dati sbilanciati (come scopriamo in [Classificazione](../../4-Classification/2-Classifiers-1/README.md)).

### Suddividere il tuo insieme di dati

Prima dell'addestramento, devi suddividere il tuo insieme di dati in due o più parti di dimensioni diverse che rappresentino comunque bene i dati.

- **Addestramento**. Questa parte dell'insieme di dati viene adattata al modello per addestrarlo. Questo insieme costituisce la maggior parte dell'insieme di dati originale.
- **Test**. Un insieme di dati di test è un gruppo indipendente di dati, spesso raccolti dai dati originali, che usi per verificare le prestazioni del modello creato.
- **Convalida**. Un insieme di convalida è un gruppo più piccolo e indipendente di esempi che usi per regolare gli iperparametri o l'architettura del modello e migliorarne le prestazioni. A seconda delle dimensioni dei dati e della domanda che ti poni, potresti non aver bisogno di creare questo terzo insieme (come osserviamo in [Previsione di serie temporali](../../7-TimeSeries/1-Introduction/README.md)).

## Creare un modello

Usando i dati di addestramento, il tuo obiettivo è creare un modello, ovvero una rappresentazione statistica dei dati, utilizzando vari algoritmi per **addestrarlo** . L'addestramento espone il modello ai dati e gli permette di formulare ipotesi sugli schemi che individua, convalida e accetta o rifiuta.

### Scegliere un metodo di addestramento

In base alla tua domanda e alla natura dei dati, sceglierai un metodo per addestrare il modello. Esaminando passo passo la [documentazione di Scikit-learn](https://scikit-learn.org/stable/user_guide.html) - che usiamo in questo corso - potrai scoprire molti modi per addestrare un modello. In base alla tua esperienza, potresti dover provare diversi metodi per creare il modello migliore. Probabilmente dovrai seguire un processo in cui i data scientist valutano le prestazioni di un modello fornendogli dati mai visti, verificando l'accuratezza, i pregiudizi e altri problemi che ne compromettono la qualità, e selezionando il metodo di addestramento più adatto al compito.

### Addestrare un modello

Con i dati di addestramento a disposizione, puoi «adattarli» per creare un modello. Noterai che in molte librerie di ML si trova il codice «model.fit»: è in questa fase che si invia la variabile caratteristica come array di valori (di solito «X») e una variabile obiettivo (di solito «y»).

### Valutare il modello

Una volta completato il processo di addestramento (per addestrare un modello di grandi dimensioni potrebbero essere necessarie molte iterazioni, o «epoche»), potrai valutare la qualità del modello usando i dati di test per misurarne le prestazioni. Si tratta di un sottoinsieme dei dati originali che il modello non ha analizzato in precedenza. Puoi stampare una tabella di metriche sulla qualità del modello.

🎓 **Adattamento del modello**

Nel contesto dell'apprendimento automatico, l'adattamento del modello indica l'accuratezza della funzione sottostante del modello quando cerca di analizzare dati che non conosce.

🎓 **Underfitting** e **overfitting** sono problemi comuni che compromettono la qualità del modello, quando il modello si adatta ai dati in modo insufficiente o eccessivo. Di conseguenza, le previsioni del modello risultano troppo vicine o troppo lontane dai dati di addestramento. Un modello in overfitting prevede i dati di addestramento fin troppo bene perché ha appreso in modo eccessivo i dettagli e il rumore dei dati. Un modello in underfitting non è accurato, perché non riesce ad analizzare con precisione né i dati di addestramento né quelli che non ha ancora «visto».

![modello in overfitting](../../../../translated_images/it/overfitting.1c132d92bfd93cb6.webp)
> Infografica di [Jen Looper](https://twitter.com/jenlooper)

## Regolare i parametri

Una volta completato l'addestramento iniziale, osserva la qualità del modello e valuta se migliorarla modificando i suoi «iperparametri». Scopri di più sul processo [nella documentazione](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Previsione

È il momento in cui puoi usare dati completamente nuovi per verificare l'accuratezza del modello. In un contesto di ML «applicato», in cui crei risorse web per usare il modello in produzione, questo processo potrebbe comportare la raccolta di input dell'utente (ad esempio, la pressione di un pulsante) per impostare una variabile e inviarla al modello per inferenza o valutazione.

In queste lezioni scoprirai come usare questi passaggi per preparare, creare, testare, valutare e fare previsioni: tutte le attività di un data scientist e molto altro, mentre prosegui il tuo percorso per diventare un ingegnere ML «full stack».

---

## 🚀 Sfida

Disegna un diagramma di flusso che rappresenti i passaggi seguiti da chi lavora nell'apprendimento automatico. A che punto del processo ti trovi ora? Dove pensi che incontrerai delle difficoltà? Cosa ti sembra facile?

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Ripasso e studio autonomo

Cerca online interviste a data scientist che parlano del loro lavoro quotidiano. Eccone [una](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Compito

[Intervista a un data scientist](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->