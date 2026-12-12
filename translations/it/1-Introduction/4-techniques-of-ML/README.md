# Tecniche di machine learning

Il processo di creazione, utilizzo e manutenzione dei modelli di machine learning e dei dati che usano è molto diverso da molti altri flussi di lavoro di sviluppo. In questa lezione faremo chiarezza sul processo e delineeremo le principali tecniche che devi conoscere. Potrai:

- Comprendere a grandi linee i processi alla base del machine learning.
- Esplorare concetti di base come «modelli», «previsioni» e «dati di addestramento».

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![ML per principianti - Tecniche di machine learning](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Fai clic sull'immagine qui sopra per guardare un breve video che illustra questa lezione.

## Introduzione

A grandi linee, il processo di creazione di modelli di machine learning (ML) è composto da una serie di passaggi:

1. **Decidere quale domanda porsi**. La maggior parte dei processi di ML inizia con una domanda a cui non è possibile rispondere con un semplice programma condizionale o un motore basato su regole. Spesso si tratta di domande che riguardano previsioni basate su una raccolta di dati.
2. **Raccogliere e preparare i dati**. Per poter rispondere alla tua domanda, hai bisogno di dati. La qualità e, talvolta, la quantità dei dati determineranno quanto bene potrai rispondere alla domanda iniziale. Visualizzare i dati è un aspetto importante di questa fase, che include anche la suddivisione dei dati in un gruppo di addestramento e uno di test per creare un modello.
3. **Scegliere un metodo di addestramento**. A seconda della domanda e della natura dei dati, devi scegliere come addestrare un modello affinché rispecchi al meglio i dati e produca previsioni accurate. Questa è la parte del processo di ML che richiede competenze specifiche e spesso una notevole quantità di sperimentazione.
4. **Addestrare il modello**. Usando i dati di addestramento, impiegherai diversi algoritmi per addestrare un modello a riconoscere schemi nei dati. Il modello potrebbe utilizzare pesi interni regolabili, in modo da assegnare maggiore importanza ad alcune parti dei dati rispetto ad altre e creare così un modello migliore.
5. **Valutare il modello**. Usi dati che non ha mai visto prima (i tuoi dati di test) della raccolta effettuata per verificare le prestazioni del modello.
6. **Regolazione dei parametri**. In base alle prestazioni del modello, puoi ripetere il processo usando parametri o variabili diversi che controllano il comportamento degli algoritmi usati per addestrare il modello.
7. **Fare previsioni**. Usa nuovi input per verificare l'accuratezza del modello.

## Quale domanda porsi

I computer sono particolarmente abili nell'individuare schemi nascosti nei dati. Questa capacità è molto utile per i ricercatori che si pongono domande su un determinato ambito a cui non è facile rispondere creando un motore di regole condizionali. Per esempio, di fronte a un compito attuariale, un data scientist potrebbe essere in grado di elaborare regole ad hoc sulla mortalità dei fumatori rispetto ai non fumatori.

Tuttavia, quando nell'equazione vengono introdotte molte altre variabili, un modello di ML potrebbe rivelarsi più efficace nel prevedere i tassi di mortalità futuri sulla base della storia sanitaria passata. Un esempio più allegro potrebbe essere fare previsioni meteorologiche per il mese di aprile in un determinato luogo usando dati che includono latitudine, longitudine, cambiamento climatico, vicinanza all'oceano, schemi della corrente a getto e altro ancora.

✅ Questa [presentazione](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) sui modelli meteorologici offre una prospettiva storica sull'uso del ML nell'analisi meteorologica.  

## Attività preliminari

Prima di iniziare a creare il modello, devi completare alcune attività. Per verificare la tua domanda e formulare un'ipotesi basata sulle previsioni di un modello, devi individuare e configurare diversi elementi.

### Dati

Per poter rispondere alla tua domanda con un certo grado di sicurezza, hai bisogno di una quantità adeguata di dati del tipo giusto. A questo punto devi fare due cose:

- **Raccogliere i dati**. Tenendo a mente la lezione precedente sull'equità nell'analisi dei dati, raccogli i dati con attenzione. Considera le fonti da cui provengono, gli eventuali pregiudizi intrinseci e documentane l'origine.
- **Preparare i dati**. La preparazione dei dati prevede diversi passaggi. Potresti dover accorpare i dati e normalizzarli se provengono da fonti diverse. Puoi migliorarne la qualità e la quantità con vari metodi, per esempio convertendo le stringhe in numeri (come facciamo in [Clustering](../../5-Clustering/1-Visualize/README.md)). Potresti anche generare nuovi dati a partire da quelli originali (come facciamo in [Classificazione](../../4-Classification/1-Introduction/README.md)). Puoi pulire e modificare i dati (come faremo prima della lezione [App Web](../../3-Web-App/README.md) lezione). Infine, a seconda delle tecniche di addestramento, potrebbe essere necessario randomizzarli e mescolarli.

✅ Dopo aver raccolto ed elaborato i dati, prenditi un momento per verificare se la loro struttura ti consentirà di affrontare la domanda che ti sei posto. È possibile che i dati non siano adatti al compito specifico, come scopriremo nelle nostre lezioni di [Clustering](../../5-Clustering/1-Visualize/README.md) !!

### Caratteristiche e obiettivo

Una [caratteristica](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) è una proprietà misurabile dei dati. In molti set di dati è rappresentata da un'intestazione di colonna, come «data», «dimensione» o «colore». La variabile caratteristica, solitamente rappresentata come `X` nel codice, è la variabile di input usata per addestrare un modello.

Un obiettivo è ciò che stai cercando di prevedere. La variabile obiettivo, solitamente rappresentata come `y` nel codice, è la risposta alla domanda che vuoi porre ai tuoi dati: a dicembre, quale **colore** avranno le zucche più economiche? A San Francisco, quali quartieri avranno i migliori **prezzi immobiliari**? A volte l'obiettivo viene anche chiamato attributo etichetta.

### Selezionare la variabile caratteristica

🎓 **Selezione ed estrazione delle caratteristiche** Come si fa a sapere quale variabile scegliere quando si crea un modello? Probabilmente dovrai seguire un processo di selezione o estrazione delle caratteristiche per scegliere le variabili giuste e ottenere un modello dalle prestazioni migliori. Tuttavia, non sono la stessa cosa: «L'estrazione delle caratteristiche crea nuove caratteristiche a partire da funzioni delle caratteristiche originali, mentre la selezione delle caratteristiche restituisce un sottoinsieme delle caratteristiche». ([fonte](https://wikipedia.org/wiki/Feature_selection))

### Visualizzare i dati

Un aspetto importante del kit di strumenti di un data scientist è la possibilità di visualizzare i dati con diverse librerie eccellenti, come Seaborn o MatPlotLib. Rappresentare i dati visivamente può aiutarti a individuare correlazioni nascoste di cui potrai servirti. Le visualizzazioni possono anche aiutarti a rilevare pregiudizi o dati sbilanciati (come scopriremo in [Classificazione](../../4-Classification/2-Classifiers-1/README.md)).

### Suddividere il set di dati

Prima dell'addestramento, devi suddividere il set di dati in due o più parti di dimensioni diverse, che rappresentino comunque bene i dati.

- **Addestramento**. Questa parte del set di dati viene adattata al modello per addestrarlo. Costituisce la maggior parte del set di dati originale.
- **Test**. Un set di dati di test è un gruppo indipendente di dati, spesso raccolti dai dati originali, che usi per verificare le prestazioni del modello creato.
- **Validazione**. Un set di validazione è un gruppo più piccolo e indipendente di esempi, usato per regolare gli iperparametri o l'architettura del modello e migliorarne le prestazioni. A seconda delle dimensioni dei dati e della domanda che ti poni, potresti non aver bisogno di creare questo terzo set (come osserviamo in [Previsioni di serie temporali](../../7-TimeSeries/1-Introduction/README.md)).

## Creare un modello

Usando i dati di addestramento, il tuo obiettivo è creare un modello, ovvero una rappresentazione statistica dei dati, tramite diversi algoritmi per **addestrarlo** . L'addestramento espone il modello ai dati e gli permette di formulare ipotesi sugli schemi che rileva, convalidandole e accettandole o rifiutandole.

### Decidere il metodo di addestramento

A seconda della domanda e della natura dei dati, sceglierai un metodo per addestrare il modello. Esaminando [la documentazione di Scikit-learn](https://scikit-learn.org/stable/user_guide.html) - che usiamo in questo corso - potrai esplorare molti modi per addestrare un modello. In base alla tua esperienza, potresti dover provare diversi metodi per creare il modello migliore. Probabilmente seguirai un processo in cui i data scientist valutano le prestazioni di un modello fornendogli dati che non ha mai visto, verificandone l'accuratezza, i pregiudizi e altri problemi che ne compromettono la qualità, e scegliendo il metodo di addestramento più adatto al compito.

### Addestrare un modello

Con i dati di addestramento a disposizione, puoi «adattarli» per creare un modello. Noterai che in molte librerie di ML trovi il codice «model.fit»: è in questo momento che fornisci la variabile caratteristica come array di valori (solitamente «X») e una variabile obiettivo (solitamente «y»).

### Valutare il modello

Una volta completato il processo di addestramento (potrebbero essere necessarie molte iterazioni, o «epoche», per addestrare un modello di grandi dimensioni), potrai valutare la qualità del modello usando i dati di test per misurarne le prestazioni. Questi dati sono un sottoinsieme dei dati originali che il modello non ha analizzato in precedenza. Puoi stampare una tabella di metriche relative alla qualità del modello.

🎓 **Adattamento del modello**

Nel contesto del machine learning, l'adattamento del modello indica l'accuratezza della funzione sottostante del modello quando cerca di analizzare dati che non gli sono familiari.

🎓 **L'adattamento insufficiente** e **l'adattamento eccessivo** sono problemi comuni che riducono la qualità del modello: il modello non si adatta abbastanza bene oppure si adatta fin troppo bene. Di conseguenza, le previsioni risultano troppo o troppo poco allineate ai dati di addestramento. Un modello sovradattato prevede i dati di addestramento fin troppo bene, perché ha imparato fin troppo bene i dettagli e il rumore dei dati. Un modello sottoadattato non è accurato, perché non riesce ad analizzare correttamente né i dati di addestramento né quelli che non ha ancora «visto».

![modello sovradattato](../../../../translated_images/it/overfitting.1c132d92bfd93cb6.webp)
> Infografica di [Jen Looper](https://twitter.com/jenlooper)

## Regolazione dei parametri

Una volta completato l'addestramento iniziale, osserva la qualità del modello e valuta se migliorarla modificando gli «iperparametri». Scopri di più sul processo [nella documentazione](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Previsione

È il momento in cui puoi usare dati completamente nuovi per verificare l'accuratezza del modello. In un contesto di ML «applicato», in cui crei risorse web per usare il modello in produzione, questo processo potrebbe prevedere la raccolta degli input dell'utente (per esempio, la pressione di un pulsante) per impostare una variabile e inviarla al modello per l'inferenza o la valutazione.

In queste lezioni scoprirai come usare questi passaggi per preparare, creare, testare, valutare e fare previsioni: tutte attività tipiche di un data scientist e molto altro, mentre prosegui il tuo percorso per diventare un ingegnere ML «full stack».

---

## 🚀 Sfida

Disegna un diagramma di flusso che rappresenti i passaggi seguiti da chi lavora con il ML. A che punto del processo ti trovi? Dove pensi che incontrerai delle difficoltà? Che cosa ti sembra facile?

## [Quiz post-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Ripasso e studio autonomo

Cerca online interviste a data scientist che parlano del loro lavoro quotidiano. Eccone [una](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Compito

[Intervista un data scientist](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->