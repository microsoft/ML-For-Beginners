# Postscript: debug dei modelli di machine learning con i componenti del dashboard Responsible AI
 

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/)
 
## Introduzione

Il machine learning ha un impatto sulla nostra vita quotidiana. L’intelligenza artificiale si sta facendo strada in alcuni dei sistemi più importanti che riguardano noi come individui e la nostra società, dall’assistenza sanitaria alla finanza, all’istruzione e all’occupazione. Per esempio, sistemi e modelli sono coinvolti nelle decisioni quotidiane, come le diagnosi mediche o il rilevamento delle frodi. Di conseguenza, i progressi dell’intelligenza artificiale e la sua adozione accelerata si accompagnano a aspettative sociali in evoluzione e a una regolamentazione sempre più ampia. Vediamo costantemente casi in cui i sistemi di intelligenza artificiale continuano a non soddisfare le aspettative: fanno emergere nuove sfide e i governi iniziano a regolamentare le soluzioni di intelligenza artificiale. È quindi importante analizzare questi modelli per ottenere risultati equi, affidabili, inclusivi, trasparenti e responsabili per tutti.

In questo percorso didattico esamineremo strumenti pratici che possono essere usati per valutare se un modello presenta problemi di Responsible AI. Le tecniche tradizionali di debug del machine learning tendono a basarsi su calcoli quantitativi, come l’accuratezza aggregata o la perdita media dell’errore. Immagina cosa può accadere quando i dati usati per creare questi modelli non includono determinati gruppi demografici, per esempio in base a razza, genere, opinioni politiche o religione, oppure li rappresentano in modo sproporzionato. E cosa succede quando l’output del modello sembra favorire un determinato gruppo demografico? Ciò può comportare una rappresentazione eccessiva o insufficiente di questi gruppi di caratteristiche sensibili e causare problemi di equità, inclusività o affidabilità del modello. Un altro fattore è che i modelli di machine learning sono considerati scatole nere, per cui è difficile comprendere e spiegare cosa determina una previsione. Tutte queste sono sfide che data scientist e sviluppatori di intelligenza artificiale devono affrontare quando non dispongono di strumenti adeguati per eseguire il debug e valutare l’equità o l’affidabilità di un modello.

In questa lezione imparerai a eseguire il debug dei tuoi modelli usando:

-	**Analisi degli errori**: individuare dove, nella distribuzione dei dati, il modello presenta tassi di errore elevati.
-	**Panoramica del modello**: eseguire analisi comparative tra diversi gruppi di dati per individuare disparità nelle metriche delle prestazioni del modello.
-	**Analisi dei dati**: esaminare dove i dati potrebbero essere rappresentati in eccesso o in difetto, alterando il modello e portandolo a favorire un gruppo demografico rispetto a un altro.
-	**Importanza delle caratteristiche**: comprendere quali caratteristiche determinano le previsioni del modello a livello globale o locale.

## Prerequisito

Come prerequisito, completa il ripasso degli [strumenti Responsible AI per sviluppatori](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF sugli strumenti Responsible AI](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Analisi degli errori

Le metriche tradizionali delle prestazioni del modello usate per misurare l’accuratezza si basano perlopiù sul calcolo delle previsioni corrette rispetto a quelle errate. Per esempio, si può considerare buona la prestazione di un modello con un’accuratezza dell’89% e una perdita dell’errore di 0,001. Spesso gli errori non sono distribuiti uniformemente nel dataset sottostante. Potresti ottenere un’accuratezza del modello dell’89% e scoprire che in diverse aree dei dati il modello sbaglia il 42% delle volte. Questi schemi di errore in determinati gruppi di dati possono causare problemi di equità o affidabilità. È essenziale capire in quali aree il modello funziona bene e in quali no. Le aree dei dati in cui si verificano molte inesattezze del modello potrebbero corrispondere a un gruppo demografico importante.  

![Analizzare ed eseguire il debug degli errori del modello](../../../../translated_images/it/ea-error-distribution.117452e1177c1dd8.webp)

Il componente Analisi degli errori del dashboard RAI illustra, con una visualizzazione ad albero, come gli errori del modello si distribuiscono tra i diversi gruppi. È utile per individuare le caratteristiche o le aree del dataset in cui il tasso di errore è elevato. Osservando da dove proviene la maggior parte delle inesattezze del modello, puoi iniziare a indagarne le cause profonde. Puoi anche creare gruppi di dati da analizzare. Questi gruppi aiutano nel processo di debug a determinare perché le prestazioni del modello sono buone in un gruppo, ma scarse in un altro.   

![Analisi degli errori](../../../../translated_images/it/ea-error-cohort.6886209ea5d438c4.webp)

Gli indicatori visivi nella mappa ad albero aiutano a individuare più rapidamente le aree problematiche. Per esempio, più la tonalità di rosso di un nodo dell’albero è scura, più alto è il tasso di errore.  

La mappa termica è un’altra funzionalità di visualizzazione che permette agli utenti di esaminare il tasso di errore usando una o due caratteristiche, così da individuare i fattori che contribuiscono agli errori del modello nell’intero dataset o nei singoli gruppi.

![Mappa termica dell’analisi degli errori](../../../../translated_images/it/ea-heatmap.8d27185e28cee383.webp)

Usa l’analisi degli errori quando devi:

* Comprendere a fondo come gli errori del modello si distribuiscono nel dataset e tra diverse dimensioni di input e caratteristiche.
* Scomporre le metriche aggregate delle prestazioni per individuare automaticamente i gruppi con errori e orientare interventi mirati di mitigazione.

## Panoramica del modello

Per valutare le prestazioni di un modello di machine learning occorre comprenderne il comportamento nel suo complesso. A tal fine si può esaminare più di una metrica, come il tasso di errore, l’accuratezza, il richiamo, la precisione o l’MAE (Errore assoluto medio) per individuare disparità tra le metriche delle prestazioni. Una metrica può apparire ottima, mentre un’altra può rivelare inesattezze. Inoltre, confrontare le metriche per individuare disparità nell’intero dataset o tra i gruppi aiuta a capire in quali aree il modello funziona bene e in quali no. Ciò è particolarmente importante per osservare le prestazioni del modello in relazione a caratteristiche sensibili e non sensibili (per esempio, razza, genere o età del paziente) e individuare eventuali ingiustizie del modello. Per esempio, scoprire che il modello commette più errori in un gruppo caratterizzato da caratteristiche sensibili può rivelare una possibile ingiustizia.

Il componente Panoramica del modello del dashboard RAI non aiuta soltanto ad analizzare le metriche delle prestazioni dei dati rappresentati in un gruppo: consente anche agli utenti di confrontare il comportamento del modello tra gruppi diversi.

![Gruppi del dataset: panoramica del modello nel dashboard RAI](../../../../translated_images/it/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

La funzionalità di analisi basata sulle caratteristiche del componente permette agli utenti di restringere l’analisi a sottogruppi di dati all’interno di una caratteristica specifica, così da individuare anomalie a livello granulare. Per esempio, il dashboard dispone di una funzionalità integrata che genera automaticamente gruppi per una caratteristica selezionata dall’utente (ad es., *"time_in_hospital < 3"* oppure *"time_in_hospital >= 7"*). Questo consente di isolare una caratteristica specifica da un gruppo di dati più ampio per verificare se influisce in modo determinante sugli esiti errati del modello.

![Gruppi di caratteristiche: panoramica del modello nel dashboard RAI](../../../../translated_images/it/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Il componente Panoramica del modello supporta due categorie di metriche di disparità:

**Disparità nelle prestazioni del modello**: Queste metriche calcolano la disparità (differenza) nei valori della metrica di prestazione selezionata tra i sottogruppi di dati. Ecco alcuni esempi:

* Disparità nel tasso di accuratezza
* Disparità nel tasso di errore
* Disparità nella precisione
* Disparità nel richiamo
* Disparità nell’errore assoluto medio (MAE)

**Disparità nel tasso di selezione**: Questa metrica misura la differenza nel tasso di selezione (previsione favorevole) tra i sottogruppi. Un esempio è la disparità nei tassi di approvazione dei prestiti. Il tasso di selezione indica la frazione di punti dati di ciascuna classe classificati come 1 (nella classificazione binaria) oppure la distribuzione dei valori previsti (nella regressione).

## Analisi dei dati

> «Se torturi i dati abbastanza a lungo, confesseranno qualsiasi cosa» - Ronald Coase

Questa affermazione può sembrare estrema, ma è vero che i dati possono essere manipolati per sostenere qualsiasi conclusione. A volte tale manipolazione avviene involontariamente. Come esseri umani, abbiamo tutti dei pregiudizi e spesso è difficile accorgersi consapevolmente di quando li introduciamo nei dati. Garantire l’equità nell’intelligenza artificiale e nel machine learning rimane una sfida complessa. 

I dati rappresentano un enorme punto cieco per le metriche tradizionali delle prestazioni del modello. Potresti ottenere punteggi di accuratezza elevati, ma ciò non riflette sempre i pregiudizi intrinseci che potrebbero essere presenti nel dataset. Per esempio, se in un dataset dei dipendenti il 27% delle posizioni dirigenziali in un’azienda è occupato da donne e il 73% da uomini, un modello di intelligenza artificiale per la pubblicità di offerte di lavoro addestrato su questi dati potrebbe rivolgersi soprattutto a un pubblico maschile per le posizioni dirigenziali. Questo squilibrio nei dati ha alterato le previsioni del modello, portandolo a favorire un genere. Ciò evidenzia un problema di equità: il modello di intelligenza artificiale presenta un pregiudizio di genere.  

Il componente Analisi dei dati del dashboard RAI aiuta a individuare le aree in cui il dataset presenta una rappresentazione eccessiva o insufficiente. Aiuta gli utenti a diagnosticare le cause profonde degli errori e dei problemi di equità introdotti dagli squilibri nei dati o dalla scarsa rappresentazione di un determinato gruppo. Consente inoltre agli utenti di visualizzare i dataset in base agli esiti previsti ed effettivi, ai gruppi di errori e a caratteristiche specifiche. A volte, individuare un gruppo di dati sottorappresentato può anche rivelare che il modello non sta apprendendo bene, spiegando così l’elevato numero di inesattezze. Un modello con pregiudizi nei dati non presenta soltanto un problema di equità: dimostra anche di non essere inclusivo né affidabile.

![Componente Analisi dei dati nel dashboard RAI](../../../../translated_images/it/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Usa l’analisi dei dati quando devi:

* Esplorare le statistiche del dataset selezionando diversi filtri per suddividere i dati in base a dimensioni diverse (anche detti gruppi).
* Comprendere la distribuzione del dataset tra gruppi e gruppi di caratteristiche diversi.
* Determinare se i risultati relativi all’equità, all’analisi degli errori e alla causalità (ricavati da altri componenti del dashboard) dipendono dalla distribuzione del dataset.
* Decidere in quali aree raccogliere più dati per mitigare gli errori dovuti a problemi di rappresentazione, rumore nelle etichette, rumore nelle caratteristiche, pregiudizi nelle etichette e fattori simili.

## Interpretabilità del modello

I modelli di machine learning tendono a essere scatole nere. Può essere difficile capire quali caratteristiche chiave dei dati determinano le previsioni di un modello. È importante spiegare in modo trasparente perché un modello formula una determinata previsione. Per esempio, se un sistema di intelligenza artificiale prevede che un paziente diabetico rischi di essere ricoverato nuovamente in ospedale entro 30 giorni, dovrebbe essere in grado di fornire i dati che supportano la previsione. Disporre di indicatori basati sui dati rende il processo trasparente e aiuta medici e ospedali a prendere decisioni consapevoli. Inoltre, poter spiegare perché un modello ha formulato una previsione per un singolo paziente consente di garantire la responsabilità richiesta dalle normative sanitarie. Quando si usano modelli di machine learning in modi che incidono sulla vita delle persone, è fondamentale comprendere e spiegare quali fattori influenzano il comportamento del modello. La spiegabilità e l’interpretabilità del modello aiutano a rispondere a domande in scenari come:

* Debug del modello: perché il mio modello ha commesso questo errore? Come posso migliorarlo?
* Collaborazione tra esseri umani e intelligenza artificiale: come posso comprendere e fidarmi delle decisioni del modello?
* Conformità normativa: il mio modello soddisfa i requisiti legali?

Il componente Importanza delle caratteristiche del dashboard RAI aiuta a eseguire il debug e a comprendere in modo esaustivo come un modello formula le previsioni. È anche uno strumento utile per i professionisti del machine learning e per chi prende decisioni, che possono usarlo per spiegare e mostrare le prove delle caratteristiche che influenzano il comportamento del modello ai fini della conformità normativa. Gli utenti possono quindi esaminare sia le spiegazioni globali sia quelle locali per convalidare quali caratteristiche determinano le previsioni del modello. Le spiegazioni globali elencano le caratteristiche principali che hanno influito sulle previsioni complessive del modello. Le spiegazioni locali mostrano quali caratteristiche hanno portato il modello a formulare una previsione per un singolo caso. La possibilità di valutare le spiegazioni locali è utile anche per eseguire il debug o verificare un caso specifico, così da comprendere e interpretare meglio perché il modello ha formulato una previsione corretta o errata. 

![Componente Importanza delle caratteristiche del dashboard RAI](../../../../translated_images/it/9-feature-importance.cd3193b4bba3fd4b.webp)

* Spiegazioni globali: per esempio, quali caratteristiche influiscono sul comportamento complessivo di un modello che prevede i ricoveri ospedalieri dei pazienti diabetici?
* Spiegazioni locali: per esempio, perché è stato previsto che un paziente diabetico di età superiore a 60 anni, con ricoveri precedenti, sarebbe stato ricoverato nuovamente in ospedale entro 30 giorni, oppure no?

Nel processo di debug delle prestazioni del modello tra diversi gruppi, Importanza delle caratteristiche mostra il livello di impatto di una caratteristica in ciascun gruppo. Aiuta a rivelare anomalie confrontando il livello di influenza della caratteristica sulle previsioni errate del modello. Il componente Importanza delle caratteristiche può mostrare quali valori di una caratteristica hanno influito positivamente o negativamente sull’esito del modello. Per esempio, se il modello ha formulato una previsione errata, il componente permette di approfondire l’analisi e individuare le caratteristiche o i valori delle caratteristiche che l’hanno determinata. Questo livello di dettaglio non aiuta soltanto nel debug, ma garantisce anche trasparenza e responsabilità durante le verifiche. Infine, il componente può aiutare a individuare problemi di equità. Per esempio, se una caratteristica sensibile come l’etnia o il genere influisce molto sulle previsioni del modello, potrebbe essere un segnale di pregiudizio razziale o di genere.

![Importanza delle caratteristiche](../../../../translated_images/it/9-features-influence.3ead3d3f68a84029.webp)

Usa l’interpretabilità quando devi:

* Determinare quanto siano affidabili le previsioni del tuo sistema di intelligenza artificiale, comprendendo quali caratteristiche sono più importanti per formularle.
* Affrontare il debug del modello iniziando a comprenderlo e individuando se usa caratteristiche appropriate o semplicemente correlazioni spurie.
* Individuare possibili fonti di ingiustizia, verificando se il modello basa le previsioni su caratteristiche sensibili o su caratteristiche fortemente correlate a esse.
* Aumentare la fiducia degli utenti nelle decisioni del modello generando spiegazioni locali che ne illustrino gli esiti.
* Completare una verifica normativa di un sistema di intelligenza artificiale per convalidare i modelli e monitorare l’impatto delle decisioni del modello sulle persone.

## Conclusione

Tutti i componenti del dashboard RAI sono strumenti pratici che aiutano a creare modelli di machine learning meno dannosi e più affidabili per la società. Contribuiscono a prevenire le minacce ai diritti umani, la discriminazione o l’esclusione di determinati gruppi dalle opportunità di vita e il rischio di danni fisici o psicologici. Aiutano anche a rafforzare la fiducia nelle decisioni del modello generando spiegazioni locali che ne illustrano gli esiti. Alcuni dei possibili danni si possono classificare come segue:

- **Allocazione**, per esempio, quando un genere o un gruppo etnico viene favorito rispetto a un altro.
- **Qualità del servizio**. Se addestri il modello su uno scenario specifico, ma la realtà è molto più complessa, il servizio avrà prestazioni scarse.
- **Stereotipizzazione**. Associare un determinato gruppo ad attributi prestabiliti.
- **Denigrazione**. Criticare e classificare ingiustamente qualcosa o qualcuno.
- **Sovra- o sottorappresentazione**. L’idea è che un determinato gruppo non sia rappresentato in una certa professione e che qualsiasi servizio o funzione che continui a promuovere questa situazione contribuisca a causare danni.

### Dashboard RAI di Azure
 
[Dashboard RAI di Azure](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) si basa su strumenti open source sviluppati da importanti istituzioni accademiche e organizzazioni, tra cui Microsoft; questi strumenti sono fondamentali per consentire a data scientist e sviluppatori di IA di comprendere meglio il comportamento dei modelli, individuare e mitigare i problemi indesiderati dei modelli di IA.

- Scopri come utilizzare i diversi componenti consultando la [documentazione.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Dai un’occhiata ad alcuni [notebook di esempio](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) per eseguire il debug di altri scenari di IA responsabile in Azure Machine Learning. 
  
---
## 🚀 Sfida 
 
Per evitare che si introducano fin dall’inizio distorsioni statistiche o nei dati, dovremmo: 

- garantire una varietà di background e prospettive tra le persone che lavorano ai sistemi 
- investire in set di dati che rispecchino la diversità della nostra società 
- sviluppare metodi migliori per rilevare e correggere le distorsioni quando si verificano 

Pensate a scenari di vita reale in cui l’ingiustizia è evidente nella creazione e nell’utilizzo dei modelli. Cos’altro dovremmo considerare? 

## [Quiz post-lezione](https://ff-quizzes.netlify.app/en/ml/)
## Ripasso e studio autonomo 
 
In questa lezione hai appreso alcuni strumenti pratici per integrare l’IA responsabile nell’apprendimento automatico.  

Guarda questo workshop per approfondire gli argomenti: 

- Dashboard per l’IA responsabile: un punto di riferimento unico per rendere operativa l’IA responsabile nella pratica, a cura di Besmira Nushi e Mehrnoosh Sameki

[![Dashboard per l’IA responsabile: un punto di riferimento unico per rendere operativa l’IA responsabile nella pratica](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Fai clic sull’immagine qui sopra per guardare il video: Dashboard per l’IA responsabile: un punto di riferimento unico per rendere operativa l’IA responsabile nella pratica, a cura di Besmira Nushi e Mehrnoosh Sameki
 
Consulta i seguenti materiali per saperne di più sull’IA responsabile e su come creare modelli più affidabili: 

- Strumenti della dashboard RAI di Microsoft per eseguire il debug dei modelli di ML: [Risorse sugli strumenti per l’IA responsabile](https://aka.ms/rai-dashboard)

- Esplora il toolkit per l’IA responsabile: [Github](https://github.com/microsoft/responsible-ai-toolbox)

- Centro risorse RAI di Microsoft: [Risorse sull’IA responsabile – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Gruppo di ricerca FATE di Microsoft: [FATE: equità, responsabilità, trasparenza ed etica nell’IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Compito

[Esplora la dashboard RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->