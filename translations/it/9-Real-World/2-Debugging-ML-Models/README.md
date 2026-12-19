# Postscript: debug dei modelli nell'apprendimento automatico con i componenti del dashboard Responsible AI
 

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/)
 
## Introduzione

L'apprendimento automatico influisce sulla nostra vita quotidiana. L'intelligenza artificiale si sta facendo strada in alcuni dei sistemi più importanti che incidono su di noi come individui e sulla società, dalla sanità alla finanza, dall'istruzione all'occupazione. Per esempio, sistemi e modelli partecipano alle decisioni quotidiane, come le diagnosi mediche o il rilevamento delle frodi. Di conseguenza, i progressi dell'IA e la sua adozione accelerata si accompagnano a aspettative sociali in evoluzione e a una regolamentazione sempre più ampia. Assistiamo continuamente a situazioni in cui i sistemi di IA non soddisfano le aspettative, fanno emergere nuove sfide e spingono i governi a iniziare a regolamentare le soluzioni di IA. È quindi importante analizzare questi modelli per garantire a tutti risultati equi, affidabili, inclusivi, trasparenti e responsabili.

In questo percorso didattico esamineremo strumenti pratici che possono essere usati per valutare se un modello presenta problemi di IA responsabile. Le tecniche tradizionali di debug dell'apprendimento automatico si basano generalmente su calcoli quantitativi, come l'accuratezza aggregata o l'errore medio. Immaginate cosa può accadere quando i dati usati per creare questi modelli non includono determinati gruppi demografici, per esempio in base a razza, genere, opinioni politiche o religione, oppure li rappresentano in modo sproporzionato. E cosa succede quando l'output del modello viene interpretato in modo da favorire un gruppo demografico? Ciò può causare una sovra- o sottorappresentazione di questi gruppi di caratteristiche sensibili, con conseguenti problemi di equità, inclusività o affidabilità del modello. Un altro fattore è che i modelli di apprendimento automatico sono considerati scatole nere, il che rende difficile capire e spiegare cosa determina le previsioni di un modello. Queste sono tutte sfide che devono affrontare i data scientist e gli sviluppatori di IA quando non dispongono di strumenti adeguati per eseguire il debug e valutare l'equità o l'affidabilità di un modello.

In questa lezione imparerai a eseguire il debug dei tuoi modelli usando:

-	**Analisi degli errori**: individuare le aree della distribuzione dei dati in cui il modello presenta tassi di errore elevati.
-	**Panoramica del modello**: eseguire analisi comparative su diverse coorti di dati per rilevare disparità nelle metriche delle prestazioni del modello.
-	**Analisi dei dati**: esaminare le aree in cui i dati potrebbero essere sovra- o sottorappresentati, alterando il modello a favore di un gruppo demografico rispetto a un altro.
-	**Importanza delle caratteristiche**: capire quali caratteristiche determinano le previsioni del modello a livello globale o locale.

## Prerequisiti

Come prerequisito, completa la lezione di ripasso [Strumenti di IA responsabile per sviluppatori](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF sugli strumenti di IA responsabile](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Analisi degli errori

Le metriche tradizionali delle prestazioni dei modelli usate per misurare l'accuratezza sono per lo più calcoli basati sulle previsioni corrette rispetto a quelle errate. Per esempio, stabilire che un modello è accurato nell'89% dei casi e ha una perdita di errore pari a 0,001 può essere considerato un buon risultato. Gli errori spesso non sono distribuiti in modo uniforme nel dataset sottostante. Potresti ottenere un'accuratezza del modello dell'89%, ma scoprire che in diverse aree dei dati il modello fallisce nel 42% dei casi. Le conseguenze di questi schemi di errore in determinati gruppi di dati possono comportare problemi di equità o affidabilità. È essenziale capire in quali aree il modello funziona bene e in quali no. Le aree dei dati in cui il modello presenta molti errori potrebbero corrispondere a un gruppo demografico importante.  

![Analizzare ed eseguire il debug degli errori del modello](../../../../translated_images/it/ea-error-distribution.117452e1177c1dd8.webp)

Il componente Analisi degli errori del dashboard RAI mostra, tramite una visualizzazione ad albero, come i fallimenti del modello sono distribuiti tra le varie coorti. È utile per individuare le caratteristiche o le aree del dataset in cui il tasso di errore è elevato. Osservando da dove proviene la maggior parte delle inesattezze del modello, puoi iniziare a indagarne la causa principale. Puoi anche creare coorti di dati su cui svolgere analisi. Queste coorti agevolano il processo di debug, aiutando a capire perché le prestazioni del modello sono buone in una coorte ma errate in un'altra.   

![Analisi degli errori](../../../../translated_images/it/ea-error-cohort.6886209ea5d438c4.webp)

Gli indicatori visivi della mappa ad albero aiutano a individuare più rapidamente le aree problematiche. Per esempio, più la tonalità di rosso di un nodo dell'albero è scura, più alto è il tasso di errore.  

La mappa di calore è un'altra funzionalità di visualizzazione che gli utenti possono usare per esaminare il tasso di errore in base a una o due caratteristiche e individuare le cause degli errori del modello nell'intero dataset o nelle singole coorti.

![Mappa di calore dell'analisi degli errori](../../../../translated_images/it/ea-heatmap.8d27185e28cee383.webp)

Usa l'analisi degli errori quando devi:

* Comprendere a fondo come sono distribuiti gli errori del modello nel dataset e tra diverse dimensioni di input e caratteristiche.
* Scomporre le metriche aggregate delle prestazioni per individuare automaticamente le coorti con errori e orientare gli interventi di mitigazione mirati.

## Panoramica del modello

Valutare le prestazioni di un modello di apprendimento automatico richiede una comprensione olistica del suo comportamento. A tal fine, è possibile esaminare più metriche, come il tasso di errore, l'accuratezza, il richiamo, la precisione o l'MAE (errore assoluto medio) per individuare disparità tra le metriche delle prestazioni. Una metrica può sembrare ottima, ma un'altra può rivelare delle inesattezze. Inoltre, confrontare le metriche per rilevare disparità nell'intero dataset o tra le coorti aiuta a capire dove il modello funziona bene e dove no. Ciò è particolarmente importante per osservare le prestazioni del modello in relazione a caratteristiche sensibili e non sensibili (per esempio, razza, genere o età del paziente) e scoprire eventuali ingiustizie del modello. Per esempio, rilevare che il modello commette più errori in una coorte con caratteristiche sensibili può rivelare possibili ingiustizie.

Il componente Panoramica del modello del dashboard RAI non si limita ad analizzare le metriche delle prestazioni della rappresentazione dei dati in una coorte, ma consente agli utenti di confrontare il comportamento del modello tra coorti diverse.

![Coorti del dataset: panoramica del modello nel dashboard RAI](../../../../translated_images/it/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

La funzionalità di analisi basata sulle caratteristiche del componente consente agli utenti di restringere l'esame a sottogruppi di dati all'interno di una particolare caratteristica, per individuare anomalie a un livello più granulare. Per esempio, il dashboard dispone di funzionalità intelligenti integrate che generano automaticamente coorti per una caratteristica selezionata dall'utente (ad es., *"time_in_hospital < 3"* oppure *"time_in_hospital >= 7"*). Ciò consente all'utente di isolare una caratteristica specifica da un gruppo di dati più ampio e verificare se contribuisce in modo determinante ai risultati errati del modello.

![Coorti di caratteristiche: panoramica del modello nel dashboard RAI](../../../../translated_images/it/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Il componente Panoramica del modello supporta due classi di metriche di disparità:

**Disparità nelle prestazioni del modello**: Questi gruppi di metriche calcolano la disparità (differenza) nei valori della metrica delle prestazioni selezionata tra sottogruppi di dati. Ecco alcuni esempi:

* Disparità nel tasso di accuratezza
* Disparità nel tasso di errore
* Disparità nella precisione
* Disparità nel richiamo
* Disparità nell'errore assoluto medio (MAE)

**Disparità nel tasso di selezione**: Questa metrica indica la differenza nel tasso di selezione (previsione favorevole) tra i sottogruppi. Un esempio è la disparità nei tassi di approvazione dei prestiti. Il tasso di selezione indica la frazione di punti dati di ciascuna classe classificati come 1 (nella classificazione binaria) oppure la distribuzione dei valori previsti (nella regressione).

## Analisi dei dati

> «Se torturerai i dati abbastanza a lungo, confesseranno qualsiasi cosa» - Ronald Coase

Questa affermazione sembra estrema, ma è vero che i dati possono essere manipolati per sostenere qualsiasi conclusione. A volte questa manipolazione può avvenire involontariamente. In quanto esseri umani, abbiamo tutti dei pregiudizi, e spesso è difficile accorgersi consapevolmente di quando li stiamo introducendo nei dati. Garantire l'equità nell'IA e nell'apprendimento automatico resta una sfida complessa. 

I dati sono un enorme punto cieco per le metriche tradizionali delle prestazioni dei modelli. Potresti avere punteggi di accuratezza elevati, ma ciò non rispecchia sempre i pregiudizi sottostanti presenti nel dataset. Per esempio, se in un'azienda il 27% delle posizioni dirigenziali è occupato da donne e il 73% da uomini, un modello di IA per gli annunci di lavoro addestrato su questi dati potrebbe rivolgersi soprattutto a un pubblico maschile per le posizioni senior. Questo squilibrio nei dati ha alterato le previsioni del modello a favore di un genere. Ciò evidenzia un problema di equità: il modello di IA è affetto da pregiudizi di genere.  

Il componente Analisi dei dati del dashboard RAI aiuta a individuare le aree in cui il dataset presenta sovra- o sottorappresentazione. Aiuta gli utenti a diagnosticare le cause alla radice degli errori e dei problemi di equità dovuti a squilibri nei dati o alla mancata rappresentazione di un determinato gruppo di dati. Consente agli utenti di visualizzare i dataset in base ai risultati previsti ed effettivi, ai gruppi di errori e a caratteristiche specifiche. Talvolta, scoprire che un gruppo di dati è sottorappresentato può anche rivelare che il modello non sta apprendendo correttamente, da cui l'elevato numero di inesattezze. Un modello affetto da pregiudizi nei dati non pone soltanto un problema di equità, ma dimostra anche di non essere inclusivo o affidabile.

![Componente Analisi dei dati nel dashboard RAI](../../../../translated_images/it/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Usa l'analisi dei dati quando devi:

* Esplorare le statistiche del dataset selezionando filtri diversi per suddividere i dati secondo dimensioni diverse (note anche come coorti).
* Comprendere la distribuzione del dataset tra diverse coorti e gruppi di caratteristiche.
* Determinare se le conclusioni relative all'equità, all'analisi degli errori e alla causalità (ricavate da altri componenti del dashboard) dipendono dalla distribuzione del dataset.
* Decidere in quali aree raccogliere altri dati per mitigare gli errori dovuti a problemi di rappresentazione, rumore nelle etichette, rumore nelle caratteristiche, pregiudizi nelle etichette e fattori simili.

## Interpretabilità del modello

I modelli di apprendimento automatico tendono a essere scatole nere. Può essere difficile capire quali caratteristiche chiave dei dati determinano le previsioni di un modello. È importante spiegare con trasparenza perché un modello formula una determinata previsione. Per esempio, se un sistema di IA prevede che un paziente diabetico rischi di essere ricoverato nuovamente in ospedale entro 30 giorni, dovrebbe poter fornire i dati a sostegno della previsione. Disporre di indicatori basati sui dati garantisce trasparenza e aiuta medici e ospedali a prendere decisioni consapevoli. Inoltre, poter spiegare perché un modello ha formulato una previsione per un singolo paziente rende possibile garantire la conformità alle normative sanitarie. Quando si usano modelli di apprendimento automatico in modi che influiscono sulla vita delle persone, è fondamentale capire e spiegare cosa influenza il comportamento del modello. La spiegabilità e l'interpretabilità del modello aiutano a rispondere a domande in scenari quali:

* Debug del modello: perché il mio modello ha commesso questo errore? Come posso migliorarlo?
* Collaborazione tra esseri umani e IA: come posso comprendere e considerare affidabili le decisioni del modello?
* Conformità normativa: il mio modello soddisfa i requisiti di legge?

Il componente Importanza delle caratteristiche del dashboard RAI ti aiuta a eseguire il debug e a comprendere in modo approfondito come un modello formula le previsioni. È anche uno strumento utile per i professionisti dell'apprendimento automatico e per chi prende decisioni, perché consente di spiegare e dimostrare quali caratteristiche influenzano il comportamento del modello ai fini della conformità normativa. Gli utenti possono quindi esplorare le spiegazioni globali e locali per convalidare quali caratteristiche determinano le previsioni del modello. Le spiegazioni globali elencano le caratteristiche principali che hanno influito sulle previsioni complessive del modello. Le spiegazioni locali mostrano quali caratteristiche hanno determinato la previsione del modello per un singolo caso. La possibilità di valutare le spiegazioni locali è utile anche per eseguire il debug o verificare un caso specifico e capire e interpretare meglio perché il modello ha formulato una previsione corretta o errata. 

![Componente Importanza delle caratteristiche del dashboard RAI](../../../../translated_images/it/9-feature-importance.cd3193b4bba3fd4b.webp)

* Spiegazioni globali: per esempio, quali caratteristiche influiscono sul comportamento complessivo di un modello che prevede i ricoveri ospedalieri di pazienti diabetici?
* Spiegazioni locali: per esempio, perché è stato previsto che un paziente diabetico di età superiore a 60 anni, con precedenti ricoveri, sarebbe stato ricoverato nuovamente in ospedale entro 30 giorni, oppure no?

Nel processo di debug delle prestazioni di un modello tra coorti diverse, Importanza delle caratteristiche mostra il livello di impatto di una caratteristica nelle varie coorti. Aiuta a rivelare anomalie confrontando il livello di influenza che la caratteristica esercita sulle previsioni errate del modello. Il componente Importanza delle caratteristiche può mostrare quali valori di una caratteristica hanno influito positivamente o negativamente sul risultato del modello. Per esempio, se il modello formula una previsione inesatta, il componente consente di approfondire l'analisi e individuare le caratteristiche o i valori delle caratteristiche che l'hanno determinata. Questo livello di dettaglio è utile non solo per il debug, ma offre anche trasparenza e responsabilità durante le verifiche. Infine, il componente può aiutare a individuare problemi di equità. Per esempio, se una caratteristica sensibile come l'etnia o il genere influisce in modo significativo sulla previsione del modello, ciò potrebbe indicare un pregiudizio razziale o di genere.

![Importanza delle caratteristiche](../../../../translated_images/it/9-features-influence.3ead3d3f68a84029.webp)

Usa l'interpretabilità quando devi:

* Determinare quanto siano affidabili le previsioni del sistema di IA, capendo quali caratteristiche sono più importanti per formularle.
* Affrontare il debug del modello iniziando a comprenderlo e verificando se usa caratteristiche valide oppure semplicemente correlazioni spurie.
* Scoprire possibili fonti di ingiustizia, verificando se il modello basa le previsioni su caratteristiche sensibili o su caratteristiche fortemente correlate a esse.
* Accrescere la fiducia degli utenti nelle decisioni del modello generando spiegazioni locali che ne illustrino i risultati.
* Completare una verifica normativa di un sistema di IA per convalidare i modelli e monitorare l'impatto delle decisioni del modello sulle persone.

## Conclusione

Tutti i componenti del dashboard RAI sono strumenti pratici che ti aiutano a creare modelli di apprendimento automatico meno dannosi e più affidabili per la società. Contribuiscono a prevenire le minacce ai diritti umani, la discriminazione o l'esclusione di determinati gruppi dalle opportunità di vita e il rischio di danni fisici o psicologici. Aiutano anche a rafforzare la fiducia nelle decisioni del modello generando spiegazioni locali che ne illustrano i risultati. Alcuni dei possibili danni possono essere classificati come segue:

- **Allocazione**, per esempio, quando un genere o un'etnia vengono favoriti rispetto a un altro gruppo.
- **Qualità del servizio**. Se addestri il modello per uno scenario specifico, ma la realtà è molto più complessa, le prestazioni del servizio saranno scarse.
- **Stereotipizzazione**. Associare a un determinato gruppo attributi prestabiliti.
- **Denigrazione**. Criticare e definire ingiustamente qualcosa o qualcuno.
- **Sovra- o sottorappresentazione**. L’idea è che un determinato gruppo non sia presente in una certa professione e che qualsiasi servizio o funzione che continui a promuovere questa situazione contribuisca a causare danni.

### Dashboard RAI di Azure
 
[Dashboard RAI di Azure](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) è basata su strumenti open source sviluppati dalle principali istituzioni accademiche e organizzazioni, tra cui Microsoft, ed è fondamentale per consentire a data scientist e sviluppatori di IA di comprendere meglio il comportamento dei modelli e individuare e mitigare i problemi indesiderati dei modelli di IA.

- Scopri come usare i diversi componenti consultando la [documentazione.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Dai un’occhiata ad alcuni [notebook di esempio della dashboard RAI](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) per eseguire il debug di scenari di IA più responsabile in Azure Machine Learning. 
  
---
## 🚀 Sfida 
 
Per evitare che vengano introdotti pregiudizi statistici o distorsioni nei dati, dovremmo: 

- garantire una varietà di esperienze e prospettive tra le persone che lavorano ai sistemi 
- investire in set di dati che rispecchino la diversità della nostra società 
- sviluppare metodi migliori per rilevare e correggere i pregiudizi quando si verificano 

Pensa a scenari di vita reale in cui l’ingiustizia è evidente nella creazione e nell’uso dei modelli. Cos’altro dovremmo considerare? 

## [Quiz di fine lezione](https://ff-quizzes.netlify.app/en/ml/)
## Ripasso e studio autonomo 
 
In questa lezione hai appreso alcuni strumenti pratici per integrare l’IA responsabile nell’apprendimento automatico.  

Guarda questo workshop per approfondire gli argomenti: 

- Dashboard Responsible AI: un unico punto di accesso per rendere operativa la RAI nella pratica, di Besmira Nushi e Mehrnoosh Sameki

[![Dashboard Responsible AI: un unico punto di accesso per rendere operativa la RAI nella pratica](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Fai clic sull’immagine qui sopra per guardare il video: Dashboard Responsible AI: un unico punto di accesso per rendere operativa la RAI nella pratica, di Besmira Nushi e Mehrnoosh Sameki
 
Consulta i seguenti materiali per saperne di più sull’IA responsabile e su come creare modelli più affidabili: 

- Strumenti della dashboard RAI di Microsoft per il debug dei modelli di ML: [Risorse sugli strumenti Responsible AI](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Esplora il toolkit Responsible AI: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Centro risorse RAI di Microsoft: [Risorse Responsible AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Gruppo di ricerca FATE di Microsoft: [FATE: equità, responsabilità, trasparenza ed etica nell’IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Compito

[Esplora la dashboard RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->