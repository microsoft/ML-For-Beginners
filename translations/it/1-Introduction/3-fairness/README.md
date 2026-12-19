# Creare soluzioni di machine learning con un’IA responsabile
 
![Riepilogo dell’IA responsabile nel machine learning in forma di sketchnote](../../../../translated_images/it/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote di [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Introduzione

In questo percorso didattico, inizierai a scoprire come il machine learning influisce, e può influire, sulla nostra vita quotidiana. Già oggi sistemi e modelli intervengono nelle decisioni di ogni giorno, ad esempio nelle diagnosi mediche, nell’approvazione di prestiti o nel rilevamento delle frodi. È quindi importante che questi modelli funzionino bene e forniscano risultati affidabili. Come qualsiasi applicazione software, anche i sistemi di IA possono non soddisfare le aspettative o produrre risultati indesiderati. Per questo è fondamentale saper comprendere e spiegare il comportamento di un modello di IA. 

Immagina cosa potrebbe accadere se i dati utilizzati per creare questi modelli non includessero determinati gruppi demografici, ad esempio in base a etnia, genere, orientamento politico o religione, oppure li rappresentassero in modo sproporzionato. E se i risultati del modello fossero interpretati in modo da favorire un gruppo demografico? Quali sarebbero le conseguenze per l’applicazione? Inoltre, cosa succede se il modello produce un risultato dannoso per le persone? Chi è responsabile del comportamento dei sistemi di IA? Sono alcune delle domande che approfondiremo in questo percorso didattico. 

In questa lezione: 

- Acquisirai consapevolezza dell’importanza dell’equità nel machine learning e dei danni legati alla sua mancanza.
- Imparerai a esaminare valori anomali e scenari insoliti per garantire affidabilità e sicurezza
- Comprenderai la necessità di dare a tutti gli strumenti necessari, progettando sistemi inclusivi
- Scoprirai quanto sia fondamentale proteggere la privacy e la sicurezza dei dati e delle persone
- Vedrai l’importanza di adottare un approccio trasparente per spiegare il comportamento dei modelli di IA
- Comprenderai che la responsabilità è essenziale per creare fiducia nei sistemi di IA

## Prerequisito

Come prerequisito, segui il percorso di apprendimento «Principi di IA responsabile» e guarda il video qui sotto sull’argomento:

Scopri di più sull’IA responsabile seguendo questo [percorso di apprendimento](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![L’approccio di Microsoft all’IA responsabile](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Fai clic sull’immagine qui sopra per guardare un video: L’approccio di Microsoft all’IA responsabile

## Equità

I sistemi di IA dovrebbero trattare tutti in modo equo ed evitare di avere effetti diversi su gruppi di persone simili. Ad esempio, quando forniscono indicazioni su cure mediche, richieste di prestito o assunzioni, dovrebbero formulare le stesse raccomandazioni per tutte le persone con sintomi, condizioni finanziarie o qualifiche professionali simili. Tutti noi portiamo con noi pregiudizi ereditati che influenzano le nostre decisioni e azioni. Questi pregiudizi possono essere presenti nei dati utilizzati per addestrare i sistemi di IA. A volte possono introdursi involontariamente. Spesso è difficile rendersi conto di quando si stanno introducendo pregiudizi nei dati. 

**“L’iniquità”** comporta impatti negativi, o «danni», per un gruppo di persone, ad esempio in base a etnia, genere, età o disabilità. I principali danni legati all’iniquità si possono classificare come segue: 

- **Assegnazione**, quando, ad esempio, si favorisce un genere o un gruppo etnico rispetto a un altro.
- **Qualità del servizio**. Se si addestrano i dati per uno scenario specifico, ma la realtà è molto più complessa, il servizio avrà prestazioni scadenti. Per esempio, un distributore di sapone liquido che non riusciva a rilevare le persone con la pelle scura. [Riferimento](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Denigrazione**. Criticare e classificare ingiustamente qualcosa o qualcuno. Per esempio, una tecnologia per etichettare le immagini ha notoriamente classificato erroneamente immagini di persone dalla pelle scura, etichettandole come gorilla.
- **Rappresentazione eccessiva o insufficiente**. L’idea è che un determinato gruppo non venga rappresentato in una certa professione; qualsiasi servizio o funzione che continui a promuovere questa situazione contribuisce a causare danni.
- **Stereotipi**. Associare un determinato gruppo ad attributi prestabiliti. Ad esempio, un sistema di traduzione tra inglese e turco può produrre imprecisioni a causa di parole associate a stereotipi di genere.

![traduzione in turco](../../../../translated_images/it/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> traduzione in turco

![traduzione di ritorno in inglese](../../../../translated_images/it/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> traduzione di ritorno in inglese

Quando progettiamo e testiamo sistemi di IA, dobbiamo assicurarci che siano equi e non programmati per prendere decisioni distorte o discriminatorie, decisioni che anche agli esseri umani è vietato prendere. Garantire l’equità nell’IA e nel machine learning resta una complessa sfida sociotecnica. 

### Affidabilità e sicurezza

Per ispirare fiducia, i sistemi di IA devono essere affidabili, sicuri e coerenti in condizioni normali e impreviste. È importante sapere come si comporteranno in situazioni diverse, soprattutto in presenza di casi anomali. Quando si creano soluzioni di IA, è necessario concentrarsi molto sulla gestione dell’ampia varietà di circostanze che potrebbero presentarsi. Per esempio, un’auto a guida autonoma deve mettere al primo posto la sicurezza delle persone. Di conseguenza, l’IA che la controlla deve considerare tutti i possibili scenari che l’auto potrebbe incontrare, come la notte, i temporali o le bufere di neve, i bambini che attraversano la strada, gli animali domestici, i lavori stradali e così via. La capacità di un sistema di IA di gestire in modo affidabile e sicuro un’ampia gamma di condizioni riflette quanto il data scientist o lo sviluppatore di IA abbia previsto durante la progettazione o il collaudo del sistema.  

> [🎥 Fai clic qui per guardare un video: Affidabilità e sicurezza nell’IA](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inclusività

I sistemi di IA dovrebbero essere progettati per coinvolgere e dare a tutti gli strumenti necessari. Nella progettazione e nell’implementazione dei sistemi di IA, i data scientist e gli sviluppatori di IA individuano e affrontano le potenziali barriere che potrebbero escludere involontariamente alcune persone. Per esempio, nel mondo ci sono un miliardo di persone con disabilità. Grazie ai progressi dell’IA, nella vita quotidiana possono accedere più facilmente a un’ampia gamma di informazioni e opportunità. Rimuovere queste barriere crea opportunità per innovare e sviluppare prodotti di IA che offrano esperienze migliori e vantaggiose per tutti. 

> [🎥 Fai clic qui per guardare un video: Inclusività nell’IA](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Sicurezza e privacy 

I sistemi di IA dovrebbero essere sicuri e rispettare la privacy delle persone. Le persone si fidano meno dei sistemi che mettono a rischio la loro privacy, le loro informazioni o la loro vita. Quando addestriamo modelli di machine learning, utilizziamo i dati per ottenere i risultati migliori. A tal fine, è necessario considerare l’origine e l’integrità dei dati. Per esempio, i dati sono stati forniti dagli utenti o erano disponibili pubblicamente? Inoltre, quando si lavora con i dati, è fondamentale sviluppare sistemi di IA in grado di proteggere le informazioni riservate e resistere agli attacchi. Con la diffusione dell’IA, proteggere la privacy e salvaguardare informazioni personali e aziendali importanti diventa sempre più cruciale e complesso. Le questioni relative alla privacy e alla sicurezza dei dati richiedono un’attenzione particolarmente scrupolosa nell’IA, perché l’accesso ai dati è essenziale affinché i sistemi di IA possano formulare previsioni e decisioni accurate e consapevoli sulle persone. 

> [🎥 Fai clic qui per guardare un video: Sicurezza nell’IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Come settore, abbiamo compiuto notevoli progressi in materia di privacy e sicurezza, anche grazie a normative come il GDPR (Regolamento generale sulla protezione dei dati). 
- Tuttavia, con i sistemi di IA dobbiamo riconoscere la tensione tra la necessità di raccogliere più dati personali per rendere i sistemi più personalizzati ed efficaci e la tutela della privacy. 
- Proprio come è accaduto con la nascita dei computer connessi a Internet, stiamo assistendo anche a un forte aumento dei problemi di sicurezza legati all’IA. 
- Allo stesso tempo, abbiamo visto che l’IA può essere utilizzata per migliorare la sicurezza. Per esempio, oggi la maggior parte dei moderni antivirus si basa su euristiche di IA. 
- Dobbiamo assicurarci che i nostri processi di data science siano in armonia con le pratiche più recenti in materia di privacy e sicurezza. 


### Trasparenza
I sistemi di IA dovrebbero essere comprensibili. Una componente fondamentale della trasparenza consiste nello spiegare il comportamento dei sistemi di IA e dei loro componenti. Per comprendere meglio i sistemi di IA, le parti interessate devono capire come e perché funzionano, così da poter individuare potenziali problemi di prestazioni, questioni di sicurezza e privacy, pregiudizi, pratiche di esclusione o risultati involontari. Crediamo inoltre che chi utilizza i sistemi di IA debba dichiarare con sincerità e trasparenza quando, perché e come sceglie di usarli, oltre a illustrarne i limiti. Per esempio, se una banca utilizza un sistema di IA per supportare le decisioni sui prestiti ai clienti, è importante esaminare i risultati e capire quali dati influenzano le raccomandazioni del sistema. I governi stanno iniziando a regolamentare l’IA nei diversi settori, quindi data scientist e organizzazioni devono spiegare se un sistema di IA soddisfa i requisiti normativi, soprattutto quando produce risultati indesiderati. 

> [🎥 Fai clic qui per guardare un video: Trasparenza nell’IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Poiché i sistemi di IA sono molto complessi, è difficile capire come funzionano e interpretarne i risultati. 
- Questa mancanza di comprensione influisce sul modo in cui questi sistemi vengono gestiti, messi in operatività e documentati. 
- Soprattutto, questa mancanza di comprensione influisce sulle decisioni prese sulla base dei risultati prodotti da questi sistemi. 

### Responsabilità 
 
Chi progetta e implementa sistemi di IA deve rispondere del loro funzionamento. La responsabilità è particolarmente cruciale per le tecnologie usate in contesti sensibili, come il riconoscimento facciale. Di recente è cresciuta la domanda di tecnologie di riconoscimento facciale, soprattutto da parte delle forze dell’ordine, che ne vedono il potenziale in applicazioni come la ricerca di bambini scomparsi. Tuttavia, un governo potrebbe usare queste tecnologie per mettere a rischio le libertà fondamentali dei cittadini, ad esempio consentendo la sorveglianza continua di determinate persone. Per questo, data scientist e organizzazioni devono essere responsabili dell’impatto dei propri sistemi di IA sulle persone e sulla società.

[![Un importante ricercatore di IA mette in guardia dalla sorveglianza di massa tramite il riconoscimento facciale](../../../../translated_images/it/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Fai clic sull’immagine qui sopra per guardare un video: Allarme sulla sorveglianza di massa tramite il riconoscimento facciale 

In definitiva, una delle domande più importanti per la nostra generazione, la prima a introdurre l’IA nella società, è come garantire che i computer restino responsabili nei confronti delle persone e che chi li progetta risponda del proprio operato nei confronti di tutti gli altri.

## Valutazione dell’impatto 

Prima di addestrare un modello di machine learning, è importante condurre una valutazione dell’impatto per comprendere lo scopo del sistema di IA, l’uso previsto, il contesto in cui verrà implementato e chi interagirà con il sistema. Queste informazioni sono utili a chi esamina il sistema(e) a chi lo testa, per sapere quali fattori considerare quando individua i potenziali rischi e le conseguenze previste.

Di seguito sono indicati gli ambiti da considerare durante una valutazione dell’impatto:

* **Impatto negativo sulle persone**.  È fondamentale conoscere eventuali restrizioni o requisiti, usi non supportati o limiti noti che ostacolano le prestazioni del sistema, per assicurarsi che non venga utilizzato in modo da causare danni alle persone.
* **Requisiti dei dati**.  Comprendere come e dove il sistema utilizzerà i dati consente a chi lo esamina di individuare eventuali requisiti dei dati da tenere presenti (ad es., le normative sui dati GDPR o HIPAA). Inoltre, occorre verificare che la provenienza o la quantità dei dati sia adeguata all’addestramento.
* **Riepilogo dell’impatto**.  Raccogli un elenco dei potenziali danni che potrebbero derivare dall’uso del sistema. Durante tutto il ciclo di vita del machine learning, verifica se i problemi individuati vengono mitigati o risolti.
* **Obiettivi applicabili** per ciascuno dei sei principi fondamentali. Valuta se gli obiettivi di ciascun principio sono raggiunti e se vi sono lacune.


## Debugging con l’IA responsabile  

Come per il debugging di un’applicazione software, anche il debugging di un sistema di IA è un processo necessario per individuare e risolvere i problemi del sistema. Molti fattori possono far sì che un modello non funzioni come previsto o in modo responsabile. La maggior parte delle metriche tradizionali di prestazione dei modelli sono aggregati quantitativi delle prestazioni e non bastano ad analizzare in che modo un modello violi i principi dell’IA responsabile. Inoltre, un modello di machine learning è una scatola nera: è difficile capire cosa determina i suoi risultati o spiegarne gli errori. Più avanti nel corso, impareremo a utilizzare il dashboard di IA responsabile per facilitare il debugging dei sistemi di IA. Il dashboard offre a data scientist e sviluppatori di IA uno strumento completo per svolgere le seguenti attività:

* **Analisi degli errori**.  Individuare la distribuzione degli errori del modello che può influire sull’equità o sull’affidabilità del sistema.
* **Panoramica del modello**. Individuare le disparità nelle prestazioni del modello tra diversi gruppi di dati.
* **Analisi dei dati**.  Comprendere la distribuzione dei dati e individuare eventuali pregiudizi nei dati che potrebbero causare problemi di equità, inclusività e affidabilità.
* **Interpretabilità del modello**. Comprendere cosa influisce sulle previsioni del modello. Questo aiuta a spiegarne il comportamento, un aspetto importante per la trasparenza e la responsabilità.


## 🚀 Sfida 
 
Per evitare che si verifichino danni fin dall’inizio, dovremmo: 

- coinvolgere nei progetti persone con esperienze e punti di vista diversi 
- investire in set di dati che rispecchino la diversità della nostra società 
- sviluppare metodi migliori da applicare durante tutto il ciclo di vita del machine learning per rilevare e correggere i problemi di IA irresponsabile quando si verificano 

Pensa a situazioni reali in cui l’inaffidabilità di un modello è evidente durante la sua creazione e il suo utilizzo. Cos’altro dovremmo considerare? 

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Ripasso e studio individuale 
 
In questa lezione hai appreso alcuni concetti di base sull’equità e l’iniquità nel machine learning.  
 
Guarda questo workshop per approfondire gli argomenti: 

- Verso un’IA responsabile: trasformare i principi in pratica, di Besmira Nushi, Mehrnoosh Sameki e Amit Sharma

[![Responsible AI Toolbox: un framework open source per sviluppare un'IA responsabile](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Fai clic sull'immagine qui sopra per guardare un video: RAI Toolbox: un framework open source per sviluppare un'IA responsabile, di Besmira Nushi, Mehrnoosh Sameki e Amit Sharma

Leggi anche: 

- Centro risorse Microsoft per l'IA responsabile: [Risorse sull'IA responsabile – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Gruppo di ricerca FATE di Microsoft: [FATE: equità, responsabilità, trasparenza ed etica nell'IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Repository GitHub di Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Leggi gli strumenti di Azure Machine Learning per garantire l'equità:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Compito

[Esplora RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->