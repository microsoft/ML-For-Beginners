# Creare soluzioni di machine learning con un'IA responsabile
 
![Riepilogo dell'IA responsabile nel machine learning sotto forma di sketchnote](../../../../translated_images/it/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote di [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz preliminare](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Introduzione

In questo percorso didattico, inizierai a scoprire come il machine learning influisce, e può influire, sulla nostra vita quotidiana. Già oggi, sistemi e modelli intervengono nelle decisioni di tutti i giorni, ad esempio nelle diagnosi mediche, nell'approvazione di prestiti o nell'individuazione di frodi. È quindi importante che questi modelli funzionino bene e producano risultati affidabili. Come qualsiasi applicazione software, i sistemi di IA possono non soddisfare le aspettative o produrre risultati indesiderati. Per questo è essenziale saper comprendere e spiegare il comportamento di un modello di IA. 

Immagina cosa può accadere se i dati usati per creare questi modelli non includono determinati gruppi demografici, ad esempio in base a razza, genere, orientamento politico o religione, oppure li rappresentano in misura sproporzionata. E se i risultati del modello fossero interpretati in modo da favorire alcuni gruppi demografici? Quali conseguenze avrebbe questo per l'applicazione? Inoltre, cosa succede quando il modello produce un risultato avverso e danneggia le persone? Chi è responsabile del comportamento dei sistemi di IA? Sono alcune delle domande che esploreremo in questo percorso didattico. 

In questa lezione: 

- Comprenderai l'importanza dell'equità nel machine learning e i danni che possono derivare dalla sua mancanza.
- Imparerai a esplorare valori anomali e scenari insoliti per garantire affidabilità e sicurezza
- Capirai la necessità di dare a tutti gli strumenti per partecipare, progettando sistemi inclusivi
- Esplorerai quanto sia fondamentale proteggere la privacy e la sicurezza dei dati e delle persone
- Vedrai l'importanza di adottare un approccio a scatola trasparente per spiegare il comportamento dei modelli di IA
- Scoprirai quanto sia essenziale la responsabilità per creare fiducia nei sistemi di IA

## Prerequisiti

Come prerequisito, segui il percorso formativo "Principi di IA responsabile" e guarda il video qui sotto sull'argomento:

Scopri di più sull'IA responsabile seguendo questo [percorso formativo](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![L'approccio di Microsoft all'IA responsabile](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Fai clic sull'immagine sopra per guardare il video: L'approccio di Microsoft all'IA responsabile

## Equità

I sistemi di IA dovrebbero trattare tutti in modo equo ed evitare di avere effetti diversi su gruppi di persone simili. Ad esempio, quando forniscono indicazioni su cure mediche, richieste di prestito o assunzioni, dovrebbero formulare le stesse raccomandazioni per chi presenta sintomi, condizioni finanziarie o qualifiche professionali simili. Tutti noi, in quanto esseri umani, portiamo con noi pregiudizi ereditati che influenzano le nostre decisioni e azioni. Questi pregiudizi possono essere presenti nei dati usati per addestrare i sistemi di IA. Talvolta, questa distorsione può verificarsi involontariamente. Spesso è difficile rendersi conto consapevolmente di introdurre pregiudizi nei dati. 

**“L'iniquità”** comprende gli effetti negativi, o “danni”, per un gruppo di persone, ad esempio quelle definite in base a razza, genere, età o disabilità. I principali danni legati all'equità possono essere classificati come segue: 

- **Assegnazione**, se, ad esempio, si favorisce un genere o un'etnia rispetto a un altro.
- **Qualità del servizio**. Se si addestrano i dati per uno scenario specifico, ma la realtà è molto più complessa, il servizio avrà prestazioni scadenti. Ad esempio, un dispenser di sapone che non riusciva a rilevare le persone con la pelle scura. [Riferimento](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Denigrazione**. Criticare e definire ingiustamente qualcosa o qualcuno. Ad esempio, una tecnologia di etichettatura delle immagini ha tristemente classificato in modo errato le immagini di persone con la pelle scura, identificandole come gorilla.
- **Rappresentazione eccessiva o insufficiente**. L'idea è che un determinato gruppo non sia presente in una certa professione e che qualsiasi servizio o funzione che continui a promuovere questa situazione contribuisca a causare danni.
- **Stereotipizzazione**. Associare un determinato gruppo ad attributi prestabiliti. Ad esempio, un sistema di traduzione tra inglese e turco può commettere errori a causa di parole associate a stereotipi di genere.

![traduzione in turco](../../../../translated_images/it/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> traduzione in turco

![traduzione di ritorno in inglese](../../../../translated_images/it/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> traduzione di ritorno in inglese

Quando progettiamo e testiamo sistemi di IA, dobbiamo assicurarci che siano equi e non siano programmati per prendere decisioni distorte o discriminatorie, cosa che è vietata anche agli esseri umani. Garantire l'equità nell'IA e nel machine learning resta una complessa sfida sociotecnica. 

### Affidabilità e sicurezza

Per creare fiducia, i sistemi di IA devono essere affidabili, sicuri e coerenti in condizioni normali e impreviste. È importante sapere come si comporteranno in diverse situazioni, soprattutto in quelle anomale. Nello sviluppo di soluzioni di IA, è necessario concentrarsi in modo significativo sulla gestione di un'ampia varietà di circostanze che potrebbero presentarsi. Ad esempio, un'auto a guida autonoma deve dare la massima priorità alla sicurezza delle persone. Di conseguenza, l'IA che la controlla deve tenere conto di tutti i possibili scenari che l'auto potrebbe incontrare, come la notte, i temporali o le bufere di neve, i bambini che attraversano la strada, gli animali domestici, i lavori stradali e così via. La capacità di un sistema di IA di gestire in modo affidabile e sicuro un'ampia gamma di condizioni riflette il livello di previsione messo in atto dal data scientist o dallo sviluppatore di IA durante la progettazione o il test del sistema.  

> [🎥 Fai clic qui per guardare un video: Affidabilità e sicurezza nell'IA](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inclusività

I sistemi di IA dovrebbero essere progettati per coinvolgere e dare potere a tutti. Durante la progettazione e l'implementazione dei sistemi di IA, i data scientist e gli sviluppatori di IA individuano e affrontano i potenziali ostacoli che potrebbero escludere involontariamente alcune persone. Ad esempio, nel mondo ci sono un miliardo di persone con disabilità. Grazie ai progressi dell'IA, nella vita quotidiana possono accedere più facilmente a un'ampia gamma di informazioni e opportunità. Rimuovere gli ostacoli crea opportunità per innovare e sviluppare prodotti di IA che offrano esperienze migliori e siano vantaggiosi per tutti. 

> [🎥 Fai clic qui per guardare un video: Inclusività nell'IA](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Sicurezza e privacy 

I sistemi di IA dovrebbero essere sicuri e rispettare la privacy delle persone. Le persone si fidano meno dei sistemi che mettono a rischio la loro privacy, le loro informazioni o la loro vita. Per addestrare modelli di machine learning, ci affidiamo ai dati per ottenere i migliori risultati. A tal fine, è necessario considerare l'origine e l'integrità dei dati. Ad esempio, i dati sono stati forniti dagli utenti o erano disponibili pubblicamente? Inoltre, quando si lavora con i dati, è fondamentale sviluppare sistemi di IA in grado di proteggere le informazioni riservate e resistere agli attacchi. Man mano che l'IA si diffonde, proteggere la privacy e mettere al sicuro le informazioni personali e aziendali importanti diventa sempre più cruciale e complesso. Le questioni relative alla privacy e alla sicurezza dei dati richiedono un'attenzione particolarmente scrupolosa nell'ambito dell'IA, poiché l'accesso ai dati è essenziale affinché i sistemi di IA possano formulare previsioni e decisioni accurate e informate sulle persone. 

> [🎥 Fai clic qui per guardare un video: Sicurezza nell'IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Come settore, abbiamo compiuto notevoli progressi in materia di privacy e sicurezza, in gran parte grazie a normative come il GDPR (Regolamento generale sulla protezione dei dati). 
- Tuttavia, con i sistemi di IA dobbiamo riconoscere la tensione tra la necessità di raccogliere più dati personali per rendere i sistemi più personalizzati ed efficaci e la tutela della privacy. 
- Proprio come è successo con la nascita dei computer connessi a Internet, stiamo assistendo anche a un forte aumento dei problemi di sicurezza legati all'IA. 
- Allo stesso tempo, abbiamo visto l'IA usata per migliorare la sicurezza. Ad esempio, oggi la maggior parte dei moderni programmi antivirus si basa su euristiche di IA. 
- Dobbiamo assicurarci che i nostri processi di Data Science siano in armonia con le più recenti pratiche in materia di privacy e sicurezza. 


### Trasparenza
I sistemi di IA dovrebbero essere comprensibili. Un aspetto fondamentale della trasparenza consiste nello spiegare il comportamento dei sistemi di IA e dei loro componenti. Per migliorare la comprensione dei sistemi di IA, è necessario che le parti interessate capiscano come e perché funzionano, così da poter individuare potenziali problemi di prestazioni, questioni di sicurezza e privacy, pregiudizi, pratiche escludenti o risultati indesiderati. Crediamo inoltre che chi usa i sistemi di IA debba dichiarare in modo onesto e trasparente quando, perché e come sceglie di utilizzarli, nonché quali sono i limiti dei sistemi impiegati. Ad esempio, se una banca usa un sistema di IA per supportare le decisioni sui prestiti ai consumatori, è importante esaminare i risultati e capire quali dati influenzano le raccomandazioni del sistema. I governi stanno iniziando a regolamentare l'IA in diversi settori, quindi data scientist e organizzazioni devono spiegare se un sistema di IA soddisfa i requisiti normativi, soprattutto quando produce risultati indesiderati. 

> [🎥 Fai clic qui per guardare un video: Trasparenza nell'IA](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Poiché i sistemi di IA sono così complessi, è difficile capire come funzionano e interpretarne i risultati. 
- Questa mancanza di comprensione influisce sul modo in cui questi sistemi vengono gestiti, messi in opera e documentati. 
- Ma, cosa ancora più importante, questa mancanza di comprensione influisce sulle decisioni prese sulla base dei risultati prodotti da questi sistemi. 

### Responsabilità 
 
Chi progetta e implementa sistemi di IA deve rispondere del loro funzionamento. La responsabilità è particolarmente importante per le tecnologie usate in ambiti sensibili, come il riconoscimento facciale. Di recente è cresciuta la domanda di tecnologie di riconoscimento facciale, soprattutto da parte delle forze dell'ordine, che ne intravedono il potenziale per usi come la ricerca di bambini scomparsi. Tuttavia, queste tecnologie potrebbero essere usate da un governo per mettere a rischio le libertà fondamentali dei cittadini, ad esempio consentendo la sorveglianza continua di persone specifiche. Pertanto, data scientist e organizzazioni devono assumersi la responsabilità degli effetti dei propri sistemi di IA sugli individui e sulla società.

[![Un eminente ricercatore di IA mette in guardia dalla sorveglianza di massa tramite il riconoscimento facciale](../../../../translated_images/it/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Fai clic sull'immagine sopra per guardare un video: Allarme per la sorveglianza di massa tramite il riconoscimento facciale 

In definitiva, una delle domande più importanti per la nostra generazione, la prima a portare l'IA nella società, è come garantire che i computer continuino a rispondere alle persone e che chi progetta i computer risponda a tutti gli altri.

## Valutazione dell'impatto 

Prima di addestrare un modello di machine learning, è importante condurre una valutazione dell'impatto per comprenderne lo scopo, l'uso previsto, il contesto in cui verrà implementato e chi interagirà con il sistema. Questi elementi sono utili ai revisori(o) ai collaudatori che valutano il sistema, per sapere quali fattori considerare quando individuano i potenziali rischi e le conseguenze previste.

Di seguito sono elencati gli ambiti da considerare durante una valutazione dell'impatto:

* **Effetti negativi sugli individui**.  È fondamentale conoscere eventuali restrizioni o requisiti, usi non supportati o limiti noti che ostacolano le prestazioni del sistema, per assicurarsi che non venga usato in modo da causare danni alle persone.
* **Requisiti dei dati**.  Capire come e dove il sistema utilizzerà i dati consente ai revisori di individuare i requisiti dei dati da tenere presenti (ad esempio, le normative sui dati GDPR o HIPAA). Inoltre, occorre verificare se la fonte e la quantità dei dati siano sufficienti per l'addestramento.
* **Riepilogo dell'impatto**.  Raccogliere un elenco dei potenziali danni che potrebbero derivare dall'uso del sistema. Durante tutto il ciclo di vita del machine learning, verificare che i problemi individuati siano mitigati o affrontati.
* **Obiettivi applicabili** per ciascuno dei sei principi fondamentali. Valutare se gli obiettivi di ciascun principio sono raggiunti e se esistono lacune.


## Debugging con l'IA responsabile  

Come per il debugging di un'applicazione software, il debugging di un sistema di IA è un processo necessario per individuare e risolvere i problemi del sistema. Molti fattori possono impedire a un modello di funzionare come previsto o in modo responsabile. La maggior parte delle metriche tradizionali delle prestazioni dei modelli sono aggregazioni quantitative e non bastano ad analizzare come un modello violi i principi dell'IA responsabile. Inoltre, un modello di machine learning è una scatola nera: è difficile capire cosa determini i suoi risultati o fornire spiegazioni quando commette un errore. Più avanti nel corso, impareremo a usare il dashboard di IA responsabile per facilitare il debugging dei sistemi di IA. Il dashboard offre a data scientist e sviluppatori di IA uno strumento completo per eseguire:

* **Analisi degli errori**.  Per individuare la distribuzione degli errori del modello che può influire sull'equità o sull'affidabilità del sistema.
* **Panoramica del modello**. Per individuare le disparità nelle prestazioni del modello tra diversi gruppi di dati.
* **Analisi dei dati**.  Per comprendere la distribuzione dei dati e individuare eventuali pregiudizi che potrebbero causare problemi di equità, inclusività e affidabilità.
* **Interpretabilità del modello**. Per capire cosa influisce sulle previsioni del modello. Ciò aiuta a spiegarne il comportamento, un aspetto importante per la trasparenza e la responsabilità.


## 🚀 Sfida 
 
Per evitare che si verifichino danni fin dall'inizio, dovremmo: 

- riunire persone con background e prospettive diverse nei team che lavorano ai sistemi 
- investire in set di dati che rispecchino la diversità della nostra società 
- sviluppare metodi migliori da applicare durante tutto il ciclo di vita del machine learning per individuare e correggere i casi di IA irresponsabile 

Pensa a scenari di vita reale in cui l'inaffidabilità di un modello è evidente durante la sua creazione e il suo utilizzo. Cos'altro dovremmo considerare? 

## [Quiz finale](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Ripasso e studio autonomo 
 
In questa lezione hai appreso alcuni concetti fondamentali di equità e iniquità nel machine learning.  
 
Guarda questo workshop per approfondire gli argomenti: 

- Verso un'IA responsabile: trasformare i principi in pratica, di Besmira Nushi, Mehrnoosh Sameki e Amit Sharma

[![Responsible AI Toolbox: un framework open source per creare un'IA responsabile](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Fai clic sull'immagine qui sopra per guardare un video: RAI Toolbox: un framework open source per creare un'IA responsabile, di Besmira Nushi, Mehrnoosh Sameki e Amit Sharma

Leggi anche: 

- Centro risorse RAI di Microsoft: [Risorse per un'IA responsabile – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Gruppo di ricerca FATE di Microsoft: [FATE: equità, responsabilità, trasparenza ed etica nell'IA - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Repository GitHub di Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Scopri gli strumenti di Azure Machine Learning per garantire l'equità:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Esercizio

[Esplora RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->