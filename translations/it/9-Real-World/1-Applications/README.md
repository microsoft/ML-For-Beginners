# Post scriptum: il machine learning nel mondo reale


![Riepilogo del machine learning nel mondo reale in uno sketchnote](../../../../translated_images/it/ml-realworld.26ee274671615577.webp)
> Sketchnote di [Tomomi Imura](https://www.twitter.com/girlie_mac)

In questo programma hai imparato molti modi per preparare i dati per l'addestramento e creare modelli di machine learning. Hai realizzato una serie di modelli classici di regressione, clustering, classificazione, elaborazione del linguaggio naturale e serie temporali. Congratulazioni! Ora forse ti stai chiedendo a cosa serva tutto questo... quali sono le applicazioni reali di questi modelli?

Sebbene l'intelligenza artificiale, che di solito sfrutta il deep learning, abbia suscitato molto interesse nel settore, esistono ancora applicazioni preziose per i modelli classici di machine learning. Potresti persino usare alcune di queste applicazioni già oggi! In questa lezione scoprirai come otto diversi settori e ambiti disciplinari utilizzano questi tipi di modelli per rendere le proprie applicazioni più performanti, affidabili, intelligenti e utili per gli utenti.

## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finanza

Il settore finanziario offre molte opportunità per il machine learning. Molti problemi in quest'area si prestano a essere modellati e risolti con il ML.

### Rilevamento delle frodi con carte di credito

Abbiamo imparato a conoscere il [clustering k-means](../../5-Clustering/2-K-Means/README.md) in precedenza nel corso, ma come si può usare per risolvere problemi legati alle frodi con carte di credito?

Il clustering k-means è utile in una tecnica di rilevamento delle frodi con carte di credito chiamata **rilevamento dei valori anomali**. I valori anomali, o le deviazioni nelle osservazioni di un insieme di dati, possono indicare se una carta di credito viene usata normalmente o se sta accadendo qualcosa di insolito. Come mostrato nell'articolo collegato qui sotto, è possibile ordinare i dati delle carte di credito con un algoritmo di clustering k-means e assegnare ogni transazione a un cluster in base al grado di anomalia. È quindi possibile valutare i cluster più rischiosi per distinguere le transazioni fraudolente da quelle legittime.
[Riferimento](https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf)

### Gestione patrimoniale

Nella gestione patrimoniale, una persona o una società gestisce gli investimenti per conto dei propri clienti. Il suo compito è preservare e accrescere il patrimonio nel lungo periodo, quindi è essenziale scegliere investimenti che offrano buoni rendimenti.

Un modo per valutare la performance di un determinato investimento è usare la regressione statistica. [La regressione lineare](../../2-Regression/1-Tools/README.md) è uno strumento prezioso per capire come si comporta un fondo rispetto a un parametro di riferimento. Possiamo anche dedurre se i risultati della regressione siano statisticamente significativi e quanto inciderebbero sugli investimenti di un cliente. È persino possibile ampliare ulteriormente l'analisi usando la regressione multipla, che permette di tenere conto di ulteriori fattori di rischio. Per un esempio di come potrebbe funzionare per un fondo specifico, consulta l'articolo qui sotto sulla valutazione della performance dei fondi tramite la regressione.
[Riferimento](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Istruzione

Anche il settore dell'istruzione è un ambito molto interessante in cui applicare il ML. Ci sono problemi interessanti da affrontare, come individuare gli imbrogli durante i test o nei temi, oppure gestire i pregiudizi, intenzionali o meno, nel processo di valutazione.

### Previsione del comportamento degli studenti

[Coursera](https://coursera.com), una piattaforma online che offre corsi aperti, ha un ottimo blog tecnico in cui si discutono molte scelte ingegneristiche. In questo caso di studio, hanno tracciato una retta di regressione per cercare di esplorare l'eventuale correlazione tra un punteggio NPS basso (Net Promoter Score) e la permanenza o l'abbandono del corso.
[Riferimento](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Riduzione dei pregiudizi

[Grammarly](https://grammarly.com), un assistente di scrittura che corregge gli errori di ortografia e grammatica, utilizza sofisticati [sistemi di elaborazione del linguaggio naturale](../../6-NLP/README.md) nei suoi prodotti. Nel suo blog tecnico ha pubblicato un interessante caso di studio su come ha affrontato i pregiudizi di genere nel machine learning, di cui hai imparato nella nostra [lezione introduttiva sull'equità](../../1-Introduction/3-fairness/README.md).
[Riferimento](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Commercio al dettaglio

Il settore del commercio al dettaglio può trarre sicuramente vantaggio dall'uso del ML, sia per creare un'esperienza migliore per i clienti sia per ottimizzare le scorte.

### Personalizzazione dell'esperienza del cliente

Per Wayfair, un'azienda che vende articoli per la casa come mobili, aiutare i clienti a trovare i prodotti più adatti ai loro gusti e alle loro esigenze è fondamentale. In questo articolo, gli ingegneri dell'azienda descrivono come usano il ML e l'NLP per «mostrare ai clienti i risultati più pertinenti». In particolare, il loro Query Intent Engine è stato realizzato per utilizzare l'estrazione di entità, l'addestramento di classificatori, l'estrazione di attributi e opinioni e l'analisi del sentiment nelle recensioni dei clienti. È un classico esempio di come funziona l'NLP nel commercio online.
[Riferimento](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Gestione delle scorte

Aziende innovative e agili come [StitchFix](https://stitchfix.com), un servizio che invia capi d'abbigliamento ai consumatori, si affidano molto al ML per i consigli e la gestione delle scorte. I loro team di stilisti collaborano infatti con i team di merchandising: «Uno dei nostri data scientist ha sperimentato un algoritmo genetico e lo ha applicato all'abbigliamento per prevedere quale capo d'abbigliamento, ancora inesistente, avrebbe avuto successo. Abbiamo presentato il risultato al team di merchandising, che ora può usarlo come strumento».
[Riferimento](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Assistenza sanitaria

Il settore sanitario può sfruttare il ML per ottimizzare le attività di ricerca e anche per affrontare problemi logistici, come i nuovi ricoveri dei pazienti o il contenimento della diffusione delle malattie.

### Gestione degli studi clinici

La tossicità negli studi clinici è una preoccupazione importante per le aziende farmaceutiche. Qual è il livello di tossicità tollerabile? In questo studio, l'analisi di vari metodi per gli studi clinici ha portato allo sviluppo di un nuovo approccio per prevederne i possibili esiti. In particolare, è stato possibile usare le foreste casuali per creare un [classificatore](../../4-Classification/README.md) in grado di distinguere tra gruppi di farmaci.
[Riferimento](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Gestione dei riammissioni ospedaliere

Le cure ospedaliere sono costose, soprattutto quando i pazienti devono essere ricoverati di nuovo. Questo articolo parla di un'azienda che usa il ML per prevedere il rischio di riammissione tramite algoritmi di [clustering](../../5-Clustering/README.md) . Questi cluster aiutano gli analisti a «individuare gruppi di riammissioni che potrebbero avere una causa comune».
[Riferimento](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Gestione delle malattie

La recente pandemia ha messo in luce il modo in cui il machine learning può contribuire a fermare la diffusione delle malattie. In questo articolo riconoscerai l'uso di ARIMA, curve logistiche, regressione lineare e SARIMA. «Questo lavoro mira a calcolare il tasso di diffusione del virus e quindi a prevedere i decessi, le guarigioni e i casi confermati, in modo da aiutarci a prepararci meglio e a sopravvivere».
[Riferimento](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7979218/)

## 🌲 Ecologia e tecnologie verdi

La natura e l'ecologia comprendono molti sistemi delicati, nei quali l'interazione tra animali e ambiente è centrale. È importante poter misurare questi sistemi con precisione e intervenire nel modo appropriato quando accade qualcosa, come un incendio boschivo o un calo della popolazione animale.

### Gestione delle foreste

Hai imparato a conoscere il [Reinforcement Learning](../../8-Reinforcement/README.md) nelle lezioni precedenti. Può essere molto utile per cercare di prevedere i fenomeni naturali. In particolare, può essere usato per monitorare problemi ecologici come gli incendi boschivi e la diffusione di specie invasive. In Canada, un gruppo di ricercatori ha usato il Reinforcement Learning per creare modelli delle dinamiche degli incendi boschivi a partire da immagini satellitari. Con un innovativo «processo di diffusione spaziale (SSP)», hanno immaginato l'incendio boschivo come «l'agente presente in ogni cella del paesaggio». «L'insieme delle azioni che l'incendio può compiere da una posizione in qualsiasi momento comprende propagarsi verso nord, sud, est o ovest, oppure non propagarsi affatto».

Questo approccio capovolge la configurazione abituale del RL, poiché le dinamiche del corrispondente processo decisionale di Markov (MDP) sono una funzione nota della propagazione immediata degli incendi boschivi». Scopri di più sugli algoritmi classici usati da questo gruppo al link qui sotto.
[Riferimento](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Rilevamento dei movimenti degli animali

Sebbene il deep learning abbia rivoluzionato il tracciamento visivo dei movimenti degli animali (puoi creare il tuo [localizzatore di orsi polari](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) qui), il ML classico continua ad avere un ruolo in questo ambito.

I sensori per tracciare i movimenti degli animali da allevamento e l'IoT si avvalgono di questo tipo di elaborazione visiva, ma tecniche di ML più semplici sono utili per preelaborare i dati. Per esempio, in questo articolo le posture delle pecore sono state monitorate e analizzate con vari algoritmi di classificazione. Potresti riconoscere la curva ROC a pagina 335.
[Riferimento](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Gestione dell'energia
  
Nelle nostre lezioni sulla [previsione delle serie temporali](../../7-TimeSeries/README.md), abbiamo introdotto il concetto di parchimetri intelligenti per generare entrate per una città sulla base della domanda e dell'offerta. Questo articolo spiega nel dettaglio come il clustering, la regressione e la previsione delle serie temporali siano stati combinati per aiutare a prevedere il consumo energetico futuro in Irlanda, sulla base dei contatori intelligenti.
[Riferimento](https://www-cdn.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Assicurazioni

Il settore assicurativo è un altro ambito che usa il ML per costruire e ottimizzare modelli finanziari e attuariali sostenibili. 

### Gestione della volatilità

MetLife, una compagnia di assicurazioni sulla vita, spiega apertamente come analizza e mitiga la volatilità nei propri modelli finanziari. In questo articolo noterai visualizzazioni della classificazione binaria e ordinale. Scoprirai anche visualizzazioni di previsioni.
[Riferimento](https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf)

## 🎨 Arti, cultura e letteratura

Nel settore artistico, per esempio nel giornalismo, ci sono molti problemi interessanti. Individuare le notizie false è una sfida enorme, poiché è stato dimostrato che possono influenzare l'opinione delle persone e persino far crollare le democrazie. Anche i musei possono trarre vantaggio dall'uso del ML, per trovare collegamenti tra i reperti o pianificare le risorse.

### Rilevamento delle notizie false

Nel panorama mediatico odierno, individuare le notizie false è diventato un gioco del gatto e del topo. In questo articolo, i ricercatori suggeriscono di testare un sistema che combini diverse tecniche di ML studiate e di distribuire il modello migliore: «Questo sistema si basa sull'elaborazione del linguaggio naturale per estrarre caratteristiche dai dati; queste vengono poi usate per addestrare classificatori di machine learning come Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)e Logistic Regression(LR)."
[Riferimento](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Questo articolo mostra come combinare diversi ambiti del ML possa produrre risultati interessanti, in grado di contribuire a fermare la diffusione delle notizie false e i danni concreti che provocano; in questo caso, l'impulso è arrivato dalla diffusione di voci sulle cure per il COVID che hanno istigato violenze di massa.

### ML nei musei

I musei sono alle soglie di una rivoluzione dell'intelligenza artificiale: con il progresso tecnologico, catalogare e digitalizzare le collezioni e trovare collegamenti tra i reperti diventa sempre più facile. Progetti come [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) contribuiscono a svelare i misteri di collezioni inaccessibili come gli Archivi Vaticani. Ma anche l'aspetto gestionale dei musei può trarre vantaggio dai modelli di ML.

Per esempio, l'Art Institute of Chicago ha realizzato modelli per prevedere quali sono gli interessi del pubblico e quando visiterà le mostre. L'obiettivo è creare esperienze di visita personalizzate e ottimizzate a ogni visita dell'utente al museo. «Nell'anno fiscale 2017, il modello ha previsto le presenze e gli ingressi con una precisione del 99%, afferma Andrew Simnick, vicepresidente senior dell'Art Institute».
[Riferimento](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentazione dei clienti

Le strategie di marketing più efficaci si rivolgono ai clienti in modo diverso, sulla base di vari raggruppamenti. Questo articolo illustra l'uso degli algoritmi di clustering a supporto del marketing differenziato. Il marketing differenziato aiuta le aziende a migliorare la riconoscibilità del marchio, raggiungere più clienti e aumentare i profitti.
[Riferimento](https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/)

## 🚀 Sfida

Individua un altro settore che trae vantaggio da alcune delle tecniche apprese in questo programma e scopri come usa il ML.

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Ripasso e studio autonomo

Il team di data science di Wayfair ha realizzato diversi video interessanti su come usa il ML in azienda. Vale la pena [darci un'occhiata](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Compito

[Una caccia al tesoro sul ML](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->