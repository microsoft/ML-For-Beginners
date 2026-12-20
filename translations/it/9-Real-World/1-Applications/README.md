# Postscript: il machine learning nel mondo reale


![Riepilogo del machine learning nel mondo reale in uno sketchnote](../../../../translated_images/it/ml-realworld.26ee274671615577.webp)
> Sketchnote di [Tomomi Imura](https://www.twitter.com/girlie_mac)

In questo programma hai imparato molti modi per preparare i dati per l’addestramento e creare modelli di machine learning. Hai realizzato una serie di modelli classici di regressione, clustering, classificazione, elaborazione del linguaggio naturale e serie temporali. Congratulazioni! Ora forse ti starai chiedendo a cosa serva tutto questo... quali sono le applicazioni reali di questi modelli?

Sebbene l’IA, che di solito si avvale del deep learning, abbia suscitato molto interesse nel settore, i modelli classici di machine learning hanno ancora applicazioni preziose. Potresti persino utilizzarne alcune già oggi! In questa lezione esplorerai come otto diversi settori e ambiti disciplinari utilizzano questi tipi di modelli per rendere le proprie applicazioni più efficienti, affidabili, intelligenti e utili per gli utenti.

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finanza

Il settore finanziario offre molte opportunità per il machine learning. Molti problemi in quest’area si prestano a essere modellati e risolti utilizzando il ML.

### Rilevamento delle frodi con carte di credito

Abbiamo imparato a conoscere il [clustering k-means](../../5-Clustering/2-K-Means/README.md) all’inizio del corso, ma come si può utilizzare per risolvere problemi legati alle frodi con carte di credito?

Il clustering k-means è utile in una tecnica di rilevamento delle frodi con carte di credito chiamata **rilevamento degli outlier**. Gli outlier, o le deviazioni nelle osservazioni di un insieme di dati, possono indicarci se una carta di credito viene usata normalmente o se sta succedendo qualcosa di insolito. Come illustrato nell’articolo collegato qui sotto, è possibile ordinare i dati delle carte di credito usando un algoritmo di clustering k-means e assegnare ogni transazione a un cluster in base a quanto sembra essere anomala. È quindi possibile valutare i cluster più rischiosi per distinguere le transazioni fraudolente da quelle legittime.
[Riferimento](https://ijariie.com/manuscript/4783)

### Gestione patrimoniale

Nella gestione patrimoniale, una persona o un’azienda gestisce gli investimenti per conto dei propri clienti. Il suo compito è preservare e accrescere il patrimonio nel lungo periodo, quindi è essenziale scegliere investimenti che offrano buoni rendimenti.

Un modo per valutare le prestazioni di un particolare investimento consiste nell’utilizzare la regressione statistica. [La regressione lineare](../../2-Regression/1-Tools/README.md) è uno strumento prezioso per capire come si comporta un fondo rispetto a un benchmark. Possiamo anche dedurre se i risultati della regressione sono statisticamente significativi e in che misura potrebbero influire sugli investimenti di un cliente. È inoltre possibile ampliare l’analisi con la regressione multipla, che consente di tenere conto di ulteriori fattori di rischio. Per vedere un esempio di come funzionerebbe con un fondo specifico, consulta l’articolo qui sotto sulla valutazione delle prestazioni dei fondi tramite la regressione.
[Riferimento](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Istruzione

Anche il settore dell’istruzione è un ambito molto interessante per le applicazioni del ML. Ci sono problemi interessanti da affrontare, come rilevare gli imbrogli durante test o compiti e gestire eventuali distorsioni, intenzionali o meno, nel processo di correzione.

### Previsione del comportamento degli studenti

[Coursera](https://www.coursera.org/), un fornitore di corsi online aperti, ha un ottimo blog tecnico in cui illustra molte decisioni ingegneristiche. In questo caso di studio, hanno tracciato una retta di regressione per cercare di individuare eventuali correlazioni tra un punteggio NPS basso (Net Promoter Score) e la permanenza al corso o il suo abbandono.
[Riferimento](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Riduzione delle distorsioni

[Grammarly](https://grammarly.com), un assistente di scrittura che corregge gli errori ortografici e grammaticali, utilizza sofisticati [sistemi di elaborazione del linguaggio naturale](../../6-NLP/README.md) nei suoi prodotti. Nel loro blog tecnico hanno pubblicato un interessante caso di studio su come hanno affrontato le distorsioni di genere nel machine learning, di cui hai imparato nella nostra [lezione introduttiva sull’equità](../../1-Introduction/3-fairness/README.md).
[Riferimento](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Commercio al dettaglio

Il settore del commercio al dettaglio può sicuramente trarre vantaggio dal ML, per qualsiasi cosa, dal miglioramento del percorso del cliente alla gestione ottimale delle scorte.

### Personalizzazione del percorso del cliente

Per Wayfair, un’azienda che vende articoli per la casa come mobili, aiutare i clienti a trovare i prodotti giusti per i loro gusti e le loro esigenze è fondamentale. In questo articolo, gli ingegneri dell’azienda descrivono come utilizzano il ML e l’NLP per «mostrare ai clienti i risultati giusti». In particolare, il loro Query Intent Engine è stato progettato per utilizzare l’estrazione di entità, l’addestramento di classificatori, l’estrazione di attributi e opinioni e l’etichettatura del sentiment nelle recensioni dei clienti. È un classico esempio di utilizzo dell’NLP nel commercio online.
[Riferimento](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Gestione delle scorte

Aziende innovative e agili come [StitchFix](https://stitchfix.com), un servizio in abbonamento che spedisce vestiti ai consumatori, fanno ampio affidamento sul ML per le raccomandazioni e la gestione delle scorte. I team di stilisti collaborano infatti con quelli di merchandising: «Uno dei nostri data scientist ha sperimentato con un algoritmo genetico e lo ha applicato all’abbigliamento per prevedere quale capo d’abbigliamento, ancora inesistente, avrebbe avuto successo. Lo abbiamo presentato al team di merchandising e ora possono usarlo come strumento».
[Riferimento](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Assistenza sanitaria

Il settore sanitario può sfruttare il ML per ottimizzare le attività di ricerca e affrontare problemi logistici, come i nuovi ricoveri dei pazienti o la prevenzione della diffusione delle malattie.

### Gestione degli studi clinici

La tossicità negli studi clinici è una preoccupazione importante per le aziende farmaceutiche. Quanta tossicità è tollerabile? In questo studio, l’analisi di vari metodi di sperimentazione clinica ha portato allo sviluppo di un nuovo approccio per prevedere la probabilità degli esiti degli studi clinici. In particolare, è stato possibile utilizzare una foresta casuale per creare un [classificatore](../../4-Classification/README.md) in grado di distinguere tra gruppi di farmaci.
[Riferimento](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Gestione dei riammissioni ospedaliere

Le cure ospedaliere sono costose, soprattutto quando i pazienti devono essere ricoverati di nuovo. Questo articolo parla di un’azienda che utilizza il ML per prevedere il rischio di riammissione usando algoritmi di [clustering](../../5-Clustering/README.md) . Questi cluster aiutano gli analisti a «individuare gruppi di riammissioni che potrebbero avere una causa comune».
[Riferimento](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Gestione delle malattie

Durante la pandemia di COVID-19, i ricercatori hanno confrontato i modelli SIR, di regressione lineare, a funzione logistica e ARIMA per prevedere i casi.
[Riferimento](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ecologia e tecnologie verdi

La natura e l’ecologia comprendono molti sistemi delicati, in cui entrano in gioco le interazioni tra animali e ambiente. È importante poter misurare questi sistemi con precisione e intervenire in modo adeguato quando succede qualcosa, come un incendio boschivo o un calo della popolazione animale.

### Gestione forestale

Hai imparato a conoscere il [Reinforcement Learning](../../8-Reinforcement/README.md) nelle lezioni precedenti. Può essere molto utile per cercare di prevedere i fenomeni naturali. In particolare, può servire a monitorare problemi ecologici come gli incendi boschivi e la diffusione di specie invasive. In Canada, un gruppo di ricercatori ha utilizzato il Reinforcement Learning per creare modelli delle dinamiche degli incendi boschivi a partire da immagini satellitari. Grazie a un innovativo «processo di propagazione spaziale (SSP)», hanno concepito l’incendio boschivo come «l’agente presente in ogni cella del territorio». «In qualsiasi momento, l’incendio può scegliere di propagarsi dalla propria posizione verso nord, sud, est o ovest, oppure di non propagarsi.

Questo approccio ribalta la configurazione abituale del RL, poiché la dinamica del corrispondente processo decisionale di Markov (MDP) è una funzione nota per la propagazione immediata degli incendi boschivi». Scopri di più sugli algoritmi classici utilizzati da questo gruppo consultando il link qui sotto.
[Riferimento](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Rilevamento dei movimenti degli animali

Anche se il deep learning ha rivoluzionato il monitoraggio visivo dei movimenti degli animali (puoi creare il tuo [tracker per orsi polari](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) qui), il ML classico ha ancora un ruolo in questo ambito.

I sensori per monitorare i movimenti degli animali da fattoria e l’IoT sfruttano questo tipo di elaborazione visiva, ma tecniche di ML più semplici sono utili per preelaborare i dati. Per esempio, in questo articolo, le posture delle pecore sono state monitorate e analizzate con vari algoritmi di classificazione. Forse riconoscerai la curva ROC a pagina 335.
[Riferimento](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Gestione dell’energia
  
Nelle lezioni sulla [previsione delle serie temporali](../../7-TimeSeries/README.md), abbiamo citato il concetto di parcheggi intelligenti per generare entrate per una città comprendendo domanda e offerta. Questo articolo spiega nel dettaglio come il clustering, la regressione e la previsione delle serie temporali siano stati combinati per aiutare a prevedere i consumi energetici futuri in Irlanda sulla base dei contatori intelligenti.
[Riferimento](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Assicurazioni

Il settore assicurativo è un altro ambito che usa il ML per costruire e ottimizzare modelli finanziari e attuariali sostenibili. 

### Gestione della volatilità

MetLife, una compagnia di assicurazioni sulla vita, illustra apertamente come analizza e riduce la volatilità nei propri modelli finanziari. In questo articolo noterai visualizzazioni di classificazioni binarie e ordinali. Scoprirai anche visualizzazioni di previsioni.
[Riferimento](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (copia archiviata)

## 🎨 Arti, cultura e letteratura

Nel campo delle arti, per esempio nel giornalismo, ci sono molti problemi interessanti. La rilevazione delle notizie false è un problema enorme, poiché è stato dimostrato che può influenzare l’opinione pubblica e persino far crollare le democrazie. Anche i musei possono trarre vantaggio dal ML, che può essere impiegato per trovare collegamenti tra i reperti o pianificare le risorse.

### Rilevamento delle notizie false

Oggi la rilevazione delle notizie false è diventata una lotta senza fine tra chi le crea e chi cerca di individuarle. In questo articolo, i ricercatori suggeriscono di testare un sistema che combini diverse tecniche di ML che abbiamo studiato e di distribuire il modello migliore: «Il sistema si basa sull’elaborazione del linguaggio naturale per estrarre caratteristiche dai dati; queste caratteristiche vengono poi usate per addestrare classificatori di machine learning come Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)e Logistic Regression(LR)."
[Riferimento](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Questo articolo mostra come la combinazione di diversi ambiti del ML possa produrre risultati interessanti, utili a impedire che le notizie false si diffondano e causino danni reali; in questo caso, il fattore scatenante è stata la diffusione di voci sulle cure per il COVID, che ha provocato violenze di massa.

### ML nei musei

I musei sono alle soglie di una rivoluzione dell’IA, in cui catalogare e digitalizzare le collezioni e trovare collegamenti tra i reperti diventa sempre più facile grazie ai progressi tecnologici. Progetti come [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) contribuiscono a svelare i segreti di collezioni inaccessibili come gli Archivi Vaticani. Ma anche l’aspetto gestionale dei musei può trarre vantaggio dai modelli di ML.

Per esempio, l’Art Institute of Chicago ha creato modelli per prevedere a quali eventi il pubblico è interessato e quando vi parteciperà. L’obiettivo è offrire esperienze personalizzate e ottimizzate a ogni visita al museo. «Nell’anno fiscale 2017, il modello ha previsto presenze e ingressi con una precisione del 99%, afferma Andrew Simnick, vicepresidente senior dell’Art Institute».
[Riferimento](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentazione dei clienti

Le strategie di marketing più efficaci si rivolgono ai clienti in modi diversi, sulla base di vari raggruppamenti. L’analisi dei cluster può aiutare a individuare gruppi di clienti a cui rivolgere campagne più mirate. Scopri di più in questa [panoramica dell’analisi dei cluster nel marketing](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Sfida

Individua un altro settore che trae vantaggio da alcune delle tecniche apprese in questo programma e scopri come utilizza il ML.

## [Quiz post-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Ripasso e studio autonomo

Il team di data science di Wayfair ha realizzato diversi video interessanti sull’uso del ML in azienda. Vale la pena [darci un’occhiata](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Compito

[Una caccia al tesoro sul ML](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->