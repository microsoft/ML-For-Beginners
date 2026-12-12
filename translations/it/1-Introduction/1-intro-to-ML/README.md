# Introduzione all’apprendimento automatico

## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![ML per principianti - Introduzione all’apprendimento automatico per principianti](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Fai clic sull’immagine qui sopra per guardare un breve video che illustra questa lezione.

Benvenuti a questo corso introduttivo sull’apprendimento automatico classico! Che tu sia del tutto nuovo a questo argomento o un esperto di ML che desidera ripassare un’area specifica, siamo felici che tu ti unisca a noi! Vogliamo creare un punto di partenza accogliente per il tuo studio dell’ML e saremmo lieti di valutare, rispondere e integrare i tuoi [commenti](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Introduzione all’ML](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Fai clic sull’immagine qui sopra per guardare un video in cui John Guttag del MIT presenta l’apprendimento automatico

---
## Per iniziare con l’apprendimento automatico

Prima di iniziare questo percorso formativo, devi configurare il computer in modo da poter eseguire notebook in locale.

- **Configura il computer con questi video**. Usa i seguenti link per imparare [a installare Python](https://youtu.be/CXZYvNRIAKM) sul tuo sistema e [a configurare un editor di testo](https://youtu.be/EU8eayHWoZg) per lo sviluppo.
- **Impara Python**. Si consiglia inoltre di avere una conoscenza di base di [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), un linguaggio di programmazione utile per chi lavora con i dati, che usiamo in questo corso.
- **Impara Node.js e JavaScript**. In questo corso usiamo JavaScript anche alcune volte per creare app web, quindi dovrai avere installati [node](https://nodejs.org) e [npm](https://www.npmjs.com/) , oltre ad avere a disposizione [Visual Studio Code](https://code.visualstudio.com/) per lo sviluppo sia in Python sia in JavaScript.
- **Crea un account GitHub**. Dato che ci hai trovato qui su [GitHub](https://github.com), potresti già avere un account; in caso contrario, creane uno e poi fai il fork di questo percorso formativo per usarlo in autonomia. (Se vuoi, puoi anche lasciare una stella 😊)
- **Esplora Scikit-learn**. Prendi confidenza con [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), un insieme di librerie di ML a cui faremo riferimento in queste lezioni.

---
## Che cos’è l’apprendimento automatico?

Il termine «apprendimento automatico» è uno dei più popolari e usati frequentemente al giorno d’oggi. Se hai una certa familiarità con la tecnologia, indipendentemente dal settore in cui lavori, è molto probabile che tu l’abbia già sentito almeno una volta. Tuttavia, per la maggior parte delle persone i meccanismi dell’apprendimento automatico restano un mistero. Per chi si avvicina per la prima volta all’apprendimento automatico, l’argomento può talvolta sembrare opprimente. È quindi importante capire che cos’è davvero l’apprendimento automatico e imparare a conoscerlo passo dopo passo, attraverso esempi pratici.

---
## La curva dell’hype

![curva dell’hype dell’ML](../../../../translated_images/it/hype.07183d711a17aafe.webp)

> Google Trends mostra la recente «curva dell’hype» del termine «apprendimento automatico»

---
## Un universo misterioso

Viviamo in un universo pieno di misteri affascinanti. Grandi scienziati come Stephen Hawking, Albert Einstein e molti altri hanno dedicato la loro vita alla ricerca di informazioni significative che svelino i misteri del mondo che ci circonda. Questa è la condizione umana dell’apprendimento: un bambino impara cose nuove e scopre la struttura del proprio mondo anno dopo anno, crescendo fino all’età adulta.

---
## Il cervello del bambino

Il cervello e i sensi di un bambino percepiscono i fatti che riguardano l’ambiente circostante e imparano gradualmente gli schemi nascosti della vita, che lo aiutano a elaborare regole logiche per riconoscere gli schemi appresi. Il processo di apprendimento del cervello umano rende gli esseri umani le creature viventi più evolute di questo mondo. Imparare continuamente, scoprendo schemi nascosti e poi innovando sulla base di essi, ci permette di migliorarci sempre più nel corso della vita. Questa capacità di apprendimento e di evoluzione è legata a un concetto chiamato [plasticità cerebrale](https://www.simplypsychology.org/brain-plasticity.html). In apparenza, possiamo individuare alcune analogie stimolanti tra il processo di apprendimento del cervello umano e i concetti dell’apprendimento automatico.

---
## Il cervello umano

Il [cervello umano](https://www.livescience.com/29365-human-brain.html) percepisce le cose del mondo reale, elabora le informazioni percepite, prende decisioni razionali e compie determinate azioni in base alle circostanze. Questo è ciò che chiamiamo comportarsi in modo intelligente. Quando programmiamo in una macchina una riproduzione del processo di comportamento intelligente, la chiamiamo intelligenza artificiale (IA).

---
## Un po’ di terminologia

Anche se i termini possono essere confusi, l’apprendimento automatico (ML) è un’importante branca dell’intelligenza artificiale. **L’ML consiste nell’utilizzare algoritmi specializzati per ricavare informazioni significative e individuare schemi nascosti nei dati osservati, al fine di supportare il processo decisionale razionale**.

---
## IA, ML, deep learning

![IA, ML, deep learning, scienza dei dati](../../../../translated_images/it/ai-ml-ds.537ea441b124ebf6.webp)

> Un diagramma che mostra le relazioni tra IA, ML, deep learning e scienza dei dati. Infografica di [Jen Looper](https://twitter.com/jenlooper) ispirata da [questa immagine](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Concetti da affrontare

In questo percorso formativo tratteremo solo i concetti fondamentali dell’apprendimento automatico che un principiante deve conoscere. Ci concentreremo su quello che chiamiamo «apprendimento automatico classico», utilizzando principalmente Scikit-learn, un’eccellente libreria usata da molti studenti per imparare le basi. Per comprendere i concetti più ampi dell’intelligenza artificiale o del deep learning, è indispensabile avere solide conoscenze fondamentali dell’apprendimento automatico; per questo desideriamo offrirti questo percorso.

---
## In questo corso imparerai:

- i concetti fondamentali dell’apprendimento automatico
- la storia dell’ML
- l’ML e l’equità
- le tecniche di ML per la regressione
- le tecniche di ML per la classificazione
- le tecniche di ML per il clustering
- le tecniche di ML per l’elaborazione del linguaggio naturale
- le tecniche di ML per le previsioni delle serie temporali
- l’apprendimento per rinforzo
- le applicazioni dell’ML nel mondo reale

---
## Cosa non tratteremo

- deep learning
- reti neurali
- IA

Per offrire un’esperienza di apprendimento migliore, eviteremo le complessità delle reti neurali, del «deep learning» — la costruzione di modelli a molti strati mediante reti neurali — e dell’IA, che tratteremo in un percorso formativo diverso. Inoltre, proporremo prossimamente un percorso formativo sulla scienza dei dati, dedicato a questo aspetto di un campo più ampio.

---
## Perché studiare l’apprendimento automatico?

Dal punto di vista dei sistemi, l’apprendimento automatico è definito come la creazione di sistemi automatizzati in grado di apprendere schemi nascosti dai dati per contribuire a prendere decisioni intelligenti.

Questa idea trae vagamente ispirazione dal modo in cui il cervello umano apprende determinate cose sulla base dei dati che percepisce dal mondo esterno.

✅ Rifletti per un minuto sul motivo per cui un’azienda potrebbe voler usare strategie di apprendimento automatico invece di creare un motore basato su regole codificate manualmente.

---
## Perché la qualità dei dati è importante

Dati di alta qualità migliorano le prestazioni del modello. Dati scadenti o rumorosi possono portare a previsioni imprecise, anche quando si utilizzano algoritmi di apprendimento automatico avanzati.

---
## Applicazioni dell’apprendimento automatico

Le applicazioni dell’apprendimento automatico sono ormai pressoché ovunque e diffuse quanto i dati che circolano nelle nostre società, generati dai nostri smartphone, dai dispositivi connessi e da altri sistemi. Considerando l’enorme potenziale degli algoritmi di apprendimento automatico più avanzati, i ricercatori ne stanno esplorando la capacità di risolvere problemi reali multidimensionali e interdisciplinari, ottenendo risultati molto positivi.

---
## Esempi di ML applicato

**Puoi usare l’apprendimento automatico in molti modi**:

- Per prevedere la probabilità di una malattia a partire dalla storia clinica o dai referti di un paziente.
- Per sfruttare i dati meteorologici e prevedere gli eventi atmosferici.
- Per comprendere il sentiment di un testo.
- Per individuare le notizie false e fermare la diffusione della propaganda.

La finanza, l’economia, le scienze della Terra, l’esplorazione spaziale, l’ingegneria biomedica, le scienze cognitive e persino le discipline umanistiche hanno adottato l’apprendimento automatico per risolvere i problemi impegnativi dei rispettivi ambiti, che richiedono un’elaborazione intensiva dei dati.

---
## Conclusione

L’apprendimento automatico automatizza il processo di individuazione degli schemi, ricavando informazioni significative da dati reali o generati. Ha dimostrato di essere estremamente utile, tra gli altri, nelle applicazioni aziendali, sanitarie e finanziarie.

Nel prossimo futuro, con la sua diffusione sempre più ampia, conoscere le basi dell’apprendimento automatico sarà indispensabile per chiunque, in qualsiasi settore.

---
# 🚀 Sfida

Rappresenta, su carta o con un’app online come [Excalidraw](https://excalidraw.com/), ciò che hai capito delle differenze tra IA, ML, deep learning e scienza dei dati. Aggiungi alcuni esempi di problemi che ciascuna di queste tecniche è adatta a risolvere.

# [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Ripasso e studio individuale

Per saperne di più su come lavorare con gli algoritmi di ML nel cloud, segui questo [percorso di apprendimento](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Segui un [percorso di apprendimento](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) sulle basi dell’ML.

---
# Compito

[Inizia](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->