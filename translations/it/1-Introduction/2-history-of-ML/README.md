# Storia del machine learning

![Riepilogo della storia del machine learning in uno sketchnote](../../../../translated_images/it/ml-history.a1bdfd4ce1f464d9.webp)
> Sketchnote di [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/3)

---

[![ML per principianti - Storia del machine learning](https://img.youtube.com/vi/N6wxM4wZ7V0/0.jpg)](https://youtu.be/N6wxM4wZ7V0 "ML for beginners - History of Machine Learning")

> 🎥 Fai clic sull’immagine qui sopra per guardare un breve video che illustra questa lezione.

In questa lezione ripercorreremo le tappe fondamentali della storia del machine learning e dell’intelligenza artificiale.

La storia dell’intelligenza artificiale (IA) come campo è intrecciata con la storia del machine learning, poiché gli algoritmi e i progressi computazionali alla base dell’ML hanno contribuito allo sviluppo dell’IA. È utile ricordare che, sebbene questi campi abbiano iniziato a delinearsi come ambiti di ricerca distinti negli anni Cinquanta, importanti [scoperte algoritmiche, statistiche, matematiche, computazionali e tecniche](https://wikipedia.org/wiki/Timeline_of_machine_learning) hanno preceduto e accompagnato quest’epoca. In effetti, le persone riflettono su queste questioni da [centinaia di anni](https://wikipedia.org/wiki/History_of_artificial_intelligence): questo articolo illustra i fondamenti intellettuali e storici dell’idea di una «macchina pensante».

---
## Scoperte importanti

- 1763, 1812 [Teorema di Bayes](https://wikipedia.org/wiki/Bayes%27_theorem) e i suoi predecessori. Questo teorema e le sue applicazioni sono alla base dell’inferenza e descrivono la probabilità che si verifichi un evento in base alle conoscenze pregresse.
- 1805 [Teoria dei minimi quadrati](https://wikipedia.org/wiki/Least_squares) del matematico francese Adrien-Marie Legendre. Questa teoria, che studierai nell’unità sulla regressione, aiuta ad adattare i dati.
- 1913 [Catene di Markov](https://wikipedia.org/wiki/Markov_chain), dal nome del matematico russo Andrey Markov, vengono usate per descrivere una sequenza di eventi possibili sulla base di uno stato precedente.
- 1957 [Perceptron](https://wikipedia.org/wiki/Perceptron) è un tipo di classificatore lineare inventato dallo psicologo americano Frank Rosenblatt, alla base dei progressi nel deep learning.

---

- 1967 [Vicino più prossimo](https://wikipedia.org/wiki/Nearest_neighbor) è un algoritmo inizialmente progettato per mappare percorsi. Nel contesto dell’ML viene usato per rilevare schemi.
- 1970 [Backpropagation](https://wikipedia.org/wiki/Backpropagation) viene usata per addestrare [reti neurali feedforward](https://wikipedia.org/wiki/Feedforward_neural_network).
- 1982 [Reti neurali ricorrenti](https://wikipedia.org/wiki/Recurrent_neural_network) sono reti neurali artificiali derivate dalle reti neurali feedforward che creano grafi temporali.

✅ Fai una piccola ricerca. Quali altre date ti sembrano cruciali nella storia dell’ML e dell’IA?

---
## 1950: macchine che pensano

Ad Alan Turing, una persona davvero straordinaria, votata dal pubblico [nel 2019](https://wikipedia.org/wiki/Icons:_The_Greatest_Person_of_the_20th_Century) come il più grande scienziato del XX secolo, viene riconosciuto il merito di aver contribuito a gettare le basi del concetto di «macchina capace di pensare». Affrontò le obiezioni dei detrattori e la propria esigenza di prove empiriche a sostegno di questo concetto, anche creando il [Test di Turing](https://www.bbc.com/news/technology-18475646), che approfondirai nelle nostre lezioni di NLP.

---
## 1956: Dartmouth Summer Research Project

«The Dartmouth Summer Research Project on artificial intelligence fu un evento fondamentale per l’intelligenza artificiale come campo di studi» e fu proprio lì che venne coniato il termine «intelligenza artificiale» ([fonte](https://250.dartmouth.edu/highlights/artificial-intelligence-ai-coined-dartmouth)).

> Ogni aspetto dell’apprendimento o qualsiasi altra caratteristica dell’intelligenza può, in linea di principio, essere descritto con tale precisione da permettere a una macchina di simularlo.

---

Il responsabile della ricerca, il professore di matematica John McCarthy, sperava «di procedere sulla base della congettura che ogni aspetto dell’apprendimento o qualsiasi altra caratteristica dell’intelligenza possa, in linea di principio, essere descritto con tale precisione da permettere a una macchina di simularlo». Tra i partecipanti figurava un’altra illustre personalità del settore, Marvin Minsky.

Al workshop si attribuisce il merito di aver avviato e stimolato diverse discussioni, tra cui «l’ascesa dei metodi simbolici, dei sistemi incentrati su domini limitati (i primi sistemi esperti)e dei sistemi deduttivi rispetto a quelli induttivi». ([fonte](https://wikipedia.org/wiki/Dartmouth_workshop)).

---
## 1956 - 1974: «Gli anni d’oro»

Dagli anni Cinquanta alla metà degli anni Settanta, regnava l’ottimismo e si sperava che l’IA potesse risolvere molti problemi. Nel 1967, Marvin Minsky dichiarò con sicurezza che «Nel giro di una generazione... il problema della creazione dell’“intelligenza artificiale” sarà sostanzialmente risolto». (Minsky, Marvin (1967), Computation: Finite and Infinite Machines, Englewood Cliffs, N.J.: Prentice-Hall)

La ricerca sull’elaborazione del linguaggio naturale prosperò, i metodi di ricerca furono perfezionati e resi più potenti e nacque il concetto di «micro-mondi», in cui si completavano compiti semplici usando istruzioni in linguaggio comune.

---

La ricerca era ben finanziata da agenzie governative, si fecero progressi nel campo della computazione e degli algoritmi e furono costruiti prototipi di macchine intelligenti. Tra queste macchine figurano:

* [Il robot Shakey](https://wikipedia.org/wiki/Shakey_the_robot), capace di muoversi e decidere come svolgere i compiti in modo «intelligente».

    ![Shakey, un robot intelligente](../../../../translated_images/it/shakey.4dc17819c447c05b.webp)
    > Shakey nel 1972

---

* Eliza, uno dei primi «chatterbot», era in grado di conversare con le persone e di comportarsi come una primitiva «terapeuta». Scoprirai di più su Eliza nelle lezioni di NLP.

    ![Eliza, un bot](../../../../translated_images/it/eliza.84397454cda9559b.webp)
    > Una versione di Eliza, un chatbot

---

* Il «mondo dei blocchi» era un esempio di micro-mondo in cui i blocchi potevano essere impilati e ordinati e si potevano sperimentare metodi per insegnare alle macchine a prendere decisioni. I progressi realizzati con librerie come [SHRDLU](https://wikipedia.org/wiki/SHRDLU) contribuirono a far progredire l’elaborazione del linguaggio.

    [![mondo dei blocchi con SHRDLU](https://img.youtube.com/vi/QAJz4YKUwqw/0.jpg)](https://www.youtube.com/watch?v=QAJz4YKUwqw "blocks world with SHRDLU")

    > 🎥 Fai clic sull’immagine qui sopra per guardare un video: mondo dei blocchi con SHRDLU

---
## 1974 - 1980: «Inverno dell’IA»

Verso la metà degli anni Settanta era diventato evidente che la complessità della creazione di «macchine intelligenti» era stata sottovalutata e che le promesse, date le capacità di calcolo disponibili, erano state esagerate. I finanziamenti si esaurirono e la fiducia nel settore diminuì. Tra i problemi che minarono la fiducia c’erano:
---
- **Limiti**. La potenza di calcolo era troppo limitata.
- **Esplosione combinatoria**. Il numero di parametri da addestrare cresceva esponenzialmente man mano che si chiedeva di più ai computer, senza un corrispondente aumento della potenza e delle capacità di calcolo.
- **Scarsità di dati**. La scarsità di dati ostacolava il processo di verifica, sviluppo e perfezionamento degli algoritmi.
- **Stiamo ponendo le domande giuste??**. Si cominciò a mettere in discussione le domande stesse. I ricercatori iniziarono a ricevere critiche sui loro approcci:
  - I test di Turing furono messi in discussione, tra le altre idee, dalla «teoria della stanza cinese», secondo cui «programmare un computer digitale può farlo sembrare capace di comprendere il linguaggio, ma non può produrre una comprensione reale». ([fonte](https://plato.stanford.edu/entries/chinese-room/))
  - Fu messa in discussione l’etica di introdurre nella società intelligenze artificiali come ELIZA, la «terapeuta».

---

Nel frattempo iniziarono a formarsi diverse correnti di pensiero sull’IA. Si delineò una dicotomia tra [«scruffy» e «neat AI»](https://wikipedia.org/wiki/Neats_and_scruffies) nelle pratiche. _Scruffy_ nei laboratori si ritoccavano i programmi per ore, finché non si ottenevano i risultati desiderati. _Neat_ nei laboratori ci si «concentrava sulla logica e sulla risoluzione formale dei problemi». ELIZA e SHRDLU erano noti _sistemi scruffy_ . Negli anni Ottanta, quando emerse la richiesta di rendere riproducibili i sistemi di ML, l’approccio _neat_ prese gradualmente il sopravvento, poiché i suoi risultati sono più spiegabili.

---
## Anni Ottanta: sistemi esperti

Con la crescita del settore, i vantaggi per le imprese divennero più evidenti e negli anni Ottanta si diffusero i «sistemi esperti». «I sistemi esperti furono tra le prime forme di software di intelligenza artificiale (IA) veramente riuscite». ([fonte](https://wikipedia.org/wiki/Expert_system)).

Questo tipo di sistema è in realtà _ibrido_, e consiste in parte in un motore di regole che definisce i requisiti aziendali e in un motore inferenziale che sfrutta il sistema di regole per dedurre nuovi fatti.

In quest’epoca si prestò anche maggiore attenzione alle reti neurali.

---
## 1987 - 1993: «Raffreddamento» dell’IA

La diffusione di hardware specializzato per i sistemi esperti ebbe lo spiacevole effetto di renderlo eccessivamente specialistico. Anche l’avvento dei personal computer entrò in competizione con questi grandi sistemi centralizzati e specializzati. Era iniziata la democratizzazione dell’informatica, che avrebbe infine spianato la strada alla moderna esplosione dei big data.

---
## 1993 - 2011

In questo periodo iniziò una nuova era in cui l’ML e l’IA poterono affrontare alcuni dei problemi causati in precedenza dalla mancanza di dati e di potenza di calcolo. La quantità di dati cominciò ad aumentare rapidamente e a diventare più ampiamente disponibile, nel bene e nel male, soprattutto con l’avvento degli smartphone intorno al 2007. La potenza di calcolo crebbe in modo esponenziale e gli algoritmi si evolsero di pari passo. Il settore iniziò a maturare e i giorni di grande libertà del passato cominciarono a trasformarsi in una vera disciplina.

---
## Oggi

Oggi il machine learning e l’IA toccano quasi ogni aspetto della nostra vita. Quest’epoca richiede di comprendere con attenzione i rischi e i potenziali effetti di questi algoritmi sulle vite umane. Come ha affermato Brad Smith di Microsoft: «La tecnologia dell’informazione solleva questioni che toccano il cuore di tutele fondamentali dei diritti umani, come la privacy e la libertà di espressione. Queste questioni accrescono la responsabilità delle aziende tecnologiche che creano questi prodotti. A nostro avviso, richiedono anche una regolamentazione governativa ponderata e lo sviluppo di norme sugli usi accettabili» ([fonte](https://www.technologyreview.com/2019/12/18/102365/the-future-of-ais-impact-on-society/)).

---

Resta da vedere cosa ci riserverà il futuro, ma è importante comprendere questi sistemi informatici e i software e gli algoritmi che eseguono. Ci auguriamo che questo programma didattico ti aiuti a capire meglio questi argomenti, così che tu possa decidere autonomamente.

[![La storia del deep learning](https://img.youtube.com/vi/mTtDfKgLm54/0.jpg)](https://www.youtube.com/watch?v=mTtDfKgLm54 "The history of deep learning")
> 🎥 Fai clic sull’immagine qui sopra per guardare un video: in questa lezione Yann LeCun parla della storia del deep learning

---
## 🚀Sfida

Approfondisci uno di questi momenti storici e scopri di più sulle persone che vi sono state coinvolte. Ci sono figure affascinanti e nessuna scoperta scientifica è mai nata in un vuoto culturale. Che cosa scopri?

## [Quiz post-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/4)

---
## Ripasso e studio autonomo

Ecco alcuni contenuti da guardare e ascoltare:

[Questo podcast in cui Amy Boyd parla dell’evoluzione dell’IA](http://runasradio.com/Shows/Show/739)

[![La storia dell’IA raccontata da Amy Boyd](https://img.youtube.com/vi/EJt3_bFYKss/0.jpg)](https://www.youtube.com/watch?v=EJt3_bFYKss "The history of AI by Amy Boyd")

---

## Compito

[Crea una cronologia](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->