# Storia dell’apprendimento automatico

![Riepilogo della storia dell’apprendimento automatico in uno sketchnote](../../../../translated_images/it/ml-history.a1bdfd4ce1f464d9.webp)
> Sketchnote di [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/3)

---

[![ML per principianti - Storia del machine learning](https://img.youtube.com/vi/N6wxM4wZ7V0/0.jpg)](https://youtu.be/N6wxM4wZ7V0 "ML for beginners - History of Machine Learning")

> 🎥 Fai clic sull’immagine qui sopra per guardare un breve video che illustra questa lezione.

In questa lezione ripercorreremo le tappe fondamentali della storia del machine learning e dell’intelligenza artificiale.

La storia dell’intelligenza artificiale (IA) come campo è intrecciata con la storia del machine learning, poiché gli algoritmi e i progressi computazionali alla base del ML hanno contribuito allo sviluppo dell’IA. È utile ricordare che, sebbene questi campi abbiano iniziato a delinearsi come ambiti di ricerca distinti negli anni Cinquanta, importanti [scoperte algoritmiche, statistiche, matematiche, computazionali e tecniche](https://wikipedia.org/wiki/Timeline_of_machine_learning) precedono e si sovrappongono a quest’epoca. In effetti, le persone riflettono su queste questioni da [centinaia di anni](https://wikipedia.org/wiki/History_of_artificial_intelligence): questo articolo approfondisce le basi intellettuali e storiche dell’idea di una «macchina pensante».

---
## Scoperte importanti

- 1763, 1812 [Teorema di Bayes](https://wikipedia.org/wiki/Bayes%27_theorem) e i suoi precursori. Questo teorema e le sue applicazioni sono alla base dell’inferenza: descrivono la probabilità che si verifichi un evento sulla base delle conoscenze pregresse.
- 1805 [Teoria dei minimi quadrati](https://wikipedia.org/wiki/Least_squares) del matematico francese Adrien-Marie Legendre. Questa teoria, che approfondirai nella nostra unità sulla regressione, aiuta ad adattare i dati.
- 1913 [Catene di Markov](https://wikipedia.org/wiki/Markov_chain), così chiamate in onore del matematico russo Andrey Markov, servono a descrivere una sequenza di possibili eventi sulla base di uno stato precedente.
- 1957 [Percettrone](https://wikipedia.org/wiki/Perceptron) è un tipo di classificatore lineare inventato dallo psicologo statunitense Frank Rosenblatt, alla base dei progressi nel deep learning.

---

- 1967 [Vicino più prossimo](https://wikipedia.org/wiki/Nearest_neighbor) è un algoritmo originariamente ideato per tracciare percorsi. Nel contesto del ML viene usato per individuare schemi.
- 1970 [Retropropagazione](https://wikipedia.org/wiki/Backpropagation) viene usata per addestrare [reti neurali feedforward](https://wikipedia.org/wiki/Feedforward_neural_network).
- 1982 [Reti neurali ricorrenti](https://wikipedia.org/wiki/Recurrent_neural_network) sono reti neurali artificiali derivate da quelle feedforward che creano grafi temporali.

✅ Fai qualche ricerca. Quali altre date ti sembrano fondamentali nella storia del ML e dell’IA?

---
## 1950: macchine pensanti

Ad Alan Turing, una persona davvero straordinaria, votata [dal pubblico nel 2019](https://wikipedia.org/wiki/Icons:_The_Greatest_Person_of_the_20th_Century) come il più grande scienziato del XX secolo, si attribuisce un ruolo fondamentale nel porre le basi del concetto di «macchina capace di pensare». Affrontò le critiche e la propria esigenza di prove empiriche a sostegno di questo concetto, anche ideando il [Test di Turing](https://www.bbc.com/news/technology-18475646), che approfondirai nelle nostre lezioni sull’NLP.

---
## 1956: progetto di ricerca estivo di Dartmouth

«Il progetto di ricerca estivo di Dartmouth sull’intelligenza artificiale fu un evento fondamentale per l’intelligenza artificiale come campo», e fu proprio lì che venne coniato il termine «intelligenza artificiale» ([fonte](https://250.dartmouth.edu/highlights/artificial-intelligence-ai-coined-dartmouth)).

> In linea di principio, ogni aspetto dell’apprendimento o qualsiasi altra caratteristica dell’intelligenza può essere descritto con tanta precisione da consentire a una macchina di simularlo.

---

Il responsabile della ricerca, il professore di matematica John McCarthy, sperava «di procedere partendo dall’ipotesi che ogni aspetto dell’apprendimento o qualsiasi altra caratteristica dell’intelligenza possa, in linea di principio, essere descritto con tanta precisione da consentire a una macchina di simularlo». Tra i partecipanti figurava un’altra personalità di spicco del settore, Marvin Minsky.

Al workshop si attribuisce l’avvio e lo stimolo di diverse discussioni, tra cui «l’ascesa dei metodi simbolici, dei sistemi incentrati su domini limitati (i primi sistemi esperti), e dei sistemi deduttivi rispetto a quelli induttivi». ([fonte](https://wikipedia.org/wiki/Dartmouth_workshop)).

---
## 1956 - 1974: «gli anni d’oro»

Dagli anni Cinquanta alla metà degli anni Settanta, prevaleva un grande ottimismo e si sperava che l’IA potesse risolvere molti problemi. Nel 1967, Marvin Minsky affermò con sicurezza: «Entro una generazione... il problema di creare l’intelligenza artificiale sarà sostanzialmente risolto». (Minsky, Marvin (1967), Computation: Finite and Infinite Machines, Englewood Cliffs, N.J.: Prentice-Hall)

La ricerca sull’elaborazione del linguaggio naturale fiorì, la ricerca di soluzioni venne perfezionata e potenziata e nacque il concetto di «micromondi», in cui si svolgevano compiti semplici impartendo istruzioni in linguaggio comune.

---

La ricerca era ben finanziata da agenzie governative, si fecero progressi nel calcolo e negli algoritmi e vennero costruiti prototipi di macchine intelligenti. Tra queste macchine figurano:

* [Il robot Shakey](https://wikipedia.org/wiki/Shakey_the_robot), capace di spostarsi e di decidere «intelligentemente» come svolgere i compiti.

    ![Shakey, un robot intelligente](../../../../translated_images/it/shakey.4dc17819c447c05b.webp)
    > Shakey nel 1972

---

* Eliza, uno dei primi «chatbot», era in grado di conversare con le persone e comportarsi come una «terapista» rudimentale. Scoprirai di più su Eliza nelle lezioni sull’NLP.

    ![Eliza, un bot](../../../../translated_images/it/eliza.84397454cda9559b.webp)
    > Una versione di Eliza, un chatbot

---

* Il «mondo dei blocchi» era un esempio di micromondo in cui si potevano impilare e ordinare blocchi, e sperimentare l’insegnamento alle macchine di come prendere decisioni. I progressi realizzati con librerie come [SHRDLU](https://wikipedia.org/wiki/SHRDLU) hanno contribuito a far progredire l’elaborazione del linguaggio.

    [![mondo dei blocchi con SHRDLU](https://img.youtube.com/vi/QAJz4YKUwqw/0.jpg)](https://www.youtube.com/watch?v=QAJz4YKUwqw "blocks world with SHRDLU")

    > 🎥 Fai clic sull’immagine qui sopra per guardare un video: il mondo dei blocchi con SHRDLU

---
## 1974 - 1980: «inverno dell’IA»

Verso la metà degli anni Settanta era ormai evidente che la complessità della realizzazione di «macchine intelligenti» era stata sottovalutata e che le promesse, considerate le capacità di calcolo disponibili, erano state esagerate. I finanziamenti si esaurirono e la fiducia nel settore diminuì. Tra i problemi che intaccarono la fiducia figuravano:
---
- **Limiti**. La capacità di calcolo era troppo limitata.
- **Esplosione combinatoria**. La quantità di parametri da addestrare cresceva in modo esponenziale man mano che si chiedeva di più ai computer, senza un corrispondente aumento della capacità e della potenza di calcolo.
- **Scarsità di dati**. La scarsità di dati ostacolava la verifica, lo sviluppo e il perfezionamento degli algoritmi.
- **Stiamo ponendo le domande giuste?**. Si cominciò a mettere in discussione le domande stesse. I ricercatori iniziarono a ricevere critiche sui loro approcci:
  - I test di Turing vennero messi in discussione, tra le altre cose, dalla «teoria della stanza cinese», secondo cui «programmare un computer digitale può farlo sembrare capace di comprendere il linguaggio, ma non può produrre una comprensione autentica». ([fonte](https://plato.stanford.edu/entries/chinese-room/))
  - Venne contestata l’etica di introdurre nella società intelligenze artificiali come la «terapista» ELIZA.

---

Nel frattempo cominciarono a formarsi diverse scuole di pensiero sull’IA. Si delineò una dicotomia tra le pratiche [«disordinate» e «ordinate» dell’IA](https://wikipedia.org/wiki/Neats_and_scruffies) . _Disordinati_ i laboratori modificavano i programmi per ore, finché non ottenevano i risultati desiderati. _Ordinati_ i laboratori «si concentravano sulla logica e sulla risoluzione formale dei problemi». ELIZA e SHRDLU erano noti sistemi _disordinati_ . Negli anni Ottanta, con la crescente esigenza di rendere riproducibili i sistemi di ML, l’approccio _ordinato_ si affermò gradualmente, poiché i suoi risultati erano più spiegabili.

---
## Anni Ottanta: sistemi esperti

Con la crescita del settore, i vantaggi per le aziende divennero più evidenti e negli anni Ottanta si diffusero anche i «sistemi esperti». «I sistemi esperti furono tra le prime forme di software di intelligenza artificiale (IA) davvero efficaci». ([fonte](https://wikipedia.org/wiki/Expert_system)).

Questo tipo di sistema è in realtà _ibrido_, e consiste in parte in un motore di regole che definisce i requisiti aziendali e in parte in un motore inferenziale che sfrutta il sistema di regole per dedurre nuovi fatti.

In quest’epoca crebbe anche l’interesse per le reti neurali.

---
## 1987 - 1993: «raffreddamento» dell’IA

La diffusione di hardware specializzato per i sistemi esperti ebbe lo sfortunato effetto di renderlo eccessivamente specialistico. Anche l’ascesa dei personal computer entrò in competizione con questi sistemi grandi, specializzati e centralizzati. Era iniziata la democratizzazione dell’informatica, che avrebbe infine aperto la strada all’esplosione dei big data in epoca moderna.

---
## 1993 - 2011

Quest’epoca inaugurò una nuova fase in cui ML e IA poterono affrontare alcuni dei problemi causati in precedenza dalla mancanza di dati e di capacità di calcolo. La quantità di dati iniziò a crescere rapidamente e a diventare più ampiamente disponibile, nel bene e nel male, soprattutto con l’avvento degli smartphone intorno al 2007. La potenza di calcolo aumentò in modo esponenziale e gli algoritmi si evolsero di pari passo. Il settore cominciò a maturare, mentre i giorni pionieristici del passato lasciavano il posto a una vera disciplina.

---
## Oggi

Oggi il machine learning e l’IA toccano quasi ogni aspetto della nostra vita. Quest’epoca richiede un’attenta comprensione dei rischi e dei potenziali effetti di questi algoritmi sulla vita delle persone. Come ha affermato Brad Smith di Microsoft: «La tecnologia dell’informazione solleva questioni che toccano il cuore delle tutele fondamentali dei diritti umani, come la privacy e la libertà di espressione. Queste questioni accrescono la responsabilità delle aziende tecnologiche che creano tali prodotti. A nostro avviso, richiedono anche una regolamentazione ponderata da parte dei governi e lo sviluppo di norme sugli usi accettabili» ([fonte](https://www.technologyreview.com/2019/12/18/102365/the-future-of-ais-impact-on-society/)).

---

Resta da vedere cosa ci riserva il futuro, ma è importante comprendere questi sistemi informatici e i software e gli algoritmi che eseguono. Ci auguriamo che questo programma didattico ti aiuti a capirli meglio, così che tu possa farti un’opinione personale.

[![La storia del deep learning](https://img.youtube.com/vi/mTtDfKgLm54/0.jpg)](https://www.youtube.com/watch?v=mTtDfKgLm54 "The history of deep learning")
> 🎥 Fai clic sull’immagine qui sopra per guardare un video: in questa lezione Yann LeCun racconta la storia del deep learning

---
## 🚀Sfida

Approfondisci uno di questi momenti storici e scopri di più sulle persone che ne furono protagoniste. Non mancano personaggi affascinanti e nessuna scoperta scientifica nasce mai in un vuoto culturale. Cosa scopri?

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