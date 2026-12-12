# Introduzione all’elaborazione del linguaggio naturale

Questa lezione tratta una breve storia e i concetti importanti di *elaborazione del linguaggio naturale*, un sottocampo della *linguistica computazionale*.

## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Introduzione

L’elaborazione del linguaggio naturale, comunemente nota come NLP, è uno degli ambiti più conosciuti in cui l’apprendimento automatico è stato applicato e utilizzato nei software di produzione.

✅ Ti viene in mente un software che usi ogni giorno e che probabilmente integra funzionalità di NLP? E i programmi di videoscrittura o le app per dispositivi mobili che usi regolarmente?

Imparerai a conoscere:

- **L’idea delle lingue**. Come si sono sviluppate le lingue e quali sono stati i principali ambiti di studio.
- **Definizioni e concetti**. Imparerai anche definizioni e concetti relativi al modo in cui i computer elaborano il testo, tra cui l’analisi sintattica, la grammatica e l’identificazione di nomi e verbi. In questa lezione ci sono alcune attività di programmazione e vengono introdotti diversi concetti importanti, che imparerai a tradurre in codice nelle lezioni successive.

## Linguistica computazionale

La linguistica computazionale è un ambito di ricerca e sviluppo che si estende su molti decenni e studia come i computer possano lavorare con le lingue e persino comprenderle, tradurle e comunicare in esse. L’elaborazione del linguaggio naturale (NLP) è un campo correlato, incentrato sul modo in cui i computer possono elaborare le lingue «naturali», cioè quelle umane.

### Esempio: dettatura al telefono

Se hai mai dettato un testo al telefono invece di digitarlo, o hai fatto una domanda a un assistente virtuale, il tuo parlato è stato convertito in testo e poi elaborato o *analizzato* a partire dalla lingua che parlavi. Le parole chiave individuate sono state quindi elaborate in un formato che il telefono o l’assistente potesse comprendere e utilizzare per agire.

![comprensione](../../../../translated_images/it/comprehension.619708fc5959b0f6.webp)
> La comprensione linguistica autentica è difficile! Immagine di [Jen Looper](https://twitter.com/jenlooper)

### Come è possibile realizzare questa tecnologia?

Questo è possibile perché qualcuno ha scritto un programma per computer in grado di farlo. Qualche decennio fa, alcuni autori di fantascienza avevano previsto che le persone avrebbero parlato per lo più con i computer e che questi avrebbero sempre capito esattamente cosa intendessero. Purtroppo si è rivelato un problema più difficile di quanto molti immaginassero e, sebbene oggi sia compreso molto meglio, rimangono notevoli difficoltà nel realizzare un’elaborazione del linguaggio naturale «perfetta» quando si tratta di comprendere il significato di una frase. Il problema è particolarmente difficile quando bisogna comprendere l’umorismo o rilevare emozioni come il sarcasmo in una frase.

A questo punto, forse ti ricordi delle lezioni scolastiche in cui l’insegnante spiegava le parti del discorso. In alcuni paesi si studiano grammatica e linguistica come materie specifiche, ma in molti altri questi argomenti fanno parte dell’apprendimento di una lingua: la lingua madre, alle scuole elementari, attraverso l’ (apprendimento della lettura e della scrittura) e, forse, una seconda lingua alle scuole medie o superiori. Non preoccuparti se non sei esperto nel distinguere i nomi dai verbi o gli avverbi dagli aggettivi!

Se hai difficoltà a distinguere tra il *presente semplice* e il *presente progressivo*, non sei il solo. È una cosa difficile per molte persone, persino per i madrelingua. La buona notizia è che i computer sono molto bravi ad applicare regole formali e imparerai a scrivere codice in grado di *analizzare* una frase altrettanto bene di una persona. La sfida più grande, che affronterai più avanti, consiste nel comprendere il *significato*, e il *sentimento*, di una frase.

## Prerequisiti

Per questa lezione, il prerequisito principale è saper leggere e comprendere la lingua in cui è scritta. Non ci sono problemi di matematica o equazioni da risolvere. Anche se l’autore originale ha scritto la lezione in inglese, questa è stata tradotta anche in altre lingue, quindi potresti stare leggendo una traduzione. Ci sono esempi che utilizzano lingue diverse (per confrontare le diverse regole grammaticali delle lingue). Questi *non sono* tradotti, ma il testo esplicativo sì, quindi il significato dovrebbe essere chiaro.

Per le attività di programmazione userai Python e gli esempi sono scritti con Python 3.8.

In questa sezione ti serviranno e utilizzerai:

- **Conoscenze di Python 3**.  Conoscenze di programmazione in Python 3: in questa lezione si usano input, cicli, lettura di file e array.
- **Visual Studio Code + estensione**. Useremo Visual Studio Code e la relativa estensione Python. Puoi anche usare un IDE per Python a tua scelta.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) è una libreria semplificata per l’elaborazione del testo in Python. Segui le istruzioni sul sito di TextBlob per installarla sul tuo sistema (e installa anche i corpora, come mostrato di seguito):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Suggerimento: puoi eseguire Python direttamente negli ambienti VS Code. Consulta la [documentazione](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) per ulteriori informazioni.

## Parlare con le macchine

La storia dei tentativi di far comprendere il linguaggio umano ai computer risale a decenni fa, e uno dei primi scienziati a occuparsi dell’elaborazione del linguaggio naturale fu *Alan Turing*.

### Il «test di Turing»

Durante le sue ricerche sull’ *intelligenza artificiale* negli anni Cinquanta, Turing si chiese se fosse possibile sottoporre una persona e un computer a una prova conversazionale (tramite uno scambio di messaggi scritti) in cui la persona non sapesse se stava conversando con un altro essere umano o con un computer.

Se, dopo una conversazione di una certa durata, la persona non fosse riuscita a stabilire se le risposte provenissero da un computer, si sarebbe potuto dire che il computer stava *pensando*?

### L’ispirazione: «il gioco dell’imitazione»

L’idea nacque da un gioco di società chiamato *Il gioco dell’imitazione* in cui un interrogatore è solo in una stanza e deve stabilire quale di due persone (in un’altra stanza) sia rispettivamente un uomo e quale una donna. L’interrogatore può inviare messaggi e deve cercare di formulare domande le cui risposte scritte rivelino il genere della persona misteriosa. Naturalmente, i giocatori nell’altra stanza cercano di ingannare l’interrogatore rispondendo in modo da fuorviarlo o confonderlo, dando al contempo l’impressione di rispondere con sincerità.

### Sviluppo di Eliza

Negli anni Sessanta, uno scienziato del MIT di nome *Joseph Weizenbaum* sviluppò [*Eliza*](https://wikipedia.org/wiki/ELIZA), una «terapeuta» computerizzata che poneva domande all’utente e dava l’impressione di comprenderne le risposte. Tuttavia, sebbene Eliza fosse in grado di analizzare una frase e individuare determinate strutture grammaticali e parole chiave, così da fornire una risposta plausibile, non si può dire che *comprendesse* la frase. Se a Eliza veniva sottoposta una frase con la struttura "**Io sono** <u>triste</u>» poteva riordinare e sostituire le parole della frase per formulare la risposta «Da quanto tempo sei **stato** <u>triste</u>". 

». Questo dava l’impressione che Eliza avesse compreso l’affermazione e stesse ponendo una domanda di approfondimento, mentre in realtà cambiava il tempo verbale e aggiungeva alcune parole. Se Eliza non riusciva a individuare una parola chiave per la quale aveva una risposta, ne forniva invece una casuale, che poteva adattarsi a molte affermazioni diverse. Era facile ingannare Eliza: per esempio, se un utente scriveva "**Tu sei** una <u>bicicletta</u>» poteva rispondere «Da quanto tempo sono **stato** una <u>bicicletta</u>?», invece di dare una risposta più ragionata.

[![Conversazione con Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Fai clic sull’immagine qui sopra per guardare un video sul programma ELIZA originale

> Nota: puoi leggere la descrizione originale di [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) pubblicata nel 1966 se hai un account ACM. In alternativa, leggi informazioni su Eliza su [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Esercizio: programmare un semplice bot conversazionale

Un bot conversazionale, come Eliza, è un programma che sollecita l’input dell’utente e sembra comprenderlo e rispondere in modo intelligente. A differenza di Eliza, il nostro bot non avrà diverse regole che gli diano l’impressione di sostenere una conversazione intelligente. Avrà invece una sola capacità: portare avanti la conversazione con risposte casuali che potrebbero funzionare in quasi tutte le conversazioni più semplici.

### Il piano

I passaggi per creare un bot conversazionale:

1. Stampare istruzioni che spieghino all’utente come interagire con il bot
2. Avviare un ciclo
   1. Accettare l’input dell’utente
   2. Se l’utente ha chiesto di uscire, uscire
   3. Elaborare l’input dell’utente e determinare la risposta (in questo caso, la risposta è una scelta casuale da un elenco di possibili risposte generiche)
   4. Stampare la risposta
3. tornare al passaggio 2

### Creazione del bot

Ora creiamo il bot. Inizieremo definendo alcune frasi.

1. Crea tu stesso questo bot in Python, usando le seguenti risposte casuali:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Ecco un esempio di output da usare come guida (l’input dell’utente si trova nelle righe che iniziano con `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    Una possibile soluzione all’attività è [qui](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Sfida

Scegli uno degli elementi «Fermati e rifletti» qui sopra e prova a implementarlo nel codice oppure a scrivere una soluzione su carta usando lo pseudocodice.

Nella prossima lezione scoprirai diversi altri approcci all’analisi sintattica del linguaggio naturale e all’apprendimento automatico.

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Ripasso e studio autonomo

Dai un’occhiata ai riferimenti qui sotto per approfondire.

### Riferimenti

1. Schubert, Lenhart, «Linguistica computazionale», *The Stanford Encyclopedia of Philosophy* (Edizione primavera 2020), Edward N. Zalta (a cura di), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University, «Informazioni su WordNet». [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Compito 

[Cerca un bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->