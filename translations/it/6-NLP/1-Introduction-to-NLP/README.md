# Introduzione all’elaborazione del linguaggio naturale

Questa lezione ripercorre brevemente la storia e presenta concetti importanti di *elaborazione del linguaggio naturale*, un sottocampo della *linguistica computazionale*.

## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Introduzione

L’NLP, come viene comunemente chiamata, è uno degli ambiti più noti in cui l’apprendimento automatico è stato applicato e utilizzato nei software di produzione.

✅ Ti viene in mente un software che usi ogni giorno e che probabilmente integra funzionalità di NLP? E i programmi di elaborazione testi o le app per dispositivi mobili che usi regolarmente?

Imparerai a conoscere:

- **L’idea delle lingue**. Come si sono sviluppate le lingue e quali sono stati i principali ambiti di studio.
- **Definizioni e concetti**. Imparerai anche definizioni e concetti relativi al modo in cui i computer elaborano il testo, tra cui l’analisi sintattica, la grammatica e l’identificazione di nomi e verbi. In questa lezione sono presenti alcune attività di programmazione e vengono introdotti diversi concetti importanti che imparerai a tradurre in codice nelle lezioni successive.

## Linguistica computazionale

La linguistica computazionale è un ambito di ricerca e sviluppo che da molti decenni studia come i computer possano lavorare con le lingue e persino comprenderle, tradurle e comunicare con esse. L’elaborazione del linguaggio naturale (NLP) è un campo correlato che si concentra su come i computer possono elaborare le lingue «naturali», ovvero quelle umane.

### Esempio: dettatura sul telefono

Se hai mai dettato qualcosa al telefono invece di digitarlo, o hai posto una domanda a un assistente virtuale, il tuo parlato è stato convertito in testo e poi elaborato o *analizzato* a partire dalla lingua che hai parlato. Le parole chiave rilevate sono state quindi elaborate in un formato che il telefono o l’assistente potevano comprendere e in base al quale potevano agire.

![comprensione](../../../../translated_images/it/comprehension.619708fc5959b0f6.webp)
> La comprensione linguistica autentica è difficile! Immagine di [Jen Looper](https://twitter.com/jenlooper)

### Come si rende possibile questa tecnologia?

È possibile perché qualcuno ha scritto un programma per computer che lo fa. Alcuni decenni fa, diversi autori di fantascienza immaginavano che le persone avrebbero parlato soprattutto con i propri computer e che questi avrebbero sempre capito esattamente cosa intendessero. Purtroppo, si è rivelato un problema più difficile di quanto molti avessero immaginato e, sebbene oggi sia compreso molto meglio, ottenere un’elaborazione del linguaggio naturale «perfetta» presenta ancora notevoli difficoltà quando si tratta di comprendere il significato di una frase. È un problema particolarmente complesso quando si tratta di capire l’umorismo o rilevare emozioni come il sarcasmo in una frase.

A questo punto, forse ti tornano in mente le lezioni scolastiche in cui l’insegnante spiegava le parti del discorso di una frase. In alcuni paesi agli studenti si insegnano la grammatica e la linguistica come materie specifiche, mentre in molti altri questi argomenti fanno parte dell’apprendimento di una lingua: la lingua madre, alle elementari, durante le lezioni di (lettura e scrittura) e magari una seconda lingua alle medie o alle superiori. Non preoccuparti se non sai distinguere perfettamente i nomi dai verbi o gli avverbi dagli aggettivi!

Se hai difficoltà a distinguere tra *presente semplice* e *presente progressivo*, non sei l’unico. Per molte persone, anche per chi è madrelingua, è una distinzione difficile. La buona notizia è che i computer sono molto bravi ad applicare regole formali e imparerai a scrivere codice in grado di *analizzare* una frase proprio come farebbe una persona. La sfida più grande, che affronterai più avanti, è comprendere il *significato*, e il *sentimento*, di una frase.

## Prerequisiti

Il prerequisito principale per questa lezione è saper leggere e comprendere la lingua in cui è scritta. Non ci sono problemi di matematica né equazioni da risolvere. Sebbene l’autore originale abbia scritto questa lezione in inglese, è stata tradotta anche in altre lingue, quindi potresti leggerne una traduzione. Ci sono esempi che mettono a confronto le regole grammaticali di diverse lingue (per confrontare le diverse regole grammaticali delle varie lingue). Questi esempi *non sono* tradotti, mentre lo è il testo esplicativo, quindi il significato dovrebbe essere chiaro.

Per le attività di programmazione userai Python e gli esempi sono scritti con Python 3.8.

In questa sezione ti serviranno e userai:

- **Competenze di base in Python 3**.  Conoscenze di programmazione in Python 3: in questa lezione si usano input, cicli, lettura di file e array.
- **Visual Studio Code + estensione**. Useremo Visual Studio Code e la relativa estensione Python. Puoi anche utilizzare l’IDE Python che preferisci.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) è una libreria semplificata per l’elaborazione del testo in Python. Segui le istruzioni sul sito di TextBlob per installarla sul tuo sistema (installa anche i corpora, come mostrato qui sotto):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Suggerimento: puoi eseguire Python direttamente negli ambienti VS Code. Consulta la [documentazione](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) per ulteriori informazioni.

## Parlare con le macchine

La storia dei tentativi di far comprendere ai computer il linguaggio umano risale a decenni fa; uno dei primi scienziati a occuparsi dell’elaborazione del linguaggio naturale fu *Alan Turing*.

### Il «test di Turing»

Mentre svolgeva le sue ricerche *sull’intelligenza artificiale* negli anni Cinquanta, Turing si chiese se fosse possibile sottoporre una persona e un computer a una conversazione di prova (tramite messaggi scritti) in cui la persona non sapesse se stava conversando con un altro essere umano o con un computer.

Se, dopo una conversazione di una certa durata, la persona non riusciva a stabilire se le risposte provenissero o meno da un computer, si poteva dire che il computer stesse *pensando*?

### L’ispirazione: «il gioco dell’imitazione»

L’idea gli venne da un gioco di società chiamato *Il gioco dell’imitazione* in cui un interrogatore si trova da solo in una stanza e deve stabilire quale di due persone (che si trovano in un’altra stanza) sia rispettivamente uomo e quale donna. L’interrogatore può inviare messaggi e deve cercare di formulare domande le cui risposte scritte rivelino il genere della persona misteriosa. Naturalmente, i partecipanti nell’altra stanza cercano di ingannare l’interrogatore rispondendo in modo da fuorviarlo o confonderlo, pur dando l’impressione di rispondere sinceramente.

### Sviluppare Eliza

Negli anni Sessanta, uno scienziato del MIT di nome *Joseph Weizenbaum* sviluppò [*Eliza*](https://wikipedia.org/wiki/ELIZA), una «terapista» computerizzata che poneva domande all’utente e dava l’impressione di comprendere le sue risposte. Tuttavia, sebbene Eliza potesse analizzare una frase e individuare determinate strutture grammaticali e parole chiave per fornire una risposta ragionevole, non si poteva dire che *comprendesse* la frase. Se a Eliza veniva presentata una frase del tipo "**Io sono** <u>triste</u>», poteva riorganizzare e sostituire le parole della frase per formulare la risposta «Da quanto tempo sei **stato** <u>triste</u>". 

». Questo dava l’impressione che Eliza avesse compreso l’affermazione e ponesse una domanda di approfondimento, mentre in realtà cambiava il tempo verbale e aggiungeva alcune parole. Se Eliza non riusciva a individuare una parola chiave per cui aveva una risposta, ne forniva invece una casuale, adatta a molte affermazioni diverse. Era facile ingannare Eliza: per esempio, se un utente scriveva "**Tu sei** una <u>bicicletta</u>», poteva rispondere «Da quanto tempo sono **stato** una <u>bicicletta</u>?», invece di dare una risposta più ragionata.

[![Conversare con Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Fai clic sull’immagine qui sopra per guardare un video sul programma ELIZA originale

> Nota: se hai un account ACM, puoi leggere la descrizione originale di [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) pubblicata nel 1966. In alternativa, puoi leggere informazioni su Eliza su [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Esercizio: programmare un semplice bot conversazionale

Un bot conversazionale, come Eliza, è un programma che raccoglie input dall’utente e sembra comprenderli e rispondere in modo intelligente. A differenza di Eliza, il nostro bot non avrà diverse regole che gli diano l’impressione di sostenere una conversazione intelligente. Avrà invece una sola capacità: mantenere viva la conversazione con risposte casuali, adatte a quasi tutte le conversazioni banali.

### Il piano

I passaggi per creare un bot conversazionale:

1. Stampa le istruzioni per spiegare all’utente come interagire con il bot
2. Avvia un ciclo
   1. Accetta l’input dell’utente
   2. Se l’utente ha chiesto di uscire, termina il ciclo
   3. Elabora l’input dell’utente e determina la risposta (in questo caso, la risposta è una scelta casuale da un elenco di possibili risposte generiche)
   4. Stampa la risposta
3. torna al passaggio 2

### Creare il bot

Ora creiamo il bot. Inizieremo definendo alcune frasi.

1. Crea tu stesso questo bot in Python con le seguenti risposte casuali:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Ecco un esempio di output che ti può guidare (l’input dell’utente è nelle righe che iniziano con `>`):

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

    Una possibile soluzione dell’attività è [qui](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀 Sfida

Scegli uno degli elementi «fermati e rifletti» qui sopra e prova a implementarlo nel codice oppure a scrivere una soluzione su carta usando lo pseudocodice.

Nella prossima lezione imparerai altri approcci all’analisi sintattica del linguaggio naturale e all’apprendimento automatico.

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Ripasso e studio autonomo

Dai un’occhiata ai riferimenti qui sotto per approfondire.

### Riferimenti

1. Schubert, Lenhart, «Linguistica computazionale», *The Stanford Encyclopedia of Philosophy* (Edizione primavera 2020), Edward N. Zalta (cur.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University, «Informazioni su WordNet». [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Compito 

[Cerca un bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->