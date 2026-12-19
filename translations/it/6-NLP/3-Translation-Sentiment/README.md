# Traduzione e analisi del sentiment con ML

Nelle lezioni precedenti hai imparato a creare un bot di base usando `TextBlob`, una libreria che integra il ML dietro le quinte per svolgere attività di base di NLP, come l’estrazione di sintagmi nominali. Un’altra sfida importante nella linguistica computazionale è la corretta _traduzione_ di una frase da una lingua parlata o scritta a un’altra.

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/35)

La traduzione è un problema molto difficile, complicato dal fatto che esistono migliaia di lingue, ognuna con regole grammaticali che possono essere molto diverse. Un approccio consiste nel convertire le regole della grammatica formale di una lingua, come l’inglese, in una struttura indipendente dalla lingua, per poi tradurla convertendola nuovamente in un’altra lingua. Questo approccio prevede i seguenti passaggi:

1. **Identificazione**. Identificare o contrassegnare le parole della lingua di partenza come sostantivi, verbi ecc.
2. **Creazione della traduzione**. Produrre una traduzione diretta di ogni parola nel formato della lingua di destinazione.

### Esempio di frase, dall’inglese all’irlandese

In «inglese», la frase _Mi sento felice_ è composta da tre parole, in quest’ordine:

- **soggetto** (io)
- **verbo** (sentire)
- **aggettivo** (felice)

Tuttavia, nella lingua «irlandese», la stessa frase ha una struttura grammaticale molto diversa: emozioni come "*felice*" o "*triste*" si esprimono come qualcosa che è *su* di te.

L’espressione inglese `I feel happy` in irlandese diventa `Tá athas orm`. Una *letterale* traduzione sarebbe `Happy is upon me`.

Un irlandese che traduce in inglese direbbe `I feel happy`, non `Happy is upon me`, perché capisce il significato della frase, anche se le parole e la struttura della frase sono diverse.

L’ordine formale della frase in irlandese è:

- **verbo** (Tá, ovvero «è»)
- **aggettivo** (áthas, ovvero «felice»)
- **soggetto** (orm, ovvero «su di me»)

## Traduzione

Un programma di traduzione ingenuo potrebbe tradurre solo le parole, ignorando la struttura della frase.

✅ Se hai imparato una seconda (o una terza lingua, o anche più) lingue da adulto, potresti aver iniziato pensando nella tua lingua madre e traducendo mentalmente, parola per parola, un concetto nella seconda lingua, per poi pronunciare la traduzione. È ciò che fanno i programmi informatici di traduzione ingenui. È importante superare questa fase per acquisire scioltezza!

Una traduzione ingenua porta a traduzioni errate (e a volte esilaranti) : `I feel happy` si traduce letteralmente con `Mise bhraitheann athas` in irlandese. Significa (letteralmente) `me feel happy` e non è una frase irlandese valida. Sebbene l’inglese e l’irlandese siano lingue parlate su due isole molto vicine, sono lingue molto diverse, con strutture grammaticali differenti.

> Puoi guardare alcuni video sulle tradizioni linguistiche irlandesi, come [questo](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Approcci basati sul machine learning

Finora hai imparato l’approccio basato sulle regole formali all’elaborazione del linguaggio naturale. Un altro approccio consiste nell’ignorare il significato delle parole e _usare invece il machine learning per individuare schemi_. Questo può funzionare nella traduzione se si dispone di molto testo (un *corpus*) o di testi (*corpora*) sia nella lingua di origine sia in quella di destinazione.

Per esempio, considera il caso di *Orgoglio e pregiudizio*, un noto romanzo inglese scritto da Jane Austen nel 1813. Se consulti il libro in inglese e una traduzione umana del libro in *francese*, potresti individuare espressioni che in una lingua sono _tradotte in modo idiomatico_ nell’altra. Lo farai tra poco.

Per esempio, quando un’espressione inglese come `I have no money` viene tradotta letteralmente in francese, potrebbe diventare `Je n'ai pas de monnaie`. «Monnaie» è un falso amico francese insidioso, perché «money» e «monnaie» non sono sinonimi. Una traduzione migliore, come potrebbe farne una persona, sarebbe `Je n'ai pas d'argent`, perché rende meglio l’idea che non hai soldi (anziché «spiccioli», che è il significato di «monnaie»).

![monnaie](../../../../translated_images/it/monnaie.606c5fa8369d5c3b.webp)

> Immagine di [Jen Looper](https://twitter.com/jenlooper)

Se un modello ML dispone di un numero sufficiente di traduzioni umane su cui basarsi, può migliorare l’accuratezza delle traduzioni individuando schemi ricorrenti nei testi già tradotti da esperti madrelingua di entrambe le lingue.

### Esercizio facoltativo - traduzione automatica

`TextBlob.translate()` è stato rimosso da TextBlob 0.18.0. Gli esercizi locali sul sentiment qui sotto usano `TextBlob` e non richiedono un servizio di traduzione. Se vuoi esplorare la traduzione automatica, puoi facoltativamente usare `GoogleTranslator` dalla libreria `deep-translator` .

La traduzione in tempo reale è facoltativa. Se hai accesso a Internet e Google Translate è disponibile, installa le librerie nel tuo ambiente Python attivo:

```bash
python -m pip install deep-translator textblob
```

Prova la celebre prima riga di **Orgoglio e pregiudizio**. L’esecuzione di questo esempio invia la frase al servizio di traduzione esterno di Google, quindi usa solo questo testo pubblicato di Jane Austen, mai testi personali, privati o sensibili:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate può produrre una traduzione come: «C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!». Questo è un esempio illustrativo, non il risultato della tua esecuzione; il risultato esatto può cambiare con gli aggiornamenti del servizio.

Confrontala con la traduzione francese del libro del 1932, di V. Leconte e Ch. Pressoir:

«C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.»

La versione del 1932 include dettagli che non compaiono nella frase originale. Usa gli esempi per riflettere su come le scelte di traduzione possano influire sul significato e sul contesto; né la traduzione automatica né quella umana è sempre migliore.

> Che cosa succede qui? Dietro le quinte, `GoogleTranslator` usa Google Translate, un’IA sofisticata in grado di analizzare milioni di frasi per prevedere le formulazioni più adatte al compito. Questo esempio richiede una connessione Internet, ma non una chiave API. Il testo viene inviato a un servizio esterno, quindi non usare testi sensibili o privati. La disponibilità del servizio e i limiti di frequenza possono influire sull’esercizio.

Se non puoi accedere a Google Translate, oppure il servizio non è disponibile o ha raggiunto il limite di richieste, salta l’esempio in tempo reale e usa i due esempi qui sopra. Non devi conoscere il francese né installare una libreria: la frase inglese dice che ci si aspetta che un uomo ricco e non sposato desideri una moglie. Il brano del 1932 prosegue descrivendo i vicini che lo considerano un possibile marito per le loro figlie. Questo contesto ti aiuta a discutere il significato, ma la sola lunghezza non dimostra l’accuratezza o il tono. Poi rifletti su queste domande:

- Quali idee della frase inglese compaiono in ciascun esempio? Quale idea aggiuntiva compare nel brano del 1932?
- In che modo il contesto aggiunto influisce sul significato e sull’accuratezza?
- Che cosa noti riguardo alla lunghezza e alla formulazione? Quali valutazioni sul significato esatto o sul tono richiederebbero di conoscere il francese?
- L’aggiunta di dettagli rende automaticamente migliore una traduzione? Perché?

✅ Se la traduzione in tempo reale è disponibile, prova altre frasi. Confronta i risultati con gli esempi forniti e discutete quando possono essere utili diverse scelte di traduzione.

## Analisi del sentiment

Un altro ambito in cui il machine learning può funzionare molto bene è l’analisi del sentiment. Un approccio al sentiment che non usa il ML consiste nell’individuare parole ed espressioni «positive» e «negative». Poi, dato un nuovo testo, si calcola il valore totale delle parole positive, negative e neutre per determinare il sentiment complessivo. 

Questo approccio si lascia facilmente ingannare, come potresti aver visto nell’attività di Marvin: la frase `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` esprime un sentiment sarcastico e negativo, ma il semplice algoritmo rileva «fantastico», «meraviglioso», «contento» come positivi e «spreco», «perso» e «buio» come negativi. Il sentiment complessivo viene influenzato da queste parole contrastanti.

✅ Fermati un momento e pensa a come noi esseri umani comunichiamo il sarcasmo. L’intonazione svolge un ruolo importante. Prova a pronunciare la frase «Beh, quel film era fantastico» in modi diversi per scoprire come la voce trasmette il significato.

### Approcci basati sul ML

L’approccio basato sul ML consiste nel raccogliere manualmente testi positivi e negativi: tweet, recensioni di film o qualsiasi contenuto a cui una persona abbia assegnato un punteggio *e* un’opinione scritta. Poi si possono applicare tecniche NLP alle opinioni e ai punteggi, così da far emergere degli schemi (per esempio, nelle recensioni positive di film compare più spesso l’espressione «da Oscar» che in quelle negative, oppure le recensioni positive dei ristoranti usano «gourmet» molto più spesso di «disgustoso»).

> ⚖️ **Esempio**: Se lavorassi nell’ufficio di un politico e fosse in discussione una nuova legge, i cittadini potrebbero scrivere all’ufficio per email, esprimendo il proprio sostegno o la propria opposizione alla legge. Supponiamo che ti venga chiesto di leggere le email e dividerle in due gruppi, *a favore* e *contrarie*. Se le email fossero molte, potresti sentirti sopraffatto dal tentativo di leggerle tutte. Non sarebbe bello se un bot potesse leggerle tutte al posto tuo, capirle e dirti in quale gruppo collocare ciascuna email? 
> 
> Un modo per riuscirci è usare il machine learning. Addestreresti il modello con una parte delle email *contrarie* e una parte di quelle *a favore* . Il modello tenderebbe ad associare frasi e parole alla posizione contraria e a quella favorevole, *ma non capirebbe il contenuto*, saprebbe solo che determinate parole e schemi hanno più probabilità di comparire in un’email *contraria* o *favorevole* . Potresti provarlo con alcune email che non hai usato per addestrare il modello e verificare se giunge alla tua stessa conclusione. Poi, quando fossi soddisfatto dell’accuratezza del modello, potresti elaborare le email future senza doverle leggere una per una.

✅ Questo processo ti ricorda quelli che hai usato nelle lezioni precedenti?

## Esercizio - frasi e sentiment

Il sentiment si misura con una *polarità* da -1 a 1: -1 indica il sentiment più negativo e 1 quello più positivo. Il sentiment si misura anche con un punteggio da 0 a 1 per l’oggettività (0) e la soggettività. (1).

Dai un’altra occhiata a *Orgoglio e pregiudizio*. Il testo è disponibile qui su [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). L’esempio qui sotto mostra un breve programma che analizza il sentiment della prima e dell’ultima frase del libro e ne visualizza la polarità e la soggettività del sentiment,/oltre al punteggio di oggettività.

Questo esercizio viene eseguito localmente con TextBlob, incluso nei [requisiti del corso](../../../../requirements.txt). Se svolgi solo questo esercizio, installalo con `python -m pip install textblob` nel tuo ambiente attivo. Non hai bisogno di scaricare il libro né `deep-translator` di calcolare il punteggio di queste due frasi.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Leggi i valori di `polarity` e `subjectivity` stampati accanto a ciascuna frase. Quale frase TextBlob valuta come più positiva? Confronta la sua scelta con la tua lettura delle parole *buona fortuna* e *più calorosa gratitudine*.

## Sfida - verifica la polarità del sentiment

Il tuo compito è determinare, usando la polarità del sentiment, se *Orgoglio e pregiudizio* contiene più frasi assolutamente positive che assolutamente negative. Per questo compito, puoi supporre che un punteggio di polarità pari a 1 o -1 indichi rispettivamente un sentiment assolutamente positivo o negativo.

**Passaggi:**

1. Scegli **Plain Text UTF-8** nella [pagina del libro su Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Salvalo come `pride.txt` nella stessa cartella del notebook che eseguirai. Rimuovi i metadati all’inizio e alla fine, lasciando solo il testo del libro. Per questo esercizio sull’intero libro, TextBlob ha bisogno anche del tokenizer inglese di frasi di NLTK: esegui `python -m nltk.downloader punkt_tab` una volta nel tuo ambiente attivo.
2. Apri il file in Python ed estrai il contenuto come stringa
3. Crea un oggetto TextBlob usando la stringa del libro
4. Analizza ogni frase del libro con un ciclo
   1. Se la polarità è 1 o -1, salva la frase in un array o in una lista di messaggi positivi o negativi
5. Alla fine, stampa tutte le frasi positive e tutte quelle negative (separatamente) insieme al numero di frasi di ciascun tipo.

Ecco una [soluzione](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Verifica delle conoscenze

1. Il sentiment si basa sulle parole usate nella frase, ma il codice *capisce* le parole?
2. Ritieni che la polarità del sentiment sia accurata? In altre parole, sei *d’accordo* con i punteggi?
   1. In particolare, sei d’accordo o in disaccordo con la polarità assolutamente **positiva** delle seguenti frasi?
      * «Che padre eccellente avete, ragazze!», disse quando la porta fu chiusa.
      * «La vostra analisi del signor Darcy è terminata, immagino», disse Miss Bingley; «e ditemi, qual è il risultato?» «Ne sono perfettamente convinta: il signor Darcy non ha alcun difetto.»
      * Come accadono meravigliosamente queste cose!
      * Provo la più grande avversione al mondo per questo genere di cose.
      * Charlotte è un’eccellente amministratrice, ne sono certa.
      * «È davvero delizioso»!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Le 3 frasi seguenti hanno ricevuto un punteggio di sentiment assolutamente positivo, ma a un esame più attento non sono frasi positive. Perché l’analisi del sentiment le ha giudicate positive?
      * Sarò felice quando il suo soggiorno a Netherfield sarà terminato!» «Vorrei poter dire qualcosa per confortarti», rispose Elizabeth; «ma è del tutto fuori dalla mia portata.
      * Se solo potessi vederti felice!
      * La nostra angoscia, mia cara Lizzy, è davvero grande.
   3. Sei d’accordo o in disaccordo con la polarità assolutamente **negativa** delle frasi seguenti?
      - Tutti sono disgustati dal suo orgoglio.
      - «Vorrei sapere come si comporta con gli estranei». «Lo saprai, ma preparati a qualcosa di davvero terribile».
      - L’attesa fu terribile per Elizabeth.
      - Sarebbe terribile!

✅ Ogni appassionato di Jane Austen sa che spesso usa i suoi libri per criticare gli aspetti più ridicoli della società inglese del periodo della Reggenza. Elizabeth Bennett, la protagonista di *Orgoglio e pregiudizio*, è un’acuta osservatrice della società (come l’autrice) e il suo linguaggio è spesso ricco di sfumature. Persino Mr. Darcy (l’interesse amoroso della storia) nota l’uso giocoso e provocatorio che Elizabeth fa del linguaggio: «La conosco da abbastanza tempo da sapere che prova grande piacere nel professare occasionalmente opinioni che in realtà non sono le sue».

---

## 🚀 Sfida

Riesci a rendere Marvin ancora migliore estraendo altre caratteristiche dall’input dell’utente?

## [Quiz di fine lezione](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Ripasso e studio autonomo

Esistono molti modi per stimare il sentiment di un testo. Pensa alle applicazioni aziendali che potrebbero usare questa tecnica e a come potrebbero andare storte. Rivedi il testo di *Orgoglio e pregiudizio* negli esempi qui sopra: quale contesto o sfumatura sfugge a un punteggio basato sulle parole?

## Compito 

[Licenza poetica](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->