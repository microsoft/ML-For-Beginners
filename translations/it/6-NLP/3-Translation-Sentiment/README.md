# Traduzione e analisi del sentiment con il ML

Nelle lezioni precedenti hai imparato a creare un bot di base usando `TextBlob`, una libreria che integra il ML dietro le quinte per svolgere attività di NLP di base, come l'estrazione di sintagmi nominali. Un'altra sfida importante nella linguistica computazionale è la _traduzione_ accurata di una frase da una lingua parlata o scritta a un'altra.

## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/35)

La traduzione è un problema molto difficile, complicato dal fatto che esistono migliaia di lingue, ciascuna con regole grammaticali potenzialmente molto diverse. Un approccio consiste nel convertire le regole della grammatica formale di una lingua, come l'inglese, in una struttura indipendente dalla lingua, per poi tradurla riconvertendola in un'altra lingua. Questo approccio prevede i seguenti passaggi:

1. **Identificazione**. Identifica o contrassegna le parole della lingua di partenza come nomi, verbi e così via.
2. **Crea la traduzione**. Produci una traduzione diretta di ogni parola nel formato della lingua di destinazione.

### Esempio di frase, dall'inglese all'irlandese

In inglese, la frase _Mi sento felice_ è composta da tre parole, nell'ordine:

- **soggetto** (io)
- **verbo** (sento)
- **aggettivo** (felice)

Tuttavia, in irlandese la stessa frase ha una struttura grammaticale molto diversa: emozioni come "*felice*" o "*triste*" sono espresse come qualcosa che è *su* di te.

L'espressione inglese `I feel happy` in irlandese diventa `Tá athas orm`. Una *letterale* traduzione sarebbe `Happy is upon me`.

Un parlante irlandese che traducesse in inglese direbbe `I feel happy`, non `Happy is upon me`, perché capisce il significato della frase, anche se le parole e la struttura della frase sono diverse.

L'ordine formale della frase in irlandese è:

- **verbo** (Tá, ovvero è)
- **aggettivo** (áthas, ovvero felice)
- **soggetto** (orm, ovvero su di me)

## Traduzione

Un semplice programma di traduzione potrebbe tradurre solo le parole, ignorando la struttura della frase.

✅ Se da adulto hai imparato una seconda (o una terza lingua, o anche più) lingue, potresti aver iniziato pensando nella tua lingua madre, traducendo mentalmente parola per parola un concetto nella seconda lingua e poi pronunciando la traduzione. È ciò che fanno programmi di traduzione semplici. Per diventare fluenti è importante superare questa fase!

La traduzione semplice porta a traduzioni (e talvolta esilaranti) sbagliate: `I feel happy` si traduce letteralmente con `Mise bhraitheann athas` in irlandese. Ciò significa (letteralmente) `me feel happy` e non è una frase valida in irlandese. Anche se inglese e irlandese sono lingue parlate su due isole molto vicine, sono lingue molto diverse, con strutture grammaticali differenti.

> Puoi guardare alcuni video sulle tradizioni linguistiche irlandesi, come [questo](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Approcci basati sul machine learning

Finora hai imparato l'approccio basato sulle regole formali all'elaborazione del linguaggio naturale. Un altro approccio consiste nell'ignorare il significato delle parole e _usare invece il machine learning per individuare schemi_. Questo può funzionare nella traduzione se si dispone di molti testi (un *corpus*) o testi (*corpora*) sia nella lingua di partenza sia in quella di destinazione.

Per esempio, considera il caso di *Orgoglio e pregiudizio*, un celebre romanzo inglese scritto da Jane Austen nel 1813. Se consulti il libro in inglese e una traduzione umana del libro in *francese*, potresti individuare espressioni che in una lingua vengono _tradotte idiomaticamente_ nell'altra. Lo farai tra poco.

Per esempio, quando un'espressione inglese come `I have no money` viene tradotta letteralmente in francese, può diventare `Je n'ai pas de monnaie`. «Monnaie» è un insidioso falso amico francese: «money» e «monnaie» non sono sinonimi. Una traduzione migliore, che potrebbe fare una persona, sarebbe `Je n'ai pas d'argent`, perché esprime meglio il significato di non avere denaro (anziché «spiccioli», che è il significato di «monnaie»).

![monnaie](../../../../translated_images/it/monnaie.606c5fa8369d5c3b.webp)

> Immagine di [Jen Looper](https://twitter.com/jenlooper)

Se un modello di ML dispone di un numero sufficiente di traduzioni umane su cui basarsi, può migliorare l'accuratezza delle traduzioni individuando schemi comuni nei testi già tradotti da parlanti esperti di entrambe le lingue.

### Esercizio: traduzione

`TextBlob.translate()` è stato rimosso in TextBlob 0.18.0. Usa `GoogleTranslator` della libreria `deep-translator` per tradurre le frasi. Tieni `TextBlob` per l'esercizio di analisi del sentiment qui sotto.

Installa le librerie nel tuo ambiente Python attivo:

```bash
python -m pip install deep-translator textblob
```

Prova la celebre prima riga di **Orgoglio e pregiudizio**:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate può produrre una traduzione come: «È una verità universalmente riconosciuta che un uomo celibe in possesso di una buona fortuna debba aver bisogno di una moglie!». Il risultato esatto può cambiare man mano che il servizio viene aggiornato.

Si può sostenere che questa traduzione automatica sia in realtà molto più precisa della traduzione francese del libro del 1932, realizzata da V. Leconte e Ch. Pressoir:

«È una verità universale che uno scapolo dotato di una bella fortuna debba desiderare di sposarsi e, per quanto poco si sappia dei suoi sentimenti a tale riguardo, quando arriva in una nuova residenza, quest'idea è così ben radicata nella mente dei suoi vicini che lo considerano subito legittima proprietà dell'una o dell'altra delle loro figlie.»

In questo caso, la traduzione basata sul ML è migliore di quella del traduttore umano, che aggiunge inutilmente parole a quelle dell'autrice originale per «chiarezza».

> Che cosa sta succedendo? Dietro le quinte, `GoogleTranslator` usa Google Translate, una sofisticata IA in grado di analizzare milioni di frasi per prevedere le sequenze migliori per il compito in questione. Questo esempio richiede una connessione a Internet, ma non una chiave API. Il testo viene inviato a un servizio esterno, quindi non usare testi sensibili o privati. La disponibilità del servizio e i limiti di frequenza possono influire sull'esercizio.

✅ Prova altre frasi. Quale traduzione è migliore, quella del ML o quella umana? In quali casi?

## Analisi del sentiment

Un altro ambito in cui il machine learning può funzionare molto bene è l'analisi del sentiment. Un approccio al sentiment che non usa il ML consiste nell'individuare parole ed espressioni «positive» e «negative». Poi, dato un nuovo testo, si calcola il valore totale delle parole positive, negative e neutre per identificare il sentiment complessivo. 

Questo approccio si lascia facilmente ingannare, come forse hai visto nell'esercizio su Marvin: la frase `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` esprime un sentiment sarcastico e negativo, ma il semplice algoritmo rileva «fantastico», «meraviglioso» e «contento» come positivi e «spreco», «perso» e «buio» come negativi. Il sentiment complessivo viene influenzato da queste parole contrastanti.

✅ Fermati un attimo e pensa a come noi esseri umani comunichiamo il sarcasmo. L'intonazione ha un ruolo importante. Prova a pronunciare la frase «Beh, quel film era fantastico» in modi diversi per scoprire come la tua voce ne comunica il significato.

### Approcci basati sul ML

L'approccio basato sul ML consisterebbe nel raccogliere manualmente testi positivi e negativi: tweet, recensioni di film o qualsiasi altro testo a cui una persona abbia assegnato un punteggio *e* un'opinione scritta. Si possono quindi applicare tecniche di NLP alle opinioni e ai punteggi, facendo emergere degli schemi (per esempio, nelle recensioni positive di film compare più spesso l'espressione «da Oscar» che in quelle negative, mentre le recensioni positive dei ristoranti usano «gourmet» molto più spesso di «disgustoso»).

> ⚖️ **Esempio**: Se lavorassi nell'ufficio di un politico e fosse in discussione una nuova legge, i cittadini potrebbero scrivere all'ufficio per e-mail, a favore o contro quella legge. Immagina che ti venga chiesto di leggere le e-mail e dividerle in due gruppi, *a favore* e *contrarie*. Se le e-mail fossero tante, potresti sentirti sopraffatto all'idea di leggerle tutte. Non sarebbe bello se un bot potesse leggerle tutte per te, capirle e dirti in quale gruppo rientra ciascuna e-mail? 
> 
> Un modo per riuscirci è usare il machine learning. Addestreresti il modello con una parte delle e-mail *contrarie* e una parte di quelle *a favore* della legge. Il modello tenderebbe ad associare espressioni e parole alle posizioni contrarie e a quelle favorevoli, *ma non capirebbe il contenuto*, saprebbe soltanto che certe parole e certi schemi hanno più probabilità di comparire in un'e-mail *contraria* o *favorevole* . Potresti provarlo con alcune e-mail che non hai usato per addestrare il modello e vedere se giunge alla tua stessa conclusione. Poi, una volta soddisfatto della sua accuratezza, potresti elaborare le e-mail future senza doverle leggere una per una.

✅ Questo processo ti ricorda altri processi usati nelle lezioni precedenti?

## Esercizio: frasi e sentiment

Il sentiment si misura con una *polarità* da -1 a 1: -1 indica il sentiment più negativo e 1 quello più positivo. Il sentiment si misura anche con un punteggio da 0 a 1 per l'oggettività (0) e la soggettività (1).

Dai un'altra occhiata a *Orgoglio e pregiudizio*. di Jane Austen. Il testo è disponibile qui, su [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). L'esempio qui sotto mostra un breve programma che analizza il sentiment della prima e dell'ultima frase del libro e ne visualizza la polarità e la soggettività/e il punteggio di oggettività.

Dovresti usare la `TextBlob` libreria (descritta sopra) per determinare il sentiment `sentiment` (non devi scrivere da solo un calcolatore del sentiment) nel compito seguente.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Ecco il risultato:

```output
It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want # of a wife. has a sentiment of Sentiment(polarity=0.20952380952380953, subjectivity=0.27142857142857146)

Darcy, as well as Elizabeth, really loved them; and they were
     both ever sensible of the warmest gratitude towards the persons
      who, by bringing her into Derbyshire, had been the means of
      uniting them. has a sentiment of Sentiment(polarity=0.7, subjectivity=0.8)
```

## Sfida: verifica la polarità del sentiment

Il tuo compito è determinare, usando la polarità del sentiment, se *Orgoglio e pregiudizio* contiene più frasi assolutamente positive che assolutamente negative. Per questo compito, puoi supporre che un punteggio di polarità pari a 1 o -1 indichi rispettivamente un sentiment assolutamente positivo o negativo.

**Passaggi:**

1. Scarica una [copia di Orgoglio e pregiudizio](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm) da Project Gutenberg come file .txt. Rimuovi i metadati all'inizio e alla fine del file, lasciando solo il testo originale
2. Apri il file in Python ed estrai il contenuto come stringa
3. Crea un oggetto TextBlob usando la stringa del libro
4. Analizza ogni frase del libro in un ciclo
   1. Se la polarità è 1 o -1, memorizza la frase in un array o in una lista di messaggi positivi o negativi
5. Alla fine, stampa tutte le frasi positive e negative (separatamente) e il numero di ciascuna.

Ecco un esempio di [soluzione](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Verifica delle conoscenze

1. Il sentiment si basa sulle parole usate nella frase, ma il codice *capisce* le parole?
2. Secondo te la polarità del sentiment è accurata? In altre parole, *sei d'accordo* con i punteggi?
   1. In particolare, sei d'accordo o in disaccordo con la polarità assolutamente **positiva** delle frasi seguenti?
      * «Che padre eccellente avete, ragazze!», disse lei quando la porta si fu chiusa.
      * «La vostra valutazione del signor Darcy è terminata, presumo», disse Miss Bingley; «e ditemi, qual è il risultato?» «Sono perfettamente convinta che il signor Darcy non abbia alcun difetto.»
      * Come accadono meravigliosamente cose del genere!
      * Detesto profondamente questo genere di cose.
      * Charlotte è un'eccellente amministratrice, direi.
      * «È davvero delizioso!
      * Sono così felice!
      * La tua idea dei pony è deliziosa.
   2. Le tre frasi seguenti hanno ricevuto un punteggio di sentiment assolutamente positivo, ma a leggerle attentamente non sono frasi positive. Perché l'analisi del sentiment le ha considerate positive?
      * Sarò felice quando la sua permanenza a Netherfield sarà terminata!» «Vorrei poter dire qualcosa per confortarti», rispose Elizabeth, «ma non è affatto in mio potere.»
      * Se solo potessi vederti felice!
      * La nostra pena, cara Lizzy, è grandissima.
   3. Sei d'accordo o in disaccordo con la polarità assolutamente **negativa** delle frasi seguenti?
      - Tutti sono disgustati dal suo orgoglio.
      - «Vorrei sapere come si comporta con gli estranei.» «Lo saprai; ma preparati a qualcosa di davvero terribile.»
      - La pausa fu terribile per i sentimenti di Elizabeth.
      - Sarebbe terribile!

✅ Chiunque ami Jane Austen sa che spesso usa i suoi libri per criticare gli aspetti più ridicoli della società inglese dell'età della Reggenza. Elizabeth Bennet, la protagonista di *Orgoglio e pregiudizio*, è un'acuta osservatrice della società (proprio come l'autrice) e il suo linguaggio è spesso ricco di sfumature. Anche il signor Darcy, (l'interesse amoroso della storia,) nota il modo giocoso e pungente in cui Elizabeth usa il linguaggio: «Ho avuto il piacere di conoscerti abbastanza a lungo da sapere che ti diverti molto a esprimere di tanto in tanto opinioni che in realtà non sono le tue.»

---

## 🚀Sfida

Riesci a rendere Marvin ancora migliore estraendo altre caratteristiche dai dati inseriti dall'utente?

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Ripasso e studio autonomo

Esistono molti modi per estrarre il sentiment dai testi. Pensa alle applicazioni aziendali che potrebbero avvalersi di questa tecnica. Rifletti su come potrebbe andare storto. Scopri di più sui sofisticati sistemi pronti per l'uso aziendale che analizzano il sentiment, come [Azure Text Analysis](https://docs.microsoft.com/azure/cognitive-services/Text-Analytics/how-tos/text-analytics-how-to-sentiment-analysis?tabs=version-3-1?WT.mc_id=academic-77952-leestott). Prova alcune delle frasi di Orgoglio e pregiudizio riportate sopra e verifica se è in grado di rilevarne le sfumature.

## Compito 

[Licenza poetica](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->