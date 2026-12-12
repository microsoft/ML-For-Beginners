# Attività e tecniche comuni di elaborazione del linguaggio naturale

Per la maggior parte delle *attività di elaborazione del linguaggio naturale* , il testo da elaborare deve essere suddiviso, esaminato e i risultati archiviati o incrociati con regole e set di dati. Queste attività consentono al programmatore di ricavare il _significato_ o _l’intento_ o soltanto la _frequenza_ di termini e parole in un testo.

## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Scopriamo alcune tecniche comuni usate per elaborare il testo. Combinate con l’apprendimento automatico, queste tecniche ti aiutano ad analizzare in modo efficiente grandi quantità di testo. Prima di applicare l’apprendimento automatico a queste attività, però, cerchiamo di capire quali problemi deve affrontare uno specialista di NLP.

## Attività comuni nell’NLP

Esistono diversi modi per analizzare un testo su cui stai lavorando. Puoi svolgere varie attività che ti permettono di comprendere il testo e trarre conclusioni. In genere, queste attività vengono svolte in sequenza.

### Tokenizzazione

Probabilmente, la prima cosa che devono fare la maggior parte degli algoritmi di NLP è suddividere il testo in token, o parole. Anche se sembra semplice, tenere conto della punteggiatura e dei diversi delimitatori di parole e frasi delle varie lingue può essere complicato. Potrebbe essere necessario usare diversi metodi per individuare i confini.

![tokenizzazione](../../../../translated_images/it/tokenization.1641a160c66cd2d9.webp)
> Tokenizzazione di una frase tratta da **Orgoglio e pregiudizio**. Infografica di [Jen Looper](https://twitter.com/jenlooper)

### Rappresentazioni vettoriali

[Le rappresentazioni vettoriali delle parole](https://wikipedia.org/wiki/Word_embedding) sono un modo per convertire numericamente i dati testuali. Le parole vengono rappresentate in modo che quelle con significati simili, o usate insieme, si raggruppino tra loro.

![rappresentazioni vettoriali delle parole](../../../../translated_images/it/embedding.2cf8953c4b3101d1.webp)
> «Ho il massimo rispetto per i tuoi nervi: sono miei vecchi amici.» - Rappresentazioni vettoriali delle parole in una frase tratta da **Orgoglio e pregiudizio**. Infografica di [Jen Looper](https://twitter.com/jenlooper)

✅ Prova [questo interessante strumento](https://projector.tensorflow.org/) per sperimentare con le rappresentazioni vettoriali delle parole. Facendo clic su una parola vengono mostrati gruppi di parole simili: «toy» si raggruppa con «disney», «lego», «playstation» e «console».

### Analisi sintattica e tagging delle parti del discorso

A ogni parola tokenizzata può essere assegnata una parte del discorso: sostantivo, verbo o aggettivo. La frase `the quick red fox jumped over the lazy brown dog` potrebbe essere etichettata così: fox = sostantivo, jumped = verbo.

![analisi sintattica](../../../../translated_images/it/parse.d0c5bbe1106eae8f.webp)

> Analisi sintattica di una frase tratta da **Orgoglio e pregiudizio**. Infografica di [Jen Looper](https://twitter.com/jenlooper)

L’analisi sintattica individua le relazioni tra le parole di una frase; per esempio `the quick red fox jumped` è una sequenza aggettivo-sostantivo-verbo, distinta dalla `lazy brown dog` sequenza.  

### Frequenze di parole ed espressioni

Una procedura utile per analizzare un corpus testuale di grandi dimensioni consiste nel creare un dizionario di tutte le parole o espressioni di interesse e indicare quante volte compaiono. L’espressione `the quick red fox jumped over the lazy brown dog` ha una frequenza di 2 per «the».

Esaminiamo un esempio di testo in cui contiamo la frequenza delle parole. La poesia The Winners di Rudyard Kipling contiene il seguente verso:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Poiché la frequenza delle espressioni può ignorare o distinguere le maiuscole, secondo necessità, l’espressione `a friend` ha una frequenza di 2 e `the` ha una frequenza di 6, mentre `travels` è 2.

### N-grammi

Un testo può essere suddiviso in sequenze di parole di una lunghezza prestabilita: una sola parola (unigramma), due parole (bigrammi), tre parole (trigrammi) o un numero qualsiasi di parole (n-grammi).

Per esempio `the quick red fox jumped over the lazy brown dog` con un punteggio n-gramma pari a 2 produce i seguenti n-grammi:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Può essere più facile visualizzarlo come una finestra scorrevole sulla frase. Ecco gli n-grammi di 3 parole: in ogni frase l’n-gramma è in grassetto:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![finestra scorrevole degli n-grammi](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> N-gramma di valore 3: infografica di [Jen Looper](https://twitter.com/jenlooper)

### Estrazione di sintagmi nominali

Nella maggior parte delle frasi c’è un sostantivo che funge da soggetto o da complemento oggetto. In inglese, spesso è riconoscibile perché è preceduto da «a», «an» o «the». Individuare il soggetto o il complemento oggetto di una frase «estraendo il sintagma nominale» è un’attività comune nell’NLP quando si cerca di comprenderne il significato.

✅ Nella frase «Non riesco a fissare l’ora, né il luogo, né lo sguardo o le parole che posero le fondamenta. È passato troppo tempo. Ero nel mezzo prima di rendermi conto di aver cominciato.», riesci a individuare i sintagmi nominali?

Nella frase `the quick red fox jumped over the lazy brown dog` ci sono 2 sintagmi nominali: **quick red fox** e **lazy brown dog**.

### Analisi del sentiment

Una frase o un testo può essere analizzato per determinarne il sentiment, cioè quanto sia *positivo* o *negativo. Il sentiment si misura in termini di* polarità *e* oggettività *soggettività/La polarità si misura da -1,0 a 1,0*. da negativo a positivo (e da 0,0 a 1,0) da più oggettivo a più soggettivo (✅ Più avanti imparerai che esistono diversi modi per determinare il sentiment usando l’apprendimento automatico. Un metodo consiste nell’usare un elenco di parole ed espressioni classificate da un esperto umano come positive o negative e applicare quel modello al testo per calcolare un punteggio di polarità. Riesci a immaginare in quali circostanze funzionerebbe e in quali meno?).

Inflessione

### L’inflessione permette di partire da una parola e ricavarne la forma singolare o plurale.

Lemmatizzazione

### Un

lemma *è la radice o forma di citazione di un insieme di parole, per esempio* flew *flies*, *flying*, *hanno come lemma il verbo* fly *Esistono anche database utili per chi fa ricerca nell’NLP, in particolare:*.

WordNet

### WordNet

[è un database di parole, sinonimi, contrari e molte altre informazioni per ogni parola in numerose lingue. È estremamente utile per creare traduzioni, correttori ortografici o strumenti linguistici di qualsiasi tipo.](https://wordnet.princeton.edu/) Librerie NLP

## Per fortuna, non devi sviluppare da solo tutte queste tecniche: esistono ottime librerie Python che le rendono molto più accessibili agli sviluppatori che non sono specializzati nell’elaborazione del linguaggio naturale o nell’apprendimento automatico. Le prossime lezioni includono altri esempi, ma qui imparerai alcuni esempi utili per affrontare l’attività successiva.

Esercizio: usare la libreria

### Usiamo una libreria chiamata TextBlob, che contiene API utili per affrontare questo tipo di attività. TextBlob «si basa sulle solide fondamenta di `TextBlob` NLTK

e [pattern](https://nltk.org) e funziona bene con entrambe». La sua API incorpora una quantità considerevole di apprendimento automatico. [Nota: per TextBlob è disponibile un’utile guida](https://github.com/clips/pattern)Introduzione rapida

> consigliata agli sviluppatori Python esperti [Per individuare](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) sintagmi nominali 

TextBlob offre diverse opzioni di estrattori per trovare i sintagmi nominali. *Esamina*, Ecco un esempio di codice per determinare il sentiment usando TextBlob. Nota che ci sono soltanto quattro 

1. gradazioni `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > di risposta al sentiment [ma puoi aggiungerne altre, se vuoi](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) Ecco un esempio di output da usare come riferimento (l’input dell’utente si trova nelle righe che iniziano con) Una possibile soluzione all’attività è (qui)✅ Verifica delle conoscenze [Pensi che le risposte empatiche possano «ingannare» qualcuno facendogli credere che il bot lo abbia davvero capito?](https://www.clips.uantwerpen.be/conll2000/chunking/) Individuare il sintagma nominale rende il bot più «credibile»? [Perché estrarre un «sintagma nominale» da una frase potrebbe essere utile?](https://ifarm.nl/erikt/research/np-chunking.html).

### Implementa il bot dell’esercizio precedente e provalo con un amico. Riesce a ingannarlo? Puoi rendere il tuo bot più «credibile»?

🚀 Sfida `noun_phrase` Scegli un’attività dell’esercizio precedente e prova a implementarla. Prova il bot con un amico. Riesce a ingannarlo? Puoi rendere il tuo bot più «credibile»?

Quiz dopo la lezione

1. Ripasso e studio autonomo
2. Nelle prossime lezioni imparerai di più sull’analisi del sentiment. Approfondisci questa interessante tecnica leggendo articoli come quelli disponibili su 
   1. KDNuggets
   2. Compito
   3. Fai parlare il bot a sua volta.
   4. Tokenizzazione
   5. Tokenizzazione
3. Rappresentazioni vettoriali

rappresentazioni vettoriali delle parole *ha una frequenza di 2 e* ha una frequenza di 6, mentre (è 2.):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

unigramma (bigrammi >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

trigrammi [n-grammi](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

finestra scorrevole degli n-grammi

1. quick red fox
2. lazy brown dog
3. sintagma nominale

---

sintagmi nominali

## lemma

Lemmatizzazione

## [analisi del sentiment](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Tokenizzazione

Rappresentazioni vettoriali [Analisi sintattica](https://www.kdnuggets.com/tag/nlp)

## Frequenze di parole ed espressioni 

[N-grammi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->