# Attività e tecniche comuni di elaborazione del linguaggio naturale

Per la maggior parte delle *attività di elaborazione del linguaggio naturale* , il testo da elaborare deve essere suddiviso, esaminato e i risultati devono essere archiviati o confrontati con regole e insiemi di dati. Queste attività consentono al programmatore di ricavare il _significato_ o _l'intento_ o soltanto la _frequenza_ di termini e parole in un testo.

## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Scopriamo alcune tecniche comuni usate per elaborare il testo. Combinate con l'apprendimento automatico, queste tecniche ti aiutano ad analizzare grandi quantità di testo in modo efficiente. Prima di applicare l'apprendimento automatico a queste attività, però, cerchiamo di comprendere i problemi che incontra uno specialista di NLP.

## Attività comuni nell'NLP

Esistono diversi modi per analizzare un testo su cui stai lavorando. Puoi svolgere varie attività e, attraverso di esse, acquisire una comprensione del testo e trarre conclusioni. Di solito svolgi queste attività in sequenza.

### Tokenizzazione

Probabilmente la prima operazione che la maggior parte degli algoritmi NLP deve eseguire consiste nel suddividere il testo in token, o parole. Anche se sembra semplice, tenere conto della punteggiatura e dei delimitatori di parole e frasi delle diverse lingue può essere complicato. Potresti dover usare vari metodi per determinare i confini.

![tokenizzazione](../../../../translated_images/it/tokenization.1641a160c66cd2d9.webp)
> Tokenizzazione di una frase tratta da **Orgoglio e pregiudizio**. Infografica di [Jen Looper](https://twitter.com/jenlooper)

### Embedding

[Gli embedding delle parole](https://wikipedia.org/wiki/Word_embedding) sono un modo per convertire numericamente i dati testuali. Gli embedding sono realizzati in modo tale che le parole con significati simili, o usate insieme, si raggruppino.

![embedding delle parole](../../../../translated_images/it/embedding.2cf8953c4b3101d1.webp)
> «Ho il massimo rispetto per i tuoi nervi, sono vecchi amici miei.» - Embedding delle parole per una frase tratta da **Orgoglio e pregiudizio**. Infografica di [Jen Looper](https://twitter.com/jenlooper)

✅ Prova [questo interessante strumento](https://projector.tensorflow.org/) per sperimentare con gli embedding delle parole. Facendo clic su una parola vengono mostrati gruppi di parole simili: «toy» si raggruppa con «disney», «lego», «playstation» e «console».

### Analisi sintattica e tagging delle parti del discorso

A ogni parola tokenizzata può essere assegnata una parte del discorso: nome, verbo o aggettivo. La frase `the quick red fox jumped over the lazy brown dog` potrebbe essere annotata con le parti del discorso così: fox = nome, jumped = verbo.

![analisi sintattica](../../../../translated_images/it/parse.d0c5bbe1106eae8f.webp)

> Analisi sintattica di una frase tratta da **Orgoglio e pregiudizio**. Infografica di [Jen Looper](https://twitter.com/jenlooper)

L'analisi sintattica consiste nel riconoscere quali parole sono collegate tra loro in una frase; per esempio, `the quick red fox jumped` è una sequenza aggettivo-nome-verbo, distinta dalla `lazy brown dog` sequenza.  

### Frequenze di parole e frasi

Una procedura utile per analizzare un ampio insieme di testi consiste nel creare un dizionario di ogni parola o frase d'interesse e indicare quante volte compare. La frase `the quick red fox jumped over the lazy brown dog` ha una frequenza di 2 per «the».

Vediamo un esempio di testo in cui contiamo la frequenza delle parole. La poesia The Winners di Rudyard Kipling contiene i seguenti versi:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Poiché le frequenze delle frasi possono distinguere o ignorare le maiuscole, a seconda delle necessità, la frase `a friend` ha una frequenza di 2 e `the` ha una frequenza di 6, mentre `travels` è 2.

### N-grammi

Un testo può essere suddiviso in sequenze di parole di lunghezza prestabilita: una sola parola (unigramma), due parole (bigrammi), tre parole (trigrammi) o un numero qualsiasi di parole (n-grammi).

Per esempio, `the quick red fox jumped over the lazy brown dog` con un punteggio n-gramma pari a 2 si ottengono i seguenti n-grammi:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Potrebbe essere più facile visualizzarlo come una finestra che scorre sopra la frase. Ecco un esempio con n-grammi di 3 parole: in ogni frase l'n-gramma è in grassetto:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![finestra scorrevole sugli n-grammi](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Valore dell'n-gramma: 3. Infografica di [Jen Looper](https://twitter.com/jenlooper)

### Estrazione dei sintagmi nominali

Nella maggior parte delle frasi c'è un nome che funge da soggetto o da oggetto. In inglese spesso è possibile riconoscerlo perché è preceduto da «a», «an» o «the». Individuare il soggetto o l'oggetto di una frase «estraendo il sintagma nominale» è un'attività comune nell'NLP quando si cerca di comprenderne il significato.

✅ Nella frase «Non riesco a fissare l'ora, né il luogo, né lo sguardo o le parole che posero le basi. È passato troppo tempo. Ero già nel mezzo quando mi resi conto di aver cominciato», riesci a individuare i sintagmi nominali?

Nella frase `the quick red fox jumped over the lazy brown dog` ci sono 2 sintagmi nominali: **quick red fox** e **lazy brown dog**.

### Analisi del sentiment

Una frase o un testo possono essere analizzati per determinarne il sentiment, ovvero quanto siano *positivi* o *negativi* . Il sentiment si misura in termini di *polarità* e *oggettività/soggettività*. La polarità si misura da -1,0 a 1,0 (da negativo a positivo) e da 0,0 a 1,0 (da più oggettivo a più soggettivo).

✅ Più avanti imparerai che esistono diversi modi per determinare il sentiment usando l'apprendimento automatico. Un modo consiste nell'usare un elenco di parole e frasi classificate come positive o negative da un esperto umano e applicare quel modello al testo per calcolare un punteggio di polarità. Riesci a immaginare in quali casi potrebbe funzionare e in quali meno bene?

Gli strumenti NLP apprendono schemi dal testo usato per crearli, quindi possono comportarsi diversamente in lingue, dialetti e contesti culturali differenti. Un punteggio di sentiment potrebbe non cogliere il sarcasmo, le espressioni idiomatiche, le negazioni o il contesto della conversazione. Considera il punteggio un indizio da approfondire, non un giudizio su una persona.

### Flessione

La flessione consente di partire da una parola e ricavarne la forma singolare o plurale.

### Lemmatizzazione

Un *lemma* è la forma base o voce principale di un insieme di parole; per esempio, *flew*, *flies*, *flying* hanno come lemma il verbo *fly*.

Esistono anche database utili per chi fa ricerca nell'NLP, in particolare:

### WordNet

[WordNet](https://wordnet.princeton.edu/) è un database di parole, sinonimi, antonimi e molti altri dettagli per ogni parola in numerose lingue. È estremamente utile per creare traduzioni, correttori ortografici o strumenti linguistici di qualsiasi tipo.

## Librerie NLP

Per fortuna non devi realizzare da solo tutte queste tecniche: sono disponibili eccellenti librerie Python che le rendono molto più accessibili agli sviluppatori non specializzati nell'elaborazione del linguaggio naturale o nell'apprendimento automatico. Le prossime lezioni ne includono altri esempi, ma qui imparerai alcuni esempi utili per affrontare l'attività successiva.

### Esercizio: usare la libreria `TextBlob` library

Usiamo una libreria chiamata TextBlob, che contiene API utili per affrontare questo tipo di attività. TextBlob «si fonda sulle solide basi di [NLTK](https://nltk.org) e [pattern](https://github.com/clips/pattern), e funziona bene con entrambe». La sua API include una notevole quantità di funzionalità di apprendimento automatico.

> Nota: è disponibile una utile guida [Quick Start](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) per TextBlob, consigliata agli sviluppatori Python esperti 

Quando si cerca di individuare *sintagmi nominali*, TextBlob offre diverse opzioni di estrattori per trovare i sintagmi nominali. 

1. Dai un'occhiata a `ConllExtractor`.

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

    > Che cosa succede qui? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) è «un estrattore di sintagmi nominali che usa l'analisi dei costituenti, addestrato con il corpus di addestramento ConLL-2000». ConLL-2000 si riferisce alla conferenza del 2000 sull'apprendimento computazionale del linguaggio naturale. Ogni anno la conferenza ospitava un workshop dedicato a un problema complesso dell'NLP; nel 2000 il tema era il chunking nominale. Un modello è stato addestrato sul Wall Street Journal, usando «le sezioni 15-18 come dati di addestramento (211727 token) e la sezione 20 come dati di test (47377 token)». Puoi leggere l'articolo sulla [condivisione del compito](https://aclanthology.org/W00-0726/) e i [risultati](https://ifarm.nl/erikt/research/np-chunking.html).

### Sfida: migliorare il tuo bot con l'NLP

Nella lezione precedente hai creato un bot di domande e risposte molto semplice. Ora renderai Marvin un po' più empatico analizzando il sentiment del tuo input e stampando una risposta adeguata. Dovrai anche identificare un `noun_phrase` e chiedere informazioni al riguardo.

Ecco i passaggi per creare un bot conversazionale migliore:

1. Stampa le istruzioni che spiegano all'utente come interagire con il bot
2. Avvia il ciclo 
   1. Accetta l'input dell'utente
   2. Se l'utente ha chiesto di uscire, termina
   3. Elabora l'input dell'utente e determina la risposta appropriata in base al sentiment
   4. Se nel sentiment viene rilevato un sintagma nominale, volgilo al plurale e chiedi all'utente altre informazioni su quell'argomento
   5. Stampa la risposta
3. torna al passaggio 2

Ecco uno snippet di codice per determinare il sentiment usando TextBlob. Nota che ci sono solo quattro *gradazioni* di risposta al sentiment (ma puoi aggiungerne altre, se vuoi):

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

Ecco un esempio di output che può esserti d'aiuto (l'input dell'utente è sulle righe che iniziano con >):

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

Una possibile soluzione all'attività è [qui](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Verifica delle conoscenze

1. Pensi che le risposte empatiche possano «ingannare» qualcuno facendogli credere che il bot l'abbia davvero capito?
2. Individuare il sintagma nominale rende il bot più «credibile»?
3. Perché sarebbe utile estrarre un «sintagma nominale» da una frase?

---

Implementa il bot dell'esercizio precedente e provalo con un amico. Riesce a ingannarlo? Puoi rendere il tuo bot più «credibile»?

## 🚀 Sfida

Scegli un'attività dell'esercizio precedente e prova a implementarla. Prova il bot con un amico. Riesce a ingannarlo? Puoi rendere il tuo bot più «credibile»?

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Ripasso e studio autonomo

Nelle prossime lezioni imparerai di più sull'analisi del sentiment. Approfondisci questa interessante tecnica leggendo articoli come questi su [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Compito 

[Fai parlare il bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->