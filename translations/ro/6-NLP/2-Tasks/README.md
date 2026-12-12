# Sarcini și tehnici comune de procesare a limbajului natural

Pentru majoritatea *sarcinilor de procesare a limbajului natural* textul care urmează să fie procesat trebuie împărțit în unități, analizat, iar rezultatele trebuie stocate sau corelate cu reguli și seturi de date. Aceste sarcini îi permit programatorului să deducă _sensul_ sau _intenția_ sau doar _frecvența_ termenilor și cuvintelor dintr-un text.

## [Chestionar înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Să descoperim tehnicile comune folosite pentru procesarea textului. Combinate cu învățarea automată, aceste tehnici te ajută să analizezi eficient cantități mari de text. Totuși, înainte de a aplica învățarea automată acestor sarcini, să înțelegem problemele cu care se confruntă un specialist în procesarea limbajului natural.

## Sarcini comune în procesarea limbajului natural

Există diferite moduri de a analiza un text la care lucrezi. Poți efectua anumite sarcini, iar prin intermediul lor poți înțelege textul și trage concluzii. De obicei, efectuezi aceste sarcini într-o anumită ordine.

### Tokenizare

Probabil, primul lucru pe care trebuie să-l facă majoritatea algoritmilor de procesare a limbajului natural este să împartă textul în tokenuri sau cuvinte. Deși pare simplu, gestionarea punctuației și a delimitatorilor de cuvinte și propoziții din diferite limbi poate complica lucrurile. Este posibil să fie nevoie să folosești diverse metode pentru a determina delimitările.

![tokenizare](../../../../translated_images/ro/tokenization.1641a160c66cd2d9.webp)
> Tokenizarea unei propoziții din **Mândrie și prejudecată**. Infografic realizat de [Jen Looper](https://twitter.com/jenlooper)

### Vectori de cuvinte

[Vectorii de cuvinte](https://wikipedia.org/wiki/Word_embedding) sunt o modalitate de a converti numeric datele textuale. Vectorii sunt creați astfel încât cuvintele cu sensuri asemănătoare sau cuvintele folosite împreună să formeze grupuri.

![vectori de cuvinte](../../../../translated_images/ro/embedding.2cf8953c4b3101d1.webp)
> „Am cel mai mare respect pentru nervii dumneavoastră; sunt vechii mei prieteni.” - Vectori de cuvinte pentru o propoziție din **Mândrie și prejudecată**. Infografic realizat de [Jen Looper](https://twitter.com/jenlooper)

✅ Încearcă [acest instrument interesant](https://projector.tensorflow.org/) pentru a experimenta cu vectorii de cuvinte. Dacă dai clic pe un cuvânt, sunt afișate grupuri de cuvinte similare: „toy” se grupează cu „disney”, „lego”, „playstation” și „console”.

### Analiză sintactică și etichetare gramaticală

Fiecărui cuvânt tokenizat i se poate atribui o parte de vorbire - substantiv, verb sau adjectiv. Propoziția `the quick red fox jumped over the lazy brown dog` ar putea fi etichetată gramatical astfel: fox = substantiv, jumped = verb.

![analiză sintactică](../../../../translated_images/ro/parse.d0c5bbe1106eae8f.webp)

> Analiza sintactică a unei propoziții din **Mândrie și prejudecată**. Infografic realizat de [Jen Looper](https://twitter.com/jenlooper)

Analiza sintactică identifică relațiile dintre cuvintele dintr-o propoziție - de exemplu, `the quick red fox jumped` este o secvență adjectiv-substantiv-verb, distinctă de `lazy brown dog` secvență.  

### Frecvența cuvintelor și a expresiilor

O procedură utilă atunci când analizezi un volum mare de text este să creezi un dicționar cu fiecare cuvânt sau expresie de interes și cu frecvența apariției sale. Expresia `the quick red fox jumped over the lazy brown dog` are o frecvență de 2 pentru „the”.

Să analizăm un exemplu de text în care numărăm frecvența cuvintelor. Poemul The Winners, de Rudyard Kipling, conține următoarea strofă:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Deoarece frecvențele expresiilor pot ține cont sau nu de diferența dintre majuscule și minuscule, după cum este necesar, expresia `a friend` are o frecvență de 2, iar expresia `the` are o frecvență de 6, iar expresia `travels` are frecvența 2.

### N-grame

Un text poate fi împărțit în secvențe de cuvinte cu o lungime stabilită: un singur cuvânt, o (unigramă), două cuvinte, (bigramă), trei cuvinte, (trigramă) sau orice număr de cuvinte, (n-grame).

De exemplu, `the quick red fox jumped over the lazy brown dog` cu un scor de n-grame egal cu 2 produce următoarele n-grame:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Poate fi mai ușor să vizualizezi acest lucru ca pe o fereastră glisantă peste propoziție. Iată un exemplu pentru n-grame de 3 cuvinte; n-grama este evidențiată cu caractere aldine în fiecare propoziție:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![fereastră glisantă pentru n-grame](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Valoarea n-gramei 3: infografic realizat de [Jen Looper](https://twitter.com/jenlooper)

### Extragerea grupurilor nominale

În majoritatea propozițiilor, există un substantiv care este subiectul sau obiectul propoziției. În engleză, acesta poate fi adesea identificat prin prezența lui „a”, „an” sau „the” înaintea sa. Identificarea subiectului sau a obiectului unei propoziții prin „extragerea grupului nominal” este o sarcină comună în procesarea limbajului natural, folosită pentru a încerca să se înțeleagă sensul unei propoziții.

✅ În propoziția „I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.”, poți identifica grupurile nominale?

În propoziția `the quick red fox jumped over the lazy brown dog` există 2 grupuri nominale: **quick red fox** și **lazy brown dog**.

### Analiza sentimentelor

O propoziție sau un text poate fi analizat pentru a determina sentimentul exprimat, adică cât de *pozitiv* sau *negativ* este. Sentimentul este măsurat prin *polaritate* și *obiectivitate/subiectivitate*. Polaritatea se măsoară de la -1,0 la 1,0 (de la negativ la pozitiv) iar 0,0 la 1,0 (de la cel mai obiectiv la cel mai subiectiv).

✅ Mai târziu vei afla că există diferite modalități de a determina sentimentul folosind învățarea automată, dar o metodă constă în a avea o listă de cuvinte și expresii clasificate de un expert uman drept pozitive sau negative și în a aplica acel model textului pentru a calcula un scor de polaritate. Îți poți da seama în ce situații ar funcționa bine și în care mai puțin bine?

### Flexiune

Flexiunea îți permite să pornești de la un cuvânt și să obții forma sa de singular sau plural.

### Lematizare

O *lemă* este forma de bază sau cuvântul-titlu pentru un grup de cuvinte; de exemplu, *flew*, *flies*, *flying* au ca lemă verbul *fly*.

Există și baze de date utile pentru cercetătorii din domeniul procesării limbajului natural, în special:

### WordNet

[WordNet](https://wordnet.princeton.edu/) este o bază de date cu cuvinte, sinonime, antonime și multe alte informații despre fiecare cuvânt din numeroase limbi. Este extrem de utilă atunci când se încearcă crearea de traduceri, corectoare ortografice sau instrumente lingvistice de orice fel.

## Biblioteci pentru procesarea limbajului natural

Din fericire, nu trebuie să construiești singur toate aceste tehnici, deoarece există biblioteci Python excelente care le fac mult mai accesibile dezvoltatorilor care nu sunt specializați în procesarea limbajului natural sau în învățarea automată. Următoarele lecții includ mai multe exemple, dar aici vei învăța câteva exemple utile pentru următoarea sarcină.

### Exercițiu - folosind `TextBlob` biblioteca

Să folosim o bibliotecă numită TextBlob, deoarece conține API-uri utile pentru abordarea acestor tipuri de sarcini. TextBlob „se sprijină pe umerii uriașilor [NLTK](https://nltk.org) și [pattern](https://github.com/clips/pattern)și funcționează bine cu ambele.” API-ul său include o cantitate considerabilă de învățare automată.

> Notă: este disponibil un ghid util de [Pornire rapidă](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) pentru TextBlob, recomandat dezvoltatorilor Python cu experiență 

Când încerci să identifici *grupuri nominale*, TextBlob oferă mai multe opțiuni de extractoare pentru găsirea grupurilor nominale. 

1. Aruncă o privire la `ConllExtractor`.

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

    > Ce se întâmplă aici? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) este „Un extractor de grupuri nominale care folosește analiza sintactică pe segmente, antrenată cu corpusul de antrenare ConLL-2000.” ConLL-2000 se referă la Conferința din 2000 despre Învățarea Computațională a Limbajului Natural. În fiecare an, conferința a găzduit un atelier pentru a aborda o problemă dificilă din domeniul procesării limbajului natural; în 2000, problema a fost identificarea grupurilor nominale. Un model a fost antrenat pe Wall Street Journal, folosind „secțiunile 15-18 drept date de antrenare (211727 de tokenuri) și secțiunea 20 drept date de testare (47377 de tokenuri)”. Poți consulta procedurile folosite [aici](https://www.clips.uantwerpen.be/conll2000/chunking/) și [rezultatele](https://ifarm.nl/erikt/research/np-chunking.html).

### Provocare - îmbunătățește-ți botul cu procesarea limbajului natural

În lecția anterioară ai creat un bot foarte simplu de întrebări și răspunsuri. Acum îl vei face pe Marvin puțin mai empatic, analizând sentimentul din mesajul introdus și afișând un răspuns potrivit. De asemenea, va trebui să identifici un `noun_phrase` și să întrebi despre acesta.

Pașii pentru a construi un bot conversațional mai bun:

1. Afișează instrucțiuni care îi explică utilizatorului cum să interacționeze cu botul
2. Pornește bucla 
   1. Primește mesajul utilizatorului
   2. Dacă utilizatorul a cerut să iasă, atunci ieși
   3. Procesează mesajul utilizatorului și determină un răspuns adecvat în funcție de sentiment
   4. Dacă sentimentul conține un grup nominal, pune-l la plural și cere mai multe informații despre acel subiect
   5. Afișează răspunsul
3. revino la pasul 2

Iată fragmentul de cod care determină sentimentul folosind TextBlob. Reține că există doar patru *niveluri* de răspunsuri în funcție de sentiment (dar poți avea mai multe, dacă dorești):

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

Iată un exemplu de rezultat care te poate ghida (mesajul utilizatorului apare pe liniile care încep cu >):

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

O posibilă soluție pentru sarcină este [aici](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Verificarea cunoștințelor

1. Crezi că răspunsurile empatice ar putea „păcăli” pe cineva, făcându-l să creadă că botul l-a înțeles cu adevărat?
2. Identificarea grupului nominal face botul mai „convingător”?
3. De ce ar fi utilă extragerea unui „grup nominal” dintr-o propoziție?

---

Implementează botul din verificarea cunoștințelor anterioară și testează-l pe un prieten. Îl poate păcăli? Îți poți face botul mai „convingător”?

## 🚀 Provocare

Alege o sarcină din verificarea cunoștințelor anterioară și încearcă să o implementezi. Testează botul pe un prieten. Îl poate păcăli? Îți poți face botul mai „convingător”?

## [Chestionar după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Recapitulare și studiu individual

În următoarele câteva lecții vei afla mai multe despre analiza sentimentelor. Cercetează această tehnică interesantă în articole precum cele de pe [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Temă 

[Fă un bot să răspundă](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->