# Sarcini și tehnici comune de procesare a limbajului natural

Pentru majoritatea *sarcinilor de procesare a limbajului natural* textul care urmează să fie procesat trebuie împărțit, analizat, iar rezultatele trebuie stocate sau corelate cu reguli și seturi de date. Aceste sarcini îi permit programatorului să deducă _sensul_ sau _intenția_ sau doar _frecvența_ termenilor și cuvintelor dintr-un text.

## [Chestionar înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Să descoperim tehnicile obișnuite folosite pentru procesarea textului. Combinate cu învățarea automată, aceste tehnici te ajută să analizezi eficient cantități mari de text. Totuși, înainte de a aplica învățarea automată acestor sarcini, să înțelegem problemele cu care se confruntă un specialist în procesarea limbajului natural.

## Sarcini obișnuite în procesarea limbajului natural

Există diferite moduri de a analiza un text la care lucrezi. Poți efectua diverse sarcini, iar prin intermediul lor poți înțelege textul și poți trage concluzii. De obicei, efectuezi aceste sarcini într-o anumită ordine.

### Tokenizare

Probabil, primul lucru pe care trebuie să-l facă majoritatea algoritmilor de procesare a limbajului natural este să împartă textul în tokenuri sau cuvinte. Deși pare simplu, luarea în considerare a punctuației și a delimitatorilor de cuvinte și propoziții din diferite limbi poate complica lucrurile. Este posibil să fie nevoie să folosești diverse metode pentru a determina delimitările.

![tokenizare](../../../../translated_images/ro/tokenization.1641a160c66cd2d9.webp)
> Tokenizarea unei propoziții din **Mândrie și prejudecată**. Infografic realizat de [Jen Looper](https://twitter.com/jenlooper)

### Reprezentări vectoriale

[Reprezentările vectoriale ale cuvintelor](https://wikipedia.org/wiki/Word_embedding) sunt o modalitate de a converti datele text în valori numerice. Reprezentările vectoriale sunt create astfel încât cuvintele cu sensuri similare sau cuvintele folosite împreună să se grupeze.

![reprezentări vectoriale ale cuvintelor](../../../../translated_images/ro/embedding.2cf8953c4b3101d1.webp)
> „Am cel mai mare respect pentru nervii dumneavoastră, sunt vechii mei prieteni.” — Reprezentări vectoriale pentru o propoziție din **Mândrie și prejudecată**. Infografic realizat de [Jen Looper](https://twitter.com/jenlooper)

✅ Încearcă [acest instrument interesant](https://projector.tensorflow.org/) pentru a experimenta cu reprezentările vectoriale ale cuvintelor. Dacă faci clic pe un cuvânt, se afișează grupuri de cuvinte similare: „jucărie” se grupează cu „Disney”, „Lego”, „PlayStation” și „consolă”.

### Analiză sintactică și etichetarea părților de vorbire

Fiecare cuvânt tokenizat poate fi etichetat ca parte de vorbire — substantiv, verb sau adjectiv. Propoziția `the quick red fox jumped over the lazy brown dog` ar putea fi etichetată astfel: fox = substantiv, jumped = verb.

![analiză sintactică](../../../../translated_images/ro/parse.d0c5bbe1106eae8f.webp)

> Analizarea sintactică a unei propoziții din **Mândrie și prejudecată**. Infografic realizat de [Jen Looper](https://twitter.com/jenlooper)

Analiza sintactică identifică relațiile dintre cuvintele dintr-o propoziție — de exemplu, `the quick red fox jumped` este o succesiune adjectiv-substantiv-verb, distinctă de succesiunea `lazy brown dog` .  

### Frecvența cuvintelor și a expresiilor

O procedură utilă pentru analizarea unui corpus mare de text este crearea unui dicționar cu fiecare cuvânt sau expresie de interes și cu numărul de apariții ale acestora. Expresia `the quick red fox jumped over the lazy brown dog` are frecvența 2 pentru cuvântul „the”.

Să analizăm un text exemplu în care numărăm frecvența cuvintelor. Poemul The Winners de Rudyard Kipling conține următoarea strofă:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Deoarece frecvențele expresiilor pot ține cont sau nu de diferența dintre majuscule și minuscule, după cum este necesar, expresia `a friend` are frecvența 2, iar expresia `the` are frecvența 6, iar expresia `travels` are frecvența 2.

### N-grame

Un text poate fi împărțit în secvențe de cuvinte cu o lungime stabilită: un singur cuvânt, numit (unigramă), două cuvinte, numite (bigramă), trei cuvinte, numite (trigramă) sau orice număr de cuvinte, numite (n-grame).

De exemplu, `the quick red fox jumped over the lazy brown dog` cu un scor de n-grame de 2 produce următoarele n-grame:

1. vulpea cea 
2. cea roșcată 
3. roșcată și
4. și iute 
5. iute a 
6. a sărit 
7. sărit peste 
8. peste câinele 
9. câinele leneș

Poate fi mai ușor să vizualizezi acest lucru ca pe o fereastră glisantă peste propoziție. Iată cum arată pentru n-grame de 3 cuvinte; n-grama este evidențiată cu caractere aldine în fiecare propoziție:

1.   <u>**vulpea cea roșcată**</u> și iute a sărit peste câinele leneș
2.   vulpea **<u>cea roșcată și</u>** iute a sărit peste câinele leneș
3.   vulpea cea **<u>roșcată și iute</u>** a sărit peste câinele leneș
4.   vulpea cea roșcată **<u>și iute a sărit</u>** peste câinele leneș
5.   vulpea cea roșcată și **<u>iute a sărit peste</u>** câinele leneș
6.   vulpea cea roșcată și iute **<u>a sărit peste</u>** câinele leneș
7.   vulpea cea roșcată și iute a <u>**sărit peste câinele**</u> leneș
8.   vulpea cea roșcată și iute a sărit **<u>peste câinele leneș</u>**

![Fereastră glisantă pentru n-grame](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Valoarea n-gramei 3: Infografic realizat de [Jen Looper](https://twitter.com/jenlooper)

### Extragerea grupurilor nominale

În majoritatea propozițiilor există un substantiv care este subiectul sau obiectul propoziției. În engleză, acesta poate fi adesea identificat prin prezența cuvintelor „a”, „an” sau „the” înaintea lui. Identificarea subiectului sau obiectului unei propoziții prin „extragerea grupului nominal” este o sarcină obișnuită în procesarea limbajului natural, atunci când se încearcă înțelegerea sensului unei propoziții.

✅ În propoziția „Nu-mi amintesc exact ora, locul, privirea sau cuvintele care au pus bazele. A trecut prea mult timp. Eram deja în mijlocul lucrurilor înainte să-mi dau seama că începusem.”, poți identifica grupurile nominale?

În propoziția `the quick red fox jumped over the lazy brown dog` există 2 grupuri nominale: **vulpea cea roșcată și iute** și **câinele leneș**.

### Analiza sentimentelor

O propoziție sau un text poate fi analizat pentru a-i determina sentimentul, adică cât de *pozitiv* sau *negativ* este. Sentimentul este măsurat prin *polaritate* și *obiectivitate/subiectivitate*. Polaritatea se măsoară de la -1,0 la 1,0 (de la negativ la pozitiv) iar obiectivitatea, de la 0,0 la 1,0 (de la cel mai obiectiv la cel mai subiectiv).

✅ Mai târziu vei învăța că există diferite moduri de a determina sentimentul folosind învățarea automată. O metodă constă în folosirea unei liste de cuvinte și expresii clasificate drept pozitive sau negative de către un expert uman și aplicarea acestui model textului pentru a calcula un scor de polaritate. Îți poți da seama în ce situații ar funcționa bine și în care mai puțin bine?

Instrumentele de procesare a limbajului natural învață tipare din textele folosite pentru a le construi, așa că pot funcționa diferit în funcție de limbă, dialect și context cultural. Un scor al sentimentului poate să nu surprindă sarcasmul, expresiile idiomatice, negațiile sau conversația din jur. Consideră scorul un indiciu de explorat, nu o judecată despre o persoană.

### Flexiune

Flexiunea îți permite să obții forma singulară sau plurală a unui cuvânt.

### Lematizare

O *lemă* este forma de bază sau cuvântul-titlu pentru un grup de cuvinte, de exemplu, *flew*, *flies*, *flying* au ca lemă verbul *fly*.

Există și baze de date utile pentru cercetătorii în procesarea limbajului natural, în special:

### WordNet

[WordNet](https://wordnet.princeton.edu/) este o bază de date cu cuvinte, sinonime, antonime și multe alte detalii despre fiecare cuvânt din numeroase limbi. Este extrem de utilă la crearea traducerilor, a verificatoarelor ortografice sau a oricărui tip de instrument lingvistic.

## Biblioteci pentru procesarea limbajului natural

Din fericire, nu trebuie să implementezi singur toate aceste tehnici, deoarece există biblioteci Python excelente, care le fac mult mai accesibile dezvoltatorilor fără specializare în procesarea limbajului natural sau învățarea automată. Lecțiile următoare includ mai multe exemple, dar aici vei învăța câteva exemple utile pentru următoarea sarcină.

### Exercițiu — folosind biblioteca `TextBlob` library

Să folosim o bibliotecă numită TextBlob, deoarece conține API-uri utile pentru rezolvarea acestor tipuri de sarcini. TextBlob „se bazează pe umerii giganților [NLTK](https://nltk.org) și [pattern](https://github.com/clips/pattern), și funcționează bine cu ambele.” API-ul său include o cantitate considerabilă de învățare automată.

> Notă: Un ghid util de [pornire rapidă](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) este disponibil pentru TextBlob și este recomandat dezvoltatorilor Python cu experiență 

Când încerci să identifici *grupuri nominale*, TextBlob oferă mai multe opțiuni de extractoare pentru a găsi grupuri nominale. 

1. Consultă `ConllExtractor`.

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

    > Ce se întâmplă aici? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) este „un extractor de grupuri nominale care folosește analiza grupurilor sintactice, antrenat cu corpusul de antrenare ConLL-2000”. ConLL-2000 se referă la Conferința din 2000 despre învățarea computațională a limbajului natural. În fiecare an, conferința organiza un atelier pentru abordarea unei probleme dificile din procesarea limbajului natural, iar în 2000 tema a fost identificarea grupurilor nominale. Un model a fost antrenat pe Wall Street Journal, folosind „secțiunile 15–18 ca date de antrenare (211727 de tokenuri) și secțiunea 20 ca date de testare (47377 de tokenuri)”. Poți citi [lucrarea despre competiția comună](https://aclanthology.org/W00-0726/) și [rezultatele](https://ifarm.nl/erikt/research/np-chunking.html).

### Provocare — îmbunătățește-ți botul cu procesarea limbajului natural

În lecția precedentă ai creat un bot foarte simplu de întrebări și răspunsuri. Acum îl vei face pe Marvin puțin mai empatic, analizând sentimentul mesajului tău și afișând un răspuns potrivit. De asemenea, va trebui să identifici un `noun_phrase` și să întrebi despre acesta.

Pașii pentru a crea un bot conversațional mai bun:

1. Afișează instrucțiuni care explică utilizatorului cum să interacționeze cu botul
2. Pornește bucla 
   1. Preia mesajul utilizatorului
   2. Dacă utilizatorul a cerut să iasă, atunci ieși
   3. Procesează mesajul utilizatorului și determină răspunsul potrivit în funcție de sentiment
   4. Dacă sentimentul conține un grup nominal, pune-l la plural și cere mai multe informații despre acel subiect
   5. Afișează răspunsul
3. revino la pasul 2

Iată fragmentul de cod care determină sentimentul folosind TextBlob. Reține că există doar patru *niveluri* de răspunsuri în funcție de sentiment (dar poți adăuga mai multe dacă dorești):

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

O posibilă soluție la sarcină este [aici](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Verificarea cunoștințelor

1. Crezi că răspunsurile empatice ar putea „păcăli” pe cineva, făcându-l să creadă că botul chiar l-a înțeles?
2. Identificarea grupului nominal face botul mai „credibil”?
3. De ce ar fi utilă extragerea unui „grup nominal” dintr-o propoziție?

---

Implementează botul din verificarea anterioară a cunoștințelor și testează-l pe un prieten. Îl poate păcăli? Îți poți face botul mai „credibil”?

## 🚀 Provocare

Alege o sarcină din verificarea anterioară a cunoștințelor și încearcă să o implementezi. Testează botul pe un prieten. Îl poate păcăli? Îți poți face botul mai „credibil”?

## [Chestionar după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Recapitulare și studiu individual

În următoarele câteva lecții vei afla mai multe despre analiza sentimentelor. Documentează-te despre această tehnică interesantă în articole precum cele de pe [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Temă 

[Fă un bot care să răspundă](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->