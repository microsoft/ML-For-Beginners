# Pogoste naloge in tehnike obdelave naravnega jezika

Pri večini *nalog obdelave naravnega jezika* je treba besedilo, ki ga obdelujemo, razčleniti, preučiti, rezultate pa shraniti ali navzkrižno povezati s pravili in nabori podatkov. Ta opravila programerju omogočajo, da izpelje _pomen_ ali _namen_ ali zgolj _pogostost_ izrazov in besed v besedilu.

## [Kviz pred predavanjem](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Spoznajmo pogoste tehnike, ki se uporabljajo pri obdelavi besedila. V kombinaciji s strojnim učenjem vam te tehnike pomagajo učinkovito analizirati velike količine besedila. Preden za te naloge uporabimo strojno učenje, pa spoznajmo težave, s katerimi se srečujejo strokovnjaki za obdelavo naravnega jezika.

## Pogoste naloge pri obdelavi naravnega jezika

Besedilo, s katerim delate, lahko analizirate na različne načine. Opravite lahko različne naloge, s katerimi si ustvarite predstavo o besedilu in oblikujete sklepe. Običajno jih izvajate po določenem zaporedju.

### Tokenizacija

Verjetno morajo večino algoritmov za obdelavo naravnega jezika najprej razdeliti besedilo na žetone oziroma besede. Čeprav se to sliši preprosto, je zaradi ločil in različnih ločil za besede in stavke v različnih jezikih lahko precej zapleteno. Za določitev meja boste morda morali uporabiti različne metode.

![tokenizacija](../../../../translated_images/sl/tokenization.1641a160c66cd2d9.webp)
> Tokenizacija stavka iz romana **Prevzetnost in pristranost**. Infografika: [Jen Looper](https://twitter.com/jenlooper)

### Vektorske vložitve

[Vektorske vložitve besed](https://wikipedia.org/wiki/Word_embedding) so način za numerično pretvorbo besedilnih podatkov. Besede z enakim pomenom ali besede, ki se pogosto uporabljajo skupaj, se pri vektorskih vložitvah združijo v skupine.

![vektorske vložitve besed](../../../../translated_images/sl/embedding.2cf8953c4b3101d1.webp)
> »Zelo spoštujem vaše živce, saj so moji stari znanci.« – Vektorske vložitve besed za stavek iz romana **Prevzetnost in pristranost**. Infografika: [Jen Looper](https://twitter.com/jenlooper)

✅ Preizkusite [to zanimivo orodje](https://projector.tensorflow.org/) za eksperimentiranje z vektorskimi vložitvami besed. Če kliknete besedo, se prikažejo skupine podobnih besed: »toy« se združi z besedami »disney«, »lego«, »playstation« in »console«.

### Razčlenjevanje in označevanje besednih vrst

Vsako tokenizirano besedo lahko označimo kot besedno vrsto – samostalnik, glagol ali pridevnik. Stavek `the quick red fox jumped over the lazy brown dog` bi lahko označili takole: fox = samostalnik, jumped = glagol.

![razčlenjevanje](../../../../translated_images/sl/parse.d0c5bbe1106eae8f.webp)

> Razčlenjevanje stavka iz romana **Prevzetnost in pristranost**. Infografika: [Jen Looper](https://twitter.com/jenlooper)

Razčlenjevanje pomeni prepoznavanje besed, ki so v stavku med seboj povezane – na primer `the quick red fox jumped` je zaporedje pridevnik-samostalnik-glagol, ki se razlikuje od `lazy brown dog` zaporedja.  

### Pogostost besed in besednih zvez

Pri analizi obsežnega besedila je koristno sestaviti slovar vseh zanimivih besed ali besednih zvez in zabeležiti, kako pogosto se pojavijo. Besedna zveza `the quick red fox jumped over the lazy brown dog` se v besedilu pojavi dvakrat.

Oglejmo si primer besedila, v katerem štejemo pogostost besed. Pesem The Winners Rudyarda Kiplinga vsebuje naslednjo kitico:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Ker je pogostost besednih zvez lahko po potrebi neobčutljiva na velike in male črke ali občutljiva nanje, se besedna zveza `a friend` pojavi dvakrat, `the` pa se pojavi šestkrat, in `travels` dvakrat.

### N-grami

Besedilo lahko razdelimo na zaporedja besed določene dolžine: eno besedo (unigram), dve besedi (bigram), tri besede (trigram) ali poljubno število besed (n-gram).

Na primer, `the quick red fox jumped over the lazy brown dog` pri oceni n-grama 2 dobimo naslednje n-grame:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Lažje si ga predstavljamo kot drseče okence nad stavkom. Spodaj je primer za n-grame s 3 besedami; v vsakem stavku je n-gram zapisan krepko:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![drseče okno n-gramov](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Vrednost n-grama 3: infografika: [Jen Looper](https://twitter.com/jenlooper)

### Izluščanje samostalniških besednih zvez

V večini stavkov je samostalnik osebek ali predmet stavka. V angleščini ga pogosto prepoznamo po tem, da je pred njim »a«, »an« ali »the«. Prepoznavanje osebka ali predmeta stavka z »izluščanjem samostalniške besedne zveze« je pogosta naloga pri obdelavi naravnega jezika, ko poskušamo razumeti pomen stavka.

✅ Ali lahko v stavku »Ne morem se spomniti ure, kraja, pogleda ali besed, ki so postavili temelje. Bilo je že tako dolgo nazaj. Bila sem sredi vsega, še preden sem vedela, da sem začela.« prepoznaš samostalniške besedne zveze?

V stavku `the quick red fox jumped over the lazy brown dog` sta dve samostalniški besedni zvezi: **quick red fox** in **lazy brown dog**.

### Analiza sentimenta

Stavek ali besedilo lahko analiziramo glede na sentiment oziroma na to, kako *pozitivno* ali *negativno* je. Sentiment merimo z *polarnostjo* in *objektivnostjo/subjektivnostjo*. Polarnost merimo na lestvici od -1,0 do 1,0 (od negativne do pozitivne) objektivnost pa na lestvici od 0,0 do 1,0 (od najbolj objektivne do najbolj subjektivne).

✅ Pozneje boste izvedeli, da lahko sentiment določamo na različne načine s strojnim učenjem. Eden od načinov je seznam besed in besednih zvez, ki jih je strokovnjak razvrstil kot pozitivne ali negativne, nato pa ta model uporabimo za izračun ocene polarnosti besedila. Ali lahko predvidite, kdaj bi se to obneslo in kdaj manj dobro?

Orodja za obdelavo naravnega jezika se vzorcev učijo iz besedila, uporabljenega za njihovo izdelavo, zato se lahko v različnih jezikih, narečjih in kulturnih okoljih vedejo različno. Ocena sentimenta lahko spregleda sarkazem, idiome, zanikanje ali okoliški pogovor. Oceno obravnavajte kot namig za nadaljnje raziskovanje, ne pa kot sodbo o osebi.

### Pregibanje

S pregibanjem lahko iz besede tvorite njeno edninsko ali množinsko obliko.

### Lematizacija

Lema *je koren ali iztočnica za skupino besed, na primer* besede *flew*, *flies*, *flying* imajo za lemo glagol *fly*.

Raziskovalci obdelave naravnega jezika imajo na voljo tudi uporabne podatkovne zbirke, zlasti:

### WordNet

[WordNet](https://wordnet.princeton.edu/) je podatkovna zbirka besed, sopomenk, protipomenk in številnih drugih podatkov za besede v različnih jezikih. Izjemno uporabna je pri izdelavi prevodov, črkovalnikov ali jezikovnih orodij vseh vrst.

## Knjižnice za obdelavo naravnega jezika

Na srečo vam vseh teh tehnik ni treba izdelati sami, saj so na voljo odlične knjižnice Python, ki razvijalcem brez specializiranega znanja obdelave naravnega jezika ali strojnega učenja precej olajšajo delo. V naslednjih učnih urah boste spoznali še več primerov, tukaj pa boste izvedeli nekaj uporabnih primerov, ki vam bodo pomagali pri naslednji nalogi.

### Vaja – uporaba knjižnice `TextBlob` library

Uporabimo knjižnico TextBlob, saj vsebuje uporabne API-je za tovrstne naloge. TextBlob »stoji na ramenih velikanov, kot sta [NLTK](https://nltk.org) in [pattern](https://github.com/clips/pattern), in se dobro ujema z obema.« V njegov API je vgrajenih precej zmogljivosti strojnega učenja.

> Opomba: za TextBlob je na voljo uporaben vodnik [za hitri začetek](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) , ki ga priporočamo izkušenim razvijalcem Python. 

Pri poskusu prepoznavanja *samostalniških besednih zvez*, TextBlob ponuja več možnosti za njihovo izluščanje. 

1. Oglejte si `ConllExtractor`.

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

    > Kaj se dogaja tukaj? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) je »izluščevalnik samostalniških besednih zvez, ki uporablja razčlenjevanje sestavnih delov, naučeno na učnem korpusu ConLL-2000«. ConLL-2000 se nanaša na konferenco o računalniškem učenju naravnega jezika iz leta 2000. Na konferenci je vsako leto potekala delavnica, namenjena zahtevnemu problemu s področja obdelave naravnega jezika; leta 2000 je bila tema razčlenjevanje samostalniških zvez. Model so naučili na gradivu časopisa Wall Street Journal, pri čemer so bili »razdelki 15–18 uporabljeni kot učni podatki (211727 žetonov) razdelek 20 pa kot testni podatki (47377 žetonov)«. Preberete lahko [članek o skupni nalogi](https://aclanthology.org/W00-0726/) in [rezultate](https://ifarm.nl/erikt/research/np-chunking.html).

### Izziv – izboljšajte svojega klepetalnega bota z obdelavo naravnega jezika

V prejšnji učni uri ste izdelali zelo preprostega bota za vprašanja in odgovore. Zdaj boste Marvina naredili nekoliko bolj sočutnega tako, da boste analizirali sentiment uporabnikovega vnosa in izpisali ustrezen odgovor. Prepoznati boste morali tudi `noun_phrase` in ga vprašati o njem.

Koraki za izdelavo boljšega pogovornega bota:

1. Izpišite navodila, ki uporabniku pojasnijo, kako naj komunicira z botom
2. Začnite zanko 
   1. Sprejmite uporabnikov vnos
   2. Če uporabnik želi končati, zaključite izvajanje
   3. Obdelajte uporabnikov vnos in določite ustrezen odgovor glede na sentiment
   4. Če v sentimentu zaznate samostalniško besedno zvezo, jo pretvorite v množino in uporabnika prosite za več informacij o tej temi
   5. Izpišite odgovor
3. Vrnite se na 2. korak

Tukaj je izsek kode za določanje sentimenta s TextBlob. Upoštevajte, da so na voljo samo štiri *stopnje* odgovora glede na sentiment (če želite, jih lahko dodate več):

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

Tukaj je nekaj vzorčnih rezultatov za ponazoritev (uporabnikov vnos je v vrsticah, ki se začnejo z >):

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

Ena od možnih rešitev naloge je [tukaj](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Preverjanje znanja

1. Ali menite, da bi sočutni odgovori koga »pretentali«, da bi mislil, da ga bot zares razume?
2. Ali zaradi prepoznave samostalniške besedne zveze bot deluje bolj »prepričljivo«?
3. Zakaj bi bilo koristno izluščiti »samostalniško besedno zvezo« iz stavka?

---

Izdelajte bota iz prejšnjega preverjanja znanja in ga preizkusite na prijatelju. Ga lahko pretenta? Ali lahko svojega bota naredite bolj »prepričljivega«?

## 🚀Izziv

Izberite nalogo iz prejšnjega preverjanja znanja in jo poskusite izvesti. Bota preizkusite na prijatelju. Ga lahko pretenta? Ali lahko svojega bota naredite bolj »prepričljivega«?

## [Kviz po predavanju](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Ponovitev in samostojni študij

V naslednjih nekaj učnih urah boste izvedeli več o analizi sentimenta. Raziščite to zanimivo tehniko v člankih, kot so ti na spletnem mestu [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Naloga 

[Naučite bota odgovarjati](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->