# Uobičajeni zadaci i tehnike obrade prirodnog jezika

Za većinu *zadataka obrade prirodnog jezika* tekst koji treba obraditi mora se raščlaniti, analizirati, a rezultati pohraniti ili povezati s pravilima i skupovima podataka. Ti zadaci programeru omogućuju da izvede _značenje_ ili _namjeru_ ili samo _učestalost_ pojmova i riječi u tekstu.

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Otkrijmo uobičajene tehnike koje se upotrebljavaju za obradu teksta. U kombinaciji sa strojnim učenjem, te vam tehnike pomažu učinkovito analizirati velike količine teksta. No prije primjene strojnog učenja na te zadatke, upoznajmo probleme s kojima se susreću stručnjaci za obradu prirodnog jezika.

## Uobičajeni zadaci u obradi prirodnog jezika

Postoje različiti načini analize teksta na kojem radite. Možete izvršavati razne zadatke koji vam omogućuju da steknete uvid u tekst i donesete zaključke. Te zadatke obično izvršavate određenim redoslijedom.

### Tokenizacija

Prvo što većina algoritama za obradu prirodnog jezika mora učiniti vjerojatno je podijeliti tekst na tokene ili riječi. Iako to zvuči jednostavno, uvažavanje interpunkcije te razlika u razdjelnicima riječi i rečenica u različitim jezicima može biti zahtjevno. Možda ćete morati primijeniti različite metode da biste odredili granice.

![tokenizacija](../../../../translated_images/hr/tokenization.1641a160c66cd2d9.webp)
> Tokenizacija rečenice iz djela **Ponos i predrasude**. Infografika: [Jen Looper](https://twitter.com/jenlooper)

### Ugrađivanja

[Ugrađivanja riječi](https://wikipedia.org/wiki/Word_embedding) način su brojčanog pretvaranja tekstualnih podataka. Izrađuju se tako da se riječi sličnog značenja ili riječi koje se upotrebljavaju zajedno grupiraju jedna uz drugu.

![ugrađivanja riječi](../../../../translated_images/hr/embedding.2cf8953c4b3101d1.webp)
> „Neizmjerno poštujem vaše živce; stari su mi prijatelji.” – Ugrađivanja riječi za rečenicu iz djela **Ponos i predrasude**. Infografika: [Jen Looper](https://twitter.com/jenlooper)

✅ Isprobajte [ovaj zanimljiv alat](https://projector.tensorflow.org/) da biste eksperimentirali s ugrađivanjima riječi. Klikom na riječ prikazuju se skupine sličnih riječi: „igračka” se grupira s riječima „disney”, „lego”, „playstation” i „konzola”.

### Raščlamba i označavanje vrsta riječi

Svaka tokenizirana riječ može se označiti kao određena vrsta riječi – imenica, glagol ili pridjev. Rečenica `the quick red fox jumped over the lazy brown dog` može se označiti vrstama riječi ovako: fox = imenica, jumped = glagol.

![raščlamba](../../../../translated_images/hr/parse.d0c5bbe1106eae8f.webp)

> Raščlamba rečenice iz djela **Ponos i predrasude**. Infografika: [Jen Looper](https://twitter.com/jenlooper)

Raščlamba prepoznaje koje su riječi u rečenici međusobno povezane – primjerice `the quick red fox jumped` je niz pridjev–imenica–glagol koji se razlikuje od niza `lazy brown dog` .  

### Učestalost riječi i izraza

Korisno je pri analizi velike količine teksta izraditi rječnik svih zanimljivih riječi ili izraza i zabilježiti koliko se često pojavljuju. Izraz `the quick red fox jumped over the lazy brown dog` ima učestalost riječi 2 za riječ „the”.

Pogledajmo primjer teksta u kojem brojimo učestalost riječi. Pjesma The Winners Rudyarda Kiplinga sadrži sljedeću strofu:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Budući da se pri brojanju učestalosti izraza može zanemarivati razlika između velikih i malih slova ili se ona može uzimati u obzir, prema potrebi, izraz `a friend` ima učestalost 2, a izraz `the` ima učestalost 6, dok izraz `travels` ima učestalost 2.

### N-grami

Tekst se može podijeliti u nizove riječi zadane duljine: jednu riječ (unigram), dvije riječi (bigrami), tri riječi (trigrami) ili bilo koji broj riječi (n-grami).

Primjerice, `the quick red fox jumped over the lazy brown dog` uz vrijednost n-grama 2 dobivamo sljedeće n-grame:

1. brza crvena 
2. crvena lisica 
3. lisica preskočila
4. preskočila preko 
5. preko lijenog 
6. lijenog smeđeg 
7. smeđeg psa 
8. pas je 
9. je spavao

Možda je lakše to vizualizirati kao pomični prozor preko rečenice. Evo primjera za n-grame od 3 riječi; n-gram je u svakoj rečenici podebljan:

1.   <u>**brza crvena lisica**</u> preskočila preko lijenog smeđeg psa
2.   brza **<u>crvena lisica preskočila</u>** preko lijenog smeđeg psa
3.   brza crvena **<u>lisica preskočila preko</u>** lijenog smeđeg psa
4.   brza crvena lisica **<u>preskočila preko lijenog</u>** smeđeg psa
5.   brza crvena lisica preskočila **<u>preko lijenog smeđeg</u>** psa
6.   brza crvena lisica preskočila preko **<u>lijenog smeđeg</u>** psa
7.   brza crvena lisica preskočila preko lijenog <u>**smeđeg psa**</u> pas
8.   brza crvena lisica preskočila preko lijenog smeđeg **<u>psa</u>**

![klizni prozor n-grama](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Vrijednost n-grama 3: infografika: [Jen Looper](https://twitter.com/jenlooper)

### Izdvajanje imenskih skupina

U većini rečenica postoji imenica koja je subjekt ili objekt rečenice. U engleskom se često može prepoznati po tome što joj prethodi „a”, „an” ili „the”. Prepoznavanje subjekta ili objekta rečenice „izdvajanjem imenske skupine” uobičajen je zadatak u obradi prirodnog jezika kada se pokušava razumjeti značenje rečenice.

✅ Možete li u rečenici „Ne mogu se sjetiti sata, mjesta, pogleda ni riječi koje su postavile temelje. Bilo je to davno. Već sam bio usred svega prije nego što sam shvatio da sam počeo.” prepoznati imenske skupine?

U rečenici `the quick red fox jumped over the lazy brown dog` postoje dvije imenske skupine: **brza crvena lisica** i **lijeni smeđi pas**.

### Analiza sentimenta

Rečenica ili tekst mogu se analizirati prema sentimentu, odnosno tome koliko su *pozitivni* ili *negativni. Sentiment se mjeri prema* polaritetu *i* objektivnosti *odnosno subjektivnosti/subjektivnosti*. Polaritet se mjeri od -1,0 do 1,0 (od negativnog do pozitivnog) a vrijednost od 0,0 do 1,0 označava (raspon od najobjektivnijeg do najsubjektivnijeg).

✅ Kasnije ćete naučiti da se sentiment može određivati na različite načine pomoću strojnog učenja, no jedan je pristup izraditi popis riječi i izraza koje je stručnjak razvrstao kao pozitivne ili negativne te taj model primijeniti na tekst kako bi se izračunala vrijednost polariteta. Možete li zamisliti situacije u kojima bi to dobro funkcioniralo, ali i one u kojima bi bilo manje učinkovito?

Alati za obradu prirodnog jezika uče obrasce iz teksta na kojem su izgrađeni, pa se njihovo djelovanje može razlikovati među jezicima, narječjima i kulturnim kontekstima. Rezultat analize sentimenta može previdjeti sarkazam, idiome, negaciju ili okolni razgovor. Rezultat shvatite kao naznaku koju vrijedi istražiti, a ne kao procjenu osobe.

### Promjena oblika riječi

Promjenom oblika riječi možete dobiti njezin oblik u jednini ili množini.

### Lematizacija

Lema *je osnovni oblik ili natuknica skupa riječi, primjerice* riječi *flew*, *flies*, *flying* imaju glagol *fly*.

Istraživačima obrade prirodnog jezika na raspolaganju su i korisne baze podataka, među kojima se ističe:

### WordNet

[WordNet](https://wordnet.princeton.edu/) baza je riječi, sinonima, antonima i mnogih drugih pojedinosti za riječi na brojnim jezicima. Izuzetno je korisna pri izradi prijevoda, alata za provjeru pravopisa i jezičnih alata svih vrsta.

## Biblioteke za obradu prirodnog jezika

Srećom, ne morate sve te tehnike izrađivati sami jer su dostupne izvrsne biblioteke za Python koje ih čine mnogo pristupačnijima programerima koji nisu specijalizirani za obradu prirodnog jezika ili strojno učenje. U sljedećim lekcijama pronaći ćete dodatne primjere, a ovdje ćete naučiti nekoliko korisnih primjera koji će vam pomoći u sljedećem zadatku.

### Vježba – upotreba biblioteke `TextBlob` biblioteke

Upotrijebimo biblioteku TextBlob jer sadrži korisna sučelja za rješavanje ovakvih zadataka. TextBlob „stoji na ramenima divova: [NLTK](https://nltk.org) i [pattern](https://github.com/clips/pattern), a uz to dobro surađuje s objema.” U njegovo je sučelje ugrađena znatna količina strojnog učenja.

> Napomena: Koristan vodič [za brzi početak](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) dostupan je za TextBlob i preporučuje se iskusnim programerima za Python 

Pri pokušaju prepoznavanja *imenskih skupina*, TextBlob nudi nekoliko načina izdvajanja imenskih skupina. 

1. Pogledajte `ConllExtractor`.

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

    > Što se ovdje događa? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) je „izdvajač imenskih skupina koji upotrebljava raščlambu skupina i treniran je na korpusu za učenje ConLL-2000”. ConLL-2000 odnosi se na konferenciju o računalnom učenju prirodnog jezika održanu 2000. godine. Svake je godine konferencija organizirala radionicu posvećenu složenom problemu obrade prirodnog jezika, a 2000. godine tema je bila izdvajanje imenskih skupina. Model je treniran na časopisu Wall Street Journal, pri čemu su „odjeljci 15–18 upotrijebljeni kao podaci za treniranje (211 727 tokena) a odjeljak 20 kao testni podaci (47 377 tokena)”. Možete pročitati [rad o zajedničkom zadatku](https://aclanthology.org/W00-0726/) i [rezultate](https://ifarm.nl/erikt/research/np-chunking.html).

### Izazov – poboljšajte svog bota obradom prirodnog jezika

U prethodnoj ste lekciji izradili vrlo jednostavnog bota za pitanja i odgovore. Sada ćete Marvina učiniti malo suosjećajnijim analizirajući sentiment korisničkog unosa i ispisujući odgovor koji mu odgovara. Trebat ćete prepoznati i `noun_phrase` te postaviti pitanje o njemu.

Koraci za izradu boljeg razgovornog bota:

1. Ispišite upute koje korisniku objašnjavaju kako komunicirati s botom
2. Pokrenite petlju 
   1. Prihvatite korisnički unos
   2. Ako je korisnik zatražio izlaz, prekinite rad
   3. Obradite korisnički unos i odredite odgovarajući odgovor na temelju sentimenta
   4. Ako se u sentimentu prepozna imenska skupina, pretvorite je u množinu i zatražite dodatne informacije o toj temi
   5. Ispišite odgovor
3. Vratite se na 2. korak petlje

Evo isječka koda za određivanje sentimenta pomoću TextBloba. Imajte na umu da postoje samo četiri *stupnja* odgovora na temelju sentimenta (no možete ih dodati još ako želite):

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

Evo oglednog izlaza koji vam može poslužiti kao smjernica (korisnički unos nalazi se u redovima koji počinju s >):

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

Jedno je moguće rješenje zadatka [ovdje](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Provjera znanja

1. Mislite li da bi suosjećajni odgovori mogli nekoga „prevariti” i navesti ga da pomisli kako ga bot doista razumije?
2. Čini li prepoznavanje imenske skupine bota „uvjerljivijim”?
3. Zašto bi izdvajanje „imenske skupine” iz rečenice bilo korisno?

---

Izradite bota iz prethodne provjere znanja i isprobajte ga na prijatelju. Može li ga zavarati? Možete li bota učiniti „uvjerljivijim”?

## 🚀 Izazov

Odaberite zadatak iz prethodne provjere znanja i pokušajte ga implementirati. Isprobajte bota na prijatelju. Može li ga zavarati? Možete li bota učiniti „uvjerljivijim”?

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Ponavljanje i samostalno učenje

U sljedećih ćete nekoliko lekcija naučiti više o analizi sentimenta. Istražite ovu zanimljivu tehniku u člancima kao što su ovi na [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Zadatak 

[Izradite bota koji odgovara](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->