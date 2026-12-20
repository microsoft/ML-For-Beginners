# Almindelige opgaver og teknikker inden for naturlig sprogbehandling

For de fleste *opgaver inden for naturlig sprogbehandling* skal teksten, der skal behandles, opdeles, undersøges, og resultaterne gemmes eller krydsrefereres med regler og datasæt. Disse opgaver gør det muligt for programmøren at udlede _betydningen_ eller _hensigten_ eller blot _hyppigheden_ af termer og ord i en tekst.

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Lad os se på almindelige teknikker, der bruges til at behandle tekst. Kombineret med maskinlæring hjælper disse teknikker dig med at analysere store mængder tekst effektivt. Men før vi anvender ML på disse opgaver, skal vi forstå de problemer, som en specialist i NLP står over for.

## Almindelige opgaver inden for NLP

Der er forskellige måder at analysere en tekst på. Du kan udføre forskellige opgaver, og gennem dem kan du opnå en forståelse af teksten og drage konklusioner. Du udfører normalt disse opgaver i en bestemt rækkefølge.

### Tokenisering

Det første, de fleste NLP-algoritmer skal gøre, er sandsynligvis at opdele teksten i tokens eller ord. Selvom det lyder enkelt, kan det være vanskeligt at tage højde for tegnsætning og forskellige sprogs afgrænsere mellem ord og sætninger. Du kan være nødt til at bruge forskellige metoder til at bestemme afgrænsningerne.

![tokenisering](../../../../translated_images/da/tokenization.1641a160c66cd2d9.webp)
> Tokenisering af en sætning fra **Stolthed og fordom**. Infografik af [Jen Looper](https://twitter.com/jenlooper)

### Indlejringer

[Ordindlejringer](https://wikipedia.org/wiki/Word_embedding) er en måde at konvertere dine tekstdata til tal på. Indlejringer oprettes på en sådan måde, at ord med lignende betydning eller ord, der bruges sammen, grupperes sammen.

![ordindlejringer](../../../../translated_images/da/embedding.2cf8953c4b3101d1.webp)
> »Jeg har den største respekt for dine nerver; de er mine gamle venner.« – ordindlejringer for en sætning fra **Stolthed og fordom**. Infografik af [Jen Looper](https://twitter.com/jenlooper)

✅ Prøv [dette interessante værktøj](https://projector.tensorflow.org/) for at eksperimentere med ordindlejringer. Når du klikker på et ord, vises grupper af lignende ord: »toy« grupperes med »disney«, »lego«, »playstation« og »console«.

### Parsing og ordklassetagging

Hvert tokeniseret ord kan tagges som en ordklasse – et substantiv, verbum eller adjektiv. Sætningen `the quick red fox jumped over the lazy brown dog` kan muligvis POS-tagges som fox = substantiv, jumped = verbum.

![parsing](../../../../translated_images/da/parse.d0c5bbe1106eae8f.webp)

> Parsing af en sætning fra **Stolthed og fordom**. Infografik af [Jen Looper](https://twitter.com/jenlooper)

Parsing handler om at genkende, hvilke ord der er forbundet med hinanden i en sætning – for eksempel `the quick red fox jumped` er en rækkefølge af adjektiv-substantiv-verbum, der adskiller sig fra `lazy brown dog` rækkefølgen.  

### Ord- og frasehyppigheder

En nyttig fremgangsmåde ved analyse af en stor tekstmængde er at opbygge en ordbog over alle interessante ord eller fraser og registrere, hvor ofte de forekommer. Frasen `the quick red fox jumped over the lazy brown dog` har en ordhyppighed på 2 for ordet »the«.

Lad os se på et eksempel på en tekst, hvor vi tæller ordenes hyppighed. Rudyard Kiplings digt The Winners indeholder følgende vers:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Da frasehyppigheder kan være ufølsomme over for store og små bogstaver eller skelne mellem dem efter behov, har frasen `a friend` en hyppighed på 2, og `the` har en hyppighed på 6, mens `travels` har en hyppighed på 2.

### N-grammer

En tekst kan opdeles i sekvenser af ord med en bestemt længde: ét ord (unigram), to ord (bigrammer), tre ord (trigrammer) eller et vilkårligt antal ord (n-grammer).

For eksempel `the quick red fox jumped over the lazy brown dog` giver en n-gramscore på 2 følgende n-grammer:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Det kan være nemmere at visualisere det som en glidende boks hen over sætningen. Her er det vist for n-grammer med 3 ord; n-grammet er fremhævet med fed i hver sætning:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![glidende vindue med n-grammer](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> N-gramværdi på 3: Infografik af [Jen Looper](https://twitter.com/jenlooper)

### Udtræk af nominalfraser

I de fleste sætninger er der et substantiv, som er sætningens subjekt eller objekt. På engelsk kan det ofte kendes på, at der står »a«, »an« eller »the« foran. At identificere sætningens subjekt eller objekt ved at »udtrække nominalfrasen« er en almindelig opgave inden for NLP, når man forsøger at forstå en sætnings betydning.

✅ Kan du identificere nominalfraserne i sætningen »I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.«?

I sætningen `the quick red fox jumped over the lazy brown dog` er der 2 nominalfraser: **quick red fox** og **lazy brown dog**.

### Sentimentanalyse

En sætning eller tekst kan analyseres for sentiment, altså hvor *positiv* eller *negativ* den er. Sentiment måles ud fra *polaritet* og *objektivitet/subjektivitet*. Polaritet måles fra -1,0 til 1,0 (fra negativ til positiv) og fra 0,0 til 1,0 (fra mest objektiv til mest subjektiv).

✅ Senere lærer du, at der er forskellige måder at bestemme sentiment ved hjælp af maskinlæring på. Én måde er at have en liste over ord og fraser, som en menneskelig ekspert har kategoriseret som positive eller negative, og anvende denne model på tekst for at beregne en polaritetsscore. Kan du se, hvordan det ville fungere i nogle situationer, men mindre godt i andre?

NLP-værktøjer lærer mønstre fra den tekst, de er bygget på, så de kan fungere forskelligt på tværs af sprog, dialekter og kulturelle sammenhænge. En sentimentscore kan overse sarkasme, idiomer, negationer eller den omgivende samtale. Betragt scoren som et spor, du kan undersøge nærmere, ikke som en bedømmelse af en person.

### Bøjning

Bøjning gør det muligt at tage et ord og finde ordets entals- eller flertalsform.

### Lemmatisering

Et *lemma* er grundformen eller opslagsformen for en gruppe ord, for eksempel *flew*, *flies*, *flying* har verbet som lemma *fly*.

Der findes også nyttige databaser for NLP-forskere, især:

### WordNet

[WordNet](https://wordnet.princeton.edu/) er en database med ord, synonymer, antonymer og mange andre oplysninger om hvert ord på mange forskellige sprog. Den er utrolig nyttig, når man forsøger at udvikle oversættelser, stavekontrolprogrammer eller sprogværktøjer af enhver art.

## NLP-biblioteker

Heldigvis behøver du ikke selv at udvikle alle disse teknikker, da der findes fremragende Python-biblioteker, som gør dem langt mere tilgængelige for udviklere, der ikke er specialiserede i naturlig sprogbehandling eller maskinlæring. De næste lektioner indeholder flere eksempler på disse, men her lærer du nogle nyttige eksempler, som kan hjælpe dig med den næste opgave.

### Øvelse – brug af `TextBlob` biblioteket

Lad os bruge et bibliotek ved navn TextBlob, da det indeholder nyttige API'er til at løse denne type opgaver. TextBlob »står på skuldrene af giganterne [NLTK](https://nltk.org) og [pattern](https://github.com/clips/pattern), og fungerer godt sammen med begge.« Det har en betydelig mængde indbygget ML i sit API.

> Bemærk: En nyttig [hurtigstartguide](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) til TextBlob findes og anbefales til erfarne Python-udviklere 

Når du forsøger at identificere *nominalfraser*, tilbyder TextBlob flere muligheder for udtrækkere til at finde nominalfraser. 

1. Se nærmere på `ConllExtractor`.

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

    > Hvad foregår der her? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) er »En nominalfraseudtrækker, der bruger chunk-parsing, trænet med træningskorpusset ConLL-2000.« ConLL-2000 henviser til konferencen Conference on Computational Natural Language Learning i 2000. Hvert år afholdt konferencen en workshop om et vanskeligt NLP-problem, og i 2000 handlede det om at identificere nominalfraser. En model blev trænet på Wall Street Journal med »afsnit 15-18 som træningsdata (211727 tokens) og afsnit 20 som testdata (47377 tokens)«. Du kan læse [artiklen om den fælles opgave](https://aclanthology.org/W00-0726/) og [resultaterne](https://ifarm.nl/erikt/research/np-chunking.html).

### Udfordring – forbedr din bot med NLP

I den forrige lektion byggede du en meget enkel Q&A-bot. Nu skal du gøre Marvin lidt mere empatisk ved at analysere brugerens input for sentiment og udskrive et svar, der passer til sentimentet. Du skal også identificere en `noun_phrase` og spørge ind til den.

Trin til at bygge en bedre samtalebot:

1. Udskriv instruktioner, der vejleder brugeren i, hvordan botten skal bruges
2. Start løkken 
   1. Modtag brugerinput
   2. Hvis brugeren har bedt om at afslutte, så afslut
   3. Behandl brugerens input, og bestem et passende sentimentsvar
   4. Hvis der registreres en nominalfrase i sentimentet, så sæt den i flertal, og bed om flere oplysninger om emnet
   5. Udskriv svar
3. gå tilbage til trin 2

Her er et kodestykke, der bestemmer sentiment ved hjælp af TextBlob. Bemærk, at der kun er fire *grader* af sentimentsvar (du kan tilføje flere, hvis du har lyst):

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

Her er et eksempel på output, som kan hjælpe dig (brugerens input står på linjerne, der begynder med >):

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

En mulig løsning på opgaven er [her](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Vidensquiz

1. Tror du, at de empatiske svar ville »narre« nogen til at tro, at botten faktisk forstod dem?
2. Gør det botten mere »troværdig«, når den identificerer nominalfrasen?
3. Hvorfor ville det være nyttigt at udtrække en »nominalfrase« fra en sætning?

---

Implementér botten fra den forrige vidensquiz, og afprøv den på en ven. Kan den narre vedkommende? Kan du gøre din bot mere »troværdig«?

## 🚀Udfordring

Vælg en opgave fra den forrige vidensquiz, og prøv at implementere den. Afprøv botten på en ven. Kan den narre vedkommende? Kan du gøre din bot mere »troværdig«?

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Gennemgang og selvstudium

I de næste par lektioner lærer du mere om sentimentanalyse. Undersøg denne interessante teknik i artikler som disse fra [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Opgave 

[Få en bot til at svare](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->