# Vanlige oppgaver og teknikker innen behandling av naturlig språk

For de fleste *oppgaver innen behandling av naturlig språk* må teksten som skal behandles, deles opp, undersøkes, og resultatene lagres eller kryssrefereres med regler og datasett. Disse oppgavene gjør det mulig for programmereren å utlede _betydningen_ eller _hensikten_ eller bare _hyppigheten_ av termer og ord i en tekst.

## [Quiz før forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/33)

La oss se på vanlige teknikker som brukes til å behandle tekst. Kombinert med maskinlæring hjelper disse teknikkene deg med å analysere store tekstmengder på en effektiv måte. Men før vi bruker maskinlæring på disse oppgavene, skal vi se nærmere på problemene en spesialist på behandling av naturlig språk møter.

## Vanlige oppgaver innen behandling av naturlig språk

Det finnes ulike måter å analysere en tekst du jobber med på. Du kan utføre forskjellige oppgaver, og gjennom disse kan du få en forståelse av teksten og trekke konklusjoner. Vanligvis utfører du oppgavene i en bestemt rekkefølge.

### Tokenisering

Det første de fleste algoritmer for behandling av naturlig språk må gjøre, er sannsynligvis å dele teksten opp i tokener eller ord. Selv om dette høres enkelt ut, kan det være vanskelig å ta hensyn til tegnsetting og skilletegn mellom ord og setninger i ulike språk. Det kan hende du må bruke forskjellige metoder for å fastslå grensene.

![tokenisering](../../../../translated_images/no/tokenization.1641a160c66cd2d9.webp)
> Tokenisering av en setning fra **Stolthet og fordom**. Infografikk av [Jen Looper](https://twitter.com/jenlooper)

### Ordvektorer

[Ordvektorer](https://wikipedia.org/wiki/Word_embedding) er en måte å konvertere tekstdataene dine til tall på. Ordvektorene lages slik at ord med lignende betydning, eller ord som brukes sammen, grupperes sammen.

![ordvektorer](../../../../translated_images/no/embedding.2cf8953c4b3101d1.webp)
> «Jeg har den største respekt for nervene dine; de er mine gamle venner.» – Ordvektorer for en setning i **Stolthet og fordom**. Infografikk av [Jen Looper](https://twitter.com/jenlooper)

✅ Prøv [dette interessante verktøyet](https://projector.tensorflow.org/) for å eksperimentere med ordvektorer. Hvis du klikker på et ord, vises grupper med lignende ord: «toy» grupperes sammen med «disney», «lego», «playstation» og «console».

### Parsing og ordklassetagging

Hvert tokeniserte ord kan merkes med ordklassen sin – substantiv, verb eller adjektiv. Setningen `the quick red fox jumped over the lazy brown dog` kan tagges med ordklasser slik: fox = substantiv, jumped = verb.

![parsing](../../../../translated_images/no/parse.d0c5bbe1106eae8f.webp)

> Parsing av en setning fra **Stolthet og fordom**. Infografikk av [Jen Looper](https://twitter.com/jenlooper)

Parsing går ut på å gjenkjenne hvilke ord som hører sammen i en setning – for eksempel `the quick red fox jumped` er en sekvens med adjektiv–substantiv–verb som er forskjellig fra `lazy brown dog` sekvensen.  

### Hyppighet av ord og uttrykk

En nyttig fremgangsmåte når man analyserer store tekstmengder, er å lage en ordbok over alle interessante ord og uttrykk, og registrere hvor ofte de forekommer. Uttrykket `the quick red fox jumped over the lazy brown dog` har en ordhyppighet på 2 for «the».

La oss se på en eksempeltekst der vi teller hvor ofte ord forekommer. Diktet The Winners av Rudyard Kipling inneholder følgende vers:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Siden hyppigheten av uttrykk kan være uavhengig av store og små bokstaver eller skille mellom dem etter behov, har uttrykket `a friend` en hyppighet på 2, og `the` har en hyppighet på 6, mens `travels` har hyppigheten 2.

### N-grammer

En tekst kan deles opp i sekvenser med et bestemt antall ord: ett ord (unigram), to ord (bigrammer), tre ord (trigrammer) eller et hvilket som helst antall ord (n-grammer).

For eksempel `the quick red fox jumped over the lazy brown dog` gir en n-gram-score på 2 følgende n-grammer:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Det kan være enklere å se for seg dette som en boks som glir over setningen. Her er et eksempel med n-grammer på 3 ord; n-grammet står med fet skrift i hver setning:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![Glidende vindu for n-grammer](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> N-gramverdi på 3: Infografikk av [Jen Looper](https://twitter.com/jenlooper)

### Uthenting av substantivfraser

I de fleste setninger finnes det et substantiv som er setningens subjekt eller objekt. På engelsk kan man ofte kjenne det igjen ved at det står «a», «an» eller «the» foran. Å identifisere subjektet eller objektet i en setning ved å «hente ut substantivfrasen» er en vanlig oppgave innen behandling av naturlig språk når man prøver å forstå betydningen av en setning.

✅ Kan du finne substantivfrasene i setningen «I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.»?

I setningen `the quick red fox jumped over the lazy brown dog` finnes det to substantivfraser: **quick red fox** og **lazy brown dog**.

### Sentimentanalyse

En setning eller tekst kan analyseres for sentiment, altså hvor *positiv* eller *negativ* den er. Sentiment måles som *polaritet* og *objektivitet/subjektivitet*. Polariteten måles fra -1,0 til 1,0 (fra negativ til positiv) og fra 0,0 til 1,0 (fra mest objektiv til mest subjektiv).

✅ Senere lærer du at det finnes ulike måter å fastslå sentiment på ved hjelp av maskinlæring. Én måte er å lage en liste over ord og uttrykk som en menneskelig ekspert har kategorisert som positive eller negative, og bruke denne modellen på tekst for å beregne en polaritetsscore. Ser du hvordan dette kan fungere i noen tilfeller, men fungere dårligere i andre?

Verktøy for behandling av naturlig språk lærer mønstre fra teksten de bygges på, og kan derfor fungere forskjellig på tvers av språk, dialekter og kulturelle sammenhenger. En sentimentscore kan overse sarkasme, idiomer, negasjoner eller den omkringliggende samtalen. Se på scoren som et spor du kan undersøke, ikke som en vurdering av en person.

### Bøyning

Bøyning gjør det mulig å ta et ord og finne ordets entalls- eller flertallsform.

### Lemmatisering

Et *lemma* er grunnformen eller oppslagsformen for en gruppe ord, for eksempel *flew*, *flies*, *flying* har verbet *fly*.

Det finnes også nyttige databaser for forskere innen behandling av naturlig språk, særlig:

### WordNet

[WordNet](https://wordnet.princeton.edu/) er en database med ord, synonymer, antonymer og mange andre opplysninger om hvert ord på en rekke språk. Den er svært nyttig når man skal lage oversettelser, stavekontroller eller språkverktøy av alle slag.

## Biblioteker for behandling av naturlig språk

Heldigvis trenger du ikke å lage alle disse teknikkene selv. Det finnes utmerkede Python-biblioteker som gjør dem langt mer tilgjengelige for utviklere som ikke er spesialister på behandling av naturlig språk eller maskinlæring. De neste leksjonene inneholder flere eksempler på slike biblioteker, men her får du lære noen nyttige eksempler som vil hjelpe deg med den neste oppgaven.

### Øvelse – bruk av `TextBlob` biblioteket

La oss bruke et bibliotek som heter TextBlob, siden det inneholder nyttige API-er for slike oppgaver. TextBlob «står på skuldrene til kjempene [NLTK](https://nltk.org) og [pattern](https://github.com/clips/pattern), og fungerer godt sammen med begge.» Det har en betydelig mengde maskinlæring innebygd i API-et.

> Merk: En nyttig [hurtigstartguide](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) for TextBlob finnes for erfarne Python-utviklere 

Når du prøver å identifisere *substantivfraser*, tilbyr TextBlob flere ulike ekstraktorer for å finne substantivfraser. 

1. Ta en titt på `ConllExtractor`.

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

    > Hva foregår her? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) er «en substantivfraseekstraktor som bruker chunk-parsing trent på treningskorpuset ConLL-2000». ConLL-2000 viser til konferansen Conference on Computational Natural Language Learning i 2000. Hvert år arrangerte konferansen en workshop for å ta for seg et vanskelig problem innen behandling av naturlig språk, og i 2000 var temaet gruppering av substantiv. En modell ble trent på Wall Street Journal, med «delene 15–18 som treningsdata (211727 tokener) og del 20 som testdata (47377 tokener)». Du kan lese [artikkelen om den delte oppgaven](https://aclanthology.org/W00-0726/) og [resultatene](https://ifarm.nl/erikt/research/np-chunking.html).

### Utfordring – forbedre boten din med behandling av naturlig språk

I forrige leksjon bygde du en svært enkel spørsmål-og-svar-bot. Nå skal du gjøre Marvin litt mer empatisk ved å analysere sentimentet i inndataene dine og skrive ut et svar som passer til sentimentet. Du må også identifisere en `noun_phrase` og spørre om den.

Slik bygger du en bedre samtalebot:

1. Skriv ut instruksjoner som forklarer brukeren hvordan boten skal brukes
2. Start løkken 
   1. Ta imot brukerens inndata
   2. Hvis brukeren har bedt om å avslutte, avslutt
   3. Behandle brukerens inndata og finn et passende sentimentsvar
   4. Hvis det finnes en substantivfrase i sentimentet, sett den i flertall og be om mer informasjon om temaet
   5. Skriv ut svaret
3. gå tilbake til trinn 2

Her er en kodebit som bruker TextBlob til å fastslå sentiment. Merk at det bare finnes fire *graderinger* av sentimentsvar (men du kan gjerne ha flere):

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

Her er noen eksempelutdata som kan hjelpe deg (brukerens inndata står på linjene som begynner med >):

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

En mulig løsning på oppgaven er [her](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Kunnskapssjekk

1. Tror du at de empatiske svarene ville «lure» noen til å tro at boten faktisk forsto dem?
2. Blir boten mer «troverdig» av å identifisere substantivfrasen?
3. Hvorfor kan det være nyttig å hente ut en «substantivfrase» fra en setning?

---

Implementer boten fra den forrige kunnskapssjekken, og test den på en venn. Klarer den å lure vennen? Kan du gjøre boten mer «troverdig»?

## 🚀Utfordring

Velg en oppgave fra den forrige kunnskapssjekken og prøv å implementere den. Test boten på en venn. Klarer den å lure vennen? Kan du gjøre boten mer «troverdig»?

## [Quiz etter forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Repetisjon og selvstudium

I de neste leksjonene lærer du mer om sentimentanalyse. Les om denne interessante teknikken i artikler som disse hos [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Oppgave 

[Få en bot til å svare](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->