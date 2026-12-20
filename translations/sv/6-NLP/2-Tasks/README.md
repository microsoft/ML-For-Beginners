# Vanliga uppgifter och tekniker inom behandling av naturligt språk

För de flesta *uppgifter inom behandling av naturligt språk* måste texten som ska bearbetas delas upp, undersökas och resultaten lagras eller jämföras med regler och datamängder. Med dessa uppgifter kan programmeraren härleda _betydelsen_ eller _avsikten_ eller bara _förekomsten_ av termer och ord i en text.

## [Quiz före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Låt oss upptäcka vanliga tekniker som används för att bearbeta text. I kombination med maskininlärning hjälper de dig att analysera stora mängder text effektivt. Innan vi tillämpar maskininlärning på dessa uppgifter ska vi dock förstå de problem som en specialist på behandling av naturligt språk stöter på.

## Vanliga uppgifter inom behandling av naturligt språk

Det finns olika sätt att analysera en text som du arbetar med. Du kan utföra olika uppgifter och med hjälp av dem få en förståelse för texten och dra slutsatser. Vanligtvis utför du uppgifterna i en viss ordning.

### Tokenisering

Det första de flesta algoritmer för behandling av naturligt språk behöver göra är förmodligen att dela upp texten i token, eller ord. Det låter enkelt, men det kan vara knepigt att hantera skiljetecken och olika språks avgränsare mellan ord och meningar. Du kan behöva använda olika metoder för att avgöra var gränserna går.

![tokenisering](../../../../translated_images/sv/tokenization.1641a160c66cd2d9.webp)
> Tokenisering av en mening ur **Stolthet och fördom**. Infografik av [Jen Looper](https://twitter.com/jenlooper)

### Inbäddningar

[Ordvektorer](https://wikipedia.org/wiki/Word_embedding) är ett sätt att omvandla textdata till tal. Ordvektorer skapas så att ord med liknande betydelse, eller ord som används tillsammans, hamnar nära varandra.

![ordvektorer](../../../../translated_images/sv/embedding.2cf8953c4b3101d1.webp)
> ”Jag hyser den största aktning för era nerver, de är mina gamla vänner.” – Ordvektorer för en mening ur **Stolthet och fördom**. Infografik av [Jen Looper](https://twitter.com/jenlooper)

✅ Prova [det här intressanta verktyget](https://projector.tensorflow.org/) för att experimentera med ordvektorer. Om du klickar på ett ord visas grupper av liknande ord: ”toy” grupperas med ”disney”, ”lego”, ”playstation” och ”console”.

### Parsning och ordklasstaggning

Varje tokeniserat ord kan tilldelas en ordklass – substantiv, verb eller adjektiv. Meningen `the quick red fox jumped over the lazy brown dog` kan ordklasstaggas så här: fox = substantiv, jumped = verb.

![parsning](../../../../translated_images/sv/parse.d0c5bbe1106eae8f.webp)

> Parsning av en mening ur **Stolthet och fördom**. Infografik av [Jen Looper](https://twitter.com/jenlooper)

Parsning innebär att känna igen vilka ord som hänger ihop i en mening – till exempel `the quick red fox jumped` är en sekvens med adjektiv, substantiv och verb, som skiljer sig från `lazy brown dog` sekvensen.  

### Frekvenser för ord och fraser

En användbar metod när man analyserar en stor textmängd är att skapa en ordbok över alla intressanta ord och fraser och hur ofta de förekommer. Frasen `the quick red fox jumped over the lazy brown dog` har en ordfrekvens på 2 för ordet.

Låt oss titta på en exempeltext där vi räknar hur ofta orden förekommer. Rudyard Kiplings dikt The Winners innehåller följande vers:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Eftersom frasfrekvenser kan vara skiftlägeskänsliga eller inte, beroende på vad som krävs, har frasen `a friend` en frekvens på 2 och `the` en frekvens på 6, och `travels` har frekvensen 2.

### N-gram

En text kan delas upp i sekvenser med ett bestämt antal ord: ett ord (unigram), två ord (bigram), tre ord (trigram) eller valfritt antal ord (n-gram).

Till exempel `the quick red fox jumped over the lazy brown dog` ger en n-grampoäng på 2 följande n-gram:

1. den snabba 
2. snabba röda 
3. röda räven
4. räven hoppade 
5. hoppade över 
6. över den 
7. den lata 
8. lata bruna 
9. bruna hunden

Det kan vara enklare att visualisera detta som en ruta som glider över meningen. Här visas n-gram med 3 ord; n-grammet är fetstilt i varje mening:

1.   <u>**den snabba röda**</u> räven hoppade över den lata bruna hunden
2.   den **<u>snabba röda räven</u>** hoppade över den lata bruna hunden
3.   den snabba **<u>röda räven hoppade</u>** över den lata bruna hunden
4.   den snabba röda **<u>räven hoppade över</u>** den lata bruna hunden
5.   den snabba röda räven **<u>hoppade över den</u>** lata bruna hunden
6.   den snabba röda räven hoppade **<u>över den lata</u>** bruna hunden
7.   den snabba röda räven hoppade över <u>**den lata bruna**</u> hunden
8.   den snabba röda räven hoppade över den **<u>lata bruna hunden</u>**

![glidande fönster för n-gram](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> N-gramvärde 3: Infografik av [Jen Looper](https://twitter.com/jenlooper)

### Extrahering av nominalfraser

I de flesta meningar finns ett substantiv som är meningens subjekt eller objekt. På engelska går det ofta att identifiera genom att det föregås av ”a”, ”an” eller ”the”. Att hitta subjektet eller objektet i en mening genom att ”extrahera nominalfrasen” är en vanlig uppgift inom behandling av naturligt språk när man försöker förstå en menings betydelse.

✅ Kan du identifiera nominalfraserna i meningen ”Jag kan inte komma ihåg tidpunkten, platsen, blicken eller orden som lade grunden. Det var så länge sedan. Jag var redan mitt i det innan jag förstod att jag hade börjat.”?

I meningen `the quick red fox jumped over the lazy brown dog` finns det två nominalfraser: **snabba röda räven** och **lata bruna hunden**.

### Sentimentanalys

En mening eller text kan analyseras med avseende på sentiment, det vill säga hur *positiv* eller *negativ* den är. Sentiment mäts i termer av *polaritet* och *objektivitet/subjektivitet*. Polaritet mäts från -1,0 till 1,0 (från negativt till positivt) och från 0,0 till 1,0 (från mest objektivt till mest subjektivt).

✅ Senare får du lära dig att det finns olika sätt att avgöra sentiment med hjälp av maskininlärning. Ett sätt är att låta en mänsklig expert kategorisera ord och fraser som positiva eller negativa och sedan använda den modellen på text för att beräkna ett polaritetsvärde. Kan du se hur detta skulle fungera i vissa situationer, men fungera sämre i andra?

Verktyg för behandling av naturligt språk lär sig mönster från texten som används för att bygga dem, så de kan fungera olika i olika språk, dialekter och kulturella sammanhang. Ett sentimentvärde kan missa ironi, idiom, negation eller den omgivande konversationen. Se värdet som en ledtråd att undersöka, inte som en bedömning av en person.

### Böjning

Böjning gör det möjligt att ta ett ord och få fram dess singular- eller pluralform.

### Lemmatiseing

Ett *lemma* är grundformen eller uppslagsformen för en grupp ord, till exempel *flög*, *flyger*, *flygande* har verbet *flyga*.

Det finns också användbara databaser för den som forskar inom behandling av naturligt språk, särskilt:

### WordNet

[WordNet](https://wordnet.princeton.edu/) är en databas med ord, synonymer, antonymer och många andra uppgifter om ord på många olika språk. Den är mycket användbar när man försöker skapa översättningar, stavningskontroller eller språkhjälpmedel av alla slag.

## Bibliotek för behandling av naturligt språk

Lyckligtvis behöver du inte själv bygga alla dessa tekniker, eftersom det finns utmärkta Python-bibliotek som gör dem betydligt mer tillgängliga för utvecklare som inte är specialiserade på behandling av naturligt språk eller maskininlärning. De kommande lektionerna innehåller fler exempel på sådana bibliotek, men här får du lära dig några användbara exempel som hjälper dig med nästa uppgift.

### Övning – använda `TextBlob` biblioteket

Vi ska använda ett bibliotek som heter TextBlob, eftersom det innehåller användbara API:er för den här typen av uppgifter. TextBlob ”står på jättars axlar, nämligen [NLTK](https://nltk.org) och [pattern](https://github.com/clips/pattern), och fungerar bra tillsammans med båda.” Det innehåller en hel del maskininlärning i sitt API.

> Obs! En användbar [snabbstartsguide](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) finns för TextBlob och rekommenderas för erfarna Python-utvecklare 

När du försöker identifiera *nominalfraser*, erbjuder TextBlob flera extraherare för att hitta nominalfraser. 

1. Titta på `ConllExtractor`.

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

    > Vad är det som händer här? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) är ”en extraherare för nominalfraser som använder chunk-parsning tränad med träningskorpusen ConLL-2000”. ConLL-2000 syftar på konferensen Computational Natural Language Learning år 2000. Varje år anordnade konferensen en workshop för att ta itu med ett svårlöst problem inom behandling av naturligt språk, och år 2000 handlade det om nominalfraser. En modell tränades på Wall Street Journal, med ”avsnitt 15–18 som träningsdata (211727 token) och avsnitt 20 som testdata (47377 token)”. Du kan läsa [artikeln om den gemensamma uppgiften](https://aclanthology.org/W00-0726/) och [resultaten](https://ifarm.nl/erikt/research/np-chunking.html).

### Utmaning – förbättra din bot med behandling av naturligt språk

I föregående lektion byggde du en mycket enkel fråge- och svarbot. Nu ska du göra Marvin lite mer förstående genom att analysera sentimentet i användarens inmatning och skriva ut ett svar som passar sentimentet. Du behöver också identifiera en `noun_phrase` och fråga om den.

Steg för att bygga en bättre konversationsbot:

1. Skriv ut instruktioner som förklarar hur användaren ska interagera med boten
2. Starta en loop 
   1. Ta emot användarens inmatning
   2. Om användaren har bett om att avsluta, avsluta då
   3. Bearbeta användarens inmatning och avgör vilket sentimentsvar som passar
   4. Om en nominalfras upptäcks i sentimentet, gör den plural och be om mer information om ämnet
   5. Skriv ut svaret
3. gå tillbaka till steg 2

Här är ett kodavsnitt som avgör sentiment med TextBlob. Observera att det bara finns fyra *nyanser* i sentimentsvaren (men du kan ha fler om du vill):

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

Här är några exempel på utdata som vägledning (användarinmatningen står på raderna som börjar med >):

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

En möjlig lösning på uppgiften är [här](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Kunskapskontroll

1. Tror du att de förstående svaren skulle kunna ”lura” någon att tro att boten faktiskt förstod personen?
2. Blir boten mer ”trovärdig” av att identifiera nominalfrasen?
3. Varför kan det vara användbart att extrahera en ”nominalfras” ur en mening?

---

Implementera boten från den föregående kunskapskontrollen och testa den på en vän. Kan den lura dem? Kan du göra boten mer ”trovärdig”?

## 🚀Utmaning

Välj en uppgift från den föregående kunskapskontrollen och försök implementera den. Testa boten på en vän. Kan den lura dem? Kan du göra boten mer ”trovärdig”?

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Repetition och självstudier

Under de kommande lektionerna får du lära dig mer om sentimentanalys. Läs om den här intressanta tekniken i artiklar som dessa på [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Uppgift 

[Få en bot att svara](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->