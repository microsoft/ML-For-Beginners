# Veelvoorkomende taken en technieken voor natuurlijke taalverwerking

Bij de meeste *taken voor natuurlijke taalverwerking* moet de te verwerken tekst worden opgesplitst en onderzocht, en moeten de resultaten worden opgeslagen of worden vergeleken met regels en gegevenssets. Met deze taken kan de programmeur het _betekenis_ of _bedoeling_ of alleen de _frequentie_ van termen en woorden in een tekst afleiden.

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Laten we veelgebruikte technieken voor tekstverwerking ontdekken. In combinatie met machine learning helpen deze technieken je om grote hoeveelheden tekst efficiënt te analyseren. Maar voordat we ML op deze taken toepassen, bekijken we eerst de problemen waarmee een NLP-specialist te maken krijgt.

## Veelvoorkomende NLP-taken

Er zijn verschillende manieren om een tekst te analyseren waaraan je werkt. Je kunt bepaalde taken uitvoeren; daarmee kun je inzicht krijgen in de tekst en conclusies trekken. Meestal voer je deze taken in een vaste volgorde uit.

### Tokenisatie

Het eerste wat de meeste NLP-algoritmen moeten doen, is de tekst opsplitsen in tokens of woorden. Dat klinkt eenvoudig, maar rekening houden met leestekens en de woord- en zinsgrenzen van verschillende talen kan lastig zijn. Mogelijk moet je verschillende methoden gebruiken om de grenzen te bepalen.

![tokenisatie](../../../../translated_images/nl/tokenization.1641a160c66cd2d9.webp)
> Een zin tokeniseren uit **Pride and Prejudice**. Infographic door [Jen Looper](https://twitter.com/jenlooper)

### Embeddings

[Woordembeddings](https://wikipedia.org/wiki/Word_embedding) zijn een manier om je tekstgegevens numeriek om te zetten. Embeddings worden zo gemaakt dat woorden met een vergelijkbare betekenis, of woorden die vaak samen worden gebruikt, bij elkaar worden gegroepeerd.

![woordembeddings](../../../../translated_images/nl/embedding.2cf8953c4b3101d1.webp)
> ‘Ik heb het grootste respect voor uw zenuwen, ze zijn mijn oude vrienden.’ - Woordembeddings voor een zin uit **Pride and Prejudice**. Infographic door [Jen Looper](https://twitter.com/jenlooper)

✅ Probeer [deze interessante tool](https://projector.tensorflow.org/) om met woordembeddings te experimenteren. Als je op een woord klikt, zie je groepen vergelijkbare woorden: ‘toy’ wordt gegroepeerd met ‘disney’, ‘lego’, ‘playstation’ en ‘console’.

### Ontleden en woordsoorten taggen

Elk getokeniseerd woord kan als woordsoort worden getagd: een zelfstandig naamwoord, werkwoord of bijvoeglijk naamwoord. De zin `the quick red fox jumped over the lazy brown dog` kan POS-tags krijgen zoals fox = zelfstandig naamwoord, jumped = werkwoord.

![ontleding](../../../../translated_images/nl/parse.d0c5bbe1106eae8f.webp)

> Een zin ontleden uit **Pride and Prejudice**. Infographic door [Jen Looper](https://twitter.com/jenlooper)

Ontleden houdt in dat je herkent welke woorden in een zin met elkaar verband houden. Bijvoorbeeld: `the quick red fox jumped` is een reeks van bijvoeglijk naamwoord, zelfstandig naamwoord en werkwoord, die losstaat van de `lazy brown dog` reeks.  

### Woord- en zinsfrequenties

Een nuttige werkwijze bij het analyseren van een grote hoeveelheid tekst is om een woordenboek samen te stellen met alle interessante woorden of zinsdelen en hoe vaak ze voorkomen. Het zinsdeel `the quick red fox jumped over the lazy brown dog` heeft een woordfrequentie van 2 voor de.

Laten we een voorbeeldtekst bekijken waarin we de frequentie van woorden tellen. Het gedicht The Winners van Rudyard Kipling bevat het volgende couplet:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Omdat zinsfrequenties hoofdlettergevoelig of hoofdletterongevoelig kunnen zijn, afhankelijk van wat nodig is, heeft het zinsdeel `a friend` een frequentie van 2 en `the` heeft een frequentie van 6, en `travels` is 2.

### N-grammen

Een tekst kan worden opgesplitst in reeksen woorden met een vaste lengte: één woord (unigram), twee woorden (bigrammen), drie woorden (trigrammen) of een willekeurig aantal woorden (n-grammen).

Bijvoorbeeld: `the quick red fox jumped over the lazy brown dog` met een n-gramscore van 2 levert de volgende n-grammen op:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Je kunt dit misschien makkelijker visualiseren als een schuivend venster over de zin. Hieronder zie je n-grammen van 3 woorden; het n-gram is in elke zin vetgedrukt:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![schuifvenster voor n-grammen](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> N-gramwaarde 3: infographic door [Jen Looper](https://twitter.com/jenlooper)

### Zelfstandignaamwoordgroepen extraheren

In de meeste zinnen staat een zelfstandig naamwoord dat het onderwerp of lijdend voorwerp van de zin is. In het Engels is dit vaak te herkennen aan een voorafgaand ‘a’, ‘an’ of ‘the’. Het onderwerp of lijdend voorwerp van een zin identificeren door de zelfstandig naamwoordgroep te extraheren, is een veelvoorkomende NLP-taak wanneer je de betekenis van een zin probeert te begrijpen.

✅ Kun je in de zin ‘I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.’ de zelfstandig naamwoordgroepen aanwijzen?

In de zin `the quick red fox jumped over the lazy brown dog` staan 2 zelfstandig naamwoordgroepen: **quick red fox** en **lazy brown dog**.

### Sentimentanalyse

Een zin of tekst kan worden geanalyseerd op sentiment, oftewel hoe *positief* of *negatief* deze is. Sentiment wordt gemeten aan de hand van *polariteit* en *objectiviteit/subjectiviteit*. Polariteit wordt gemeten van -1,0 tot 1,0 (van negatief tot positief) en van 0,0 tot 1,0 (van het meest objectief tot het meest subjectief).

✅ Later leer je dat er verschillende manieren zijn om sentiment met machine learning vast te stellen. Eén manier is om een lijst te maken van woorden en zinsdelen die door een menselijke expert als positief of negatief zijn ingedeeld, en dat model op tekst toe te passen om een polariteitsscore te berekenen. Kun je bedenken in welke situaties dit goed werkt en in welke minder goed?

NLP-tools leren patronen uit de tekst waarmee ze zijn gebouwd. Daardoor kunnen ze anders werken in verschillende talen, dialecten en culturele contexten. Een sentimentscore kan sarcasme, idiomen, ontkenningen of de omringende conversatie missen. Zie de score als een aanwijzing die je verder kunt onderzoeken, niet als een oordeel over iemand.

### Verbuiging

Met verbuiging kun je van een woord de enkelvouds- of meervoudsvorm bepalen.

### Lemmatisering

Een *lemma* is de stam of het trefwoord van een groep woorden, bijvoorbeeld *flew*, *flies*, *flying* hebben het werkwoord als lemma *fly*.

Er zijn ook nuttige databases beschikbaar voor NLP-onderzoekers, met name:

### WordNet

[WordNet](https://wordnet.princeton.edu/) is een database met woorden, synoniemen, antoniemen en veel andere gegevens over woorden in allerlei talen. De database is bijzonder nuttig bij het maken van vertalingen, spellingcontroleprogramma’s en allerlei soorten taalhulpmiddelen.

## NLP-bibliotheken

Gelukkig hoef je niet al deze technieken zelf te bouwen. Er zijn uitstekende Python-bibliotheken beschikbaar die dit veel toegankelijker maken voor ontwikkelaars die niet gespecialiseerd zijn in natuurlijke taalverwerking of machine learning. In de volgende lessen vind je hier meer voorbeelden van; hier leer je alvast enkele nuttige voorbeelden die je helpen bij de volgende opdracht.

### Oefening - met de bibliotheek `TextBlob` bibliotheek

Laten we een bibliotheek genaamd TextBlob gebruiken. Deze bevat handige API's voor dit soort taken. TextBlob ‘staat op de schouders van reuzen, namelijk [NLTK](https://nltk.org) en [pattern](https://github.com/clips/pattern), en werkt goed samen met beide.’ De API bevat behoorlijk wat ingebouwde ML-functionaliteit.

> Opmerking: er is een nuttige [Snelstartgids](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) voor TextBlob beschikbaar. Deze is aanbevolen voor ervaren Python-ontwikkelaars. 

Wanneer je probeert *zelfstandig naamwoordgroepen*, te identificeren, biedt TextBlob verschillende opties voor extractors om zelfstandig naamwoordgroepen te vinden. 

1. Bekijk `ConllExtractor`.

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

    > Wat gebeurt hier? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) is ‘een extractor voor zelfstandig naamwoordgroepen die gebruikmaakt van chunk parsing, getraind met het ConLL-2000-trainingscorpus’. ConLL-2000 verwijst naar de conferentie Conference on Computational Natural Language Learning uit 2000. Elk jaar organiseerde de conferentie een workshop om een lastig NLP-probleem aan te pakken. In 2000 was dat het opdelen in chunks van zelfstandignaamwoordgroepen. Een model werd getraind op de Wall Street Journal, met ‘secties 15-18 als trainingsgegevens (211727 tokens) en sectie 20 als testgegevens (47377 tokens)’. Je kunt het [paper over de gedeelde taak](https://aclanthology.org/W00-0726/) en de [resultaten](https://ifarm.nl/erikt/research/np-chunking.html).

### Uitdaging - verbeter je bot met NLP

In de vorige les heb je een heel eenvoudige vraag-en-antwoordbot gebouwd. Nu maak je Marvin wat meelevender door de sentimenten in je invoer te analyseren en een passende reactie af te drukken. Je moet ook een `noun_phrase` herkennen en ernaar vragen.

Dit zijn de stappen om een betere gespreksbot te bouwen:

1. Druk instructies af waarin je de gebruiker uitlegt hoe die met de bot kan communiceren
2. Start de lus 
   1. Accepteer gebruikersinvoer
   2. Als de gebruiker wil afsluiten, beëindig dan de lus
   3. Verwerk de gebruikersinvoer en bepaal welke sentimentreactie geschikt is
   4. Als er een zelfstandig naamwoordgroep in het sentiment wordt gevonden, zet deze dan in het meervoud en vraag om meer invoer over dat onderwerp
   5. Druk een reactie af
3. Ga terug naar stap 2

Hier is het codefragment om met TextBlob sentiment te bepalen. Let op: er zijn slechts vier *gradaties* voor sentimentreacties (maar je kunt er meer gebruiken als je wilt):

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

Hier is wat voorbeelduitvoer ter illustratie (gebruikersinvoer staat op de regels die beginnen met >):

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

Een mogelijke oplossing voor de opdracht is [hier](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Kennischeck

1. Denk je dat de meelevende reacties iemand zouden kunnen ‘laten geloven’ dat de bot diegene echt begrijpt?
2. Maakt het herkennen van de zelfstandig naamwoordgroep de bot ‘geloofwaardiger’?
3. Waarom zou het nuttig zijn om een ‘zelfstandig naamwoordgroep’ uit een zin te extraheren?

---

Bouw de bot uit de vorige kennischeck en test hem op een vriend. Kan hij die voor de gek houden? Kun je je bot ‘geloofwaardiger’ maken?

## 🚀Uitdaging

Kies een opdracht uit de vorige kennischeck en probeer die uit te voeren. Test de bot op een vriend. Kan hij die voor de gek houden? Kun je je bot ‘geloofwaardiger’ maken?

## [Quiz na afloop van de les](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Herhaling en zelfstudie

In de volgende lessen leer je meer over sentimentanalyse. Lees over deze interessante techniek in artikelen zoals deze op [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Opdracht 

[Laat een bot terugpraten](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->