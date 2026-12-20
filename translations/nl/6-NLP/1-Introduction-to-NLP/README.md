# Inleiding tot natuurlijke taalverwerking

Deze les behandelt een korte geschiedenis en belangrijke concepten van *natuurlijke taalverwerking*, een deelgebied van de *computationele taalkunde*.

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Inleiding

NLP, zoals het meestal wordt genoemd, is een van de bekendste gebieden waarin machine learning is toegepast en in productiesoftware wordt gebruikt.

✅ Kun je software bedenken die je elke dag gebruikt en waarin waarschijnlijk NLP is ingebouwd? Denk ook aan je tekstverwerkingsprogramma's of mobiele apps die je regelmatig gebruikt.

Je leert over:

- **Het idee van talen**. Hoe talen zijn ontstaan en wat de belangrijkste studiegebieden zijn geweest.
- **Definitie en concepten**. Je leert ook definities en concepten over hoe computers tekst verwerken, waaronder parseren, grammatica en het identificeren van zelfstandige naamwoorden en werkwoorden. In deze les doe je enkele programmeeropdrachten en worden verschillende belangrijke concepten geïntroduceerd die je in de volgende lessen leert programmeren.

## Computationele taalkunde

Computationele taalkunde is een onderzoeks- en ontwikkelingsgebied dat al vele decennia bestaat en bestudeert hoe computers met talen kunnen werken en deze zelfs kunnen begrijpen, vertalen en ermee kunnen communiceren. Natuurlijke taalverwerking (NLP) is een verwant vakgebied dat zich richt op hoe computers 'natuurlijke', oftewel menselijke, talen kunnen verwerken.

### Voorbeeld - dicteren op je telefoon

Als je ooit iets tegen je telefoon hebt gedicteerd in plaats van het te typen, of een virtuele assistent een vraag hebt gesteld, werd je spraak omgezet in tekst en vervolgens verwerkt of *geparseerd* op basis van de taal die je sprak. De herkende trefwoorden werden vervolgens omgezet in een formaat dat de telefoon of assistent kon begrijpen en waarop die kon reageren.

![begrip](../../../../translated_images/nl/comprehension.619708fc5959b0f6.webp)
> Echt taalbegrip is moeilijk! Afbeelding van [Jen Looper](https://twitter.com/jenlooper)

### Hoe wordt deze technologie mogelijk gemaakt?

Dit is mogelijk doordat iemand een computerprogramma heeft geschreven dat dit doet. Enkele decennia geleden voorspelden sommige sciencefictionschrijvers dat mensen vooral tegen hun computers zouden praten en dat computers altijd precies zouden begrijpen wat ze bedoelden. Helaas bleek dit een moeilijker probleem dan velen dachten. Hoewel we het probleem tegenwoordig veel beter begrijpen, zijn er aanzienlijke uitdagingen bij het bereiken van 'perfecte' natuurlijke taalverwerking als het gaat om het begrijpen van de betekenis van een zin. Dit is een bijzonder moeilijk probleem wanneer het gaat om het begrijpen van humor of het herkennen van emoties zoals sarcasme in een zin.

Op dit punt denk je misschien terug aan de grammatic lessen op school, waar de leraar de zinsdelen behandelde. In sommige landen krijgen leerlingen grammatica en taalkunde als apart vak, maar op veel plaatsen maken deze onderwerpen deel uit van het leren van een taal: je eerste taal op de basisschool (leren lezen en schrijven) en misschien een tweede taal in het voortgezet onderwijs of op de middelbare school. Maak je geen zorgen als je geen expert bent in het onderscheiden van zelfstandige naamwoorden en werkwoorden, of bijwoorden en bijvoeglijke naamwoorden!

Als je moeite hebt met het verschil tussen de *onvoltooid tegenwoordige tijd* en de *tegenwoordige duurvorm*, ben je niet de enige. Veel mensen vinden dit lastig, zelfs moedertaalsprekers. Het goede nieuws is dat computers erg goed zijn in het toepassen van formele regels, en je leert code schrijven waarmee je een zin kunt *parseren* net zo goed als een mens. De grotere uitdaging die je later onderzoekt, is het begrijpen van de *betekenis*, en het *sentiment*, van een zin.

## Vereiste voorkennis

De belangrijkste vereiste voor deze les is dat je de taal van de les kunt lezen en begrijpen. Er zijn geen wiskundige problemen of vergelijkingen om op te lossen. Hoewel de oorspronkelijke auteur deze les in het Engels schreef, is ze ook in andere talen vertaald, dus misschien lees je een vertaling. Er zijn voorbeelden waarin verschillende talen worden gebruikt (om de grammaticaregels van verschillende talen met elkaar te vergelijken). Deze zijn *niet* vertaald, maar de toelichtende tekst wel, dus de betekenis zou duidelijk moeten zijn.

Voor de programmeeropdrachten gebruik je Python; de voorbeelden zijn geschreven voor Python 3.8.

In dit onderdeel heb je het volgende nodig en gebruik je:

- **Python 3 begrijpen**.  Programmeertaal begrijpen in Python 3; in deze les gebruiken we invoer, lussen, bestanden lezen en arrays.
- **Visual Studio Code + extensie**. We gebruiken Visual Studio Code en de Python-extensie. Je kunt ook een Python-IDE naar keuze gebruiken.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) is een eenvoudige tekstverwerkingsbibliotheek voor Python. Volg de instructies op de TextBlob-website om deze op je systeem te installeren (installeer ook de corpora, zoals hieronder wordt getoond):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Tip: Je kunt Python rechtstreeks uitvoeren in VS Code-omgevingen. Bekijk de [documentatie](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) voor meer informatie.

## Praten met machines

De geschiedenis van pogingen om computers menselijke taal te laten begrijpen gaat tientallen jaren terug. Een van de eerste wetenschappers die natuurlijke taalverwerking overwoog, was *Alan Turing*.

### De 'Turingtest'

Toen Turing in de jaren 1950 onderzoek deed naar *kunstmatige intelligentie* vroeg hij zich af of een gesprekstest met een mens en een computer kon worden uitgevoerd (via getypte berichten) waarbij de menselijke gesprekspartner niet wist of die met een ander mens of met een computer communiceerde.

Als de mens na een gesprek van enige tijd niet kon vaststellen of de antwoorden van een computer afkomstig waren, kon je dan zeggen dat de computer *dacht*?

### De inspiratie - 'het imitatiespel'

Het idee hiervoor kwam van een gezelschapsspel genaamd *The Imitation Game* waarin een ondervrager alleen in een kamer zit en moet bepalen welke van twee mensen (in een andere kamer) respectievelijk een man en een vrouw zijn. De ondervrager kan briefjes sturen en moet proberen vragen te bedenken waarvan de geschreven antwoorden het geslacht van de onbekende persoon onthullen. Natuurlijk proberen de spelers in de andere kamer de ondervrager te misleiden door vragen zo te beantwoorden dat ze de ondervrager op een dwaalspoor brengen of in verwarring brengen, terwijl ze ook de indruk wekken eerlijk te antwoorden.

### Eliza ontwikkelen

In de jaren 1960 ontwikkelde een MIT-wetenschapper genaamd *Joseph Weizenbaum* een programma [*Eliza*](https://wikipedia.org/wiki/ELIZA), een computertherapeut die de gebruiker vragen stelde en de indruk wekte diens antwoorden te begrijpen. Hoewel Eliza een zin kon parseren en bepaalde grammaticale constructies en trefwoorden kon herkennen om een redelijk antwoord te geven, kon je niet zeggen dat het programma de zin *begreep* . Als Eliza een zin kreeg met de vorm "**Ik ben** <u>verdrietig</u>" kon het de woorden in de zin bijvoorbeeld herschikken en vervangen, zodat het antwoord werd: "Hoelang ben **je al** <u>verdrietig</u>". 

?" Dit wekte de indruk dat Eliza de uitspraak begreep en een vervolgvraag stelde, terwijl het in werkelijkheid de tijd veranderde en enkele woorden toevoegde. Als Eliza geen trefwoord herkende waarop het een antwoord had, gaf het in plaats daarvan een willekeurig antwoord dat op veel verschillende uitspraken van toepassing kon zijn. Eliza kon gemakkelijk voor de gek worden gehouden; als een gebruiker bijvoorbeeld schreef: "**Je bent** een <u>fiets</u>" kon het programma antwoorden: "Hoelang ben **ik al** een <u>fiets</u>?", in plaats van een beter doordacht antwoord.

[![Praten met Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Klik op de afbeelding hierboven voor een video over het oorspronkelijke ELIZA-programma

> Opmerking: Je kunt de oorspronkelijke beschrijving van [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) uit 1966 lezen als je een ACM-account hebt. Je kunt ook over Eliza lezen op [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Oefening - een eenvoudige gespreksbot programmeren

Een gespreksbot, zoals Eliza, is een programma dat invoer van gebruikers uitlokt en de indruk wekt dat het die begrijpt en intelligent reageert. In tegenstelling tot Eliza heeft onze bot geen verschillende regels die de indruk wekken van een intelligent gesprek. Onze bot kan maar één ding: het gesprek gaande houden met willekeurige antwoorden die in bijna elk eenvoudig gesprek zouden kunnen passen.

### Het plan

De stappen voor het bouwen van een gespreksbot:

1. Toon instructies die de gebruiker uitleggen hoe die met de bot kan communiceren
2. Start een lus
   1. Accepteer invoer van de gebruiker
   2. Als de gebruiker wil afsluiten, beëindig dan het programma
   3. Verwerk de invoer van de gebruiker en bepaal het antwoord (in dit geval is het antwoord een willekeurige keuze uit een lijst met algemene mogelijke antwoorden)
   4. Toon het antwoord
3. ga terug naar stap 2

### De bot bouwen

Laten we nu de bot maken. We beginnen met het definiëren van enkele zinnen.

1. Maak deze bot zelf in Python met de volgende willekeurige antwoorden:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Hier is wat voorbeelduitvoer als leidraad (invoer van de gebruiker staat op de regels die beginnen met `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    Een mogelijke oplossing voor de opdracht is [hier](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Uitdaging

Kies een van de onderdelen hierboven met de titel "Stop en denk na" en probeer die code te geven, of schrijf een oplossing op papier met pseudocode.

In de volgende les leer je over een aantal andere manieren om natuurlijke taal te parseren en over machine learning.

## [Quiz na afloop van de les](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Herhaling en zelfstudie

Bekijk de onderstaande bronnen voor verdere lectuur.

### Bronnen

1. Schubert, Lenhart, "Computational Linguistics", *The Stanford Encyclopedia of Philosophy* (Voorjaarseditie 2020), Edward N. Zalta (red.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University, "About WordNet." [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Opdracht 

[Zoek naar een bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->