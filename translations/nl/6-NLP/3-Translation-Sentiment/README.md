# Vertaling en sentimentanalyse met ML

In de vorige lessen heb je geleerd hoe je een eenvoudige bot bouwt met `TextBlob`, een bibliotheek die achter de schermen ML gebruikt voor basistaken op het gebied van NLP, zoals het extraheren van zelfstandignaamwoordgroepen. Een andere belangrijke uitdaging in de computationele taalkunde is het nauwkeurig _vertalen_ van een zin van de ene gesproken of geschreven taal naar een andere.

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Vertalen is een zeer moeilijk probleem, mede doordat er duizenden talen zijn en elke taal heel andere grammaticaregels kan hebben. Een aanpak is om de formele grammaticaregels van één taal, zoals het Engels, om te zetten in een taalonafhankelijke structuur en die vervolgens te vertalen door de structuur om te zetten naar een andere taal. Deze aanpak houdt in dat je de volgende stappen uitvoert:

1. **Identificatie**. Identificeer of label de woorden in de brontaal als zelfstandige naamwoorden, werkwoorden enzovoort.
2. **Vertaling maken**. Maak een directe vertaling van elk woord in de vorm van de doeltaal.

### Voorbeeldzin, van Engels naar Iers

In het ‘Engels’ bestaat de zin _Ik voel me blij_ uit drie woorden in deze volgorde:

- **onderwerp** (ik)
- **werkwoord** (voel)
- **bijvoeglijk naamwoord** (blij)

In de Ierse taal heeft dezelfde zin echter een heel andere grammaticale structuur: emoties zoals "*blij*" of "*verdrietig*" worden uitgedrukt als iets dat zich bevindt *op* jou.

De Engelse uitdrukking `I feel happy` zou in het Iers zijn `Tá athas orm`. Een *letterlijke* vertaling zou zijn `Happy is upon me`.

Een Ierse spreker die naar het Engels vertaalt, zou zeggen `I feel happy`, niet `Happy is upon me`, omdat die de betekenis van de zin begrijpt, ook al zijn de woorden en de zinsstructuur anders.

De formele woordvolgorde van de Ierse zin is:

- **werkwoord** (Tá of is)
- **bijvoeglijk naamwoord** (áthas, of blij)
- **onderwerp** (orm, of op mij)

## Vertaling

Een naïef vertaalprogramma zou alleen woorden kunnen vertalen en de zinsstructuur negeren.

✅ Als je als volwassene een tweede (of derde of nog meer) taal hebt geleerd, ben je misschien begonnen met denken in je moedertaal: je vertaalde in gedachten een begrip woord voor woord naar de tweede taal en sprak daarna je vertaling uit. Dit is vergelijkbaar met wat naïeve vertaalprogramma’s doen. Om vloeiend te worden, is het belangrijk om deze fase achter je te laten!

Naïef vertalen leidt tot slechte (en soms hilarische) verkeerde vertalingen: `I feel happy` wordt letterlijk vertaald als `Mise bhraitheann athas` in het Iers. Dat betekent (letterlijk) `me feel happy` en is geen geldige Ierse zin. Hoewel Engels en Iers worden gesproken op twee eilanden die dicht bij elkaar liggen, zijn het zeer verschillende talen met verschillende grammaticale structuren.

> Je kunt enkele video’s bekijken over Ierse taaltradities, zoals [deze](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Benaderingen met machine learning

Tot nu toe heb je geleerd over de aanpak waarbij natuurlijke taalverwerking gebruikmaakt van formele regels. Een andere aanpak is om de betekenis van de woorden te negeren en _in plaats daarvan machine learning te gebruiken om patronen te herkennen_. Dit kan werken bij vertalingen als je veel tekst hebt (een *corpus*) of teksten (*corpora*) in zowel de bron- als de doeltaal.

Denk bijvoorbeeld aan *Pride and Prejudice*, een bekende Engelse roman uit 1813 van Jane Austen. Als je het boek in het Engels en een menselijke vertaling van het boek in het *Frans*, bekijkt, kun je uitdrukkingen in de ene taal herkennen die in de andere _idiomatisch_ worden vertaald. Dat ga je zo meteen doen.

Als bijvoorbeeld een Engelse uitdrukking zoals `I have no money` letterlijk naar het Frans wordt vertaald, kan dat `Je n'ai pas de monnaie`worden. ‘Monnaie’ is een lastig Frans ‘vals vriend’, omdat ‘money’ en ‘monnaie’ geen synoniemen zijn. Een betere vertaling die een mens zou kunnen maken, is `Je n'ai pas d'argent`, omdat die de betekenis beter weergeeft: je hebt geen geld (in plaats van ‘kleingeld’, wat de betekenis is van ‘monnaie’).

![monnaie](../../../../translated_images/nl/monnaie.606c5fa8369d5c3b.webp)

> Afbeelding van [Jen Looper](https://twitter.com/jenlooper)

Als een ML-model genoeg menselijke vertalingen heeft om op te worden getraind, kan het de nauwkeurigheid van vertalingen verbeteren door veelvoorkomende patronen te herkennen in teksten die eerder zijn vertaald door deskundige moedertaalsprekers van beide talen.

### Optionele oefening - automatische vertaling

`TextBlob.translate()` is verwijderd in TextBlob 0.18.0. De sentimentoefeningen hieronder gebruiken `TextBlob` en hebben geen vertaaldienst nodig. Als je automatische vertaling wilt verkennen, kun je optioneel `GoogleTranslator` uit de `deep-translator` bibliotheek gebruiken.

Live vertaling is optioneel. Als je toegang tot internet hebt en Google Translate beschikbaar is, installeer je de bibliotheken in je actieve Python-omgeving:

```bash
python -m pip install deep-translator textblob
```

Probeer de beroemde eerste zin van **Pride and Prejudice**. Wanneer je dit voorbeeld uitvoert, wordt de zin naar de externe vertaaldienst van Google verstuurd. Gebruik daarom alleen deze gepubliceerde tekst van Jane Austen, en nooit persoonlijke, privé- of gevoelige tekst:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate kan bijvoorbeeld een vertaling opleveren zoals: "C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!". Dit is een illustratief voorbeeld, geen uitvoer van je huidige uitvoering; de exacte uitvoer kan veranderen wanneer de dienst wordt bijgewerkt.

Vergelijk dit met de Franse vertaling uit 1932 van het boek, door V. Leconte en Ch. Pressoir:

"C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles."

De versie uit 1932 bevat details die niet in de oorspronkelijke zin staan. Gebruik de voorbeelden om na te denken over de invloed die vertaalkeuzes kunnen hebben op betekenis en context; een machinevertaling is niet altijd beter of slechter dan een menselijke vertaling.

> Wat gebeurt hier? Achter de schermen `GoogleTranslator` gebruikt dit Google Translate, een geavanceerde AI die miljoenen uitdrukkingen kan analyseren om de beste formuleringen voor de betreffende taak te voorspellen. Voor dit voorbeeld is een internetverbinding nodig, maar geen API-sleutel. De tekst wordt naar een externe dienst gestuurd, dus gebruik geen gevoelige of privétekst. De beschikbaarheid van de dienst en limieten voor het aantal verzoeken kunnen van invloed zijn op de oefening.

Als je Google Translate niet kunt bereiken, of als de dienst niet beschikbaar is of het aantal verzoeken beperkt, sla dan het livevoorbeeld over en gebruik de twee voorbeelden hierboven. Je hoeft geen Frans te kennen of een bibliotheek te installeren: de Engelse zin zegt dat van een rijke, ongehuwde man wordt verwacht dat hij een vrouw wil. In de passage uit 1932 wordt verder beschreven hoe buren hem als mogelijke echtgenoot voor hun dochters zien. Deze context helpt je de betekenis te bespreken, maar alleen de lengte zegt niets over nauwkeurigheid of toon. Denk daarna na over het volgende:

- Welke ideeën uit de Engelse zin komen in elk voorbeeld terug? Welk extra idee staat in de passage uit 1932?
- Welke invloed heeft die extra context op betekenis en nauwkeurigheid?
- Wat valt je op aan de lengte en formulering? Voor welke oordelen over de exacte betekenis of toon zou je Frans moeten kennen?
- Maakt het toevoegen van details een vertaling automatisch beter? Waarom wel of niet?

✅ Als live vertaling beschikbaar is, probeer dan nog enkele zinnen. Vergelijk de resultaten met de gegeven voorbeelden en bespreek wanneer verschillende vertaalkeuzes nuttig kunnen zijn.

## Sentimentanalyse

Een ander gebied waarop machine learning heel goed kan werken, is sentimentanalyse. Een aanpak voor sentiment zonder ML is het herkennen van woorden en uitdrukkingen die ‘positief’ en ‘negatief’ zijn. Bereken vervolgens voor een nieuw stuk tekst de totale waarde van de positieve, negatieve en neutrale woorden om het algemene sentiment vast te stellen. 

Deze aanpak is gemakkelijk voor de gek te houden, zoals je misschien hebt gezien bij de Marvin-opdracht: de zin `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` drukt een sarcastisch, negatief sentiment uit, maar het eenvoudige algoritme herkent ‘geweldig’, ‘fantastisch’ en ‘blij’ als positief en ‘verspilling’, ‘verloren’ en ‘donker’ als negatief. Het algehele sentiment wordt beïnvloed door deze tegenstrijdige woorden.

✅ Sta even stil bij de manier waarop wij als mensen sarcasme overbrengen. Intonatie speelt daarbij een grote rol. Probeer de zin "Nou, die film was geweldig" op verschillende manieren uit te spreken en ontdek hoe je stem de betekenis overbrengt.

### ML-benaderingen

De ML-aanpak zou zijn om handmatig verzamelingen positieve en negatieve teksten bijeen te brengen, zoals tweets, filmrecensies of andere teksten waarvoor iemand een score heeft gegeven *en* een schriftelijke mening. Vervolgens kunnen NLP-technieken worden toegepast op meningen en scores, zodat patronen zichtbaar worden (bijvoorbeeld: positieve filmrecensies bevatten vaker de uitdrukking ‘Oscarwaardig’ dan negatieve filmrecensies, en in positieve restaurantrecensies staat ‘gastronomisch’ veel vaker dan ‘walgelijk’).

> ⚖️ **Voorbeeld**: Als je bij een politicus op kantoor werkte en er een nieuwe wet werd besproken, zouden kiezers het kantoor e-mails kunnen sturen waarin ze voor of tegen die wet zijn. Stel dat je de e-mails moet lezen en in twee stapels moet sorteren: *voor* en *tegen*. Als er veel e-mails waren, zou je misschien overweldigd raken als je ze allemaal moest lezen. Zou het niet fijn zijn als een bot ze allemaal voor je kon lezen, begrijpen en vertellen bij welke stapel elke e-mail hoort? 
> 
> Een manier om dat te bereiken is machine learning te gebruiken. Je zou het model trainen met een deel van de *tegen* e-mails en een deel van de *voor* e-mails. Het model zou uitdrukkingen en woorden in verband brengen met de tegen- en voor-kant, *maar het zou de inhoud niet begrijpen*, alleen dat bepaalde woorden en patronen vaker voorkomen in een *tegen* of een *voor* e-mail. Je zou het kunnen testen met e-mails die je niet hebt gebruikt om het model te trainen en nagaan of het tot dezelfde conclusie komt als jij. Als je vervolgens tevreden bent met de nauwkeurigheid van het model, kun je toekomstige e-mails verwerken zonder ze allemaal te hoeven lezen.

✅ Klinkt dit proces als processen die je in eerdere lessen hebt gebruikt?

## Oefening - zinnen met sentiment

Sentiment wordt gemeten met een *polariteit* van -1 tot 1; -1 staat voor het meest negatieve sentiment en 1 voor het meest positieve. Sentiment wordt ook gemeten met een score van 0 tot 1 voor objectiviteit (0) en subjectiviteit (1).

Bekijk opnieuw Jane Austens *Pride and Prejudice*. De tekst is hier beschikbaar op [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Het onderstaande voorbeeld toont een kort programma dat het sentiment van de eerste en laatste zinnen van het boek analyseert en de polariteit en subjectiviteit van het sentiment weergeeft/en de objectiviteitsscore.

Deze oefening wordt lokaal uitgevoerd met TextBlob, dat is opgenomen in de [vereisten voor de cursus](../../../../requirements.txt). Als je alleen deze oefening doet, installeer het dan met `python -m pip install textblob` in je actieve omgeving. Je hebt de download van het boek niet nodig, en ook niet `deep-translator` om een score aan deze twee zinnen toe te kennen.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Lees de `polarity` en `subjectivity` waarden die naast elke zin worden afgedrukt. Welke zin beoordeelt TextBlob als positiever? Vergelijk die keuze met jouw interpretatie van de woorden *geluk* en *warmste dankbaarheid*.

## Uitdaging - sentimentpolariteit controleren

Je moet met behulp van sentimentpolariteit bepalen of *Pride and Prejudice* meer absoluut positieve zinnen dan absoluut negatieve zinnen bevat. Voor deze opdracht mag je aannemen dat een polariteitsscore van respectievelijk 1 of -1 absoluut positief of negatief is.

**Stappen:**

1. Kies **Platte tekst UTF-8** op de [boekpagina van Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Sla het bestand op als `pride.txt` naast het notebook dat je gaat uitvoeren. Verwijder de metadata aan het begin en einde, zodat alleen de boektekst overblijft. Voor deze oefening met het volledige boek heeft TextBlob ook de Engelse zinssegmentatie van NLTK nodig: voer `python -m nltk.downloader punkt_tab` eenmalig uit in je actieve omgeving.
2. Open het bestand in Python en haal de inhoud eruit als een tekenreeks
3. Maak een TextBlob aan met de boektekst
4. Analyseer elke zin in het boek in een lus
   1. Als de polariteit 1 of -1 is, sla de zin dan op in een array of lijst met positieve of negatieve berichten
5. Druk aan het einde alle positieve en negatieve zinnen af (afzonderlijk) samen met het aantal van elk.

Hier is een voorbeeld [oplossing](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Kenniscontrole

1. Het sentiment is gebaseerd op de woorden in de zin, maar begrijpt de code de woorden *echt* ?
2. Denk je dat de sentimentpolariteit nauwkeurig is, of, met andere woorden, ben je het *eens* met de scores?
   1. Ben je het in het bijzonder eens of oneens met de absoluut **positieve** polariteit van de volgende zinnen?
      * “Wat een voortreffelijke vader heb je, meisjes!”, zei ze toen de deur gesloten was.
      * “Uw onderzoek naar Mr. Darcy is afgerond, neem ik aan,” zei Miss Bingley. “En wat is de uitkomst, mag ik vragen?” “Ik ben er volkomen van overtuigd dat Mr. Darcy geen enkel gebrek heeft.
      * Wat komen dit soort dingen toch wonderbaarlijk vaak voor!
      * Ik heb de grootste afkeer van dat soort dingen ter wereld.
      * Charlotte is, durf ik te zeggen, een uitstekende manager.
      * “Dit is werkelijk verrukkelijk!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. De volgende 3 zinnen kregen een absoluut positief sentiment, maar bij nadere lezing zijn het geen positieve zinnen. Waarom dacht de sentimentanalyse dat het positieve zinnen waren?
      * Gelukkig zal ik zijn wanneer zijn verblijf in Netherfield voorbij is!” “Ik wou dat ik iets kon zeggen om je te troosten,” antwoordde Elizabeth; “maar dat is geheel buiten mijn macht.
      * Als ik je maar gelukkig kon zien!
      * Ons verdriet, lieve Lizzy, is zeer groot.
   3. Ben je het eens of oneens met de absolute **negatieve** polariteit van de volgende zinnen?
      - Iedereen walgt van zijn trots.
      - “Ik zou graag willen weten hoe hij zich tegenover vreemden gedraagt.” “Dan zul je het horen, maar bereid je voor op iets heel vreselijks.
      - De stilte was verschrikkelijk voor Elizabeth.
      - Het zou vreselijk zijn!

✅ Elke liefhebber van Jane Austen zal begrijpen dat ze haar boeken vaak gebruikt om de belachelijkere aspecten van de Engelse samenleving tijdens de regentschapsperiode te bekritiseren. Elizabeth Bennett, de hoofdpersoon in *Trots en vooroordeel*, is een scherpzinnige waarnemer van de samenleving (net als de auteur) en haar taal is vaak rijk aan nuances. Zelfs meneer Darcy (de romantische geliefde in het verhaal) merkt Elizabeths speelse en plagerige taalgebruik op: "Ik heb lang genoeg het genoegen gehad je te kennen om te weten dat je er veel plezier aan beleeft af en toe meningen te verkondigen die in werkelijkheid niet de jouwe zijn."

---

## 🚀Uitdaging

Kun je Marvin nog beter maken door andere kenmerken uit de gebruikersinvoer te halen?

## [Quiz na het college](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Herhaling en zelfstudie

Er zijn veel manieren om sentiment in tekst te schatten. Bedenk zakelijke toepassingen die deze techniek zouden kunnen gebruiken en hoe die verkeerd zouden kunnen uitpakken. Bekijk de *Trots en vooroordeel* voorbeelden hierboven opnieuw: welke context of nuance mist een score op basis van woorden?

## Opdracht 

[Dichterlijke vrijheid](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->