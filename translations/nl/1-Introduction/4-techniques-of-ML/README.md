# Technieken van machine learning

Het proces van het bouwen, gebruiken en onderhouden van machinelearningmodellen en de gegevens die ze gebruiken, verschilt sterk van veel andere ontwikkelprocessen. In deze les maken we dit proces inzichtelijk en schetsen we de belangrijkste technieken die je moet kennen. Je gaat:

- De processen achter machine learning op hoofdlijnen begrijpen.
- Basisconcepten verkennen, zoals 'modellen', 'voorspellingen' en 'trainingsgegevens'.

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![ML voor beginners - Technieken van machine learning](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Klik op de afbeelding hierboven voor een korte video over deze les.

## Inleiding

Op hoofdlijnen bestaat het proces van het ontwikkelen van (ML-) processen uit een aantal stappen:

1. **Bepaal de vraag**. De meeste ML-processen beginnen met een vraag die niet kan worden beantwoord met een eenvoudig programma met voorwaarden of een op regels gebaseerde engine. Bij deze vragen gaat het vaak om voorspellingen op basis van een verzameling gegevens.
2. **Verzamel en bereid gegevens voor**. Om je vraag te kunnen beantwoorden, heb je gegevens nodig. De kwaliteit en soms ook de hoeveelheid van je gegevens bepalen hoe goed je je oorspronkelijke vraag kunt beantwoorden. Gegevens visualiseren is een belangrijk onderdeel van deze fase. Ook worden de gegevens in deze fase opgesplitst in een trainingsgroep en een testgroep om een model te bouwen.
3. **Kies een trainingsmethode**. Afhankelijk van je vraag en de aard van je gegevens moet je kiezen hoe je een model wilt trainen, zodat het je gegevens zo goed mogelijk weerspiegelt en er nauwkeurige voorspellingen mee kan doen. Dit onderdeel van je ML-proces vereist specifieke expertise en vaak behoorlijk wat experimenteren.
4. **Train het model**. Met je trainingsgegevens gebruik je verschillende algoritmen om een model te trainen dat patronen in de gegevens herkent. Het model kan interne gewichten gebruiken die kunnen worden aangepast om bepaalde delen van de gegevens zwaarder te laten wegen dan andere, zodat er een beter model ontstaat.
5. **Evalueer het model**. Je gebruikt gegevens die het model nog niet eerder heeft gezien (je testgegevens) uit de verzamelde gegevens om te zien hoe het model presteert.
6. **Parameters afstellen**. Op basis van de prestaties van je model kun je het proces opnieuw doorlopen met andere parameters, oftewel variabelen die het gedrag bepalen van de algoritmen waarmee het model wordt getraind.
7. **Voorspel**. Gebruik nieuwe invoer om de nauwkeurigheid van je model te testen.

## Welke vraag stel je?

Computers zijn bijzonder goed in het ontdekken van verborgen patronen in gegevens. Dit is erg nuttig voor onderzoekers met vragen over een bepaald domein die niet eenvoudig kunnen worden beantwoord door een engine met regels en voorwaarden te maken. Bij een actuariële taak zou een datawetenschapper bijvoorbeeld zelf regels kunnen opstellen over de sterfte onder rokers versus niet-rokers.

Wanneer er echter veel andere variabelen in het spel zijn, kan een ML-model efficiënter blijken om toekomstige sterftecijfers te voorspellen op basis van eerdere gezondheidsgeschiedenis. Een vrolijker voorbeeld is het voorspellen van het weer voor de maand april op een bepaalde locatie, op basis van gegevens over onder meer breedtegraad, lengtegraad, klimaatverandering, de nabijheid van de oceaan en patronen van de straalstroom.

✅ Deze [presentatie](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) over weermodellen biedt een historisch perspectief op het gebruik van ML voor weersanalyses.  

## Voorbereidende taken

Voordat je begint met het bouwen van je model, moet je verschillende taken uitvoeren. Om je vraag te toetsen en een hypothese op te stellen op basis van de voorspellingen van een model, moet je verschillende elementen vaststellen en configureren.

### Gegevens

Om je vraag met enige zekerheid te kunnen beantwoorden, heb je voldoende gegevens van het juiste type nodig. Op dit punt moet je twee dingen doen:

- **Gegevens verzamelen**. Houd rekening met de vorige les over eerlijkheid bij gegevensanalyse en verzamel je gegevens zorgvuldig. Let op de bronnen van deze gegevens, eventuele inherente vertekeningen en leg de herkomst ervan vast.
- **Gegevens voorbereiden**. Er zijn verschillende stappen bij het voorbereiden van gegevens. Mogelijk moet je gegevens samenvoegen en normaliseren als ze uit uiteenlopende bronnen komen. Je kunt de kwaliteit en hoeveelheid van de gegevens verbeteren met verschillende methoden, zoals het omzetten van tekenreeksen naar getallen (zoals we doen bij [Clustering](../../5-Clustering/1-Visualize/README.md)). Je kunt ook nieuwe gegevens genereren op basis van de oorspronkelijke gegevens, (zoals we doen bij [Classificatie](../../4-Classification/1-Introduction/README.md)). Je kunt de gegevens opschonen en bewerken (zoals we doen voorafgaand aan de [webapp](../../3-Web-App/README.md) les). Afhankelijk van je trainingstechnieken moet je de gegevens mogelijk ook willekeurig maken en door elkaar schudden.

✅ Neem na het verzamelen en verwerken van je gegevens even de tijd om te bekijken of de structuur ervan geschikt is om je beoogde vraag te beantwoorden. Het kan zijn dat de gegevens niet goed bruikbaar zijn voor de taak die je voor ogen hebt, zoals we ontdekken in onze lessen over [Clustering](../../5-Clustering/1-Visualize/README.md) .!

### Kenmerken en doelvariabele

Een [kenmerk](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) is een meetbare eigenschap van je gegevens. In veel datasets wordt dit weergegeven als een kolomkop, zoals 'datum', 'grootte' of 'kleur'. Je kenmerkvariabele, meestal weergegeven als `X` in code, is de invoervariabele die wordt gebruikt om een model te trainen.

Een doelvariabele is datgene wat je probeert te voorspellen. De doelvariabele, meestal weergegeven als `y` in code, is het antwoord op de vraag die je aan je gegevens probeert te stellen: welke **kleur** pompoenen zijn in december het goedkoopst? Welke buurten in San Francisco hebben de beste vastgoed- **prijzen**? De doelvariabele wordt soms ook een labelattribuut genoemd.

### Je kenmerkvariabele selecteren

🎓 **Kenmerkselectie en kenmerkextractie** Hoe weet je welke variabele je moet kiezen wanneer je een model bouwt? Waarschijnlijk doorloop je een proces van kenmerkselectie of kenmerkextractie om de juiste variabelen te kiezen voor het best presterende model. Het is echter niet hetzelfde: "Bij kenmerkextractie worden nieuwe kenmerken gemaakt op basis van functies van de oorspronkelijke kenmerken, terwijl kenmerkselectie een deelverzameling van de kenmerken oplevert." ([bron](https://wikipedia.org/wiki/Feature_selection))

### Visualiseer je gegevens

Een belangrijk onderdeel van de gereedschapskist van een datawetenschapper is de mogelijkheid om gegevens te visualiseren met verschillende uitstekende bibliotheken, zoals Seaborn of MatPlotLib. Door je gegevens visueel weer te geven, kun je verborgen correlaties ontdekken die je kunt benutten. Visualisaties kunnen je ook helpen vertekeningen of een onevenwichtige dataset te ontdekken (zoals we ontdekken bij [Classificatie](../../4-Classification/2-Classifiers-1/README.md)).

### Splits je dataset

Voordat je gaat trainen, moet je je dataset opsplitsen in twee of meer delen van verschillende omvang, die de gegevens nog steeds goed vertegenwoordigen.

- **Training**. Dit deel van de dataset wordt gebruikt om je model te trainen. Deze verzameling vormt het grootste deel van de oorspronkelijke dataset.
- **Testen**. Een testdataset is een onafhankelijke groep gegevens, vaak verzameld uit de oorspronkelijke gegevens, die je gebruikt om de prestaties van het gebouwde model te controleren.
- **Valideren**. Een validatieset is een kleinere, onafhankelijke groep voorbeelden die je gebruikt om de hyperparameters of architectuur van het model af te stellen en het model te verbeteren. Afhankelijk van de omvang van je gegevens en de vraag die je stelt, hoef je deze derde set mogelijk niet samen te stellen (zoals we opmerken bij [Tijdreeksvoorspellingen](../../7-TimeSeries/1-Introduction/README.md)).

## Een model bouwen

Met je trainingsgegevens is het doel om een model, oftewel een statistische representatie van je gegevens, te bouwen met behulp van verschillende algoritmen om het te **trainen** . Door een model te trainen, stel je het bloot aan gegevens en kan het aannames doen over waargenomen patronen die het ontdekt, controleert en accepteert of verwerpt.

### Kies een trainingsmethode

Afhankelijk van je vraag en de aard van je gegevens kies je een methode om het model te trainen. Door de [documentatie van Scikit-learn](https://scikit-learn.org/stable/user_guide.html) te doorlopen — die we in deze cursus gebruiken — kun je veel manieren verkennen om een model te trainen. Afhankelijk van je ervaring moet je misschien verschillende methoden uitproberen om het beste model te bouwen. Waarschijnlijk doorloop je een proces waarbij datawetenschappers de prestaties van een model beoordelen door het gegevens te geven die het nog niet heeft gezien, de nauwkeurigheid en vertekening te controleren en te zoeken naar andere problemen die de kwaliteit verminderen. Vervolgens kiezen ze de meest geschikte trainingsmethode voor de taak.

### Een model trainen

Met je trainingsgegevens ben je klaar om het model ermee te 'fitten'. Je zult zien dat je in veel ML-bibliotheken de code 'model.fit' tegenkomt. Op dat moment geef je je kenmerkvariabele door als een array met waarden (meestal 'X') en een doelvariabele (meestal 'y').

### Het model evalueren

Zodra het trainingsproces is voltooid (kan het trainen van een groot model vele iteraties of 'epochs' vergen), kun je de kwaliteit van het model evalueren door testgegevens te gebruiken om de prestaties ervan te beoordelen. Deze gegevens zijn een deelverzameling van de oorspronkelijke gegevens die het model nog niet eerder heeft geanalyseerd. Je kunt een tabel met statistieken over de kwaliteit van je model afdrukken.

🎓 **Model fitten**

In de context van machine learning verwijst het fitten van een model naar de nauwkeurigheid van de onderliggende functie van het model wanneer deze gegevens probeert te analyseren die het nog niet kent.

🎓 **Underfitting** en **overfitting** zijn veelvoorkomende problemen die de kwaliteit van het model verminderen. Het model sluit dan niet goed genoeg of juist te goed aan op de gegevens. Daardoor zijn de voorspellingen van het model óf te nauw óf te los afgestemd op de trainingsgegevens. Een overfit model voorspelt de trainingsgegevens te goed, omdat het de details en ruis in de gegevens te goed heeft geleerd. Een underfit model is niet nauwkeurig, omdat het noch de trainingsgegevens noch gegevens die het nog niet eerder heeft 'gezien' goed kan analyseren.

![overfit model](../../../../translated_images/nl/overfitting.1c132d92bfd93cb6.webp)
> Infographic van [Jen Looper](https://twitter.com/jenlooper)

## Parameters afstellen

Bekijk na de eerste training de kwaliteit van het model en overweeg die te verbeteren door de 'hyperparameters' aan te passen. Lees meer over dit proces [in de documentatie](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Voorspellen

Op dit moment kun je geheel nieuwe gegevens gebruiken om de nauwkeurigheid van je model te testen. In een 'toegepaste' ML-omgeving, waarin je webtoepassingen bouwt die het model in productie gebruiken, kan dit proces bestaan uit het verzamelen van gebruikersinvoer (bijvoorbeeld een druk op een knop) om een variabele in te stellen en naar het model te sturen voor inferentie of evaluatie.

In deze lessen ontdek je hoe je deze stappen gebruikt om gegevens voor te bereiden, modellen te bouwen, te testen en te evalueren, en voorspellingen te doen — alle vaardigheden van een datawetenschapper en meer, terwijl je verder komt op je weg naar een 'fullstack'-ML-engineer.

---

## 🚀Uitdaging

Teken een stroomdiagram met de stappen die een ML-beoefenaar doorloopt. Waar bevind je je nu in het proces? Waar verwacht je moeilijkheden tegen te komen? Wat lijkt je gemakkelijk?

## [Quiz na de les](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Herhaling en zelfstudie

Zoek online naar interviews met datawetenschappers die over hun dagelijkse werk vertellen. Hier is [er een](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Opdracht

[Interview een datawetenschapper](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->