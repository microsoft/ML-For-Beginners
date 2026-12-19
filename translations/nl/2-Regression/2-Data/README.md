# Een regressiemodel bouwen met Scikit-learn: gegevens voorbereiden en visualiseren

![Infographic over gegevensvisualisatie](../../../../translated_images/nl/data-visualization.54e56dded7c1a804.webp)

Infographic door [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Deze les is beschikbaar in R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Inleiding

Nu je de benodigde tools hebt om aan de slag te gaan met het bouwen van machinelearningmodellen met Scikit-learn, kun je vragen gaan stellen over je gegevens. Wanneer je met gegevens werkt en ML-oplossingen toepast, is het heel belangrijk dat je weet hoe je de juiste vraag stelt om het potentieel van je dataset optimaal te benutten.

In deze les leer je:

- Hoe je je gegevens voorbereidt voor het bouwen van modellen.
- Hoe je Matplotlib gebruikt voor gegevensvisualisatie.
- Hoe je Seaborn gebruikt voor expressievere gegevensvisualisatie.

## De juiste vraag stellen over je gegevens

De vraag waarop je een antwoord zoekt, bepaalt welk type ML-algoritmen je gebruikt. De kwaliteit van het antwoord dat je krijgt, hangt sterk af van de aard van je gegevens.

Bekijk de [gegevens](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) die voor deze les zijn verstrekt. Je kunt dit .csv-bestand openen in VS Code. Een snelle blik laat meteen zien dat er lege velden zijn en dat er zowel tekenreeksen als numerieke gegevens voorkomen. Er is ook een vreemde kolom met de naam 'Package', waarin een mix van waarden zoals 'sacks', 'bins' en andere voorkomt. De gegevens zijn eigenlijk nogal een rommeltje.

[![ML voor beginners - Een dataset analyseren en opschonen](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Klik op de afbeelding hierboven voor een korte video waarin de voorbereiding van de gegevens voor deze les wordt behandeld.

Het komt namelijk niet vaak voor dat je een dataset krijgt die helemaal klaar is om direct een ML-model mee te maken. In deze les leer je hoe je een onbewerkte dataset voorbereidt met behulp van standaardbibliotheken van Python. Je leert ook verschillende technieken om de gegevens te visualiseren.

## Casestudy: 'de pompoenmarkt'

In deze map vind je in de hoofdmap een .csv-bestand `data` met de naam [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) met 1757 regels gegevens over de pompoenmarkt, ingedeeld per stad. Dit zijn onbewerkte gegevens uit de [Standard Reports van de Specialty Crops Terminal Markets](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) die zijn gepubliceerd door het Amerikaanse ministerie van Landbouw.

### Gegevens voorbereiden

Deze gegevens zijn publiek domein. Je kunt ze van de USDA-website downloaden in afzonderlijke bestanden per stad. Om te voorkomen dat we met te veel losse bestanden werken, hebben we de gegevens van alle steden samengevoegd in één spreadsheet. We hebben de gegevens dus al enigszins _voorbereid_ . Laten we de gegevens nu eens nader bekijken.

### De pompoengegevens - eerste conclusies

Wat valt je op aan deze gegevens? Je zag al dat er een mix is van tekenreeksen, getallen, lege velden en vreemde waarden die je moet zien te begrijpen.

Welke vraag kun je met deze gegevens beantwoorden met behulp van een regressietechniek? Wat dacht je van "Voorspel de prijs van een pompoen die in een bepaalde maand wordt verkocht"? Als je de gegevens nog eens bekijkt, zie je dat je een aantal wijzigingen moet aanbrengen om de gegevensstructuur te maken die voor deze taak nodig is.
## Oefening - de pompoengegevens analyseren

Laten we [Pandas](https://pandas.pydata.org/), (de naam staat voor `Python Data Analysis`) gebruiken, een heel handig hulpmiddel om gegevens vorm te geven en deze pompoengegevens te analyseren en voor te bereiden.

### Controleer eerst op ontbrekende datums

Je moet eerst stappen ondernemen om te controleren op ontbrekende datums:

1. Zet de datums om naar een maandnotatie (dit zijn Amerikaanse datums, dus de notatie is `MM/DD/YYYY`).
2. Haal de maand op en zet deze in een nieuwe kolom.

Open het bestand _notebook.ipynb_ in Visual Studio Code en importeer de spreadsheet in een nieuwe Pandas-dataframe.

1. Gebruik de `head()` functie om de eerste vijf rijen weer te geven.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Welke functie zou je gebruiken om de laatste vijf rijen weer te geven?

1. Controleer of er ontbrekende gegevens zijn in de huidige dataframe:

    ```python
    pumpkins.isnull().sum()
    ```

    Er ontbreken gegevens, maar misschien maakt dat voor deze taak niet uit.

1. Om eenvoudiger met je dataframe te kunnen werken, selecteer je alleen de kolommen die je nodig hebt met de `loc` functie, die een groep rijen uit de oorspronkelijke dataframe haalt (die als eerste parameter wordt doorgegeven) en kolommen (die als tweede parameter worden doorgegeven). De expressie `:` betekent in het onderstaande voorbeeld "alle rijen".

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Bepaal vervolgens de gemiddelde prijs van pompoenen

Bedenk hoe je de gemiddelde prijs van een pompoen in een bepaalde maand kunt bepalen. Welke kolommen zou je hiervoor kiezen? Hint: je hebt drie kolommen nodig.

Oplossing: neem het gemiddelde van de kolommen `Low Price` en `High Price` om de nieuwe kolom Price te vullen en zet de kolom Date om zodat alleen de maand wordt weergegeven. Gelukkig ontbreken er volgens de bovenstaande controle geen datums of prijzen.

1. Voeg de volgende code toe om het gemiddelde te berekenen:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Je kunt gerust gegevens afdrukken om ze te controleren met `print(month)`.

2. Kopieer nu je omgezette gegevens naar een nieuwe Pandas-dataframe:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Als je je dataframe afdrukt, zie je een schone, overzichtelijke dataset waarop je je nieuwe regressiemodel kunt bouwen.

### Maar wacht! Er klopt iets niet

Als je naar de kolom `Package` kijkt, zie je dat pompoenen in allerlei verschillende hoeveelheden worden verkocht. Sommige worden verkocht per maat van '1 1/9 bushel', andere per maat van '1/2 bushel', per pompoen, per pond of in grote dozen met uiteenlopende afmetingen.

> Pompoenen lijken heel moeilijk op een consistente manier te wegen

Als je de oorspronkelijke gegevens nader bekijkt, is het interessant dat alles met `Unit of Sale` de waarde 'EACH' of 'PER BIN' ook het `Package` type per inch, per bak of 'each' heeft. Pompoenen lijken heel moeilijk op een consistente manier te wegen. Daarom filteren we ze door alleen pompoenen te selecteren met de tekenreeks 'bushel' in hun kolom `Package` .

1. Voeg bovenaan het bestand, onder de eerste .csv-import, een filter toe:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Als je de gegevens nu afdrukt, zie je dat je alleen de ongeveer 415 rijen krijgt met gegevens over pompoenen die per bushel worden verkocht.

### Maar wacht! Er is nog één ding dat je moet doen

Is het je opgevallen dat de hoeveelheid per bushel per rij verschilt? Je moet de prijzen normaliseren zodat ze de prijs per bushel weergeven. Doe dus wat berekeningen om ze op een standaardmanier weer te geven.

1. Voeg deze regels toe na het codeblok waarin de new_pumpkins dataframe wordt gemaakt:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Volgens [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308)hangt het gewicht van een bushel af van het soort product, omdat het een volumemaat is. "Een bushel tomaten hoort bijvoorbeeld 56 pond te wegen... Bladeren en bladgroenten nemen meer ruimte in beslag en wegen minder, dus een bushel spinazie weegt maar 20 pond." Het is allemaal behoorlijk ingewikkeld! Laten we de omrekening van bushel naar pond achterwege laten en in plaats daarvan de prijs per bushel berekenen. Dit onderzoek naar bushels pompoenen laat echter zien hoe belangrijk het is om de aard van je gegevens te begrijpen!

Nu kun je de prijs per eenheid analyseren op basis van de bushelmaat. Als je de gegevens nog een keer afdrukt, zie je dat ze zijn gestandaardiseerd.

✅ Is het je opgevallen dat pompoenen die per halve bushel worden verkocht erg duur zijn? Kun je bedenken waarom? Hint: kleine pompoenen zijn veel duurder dan grote, waarschijnlijk omdat er veel meer in een bushel passen, gezien de loze ruimte in één grote, holle pompoen voor taart.

## Visualisatiestrategieën

Een deel van de rol van een datawetenschapper is om de kwaliteit en aard aan te tonen van de gegevens waarmee die werkt. Hiervoor maakt die vaak interessante visualisaties, zoals grafieken en diagrammen, die verschillende aspecten van de gegevens laten zien. Zo kunnen verbanden en hiaten visueel worden weergegeven die anders moeilijk te ontdekken zijn.

[![ML voor beginners - Gegevens visualiseren met Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Klik op de afbeelding hierboven voor een korte video waarin wordt uitgelegd hoe je de gegevens voor deze les visualiseert.

Visualisaties kunnen ook helpen bij het bepalen van de machinelearningtechniek die het meest geschikt is voor de gegevens. Een spreidingsdiagram waarvan de punten ongeveer een lijn volgen, geeft bijvoorbeeld aan dat de gegevens geschikt zijn voor een lineaire regressie.

Een bibliotheek voor gegevensvisualisatie die goed werkt in Jupyter-notebooks is [Matplotlib](https://matplotlib.org/) (die je ook in de vorige les hebt gezien).

> Doe meer ervaring op met gegevensvisualisatie in [deze tutorials](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Oefening - experimenteren met Matplotlib

Probeer enkele eenvoudige grafieken te maken om de nieuwe dataframe weer te geven die je zojuist hebt gemaakt. Wat zou een eenvoudige lijngrafiek laten zien?

1. Importeer Matplotlib bovenaan het bestand, onder de Pandas-import:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Voer het volledige notebook opnieuw uit om het te vernieuwen.
1. Voeg onderaan het notebook een cel toe om de gegevens als een boxplot weer te geven:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Een spreidingsdiagram dat de relatie tussen prijs en maand laat zien](../../../../translated_images/nl/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Maak de grafiek bruikbaar

Om grafieken te maken die bruikbare gegevens laten zien, moet je de gegevens meestal op een of andere manier groeperen. Laten we proberen een grafiek te maken waarin de y-as de maanden weergeeft en de verdeling van de gegevens zichtbaar is.

1. Voeg een cel toe om een gegroepeerd staafdiagram te maken:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Een staafdiagram dat de relatie tussen prijs en maand laat zien](../../../../translated_images/nl/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Oefening - experimenteren met Seaborn

Matplotlib is krachtig, maar er kan veel code nodig zijn om een verzorgde grafiek te maken. [Seaborn](https://seaborn.pydata.org/) is een bibliotheek die is gebouwd _boven op_ Matplotlib en is ontworpen voor statistische gegevensvisualisatie. De bibliotheek werkt rechtstreeks met Pandas-dataframes, past aantrekkelijke standaardstijlen toe en laat je met veel minder code informatieve grafieken maken. Omdat Seaborn Matplotlib-objecten retourneert, kun je nog steeds alles wat je al over Matplotlib weet gebruiken om het resultaat verder aan te passen.

> Als Seaborn nog niet is geïnstalleerd, installeer het dan met `pip install seaborn`.

1. Importeer Seaborn bovenaan het notebook, onder de andere imports. Volgens de conventie wordt het geïmporteerd als `sns`:

    ```python
    import seaborn as sns
    ```

### Spreidingsdiagrammen om verbanden te tonen

Een belangrijk onderdeel van het verkennen van gegevens voordat je een model bouwt, is zoeken naar _verbanden_ tussen variabelen. Een [spreidingsdiagram](https://en.wikipedia.org/wiki/Scatter_plot) is hiervoor een van de beste hulpmiddelen: als de punten een lijn lijken te volgen, kunnen de twee variabelen gecorreleerd zijn. Dat is een goed teken dat een lineair regressiemodel zou kunnen werken.

1. Maak het spreidingsdiagram van prijs tegenover maand van eerder opnieuw, maar gebruik dit keer Seaborns [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (relatieplot), die rechtstreeks met de kolommen van je dataframe werkt:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Een Seaborn-spreidingsdiagram dat de relatie tussen prijs en maand laat zien](../../../../translated_images/nl/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Je kunt overschakelen naar een lijngrafiek door `kind="line"`door te geven. Seaborn tekent zelfs een gearceerde band die het betrouwbaarheidsinterval rond de lijn weergeeft:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Een Seaborn-lijngrafiek die de relatie tussen prijs en maand laat zien](../../../../translated_images/nl/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Staafdiagrammen om verdelingen weer te geven

Eerder heb je de gegevens handmatig gegroepeerd om met Matplotlib een staafdiagram te maken. De catplot van Seaborn [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (categorische grafiek) kan het groeperen en aggregeren voor je doen. Standaard `kind="bar"` toont deze het gemiddelde van elke categorie, samen met een zwarte lijn die het betrouwbaarheidsinterval aangeeft.

1. Maak een staafdiagram van de gemiddelde prijs per maand:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Een staafdiagram van Seaborn dat de prijsverdeling per maand weergeeft](../../../../translated_images/nl/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Heatmaps om correlaties weer te geven

Spreidingsdiagrammen vergelijken telkens twee variabelen. Als je meerdere numerieke kolommen hebt, kun je met een [heatmap](https://en.wikipedia.org/wiki/Heat_map) de sterkte van de relatie tussen _elk_ paar kolommen tegelijk bekijken. Dit is een gebruikelijke manier om te zien welke kenmerken het sterkst correleren voordat je kiest welke je aan een model wilt aanbieden (en later wordt hetzelfde type diagram gebruikt om verwarringsmatrices bij classificatie weer te geven).

1. Bouw met Pandas een correlatiematrix en teken deze vervolgens met Seaborns [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). De `annot=True` optie toont de correlatiewaarden in elke cel:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Een heatmap van Seaborn met correlaties tussen de numerieke kolommen](../../../../translated_images/nl/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib of Seaborn?

Het is de moeite waard om beide bibliotheken te kennen:

- **Matplotlib** biedt je nauwkeurige controle over elk onderdeel van een diagram en vormt de basis waarop vrijwel elke andere Python-visualisatiebibliotheek is gebouwd.
- **Seaborn** biedt functies op een hoger niveau en aantrekkelijke standaardinstellingen voor statistische diagrammen, werkt rechtstreeks met dataframes en is vaak sneller voor verkennende data-analyse.

Een gebruikelijke werkwijze is om Seaborn te gebruiken om je gegevens snel te verkennen en vervolgens over te stappen op Matplotlib wanneer je de details wilt aanpassen.

---

## 🚀Uitdaging

Verken de verschillende soorten visualisaties die Matplotlib en Seaborn bieden. Welke soorten zijn het meest geschikt voor regressieproblemen?

## [Quiz na het college](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Herhaling en zelfstudie

Bekijk de vele manieren om gegevens te visualiseren. Maak een lijst van de verschillende beschikbare bibliotheken en noteer welke het geschiktst zijn voor bepaalde soorten taken, bijvoorbeeld 2D- versus 3D-visualisaties. Wat ontdek je?

## Opdracht

[Visualisatie verkennen](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->