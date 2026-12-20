# Bygg en regresjonsmodell med Scikit-learn: klargjør og visualiser data

![Infografikk om datavisualisering](../../../../translated_images/no/data-visualization.54e56dded7c1a804.webp)

Infografikk av [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Denne leksjonen er tilgjengelig i R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Introduksjon

Nå som du har verktøyene du trenger for å begynne å bygge maskinlæringsmodeller med Scikit-learn, er du klar til å stille spørsmål om dataene dine. Når du arbeider med data og bruker ML-løsninger, er det svært viktig å forstå hvordan du stiller de riktige spørsmålene, slik at du får ut potensialet i datasettet ditt.

I denne leksjonen lærer du:

- Hvordan du klargjør dataene dine for modellbygging.
- Hvordan du bruker Matplotlib til datavisualisering.
- Hvordan du bruker Seaborn til mer uttrykksfull datavisualisering.

## Still de riktige spørsmålene om dataene dine

Spørsmålet du vil ha svar på, avgjør hvilke typer ML-algoritmer du vil bruke. Kvaliteten på svaret du får, avhenger i stor grad av dataenes beskaffenhet.

Ta en titt på [dataene](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) som er oppgitt for denne leksjonen. Du kan åpne denne .csv-filen i VS Code. En rask gjennomgang viser med én gang at det finnes tomme felt og en blanding av tekst- og numeriske data. Det finnes også en merkelig kolonne som heter «Package», der dataene består av en blanding av «sacks», «bins» og andre verdier. Dataene er faktisk litt av et rot.

[![ML for nybegynnere – Slik analyserer og renser du et datasett](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Klikk på bildet ovenfor for å se en kort video om klargjøring av dataene for denne leksjonen.

Det er faktisk ganske uvanlig å få et datasett som er helt klart til bruk for å lage en ML-modell. I denne leksjonen lærer du hvordan du klargjør et rådatasett ved hjelp av standardbiblioteker i Python. Du lærer også ulike teknikker for å visualisere dataene.

## Kasusstudie: «gresskarmarkedet»

I denne mappen finner du en .csv-fil i rot `data` mappen som heter [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) som inneholder 1757 datarader om gresskarmarkedet, sortert etter by. Dette er rådata hentet fra [standardrapportene for spesialavlingsmarkeder](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) som distribueres av USAs landbruksdepartement.

### Klargjøre data

Disse dataene er offentlig tilgjengelige. De kan lastes ned fra USDA-nettstedet i mange separate filer, én for hver by. For å unngå for mange separate filer har vi slått sammen alle bydataene i ett regneark, så vi har allerede _klargjort_ dataene litt. La oss nå se nærmere på dem.

### Gresskardataene – innledende observasjoner

Hva legger du merke til ved disse dataene? Du har allerede sett at det er en blanding av tekst, tall, tomme felt og merkelige verdier som du må finne ut av.

Hvilket spørsmål kan du stille om disse dataene ved hjelp av regresjon? Hva med «Forutsi prisen på et gresskar som selges i en bestemt måned»? Når du ser på dataene igjen, ser du at du må gjøre noen endringer for å lage datastrukturen som oppgaven krever.
## Øvelse – analyser gresskardataene

La oss bruke [Pandas](https://pandas.pydata.org/), (navnet står for `Python Data Analysis`) et verktøy som er svært nyttig for å forme data, for å analysere og klargjøre disse gresskardataene.

### Kontroller først om datoer mangler

Du må først kontrollere om det mangler datoer:

1. Konverter datoene til månedsformat (dette er amerikanske datoer, så formatet er `MM/DD/YYYY`).
2. Hent ut måneden til en ny kolonne.

Åpne filen _notebook.ipynb_ i Visual Studio Code, og importer regnearket til en ny Pandas-dataramme.

1. Bruk `head()` funksjonen for å vise de fem første radene.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Hvilken funksjon ville du brukt for å vise de fem siste radene?

1. Kontroller om det mangler data i den gjeldende datarammen:

    ```python
    pumpkins.isnull().sum()
    ```

    Det mangler data, men det har kanskje ingen betydning for oppgaven.

1. For å gjøre datarammen enklere å arbeide med velger du bare kolonnene du trenger, ved hjelp av `loc` funksjonen som henter ut en gruppe rader fra den opprinnelige datarammen (oppgitt som første parameter) og kolonner (oppgitt som andre parameter). Uttrykket `:` i eksemplet nedenfor betyr «alle rader».

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Deretter finner du gjennomsnittsprisen på gresskar

Tenk over hvordan du kan finne gjennomsnittsprisen på et gresskar i en bestemt måned. Hvilke kolonner ville du valgt til denne oppgaven? Tips: Du trenger tre kolonner.

Løsning: beregn gjennomsnittet av kolonnene `Low Price` og `High Price` for å fylle ut den nye Price-kolonnen, og konverter Date-kolonnen slik at den bare viser måneden. Heldigvis viser kontrollen ovenfor at det ikke mangler datoer eller priser.

1. Legg til følgende kode for å beregne gjennomsnittet:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Skriv gjerne ut data du vil kontrollere ved hjelp av `print(month)`.

2. Kopier nå de konverterte dataene til en ny Pandas-dataramme:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Hvis du skriver ut datarammen, får du se et rent og oversiktlig datasett som du kan bruke til å bygge den nye regresjonsmodellen.

### Men vent! Her er det noe rart

Hvis du ser på `Package` kolonnen, ser du at gresskar selges i mange ulike mengder. Noen selges i mål på «1 1/9 bushel», noen i mål på «1/2 bushel», noen per gresskar, noen per pund og noen i store kasser med varierende bredde.

> Det virker svært vanskelig å veie gresskar på en konsekvent måte

Når vi ser nærmere på originaldataene, er det interessant at alt som har `Unit of Sale` lik «EACH» eller «PER BIN», også har en `Package` type angitt som per tomme, per kasse eller «hver». Det virker svært vanskelig å veie gresskar på en konsekvent måte, så la oss filtrere dem ved bare å velge gresskar med teksten «bushel» i `Package` kolonnen.

1. Legg til et filter øverst i filen, under den første .csv-importen:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Hvis du skriver ut dataene nå, ser du at du bare får omtrent 415 rader med data om gresskar solgt i bushel-mål.

### Men vent! Det er én ting til vi må gjøre

La du merke til at bushel-mengden varierer fra rad til rad? Du må normalisere prisene slik at de viser pris per bushel, så gjør noen beregninger for å standardisere dem.

1. Legg til disse linjene etter kodeblokken som oppretter new_pumpkins datarammen:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Ifølge [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), avhenger vekten av en bushel av typen råvare, siden det er et volummål. «En bushel tomater skal for eksempel veie 56 pund … Blader og grønne vekster tar opp mer plass og veier mindre, så en bushel spinat veier bare 20 pund.» Det er ganske komplisert! La oss droppe omregningen fra bushel til pund og heller oppgi prisen per bushel. Alt dette arbeidet med busheler av gresskar viser imidlertid hvor viktig det er å forstå beskaffenheten til dataene dine!

Nå kan du analysere prisen per enhet basert på bushel-målet. Hvis du skriver ut dataene én gang til, ser du hvordan de er standardisert.

✅ La du merke til at gresskar som selges i halve busheler, er svært dyre? Kan du finne ut hvorfor? Tips: Små gresskar er mye dyrere enn store, sannsynligvis fordi det er så mange flere av dem per bushel, med tanke på den ubrukte plassen i ett stort, hult paigresskar.

## Strategier for visualisering

En del av jobben til en dataforsker er å vise kvaliteten og egenskapene ved dataene de arbeider med. For å gjøre dette lager de ofte interessante visualiseringer, plott, grafer og diagrammer som viser ulike sider ved dataene. På denne måten kan de synliggjøre sammenhenger og mangler som ellers er vanskelige å oppdage.

[![ML for nybegynnere – Slik visualiserer du data med Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Klikk på bildet ovenfor for å se en kort video om visualisering av dataene for denne leksjonen.

Visualiseringer kan også bidra til å avgjøre hvilken maskinlæringsteknikk som passer best for dataene. Et spredningsdiagram der punktene ser ut til å følge en linje, tyder for eksempel på at dataene egner seg godt for lineær regresjon.

Et bibliotek for datavisualisering som fungerer godt i Jupyter-notatbøker, er [Matplotlib](https://matplotlib.org/) (som du også så i forrige leksjon).

> Få mer erfaring med datavisualisering i [disse veiledningene](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Øvelse – eksperimenter med Matplotlib

Prøv å lage noen enkle plott for å vise den nye datarammen du nettopp opprettet. Hva ville et enkelt linjediagram vise?

1. Importer Matplotlib øverst i filen, under Pandas-importen:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Kjør hele notatboken på nytt for å oppdatere den.
1. Legg til en celle nederst i notatboken for å plotte dataene som et boksplott:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Et spredningsdiagram som viser forholdet mellom pris og måned](../../../../translated_images/no/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Gjør det nyttig

For å lage diagrammer som viser nyttige data, må du vanligvis gruppere dataene på en eller annen måte. La oss prøve å lage et plott der y-aksen viser månedene og dataene viser fordelingen.

1. Legg til en celle for å lage et gruppert stolpediagram:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Et stolpediagram som viser forholdet mellom pris og måned](../../../../translated_images/no/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Øvelse – eksperimenter med Seaborn

Matplotlib er kraftig, men det kan kreve mye kode å lage et polert diagram. [Seaborn](https://seaborn.pydata.org/) er et bibliotek bygget _oppå_ Matplotlib, og er laget for statistisk datavisualisering. Det fungerer direkte med Pandas-datarammer, bruker attraktive standardstiler og lar deg lage informative plott med langt mindre kode. Siden Seaborn returnerer Matplotlib-objekter, kan du fortsatt bruke alt du allerede kan om Matplotlib til å finjustere resultatet.

> Hvis du ikke allerede har installert Seaborn, installerer du det med `pip install seaborn`.

1. Importer Seaborn øverst i notatboken, under de andre importene. Det importeres vanligvis som `sns`:

    ```python
    import seaborn as sns
    ```

### Spredningsdiagrammer for å vise sammenhenger

En viktig del av utforskingen av data før du bygger en modell er å lete etter _sammenhenger_ mellom variabler. Et [spredningsdiagram](https://en.wikipedia.org/wiki/Scatter_plot) er et av de beste verktøyene for dette: Hvis punktene ser ut til å følge en linje, kan de to variablene være korrelert, noe som tyder på at en lineær regresjonsmodell kan fungere.

1. Lag spredningsdiagrammet for pris og måned på nytt, denne gangen med Seaborns [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (relasjonsplott), som fungerer direkte med kolonnene i datarammen din:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Et Seaborn-spredningsdiagram som viser forholdet mellom pris og måned](../../../../translated_images/no/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Du kan bytte til et linjediagram ved å sende inn `kind="line"`. Seaborn tegner til og med et skyggelagt bånd som viser konfidensintervallet rundt linjen:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Et Seaborn-linjediagram som viser forholdet mellom pris og måned](../../../../translated_images/no/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Stolpediagrammer for å vise fordelinger

Tidligere grupperte du dataene manuelt for å lage et stolpediagram med Matplotlib. Seaborns [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategoriplott) kan gruppere og aggregere dataene for deg. Som standard `kind="bar"` viser gjennomsnittet for hver kategori sammen med en svart linje som angir konfidensintervallet.

1. Lag et stolpediagram over gjennomsnittsprisen per måned:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Et Seaborn-stolpediagram som viser prisfordelingen per måned](../../../../translated_images/no/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Varmekart for å vise korrelasjoner

Punktdiagrammer sammenligner to variabler om gangen. Når du har flere numeriske kolonner, lar et [varmekart](https://en.wikipedia.org/wiki/Heat_map) deg se styrken på forholdet mellom _hvert_ kolonnepar samtidig. Dette er en vanlig måte å finne ut hvilke egenskaper som er mest korrelerte før du velger hva du skal gi som input til en modell (og samme type diagram brukes senere til å vise forvekslingsmatriser i klassifisering).

1. Bygg en korrelasjonsmatrise med Pandas, og tegn den deretter med Seaborns [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Alternativet `annot=True` skriver ut korrelasjonsverdiene i hver celle:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Et Seaborn-varmekart som viser korrelasjoner mellom de numeriske kolonnene](../../../../translated_images/no/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib eller Seaborn?

Begge bibliotekene er verdt å kjenne til:

- **Matplotlib** gir deg detaljert kontroll over hvert element i et diagram og er grunnlaget som nesten alle andre Python-biblioteker for plotting bygger på.
- **Seaborn** tilbyr funksjoner på høyere nivå og attraktive standardinnstillinger for statistiske diagrammer, fungerer direkte med datarammer og er ofte raskere for utforskende dataanalyse.

En vanlig arbeidsflyt er å bruke Seaborn for å utforske dataene raskt, og deretter gå over til Matplotlib når du trenger å tilpasse detaljene.

---

## 🚀Utfordring

Utforsk de ulike typene visualisering som Matplotlib og Seaborn tilbyr. Hvilke typer passer best for regresjonsproblemer?

## [Quiz etter forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Gjennomgang og selvstudium

Ta en titt på de mange måtene å visualisere data på. Lag en liste over de ulike bibliotekene som finnes, og noter hvilke som passer best for bestemte typer oppgaver, for eksempel 2D- kontra 3D-visualiseringer. Hva finner du ut?

## Oppgave

[Utforsking av visualisering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->