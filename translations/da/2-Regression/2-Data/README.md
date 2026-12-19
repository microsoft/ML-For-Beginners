# Byg en regressionsmodel med Scikit-learn: klargør og visualisér data

![Infografik om datavisualisering](../../../../translated_images/da/data-visualization.54e56dded7c1a804.webp)

Infografik af [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Denne lektion er tilgængelig i R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Introduktion

Nu hvor du har de værktøjer, du skal bruge for at komme i gang med at bygge maskinlæringsmodeller med Scikit-learn, er du klar til at stille spørgsmål til dine data. Når du arbejder med data og anvender ML-løsninger, er det meget vigtigt at forstå, hvordan du stiller det rigtige spørgsmål, så du får det fulde potentiale ud af dit datasæt.

I denne lektion lærer du:

- Hvordan du klargør dine data til modelbygning.
- Hvordan du bruger Matplotlib til datavisualisering.
- Hvordan du bruger Seaborn til mere udtryksfuld datavisualisering.

## Stil de rigtige spørgsmål til dine data

Det spørgsmål, du ønsker svar på, afgør, hvilke typer ML-algoritmer du skal bruge. Og kvaliteten af det svar, du får, afhænger i høj grad af dine datas egenskaber.

Tag et kig på [dataene](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) der er stillet til rådighed til denne lektion. Du kan åbne denne .csv-fil i VS Code. Et hurtigt kig viser straks, at der er tomme felter og en blanding af tekst- og taldata. Der er også en mærkelig kolonne kaldet 'Package', hvor dataene er en blanding af 'sacks', 'bins' og andre værdier. Dataene er faktisk lidt af et rod.

[![ML for begyndere – Sådan analyserer og renser du et datasæt](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Klik på billedet ovenfor for at se en kort video, hvor dataene til denne lektion klargøres.

Det er faktisk ikke særlig almindeligt at få udleveret et datasæt, der er helt klar til brug direkte til at oprette en ML-model. I denne lektion lærer du, hvordan du klargør et råt datasæt ved hjælp af standardbiblioteker i Python. Du lærer også forskellige teknikker til at visualisere dataene.

## Casestudie: 'græskarmarkedet'

I denne mappe finder du en .csv-fil i rod `data` mappen, der hedder [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) som indeholder 1757 linjer data om markedet for græskar, opdelt efter by. Det er rå data hentet fra [Specialty Crops Terminal Markets Standard Reports](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) udgivet af det amerikanske landbrugsministerium.

### Klargøring af data

Disse data er offentligt tilgængelige. De kan downloades fra USDA's websted i mange separate filer, én for hver by. For at undgå for mange separate filer har vi samlet dataene for alle byer i ét regneark, så vi har allerede _klargjort_ dataene en smule. Lad os nu se nærmere på dataene.

### Græskardataene – indledende konklusioner

Hvad lægger du mærke til ved disse data? Du har allerede set, at der er en blanding af tekst, tal, tomme felter og mærkelige værdier, som du skal finde mening i.

Hvilket spørgsmål kan du stille til disse data ved hjælp af en regressionsteknik? Hvad med "Forudsig prisen på et græskar, der sælges i en bestemt måned"? Når man ser på dataene igen, er der nogle ændringer, du skal foretage for at oprette den datastruktur, opgaven kræver.
## Øvelse – analysér græskardataene

Lad os bruge [Pandas](https://pandas.pydata.org/), (navnet står for `Python Data Analysis`) et værktøj, der er meget nyttigt til at strukturere data, så vi kan analysere og klargøre disse græskardata.

### Først skal du tjekke for manglende datoer

Først skal du tage nogle skridt for at tjekke, om der mangler datoer:

1. Konvertér datoerne til et månedsformat (datoerne er amerikanske, så formatet er `MM/DD/YYYY`).
2. Udtræk måneden til en ny kolonne.

Åbn filen _notebook.ipynb_ i Visual Studio Code, og importér regnearket til en ny Pandas-dataramme.

1. Brug `head()` funktionen til at se de første fem rækker.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Hvilken funktion ville du bruge til at se de sidste fem rækker?

1. Undersøg, om der mangler data i den aktuelle dataramme:

    ```python
    pumpkins.isnull().sum()
    ```

    Der mangler data, men det har måske ingen betydning for den aktuelle opgave.

1. For at gøre datarammen nemmere at arbejde med skal du kun vælge de kolonner, du har brug for, ved hjælp af `loc` funktionen, der udtrækker en gruppe rækker fra den oprindelige dataramme (angivet som første parameter) og kolonner (angivet som anden parameter). Udtrykket `:` i eksemplet nedenfor betyder "alle rækker".

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### For det andet skal du beregne græskarrets gennemsnitspris

Overvej, hvordan du kan beregne gennemsnitsprisen på et græskar i en bestemt måned. Hvilke kolonner ville du vælge til denne opgave? Tip: Du skal bruge 3 kolonner.

Løsning: beregn gennemsnittet af kolonnerne `Low Price` og `High Price` for at udfylde den nye Price-kolonne, og konvertér Date-kolonnen, så den kun viser måneden. Heldigvis er der ifølge kontrollen ovenfor ingen manglende data for datoer eller priser.

1. Tilføj følgende kode for at beregne gennemsnittet:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Du er velkommen til at udskrive de data, du vil tjekke, ved hjælp af `print(month)`.

2. Kopiér nu dine konverterede data til en ny Pandas-dataramme:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Hvis du udskriver din dataramme, får du et rent og overskueligt datasæt, som du kan bygge din nye regressionsmodel på.

### Men vent! Der er noget mærkeligt her

Hvis du kigger på `Package` kolonnen, sælges græskar i mange forskellige mål. Nogle sælges i mål på '1 1/9 skæpper', og nogle i mål på '1/2 skæpper', nogle pr. græskar, nogle pr. pund og nogle i store kasser med varierende bredde.

> Det ser ud til, at det er meget svært at veje græskar ensartet

Når man dykker ned i de oprindelige data, er det interessant, at alt med `Unit of Sale` lig med 'EACH' eller 'PER BIN' også har typen pr. tomme, pr. beholder eller 'each'. Græskar ser ud til at være meget svære at veje ensartet, så lad os filtrere dem ved kun at vælge græskar, hvor strengen 'bushel' indgår i deres `Package` kolonne. `Package` kolonne.

1. Tilføj et filter øverst i filen under den indledende .csv-import:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Hvis du nu udskriver dataene, kan du se, at du kun får de cirka 415 rækker med data om græskar målt i skæpper.

### Men vent! Der er én ting mere, du skal gøre

Lagde du mærke til, at mængden i skæpper varierer fra række til række? Du skal normalisere priserne, så de vises pr. skæppe. Udfør derfor nogle beregninger for at standardisere dem.

1. Tilføj disse linjer efter blokken, der opretter new_pumpkins dataframen:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Ifølge [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), afhænger en skæppes vægt af typen af afgrøde, fordi det er et rummål. "En skæppe tomater skal for eksempel veje 56 pund ... Blade og grønt fylder mere i forhold til deres vægt, så en skæppe spinat vejer kun 20 pund." Det er ret kompliceret! Lad os undlade at omregne fra skæpper til pund og i stedet angive prisen pr. skæppe. Hele denne undersøgelse af skæpper med græskar viser dog, hvor vigtigt det er at forstå dine datas egenskaber!

Nu kan du analysere prisen pr. enhed ud fra målingen i skæpper. Hvis du udskriver dataene endnu en gang, kan du se, at de er blevet standardiseret.

✅ Lagde du mærke til, at græskar solgt i halve skæpper er meget dyre? Kan du regne ud hvorfor? Tip: Små græskar er meget dyrere end store, sandsynligvis fordi der er langt flere af dem pr. skæppe, når man tager højde for den uudnyttede plads i ét stort, hult tærtegræskar.

## Visualiseringsstrategier

En del af en dataforskers rolle er at vise kvaliteten og karakteren af de data, vedkommende arbejder med. For at gøre dette laver de ofte interessante visualiseringer, plots, grafer og diagrammer, der viser forskellige aspekter af dataene. På den måde kan de visuelt vise sammenhænge og mangler, som ellers er svære at afdække.

[![ML for begyndere – Sådan visualiserer du data med Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Klik på billedet ovenfor for at se en kort video, hvor dataene til denne lektion visualiseres.

Visualiseringer kan også hjælpe med at finde den maskinlæringsteknik, der passer bedst til dataene. Et punktdiagram, der ser ud til at følge en linje, viser for eksempel, at dataene egner sig godt til lineær regression.

Et datavisualiseringsbibliotek, der fungerer godt i Jupyter-notesbøger, er [Matplotlib](https://matplotlib.org/) (som du også så i den foregående lektion).

> Få mere erfaring med datavisualisering i [disse vejledninger](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Øvelse – eksperimentér med Matplotlib

Prøv at oprette nogle enkle plots for at vise den nye dataramme, du lige har oprettet. Hvad ville et enkelt linjeplot vise?

1. Importér Matplotlib øverst i filen under Pandas-importen:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Kør hele notesbogen igen for at opdatere den.
1. Tilføj en celle nederst i notesbogen for at plotte dataene som et boxplot:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Et punktdiagram, der viser sammenhængen mellem pris og måned](../../../../translated_images/da/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Gør det nyttigt

For at få diagrammer til at vise nyttige data skal du som regel gruppere dataene på en eller anden måde. Lad os prøve at oprette et plot, hvor y-aksen viser månederne, og dataene viser fordelingen.

1. Tilføj en celle for at oprette et grupperet søjlediagram:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Et søjlediagram, der viser sammenhængen mellem pris og måned](../../../../translated_images/da/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Øvelse – eksperimentér med Seaborn

Matplotlib er effektivt, men det kan kræve meget kode at lave et gennemarbejdet diagram. [Seaborn](https://seaborn.pydata.org/) er et bibliotek, der er bygget _oven på_ Matplotlib og er udviklet til statistisk datavisualisering. Det fungerer direkte med Pandas-datarammer, anvender flotte standardtypografier og gør det muligt at oprette informative plots med langt mindre kode. Da Seaborn returnerer Matplotlib-objekter, kan du stadig bruge alt det, du allerede ved om Matplotlib, til at finjustere resultatet.

> Hvis Seaborn ikke allerede er installeret, skal du installere det med `pip install seaborn`.

1. Importér Seaborn øverst i notesbogen under de øvrige importer. Det importeres normalt under navnet `sns`:

    ```python
    import seaborn as sns
    ```

### Punktdiagrammer til at vise sammenhænge

En stor del af udforskningen af data før modelbygningen består i at lede efter _sammenhænge_ mellem variabler. Et [punktdiagram](https://en.wikipedia.org/wiki/Scatter_plot) er et af de bedste værktøjer til dette: Hvis punkterne ser ud til at følge en linje, kan de to variabler være korrelerede, hvilket er et godt tegn på, at en lineær regressionsmodel kan fungere.

1. Genskab punktdiagrammet over pris i forhold til måned fra før, denne gang ved hjælp af Seaborns [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (relationsplot), der fungerer direkte med kolonnerne i din dataramme:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Et Seaborn-punktdiagram, der viser sammenhængen mellem pris og måned](../../../../translated_images/da/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Du kan skifte til et linjeplot ved at angive `kind="line"`. Seaborn tegner endda et skyggebånd, der viser konfidensintervallet omkring linjen:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Et Seaborn-linjeplot, der viser sammenhængen mellem pris og måned](../../../../translated_images/da/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Søjlediagrammer til at vise fordelinger

Tidligere grupperede du dataene manuelt for at oprette et søjlediagram med Matplotlib. Seaborns [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategoriske diagram) kan udføre grupperingen og aggregeringen for dig. Som standard `kind="bar"` viser gennemsnittet for hver kategori sammen med en sort linje, der angiver konfidensintervallet.

1. Opret et søjlediagram over gennemsnitsprisen pr. måned:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Et Seaborn-søjlediagram, der viser prisfordelingen pr. måned](../../../../translated_images/da/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Heatmaps til at vise korrelationer

Punktdiagrammer sammenligner to variabler ad gangen. Når du har flere numeriske kolonner, giver et [heatmap](https://en.wikipedia.org/wiki/Heat_map) dig mulighed for at se styrken af relationen mellem _hvert_ par af kolonner på én gang. Dette er en almindelig måde at finde ud af, hvilke features der er mest korrelerede, før du vælger, hvad du skal give til en model (og samme type diagram bruges senere til at vise forvekslingsmatricer i klassifikation).

1. Opret en korrelationsmatrix med Pandas, og tegn den derefter med Seaborns [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Indstillingen `annot=True` viser korrelationsværdierne i hver celle:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Et Seaborn-heatmap, der viser korrelationer mellem de numeriske kolonner](../../../../translated_images/da/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib eller Seaborn?

Begge biblioteker er værd at kende:

- **Matplotlib** giver dig detaljeret kontrol over hvert element i et diagram og er grundlaget, som næsten alle andre Python-tegnebiblioteker bygger på.
- **Seaborn** tilbyder funktioner på højere niveau og attraktive standardindstillinger til statistiske diagrammer, fungerer direkte med dataframes og er ofte hurtigere til eksplorativ dataanalyse.

En almindelig arbejdsgang er at bruge Seaborn til hurtigt at udforske dine data og derefter gå ned på Matplotlib-niveau, når du skal tilpasse detaljerne.

---

## 🚀Udfordring

Undersøg de forskellige typer visualisering, som Matplotlib og Seaborn tilbyder. Hvilke typer er mest velegnede til regressionsproblemer?

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Gennemgang og selvstudium

Se på de mange måder at visualisere data på. Lav en liste over de forskellige tilgængelige biblioteker, og notér, hvilke der egner sig bedst til bestemte typer opgaver, f.eks. 2D-visualiseringer kontra 3D-visualiseringer. Hvad finder du ud af?

## Opgave

[Udforskning af visualisering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->