# Bygg en regressionsmodell med Scikit-learn: förbered och visualisera data

![Infografik om datavisualisering](../../../../translated_images/sv/data-visualization.54e56dded7c1a804.webp)

Infografik av [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Förberedande quiz](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Den här lektionen finns tillgänglig i R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Introduktion

Nu när du har installerat verktygen som behövs för att börja bygga maskininlärningsmodeller med Scikit-learn är du redo att börja ställa frågor om dina data. När du arbetar med data och tillämpar ML-lösningar är det mycket viktigt att förstå hur du ställer rätt fråga för att på bästa sätt ta till vara på datamängdens potential.

I den här lektionen får du lära dig:

- Hur du förbereder data för modellbygge.
- Hur du använder Matplotlib för datavisualisering.
- Hur du använder Seaborn för mer uttrycksfull datavisualisering.

## Ställ rätt fråga om dina data

Frågan du behöver få svar på avgör vilken typ av ML-algoritmer du kommer att använda. Och svarets kvalitet beror i hög grad på dina datas beskaffenhet.

Ta en titt på [data](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) som tillhandahålls för den här lektionen. Du kan öppna den här .csv-filen i VS Code. En snabb genomgång visar genast att det finns tomma värden och en blandning av strängar och numeriska data. Det finns också en märklig kolumn som heter ”Package”, där värdena blandar ”sacks”, ”bins” och annat. Faktum är att data är lite av en röra.

[![ML för nybörjare – så analyserar och rensar du en datamängd](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Klicka på bilden ovan för att se en kort video som går igenom hur du förbereder data för den här lektionen.

Det är faktiskt inte särskilt vanligt att få en datamängd som är helt färdig att använda direkt för att skapa en ML-modell. I den här lektionen får du lära dig att förbereda en rå datamängd med hjälp av vanliga Python-bibliotek. Du får också lära dig olika tekniker för att visualisera data.

## Fallstudie: ”pumpamarknaden”

I den här mappen hittar du en .csv-fil i rot `data` mappen som heter [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) som innehåller 1757 rader med data om pumpamarknaden, indelade efter stad. Det här är rådata som hämtats från [Standardrapporterna för terminalmarknader för specialgrödor](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) som distribueras av USA:s jordbruksdepartement.

### Förbereda data

Dessa data är offentliga. De kan laddas ned som flera separata filer, en per stad, från USDA:s webbplats. För att slippa hantera så många separata filer har vi sammanfogat alla stadsdata till ett kalkylblad. Därmed har vi redan _förberett_ data en aning. Nu ska vi titta närmare på data.

### Pumpadata – tidiga slutsatser

Vad lägger du märke till i dessa data? Du har redan sett att det finns en blandning av strängar, tal, tomma värden och märkliga värden som du behöver reda ut.

Vilken fråga kan du ställa om dessa data med en regressionsteknik? Till exempel: ”Förutsäg priset på en pumpa som säljs under en viss månad.” När vi tittar på data igen ser vi att du behöver göra några ändringar för att skapa den datastruktur som uppgiften kräver.
## Övning – analysera pumpadata

Vi ska använda [Pandas](https://pandas.pydata.org/), (namnet står för `Python Data Analysis`) ett mycket användbart verktyg för att omforma data, analysera och förbereda pumpadata.

### Kontrollera först om datum saknas

Börja med att kontrollera om det saknas datum:

1. Konvertera datumen till månadsformat (det här är amerikanska datum, så formatet är `MM/DD/YYYY`).
2. Extrahera månaden till en ny kolumn.

Öppna filen _notebook.ipynb_ i Visual Studio Code och läs in kalkylbladet i en ny Pandas-dataram.

1. Använd `head()` funktionen för att visa de första fem raderna.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Vilken funktion skulle du använda för att visa de sista fem raderna?

1. Kontrollera om den aktuella dataramen innehåller saknade data:

    ```python
    pumpkins.isnull().sum()
    ```

    Det saknas data, men det kanske inte spelar någon roll för den aktuella uppgiften.

1. Gör dataramen enklare att arbeta med genom att bara välja de kolumner du behöver. Använd `loc` funktionen, som hämtar en grupp rader från den ursprungliga dataramen (som skickas som den första parametern) och kolumner (som skickas som den andra parametern). Uttrycket `:` i exemplet nedan betyder ”alla rader”.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Bestäm sedan pumpans genomsnittliga pris

Fundera på hur du kan beräkna en pumpas genomsnittliga pris under en viss månad. Vilka kolumner skulle du välja för uppgiften? Ledtråd: du behöver tre kolumner.

Lösning: beräkna medelvärdet av kolumnerna `Low Price` och `High Price` för att fylla den nya kolumnen Price, och konvertera kolumnen Date så att den bara visar månaden. Lyckligtvis saknas det enligt kontrollen ovan inga data för datum eller priser.

1. Lägg till följande kod för att beräkna medelvärdet:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Skriv gärna ut valfria data som du vill kontrollera med `print(month)`.

2. Kopiera nu de konverterade data till en ny Pandas-dataram:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Om du skriver ut dataramen får du se en ren och välstrukturerad datamängd som du kan använda för att bygga din nya regressionsmodell.

### Men vänta! Här är det något märkligt

Om du tittar på `Package` kolumnen ser du att pumpar säljs i många olika förpackningar. Vissa säljs i mått om ”1 1/9 bushel” och vissa i mått om ”1/2 bushel”, vissa per pumpa, vissa per pund och vissa i stora lådor med varierande bredd.

> Det verkar väldigt svårt att väga pumpor på ett enhetligt sätt

När man granskar originaldata är det intressant att alla poster där `Unit of Sale` är ”EACH” eller ”PER BIN” också har typen `Package` per inch, per bin eller ”each”. Det verkar vara mycket svårt att väga pumpor på ett enhetligt sätt, så filtrera dem genom att bara välja pumpor där strängen ”bushel” finns i kolumnen `Package` .

1. Lägg till ett filter högst upp i filen, under den första .csv-importen:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Om du skriver ut data nu ser du att du bara får de cirka 415 rader som innehåller pumpor sålda per bushel.

### Men vänta! Det är en sak till att göra

Lade du märke till att mängden bushel varierar mellan raderna? Du behöver normalisera priserna så att de anges per bushel. Gör därför en beräkning för att standardisera dem.

1. Lägg till de här raderna efter kodblocket som skapar new_pumpkins dataramen:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Enligt [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), beror vikten på en bushel på vilken sorts gröda det gäller, eftersom det är ett volymmått. ”En bushel tomater ska till exempel väga 56 pund … Blad och gröna växter tar större plats i förhållande till sin vikt, så en bushel spenat väger bara 20 pund.” Det är ganska komplicerat! Vi behöver inte omvandla bushel till pund, utan anger i stället priset per bushel. Allt det här undersökandet av pumpor per bushel visar dock hur viktigt det är att förstå sina datas beskaffenhet!

Nu kan du analysera priset per enhet utifrån bushelmåttet. Om du skriver ut data en gång till ser du hur de har standardiserats.

✅ Lade du märke till att pumpor som säljs per halv bushel är mycket dyra? Kan du förstå varför? Ledtråd: små pumpor är mycket dyrare än stora, förmodligen eftersom det får plats många fler små pumpor per bushel, med tanke på det outnyttjade utrymmet som en stor, ihålig pajpumpa tar upp.

## Strategier för visualisering

En del av dataforskarens roll är att visa kvaliteten och beskaffenheten hos de data som hen arbetar med. För att göra det skapar dataforskare ofta intressanta visualiseringar, diagram och grafer som visar olika aspekter av data. På så sätt kan de visuellt visa samband och luckor som annars är svåra att upptäcka.

[![ML för nybörjare – så visualiserar du data med Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Klicka på bilden ovan för att se en kort video som går igenom hur du visualiserar data för den här lektionen.

Visualiseringar kan också hjälpa dig att avgöra vilken maskininlärningsmetod som passar bäst för data. Ett spridningsdiagram vars punkter verkar följa en linje visar till exempel att data lämpar sig väl för linjär regression.

Ett datavisualiseringsbibliotek som fungerar bra i Jupyter-anteckningsböcker är [Matplotlib](https://matplotlib.org/) (som du också såg i föregående lektion).

> Få mer erfarenhet av datavisualisering med [de här handledningarna](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Övning – experimentera med Matplotlib

Försök skapa några enkla diagram för att visa den nya dataramen som du just skapade. Vad skulle ett enkelt linjediagram visa?

1. Importera Matplotlib högst upp i filen, under Pandas-importen:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Kör hela anteckningsboken igen för att uppdatera den.
1. Lägg till en cell längst ned i anteckningsboken för att rita upp data som ett lådagram:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Ett spridningsdiagram som visar sambandet mellan pris och månad](../../../../translated_images/sv/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Gör diagrammet användbart

För att diagram ska visa användbara data behöver du vanligtvis gruppera data på något sätt. Vi kan försöka skapa ett diagram där y-axeln visar månaderna och data visar fördelningen.

1. Lägg till en cell för att skapa ett grupperat stapeldiagram:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Ett stapeldiagram som visar sambandet mellan pris och månad](../../../../translated_images/sv/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Övning – experimentera med Seaborn

Matplotlib är kraftfullt, men det kan krävas mycket kod för att skapa ett snyggt diagram. [Seaborn](https://seaborn.pydata.org/) är ett bibliotek som bygger _ovanpå_ Matplotlib och är utformat för statistisk datavisualisering. Det fungerar direkt med Pandas-dataramar, använder tilltalande standardstilar och låter dig skapa informativa diagram med betydligt mindre kod. Eftersom Seaborn returnerar Matplotlib-objekt kan du fortfarande använda allt du redan kan om Matplotlib för att finjustera resultatet.

> Om du inte redan har installerat Seaborn kan du installera det med `pip install seaborn`.

1. Importera Seaborn högst upp i anteckningsboken, under de andra importerna. Enligt konvention importeras biblioteket som `sns`:

    ```python
    import seaborn as sns
    ```

### Spridningsdiagram som visar samband

En viktig del av att utforska data innan du bygger en modell är att leta efter _samband_ mellan variabler. Ett [spridningsdiagram](https://en.wikipedia.org/wiki/Scatter_plot) är ett av de bästa verktygen för det här: om punkterna verkar följa en linje kan de två variablerna vara korrelerade, vilket är ett gott tecken på att en linjär regressionsmodell kan fungera.

1. Återskapa spridningsdiagrammet över pris och månad från tidigare, men använd den här gången Seaborns [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (relationsdiagram), som fungerar direkt med kolumnerna i dataramen:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Ett Seaborn-spridningsdiagram som visar sambandet mellan pris och månad](../../../../translated_images/sv/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Du kan byta till ett linjediagram genom att skicka med `kind="line"`. Seaborn ritar till och med ett skuggat band som visar konfidensintervallet runt linjen:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Ett Seaborn-linjediagram som visar sambandet mellan pris och månad](../../../../translated_images/sv/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Stapeldiagram för att visa fördelningar

Tidigare grupperade du data manuellt för att skapa ett stapeldiagram med Matplotlib. Seaborns [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategoridiagram) kan gruppera och aggregera data åt dig. Som standard `kind="bar"` visar medelvärdet för varje kategori tillsammans med en svart linje som anger konfidensintervallet.

1. Skapa ett stapeldiagram över det genomsnittliga priset per månad:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Ett stapeldiagram i Seaborn som visar prisfördelningen per månad](../../../../translated_images/sv/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Värmekartor för att visa korrelationer

Spridningsdiagram jämför två variabler åt gången. När du har flera numeriska kolumner låter en [värmekarta](https://en.wikipedia.org/wiki/Heat_map) dig se styrkan i sambandet mellan _varje_ par av kolumner på en gång. Det här är ett vanligt sätt att upptäcka vilka egenskaper som är starkast korrelerade innan du väljer vilka du ska mata in i en modell (och samma typ av diagram används senare för att visa förväxlingsmatriser i klassificering).

1. Skapa en korrelationsmatris med Pandas och rita den sedan med Seaborns [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Alternativet `annot=True` skriver ut korrelationsvärdena i varje cell:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![En värmekarta i Seaborn som visar korrelationer mellan de numeriska kolumnerna](../../../../translated_images/sv/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib eller Seaborn?

Båda biblioteken är värda att känna till:

- **Matplotlib** ger dig detaljerad kontroll över varje element i ett diagram och är grunden som nästan alla andra Python-bibliotek för diagram bygger på.
- **Seaborn** erbjuder funktioner på högre nivå och snygga standardinställningar för statistiska diagram, fungerar direkt med dataframes och är ofta snabbare för explorativ dataanalys.

Ett vanligt arbetssätt är att använda Seaborn för att snabbt utforska data och sedan gå över till Matplotlib när du behöver anpassa detaljerna.

---

## 🚀Utmaning

Utforska de olika typer av visualiseringar som Matplotlib och Seaborn erbjuder. Vilka typer passar bäst för regressionsproblem?

## [Kunskapskontroll efter föreläsningen](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Repetition och självstudier

Ta en titt på de många sätten att visualisera data. Gör en lista över de olika tillgängliga biblioteken och notera vilka som passar bäst för olika typer av uppgifter, till exempel 2D- jämfört med 3D-visualiseringar. Vad upptäcker du?

## Uppgift

[Utforska visualisering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->