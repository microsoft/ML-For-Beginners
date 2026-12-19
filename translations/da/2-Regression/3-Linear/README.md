# Byg en regressionsmodel med Scikit-learn: regression på fire måder

## Begyndernote

Lineær regression bruges, når vi vil forudsige en **numerisk værdi** (for eksempel huspris, temperatur eller salg).
Den fungerer ved at finde en ret linje, der bedst repræsenterer forholdet mellem inputfunktionerne og outputtet.

I denne lektion fokuserer vi på at forstå konceptet, før vi udforsker mere avancerede regressionsteknikker.
![Infografik om lineær regression kontra polynomiel regression](../../../../translated_images/da/linear-polynomial.5523c7cb6576ccab.webp)
> Infografik af [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Denne lektion er tilgængelig i R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Introduktion 

Indtil videre har du undersøgt, hvad regression er, ved hjælp af eksempeldata indsamlet fra datasættet om græskarpriser, som vi bruger gennem hele denne lektion. Du har også visualiseret dem ved hjælp af Matplotlib.

Nu er du klar til at gå mere i dybden med regression inden for ML. Visualisering gør det muligt at forstå data, men den virkelige styrke ved maskinlæring kommer fra _træning af modeller_. Modeller trænes på historiske data for automatisk at opfange afhængigheder i dataene, og de gør det muligt at forudsige udfald for nye data, som modellen ikke har set før.

I denne lektion lærer du mere om to typer regression: _grundlæggende lineær regression_ og _polynomiel regression_, samt noget af matematikken bag disse teknikker. Med disse modeller kan vi forudsige græskarpriser ud fra forskellige inputdata. 

[![ML for begyndere – forstå lineær regression](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Klik på billedet ovenfor for at se en kort videooversigt over lineær regression.

> I dette pensum forudsætter vi et minimalt kendskab til matematik og forsøger at gøre indholdet tilgængeligt for studerende fra andre fagområder. Hold derfor øje med noter, 🧮 faktabokse, diagrammer og andre læringsredskaber, der kan hjælpe med forståelsen.

### Forudsætninger

Du burde nu være bekendt med strukturen i de græskardata, vi undersøger. Du finder dem allerede indlæst og renset i denne lektions _notebook.ipynb_ fil. I filen vises græskarprisen pr. bushel i en ny dataramme. Sørg for, at du kan køre disse notebooks i kerner i Visual Studio Code.

### Forberedelse

Som en påmindelse indlæser du disse data for at stille spørgsmål til dem. 

- Hvornår er det bedst at købe græskar? 
- Hvilken pris kan jeg forvente for en kasse miniaturegræskar?
- Skal jeg købe dem i kurve på en halv bushel eller i en kasse på 1 1/9 bushel?
Lad os undersøge disse data nærmere.

I den forrige lektion oprettede du en Pandas-dataramme og fyldte den med en del af det oprindelige datasæt, hvor priserne blev standardiseret pr. bushel. Ved at gøre det kunne du dog kun indsamle omkring 400 datapunkter, og kun for efterårsmånederne. 

Se på de data, vi har indlæst på forhånd i den tilhørende notebook til denne lektion. Dataene er indlæst på forhånd, og et indledende spredningsdiagram er tegnet for at vise månedsdata. Måske kan vi få lidt flere detaljer om dataenes karakter ved at rense dem yderligere.

## En lineær regressionslinje

Som du lærte i lektion 1, er målet med en lineær regressionsopgave at kunne tegne en linje for at:

- **Vise relationer mellem variabler**. Vise forholdet mellem variabler
- **Lave forudsigelser**. Lave præcise forudsigelser om, hvor et nyt datapunkt ville ligge i forhold til linjen. 
 
Det er typisk for **mindste kvadraters regression** at tegne denne type linje. Udtrykket "mindste kvadrater" henviser til processen med at minimere den samlede fejl i vores model. For hvert datapunkt måler vi den lodrette afstand (kaldet et residual) mellem det faktiske punkt og vores regressionslinje.  

Vi kvadrerer disse afstande af to hovedårsager:  

1. **Størrelse frem for retning:** Vi vil behandle en fejl på -5 på samme måde som en fejl på +5. Kvadrering gør alle værdier positive.  

2. **Straf for afvigere:** Kvadrering giver større fejl mere vægt og tvinger linjen til at ligge tættere på punkter, der ligger langt væk.  

Derefter lægger vi alle disse kvadrerede værdier sammen. Målet er at finde den specifikke linje, hvor denne endelige sum er mindst (den mindst mulige værdi)– deraf navnet "mindste kvadrater".  

> **🧮 Vis mig matematikken** 
> 
> Denne linje, der kaldes _den bedste tilpasningslinje_ kan udtrykkes ved [en ligning](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` er den 'forklarende variabel'. `Y` er den 'afhængige variabel'. Linjens hældning er `b` og `a` er skæringen med y-aksen, som angiver værdien af `Y` når `X = 0`. 
>
>![beregn hældningen](../../../../translated_images/da/slope.f3c9d5910ddbfcf9.webp)
>
> Beregn først hældningen `b`. Infografik af [Jen Looper](https://twitter.com/jenlooper)
>
> Med andre ord, og med henvisning til det oprindelige spørgsmål om vores græskardata: "forudsig prisen på et græskar pr. bushel efter måned", `X` ville referere til prisen, og `Y` ville referere til salgsmåneden. 
>
>![fuldfør ligningen](../../../../translated_images/da/calculation.a209813050a1ddb1.webp)
>
> Beregn værdien af Y. Hvis du betaler omkring $4, må det være april! Infografik af [Jen Looper](https://twitter.com/jenlooper)
>
> Den matematik, der beregner linjen, skal vise linjens hældning, som også afhænger af skæringen, eller hvor `Y` er placeret, når `X = 0`.
>
> Du kan se beregningsmetoden for disse værdier på [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) webstedet. Besøg også [denne beregner for mindste kvadrater](https://www.mathsisfun.com/data/least-squares-calculator.html) for at se, hvordan tallenes værdier påvirker linjen.

## Korrelation

Et andet begreb, du skal forstå, er **korrelationskoefficienten** mellem de givne X- og Y-variabler. Med et spredningsdiagram kan du hurtigt visualisere denne koefficient. Et diagram med datapunkter, der ligger spredt langs en pæn linje, har høj korrelation, mens et diagram med datapunkter, der ligger spredt overalt mellem X og Y, har lav korrelation.

En god lineær regressionsmodel vil have en høj (tættere på 1 end på 0) korrelationskoefficient ved hjælp af mindste kvadraters regressionsmetode med en regressionslinje.

✅ Kør den tilhørende notebook til denne lektion, og se på spredningsdiagrammet for måned og pris. Ser det ud til, at der er høj eller lav korrelation mellem måned og pris for salg af græskar, ud fra din visuelle fortolkning af spredningsdiagrammet? Ændrer det sig, hvis du bruger et mere detaljeret mål i stedet for `Month`, f.eks. *dag på året* (dvs. antal dage siden årets begyndelse)?

I koden nedenfor antager vi, at vi har renset dataene og fået en dataramme kaldet `new_pumpkins`, der ligner følgende:

ID | Måned | DagPåÅret | Sort | By | Pakke | Lav pris | Høj pris | Pris
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364

> Koden til at rense dataene findes i [`notebook.ipynb`](notebook.ipynb). Vi har udført de samme rensningstrin som i den forrige lektion og beregnet `DayOfYear` kolonnen med følgende udtryk: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Nu hvor du forstår matematikken bag lineær regression, kan vi oprette en regressionsmodel for at se, om vi kan forudsige, hvilken pakke græskar der vil have den bedste pris. En person, der køber græskar til en græskarmark i forbindelse med en højtid, vil måske gerne have disse oplysninger for at kunne optimere sine køb af græskarpakker til marken.

## På jagt efter korrelation

[![ML for begyndere – På jagt efter korrelation: Nøglen til lineær regression](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Klik på billedet ovenfor for at se en kort videooversigt over korrelation.

Fra den forrige lektion har du sikkert set, at gennemsnitsprisen for forskellige måneder ser sådan ud:

<img alt="Average price by month" src="../../../../translated_images/da/barchart.a833ea9194346d76.webp" width="50%"/>

Det tyder på, at der kan være en vis korrelation, og vi kan prøve at træne en lineær regressionsmodel til at forudsige forholdet mellem `Month` og `Price`, eller mellem `DayOfYear` og `Price`. Her er spredningsdiagrammet, der viser det sidstnævnte forhold:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/da/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Lad os se, om der er en korrelation, ved hjælp af funktionen `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Korrelationen ser ud til at være ret lille: -0,15 målt med `Month` og -0,17 målt med `DayOfYear`, men der kan være et andet vigtigt forhold. Det ser ud til, at der er forskellige prisklynger, som svarer til forskellige græskarsorter. Lad os tegne hver græskarkategori med en forskellig farve for at bekræfte denne hypotese. Ved at sende en `ax` parameter til `scatter` plotfunktionen kan vi tegne alle punkter i det samme diagram:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/da/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Vores undersøgelse tyder på, at sorten har større indflydelse på den samlede pris end den faktiske salgsdato. Det kan vi se med et søjlediagram:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/da/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Lad os indtil videre kun fokusere på én græskarsort, 'pie type', og se, hvilken indflydelse datoen har på prisen:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/da/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Hvis vi nu beregner korrelationen mellem `Price` og `DayOfYear` med funktionen `corr` , får vi noget i retning af `-0.27` – hvilket betyder, at det giver mening at træne en forudsigelsesmodel.

> Før vi træner en lineær regressionsmodel, er det vigtigt at sikre, at vores data er rene. Lineær regression fungerer ikke godt med manglende værdier, så det giver mening at fjerne alle tomme celler:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

En anden tilgang er at udfylde de tomme værdier med gennemsnitsværdier fra den tilsvarende kolonne.

## Simpel lineær regression

[![ML for begyndere – Lineær og polynomiel regression med Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Klik på billedet ovenfor for at se en kort videooversigt over lineær og polynomiel regression.

For at træne vores lineære regressionsmodel bruger vi **Scikit-learn** biblioteket.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Vi begynder med at adskille inputværdierne (funktioner) og det forventede output (etiket) i separate numpy-arrays:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Bemærk, at vi var nødt til at udføre `reshape` på inputdataene, for at pakken til lineær regression kunne forstå dem korrekt. Lineær regression forventer et 2D-array som input, hvor hver række i arrayet svarer til en vektor af inputfunktioner. I vores tilfælde har vi kun ét input, så vi skal bruge et array med formen N&times;1, hvor N er størrelsen på datasættet.

Derefter skal vi opdele dataene i trænings- og testdatasæt, så vi kan validere modellen efter træningen:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Til sidst kræver selve træningen af den lineære regressionsmodel kun to kodelinjer. Vi definerer objektet `LinearRegression` og tilpasser det til vores data ved hjælp af metoden `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Objektet `LinearRegression` efter `fit`-ningen indeholder alle regressionskoefficienterne, som kan tilgås ved hjælp af `.coef_` egenskaben. I vores tilfælde er der kun én koefficient, som bør være omkring `-0.017`. Det betyder, at priserne ser ud til at falde en smule med tiden, men ikke meget – omkring 2 cent om dagen. Vi kan også tilgå skæringspunktet mellem regressionslinjen og Y-aksen ved hjælp af `lin_reg.intercept_` – det vil være omkring `21` i vores tilfælde, hvilket angiver prisen ved årets begyndelse.

For at se, hvor præcis vores model er, kan vi forudsige priserne i et testdatasæt og derefter måle, hvor tæt vores forudsigelser ligger på de forventede værdier. Det kan gøres ved hjælp af kvadratroden af middelkvadratfejlen (RMSE) som er kvadratroden af gennemsnittet af alle de kvadrerede forskelle mellem de forventede og forudsagte værdier.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Vores fejl ser ud til at være omkring 2 point, hvilket er ~17 %. Ikke særlig godt. En anden indikator for modellens kvalitet er **determinationskoefficienten**, som kan beregnes sådan her:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Hvis værdien er 0, betyder det, at modellen ikke tager inputdataene i betragtning og fungerer som den *dårligste lineære forudsiger*, som blot er en gennemsnitsværdi af resultatet. Værdien 1 betyder, at vi kan forudsige alle forventede resultater perfekt. I vores tilfælde er koefficienten omkring 0,06, hvilket er ret lavt.

Vi kan også afbilde testdataene sammen med regressionslinjen for bedre at se, hvordan regression fungerer i vores tilfælde:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/da/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polynomiel regression

En anden type lineær regression er polynomiel regression. Nogle gange er der en lineær sammenhæng mellem variablerne – jo større græskarret er i volumen, desto højere er prisen – men andre gange kan sammenhængene ikke afbildes som et plan eller en ret linje. 

✅ Her er [nogle flere eksempler](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) på data, hvor polynomiel regression kan bruges

Se igen på sammenhængen mellem dato og pris. Ser det ud til, at dette spredningsdiagram nødvendigvis bør analyseres med en ret linje? Kan priserne ikke svinge? I dette tilfælde kan du prøve polynomiel regression.

✅ Polynomier er matematiske udtryk, der kan bestå af en eller flere variabler og koefficienter

Polynomiel regression skaber en buet linje, der passer bedre til ikke-lineære data. I vores tilfælde kan vi tilpasse vores data med en parabelkurve, der har et minimum på et bestemt tidspunkt i løbet af året, hvis vi inkluderer en kvadreret `DayOfYear` variabel i inputdataene.

Scikit-learn indeholder en nyttig [pipeline-API](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) til at kombinere forskellige trin i databehandlingen. En **pipeline** er en kæde af **estimatorer**. I vores tilfælde opretter vi en pipeline, der først føjer polynomielle egenskaber til vores model og derefter træner regressionen:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Ved at bruge `PolynomialFeatures(2)` betyder det, at vi inkluderer alle polynomier af anden grad fra inputdataene. I vores tilfælde betyder det blot `DayOfYear`<sup>2</sup>, men med to inputvariabler X og Y tilføjes X<sup>2</sup>, XY og Y<sup>2</sup>. Vi kan også bruge polynomier af højere grad, hvis vi ønsker det.

Pipelines kan bruges på samme måde som det oprindelige `LinearRegression` objekt, dvs. vi kan `fit` pipelinen og derefter bruge `predict` til at få forudsigelsesresultaterne:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

For at afbilde den glatte tilnærmelseskurve bruger vi `np.linspace` til at oprette et ensartet interval af inputværdier i stedet for at afbilde de uordnede testdata direkte (hvilket ville give en zigzaglinje):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Her er grafen med testdataene og tilnærmelseskurven:

<img alt="Polynomial regression" src="../../../../translated_images/da/poly-results.ee587348f0f1f60b.webp" width="50%" />

Med polynomiel regression kan vi få en lidt lavere RMSE og en højere determinationskoefficient, men forbedringen er ikke betydelig. Vi skal tage højde for andre egenskaber!

> Du kan se, at de laveste græskarpriser observeres et sted omkring halloween. Hvordan kan du forklare det? 

🎃 Tillykke, du har netop oprettet en model, der kan hjælpe med at forudsige prisen på græskar til tærte. Du kan sikkert gentage den samme fremgangsmåde for alle græskartyper, men det ville være besværligt. Lad os nu lære, hvordan vi tager græskarsorten med i betragtning i vores model!

## Kategoriske egenskaber

I en ideel verden vil vi kunne forudsige priserne på forskellige græskarsorter med den samme model. Kolonnen `Variety` er dog lidt anderledes end kolonner som `Month`, fordi den indeholder ikke-numeriske værdier. Sådanne kolonner kaldes **kategoriske**.

[![Maskinlæring for begyndere – forudsigelser med kategoriske egenskaber ved hjælp af lineær regression](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Klik på billedet ovenfor for at se en kort videooversigt over brugen af kategoriske egenskaber.

Her kan du se, hvordan gennemsnitsprisen afhænger af sorten:

<img alt="Average price by variety" src="../../../../translated_images/da/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

For at tage sorten i betragtning skal vi først konvertere den til en numerisk form eller **kode** den. Det kan gøres på flere måder:

* Enkel **numerisk kodning** opretter en tabel med de forskellige sorter og erstatter derefter sortens navn med et indeks i tabellen. Det er ikke den bedste idé til lineær regression, fordi lineær regression bruger indeksværdien som et faktisk numerisk tal og lægger den til resultatet ganget med en koefficient. I vores tilfælde er sammenhængen mellem indeksnummeret og prisen tydeligvis ikke-lineær, selv hvis vi sørger for, at indeksene er ordnet på en bestemt måde.
* **One-hot-kodning** erstatter kolonnen `Variety` med 4 forskellige kolonner, én for hver sort. Hver kolonne indeholder `1` hvis den tilsvarende række repræsenterer en bestemt sort, og `0` ellers. Det betyder, at der vil være fire koefficienter i den lineære regression, én for hver græskarsort, som angiver »startprisen« (eller snarere »merprisen«) for den pågældende sort.

Koden nedenfor viser, hvordan vi kan one-hot-kode en sort:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | FAIRYTALE | MINIATURE | BLANDEDE HEIRLOOM-SORTER | TÆRTEGRÆSKAR
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

For at træne lineær regression med one-hot-kodede sorter som input skal vi blot initialisere `X` og `y` dataene korrekt:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Resten af koden er den samme som den, vi brugte ovenfor til at træne lineær regression. Hvis du prøver den, vil du se, at middelkvadratfejlen er omtrent den samme, men at determinationskoefficienten er meget højere (~77%). For at få endnu mere præcise forudsigelser kan vi tage højde for flere kategoriske egenskaber samt numeriske egenskaber, såsom `Month` eller `DayOfYear`. For at få ét stort array med egenskaber kan vi bruge `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Her tager vi også højde for `City` og `Package` typen, hvilket giver os en RMSE på 2,84 (10.5%)og en determinationskoefficient på 0,94!

## Saml det hele

For at lave den bedste model kan vi bruge en kombination af (one-hot-kodede kategoriske data og numeriske data) fra eksemplet ovenfor sammen med polynomiel regression. Her er den fulde kode til orientering:

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Dette burde give os den bedste determinationskoefficient på næsten 97 % og en RMSE på 2,23 (~8 % forudsigelsesfejl).

| Model | RMSE | Determinationskoefficient |
|-------|-----|---------------|
| `DayOfYear` Lineær | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polynomiel | 2.73 (17.0%) | 0.08 |
| `Variety` Lineær | 5.24 (19.7%) | 0.77 |
| Lineær med alle egenskaber | 2.84 (10.5%) | 0.94 |
| Polynomiel med alle egenskaber | 2.23 (8.25%) | 0.97 |

🏆 Godt klaret! Du har oprettet fire regressionsmodeller i én lektion og forbedret modellens kvalitet til 97 %. I det sidste afsnit om regression lærer du om logistisk regression til at bestemme kategorier. 

---
## 🚀Udfordring

Test flere forskellige variabler i denne notesbog for at se, hvordan korrelation hænger sammen med modellens præcision.

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Gennemgang og selvstudium

I denne lektion har vi lært om lineær regression. Der findes andre vigtige typer af regression. Læs om teknikkerne Stepwise, Ridge, Lasso og Elasticnet. Et godt kursus, hvor du kan lære mere, er [Stanford-kurset i statistisk læring](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Opgave 

[Byg en model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->