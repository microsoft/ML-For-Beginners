# Skapa en regressionsmodell med Scikit-learn: regression på fyra sätt

## Nybörjaranmärkning

Linjär regression används när vi vill förutsäga ett **numeriskt värde** (till exempel bostadspris, temperatur eller försäljning).
Den fungerar genom att hitta en rät linje som bäst representerar sambandet mellan indatavariablerna och resultatet.

I den här lektionen fokuserar vi på att förstå konceptet innan vi utforskar mer avancerade regressionstekniker.
![Infografik om linjär kontra polynomregression](../../../../translated_images/sv/linear-polynomial.5523c7cb6576ccab.webp)
> Infografik av [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Quiz före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Den här lektionen finns på R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Introduktion 

Hittills har du utforskat vad regression är med exempeldata från datasetet med pumpapriser som vi kommer att använda under hela lektionen. Du har också visualiserat det med Matplotlib.

Nu är du redo att fördjupa dig i regression inom maskininlärning. Visualisering hjälper dig att förstå data, men maskininlärningens verkliga kraft ligger i att _träna modeller_. Modeller tränas på historiska data för att automatiskt fånga upp beroenden i data. De gör det möjligt att förutsäga resultat för nya data som modellen inte har sett tidigare.

I den här lektionen får du lära dig mer om två typer av regression: _grundläggande linjär regression_ och _polynomregression_, samt en del av matematiken bakom dessa tekniker. Med modellerna kan vi förutsäga pumpapriser utifrån olika indatavärden. 

[![Maskininlärning för nybörjare – förstå linjär regression](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Klicka på bilden ovan för en kort videogenomgång av linjär regression.

> I den här kursplanen utgår vi från att du har minimala matematikkunskaper, och vi försöker göra innehållet tillgängligt för studenter från andra områden. Håll därför utkik efter anmärkningar, 🧮 faktarutor, diagram och andra hjälpmedel som underlättar förståelsen.

### Förkunskaper

Vid det här laget bör du känna till strukturen hos pumpadatan som vi undersöker. Den finns förinläst och förrensad i den här lektionens _notebook.ipynb_ fil. I filen visas pumpapriset per bushel i en ny dataram. Se till att du kan köra dessa notebooks i kärnor i Visual Studio Code.

### Förberedelser

Som en påminnelse läser du in dessa data för att kunna ställa frågor om dem. 

- När är det bäst att köpa pumpor? 
- Vilket pris kan jag förvänta mig för en låda minipumpor?
- Ska jag köpa dem i halvskeppundskorgar eller i en låda på 1 1/9 bushel?
Låt oss gräva vidare i dessa data.

I den föregående lektionen skapade du en Pandas-dataram och fyllde den med en del av det ursprungliga datasetet. Du standardiserade priset per bushel. Därigenom kunde du dock bara samla in ungefär 400 datapunkter, och endast för höstmånaderna. 

Ta en titt på data som vi har förladdat i den tillhörande notebooken för den här lektionen. Data är förinlästa och ett första spridningsdiagram har ritats för att visa månadsdata. Kanske kan vi få lite mer information om datans egenskaper genom att rensa den ytterligare.

## En linjär regressionslinje

Som du lärde dig i lektion 1 är målet med en linjär regressionsövning att kunna rita en linje för att:

- **Visa samband mellan variabler**. Visa sambandet mellan variabler
- **Göra förutsägelser**. Göra träffsäkra förutsägelser om var en ny datapunkt skulle hamna i förhållande till linjen. 
 
Det är typiskt för **minsta-kvadrat-regression** att rita den här typen av linje. Begreppet ”minsta kvadrat” syftar på processen att minimera det totala felet i vår modell. För varje datapunkt mäter vi det vertikala avståndet (som kallas residual) mellan den faktiska punkten och vår regressionslinje.  

Vi kvadrerar dessa avstånd av två huvudsakliga skäl:  

1. **Storlek framför riktning:** Vi vill behandla ett fel på -5 på samma sätt som ett fel på +5. När vi kvadrerar blir alla värden positiva.  

2. **Större straff för avvikande värden:** Kvadrering ger större fel mer vikt och tvingar linjen att ligga närmare punkter som ligger långt bort.  

Sedan summerar vi alla dessa kvadrerade värden. Målet är att hitta den specifika linje där denna slutliga summa är som minst (det minsta möjliga värdet)– därav namnet ”minsta kvadrat”.  

> **🧮 Visa mig matematiken** 
> 
> Den här linjen, som kallas _bästa anpassningslinjen_ kan uttryckas med [en ekvation](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` är den ”förklarande variabeln”. `Y` är den ”beroende variabeln”. Linjens lutning är `b` och `a` är skärningen med y-axeln, det vill säga värdet på `Y` när `X = 0`. 
>
>![beräkna lutningen](../../../../translated_images/sv/slope.f3c9d5910ddbfcf9.webp)
>
> Beräkna först lutningen `b`. Infografik av [Jen Looper](https://twitter.com/jenlooper)
>
> Med andra ord, med utgångspunkt i den ursprungliga frågan om våra pumpadata: ”förutsäg priset på en pumpa per bushel utifrån månaden”, `X` skulle motsvara priset och `Y` skulle motsvara försäljningsmånaden. 
>
>![fyll i ekvationen](../../../../translated_images/sv/calculation.a209813050a1ddb1.webp)
>
> Beräkna värdet på Y. Om du betalar ungefär $4 måste det vara april! Infografik av [Jen Looper](https://twitter.com/jenlooper)
>
> Matematiken som beräknar linjen måste visa linjens lutning, som också beror på skärningen med axeln, alltså var `Y` ligger när `X = 0`.
>
> Du kan se beräkningsmetoden för dessa värden på [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) webbplats. Besök även [den här minsta-kvadrat-kalkylatorn](https://www.mathsisfun.com/data/least-squares-calculator.html) för att se hur värdena påverkar linjen.

## Korrelation

Ytterligare ett begrepp att förstå är **korrelationskoefficienten** mellan givna X- och Y-variabler. Med ett spridningsdiagram kan du snabbt visualisera den här koefficienten. Ett diagram där datapunkterna ligger samlade längs en tydlig linje har hög korrelation, medan ett diagram där datapunkterna är utspridda överallt mellan X och Y har låg korrelation.

En bra linjär regressionsmodell har en hög (närmare 1 än 0) korrelationskoefficient enligt minsta-kvadrat-regressionsmetoden med en regressionslinje.

✅ Kör notebooken som hör till den här lektionen och titta på spridningsdiagrammet över månad och pris. Verkar sambandet mellan månad och pris för pumpaförsäljning ha hög eller låg korrelation enligt din visuella tolkning av diagrammet? Förändras det om du använder ett mer detaljerat mått i stället för `Month`, till exempel *årets dag* (det vill säga antal dagar sedan årets början)?

I koden nedan antar vi att vi har rensat data och fått en dataram som kallas `new_pumpkins`, ungefär som den här:

ID | Månad | Årets dag | Sort | Stad | Förpackning | Lågt pris | Högt pris | Pris
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PAJ SORT | BALTIMORE | 1 1/kartonger på 9 bushel | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PAJ SORT | BALTIMORE | 1 1/kartonger på 9 bushel | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PAJ SORT | BALTIMORE | 1 1/kartonger på 9 bushel | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PAJ SORT | BALTIMORE | 1 1/kartonger på 9 bushel | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PAJ SORT | BALTIMORE | 1 1/kartonger på 9 bushel | 15.0 | 15.0 | 13.636364

> Koden för att rensa data finns i [`notebook.ipynb`](notebook.ipynb). Vi har utfört samma rensningssteg som i den föregående lektionen och beräknat `DayOfYear` kolumnen med följande uttryck: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Nu när du förstår matematiken bakom linjär regression ska vi skapa en regressionsmodell för att se om vi kan förutsäga vilken pumpaförpackning som kommer att ha det bästa priset. Någon som köper pumpor till en pumpaplätt för en högtid kan vilja ha den här informationen för att kunna optimera sina inköp av pumpaförpackningar till plätten.

## Leta efter korrelation

[![Maskininlärning för nybörjare – leta efter korrelation: nyckeln till linjär regression](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Klicka på bilden ovan för en kort videogenomgång av korrelation.

I den föregående lektionen såg du förmodligen att genomsnittspriset för olika månader ser ut så här:

<img alt="Average price by month" src="../../../../translated_images/sv/barchart.a833ea9194346d76.webp" width="50%"/>

Det tyder på att det kan finnas ett samband, och vi kan försöka träna en linjär regressionsmodell för att förutsäga sambandet mellan `Month` och `Price`, eller mellan `DayOfYear` och `Price`. Här är spridningsdiagrammet som visar det senare sambandet:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/sv/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Låt oss se om det finns en korrelation med hjälp av funktionen `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Korrelationen verkar vara ganska svag: -0,15 enligt `Month` och -0,17 enligt `DayOfYear`, men det kan finnas ett annat viktigt samband. Det verkar finnas olika priskluster som motsvarar olika pumpasorter. För att bekräfta den här hypotesen ritar vi varje pumpakategori med en egen färg. Genom att skicka en `ax` parameter till `scatter` ritfunktionen kan vi rita alla punkter i samma diagram:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/sv/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Vår undersökning tyder på att sorten påverkar det totala priset mer än det faktiska försäljningsdatumet. Det kan vi se i ett stapeldiagram:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/sv/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Låt oss för tillfället bara fokusera på en pumpasort, ”pajsorten”, och se vilken effekt datumet har på priset:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/sv/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Om vi nu beräknar korrelationen mellan `Price` och `DayOfYear` med funktionen `corr` får vi något i stil med `-0.27` – vilket innebär att det är meningsfullt att träna en prediktiv modell.

> Innan vi tränar en linjär regressionsmodell är det viktigt att se till att våra data är rena. Linjär regression fungerar inte bra med saknade värden, så det är rimligt att ta bort alla tomma celler:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Ett annat sätt vore att fylla de tomma värdena med medelvärden från motsvarande kolumn.

## Enkel linjär regression

[![Maskininlärning för nybörjare – linjär regression och polynomregression med Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Klicka på bilden ovan för en kort videogenomgång av linjär regression och polynomregression.

För att träna vår linjära regressionsmodell använder vi **Scikit-learn** biblioteket.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Vi börjar med att separera indatavärdena (egenskaper) och den förväntade utdata som kallas (etikett) i separata numpy-arrayer:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Observera att vi behövde utföra `reshape` på indatan för att paketet för linjär regression skulle kunna tolka den korrekt. Linjär regression förväntar sig en 2D-array som indata, där varje rad i arrayen motsvarar en vektor med indatavärden. Eftersom vi bara har en indata behöver vi i vårt fall en array med formen N&times;1, där N är datasetets storlek.

Sedan behöver vi dela upp data i tränings- och testdataset så att vi kan validera modellen efter träningen:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Slutligen kräver själva träningen av den linjära regressionsmodellen bara två kodrader. Vi definierar `LinearRegression` objektet och anpassar det till våra data med hjälp av metoden `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Objektet `LinearRegression` efter `fit`-ningen innehåller alla regressionskoefficienter, som kan hämtas med hjälp av `.coef_` egenskapen. I vårt fall finns det bara en koefficient, som bör vara ungefär `-0.017`. Det betyder att priserna verkar sjunka lite över tid, men inte särskilt mycket – ungefär 2 cent per dag. Vi kan också hämta skärningspunkten mellan regressionen och Y-axeln med hjälp av `lin_reg.intercept_` – den bör vara ungefär `21` i vårt fall, vilket anger priset i början av året.

För att se hur träffsäker vår modell är kan vi förutsäga priserna i en testdatamängd och sedan mäta hur nära våra förutsägelser ligger de förväntade värdena. Detta kan göras med hjälp av rotmedelkvadratfelet (RMSE) , som är kvadratroten ur medelvärdet av alla kvadrerade skillnader mellan förväntade och förutsagda värden.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Vårt fel verkar vara ungefär 2 punkter, vilket motsvarar ~17 %. Inte särskilt bra. En annan indikator på modellens kvalitet är **determinationskoefficienten**, , som kan beräknas så här:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Om värdet är 0 betyder det att modellen inte tar hänsyn till indata och fungerar som den *sämsta linjära prediktorn*, , vilket helt enkelt är medelvärdet av resultatet. Värdet 1 betyder att vi kan förutsäga alla förväntade utdata perfekt. I vårt fall är koefficienten ungefär 0,06, vilket är ganska lågt.

Vi kan också rita upp testdata tillsammans med regressionslinjen för att bättre se hur regressionen fungerar i vårt fall:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/sv/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polynomregression

En annan typ av linjär regression är polynomregression. Ibland finns det ett linjärt samband mellan variablerna – ju större pumpan är i volym, desto högre är priset – men ibland kan dessa samband inte ritas upp som ett plan eller en rät linje. 

✅ Här är [några fler exempel](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) på data som skulle kunna använda polynomregression

Ta en titt till på sambandet mellan datum och pris. Verkar det som om det här spridningsdiagrammet nödvändigtvis bör analyseras med en rät linje? Kan inte priserna variera? I det här fallet kan du prova polynomregression.

✅ Polynom är matematiska uttryck som kan bestå av en eller flera variabler och koefficienter

Polynomregression skapar en böjd linje som bättre passar icke-linjära data. I vårt fall bör vi kunna anpassa våra data med en parabolisk kurva genom att ta med en kvadrerad `DayOfYear` variabel i indata. Kurvan kommer då att ha ett minimum vid en viss tidpunkt under året.

Scikit-learn har ett användbart [pipeline-API](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) för att kombinera olika steg i databearbetningen. En **pipeline** är en kedja av **estimatorer**. I vårt fall skapar vi en pipeline som först lägger till polynomiska egenskaper i modellen och sedan tränar regressionen:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Om vi använder `PolynomialFeatures(2)` betyder det att vi tar med alla polynom av andra graden från indata. I vårt fall innebär det bara `DayOfYear`<sup>2</sup>, men med två indata-variabler, X och Y, läggs X<sup>2</sup>, XY och Y<sup>2</sup>till. Vi kan också använda polynom av högre grad om vi vill.

Pipelines kan användas på samma sätt som det ursprungliga `LinearRegression` objektet, det vill säga att vi kan `fit` pipen och sedan använda `predict` för att få förutsägelserna:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

För att rita den jämna approximationskurvan använder vi `np.linspace` för att skapa ett jämnt intervall av indatavärden, i stället för att rita direkt på den oordnade testdatan (som skulle ge en sicksacklinje):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Här är diagrammet som visar testdata och approximationskurvan:

<img alt="Polynomial regression" src="../../../../translated_images/sv/poly-results.ee587348f0f1f60b.webp" width="50%" />

Med polynomregression kan vi få ett något lägre RMSE och en högre determinationskoefficient, men skillnaden är inte betydande. Vi behöver ta hänsyn till fler egenskaper!

> Du kan se att de lägsta pumpapriserna förekommer någon gång kring Halloween. Hur kan du förklara det? 

🎃 Grattis, du har just skapat en modell som kan hjälpa till att förutsäga priset på pumpor som används till paj. Du kan förmodligen upprepa samma procedur för alla pumpasorter, men det skulle vara omständligt. Nu ska vi lära oss hur vi kan ta hänsyn till pumpasorten i vår modell!

## Kategoriska egenskaper

I en idealisk värld vill vi kunna förutsäga priser för olika pumpasorter med samma modell. Kolumnen `Variety` skiljer sig dock en del från kolumner som `Month`, eftersom den innehåller icke-numeriska värden. Sådana kolumner kallas **kategoriska**.

[![Maskininlärning för nybörjare – förutsägelser med kategoriska egenskaper och linjär regression](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Klicka på bilden ovan för en kort videoöversikt över hur kategoriska egenskaper används.

Här ser du hur medelpriset beror på sort:

<img alt="Average price by variety" src="../../../../translated_images/sv/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

För att ta hänsyn till sorten måste vi först omvandla den till numerisk form, det vill säga **koda** den. Det finns flera sätt att göra det på:

* Enkel **numerisk kodning** skapar en tabell över de olika sorterna och ersätter sedan sortnamnet med ett index i tabellen. Det här är inte den bästa idén för linjär regression, eftersom linjär regression använder indexets faktiska numeriska värde och lägger till det i resultatet multiplicerat med en koefficient. I vårt fall är sambandet mellan indexnumret och priset tydligt icke-linjärt, även om vi ser till att ordna indexen på ett visst sätt.
* **En-av-N-kodning** ersätter kolumnen `Variety` med fyra olika kolumner, en för varje sort. Varje kolumn innehåller `1` om motsvarande rad gäller en viss sort, och `0` annars. Det innebär att linjär regression får fyra koefficienter, en för varje pumpasort, som motsvarar sortens ”grundpris” (eller snarare ”tilläggspris”) för just den sorten.

Koden nedan visar hur vi kan använda en-av-N-kodning för en sort:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | SAGOSORT | MINIATYR | BLANDADE KULTURSORTER | PAJSORT
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

För att träna en linjär regression med en-av-N-kodad sort som indata behöver vi bara initiera `X` och `y` data på rätt sätt:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Resten av koden är densamma som den vi använde ovan för att träna en linjär regression. Om du provar den ser du att medelkvadratfelet är ungefär detsamma, men att vi får en mycket högre determinationskoefficient (~77%). För att få ännu träffsäkrare förutsägelser kan vi ta hänsyn till fler kategoriska egenskaper och även numeriska egenskaper, till exempel `Month` eller `DayOfYear`. För att få en enda stor egenskapsmatris kan vi använda `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Här tar vi också hänsyn till `City` och `Package` sort, vilket ger oss RMSE 2,84 (10.5%)och determinationskoefficienten 0,94!

## Sätta ihop allt

För att skapa den bästa modellen kan vi kombinera (en-av-N-kodade kategoriska data och numeriska data) från exemplet ovan med polynomregression. Här är hela koden för enkelhetens skull:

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

Det här bör ge oss den bästa determinationskoefficienten, nästan 97 %, och RMSE = 2,23 (~8 % prediktionsfel).

| Modell | RMSE | Determinationskoefficient |
|-------|-----|---------------|
| `DayOfYear` Linjär | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polynom | 2.73 (17.0%) | 0.08 |
| `Variety` Linjär | 5.24 (19.7%) | 0.77 |
| Linjär med alla egenskaper | 2.84 (10.5%) | 0.94 |
| Polynom med alla egenskaper | 2.23 (8.25%) | 0.97 |

🏆 Bra jobbat! Du har skapat fyra regressionsmodeller under en enda lektion och förbättrat modellens kvalitet till 97 %. I det sista avsnittet om regression får du lära dig om logistisk regression för att avgöra kategorier. 

---
## 🚀Utmaning

Testa flera olika variabler i den här anteckningsboken för att se hur korrelationen hänger ihop med modellens träffsäkerhet.

## [Kunskapstest efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Repetition och självstudier

I den här lektionen har vi lärt oss om linjär regression. Det finns andra viktiga typer av regression. Läs om metoderna Stepwise, Ridge, Lasso och Elasticnet. En bra kurs för att lära sig mer är [Stanfords kurs i statistisk inlärning](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Uppgift 

[Bygg en modell](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->