# Bygg en regresjonsmodell med Scikit-learn: regresjon på fire måter

## Merknad for nybegynnere

Lineær regresjon brukes når vi vil forutsi en **numerisk verdi** (for eksempel boligpris, temperatur eller salg).
Den fungerer ved å finne en rett linje som best representerer forholdet mellom inndatafunksjonene og resultatet.

I denne leksjonen fokuserer vi på å forstå konseptet før vi utforsker mer avanserte regresjonsteknikker.
![Infografikk om lineær regresjon kontra polynomregresjon](../../../../translated_images/no/linear-polynomial.5523c7cb6576ccab.webp)
> Infografikk av [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Denne leksjonen er tilgjengelig i R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Innledning 

Så langt har du utforsket hva regresjon er, ved hjelp av eksempeldata fra datasettet med priser på gresskar som vi skal bruke gjennom hele leksjonen. Du har også visualisert det ved hjelp av Matplotlib.

Nå er du klar til å gå dypere inn i regresjon for ML. Visualisering lar deg forstå data, men den virkelige kraften i maskinlæring kommer fra _trening av modeller_. Modeller trenes på historiske data for automatisk å fange opp avhengigheter i dataene. De gjør det mulig å forutsi resultater for nye data som modellen ikke har sett før.

I denne leksjonen lærer du mer om to typer regresjon: _grunnleggende lineær regresjon_ og _polynomregresjon_, samt noe av matematikken som ligger til grunn for disse teknikkene. Disse modellene lar oss forutsi gresskarpriser basert på ulike inndata. 

[![ML for nybegynnere – Forstå lineær regresjon](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Klikk på bildet ovenfor for en kort videooversikt over lineær regresjon.

> Gjennom hele dette læreplanopplegget forutsetter vi minimalt med forkunnskaper i matematikk, og forsøker å gjøre stoffet tilgjengelig for studenter fra andre fagområder. Se derfor etter merknader, 🧮-forklaringer, diagrammer og andre læringsverktøy som kan hjelpe deg med å forstå stoffet.

### Forutsetninger

Nå bør du være kjent med strukturen til gresskardataene vi undersøker. De er forhåndslastet og forhåndsrenset i leksjonens _notebook.ipynb_ fil. I filen vises prisen på gresskar per skjeppe i en ny dataramme. Sørg for at du kan kjøre disse notatbøkene i kjerner i Visual Studio Code.

### Forberedelse

Som en påminnelse: Du laster inn disse dataene for å stille spørsmål om dem. 

- Når er det best å kjøpe gresskar? 
- Hvilken pris kan jeg forvente for en eske med miniatyrgresskar?
- Bør jeg kjøpe dem i kurver på en halv skjeppe eller i en eske på 1 1/9 skjepper?
La oss undersøke disse dataene nærmere.

I forrige leksjon opprettet du en Pandas-dataramme og fylte den med en del av det opprinnelige datasettet, der prisene ble standardisert per skjeppe. Men ved å gjøre dette kunne du bare samle rundt 400 datapunkter, og bare for høstmånedene. 

Ta en titt på dataene som er forhåndslastet i notatboken som følger med denne leksjonen. Dataene er forhåndslastet, og et innledende spredningsdiagram viser data for månedene. Kanskje vi kan få litt mer innsikt i dataenes egenskaper ved å rense dem ytterligere.

## En lineær regresjonslinje

Som du lærte i leksjon 1, er målet med en lineær regresjonsoppgave å kunne tegne en linje for å:

- **Vise sammenhenger mellom variabler**. Vise forholdet mellom variabler
- **Gjøre prediksjoner**. Gjøre nøyaktige prediksjoner om hvor et nytt datapunkt vil ligge i forhold til denne linjen. 
 
Det er vanlig at **minste kvadraters regresjon** tegner denne typen linje. Uttrykket «minste kvadrater» viser til prosessen med å minimere den samlede feilen i modellen vår. For hvert datapunkt måler vi den vertikale avstanden (som kalles et residual) mellom det faktiske punktet og regresjonslinjen vår.  

Vi kvadrerer disse avstandene av to hovedgrunner:  

1. **Størrelse fremfor retning:** Vi vil behandle en feil på -5 på samme måte som en feil på +5. Kvadrering gjør alle verdiene positive.  

2. **Straff for avvikere:** Kvadrering gir større feil større vekt, slik at linjen tvinges nærmere punkter som ligger langt unna.  

Deretter legger vi sammen alle disse kvadrerte verdiene. Målet vårt er å finne den bestemte linjen der denne summen blir minst mulig (den lavest mulige verdien)– derav navnet «minste kvadrater».  

> **🧮 Vis meg matematikken** 
> 
> Denne linjen, som kalles _den best tilpassede linjen_ kan uttrykkes ved [en ligning](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` er «forklaringsvariabelen». `Y` er «den avhengige variabelen». Linjens stigningstall er `b` og `a` er y-skjæringspunktet, som viser verdien av `Y` når `X = 0`. 
>
>![beregn stigningstallet](../../../../translated_images/no/slope.f3c9d5910ddbfcf9.webp)
>
> Beregn først stigningstallet `b`. Infografikk av [Jen Looper](https://twitter.com/jenlooper)
>
> Med andre ord, med utgangspunkt i det opprinnelige spørsmålet om gresskardataene våre: «forutsi prisen på et gresskar per skjeppe etter måned», `X` viser til prisen, og `Y` viser til salgsmåneden. 
>
>![fullfør ligningen](../../../../translated_images/no/calculation.a209813050a1ddb1.webp)
>
> Beregn verdien av Y. Hvis du betaler omtrent $4, må det være april! Infografikk av [Jen Looper](https://twitter.com/jenlooper)
>
> Matematikken som beregner linjen, må vise linjens stigningstall, som også avhenger av skjæringspunktet, eller hvor `Y` befinner seg når `X = 0`.
>
> Du kan se beregningsmetoden for disse verdiene på nettstedet [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Besøk også [denne minste kvadraters-kalkulatoren](https://www.mathsisfun.com/data/least-squares-calculator.html) for å se hvordan tallverdiene påvirker linjen.

## Korrelasjon

Et annet begrep du bør forstå, er **korrelasjonskoeffisienten** mellom de angitte X- og Y-variablene. Med et spredningsdiagram kan du raskt visualisere denne koeffisienten. Et plott der datapunktene ligger spredt langs en tydelig linje, har høy korrelasjon, mens et plott der datapunktene ligger spredt overalt mellom X og Y, har lav korrelasjon.

En god lineær regresjonsmodell vil ha en høy (nærmere 1 enn 0) korrelasjonskoeffisient ved bruk av minste kvadraters regresjonsmetode med en regresjonslinje.

✅ Kjør notatboken som følger med denne leksjonen, og se på spredningsdiagrammet for måned og pris. Ser sammenhengen mellom måned og pris for gresskarsalg ut til å ha høy eller lav korrelasjon, basert på din visuelle tolkning av spredningsdiagrammet? Endrer dette seg hvis du bruker et mer detaljert mål i stedet for `Month`, for eksempel *dag i året* (det vil si antall dager siden årets begynnelse)?

I koden nedenfor antar vi at vi har renset dataene og fått en dataramme kalt `new_pumpkins`, som ligner på følgende:

ID | Måned | DagIÅret | Sort | By | Pakke | Laveste pris | Høyeste pris | Pris
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364

> Koden for å rense dataene er tilgjengelig i [`notebook.ipynb`](notebook.ipynb). Vi har utført de samme rensetrinnene som i forrige leksjon, og beregnet `DayOfYear` kolonnen ved hjelp av følgende uttrykk: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Nå som du forstår matematikken bak lineær regresjon, kan vi lage en regresjonsmodell for å se om vi kan forutsi hvilken gresskarpakke som vil ha den beste prisen. Noen som kjøper gresskar til en gresskaråker for høytiden, kan ha nytte av denne informasjonen for å optimalisere innkjøpene av gresskarpakker til åkeren.

## På jakt etter korrelasjon

[![ML for nybegynnere – På jakt etter korrelasjon: Nøkkelen til lineær regresjon](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Klikk på bildet ovenfor for en kort videooversikt over korrelasjon.

Fra forrige leksjon har du sannsynligvis sett at gjennomsnittsprisen for ulike måneder ser slik ut:

<img alt="Average price by month" src="../../../../translated_images/no/barchart.a833ea9194346d76.webp" width="50%"/>

Dette tyder på at det kan være en korrelasjon, og vi kan prøve å trene en lineær regresjonsmodell for å forutsi forholdet mellom `Month` og `Price`, eller mellom `DayOfYear` og `Price`. Her er spredningsdiagrammet som viser det sistnevnte forholdet:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/no/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

La oss se om det er en korrelasjon ved hjelp av funksjonen `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Korrelasjonen ser ut til å være ganske liten, -0.15 målt med `Month` og -0.17 målt med `DayOfYear`, men det kan finnes en annen viktig sammenheng. Det ser ut til å være ulike prisklynger som tilsvarer ulike gresskarsorter. For å bekrefte denne hypotesen kan vi plotte hver gresskarkategori med en egen farge. Ved å sende en `ax` parameter til `scatter` plottefunksjonen kan vi plotte alle punktene i samme diagram:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/no/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Undersøkelsen vår tyder på at sorten påvirker den samlede prisen mer enn den faktiske salgsdatoen. Dette kan vi se i et stolpediagram:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/no/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

La oss foreløpig bare fokusere på én gresskarsort, «pie type», og se hvilken effekt datoen har på prisen:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/no/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Hvis vi nå beregner korrelasjonen mellom `Price` og `DayOfYear` ved hjelp av funksjonen `corr` , får vi noe slikt som `-0.27` – noe som betyr at det gir mening å trene en prediksjonsmodell.

> Før vi trener en lineær regresjonsmodell, er det viktig å sørge for at dataene våre er rene. Lineær regresjon fungerer dårlig med manglende verdier, så det er fornuftig å fjerne alle tomme celler:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

En annen tilnærming er å fylle de tomme verdiene med gjennomsnittsverdier fra den tilsvarende kolonnen.

## Enkel lineær regresjon

[![ML for nybegynnere – Lineær regresjon og polynomregresjon med Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Klikk på bildet ovenfor for en kort videooversikt over lineær regresjon og polynomregresjon.

For å trene den lineære regresjonsmodellen vår bruker vi **Scikit-learn** biblioteket.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Vi begynner med å skille inndataene (funksjoner) og det forventede resultatet (etikett) i separate numpy-matriser:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Merk at vi måtte utføre `reshape` på inndataene for at pakken for lineær regresjon skulle forstå dem riktig. Lineær regresjon forventer en 2D-matrise som inndata, der hver rad i matrisen tilsvarer en vektor med inndatafunksjoner. I vårt tilfelle trenger vi, siden vi bare har én inndata, en matrise med formen N&times;1, der N er størrelsen på datasettet.

Deretter må vi dele dataene inn i trenings- og testdatasett, slik at vi kan validere modellen etter treningen:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Til slutt tar det bare to kodelinjer å trene selve den lineære regresjonsmodellen. Vi definerer objektet `LinearRegression` og tilpasser det til dataene våre ved hjelp av metoden `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Objektet `LinearRegression` etter `fit`-tilpasningen inneholder alle koeffisientene i regresjonen, som kan hentes ved hjelp av `.coef_` egenskapen. I vårt tilfelle er det bare én koeffisient, som bør være omtrent `-0.017`. Det betyr at prisene ser ut til å falle litt over tid, men ikke mye – omtrent 2 cent per dag. Vi kan også hente skjæringspunktet mellom regresjonen og Y-aksen ved hjelp av `lin_reg.intercept_` – det vil være omtrent `21` i vårt tilfelle, noe som angir prisen ved begynnelsen av året.

For å se hvor nøyaktig modellen vår er, kan vi forutsi priser for et testdatasett og deretter måle hvor nær forutsigelsene våre er de forventede verdiene. Dette kan gjøres ved hjelp av rotmiddelkvadratfeil (RMSE) -målet, som er kvadratroten av gjennomsnittet av alle de kvadrerte forskjellene mellom forventede og forutsagte verdier.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Feilen ser ut til å være omtrent 2 poeng, altså ~17 %. Ikke så bra. En annen indikator på modellkvalitet er **determinasjonskoeffisienten**, som kan beregnes slik:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Hvis verdien er 0, betyr det at modellen ikke tar hensyn til inndataene og fungerer som den *dårligste lineære prediktoren*, som ganske enkelt er en gjennomsnittsverdi av resultatet. Verdien 1 betyr at vi kan forutsi alle forventede utdata helt nøyaktig. I vårt tilfelle er koeffisienten omtrent 0,06, som er ganske lavt.

Vi kan også tegne testdataene sammen med regresjonslinjen for å se tydeligere hvordan regresjon fungerer i vårt tilfelle:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/no/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polynomregresjon

En annen type lineær regresjon er polynomregresjon. Noen ganger er det et lineært forhold mellom variabler – jo større gresskaret er i volum, desto høyere er prisen – men noen ganger kan ikke disse forholdene fremstilles som et plan eller en rett linje. 

✅ Her er [flere eksempler](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) på data som kan egne seg for polynomregresjon

Ta en ny titt på forholdet mellom dato og pris. Ser det ut til at dette spredningsdiagrammet nødvendigvis bør analyseres med en rett linje? Kan ikke prisene svinge? I så fall kan du prøve polynomregresjon.

✅ Polynomuttrykk er matematiske uttrykk som kan bestå av én eller flere variabler og koeffisienter

Polynomregresjon lager en buet linje som passer bedre til ikke-lineære data. I vårt tilfelle vil vi, hvis vi inkluderer en kvadrert `DayOfYear` variabel i inndataene, kunne tilpasse dataene våre til en parabel, som har et minimum på et bestemt tidspunkt i løpet av året.

Scikit-learn har et nyttig [pipeline-API](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) for å kombinere ulike trinn i databehandlingen. En **pipeline** er en kjede av **estimatorer**. I vårt tilfelle lager vi en pipeline som først legger til polynomfunksjoner i modellen vår, og deretter trener regresjonen:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Ved å bruke `PolynomialFeatures(2)` betyr det at vi inkluderer alle andregradspolynomer fra inndataene. I vårt tilfelle betyr det bare `DayOfYear`<sup>2</sup>, men med to inndatavariabler X og Y vil dette legge til X<sup>2</sup>, XY og Y<sup>2</sup>. Vi kan også bruke polynomer av høyere grad hvis vi ønsker det.

Pipelines kan brukes på samme måte som det opprinnelige `LinearRegression` objektet, det vil si at vi kan `fit` pipelinen og deretter bruke `predict` for å hente forutsigelsesresultatene:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

For å tegne den glatte tilnærmingskurven bruker vi `np.linspace` til å lage et jevnt område med inndataverdier, i stedet for å tegne direkte på de usorterte testdataene (som ville gitt en sikksakklinje):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Her er grafen som viser testdataene og tilnærmingskurven:

<img alt="Polynomial regression" src="../../../../translated_images/no/poly-results.ee587348f0f1f60b.webp" width="50%" />

Ved å bruke polynomregresjon kan vi få litt lavere RMSE og høyere determinasjonskoeffisient, men forbedringen er ikke betydelig. Vi må ta hensyn til flere egenskaper!

> Du kan se at de laveste gresskarprisene observeres en gang rundt Halloween. Hvordan kan du forklare det? 

🎃 Gratulerer! Du har nettopp laget en modell som kan bidra til å forutsi prisen på gresskar til pai. Du kan sannsynligvis gjenta den samme framgangsmåten for alle gresskarsortene, men det ville vært tungvint. La oss nå lære hvordan vi kan ta hensyn til gresskarsorten i modellen vår!

## Kategoriske egenskaper

I en ideell verden ønsker vi å kunne forutsi priser for ulike gresskarsorter med samme modell. Kolonnen `Variety` er imidlertid litt annerledes enn kolonner som `Month`, fordi den inneholder ikke-numeriske verdier. Slike kolonner kalles **kategoriske**.

[![ML for nybegynnere – forutsigelser med kategoriske egenskaper og lineær regresjon](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Klikk på bildet ovenfor for en kort videooversikt over bruk av kategoriske egenskaper.

Her kan du se hvordan gjennomsnittsprisen avhenger av sorten:

<img alt="Average price by variety" src="../../../../translated_images/no/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

For å ta hensyn til sorten må vi først konvertere den til numerisk form, eller **kode** den. Det finnes flere måter å gjøre dette på:

* Enkel **numerisk koding** lager en tabell over de ulike sortene og erstatter deretter sortens navn med en indeks i tabellen. Dette er ikke den beste ideen for lineær regresjon, fordi lineær regresjon bruker den faktiske numeriske indeksverdien og legger den til resultatet, multiplisert med en koeffisient. I vårt tilfelle er forholdet mellom indeksnummeret og prisen tydelig ikke-lineært, selv om vi sørger for at indeksene er ordnet på en bestemt måte.
* **One-hot-koding** erstatter kolonnen `Variety` med fire ulike kolonner, én for hver sort. Hver kolonne inneholder `1` hvis den tilsvarende raden tilhører en bestemt sort, og `0` ellers. Det betyr at det blir fire koeffisienter i den lineære regresjonen, én for hver gresskarsort, som angir «startprisen» (eller rettere sagt «tilleggsprisen») for den aktuelle sorten.

Koden nedenfor viser hvordan vi kan bruke one-hot-koding på en sort:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | FAIRYTALE | MINIATURE | MIXED HEIRLOOM VARIETIES | PIE TYPE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

For å trene lineær regresjon med en one-hot-kodet sort som inndata trenger vi bare å initialisere `X` og `y` dataene riktig:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Resten av koden er den samme som vi brukte ovenfor til å trene lineær regresjon. Hvis du prøver den, vil du se at gjennomsnittlig kvadratfeil er omtrent den samme, men at vi får en mye høyere determinasjonskoeffisient (~77%). For å få enda mer nøyaktige forutsigelser kan vi ta hensyn til flere kategoriske egenskaper, samt numeriske egenskaper som `Month` eller `DayOfYear`. For å få én stor egenskapsmatrise kan vi bruke `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Her tar vi også hensyn til `City` og `Package` type, noe som gir oss RMSE på 2,84 (10.5%)og en determinasjonskoeffisient på 0,94!

## Alt samlet

For å lage den beste modellen kan vi bruke en kombinasjon av (one-hot-kodede kategoriske data og numeriske data) fra eksemplet ovenfor sammen med polynomregresjon. Her er hele koden, så du slipper å lete:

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

Dette bør gi oss den beste determinasjonskoeffisienten, på nesten 97 %, og RMSE = 2,23 (~8 % prediksjonsfeil).

| Modell | RMSE | Determinasjonskoeffisient |
|-------|-----|---------------|
| `DayOfYear` Lineær | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polynom | 2.73 (17.0%) | 0.08 |
| `Variety` Lineær | 5.24 (19.7%) | 0.77 |
| Lineær, alle egenskaper | 2.84 (10.5%) | 0.94 |
| Polynom, alle egenskaper | 2.23 (8.25%) | 0.97 |

🏆 Godt jobbet! Du har laget fire regresjonsmodeller i én leksjon og forbedret modellkvaliteten til 97 %. I den siste delen om regresjon skal du lære om logistisk regresjon for å bestemme kategorier. 

---
## 🚀Utfordring

Test flere ulike variabler i denne notatboken for å se hvordan korrelasjon henger sammen med modellens nøyaktighet.

## [Quiz etter forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Repetisjon og selvstudium

I denne leksjonen lærte vi om lineær regresjon. Det finnes andre viktige typer regresjon. Les om teknikkene Stepwise, Ridge, Lasso og Elasticnet. Et godt kurs for å lære mer er [Stanford-kurset i statistisk læring](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Oppgave 

[Bygg en modell](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->