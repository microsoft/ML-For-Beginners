# Een regressiemodel bouwen met Scikit-learn: vier manieren van regressie

## Opmerking voor beginners

Lineaire regressie wordt gebruikt wanneer we een **numerieke waarde** (willen voorspellen, bijvoorbeeld de huizenprijs, temperatuur of verkoopcijfers).
De methode zoekt een rechte lijn die de relatie tussen de invoerkenmerken en de uitvoer zo goed mogelijk weergeeft.

In deze les richten we ons op het begrijpen van het concept voordat we meer geavanceerde regressietechnieken verkennen.
![Infographic over lineaire versus polynomiale regressie](../../../../translated_images/nl/linear-polynomial.5523c7cb6576ccab.webp)
> Infographic door [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Deze les is beschikbaar in R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Inleiding 

Tot nu toe heb je met voorbeeldgegevens uit de dataset met pompoenprijzen onderzocht wat regressie is. We gebruiken deze dataset gedurende de hele les. Je hebt de gegevens ook gevisualiseerd met Matplotlib.

Nu ben je klaar om dieper in regressie voor ML te duiken. Met visualisatie kun je gegevens beter begrijpen, maar de echte kracht van machine learning komt voort uit het _trainen van modellen_. Modellen worden getraind met historische gegevens om automatisch verbanden in de gegevens vast te leggen. Zo kun je uitkomsten voorspellen voor nieuwe gegevens die het model nog niet eerder heeft gezien.

In deze les leer je meer over twee soorten regressie: _eenvoudige lineaire regressie_ en _polynomiale regressie_, en over een deel van de wiskunde achter deze technieken. Met deze modellen kunnen we pompoenprijzen voorspellen op basis van verschillende invoergegevens. 

[![ML voor beginners - Lineaire regressie begrijpen](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Klik op de afbeelding hierboven voor een korte video over lineaire regressie.

> In dit lesprogramma gaan we uit van minimale wiskundige voorkennis en proberen we de stof toegankelijk te maken voor studenten uit andere vakgebieden. Let daarom op de opmerkingen, 🧮 uitlegkaders, diagrammen en andere hulpmiddelen die het begrip bevorderen.

### Vereiste voorkennis

Je bent inmiddels bekend met de structuur van de pompoengegevens die we onderzoeken. De gegevens zijn vooraf geladen en opgeschoond in het _notebook.ipynb_ bestand van deze les. In het bestand worden de pompoenprijzen per bushel weergegeven in een nieuw dataframe. Zorg ervoor dat je deze notebooks kunt uitvoeren in kernels in Visual Studio Code.

### Voorbereiding

Ter herinnering: je laadt deze gegevens in om er vragen over te stellen. 

- Wanneer kun je pompoenen het beste kopen? 
- Welke prijs kan ik verwachten voor een kist met miniatuurpompoenen?
- Moet ik ze kopen in manden van een halve bushel of in een doos van 1 1/9 bushel?
Laten we deze gegevens verder onderzoeken.

In de vorige les heb je een Pandas-dataframe gemaakt en gevuld met een deel van de oorspronkelijke dataset, waarbij je de prijzen hebt omgerekend naar prijzen per bushel. Daardoor kon je echter maar ongeveer 400 datapunten verzamelen, en alleen voor de herfstmaanden. 

Bekijk de gegevens die vooraf zijn geladen in het bijbehorende notebook van deze les. De gegevens zijn vooraf geladen en er is een eerste spreidingsdiagram gemaakt met de gegevens per maand. Misschien kunnen we de aard van de gegevens beter begrijpen door ze verder op te schonen.

## Een lineaire regressielijn

Zoals je in les 1 hebt geleerd, is het doel van een lineaire regressieoefening om een lijn te tekenen die:

- **Relaties tussen variabelen weergeeft**. De relatie tussen variabelen weergeeft
- **Voorspellingen doet**. Nauwkeurig voorspelt waar een nieuw datapunt ten opzichte van die lijn terechtkomt. 
 
Bij **kleinste-kwadratenregressie** wordt doorgaans dit soort lijn getrokken. De term "kleinste kwadraten" verwijst naar het proces waarbij de totale fout in ons model wordt geminimaliseerd. Voor elk datapunt meten we de verticale afstand (een residu genoemd) tussen het werkelijke punt en onze regressielijn.  

We kwadrateren deze afstanden om twee belangrijke redenen:  

1. **Grootte in plaats van richting:** We willen een fout van -5 hetzelfde behandelen als een fout van +5. Door te kwadrateren worden alle waarden positief.  

2. **Uitschieters zwaarder laten meewegen:** Door te kwadrateren tellen grotere fouten zwaarder mee, waardoor de lijn dichter bij verafgelegen punten blijft.  

Vervolgens tellen we al deze gekwadrateerde waarden bij elkaar op. We willen de specifieke lijn vinden waarvoor deze uiteindelijke som zo klein mogelijk is (de kleinst mogelijke waarde)—vandaar de naam "kleinste kwadraten".  

> **🧮 Laat de wiskunde zien** 
> 
> Deze lijn, de _best passende lijn_ kan worden uitgedrukt met [een vergelijking:](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` is de 'verklarende variabele'. `Y` is de 'afhankelijke variabele'. De helling van de lijn is `b` en `a` is het snijpunt met de y-as, dat verwijst naar de waarde van `Y` wanneer `X = 0`. 
>
>![de helling berekenen](../../../../translated_images/nl/slope.f3c9d5910ddbfcf9.webp)
>
> Bereken eerst de helling `b`. Infographic door [Jen Looper](https://twitter.com/jenlooper)
>
> Met andere woorden, met betrekking tot de oorspronkelijke vraag over onze pompoengegevens — "voorspel de prijs van een pompoen per bushel per maand" — `X` verwijst naar de prijs en `Y` verwijst naar de verkoopmaand. 
>
>![de vergelijking uitwerken](../../../../translated_images/nl/calculation.a209813050a1ddb1.webp)
>
> Bereken de waarde van Y. Als je ongeveer $4 betaalt, moet het april zijn! Infographic door [Jen Looper](https://twitter.com/jenlooper)
>
> De wiskundige berekening van de lijn moet de helling van de lijn bepalen, die ook afhankelijk is van het snijpunt, oftewel de positie van `Y` wanneer `X = 0`.
>
> Je kunt de berekeningsmethode voor deze waarden bekijken op de website [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Bezoek ook [deze kleinste-kwadraten-calculator](https://www.mathsisfun.com/data/least-squares-calculator.html) om te zien hoe de waarden van de getallen de lijn beïnvloeden.

## Correlatie

Een andere term die je moet begrijpen is de **correlatiecoëfficiënt** tussen de gegeven X- en Y-variabelen. Met een spreidingsdiagram kun je deze coëfficiënt snel visualiseren. Een diagram waarin de datapunten netjes op een lijn liggen, heeft een hoge correlatie. Liggen de datapunten verspreid over het hele diagram tussen X en Y, dan is de correlatie laag.

Een goed lineair regressiemodel heeft een hoge (dichter bij 1 dan bij 0) correlatiecoëfficiënt volgens de kleinste-kwadratenregressiemethode met een regressielijn.

✅ Voer het notebook bij deze les uit en bekijk het spreidingsdiagram van maand tegenover prijs. Lijkt er volgens jouw visuele beoordeling een hoge of lage correlatie te zijn tussen de maand en de prijs van pompoenen? Verandert dat als je een fijnmaziger maat gebruikt in plaats van `Month`, bijvoorbeeld *de dag van het jaar* (oftewel het aantal dagen sinds het begin van het jaar)?

In de onderstaande code gaan we ervan uit dat we de gegevens hebben opgeschoond en een dataframe hebben met de naam `new_pumpkins`, vergelijkbaar met het volgende:

ID | Maand | DagVanHetJaar | Soort | Stad | Verpakking | Lage prijs | Hoge prijs | Prijs
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/dozen van 9 bushel | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/dozen van 9 bushel | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/dozen van 9 bushel | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/dozen van 9 bushel | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/dozen van 9 bushel | 15.0 | 15.0 | 13.636364

> De code om de gegevens op te schonen is beschikbaar in [`notebook.ipynb`](notebook.ipynb). We hebben dezelfde opschoonstappen uitgevoerd als in de vorige les en de kolom `DayOfYear` berekend met de volgende expressie: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Nu je de wiskunde achter lineaire regressie begrijpt, gaan we een regressiemodel maken om te zien of we kunnen voorspellen welke verpakking pompoenen de beste prijs oplevert. Iemand die pompoenen koopt voor een feestelijke pompoenpluktuin wil deze informatie misschien gebruiken om de aankopen van pompoenverpakkingen voor de tuin te optimaliseren.

## Op zoek naar correlatie

[![ML voor beginners - Op zoek naar correlatie: de sleutel tot lineaire regressie](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Klik op de afbeelding hierboven voor een korte video over correlatie.

In de vorige les heb je waarschijnlijk gezien dat de gemiddelde prijs per maand er ongeveer zo uitziet:

<img alt="Average price by month" src="../../../../translated_images/nl/barchart.a833ea9194346d76.webp" width="50%"/>

Dit wijst op enige correlatie. We kunnen proberen een lineair regressiemodel te trainen om de relatie te voorspellen tussen `Month` en `Price`, of tussen `DayOfYear` en `Price`. Hier zie je het spreidingsdiagram van die laatste relatie:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/nl/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Laten we met de functie `corr` kijken of er een correlatie is:

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

De correlatie lijkt klein te zijn: -0,15 volgens `Month` en -0,17 volgens `DayOfYear`, maar er kan nog een andere belangrijke relatie zijn. Het lijkt erop dat er verschillende prijsclusters zijn die overeenkomen met verschillende pompoensoorten. Om deze hypothese te bevestigen, tekenen we elke pompoencategorie in een andere kleur. Door een parameter `ax` mee te geven aan de `scatter` plotfunctie kunnen we alle punten in dezelfde grafiek weergeven:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/nl/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Uit ons onderzoek blijkt dat de soort meer invloed heeft op de totale prijs dan de werkelijke verkoopdatum. Dat kunnen we zien in een staafdiagram:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/nl/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Laten we ons voorlopig alleen richten op één pompoensoort, de 'pie type', en kijken welk effect de datum heeft op de prijs:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/nl/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Als we nu de correlatie berekenen tussen `Price` en `DayOfYear` met de functie `corr` , krijgen we ongeveer `-0.27` — wat betekent dat het zinvol is om een voorspellend model te trainen.

> Voordat we een lineair regressiemodel trainen, is het belangrijk om te controleren of onze gegevens schoon zijn. Lineaire regressie werkt niet goed met ontbrekende waarden, dus is het verstandig om alle lege cellen te verwijderen:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Een andere aanpak is om de lege waarden te vullen met gemiddelde waarden uit de bijbehorende kolom.

## Eenvoudige lineaire regressie

[![ML voor beginners - Lineaire en polynomiale regressie met Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Klik op de afbeelding hierboven voor een korte video over lineaire en polynomiale regressie.

Voor het trainen van ons lineaire regressiemodel gebruiken we de bibliotheek **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

We beginnen met het scheiden van de invoerwaarden (kenmerken) en de verwachte uitvoer (label) in afzonderlijke numpy-arrays:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Houd er rekening mee dat we `reshape` op de invoergegevens moesten toepassen, zodat het pakket voor lineaire regressie deze correct kan verwerken. Lineaire regressie verwacht een 2D-array als invoer, waarbij elke rij van de array overeenkomt met een vector van invoerkenmerken. In ons geval hebben we maar één invoer, dus hebben we een array met vorm N&times;1 nodig, waarbij N de grootte van de dataset is.

Vervolgens moeten we de gegevens verdelen in een trainings- en testdataset, zodat we ons model na het trainen kunnen valideren:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Tot slot kost het trainen van het lineaire regressiemodel zelf maar twee regels code. We definiëren het object `LinearRegression` en passen het met de methode `fit` toe op onze gegevens:

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Het `LinearRegression` object na `fit`ten bevat alle regressiecoëfficiënten, die toegankelijk zijn via de `.coef_` eigenschap. In ons geval is er maar één coëfficiënt, die ongeveer `-0.017`zou moeten zijn. Dat betekent dat de prijzen in de loop van de tijd een beetje lijken te dalen, maar niet veel: ongeveer 2 cent per dag. We kunnen ook het snijpunt van de regressielijn met de Y-as ophalen met `lin_reg.intercept_` — dat zal ongeveer `21` zijn in ons geval, wat de prijs aan het begin van het jaar aangeeft.

Om te zien hoe nauwkeurig ons model is, kunnen we prijzen voorspellen met een testdataset en vervolgens meten hoe dicht onze voorspellingen bij de verwachte waarden liggen. Dit kan met de root mean square error (RMSE) -metriek, de wortel van het gemiddelde van alle gekwadrateerde verschillen tussen de verwachte en voorspelde waarden.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Onze fout lijkt ongeveer 2 punten te zijn, oftewel ~17%. Niet zo goed. Een andere indicator voor de kwaliteit van het model is de **determinatiecoëfficiënt**, die we als volgt kunnen berekenen:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Als de waarde 0 is, betekent dit dat het model geen rekening houdt met de invoergegevens en zich gedraagt als de *slechtste lineaire voorspeller*, wat simpelweg een gemiddelde van het resultaat is. Een waarde van 1 betekent dat we alle verwachte uitkomsten perfect kunnen voorspellen. In ons geval is de coëfficiënt ongeveer 0,06, wat vrij laag is.

We kunnen de testgegevens ook samen met de regressielijn uitzetten om beter te zien hoe regressie in ons geval werkt:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/nl/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polynomiale regressie

Een ander type lineaire regressie is polynomiale regressie. Soms bestaat er een lineair verband tussen variabelen — hoe groter de pompoen qua volume, hoe hoger de prijs — maar soms kunnen zulke verbanden niet worden weergegeven als een vlak of een rechte lijn. 

✅ Hier zijn [nog enkele voorbeelden](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) van gegevens waarvoor polynomiale regressie geschikt zou kunnen zijn

Bekijk het verband tussen Datum en Prijs nog eens. Lijkt het alsof deze spreidingsgrafiek per se met een rechte lijn moet worden geanalyseerd? Kunnen prijzen niet schommelen? In dat geval kun je polynomiale regressie proberen.

✅ Polynomen zijn wiskundige uitdrukkingen die uit een of meer variabelen en coëfficiënten kunnen bestaan

Polynomiale regressie maakt een gebogen lijn om niet-lineaire gegevens beter te benaderen. In ons geval kunnen we onze gegevens met een parabool benaderen als we een gekwadrateerde `DayOfYear` variabele aan de invoergegevens toevoegen. Die parabool heeft dan een minimum op een bepaald punt in het jaar.

Scikit-learn bevat een handige [pipeline-API](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) om verschillende stappen in de gegevensverwerking te combineren. Een **pipeline** is een keten van **schatters**. In ons geval maken we een pipeline die eerst polynomiale kenmerken aan ons model toevoegt en vervolgens de regressie traint:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Met `PolynomialFeatures(2)` geven we aan dat we alle polynomen van de tweede graad uit de invoergegevens willen opnemen. In ons geval betekent dat alleen `DayOfYear`<sup>2</sup>, maar met twee invoervariabelen X en Y worden X<sup>2</sup>, XY en Y<sup>2</sup>toegevoegd. Desgewenst kunnen we ook polynomen van een hogere graad gebruiken.

Pipelines kunnen op dezelfde manier worden gebruikt als het oorspronkelijke `LinearRegression` object; we kunnen de pipeline bijvoorbeeld `fit` en vervolgens `predict` gebruiken om de voorspellingen te verkrijgen:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Om de vloeiende benaderingscurve te tekenen, gebruiken we `np.linspace` om een gelijkmatig verdeeld bereik van invoerwaarden te maken, in plaats van rechtstreeks de ongeordende testgegevens uit te zetten (wat een zigzaglijn zou opleveren):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Hier zie je de grafiek met de testgegevens en de benaderingscurve:

<img alt="Polynomial regression" src="../../../../translated_images/nl/poly-results.ee587348f0f1f60b.webp" width="50%" />

Met polynomiale regressie krijgen we een iets lagere RMSE en een hogere determinatiecoëfficiënt, maar het verschil is niet significant. We moeten rekening houden met andere kenmerken!

> Je ziet dat de laagste pompoenprijzen ergens rond Halloween worden waargenomen. Hoe verklaar je dat? 

🎃 Gefeliciteerd, je hebt zojuist een model gemaakt waarmee je de prijs van pompoenen voor taart kunt voorspellen. Je kunt dezelfde procedure waarschijnlijk herhalen voor alle pompoensoorten, maar dat zou omslachtig zijn. Laten we nu leren hoe we de pompoensoort in ons model kunnen meenemen!

## Categorische kenmerken

In een ideale wereld willen we met hetzelfde model prijzen voor verschillende pompoensoorten kunnen voorspellen. De `Variety` kolom verschilt echter enigszins van kolommen zoals `Month`, omdat deze niet-numerieke waarden bevat. Zulke kolommen worden **categorisch**.

[![ML voor beginners - Voorspellingen van categorische kenmerken met lineaire regressie](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Klik op de afbeelding hierboven voor een korte video-uitleg over het gebruik van categorische kenmerken.

Hier zie je hoe de gemiddelde prijs afhangt van de pompoensoort:

<img alt="Average price by variety" src="../../../../translated_images/nl/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Om rekening te houden met de pompoensoort, moeten we die eerst omzetten naar een numerieke vorm, oftewel **coderen** . Dat kan op verschillende manieren:

* Eenvoudige **numerieke codering** maakt een tabel met de verschillende soorten en vervangt vervolgens de naam van de soort door een index in die tabel. Dit is geen goed idee voor lineaire regressie, omdat lineaire regressie de daadwerkelijke numerieke waarde van de index gebruikt en die, vermenigvuldigd met een bepaalde coëfficiënt, bij het resultaat optelt. In ons geval is het verband tussen het indexnummer en de prijs duidelijk niet-lineair, zelfs als we ervoor zorgen dat de indices in een bepaalde volgorde staan.
* **One-hotcodering** vervangt de `Variety` kolom door 4 verschillende kolommen, één voor elke pompoensoort. Elke kolom bevat `1` als de betreffende rij bij een bepaalde soort hoort, en `0` in alle andere gevallen. Dit betekent dat er vier coëfficiënten in de lineaire regressie komen, één voor elke pompoensoort, die elk de "startprijs" bepalen (of eigenlijk de "extra prijs") voor die specifieke soort.

De onderstaande code laat zien hoe we een pompoensoort one-hot kunnen coderen:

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

Om lineaire regressie te trainen met de one-hotgecodeerde pompoensoort als invoer, hoeven we alleen `X` te initialiseren en `y` de gegevens correct aan te leveren:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

De rest van de code is hetzelfde als hierboven voor het trainen van lineaire regressie. Als je de code uitvoert, zie je dat de gemiddelde kwadratische fout ongeveer hetzelfde is, maar dat we een veel hogere determinatiecoëfficiënt krijgen (~77%). Voor nog nauwkeurigere voorspellingen kunnen we rekening houden met meer categorische kenmerken en met numerieke kenmerken, zoals `Month` of `DayOfYear`. Om één grote array met kenmerken te maken, kunnen we `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Hier houden we ook rekening met `City` en `Package` type, wat een RMSE van 2,84 oplevert (10.5%)en een determinatiecoëfficiënt van 0,94!

## Alles samenbrengen

Voor het beste model kunnen we de gecombineerde (one-hotgecodeerde categorische en numerieke) gegevens uit het bovenstaande voorbeeld samen met polynomiale regressie gebruiken. Hieronder staat voor het gemak de volledige code:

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

Dit zou ons de hoogste determinatiecoëfficiënt moeten opleveren, bijna 97%, en een RMSE van 2,23 (~voorspellingsfout van 8%).

| Model | RMSE | Determinatiecoëfficiënt |
|-------|-----|---------------|
| `DayOfYear` Lineair | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polynomiaal | 2.73 (17.0%) | 0.08 |
| `Variety` Lineair | 5.24 (19.7%) | 0.77 |
| Lineair, alle kenmerken | 2.84 (10.5%) | 0.94 |
| Polynomiaal, alle kenmerken | 2.23 (8.25%) | 0.97 |

🏆 Goed gedaan! Je hebt in één les vier regressiemodellen gemaakt en de modelkwaliteit verbeterd tot 97%. In het laatste deel over regressie leer je over logistische regressie om categorieën te bepalen. 

---
## 🚀Uitdaging

Test verschillende variabelen in dit notebook om te zien hoe correlatie samenhangt met de nauwkeurigheid van het model.

## [Quiz na de les](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Herhaling en zelfstudie

In deze les hebben we lineaire regressie behandeld. Er zijn ook andere belangrijke soorten regressie. Lees meer over de technieken Stepwise, Ridge, Lasso en Elasticnet. Een goede cursus om hierover meer te leren is de [cursus Statistical Learning van Stanford](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Opdracht 

[Bouw een model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->