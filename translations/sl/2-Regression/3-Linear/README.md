# Ustvarite regresijski model s Scikit-learn: regresija na štiri načine

## Opomba za začetnike

Linearna regresija se uporablja, kadar želimo napovedati **številsko vrednost** (na primer ceno hiše, temperaturo ali prodajo).
Deluje tako, da poišče premico, ki najbolje predstavlja razmerje med vhodnimi značilkami in izhodom.

V tej lekciji se osredotočamo na razumevanje koncepta, preden raziščemo naprednejše regresijske tehnike.
![Infografika o linearni in polinomski regresiji](../../../../translated_images/sl/linear-polynomial.5523c7cb6576ccab.webp)
> Infografiko je pripravil [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Kviz pred lekcijo](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Ta lekcija je na voljo v jeziku R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Uvod 

Doslej ste na vzorčnih podatkih iz nabora podatkov o cenah buč, ki ga bomo uporabljali v celotni lekciji, raziskali, kaj je regresija. Podatke ste tudi vizualizirali z uporabo Matplotlib.

Zdaj ste pripravljeni na poglobljeno raziskovanje regresije v strojnem učenju. Vizualizacija vam pomaga razumeti podatke, prava moč strojnega učenja pa izhaja iz _učenja modelov_. Modeli se učijo na podlagi zgodovinskih podatkov, da samodejno zajamejo odvisnosti med podatki. Omogočajo vam napovedovanje rezultatov za nove podatke, ki jih model še ni videl.

V tej lekciji boste izvedeli več o dveh vrstah regresije: _osnovni linearni regresiji_ in _polinomski regresiji_, ter nekaj matematike, na kateri temeljijo te tehnike. S temi modeli bomo lahko napovedovali cene buč glede na različne vhodne podatke. 

[![Strojno učenje za začetnike – razumevanje linearne regresije](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Kliknite zgornjo sliko za kratek video pregled linearne regresije.

> V tem učnem načrtu predpostavljamo minimalno matematično predznanje in si prizadevamo snov približati študentom z drugih področij, zato bodite pozorni na opombe, 🧮 matematične poudarke, diagrame in druga učna orodja, ki vam bodo pomagala pri razumevanju.

### Predpogoji

Zgradbo podatkov o bučah, ki jih preučujemo, bi morali že poznati. Vnaprej so naloženi in očiščeni v datoteki _notebook.ipynb_ V datoteki je cena buč prikazana na bušel v novem podatkovnem okviru. Poskrbite, da boste te zvezke lahko izvajali v jedrih Visual Studio Code.

### Priprava

Naj vas spomnimo: te podatke nalagate zato, da bi jim zastavili vprašanja. 

- Kdaj je najboljši čas za nakup buč? 
- Kakšno ceno lahko pričakujem za zaboj miniaturnih buč?
- Naj jih kupim v košarah po pol bušela ali v zaboju za 1 1/9 bušela?
Nadaljujmo z raziskovanjem teh podatkov.

V prejšnji lekciji ste ustvarili podatkovni okvir Pandas in ga napolnili z delom izvirnega nabora podatkov, pri čemer ste cene poenotili na bušel. Vendar ste tako zbrali le približno 400 podatkovnih točk in to samo za jesenske mesece. 

Oglejte si podatke, ki smo jih vnaprej naložili v priloženi zvezek te lekcije. Podatki so naloženi, začetni razsevni diagram pa prikazuje podatke po mesecih. Morda bomo lahko o naravi podatkov izvedeli nekoliko več, če jih bomo še dodatno očistili.

## Premica linearne regresije

Kot ste izvedeli v 1. lekciji, je cilj linearne regresije narisati premico, ki bo:

- **Prikazala razmerja med spremenljivkami**. Prikazala razmerje med spremenljivkami
- **Omogočila napovedi**. Omogočila natančno napoved, kje bi se nova podatkovna točka nahajala glede na to premico. 
 
Za risanje takšne premice se običajno uporablja **regresija najmanjših kvadratov** Izraz »najmanjši kvadrati« se nanaša na postopek zmanjševanja skupne napake v našem modelu. Za vsako podatkovno točko izmerimo navpično razdaljo (imenovano ostanek) med dejansko točko in našo regresijsko premico.  

Te razdalje kvadriramo iz dveh glavnih razlogov:  

1. **Velikost namesto predznaka:** Napako -5 želimo obravnavati enako kot napako +5. S kvadriranjem postanejo vse vrednosti pozitivne.  

2. **Kaznovanje osamelcev:** S kvadriranjem večjim napakam pripišemo večjo težo, zato se premica bolj približa oddaljenim točkam.  

Nato seštejemo vse te kvadrirane vrednosti. Naš cilj je poiskati premico, pri kateri je ta končna vsota najmanjša (najmanjša možna vrednost)— od tod ime »najmanjši kvadrati«.  

> **🧮 Pokažimo matematiko** 
> 
> To premico, imenovano _premica najboljšega prileganja_ lahko izrazimo z [enačbo](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` je »pojasnjevalna spremenljivka«. `Y` je »odvisna spremenljivka«. Naklon premice je `b` in `a` je presečišče z osjo y, ki označuje vrednost spremenljivke `Y` ko je `X = 0`. 
>
>![izračunajte naklon](../../../../translated_images/sl/slope.f3c9d5910ddbfcf9.webp)
>
> Najprej izračunajte naklon `b`. Infografiko je pripravil [Jen Looper](https://twitter.com/jenlooper)
>
> Z drugimi besedami, glede na prvotno vprašanje o naših podatkih o bučah: »napovej ceno buče na bušel glede na mesec« `X` bi pomenilo ceno, `Y` pa mesec prodaje. 
>
>![dokončajte enačbo](../../../../translated_images/sl/calculation.a209813050a1ddb1.webp)
>
> Izračunajte vrednost Y. Če plačate približno $4, mora biti april! Infografiko je pripravil [Jen Looper](https://twitter.com/jenlooper)
>
> Matematika, s katero izračunamo premico, mora prikazati njen naklon, ki je odvisen tudi od presečišča oziroma od tega, kje se nahaja vrednost `Y` ko je vrednost `X = 0`.
>
> Postopek izračuna teh vrednosti si lahko ogledate na spletnem mestu [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) Obiščite tudi [ta kalkulator najmanjših kvadratov](https://www.mathsisfun.com/data/least-squares-calculator.html) in si oglejte, kako vrednosti števil vplivajo na premico.

## Korelacija

Še en izraz, ki ga moramo razumeti, je **korelacijski koeficient** med podanima spremenljivkama X in Y. S pomočjo razsevnega diagrama lahko ta koeficient hitro vizualizirate. Diagram s podatkovnimi točkami, razporejenimi v lepo premico, kaže visoko korelacijo, medtem ko diagram s točkami, razpršenimi vsepovsod med X in Y, kaže nizko korelacijo.

Dober model linearne regresije bo imel visok (bližje 1 kot 0) korelacijski koeficient pri uporabi metode najmanjših kvadratov z regresijsko premico.

✅ Zaženite zvezek, priložen tej lekciji, in si oglejte razsevni diagram meseca in cene. Ali se vam glede na vizualno presojo zdi, da je korelacija med mesecem in ceno buč visoka ali nizka? Se to spremeni, če namesto `Month`uporabite natančnejšo mero, npr. *dan v letu* (tj. število dni od začetka leta)?

V spodnji kodi predpostavimo, da smo podatke očistili in dobili podatkovni okvir z imenom `new_pumpkins`, podoben naslednjemu:

ID | Month | DayOfYear | Variety | City | Package | Low Price | High Price | Price
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364

> Koda za čiščenje podatkov je na voljo v datoteki [`notebook.ipynb`](notebook.ipynb). Izvedli smo enake korake čiščenja kot v prejšnji lekciji in izračunali stolpec `DayOfYear` z naslednjim izrazom: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Zdaj, ko razumete matematiko za linearno regresijo, ustvarimo regresijski model in preverimo, ali lahko napovemo, kateri paket buč bo imel najboljšo ceno. Nekdo, ki kupuje buče za praznično bučno gredo, bi lahko te informacije uporabil za optimizacijo nakupa paketov buč za svojo gredo.

## Iskanje korelacije

[![Strojno učenje za začetnike – iskanje korelacije: ključ do linearne regresije](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Kliknite zgornjo sliko za kratek video pregled korelacije.

Iz prejšnje lekcije ste verjetno opazili, da je povprečna cena v različnih mesecih videti takole:

<img alt="Average price by month" src="../../../../translated_images/sl/barchart.a833ea9194346d76.webp" width="50%"/>

To nakazuje, da bi lahko obstajala korelacija, zato lahko poskusimo učiti model linearne regresije za napoved razmerja med `Month` in `Price`oziroma med `DayOfYear` in `Price`. Tukaj je razsevni diagram, ki prikazuje drugo razmerje:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/sl/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Preverimo, ali obstaja korelacija, z uporabo funkcije `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Zdi se, da je korelacija precej majhna: -0,15 glede na `Month` in -0,17 glede na `DayOfYear`, vendar morda obstaja še eno pomembno razmerje. Videti je, da so cene razvrščene v različne gruče glede na sorto buč. To domnevo preverimo tako, da vsako kategorijo buč prikažemo z drugo barvo. Če podamo parameter `ax` funkciji `scatter` , lahko vse točke narišemo na isti graf:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/sl/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Naša raziskava kaže, da sorta bolj vpliva na skupno ceno kot dejanski datum prodaje. To lahko vidimo na stolpčnem diagramu:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/sl/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Za zdaj se osredotočimo samo na eno sorto buč, »buče za pite«, in preverimo, kako datum vpliva na ceno:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/sl/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Če zdaj izračunamo korelacijo med `Price` in `DayOfYear` s funkcijo `corr` , bomo dobili nekaj takega `-0.27` — kar pomeni, da je smiselno učiti napovedni model.

> Pred učenjem modela linearne regresije je pomembno zagotoviti, da so naši podatki čisti. Linearna regresija ne deluje dobro z manjkajočimi vrednostmi, zato je smiselno odstraniti vse prazne celice:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Drug pristop bi bil, da prazne vrednosti nadomestimo s povprečnimi vrednostmi iz ustreznega stolpca.

## Preprosta linearna regresija

[![Strojno učenje za začetnike – linearna in polinomska regresija s Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Kliknite zgornjo sliko za kratek video pregled linearne in polinomske regresije.

Za učenje modela linearne regresije bomo uporabili knjižnico **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Začnemo tako, da vhodne vrednosti razdelimo na (značilke) in pričakovani izhod, imenovan (oznaka) , ter jih shranimo v ločena polja numpy:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Upoštevajte, da smo morali na vhodnih podatkih izvesti `reshape` , da jih je paket za linearno regresijo pravilno razumel. Linearna regresija kot vhod pričakuje 2D-polje, v katerem vsaka vrstica ustreza vektorju vhodnih značilk. Ker imamo v našem primeru samo en vhod, potrebujemo polje oblike N&times;1, kjer je N velikost nabora podatkov.

Nato moramo podatke razdeliti na učne in testne nabore, da lahko po učenju preverimo naš model:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Nazadnje za učenje samega modela linearne regresije potrebujemo le dve vrstici kode. Določimo objekt `LinearRegression` in ga prilagodimo našim podatkom z uporabo metode `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Objekt `LinearRegression` po `fit`vsebuje vse koeficiente regresije, do katerih lahko dostopamo z uporabo `.coef_` lastnosti. V našem primeru je na voljo samo en koeficient, ki bi moral biti približno `-0.017`. To pomeni, da se zdi, da cene sčasoma nekoliko padajo, vendar ne veliko – približno 2 centa na dan. Dostopamo lahko tudi do presečišča regresijske premice z osjo Y z uporabo `lin_reg.intercept_` – njegova vrednost bo približno `21` v našem primeru, kar pomeni ceno na začetku leta.

Da ugotovimo, kako natančen je naš model, lahko napovemo cene v testnem naboru podatkov in nato izmerimo, kako blizu so naše napovedi pričakovanim vrednostim. To lahko naredimo z metriko korena povprečne kvadratne napake (RMSE) , ki je kvadratni koren povprečja vseh kvadratov razlik med pričakovano in napovedano vrednostjo.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Naša napaka je približno 2 točki, kar je ~17 %. Ni ravno dobro. Drug kazalnik kakovosti modela je **determinacijski koeficient**, , ki ga lahko dobimo takole:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Če je vrednost 0, to pomeni, da model ne upošteva vhodnih podatkov in deluje kot *najslabši linearni napovedovalnik*, , ki je preprosto povprečna vrednost rezultata. Vrednost 1 pomeni, da lahko popolnoma natančno napovemo vse pričakovane izhode. V našem primeru je koeficient približno 0,06, kar je precej nizko.

Testne podatke lahko skupaj z regresijsko premico prikažemo tudi na grafu, da bolje vidimo, kako regresija deluje v našem primeru:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/sl/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polinomska regresija

Druga vrsta linearne regresije je polinomska regresija. Včasih med spremenljivkami obstaja linearna povezava – večja kot je prostornina buče, višja je cena –, včasih pa teh povezav ni mogoče prikazati kot ravnino ali premico. 

✅ Tukaj je [še nekaj primerov](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) podatkov, pri katerih bi lahko uporabili polinomsko regresijo

Znova si oglejmo povezavo med datumom in ceno. Se zdi, da je treba ta raztreseni diagram nujno analizirati s premico? Ali cene ne morejo nihati? V tem primeru lahko poskusite s polinomsko regresijo.

✅ Polinomi so matematični izrazi, ki lahko vsebujejo eno ali več spremenljivk in koeficientov

Polinomska regresija ustvari ukrivljeno črto, ki se bolje prilega nelinearnim podatkom. V našem primeru lahko podatke prilagodimo parabolični krivulji, ki bo imela minimum na določeni točki v letu, če v vhodne podatke vključimo kvadrirano `DayOfYear` spremenljivko.

Scikit-learn vključuje uporabno [API za cevovode](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) za združevanje različnih korakov obdelave podatkov. Cevovod **je zaporedje** ocenjevalnikov **za združevanje različnih korakov obdelave podatkov.**. V našem primeru bomo ustvarili cevovod, ki bo modelu najprej dodal polinomske značilke, nato pa izvedel regresijo:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Z uporabo `PolynomialFeatures(2)` bomo vključili vse polinome druge stopnje iz vhodnih podatkov. V našem primeru bo to pomenilo samo `DayOfYear`<sup>2</sup>, pri dveh vhodnih spremenljivkah X in Y pa bodo dodani X<sup>2</sup>, XY in Y<sup>2</sup>. Po želji lahko uporabimo tudi polinome višje stopnje.

Cevovode lahko uporabljamo enako kot izvirni objekt `LinearRegression` , tj. lahko `fit` cevovod in nato uporabimo `predict` za pridobitev rezultatov napovedi:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Za izris gladke aproksimacijske krivulje uporabimo `np.linspace` za ustvarjanje enakomernega razpona vhodnih vrednosti, namesto da bi graf risali neposredno na neurejenih testnih podatkih (, kar bi ustvarilo cikcakasto črto):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Tukaj je graf s testnimi podatki in aproksimacijsko krivuljo:

<img alt="Polynomial regression" src="../../../../translated_images/sl/poly-results.ee587348f0f1f60b.webp" width="50%" />

S polinomsko regresijo lahko dosežemo nekoliko nižjo vrednost RMSE in višji determinacijski koeficient, vendar se vrednosti ne izboljšajo bistveno. Upoštevati moramo še druge značilke!

> Vidite lahko, da so najnižje cene buč nekje okoli noči čarovnic. Kako si to razlagate? 

🎃 Čestitamo, ustvarili ste model, ki lahko pomaga napovedati ceno buč za pite. Isti postopek lahko verjetno ponovite za vse vrste buč, vendar bi bilo to zamudno. Zdaj se naučimo, kako v modelu upoštevati sorto buče!

## Kategorične značilke

V idealnem primeru bi želeli z istim modelom napovedovati cene različnih sort buč. Vendar se stolpec `Variety` nekoliko razlikuje od stolpcev, kot je `Month`, saj vsebuje neštevilske vrednosti. Takšni stolpci se imenujejo **kategorični**.

[![Strojno učenje za začetnike – napovedovanje kategoričnih značilk z linearno regresijo](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Kliknite zgornjo sliko za kratek pregled uporabe kategoričnih značilk.

Tukaj lahko vidite, kako je povprečna cena odvisna od sorte:

<img alt="Average price by variety" src="../../../../translated_images/sl/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Če želimo upoštevati sorto, jo moramo najprej pretvoriti v številsko obliko oziroma jo **kodirati** . To lahko naredimo na več načinov:

* Preprosto **številsko kodiranje** ustvari tabelo različnih sort, nato pa ime sorte zamenja z indeksom v tej tabeli. To ni najboljša zamisel za linearno regresijo, saj linearna regresija uporabi dejansko številsko vrednost indeksa in jo pomnoži s koeficientom, nato pa prišteje rezultatu. V našem primeru je povezava med številko indeksa in ceno očitno nelinearna, tudi če poskrbimo, da so indeksi razvrščeni na določen način.
* **Eno-vroče kodiranje** bo stolpec `Variety` nadomestilo s 4 različnimi stolpci, po enim za vsako sorto. Vsak stolpec bo vseboval vrednost `1` če vrstica ustreza določeni sorti, in vrednost `0` sicer. To pomeni, da bo linearna regresija imela štiri koeficiente, po enega za vsako sorto buč, ki bodo določali »začetno ceno« (ali bolje rečeno »dodatno ceno«) za posamezno sorto.

Spodnja koda prikazuje, kako lahko sorto kodiramo z metodo eno-vroče:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | PRAVLJIČNA | MINIATURNA | MEŠANE DEDIŠČINSKE SORTE | ZA PITE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Za učenje linearne regresije z eno-vroče kodirano sorto kot vhodom moramo samo pravilno inicializirati `X` in `y` podatke:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Preostala koda je enaka tisti, ki smo jo zgoraj uporabili za učenje linearne regresije. Če jo preizkusite, boste videli, da je povprečna kvadratna napaka približno enaka, determinacijski koeficient pa je precej višji (~77%). Za še natančnejše napovedi lahko upoštevamo več kategoričnih značilk in tudi številske značilke, kot sta `Month` ali `DayOfYear`. Za združitev vseh značilk v eno veliko polje lahko uporabimo `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Tukaj upoštevamo tudi `City` in `Package` vrsto, s čimer dobimo RMSE 2,84 (10.5%), determinacijski koeficient pa 0,94!

## Združimo vse skupaj

Za izdelavo najboljšega modela lahko združimo (eno-vroče kodirane kategorične in številske) podatke iz zgornjega primera s polinomsko regresijo. Za lažjo uporabo je tukaj celotna koda:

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

Tako bi morali doseči najboljši determinacijski koeficient, skoraj 97 %, in RMSE = 2,23 (~8-odstotno napako napovedi).

| Model | RMSE | Determinacijski koeficient |
|-------|-----|---------------|
| `DayOfYear` Linearna | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polinomska | 2.73 (17.0%) | 0.08 |
| `Variety` Linearna | 5.24 (19.7%) | 0.77 |
| Linearna z vsemi značilkami | 2.84 (10.5%) | 0.94 |
| Polinomska z vsemi značilkami | 2.23 (8.25%) | 0.97 |

🏆 Odlično opravljeno! V eni lekciji ste ustvarili štiri regresijske modele in izboljšali kakovost modela na 97 %. V zadnjem razdelku o regresiji boste spoznali logistično regresijo za določanje kategorij. 

---
## 🚀Izziv

V tem zvezku preizkusite več različnih spremenljivk in preverite, kako je korelacija povezana z natančnostjo modela.

## [Preverjanje znanja po lekciji](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Ponovitev in samostojno učenje

V tej lekciji smo spoznali linearno regresijo. Obstajajo še druge pomembne vrste regresije. Preberite o metodah Stepwise, Ridge, Lasso in Elasticnet. Dober tečaj za poglobljeno učenje je [tečaj statističnega učenja na Stanfordu](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Naloga 

[Izdelajte model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->