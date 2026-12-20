# Vytvorte regresný model pomocou Scikit-learn: regresia štyrmi spôsobmi

## Poznámka pre začiatočníkov

Lineárna regresia sa používa, keď chceme predpovedať **číselnú hodnotu** (napríklad cenu domu, teplotu alebo predaj).
Funguje tak, že nájde priamku, ktorá najlepšie vystihuje vzťah medzi vstupnými príznakmi a výstupom.

V tejto lekcii sa zameriame na pochopenie konceptu pred tým, než preskúmame pokročilejšie regresné techniky.
![Infografika: lineárna a polynomická regresia](../../../../translated_images/sk/linear-polynomial.5523c7cb6576ccab.webp)
> Autor infografiky: [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Táto lekcia je dostupná v jazyku R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Úvod 

Doteraz ste na ukážkových údajoch získaných z dátového súboru o cenách tekvíc, ktorý budeme používať počas celej tejto lekcie, skúmali, čo je regresia. Vizualizovali ste ju aj pomocou Matplotlib.

Teraz ste pripravení podrobnejšie preskúmať regresiu v strojovom učení. Vizualizácia vám umožňuje porozumieť údajom, no skutočná sila strojového učenia spočíva v _trénovaní modelov_. Modely sa trénujú na historických údajoch, aby automaticky zachytili závislosti v údajoch. Umožňujú predpovedať výsledky pre nové údaje, s ktorými sa model predtým nestretol.

V tejto lekcii sa dozviete viac o dvoch typoch regresie: _základnej lineárnej regresii_ a _polynomickej regresii_, a tiež o matematických základoch týchto techník. Tieto modely nám umožnia predpovedať ceny tekvíc na základe rôznych vstupných údajov. 

[![Strojové učenie pre začiatočníkov – pochopenie lineárnej regresie](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Kliknutím na obrázok vyššie si pozriete krátky prehľad lineárnej regresie vo videu.

> V celom tomto učebnom materiáli predpokladáme len minimálne matematické znalosti a snažíme sa učivo sprístupniť študentom z iných odborov. Všímajte si preto poznámky, 🧮 matematické okienka, diagramy a ďalšie pomôcky, ktoré vám pomôžu učivo pochopiť.

### Predpoklady

Teraz by ste už mali poznať štruktúru údajov o tekviciach, ktoré skúmame. Nájdete ich prednačítané a predčistené v súbore _notebook.ipynb_ . V súbore sú ceny tekvíc uvedené za bušel v novom dátovom rámci. Uistite sa, že tieto zápisníky dokážete spustiť v jadrách vo Visual Studio Code.

### Príprava

Pripomíname, že tieto údaje načítavate preto, aby ste sa ich mohli pýtať na rôzne otázky. 

- Kedy je najlepší čas na nákup tekvíc? 
- Akú cenu môžem očakávať za debničku miniatúrnych tekvíc?
- Mám ich kúpiť v košíkoch s objemom pol bušla alebo v debne s objemom 1 1/9 bušlov?
Pokračujme v skúmaní týchto údajov.

V predchádzajúcej lekcii ste vytvorili dátový rámec Pandas a naplnili ho časťou pôvodného súboru údajov, pričom ste ceny prepočítali na bušel. Takto ste však získali len približne 400 dátových bodov a iba za jesenné mesiace. 

Pozrite si údaje, ktoré sme prednačítali do sprievodného zápisníka k tejto lekcii. Údaje sú prednačítané a je v ňom vytvorený úvodný bodový graf zobrazujúci údaje podľa mesiacov. Možno sa o povahe údajov dozvieme viac, ak ich dôkladnejšie vyčistíme.

## Čiara lineárnej regresie

Ako ste sa dozvedeli v 1. lekcii, cieľom lineárnej regresie je vykresliť čiaru, ktorá umožní:

- **Zobraziť vzťahy medzi premennými**. Zobraziť vzťah medzi premennými
- **Vytvárať predpovede**. Presne predpovedať, kde by sa nový dátový bod nachádzal vzhľadom na túto čiaru. 
 
Pre **regresiu najmenších štvorcov** je typické vykresľovať tento druh čiary. Pojem „najmenšie štvorce“ označuje postup minimalizácie celkovej chyby v našom modeli. Pre každý dátový bod meriame zvislú vzdialenosť (nazývanú rezíduum) medzi skutočným bodom a našou regresnou čiarou.  

Tieto vzdialenosti umocňujeme na druhú z dvoch hlavných príčin:  

1. **Veľkosť namiesto smeru:** Chybu -5 chceme považovať za rovnakú ako chybu +5. Umocnením na druhú získajú všetky hodnoty kladné znamienko.  

2. **Zvýšené zohľadnenie odľahlých hodnôt:** Umocnenie na druhú prisudzuje väčšiu váhu väčším chybám a núti čiaru zostať bližšie k vzdialeným bodom.  

Potom všetky tieto umocnené hodnoty sčítame. Naším cieľom je nájsť konkrétnu čiaru, pri ktorej je tento konečný súčet najmenší (najnižšia možná hodnota)— odtiaľ pochádza názov „najmenšie štvorce“.  

> **🧮 Ukážte mi matematiku** 
> 
> Túto čiaru, nazývanú _čiara najlepšej zhody_ možno vyjadriť pomocou [rovnice](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` je „vysvetľujúca premenná“. `Y` je „závislá premenná“. Smernica čiary je `b` a `a` je priesečník s osou y, ktorý označuje hodnotu `Y` keď `X = 0`. 
>
>![výpočet smernice](../../../../translated_images/sk/slope.f3c9d5910ddbfcf9.webp)
>
> Najprv vypočítajte smernicu `b`. Autor infografiky: [Jen Looper](https://twitter.com/jenlooper)
>
> Inými slovami, ak sa vrátime k pôvodnej otázke týkajúcej sa našich údajov o tekviciach: „predpovedať cenu tekvice za bušel podľa mesiaca“, `X` označuje cenu a `Y` označuje mesiac predaja. 
>
>![doplnenie rovnice](../../../../translated_images/sk/calculation.a209813050a1ddb1.webp)
>
> Vypočítajte hodnotu Y. Ak platíte približne $4, musí byť apríl! Autor infografiky: [Jen Looper](https://twitter.com/jenlooper)
>
> Výpočet priamky musí zohľadňovať jej smernicu, ktorá závisí aj od priesečníka, teda od toho, kde sa nachádza `Y` keď `X = 0`.
>
> Postup výpočtu týchto hodnôt si môžete pozrieť na webovej stránke [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Navštívte aj [túto kalkulačku najmenších štvorcov](https://www.mathsisfun.com/data/least-squares-calculator.html) a pozrite sa, ako hodnoty čísel ovplyvňujú priamku.

## Korelácia

Ďalším pojmom, ktorému treba porozumieť, je **korelačný koeficient** medzi danými premennými X a Y. Tento koeficient si môžete rýchlo vizualizovať pomocou bodového grafu. Graf, v ktorom sú dátové body rozmiestnené v úhľadnej priamke, vykazuje vysokú koreláciu, kým graf, v ktorom sú body rozptýlené všade medzi hodnotami X a Y, vykazuje nízku koreláciu.

Dobrý model lineárnej regresie bude mať vysoký (bližší k 1 než k 0) korelačný koeficient pri použití metódy regresie najmenších štvorcov s regresnou čiarou.

✅ Spustite zápisník, ktorý je súčasťou tejto lekcie, a pozrite si bodový graf závislosti ceny od mesiaca. Zdá sa vám podľa vizuálneho posúdenia, že údaje o cenách tekvíc v závislosti od mesiaca predaja vykazujú vysokú alebo nízku koreláciu? Zmení sa to, ak namiesto `Month`použijete podrobnejšie meranie, napríklad *deň v roku* (t. j. počet dní od začiatku roka)?

V nasledujúcom kóde budeme predpokladať, že sme údaje vyčistili a získali dátový rámec s názvom `new_pumpkins`, podobný tomuto:

ID | Mesiac | Deň v roku | Odroda | Mesto | Balenie | Najnižšia cena | Najvyššia cena | Cena
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/kartóny s objemom 9 bušlov | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/kartóny s objemom 9 bušlov | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/kartóny s objemom 9 bušlov | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/kartóny s objemom 9 bušlov | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/kartóny s objemom 9 bušlov | 15.0 | 15.0 | 13.636364

> Kód na vyčistenie údajov je dostupný v súbore [`notebook.ipynb`](notebook.ipynb). Vykonali sme rovnaké kroky čistenia ako v predchádzajúcej lekcii a vypočítali sme `DayOfYear` stĺpec pomocou nasledujúceho výrazu: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Teraz, keď rozumiete matematickým základom lineárnej regresie, vytvorme regresný model a zistime, či dokážeme predpovedať, ktoré balenie tekvíc bude mať najvýhodnejšiu cenu. Niekto, kto kupuje tekvice na sviatočnú tekvicovú dekoráciu, by tieto informácie mohol využiť na optimalizáciu nákupu balení tekvíc.

## Hľadanie korelácie

[![Strojové učenie pre začiatočníkov – hľadanie korelácie: kľúč k lineárnej regresii](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Kliknutím na obrázok vyššie si pozriete krátky prehľad korelácie vo videu.

Z predchádzajúcej lekcie ste už pravdepodobne videli, že priemerná cena v jednotlivých mesiacoch vyzerá takto:

<img alt="Average price by month" src="../../../../translated_images/sk/barchart.a833ea9194346d76.webp" width="50%"/>

To naznačuje, že by tu mohla byť určitá korelácia, a môžeme skúsiť natrénovať model lineárnej regresie na predpovedanie vzťahu medzi `Month` a `Price`, prípadne medzi `DayOfYear` a `Price`. Tu je bodový graf znázorňujúci druhý vzťah:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/sk/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Pozrime sa, či existuje korelácia, pomocou funkcie `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Zdá sa, že korelácia je pomerne nízka: -0,15 podľa `Month` a -0,17 podľa `DayOfYear`, no môže tu existovať aj iný dôležitý vzťah. Zdá sa, že rôznym odrodám tekvíc zodpovedajú rôzne cenové zhluky. Na overenie tejto domnienky vykreslíme každú kategóriu tekvíc inou farbou. Odovzdaním parametra `ax` funkcii `scatter` môžeme všetky body vykresliť v tom istom grafe:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/sk/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Naše skúmanie naznačuje, že odroda ovplyvňuje celkovú cenu viac než samotný dátum predaja. Vidíme to na stĺpcovom grafe:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/sk/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Zatiaľ sa zamerajme iba na jednu odrodu tekvíc, „pie type“, a pozrime sa, aký vplyv má dátum na cenu:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/sk/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Ak teraz vypočítame koreláciu medzi `Price` a `DayOfYear` pomocou funkcie `corr` , dostaneme približne `-0.27` — to znamená, že má zmysel natrénovať prediktívny model.

> Pred trénovaním modelu lineárnej regresie je dôležité uistiť sa, že naše údaje sú čisté. Lineárna regresia si dobre neporadí s chýbajúcimi hodnotami, preto je vhodné odstrániť všetky prázdne bunky:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Ďalším prístupom by bolo doplniť tieto prázdne hodnoty priemernými hodnotami z príslušného stĺpca.

## Jednoduchá lineárna regresia

[![Strojové učenie pre začiatočníkov – lineárna a polynomická regresia pomocou Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Kliknutím na obrázok vyššie si pozriete krátky prehľad lineárnej a polynomickej regresie vo videu.

Na trénovanie nášho modelu lineárnej regresie použijeme knižnicu **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Najprv rozdelíme vstupné hodnoty (príznaky) a očakávaný výstup (cieľovú premennú) do samostatných polí numpy:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Všimnite si, že sme museli vykonať `reshape` so vstupnými údajmi, aby im balík Linear Regression správne porozumel. Linear Regression očakáva vstup v podobe 2D poľa, v ktorom každý riadok zodpovedá vektoru vstupných príznakov. Keďže v našom prípade máme iba jeden vstup, potrebujeme pole s tvarom N&times;× 1, kde N je veľkosť súboru údajov.

Potom musíme údaje rozdeliť na trénovaciu a testovaciu množinu, aby sme mohli po trénovaní overiť náš model:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Napokon samotné natrénovanie modelu Linear Regression vyžaduje iba dva riadky kódu. Definujeme objekt `LinearRegression` a prispôsobíme ho našim údajom pomocou metódy `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Objekt `LinearRegression` po `fit`ovaní obsahuje všetky koeficienty regresie, ku ktorým možno pristupovať pomocou `.coef_` vlastnosti. V našom prípade je tu iba jeden koeficient, ktorý by mal byť približne `-0.017`. Znamená to, že ceny zrejme časom trochu klesajú, ale nie príliš, približne o 2 centy za deň. Pomocou `lin_reg.intercept_` získame aj priesečník regresnej priamky s osou Y – bude približne `21` v našom prípade, čo označuje cenu na začiatku roka.

Ak chceme zistiť, nakoľko je náš model presný, môžeme predikovať ceny v testovacej množine údajov a potom zmerať, nakoľko sa naše predikcie približujú očakávaným hodnotám. Na to možno použiť strednú kvadratickú chybu (RMSE) , ktorá je odmocninou z priemeru všetkých umocnených rozdielov medzi očakávanou a predikovanou hodnotou.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Naša chyba je približne 2 body, čo predstavuje ~17 %. Nie je to veľmi dobré. Ďalším ukazovateľom kvality modelu je **koeficient determinácie**, , ktorý možno vypočítať takto:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Ak je táto hodnota 0, znamená to, že model nezohľadňuje vstupné údaje a správa sa ako *najhorší lineárny prediktor*, , ktorý jednoducho vždy predikuje priemernú hodnotu výsledku. Hodnota 1 znamená, že dokážeme dokonale predpovedať všetky očakávané výstupy. V našom prípade je koeficient približne 0,06, čo je pomerne málo.

Môžeme tiež vykresliť testovacie údaje spolu s regresnou priamkou, aby sme lepšie videli, ako regresia funguje v našom prípade:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/sk/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polynomiálna regresia

Ďalším typom lineárnej regresie je polynomiálna regresia. Niekedy medzi premennými existuje lineárny vzťah – čím väčšia je tekvica, tým vyššia je jej cena –, no niekedy sa tieto vzťahy nedajú znázorniť rovinou ani priamkou. 

✅ Tu je [niekoľko ďalších príkladov](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) údajov, pri ktorých by sa dala použiť polynomiálna regresia

Pozrite sa znova na vzťah medzi dátumom a cenou. Zdá sa vám, že tento bodový graf treba nevyhnutne analyzovať priamkou? Nemôžu ceny kolísať? V tomto prípade môžete vyskúšať polynomiálnu regresiu.

✅ Polynómy sú matematické výrazy, ktoré môžu obsahovať jednu alebo viac premenných a koeficientov

Polynomiálna regresia vytvorí zakrivenú krivku, ktorá lepšie zodpovedá nelineárnym údajom. V našom prípade, ak do vstupných údajov zahrnieme premennú umocnenú na druhú `DayOfYear` stupeň, mali by sme naše údaje dokázať prispôsobiť parabolickej krivke, ktorá bude mať v určitom bode roka minimum.

Scikit-learn obsahuje užitočné rozhranie API pre [pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) , ktoré umožňuje kombinovať rôzne kroky spracovania údajov. Pipeline je **reťazec** odhadovačov **V našom prípade vytvoríme pipeline, ktorá najprv pridá do modelu polynomiálne príznaky a potom natrénuje regresiu:**. Na vykreslenie hladkej aproximačnej krivky používame

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Použitím `PolynomialFeatures(2)` zahrnieme všetky polynómy druhého stupňa zo vstupných údajov. V našom prípade to bude znamenať iba `DayOfYear`<sup>2</sup>, no pri dvoch vstupných premenných X a Y sa pridajú X<sup>2</sup>, XY a Y<sup>2</sup>. Ak chceme, môžeme použiť aj polynómy vyššieho stupňa.

Pipeline možno používať rovnako ako pôvodný objekt `LinearRegression` , čiže môžeme `fit` pipeline a potom použiť `predict` na získanie výsledkov predikcie:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Na vykreslenie hladkej aproximačnej krivky použijeme `np.linspace` na vytvorenie rovnomerného rozsahu vstupných hodnôt namiesto priameho vykreslenia neusporiadaných testovacích údajov (čo by vytvorilo cikcakovú čiaru):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Tu je graf zobrazujúci testovacie údaje a aproximačnú krivku:

<img alt="Polynomial regression" src="../../../../translated_images/sk/poly-results.ee587348f0f1f60b.webp" width="50%" />

Pomocou polynomiálnej regresie dosiahneme o niečo nižšiu hodnotu RMSE a vyšší koeficient determinácie, no rozdiel nie je výrazný. Musíme zohľadniť aj ďalšie vlastnosti!

> Vidíte, že najnižšie ceny tekvíc sa dosahujú niekedy okolo Halloweenu. Ako si to vysvetľujete? 

🎃 Gratulujeme, práve ste vytvorili model, ktorý dokáže pomôcť predpovedať cenu tekvíc na prípravu koláča. Pravdepodobne by ste mohli zopakovať rovnaký postup pre všetky druhy tekvíc, bolo by to však zdĺhavé. Teraz sa naučíme, ako v našom modeli zohľadniť odrodu tekvice!

## Kategorické príznaky

V ideálnom prípade by sme chceli pomocou toho istého modelu predpovedať ceny rôznych odrôd tekvíc. Stĺpec `Variety` sa však trochu líši od stĺpcov, ako je `Month`, pretože obsahuje nenumerické hodnoty. Takéto stĺpce sa nazývajú **kategorické**.

[![Strojové učenie pre začiatočníkov – predikcie kategorických príznakov pomocou lineárnej regresie](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Krátky prehľad použitia kategorických príznakov zobrazíte kliknutím na obrázok vyššie.

Tu vidíte, ako priemerná cena závisí od odrody:

<img alt="Average price by variety" src="../../../../translated_images/sk/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Ak chceme zohľadniť odrodu, najprv ju musíme previesť na číselnú podobu, teda ju **zakódovať** . Môžeme to urobiť viacerými spôsobmi:

* Jednoduché **číselné kódovanie** vytvorí tabuľku rôznych odrôd a potom nahradí názov odrody indexom v tejto tabuľke. Pri lineárnej regresii to nie je najlepší nápad, pretože lineárna regresia použije skutočnú číselnú hodnotu indexu a pripočíta ju k výsledku po vynásobení určitým koeficientom. V našom prípade je vzťah medzi číslom indexu a cenou zjavne nelineárny, aj keby sme indexy usporiadali určitým spôsobom.
* **Kódovanie one-hot** nahradí stĺpec `Variety` štyrmi rôznymi stĺpcami, po jednom pre každú odrodu. Každý stĺpec bude obsahovať hodnotu `1` ak príslušný riadok patrí danej odrode, a hodnotu `0` v opačnom prípade. Lineárna regresia tak bude mať štyri koeficienty, po jednom pre každú odrodu tekvice, ktoré určujú „východiskovú cenu“ (alebo presnejšie „dodatočnú cenu“) pre danú odrodu.

Nasledujúci kód ukazuje, ako môžeme odrodu zakódovať metódou one-hot:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | ROZPRÁVKOVÁ | MINIATÚRNA | ZMES STARÝCH ODRÔD | NA KOLÁČ
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Ak chceme natrénovať lineárnu regresiu so vstupom v podobe odrody zakódovanej metódou one-hot, stačí správne inicializovať `X` a správne pripraviť `y` údaje:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Zvyšok kódu je rovnaký ako kód, ktorý sme použili vyššie na trénovanie lineárnej regresie. Ak ho vyskúšate, zistíte, že stredná kvadratická chyba je približne rovnaká, no koeficient determinácie je oveľa vyšší (~77%). Ak chceme ešte presnejšie predikcie, môžeme zohľadniť viac kategorických príznakov, ako aj číselné príznaky, napríklad `Month` alebo `DayOfYear`. Na vytvorenie jedného veľkého poľa príznakov môžeme použiť `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Tu zohľadňujeme aj `City` a `Package` typ, vďaka čomu dosahujeme hodnotu RMSE 2,84 (10.5%)a koeficient determinácie 0,94!

## Spojenie všetkých častí

Najlepší model vytvoríme kombináciou (kategorických údajov zakódovaných metódou one-hot a číselných údajov) z predchádzajúceho príkladu s polynomiálnou regresiou. Pre istotu tu uvádzame celý kód:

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

Takto by sme mali dosiahnuť najlepší koeficient determinácie, takmer 97 %, a RMSE = 2,23 (~8 % chybu predikcie).

| Model | RMSE | Koeficient determinácie |
|-------|-----|---------------|
| `DayOfYear` Lineárny | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polynomiálny | 2.73 (17.0%) | 0.08 |
| `Variety` Lineárny | 5.24 (19.7%) | 0.77 |
| Lineárny so všetkými príznakmi | 2.84 (10.5%) | 0.94 |
| Polynomiálny so všetkými príznakmi | 2.23 (8.25%) | 0.97 |

🏆 Výborne! V jednej lekcii ste vytvorili štyri regresné modely a zlepšili ich kvalitu na 97 %. V záverečnej časti o regresii sa dozviete o logistickej regresii, ktorá slúži na určovanie kategórií. 

---
## 🚀 Výzva

V tomto notebooku otestujte niekoľko rôznych premenných a zistite, ako korelácia súvisí s presnosťou modelu.

## [Záverečný kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Opakovanie a samostatné štúdium

V tejto lekcii sme sa venovali lineárnej regresii. Existujú aj ďalšie dôležité typy regresie. Prečítajte si o metódach Stepwise, Ridge, Lasso a Elasticnet. Dobrým kurzom na ďalšie štúdium je [Kurz štatistického učenia na Stanforde](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Zadanie 

[Vytvorte model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->