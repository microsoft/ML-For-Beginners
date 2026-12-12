# Vytvorte regresný model pomocou Scikit-learn: regresia štyrmi spôsobmi

## Poznámka pre začiatočníkov

Lineárna regresia sa používa, keď chceme predpovedať **číselnú hodnotu** (napríklad cenu domu, teplotu alebo predaj).
Funguje tak, že nájde priamku, ktorá najlepšie vyjadruje vzťah medzi vstupnými vlastnosťami a výstupom.

V tejto lekcii sa zameriame na pochopenie konceptu a až potom preskúmame pokročilejšie regresné techniky.
![Infografika porovnávajúca lineárnu a polynomiálnu regresiu](../../../../translated_images/sk/linear-polynomial.5523c7cb6576ccab.webp)
> Autor infografiky: [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Táto lekcia je dostupná v jazyku R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Úvod 

Doteraz ste na ukážkových údajoch z datasetu cien tekvíc, ktorý budeme používať počas celej tejto lekcie, preskúmali, čo je regresia. Zobrazili ste ich aj pomocou knižnice Matplotlib.

Teraz ste pripravení podrobnejšie sa venovať regresii v strojovom učení. Vizualizácia vám pomáha porozumieť údajom, no skutočná sila strojového učenia spočíva v _trénovaní modelov_. Modely sa trénujú na historických údajoch, aby automaticky zachytili závislosti v dátach. Umožňujú predpovedať výsledky pre nové údaje, ktoré model ešte nevidel.

V tejto lekcii sa dozviete viac o dvoch typoch regresie: _základnej lineárnej regresii_ a _polynomiálnej regresii_, a tiež o matematike, ktorá je základom týchto techník. Tieto modely nám umožnia predpovedať ceny tekvíc na základe rôznych vstupných údajov. 

[![Strojové učenie pre začiatočníkov – pochopenie lineárnej regresie](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Kliknutím na obrázok vyššie si pozrite krátky videoprehľad lineárnej regresie.

> V celom tomto učebnom materiáli predpokladáme len základné matematické znalosti a snažíme sa obsah sprístupniť študentom z iných odborov. Všímajte si preto poznámky, 🧮 matematické okienka, diagramy a ďalšie pomôcky, ktoré vám pomôžu látku pochopiť.

### Predpoklady

Štruktúru údajov o tekviciach, ktoré skúmame, by ste už mali poznať. Vopred načítané a vyčistené údaje nájdete v súbore _notebook.ipynb_ . V súbore je cena tekvice uvedená za bušel v novom dátovom rámci. Uistite sa, že tieto notebooky dokážete spúšťať v jadrách vo Visual Studio Code.

### Príprava

Pripomíname, že tieto údaje načítavate preto, aby ste na ich základe mohli klásť otázky. 

- Kedy je najvhodnejší čas na nákup tekvíc? 
- Akú cenu môžem očakávať za debnu miniatúrnych tekvíc?
- Mám ich kúpiť v košoch s polovičným bušlom alebo v debne s objemom 1 1/9 bušlov?
Pokračujme v skúmaní týchto údajov.

V predchádzajúcej lekcii ste vytvorili dátový rámec Pandas a naplnili ho časťou pôvodného datasetu, pričom ste ceny previedli na cenu za bušel. Takto ste však získali len približne 400 dátových bodov a len za jesenné mesiace. 

Pozrite si údaje v sprievodnom notebooku tejto lekcie, ktoré sme načítali vopred. Údaje sú predpripravené a úvodný bodový graf zobrazuje údaje podľa mesiaca. Možno získame podrobnejšiu predstavu o ich povahe, keď ich ešte viac vyčistíme.

## Priamka lineárnej regresie

Ako ste sa naučili v 1. lekcii, cieľom lineárnej regresie je vykresliť priamku, ktorá dokáže:

- **Zobraziť vzťahy medzi premennými**. Zobraziť vzťah medzi premennými
- **Predpovedať**. Presne predpovedať, kde sa nový dátový bod nachádza vzhľadom na túto priamku. 
 
Pri metóde **regresie najmenších štvorcov** sa zvyčajne vykresľuje takáto priamka. Pojem „najmenšie štvorce“ označuje postup minimalizácie celkovej chyby nášho modelu. Pri každom dátovom bode meriame zvislú vzdialenosť, (nazývanú rezíduum,) medzi skutočným bodom a regresnou priamkou.  

Tieto vzdialenosti umocňujeme na druhú z dvoch hlavných dôvodov:  

1. **Veľkosť namiesto smeru:** Chceme, aby sa chyba -5 posudzovala rovnako ako chyba +5. Umocnením na druhú sa všetky hodnoty stanú kladnými.  

2. **Väčšia penalizácia odľahlých hodnôt:** Umocnením na druhú sa väčším chybám prisúdi väčšia váha, takže priamka bude bližšie k vzdialeným bodom.  

Potom všetky tieto hodnoty umocnené na druhú sčítame. Naším cieľom je nájsť konkrétnu priamku, pri ktorej je výsledný súčet najmenší (čo najmenšia možná hodnota)—odtiaľ pochádza názov „najmenšie štvorce“.  

> **🧮 Ukážte mi matematiku** 
> 
> Túto priamku, nazývanú _priamka najlepšieho prispôsobenia,_ možno vyjadriť pomocou [rovnice:](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` je „vysvetľujúca premenná“. `Y` je „závislá premenná“. Smernica priamky je `b` a `a` je priesečník s osou y, ktorý označuje hodnotu `Y` keď `X = 0`. 
>
>![výpočet smernice](../../../../translated_images/sk/slope.f3c9d5910ddbfcf9.webp)
>
> Najprv vypočítajte smernicu `b`. Autor infografiky: [Jen Looper](https://twitter.com/jenlooper)
>
> Inými slovami, ak sa vrátime k pôvodnej otázke o údajoch o tekviciach: „predpovedať cenu tekvice za bušel podľa mesiaca“, `X` označuje cenu a `Y` označuje mesiac predaja. 
>
>![dokončenie rovnice](../../../../translated_images/sk/calculation.a209813050a1ddb1.webp)
>
> Vypočítajte hodnotu Y. Ak platíte približne $4, musí byť apríl! Autor infografiky: [Jen Looper](https://twitter.com/jenlooper)
>
> Matematický výpočet priamky musí zohľadniť jej smernicu, ktorá závisí aj od priesečníka, teda od toho, kde sa nachádza `Y` keď `X = 0`.
>
> Postup výpočtu týchto hodnôt si môžete pozrieť na stránke [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Navštívte aj [túto kalkulačku najmenších štvorcov,](https://www.mathsisfun.com/data/least-squares-calculator.html) aby ste videli, ako hodnoty čísel ovplyvňujú priamku.

## Korelácia

Ďalším pojmom, ktorý treba pochopiť, je **korelačný koeficient** medzi danými premennými X a Y. Tento koeficient si môžete rýchlo vizualizovať pomocou bodového grafu. Ak sú dátové body rozmiestnené pozdĺž úhľadnej priamky, korelácia je vysoká; ak sú roztrúsené všade medzi hodnotami X a Y, korelácia je nízka.

Dobrý model lineárnej regresie bude mať vysoký (bližší k 1 než k 0) korelačný koeficient vypočítaný metódou regresie najmenších štvorcov s regresnou priamkou.

✅ Spustite notebook k tejto lekcii a pozrite si bodový graf Mesiac – Cena. Podľa vášho vizuálneho odhadu má vzťah medzi mesiacom a cenou tekvíc vysokú alebo nízku koreláciu? Zmení sa to, ak namiesto `Month`použijete podrobnejšiu mieru, napríklad *deň v roku* (t. j. počet dní od začiatku roka?)?

V nasledujúcom kóde predpokladáme, že sme údaje vyčistili a získali dátový rámec s názvom `new_pumpkins`, podobný tomuto:

ID | Mesiac | Deň v roku | Odroda | Mesto | Balenie | Najnižšia cena | Najvyššia cena | Cena
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/kartóny na 9 bušlov | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/kartóny na 9 bušlov | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/kartóny na 9 bušlov | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/kartóny na 9 bušlov | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/kartóny na 9 bušlov | 15.0 | 15.0 | 13.636364

> Kód na vyčistenie údajov nájdete v súbore [`notebook.ipynb`](notebook.ipynb). Vykonali sme rovnaké kroky čistenia ako v predchádzajúcej lekcii a vypočítali sme `DayOfYear` stĺpec pomocou nasledujúceho výrazu: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Teraz, keď už rozumiete matematickému základu lineárnej regresie, vytvorme regresný model a zistime, či dokážeme predpovedať, ktoré balenie tekvíc bude najvýhodnejšie. Niekto, kto kupuje tekvice na sviatočnú tekvicovú výzdobu, by tieto informácie mohol využiť na optimalizáciu nákupu balení tekvíc.

## Hľadanie korelácie

[![Strojové učenie pre začiatočníkov – hľadanie korelácie: kľúč k lineárnej regresii](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Kliknutím na obrázok vyššie si pozrite krátky videoprehľad korelácie.

Z predchádzajúcej lekcie ste si zrejme všimli, že priemerná cena v jednotlivých mesiacoch vyzerá takto:

<img alt="Average price by month" src="../../../../translated_images/sk/barchart.a833ea9194346d76.webp" width="50%"/>

To naznačuje, že by tu mohla byť určitá korelácia, a môžeme skúsiť natrénovať model lineárnej regresie na predpovedanie vzťahu medzi `Month` a `Price`, prípadne medzi `DayOfYear` a `Price`. Nasledujúci bodový graf zobrazuje druhý z týchto vzťahov:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/sk/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Pozrime sa, či existuje korelácia, pomocou funkcie `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Korelácia sa zdá byť pomerne nízka: -0.15 podľa `Month` a -0.17 podľa `DayOfYear`, no môže existovať iný dôležitý vzťah. Zdá sa, že rôznym odrodám tekvíc zodpovedajú odlišné cenové zhluky. Na overenie tejto hypotézy vykreslime každú kategóriu tekvíc inou farbou. Ak odovzdáme parameter `ax` funkcii `scatter` , môžeme všetky body vykresliť v tom istom grafe:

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

Zatiaľ sa zamerajme iba na jednu odrodu tekvíc, „pie type“, a pozrime sa, ako dátum ovplyvňuje cenu:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/sk/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Ak teraz vypočítame koreláciu medzi `Price` a `DayOfYear` pomocou funkcie `corr` , dostaneme približne hodnotu `-0.27` – to znamená, že má zmysel natrénovať prediktívny model.

> Pred trénovaním modelu lineárnej regresie je dôležité uistiť sa, že naše údaje sú čisté. Lineárna regresia nepracuje dobre s chýbajúcimi hodnotami, preto je vhodné odstrániť všetky prázdne bunky:

```python
pie_pumpkins.dropna(inplace=True)
pie_pumpkins.info()
```

Ďalším prístupom je nahradiť prázdne hodnoty priemerom zodpovedajúceho stĺpca.

## Jednoduchá lineárna regresia

[![Strojové učenie pre začiatočníkov – lineárna a polynomiálna regresia pomocou Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Kliknutím na obrázok vyššie si pozrite krátky videoprehľad lineárnej a polynomiálnej regresie.

Na trénovanie modelu lineárnej regresie použijeme knižnicu **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Najprv oddelíme vstupné hodnoty (vlastnosti) a očakávaný výstup (cieľovú hodnotu) do samostatných polí numpy:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Všimnite si, že sme museli použiť `reshape` na vstupné údaje, aby im balík Linear Regression správne porozumel. Lineárna regresia očakáva ako vstup 2D pole, v ktorom každý riadok zodpovedá vektoru vstupných vlastností. Keďže v našom prípade máme iba jeden vstup, potrebujeme pole s rozmermi N&times;× 1, kde N je veľkosť datasetu.

Potom musíme rozdeliť údaje na trénovaciu a testovaciu množinu, aby sme mohli po trénovaní model overiť:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Napokon, samotné natrénovanie modelu lineárnej regresie vyžaduje len dva riadky kódu. Definujeme objekt `LinearRegression` a prispôsobíme ho našim údajom pomocou metódy `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Objekt `LinearRegression` po `fit`obsahuje všetky koeficienty regresie, ku ktorým možno pristupovať pomocou `.coef_` . V našom prípade je tu iba jeden koeficient, ktorý by mal byť približne `-0.017`. Znamená to, že ceny zrejme časom trochu klesajú, ale nie veľmi — približne o 2 centy denne. Pomocou `lin_reg.intercept_` možno získať aj priesečník regresnej priamky s osou Y; v našom prípade bude približne `21` , čo označuje cenu na začiatku roka.

Ak chceme zistiť, aký presný je náš model, môžeme pomocou testovacej množiny predpovedať ceny a potom zmerať, ako blízko sú naše predpovede očakávaným hodnotám. Na to možno použiť metriku odmocniny strednej kvadratickej chyby (RMSE) , ktorá je odmocninou priemeru všetkých umocnených rozdielov medzi očakávanou a predpovedanou hodnotou.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Naša chyba je približne 2 body, teda ~17 %. Nie je to veľmi dobré. Ďalším ukazovateľom kvality modelu je **koeficient determinácie**, , ktorý možno vypočítať takto:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Ak je hodnota 0, znamená to, že model nezohľadňuje vstupné údaje a funguje ako *najhorší lineárny prediktor*, , ktorý jednoducho vracia priemernú hodnotu výsledku. Hodnota 1 znamená, že dokážeme dokonale predpovedať všetky očakávané výstupy. V našom prípade je koeficient približne 0,06, čo je pomerne málo.

Môžeme tiež zobraziť testovacie údaje spolu s regresnou priamkou, aby sme lepšie videli, ako regresia funguje v našom prípade:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/sk/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polynomiálna regresia

Ďalším typom lineárnej regresie je polynomiálna regresia. Niekedy síce medzi premennými existuje lineárny vzťah — čím väčšia je tekvica svojím objemom, tým vyššia je jej cena —, no niekedy sa tieto vzťahy nedajú znázorniť rovinou ani priamkou. 

✅ Tu nájdete [ďalšie príklady](https://online.stat.psu.edu/stat501/lesson/9/9.8) údajov, pri ktorých by sa dala použiť polynomiálna regresia

Znova sa pozrite na vzťah medzi dátumom a cenou. Zdá sa, že tento bodový graf treba nevyhnutne analyzovať priamkou? Ceny predsa môžu kolísať. V takom prípade môžete vyskúšať polynomiálnu regresiu.

✅ Polynómy sú matematické výrazy, ktoré môžu pozostávať z jednej alebo viacerých premenných a koeficientov

Polynomiálna regresia vytvára krivku, ktorá lepšie vystihuje nelineárne údaje. V našom prípade, ak do vstupných údajov zahrnieme premennú umocnenú na druhú `DayOfYear` budeme môcť naše údaje prispôsobiť parabole, ktorá bude mať v určitom bode počas roka minimum.

Scikit-learn obsahuje užitočné rozhranie API [pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) na kombinovanie rôznych krokov spracovania údajov. A **pipeline** je reťazec **odhadovačov**. V našom prípade vytvoríme pipeline, ktorá najprv pridá do modelu polynomiálne príznaky a potom natrénuje regresiu:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Použitím `PolynomialFeatures(2)` zahrnieme všetky polynómy druhého stupňa vytvorené zo vstupných údajov. V našom prípade to bude znamenať iba `DayOfYear`<sup>2</sup>, ale pri dvoch vstupných premenných X a Y sa pridá X<sup>2</sup>, XY a Y<sup>2</sup>. Ak chceme, môžeme použiť aj polynómy vyššieho stupňa.

Pipeline možno používať rovnako ako pôvodný objekt `LinearRegression` , teda môžeme `fit` pipeline a potom použiť `predict` na získanie predpovedí:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Na vykreslenie hladkej aproximačnej krivky použijeme `np.linspace` na vytvorenie rovnomerne rozmiestneného rozsahu vstupných hodnôt namiesto priameho vykreslenia neusporiadaných testovacích údajov (ktoré by vytvorili lomenú čiaru):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Tu je graf zobrazujúci testovacie údaje a aproximačnú krivku:

<img alt="Polynomial regression" src="../../../../translated_images/sk/poly-results.ee587348f0f1f60b.webp" width="50%" />

Pomocou polynomiálnej regresie môžeme dosiahnuť o niečo nižšiu hodnotu RMSE a vyšší koeficient determinácie, rozdiel však nie je výrazný. Musíme zohľadniť aj ďalšie príznaky!

> Vidíte, že najnižšie ceny tekvíc sa vyskytujú niekedy okolo Halloweenu. Ako si to vysvetľujete? 

🎃 Gratulujeme, práve ste vytvorili model, ktorý dokáže pomôcť predpovedať cenu tekvíc na koláče. Pravdepodobne by ste mohli zopakovať rovnaký postup pre všetky druhy tekvíc, ale bolo by to zdĺhavé. Teraz sa naučíme, ako v modeli zohľadniť odrodu tekvice!

## Kategorické príznaky

V ideálnom prípade by sme chceli pomocou rovnakého modelu predpovedať ceny rôznych odrôd tekvíc. Stĺpec `Variety` sa však trochu líši od stĺpcov, ako je `Month`, pretože obsahuje nečíselné hodnoty. Takéto stĺpce sa nazývajú **kategorické**.

[![Strojové učenie pre začiatočníkov – predpovedanie pomocou kategorických príznakov a lineárnej regresie](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Kliknutím na obrázok vyššie si pozriete stručný prehľad používania kategorických príznakov.

Tu vidíte, ako závisí priemerná cena od odrody:

<img alt="Average price by variety" src="../../../../translated_images/sk/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Aby sme zohľadnili odrodu, musíme ju najprv previesť na číselnú podobu, teda **zakódovať** . Dá sa to urobiť viacerými spôsobmi:

* Jednoduché **číselné kódovanie** vytvorí tabuľku rôznych odrôd a potom nahradí názov odrody indexom v tejto tabuľke. Pre lineárnu regresiu to nie je najlepší nápad, pretože lineárna regresia pracuje so skutočnou číselnou hodnotou indexu a vynásobí ju koeficientom, ktorým ovplyvní výsledok. V našom prípade je vzťah medzi číslom indexu a cenou zjavne nelineárny, aj keby sme indexy zoradili určitým spôsobom.
* **Jednorazové kódovanie** nahradí stĺpec `Variety` štyrmi rôznymi stĺpcami, po jednom pre každú odrodu. Každý stĺpec bude obsahovať hodnotu `1` ak riadok zodpovedá danej odrode, a hodnotu `0` v opačnom prípade. To znamená, že lineárna regresia bude mať štyri koeficienty, po jednom pre každú odrodu tekvice, ktoré určujú „východiskovú cenu“ (alebo skôr „dodatočnú cenu“) pre danú odrodu.

Nasledujúci kód ukazuje, ako môžeme odrodu zakódovať jednorazovým kódovaním:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | ROZPRÁVKOVÁ | MINIATÚRNA | ZMIEŠANÉ DEDIČNÉ ODRODY | NA KOLÁČ
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Na natrénovanie lineárnej regresie so vstupným údajom odrody zakódovaným jednorazovým kódovaním stačí správne inicializovať `X` a `y` údaje:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Zvyšok kódu je rovnaký ako kód, ktorý sme vyššie použili na natrénovanie lineárnej regresie. Ak ho vyskúšate, uvidíte, že stredná kvadratická chyba je približne rovnaká, ale koeficient determinácie je oveľa vyšší (~77%). Ak chceme získať ešte presnejšie predpovede, môžeme zohľadniť ďalšie kategorické príznaky, ako aj číselné príznaky, napríklad `Month` alebo `DayOfYear`. Na vytvorenie jedného veľkého poľa príznakov môžeme použiť `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Tu zohľadňujeme aj `City` a `Package` typ, vďaka čomu dosahujeme RMSE 2,84 (10.5%)a koeficient determinácie 0,94!

## Spojenie všetkého dohromady

Najlepší model vytvoríme kombináciou (kategorických príznakov zakódovaných jednorazovým kódovaním a číselných príznakov) z predchádzajúceho príkladu s polynomiálnou regresiou. Pre pohodlie tu uvádzame celý kód:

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

Výsledkom by mal byť koeficient determinácie takmer 97 % a RMSE = 2,23 (~8 % chyba predpovede).

| Model | RMSE | Koeficient determinácie |
|-------|-----|---------------|
| `DayOfYear` Lineárny | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polynomiálny | 2.73 (17.0%) | 0.08 |
| `Variety` Lineárny | 5.24 (19.7%) | 0.77 |
| Lineárny – všetky príznaky | 2.84 (10.5%) | 0.94 |
| Polynomiálny – všetky príznaky | 2.23 (8.25%) | 0.97 |

🏆 Výborne! V jednej lekcii ste vytvorili štyri regresné modely a zlepšili ich kvalitu na 97 %. V záverečnej časti o regresii sa dozviete o logistickej regresii, ktorá slúži na určovanie kategórií. 

---
## 🚀 Výzva

Vyskúšajte v tomto zápisníku niekoľko rôznych premenných a zistite, ako korelácia súvisí s presnosťou modelu.

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Opakovanie a samoštúdium

V tejto lekcii sme sa oboznámili s lineárnou regresiou. Existujú aj ďalšie dôležité typy regresie. Prečítajte si o metódach Stepwise, Ridge, Lasso a Elasticnet. Dobrým zdrojom na ďalšie štúdium je kurz [Stanfordský kurz štatistického učenia](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Zadanie 

[Vytvorte model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->