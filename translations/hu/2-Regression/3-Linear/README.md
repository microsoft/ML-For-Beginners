# Regressziós modell készítése Scikit-learn használatával: a regresszió négy módja

## Megjegyzés kezdőknek

Lineáris regressziót akkor használunk, ha egy **numerikus értéket** (szeretnénk előre jelezni, például egy ház árát, a hőmérsékletet vagy az értékesítést).
Úgy működik, hogy megkeresi azt az egyenest, amely a legjobban írja le a bemeneti jellemzők és a kimenet közötti kapcsolatot.

Ebben a leckében a fogalom megértésére összpontosítunk, mielőtt áttérnénk a fejlettebb regressziós technikákra.
![Lineáris és polinomiális regressziót bemutató infografika](../../../../translated_images/hu/linear-polynomial.5523c7cb6576ccab.webp)
> Az infografikát készítette: [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Lecke előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Ez a lecke R nyelven is elérhető!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Bevezetés 

Eddig a tökár-adatkészletből származó példadatok segítségével vizsgáltad meg, mi a regresszió. Ezt az adatkészletet az egész lecke során használni fogjuk. Az adatokat Matplotlib segítségével is megjelenítetted.

Most készen állsz arra, hogy mélyebben megismerkedj a gépi tanulásban használt regresszióval. Az adatok megjelenítése segít megérteni őket, a gépi tanulás valódi ereje azonban abban rejlik, hogy _modelleket tanítunk_. A modelleket korábbi adatokon tanítjuk, hogy automatikusan felismerjék az adatok közötti összefüggéseket. Segítségükkel olyan új adatok kimenetei is előre jelezhetők, amelyeket a modell korábban még nem látott.

Ebben a leckében a regresszió két típusáról tanulsz: _az egyszerű lineáris regresszióról_ és a _polinomiális regresszióról_, valamint az ezek alapjául szolgáló matematikáról. Ezekkel a modellekkel különböző bemeneti adatok alapján jelezhetjük előre a tökárakat. 

[![Gépi tanulás kezdőknek – A lineáris regresszió megértése](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Kattints a fenti képre a lineáris regresszió rövid videós áttekintéséért.

> A tananyagban azt feltételezzük, hogy csak minimális matematikai ismeretekkel rendelkezel, és igyekszünk a más területekről érkező diákok számára is érthetővé tenni az anyagot. A megértést megjegyzések, 🧮 matematikai kiemelések, ábrák és más tanulást segítő eszközök támogatják.

### Előfeltétel

Mostanra már ismerned kell a vizsgált tökadatok szerkezetét. Az adatok előre betöltve és megtisztítva találhatók a lecke _notebook.ipynb_ fájljában. A fájlban egy új adatkeret mutatja a tök vékánkénti árát. Ügyelj arra, hogy a jegyzetfüzeteket Visual Studio Code-ban futtathasd.

### Előkészületek

Emlékeztetőül: azért töltöd be ezeket az adatokat, hogy kérdéseket tehess fel velük kapcsolatban. 

- Mikor érdemes tököt venni? 
- Milyen árat várhatok egy láda apró tökért?
- Félvékás kosarakban vegyem meg őket, vagy egy 1 1/9 vékás dobozban?
Folytassuk az adatok vizsgálatát.

Az előző leckében létrehoztál egy Pandas-adatkeretet, és feltöltötted az eredeti adatkészlet egy részével, az árakat vékánként egységesítve. Ezzel azonban csak körülbelül 400 adatpontot sikerült összegyűjtened, ráadásul csak az őszi hónapokra vonatkozóan. 

Nézd meg az adatokat, amelyeket előre betöltöttünk a leckéhez tartozó jegyzetfüzetbe. Az adatok betöltve találhatók, és egy kezdeti szórásdiagram is készült a havi adatok bemutatására. Az adatok további tisztításával talán részletesebben megismerhetjük azok jellegét.

## Lineáris regressziós egyenes

Ahogy az 1. leckében tanultad, a lineáris regressziós feladat célja, hogy olyan egyenest ábrázoljunk, amely:

- **Megmutatja a változók közötti kapcsolatot**. Bemutatja a változók közötti kapcsolatot
- **Előrejelzéseket tesz lehetővé**. Pontos előrejelzést ad arról, hogy egy új adatpont hol helyezkedne el az egyeneshez képest. 
 
A **legkisebb négyzetek módszerén alapuló regresszióra** jellemző, hogy ilyen egyenest húzunk. A „legkisebb négyzetek” kifejezés arra az eljárásra utal, amellyel minimalizáljuk a modellünk teljes hibáját. Minden adatpontnál megmérjük a függőleges távolságot (ezt reziduumnak nevezzük) az adatpont és a regressziós egyenes között.  

Ezeket a távolságokat két fő okból négyzetre emeljük:  

1. **A nagyság számít, nem az előjel:** Azt szeretnénk, hogy a -5-ös hibát ugyanúgy kezeljük, mint az +5-ös hibát. A négyzetre emelés minden értéket pozitívvá tesz.  

2. **A kiugró értékek nagyobb büntetése:** A négyzetre emelés nagyobb súlyt ad a nagyobb hibáknak, így az egyenes közelebb kerül a távol eső pontokhoz.  

Ezután összeadjuk az összes négyzetre emelt értéket. Azt az egyenest keressük, amelynél ez az összeg a lehető legkisebb (a lehető legkisebb érték)— innen ered a „legkisebb négyzetek” elnevezés.  

> **🧮 Mutasd a matematikát** 
> 
> Ez az egyenes, amelyet _legjobban illeszkedő egyenesnek_ nevezünk, a következőképpen fejezhető ki: [egy egyenlettel:](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` a „magyarázó változó”. `Y` a „függő változó”. Az egyenes meredeksége `b` és `a` az y-tengelymetszet, vagyis annak az értéke, hogy `Y` amikor `X = 0`. 
>
>![a meredekség kiszámítása](../../../../translated_images/hu/slope.f3c9d5910ddbfcf9.webp)
>
> Először számítsd ki a meredekséget `b`. Az infografikát készítette: [Jen Looper](https://twitter.com/jenlooper)
>
> Más szóval, a tökadatokkal kapcsolatos eredeti kérdésünkre utalva: „jelezd előre a tök vékánkénti árát a hónap alapján”, `X` az árra utalna, `Y` pedig az értékesítés hónapjára. 
>
>![az egyenlet felírása](../../../../translated_images/hu/calculation.a209813050a1ddb1.webp)
>
> Számítsd ki Y értékét. Ha körülbelül $4-et fizetsz, akkor április van! Az infografikát készítette: [Jen Looper](https://twitter.com/jenlooper)
>
> Az egyenest meghatározó matematikai számításnak figyelembe kell vennie az egyenes meredekségét és a tengelymetszetet is, vagyis azt, hogy hol helyezkedik el `Y` amikor `X = 0`.
>
> Ezeknek az értékeknek a kiszámítási módját a következő oldalon találod: [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Nézd meg ezt az oldalt is: [legkisebb négyzetek kalkulátora](https://www.mathsisfun.com/data/least-squares-calculator.html) , ahol megfigyelheted, hogyan hatnak a számértékek az egyenesre.

## Korreláció

Egy másik megértendő fogalom a **korrelációs együttható** az adott X és Y változók között. Ezt az együtthatót gyorsan megjelenítheted egy szórásdiagramon. Ha az adatpontok rendezett egyenest alkotnak, erős a korreláció; ha az X és Y értékek közötti pontok mindenfelé szétszóródnak, gyenge a korreláció.

Egy jó lineáris regressziós modell korrelációs együtthatója (inkább 1-hez, mint 0-hoz közeli) a legkisebb négyzetek módszerén alapuló regresszióval kapott korrelációs együttható.

✅ Futtasd a leckéhez tartozó jegyzetfüzetet, és nézd meg a Hónap és Ár szórásdiagramját. A tökök értékesítésénél a hónap és az ár közötti kapcsolat a diagram vizuális értelmezése alapján erős vagy gyenge korrelációt mutat? Változik az eredmény, ha a hónap helyett részletesebb mérőszámot használsz, például `Month`helyett, például *az év napját* (azaz az év kezdetétől eltelt napok számát)?

Az alábbi kódban feltételezzük, hogy megtisztítottuk az adatokat, és létrehoztunk egy `new_pumpkins`nevű adatkeretet, az alábbihoz hasonlóan:

Azonosító | Hónap | Az év napja | Változat | Város | Csomagolás | Legalacsonyabb ár | Legmagasabb ár | Ár
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 vékás kartondoboz | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 vékás kartondoboz | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 vékás kartondoboz | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 vékás kartondoboz | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 vékás kartondoboz | 15.0 | 15.0 | 13.636364

> Az adatok tisztítására szolgáló kód itt található: [`notebook.ipynb`](notebook.ipynb). Ugyanazokat a tisztítási lépéseket hajtottuk végre, mint az előző leckében, és kiszámítottuk a `DayOfYear` oszlopot a következő kifejezéssel: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Most, hogy megismerted a lineáris regresszió matematikai hátterét, hozzunk létre egy regressziós modellt, és nézzük meg, meg tudjuk-e jósolni, melyik tökcsomag ára lesz a legkedvezőbb. A tököt ünnepi tökös kerthez vásárlókat érdekelheti ez az információ, hogy optimális csomagokat választhassanak a kertjükhöz.

## Korreláció keresése

[![Gépi tanulás kezdőknek – Korreláció keresése: a lineáris regresszió kulcsa](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Kattints a fenti képre a korreláció rövid videós áttekintéséért.

Az előző leckéből valószínűleg már láttad, hogy a különböző hónapok átlagárai így alakulnak:

<img alt="Average price by month" src="../../../../translated_images/hu/barchart.a833ea9194346d76.webp" width="50%"/>

Ez arra utal, hogy lehet valamilyen korreláció, ezért megpróbálhatunk egy lineáris regressziós modellt tanítani a következők közötti kapcsolat előrejelzésére: `Month` és `Price`között, illetve `DayOfYear` és `Price`között. Az utóbbi kapcsolatot bemutató szórásdiagram így néz ki:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/hu/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Nézzük meg, van-e korreláció a következő függvény használatával: `corr` függvény:

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Úgy tűnik, a korreláció meglehetősen gyenge: `Month` a `DayOfYear`alapján -0,15, a alapján pedig -0,17, de más fontos összefüggés is lehet. Úgy tűnik, az egyes tökfajtákhoz eltérő árhalmazok tartoznak. A feltevés ellenőrzéséhez ábrázoljuk az egyes tökkategóriákat különböző színekkel. Ha átadunk egy `ax` paramétert a `scatter` ábrázolási függvénynek, az összes pontot ugyanazon a grafikonon jeleníthetjük meg:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/hu/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

A vizsgálatunk arra utal, hogy a fajta nagyobb hatással van az összárra, mint az értékesítés tényleges időpontja. Ezt egy oszlopdiagramon is láthatjuk:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/hu/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Egyelőre összpontosítsunk egyetlen tökfajtára, a „süteménytípusra”, és nézzük meg, hogyan hat a dátum az árra:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/hu/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Ha most kiszámítjuk a korrelációt a `Price` és a `DayOfYear` között a `corr` függvény használatával, valami ilyesmit kapunk: `-0.27` — vagyis érdemes prediktív modellt tanítani.

> A lineáris regressziós modell tanítása előtt fontos meggyőződnünk arról, hogy adataink tiszták. A lineáris regresszió nem működik jól hiányzó értékekkel, ezért érdemes eltávolítani az összes üres cellát:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Egy másik megoldás, ha az üres értékeket a megfelelő oszlop átlagával helyettesítjük.

## Egyszerű lineáris regresszió

[![Gépi tanulás kezdőknek – Lineáris és polinomiális regresszió a Scikit-learn használatával](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Kattints a fenti képre a lineáris és polinomiális regresszió rövid videós áttekintéséért.

A lineáris regressziós modell tanításához a **Scikit-learn** könyvtárat használjuk.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Először különválasztjuk a bemeneti értékeket (jellemzők) és a várt kimenetet (címke) külön numpy-tömbökbe:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Megjegyzendő, hogy a bemeneti adatokon `reshape` műveletet kellett végrehajtanunk ahhoz, hogy a lineáris regressziós csomag megfelelően értelmezze őket. A lineáris regresszió bemenetként 2D-s tömböt vár, amelynek minden sora a bemeneti jellemzők egy vektorának felel meg. Mivel esetünkben csak egy bemenetünk van, N&times;× 1 alakú tömbre van szükségünk, ahol N az adatkészlet mérete.

Ezután az adatokat tanító- és tesztadatkészletekre kell bontanunk, hogy a tanítás után ellenőrizhessük a modellünket:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Végül a tényleges lineáris regressziós modell tanítása mindössze két sornyi kódot igényel. Meghatározzuk az `LinearRegression` objektumot, majd a `fit` metódussal illesztjük az adatainkra:

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

A `LinearRegression` objektum a `fit`illesztése után tartalmazza a regresszió összes együtthatóját, amelyek a `.coef_` tulajdonsággal érhetők el. A mi esetünkben csak egy együttható van, amelynek körülbelül `-0.017`kell lennie. Ez azt jelenti, hogy az árak az idő múlásával kissé csökkenni látszanak, de nem túlságosan: naponta körülbelül 2 centtel. A regressziós egyenes és az Y tengely metszéspontját is lekérhetjük a `lin_reg.intercept_` segítségével – az értéke körülbelül `21` lesz a mi esetünkben, ami az év eleji árat jelzi.

Ahhoz, hogy lássuk, mennyire pontos a modellünk, teszthalmazon megjósolhatjuk az árakat, majd megmérhetjük, mennyire állnak közel a becsléseink a várt értékekhez. Ehhez a négyzetes középgyök hiba (RMSE) metrika használható, amely a várt és a becsült értékek közötti különbségek négyzeteinek átlagából vont négyzetgyök.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Úgy tűnik, a hibánk körülbelül 2 pont, ami ~17%. Nem túl jó. A modell minőségének egy másik mutatója a **determinációs együttható**, amelyet így kaphatunk meg:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Ha az értéke 0, az azt jelenti, hogy a modell nem veszi figyelembe a bemeneti adatokat, és úgy működik, mint a *legrosszabb lineáris becslő*, amely egyszerűen az eredmény átlagértéke. Az 1-es érték azt jelenti, hogy minden várt kimenetet tökéletesen meg tudunk jósolni. A mi esetünkben az együttható körülbelül 0,06, ami meglehetősen alacsony.

A tesztadatokat a regressziós egyenessel együtt is ábrázolhatjuk, hogy jobban lássuk, hogyan működik a regresszió a mi esetünkben:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/hu/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polinomiális regresszió

A lineáris regresszió egy másik típusa a polinomiális regresszió. Bár a változók között olykor lineáris kapcsolat van – minél nagyobb a sütőtök térfogata, annál magasabb az ára –, néha ezeket a kapcsolatokat nem lehet síkkal vagy egyenessel ábrázolni. 

✅ Íme [néhány további példa](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) olyan adatokra, amelyeknél alkalmazható a polinomiális regresszió

Nézd meg újra a dátum és az ár közötti kapcsolatot. Szerinted ezt a szórásdiagramot feltétlenül egyenessel kellene elemezni? Nem ingadozhatnak az árak? Ebben az esetben kipróbálhatod a polinomiális regressziót.

✅ A polinomok olyan matematikai kifejezések, amelyek egy vagy több változóból és együtthatóból állhatnak

A polinomiális regresszió görbe vonalat hoz létre, hogy jobban illeszkedjen a nemlineáris adatokhoz. A mi esetünkben, ha négyzetre emelt `DayOfYear` változót is felveszünk a bemeneti adatok közé, parabolikus görbét illeszthetünk az adatainkra, amelynek az év egy adott pontján lesz a minimuma.

A Scikit-learn hasznos [pipeline API-t](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) tartalmaz a különböző adatfeldolgozási lépések összekapcsolására. A **pipeline** becslők **láncolata**. A mi esetünkben olyan pipeline-t hozunk létre, amely először polinomiális jellemzőket ad a modellhez, majd betanítja a regressziót:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

A `PolynomialFeatures(2)` használatával a bemeneti adatok összes másodfokú polinomját felvesszük. A mi esetünkben ez csak annyit jelent, hogy hozzáadjuk a `DayOfYear`<sup>2</sup>-t, de két bemeneti változó, X és Y esetén hozzáadódik az X<sup>2</sup>-et, az XY-t és az Y<sup>2</sup>-t is. Ha szeretnénk, magasabb fokú polinomokat is használhatunk.

A pipeline-ok az eredeti `LinearRegression` objektumhoz hasonlóan használhatók, vagyis `fit` illeszthetjük a pipeline-t, majd a `predict` segítségével lekérhetjük a becslési eredményeket:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

A sima közelítő görbe ábrázolásához a `np.linspace` segítségével egyenletes bemenetiérték-tartományt hozunk létre, ahelyett, hogy közvetlenül a rendezetlen tesztadatokat ábrázolnánk (amelyek cikkcakkos vonalat eredményeznének):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Íme a tesztadatokat és a közelítő görbét bemutató grafikon:

<img alt="Polynomial regression" src="../../../../translated_images/hu/poly-results.ee587348f0f1f60b.webp" width="50%" />

A polinomiális regresszióval valamivel alacsonyabb RMSE-t és magasabb determinációs együtthatót érhetünk el, de a javulás nem jelentős. Más jellemzőket is figyelembe kell vennünk!

> Látható, hogy a sütőtök legalacsonyabb árait valamikor Halloween környékén figyelhetjük meg. Hogyan magyaráznád ezt? 

🎃 Gratulálunk, létrehoztál egy modellt, amely segíthet a pitéhez való sütőtök árának előrejelzésében. Valószínűleg ugyanezt az eljárást az összes sütőtökfajtára megismételhetnéd, de ez fárasztó lenne. Most tanuljuk meg, hogyan vehetjük figyelembe a sütőtök fajtáját a modellünkben!

## Kategorikus jellemzők

Ideális esetben ugyanazzal a modellel szeretnénk különböző sütőtökfajták árait megjósolni. A `Variety` oszlop azonban némileg eltér az olyan oszlopoktól, mint a `Month`oszlop, mert nem numerikus értékeket tartalmaz. Az ilyen oszlopokat **kategorikusnak**.

[![Gépi tanulás kezdőknek – Kategorikus jellemzők alapján végzett előrejelzés lineáris regresszióval](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Kattints a fenti képre, ha rövid videós áttekintést szeretnél a kategorikus jellemzők használatáról.

Itt láthatod, hogyan függ az átlagár a fajtától:

<img alt="Average price by variety" src="../../../../translated_images/hu/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Ahhoz, hogy figyelembe vegyük a fajtát, először numerikus formára kell alakítanunk, vagyis **kódolnunk** kell. Ezt többféleképpen is megtehetjük:

* Az egyszerű **numerikus kódolás** létrehoz egy táblázatot a különböző fajtákról, majd a fajta nevét a táblázatban szereplő indexére cseréli. Lineáris regresszióhoz ez nem a legjobb megoldás, mert a lineáris regresszió az index tényleges számértékét veszi figyelembe, és egy együtthatóval megszorozva hozzáadja az eredményhez. A mi esetünkben az index és az ár közötti kapcsolat egyértelműen nemlineáris, még akkor is, ha ügyelünk arra, hogy az indexeket valamilyen meghatározott sorrendbe rendezzük.
* **Az one-hot kódolás** a `Variety` oszlopot 4 különböző oszlopra cseréli, minden fajtához egyet. Minden oszlop értéke `1` lesz, ha az adott sor az adott fajtához tartozik, különben pedig `0` . Ez azt jelenti, hogy a lineáris regresszióban négy együttható szerepel, minden sütőtökfajtához egy, amelyek az adott fajta „kezdőáráért” felelnek (vagy pontosabban a „felárért”) .

Az alábbi kód bemutatja, hogyan kódolhatunk egy fajtát one-hot módon:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 AZONOSÍTÓ | FAIRYTALE | MINIATURE | MIXED HEIRLOOM VARIETIES | PIE TYPE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Ahhoz, hogy a lineáris regressziót one-hot kódolással előállított fajtával tanítsuk be bemenetként, csak a `X` értékét kell inicializálnunk, és az `y` adatokat megfelelően megadnunk:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

A kód többi része megegyezik azzal, amit korábban a lineáris regresszió betanításához használtunk. Ha kipróbálod, látni fogod, hogy a négyzetes hiba átlaga nagyjából ugyanakkora, viszont a determinációs együttható jóval magasabb (~77%). Még pontosabb becslésekhez több kategorikus jellemzőt is figyelembe vehetünk, valamint numerikus jellemzőket, például a `Month` -t vagy a `DayOfYear`-t. Egyetlen nagy jellemzőtömb létrehozásához használhatjuk a `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Itt a `City` -t és a `Package` típust is figyelembe vesszük, így az RMSE 2,84 (10.5%), a determinációs együttható pedig 0,94!

## Az egész összeállítása

A legjobb modell létrehozásához kombinálhatjuk a (one-hot kódolású kategorikus és numerikus) adatokat a fenti példából a polinomiális regresszióval. A kényelem kedvéért itt a teljes kód:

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

Ezzel majdnem 97%-os determinációs együtthatót és 2,23-as RMSE-t kell kapnunk (~8%-os becslési hiba).

| Modell | RMSE | Determinációs együttható |
|-------|-----|---------------|
| `DayOfYear` Lineáris | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polinomiális | 2.73 (17.0%) | 0.08 |
| `Variety` Lineáris | 5.24 (19.7%) | 0.77 |
| Lineáris, összes jellemző | 2.84 (10.5%) | 0.94 |
| Polinomiális, összes jellemző | 2.23 (8.25%) | 0.97 |

🏆 Szép munka! Egyetlen leckében négy regressziós modellt hoztál létre, és 97%-ra javítottad a modell minőségét. A regresszióról szóló utolsó részben a logisztikus regresszióról tanulsz majd, amellyel kategóriákat határozhatsz meg. 

---
## 🚀Kihívás

Próbálj ki több különböző változót ebben a jegyzetfüzetben, és figyeld meg, hogyan függ össze a korreláció a modell pontosságával.

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Ismétlés és önálló tanulás

Ebben a leckében a lineáris regresszióról tanultunk. A regressziónak más fontos típusai is vannak. Olvass a lépésenkénti, Ridge-, Lasso- és Elasticnet-módszerekről. Ha többet szeretnél megtudni, jó tananyag a [Stanford statisztikai tanulás kurzusa](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Feladat 

[Készíts egy modellt](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->