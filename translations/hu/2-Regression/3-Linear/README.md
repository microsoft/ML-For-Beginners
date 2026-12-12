# Regressziós modell készítése a Scikit-learn használatával: négyféle regresszió

## Megjegyzés kezdőknek

Lineáris regressziót akkor használunk, amikor meg szeretnénk jósolni egy **számszerű értéket** (például egy ház árát, a hőmérsékletet vagy az értékesítést).
Úgy működik, hogy megkeresi azt az egyenest, amely a legjobban írja le a bemeneti jellemzők és a kimenet közötti kapcsolatot.

Ebben a leckében a fogalom megértésére összpontosítunk, mielőtt az összetettebb regressziós módszereket vizsgálnánk.
![A lineáris és a polinomiális regresszió infografikája](../../../../translated_images/hu/linear-polynomial.5523c7cb6576ccab.webp)
> Az infografikát készítette: [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Lecke előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Ez a lecke R-ben is elérhető!!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Bevezetés 

Eddig a tökárak adatkészletéből származó mintadatok segítségével vizsgáltad meg, mi a regresszió. Ezt az adatkészletet a lecke során végig használni fogjuk. A Matplotlib segítségével meg is jelenítetted az adatokat.

Most készen állsz arra, hogy mélyebben is megismerkedj a gépi tanulásban használt regresszióval. Az adatok megjelenítése segít értelmezni őket, a gépi tanulás valódi ereje azonban abban rejlik, hogy _modelleket tanítunk_. A modelleket korábbi adatokon tanítjuk, hogy automatikusan feltárják az adatok közötti összefüggéseket. Így olyan új adatok kimeneteit is előre jelezhetik, amelyekkel a modell korábban még nem találkozott.

Ebben a leckében kétféle regresszióról tanulsz többet: _az egyszerű lineáris regresszióról_ és a _polinomiális regresszióról_, valamint az ezek mögött meghúzódó matematikai alapokról. Ezekkel a modellekkel a különböző bemeneti adatok alapján jelezhetjük előre a tökök árát. 

[![Gépi tanulás kezdőknek – A lineáris regresszió megértése](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Kattints a fenti képre a lineáris regresszió rövid videós áttekintéséért.

> A tananyagban abból indulunk ki, hogy csak minimális matematikai előismeretekkel rendelkezel, és igyekszünk az anyagot más területekről érkező tanulók számára is érthetővé tenni. A megértést segítő megjegyzéseket, 🧮 matematikai magyarázatokat, ábrákat és egyéb tanulási eszközöket is találsz majd.

### Előfeltétel

Mostanra már ismerned kell az általunk vizsgált tökadatok szerkezetét. Az adatokat előre betöltve és megtisztítva találod a lecke _notebook.ipynb_ fájljában. A fájlban a tökárak egy új adatkeretben, bushelenként szerepelnek. Győződj meg róla, hogy a Visual Studio Code-ban futtatni tudod ezeket a jegyzetfüzeteket.

### Előkészületek

Emlékeztetőül: azért töltöd be ezeket az adatokat, hogy kérdéseket tehess fel velük kapcsolatban. 

- Mikor a legjobb tököt vásárolni? 
- Milyen árra számíthatok egy láda miniatűr tök esetén?
- Fél busheles kosarakban vegyem meg őket, vagy 1 1/9 busheles dobozban?
Folytassuk az adatok vizsgálatát.

Az előző leckében létrehoztál egy Pandas-adatkeretet, feltöltötted az eredeti adatkészlet egy részével, és bushelenként egységesítetted az árakat. Így azonban csak körülbelül 400 adatpontot tudtál összegyűjteni, és azokat is csak az őszi hónapokból. 

Nézd meg az adatokat a lecke kísérő jegyzetfüzetében. Az adatok előre be vannak töltve, és már készült egy kezdeti szórásdiagram, amely a hónapok szerinti adatokat mutatja. Az adatok további tisztításával talán részletesebben is megismerhetjük azok jellegét.

## Lineáris regressziós egyenes

Ahogy az 1. leckében tanultad, a lineáris regresszió célja, hogy olyan egyenest rajzoljunk, amellyel:

- **Megmutathatjuk a változók közötti kapcsolatokat**. Megmutathatjuk a változók közötti kapcsolatot
- **Előrejelzéseket készíthetünk**. Pontosan megjósolhatjuk, hogy egy új adatpont hol helyezkedne el ehhez az egyeneshez képest. 
 
Jellemzően a **legkisebb négyzetek módszerével végzett regresszió** ilyen típusú egyenest húz. A „legkisebb négyzetek” elnevezés arra a folyamatra utal, amely során minimalizáljuk a modellünk teljes hibáját. Minden adatpont esetében megmérjük a függőleges távolságot (amit reziduumnak nevezünk) a tényleges pont és a regressziós egyenes között.  

Ezeket a távolságokat két fő okból négyzetre emeljük:  

1. **A nagyság számít, nem az előjel:** A -5-ös hibát ugyanúgy szeretnénk kezelni, mint az +5-öst. A négyzetre emelés minden értéket pozitívvá tesz.  

2. **A kiugró értékek nagyobb súlyt kapnak:** A négyzetre emelés nagyobb súlyt ad a nagyobb hibáknak, így az egyenes közelebb kerül a távolabb eső pontokhoz.  

Ezután összeadjuk ezeket a négyzetre emelt értékeket. Az a célunk, hogy megtaláljuk azt az egyenest, amelynél ez az összeg a lehető legkisebb (a lehető legkisebb érték)—innen ered a „legkisebb négyzetek” elnevezés.  

> **🧮 Mutasd a matematikát** 
> 
> Ez az egyenes, amelyet _legjobb illeszkedésű egyenesnek_ a következő egyenlettel fejezhető ki [egy egyenlet:](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` a „magyarázó változó”. `Y` a „függő változó”. Az egyenes meredeksége `b` és `a` a y-tengelymetszet, vagyis annak az értéke, hogy `Y` amikor `X = 0`. 
>
>![a meredekség kiszámítása](../../../../translated_images/hu/slope.f3c9d5910ddbfcf9.webp)
>
> Először számítsd ki a meredekséget `b`. Az infografikát készítette: [Jen Looper](https://twitter.com/jenlooper)
>
> Más szóval, az eredeti tökökkel kapcsolatos kérdésünkre utalva: „jósoljuk meg a tök bushelenkénti árát a hónap alapján”, `X` az árra utalna, `Y` pedig az értékesítés hónapjára. 
>
>![az egyenlet felírása](../../../../translated_images/hu/calculation.a209813050a1ddb1.webp)
>
> Számítsd ki Y értékét. Ha körülbelül $4-et fizetsz, akkor április van! Az infografikát készítette: [Jen Looper](https://twitter.com/jenlooper)
>
> Az egyenest meghatározó matematikai számításnak figyelembe kell vennie az egyenes meredekségét, amely a tengelymetszéstől, vagyis attól is függ, hogy `Y` hol helyezkedik el, amikor `X = 0`.
>
> Az értékek kiszámításának módszerét a következő oldalon láthatod: [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Látogass el ide is: [ez a legkisebb négyzetek módszerén alapuló kalkulátor](https://www.mathsisfun.com/data/least-squares-calculator.html) hogy lásd, hogyan hatnak a számok értékei az egyenesre.

## Korreláció

Egy további megismerendő fogalom a **korrelációs együttható** a megadott X és Y változók között. Ezt az együtthatót gyorsan megjelenítheted egy szórásdiagramon. Ha az adatpontok rendezett egyenes mentén szóródnak, a korreláció erős; ha az X és Y változók adatpontjai összevissza helyezkednek el, a korreláció gyenge.

Egy jó lineáris regressziós modellnek magas (értéke van, amely közelebb áll az 1-hez, mint a 0-hoz) korrelációs együtthatója, amelyet a legkisebb négyzetek módszerével végzett regresszióval és egy regressziós egyenessel számítunk ki.

✅ Futtasd a leckéhez tartozó jegyzetfüzetet, és nézd meg a Hónap és Ár szórásdiagramját. A tökeladások hónap és ár közötti kapcsolatát mutató adatok vizuális értelmezésed szerint erős vagy gyenge korrelációt mutatnak? Változik ez, ha a hónap helyett finomabb felbontású mértéket használsz, például a `Month`értékét, vagyis a *év napját* (azaz az év kezdetétől eltelt napok számát?)?

Az alábbi kódban feltételezzük, hogy megtisztítottuk az adatokat, és kaptunk egy `new_pumpkins`nevű adatkeretet, az alábbihoz hasonlóan:

Azonosító | Hónap | DayOfYear | Fajta | Város | Csomagolás | Legalacsonyabb ár | Legmagasabb ár | Ár
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 busheles kartondobozok | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 busheles kartondobozok | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 busheles kartondobozok | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 busheles kartondobozok | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 busheles kartondobozok | 15.0 | 15.0 | 13.636364

> Az adatok tisztítására szolgáló kód itt érhető el: [`notebook.ipynb`](notebook.ipynb). Ugyanazokat a tisztítási lépéseket hajtottuk végre, mint az előző leckében, és kiszámítottuk a `DayOfYear` oszlopot a következő kifejezéssel: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Most, hogy már érted a lineáris regresszió matematikai hátterét, készítsünk egy regressziós modellt, és nézzük meg, meg tudjuk-e jósolni, melyik tökcsomag ára lesz a legkedvezőbb. A tököket ünnepi tökös kertbe vásárlókat érdekelheti ez az információ, hogy optimalizálhassák a kerthez szükséges tökcsomagok beszerzését.

## Korreláció keresése

[![Gépi tanulás kezdőknek – Korreláció keresése: a lineáris regresszió kulcsa](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Kattints a fenti képre a korreláció rövid videós áttekintéséért.

Az előző leckéből valószínűleg már láttad, hogy a különböző hónapok átlagárai így alakulnak:

<img alt="Average price by month" src="../../../../translated_images/hu/barchart.a833ea9194346d76.webp" width="50%"/>

Ez arra utal, hogy lehet valamiféle korreláció, és megpróbálhatunk egy lineáris regressziós modellt tanítani a következők közötti kapcsolat előrejelzésére: `Month` és `Price`, illetve a következők között: `DayOfYear` és `Price`. Az alábbi szórásdiagram az utóbbi kapcsolatot mutatja:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/hu/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Nézzük meg, van-e korreláció a következő `corr` függvény használatával:

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Úgy tűnik, hogy a korreláció meglehetősen gyenge: -0,15 a `Month` alapján, és -0,17 a `DayOfYear`alapján. Lehetséges azonban, hogy egy másik fontos összefüggés is van. Úgy tűnik, hogy a különböző tökfajtákhoz különböző árhalmazok tartoznak. A feltevés ellenőrzéséhez ábrázoljuk az egyes tökkategóriákat különböző színekkel. Egy `ax` paraméter átadásával a `scatter` ábrázoló függvénynek az összes pontot megjeleníthetjük ugyanazon a grafikonon:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/hu/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Vizsgálatunk arra utal, hogy a fajta nagyobb hatással van az összárra, mint az értékesítés tényleges dátuma. Ezt oszlopdiagramon is láthatjuk:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/hu/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Egyelőre összpontosítsunk csak egy tökfajtára, a „pite típusúra”, és nézzük meg, milyen hatással van a dátum az árra:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/hu/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Ha most kiszámítjuk a korrelációt a következők között: `Price` és `DayOfYear` a `corr` függvény használatával, valami ilyesmit kapunk: `-0.27` —ami azt jelenti, hogy érdemes prediktív modellt tanítani.

> Lineáris regressziós modell tanítása előtt fontos meggyőződni arról, hogy adataink tiszták. A lineáris regresszió nem működik jól hiányzó értékekkel, ezért érdemes eltávolítani az összes üres cellát:

```python
pie_pumpkins.dropna(inplace=True)
pie_pumpkins.info()
```

Másik megoldásként az üres értékeket az adott oszlop átlagával is helyettesíthetjük.

## Egyszerű lineáris regresszió

[![Gépi tanulás kezdőknek – Lineáris és polinomiális regresszió a Scikit-learn használatával](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Kattints a fenti képre a lineáris és polinomiális regresszió rövid videós áttekintéséért.

A lineáris regressziós modell tanításához a **Scikit-learn** könyvtárat használjuk.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Először különválasztjuk a bemeneti értékeket (jellemzők) és az elvárt kimenetet (címke) külön numpy-tömbökbe:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Ne feledd, hogy a bemeneti adatokon végre kellett hajtanunk a `reshape` műveletet ahhoz, hogy a lineáris regressziós csomag megfelelően értelmezze őket. A lineáris regresszió bemenetként 2D-s tömböt vár, amelynek minden sora egy bemeneti jellemzőkből álló vektornak felel meg. Mivel esetünkben csak egy bemenetünk van, N&times;× 1 alakú tömbre van szükségünk, ahol N az adatkészlet mérete.

Ezután fel kell osztanunk az adatokat tanító- és tesztadatokra, hogy a modell tanítása után ellenőrizhessük annak teljesítményét:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Végül maga a lineáris regressziós modell tanítása mindössze két sornyi kódot igényel. Létrehozzuk az `LinearRegression` objektumot, majd az adatokhoz illesztjük a `fit` metódussal:

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

A `LinearRegression` illesztés utáni `fit`illesztés tartalmazza az összes regressziós együtthatót, amelyek a(z) `.coef_` tulajdonsággal érhetők el. A mi esetünkben csak egy együttható van, amelynek értéke körülbelül `-0.017`. Ez azt jelenti, hogy úgy tűnik, az árak idővel kissé csökkennek, de nem túlságosan: naponta körülbelül 2 centtel. A regressziós egyenes és az Y tengely metszéspontját is lekérhetjük a(z) `lin_reg.intercept_` – az értéke körülbelül `21` a mi esetünkben, ami az év eleji árat jelzi.

Ha szeretnénk látni, mennyire pontos a modellünk, megjósolhatjuk az árakat egy tesztadathalmazon, majd megmérhetjük, hogy az előrejelzéseink mennyire állnak közel a várt értékekhez. Ezt a négyzetes átlaghiba négyzetgyökével (RMSE) mérhetjük, amely a várt és az előre jelzett értékek közötti különbségek négyzetes átlagának négyzetgyöke.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Úgy tűnik, a hibánk körülbelül 2 pont, ami ~17%. Nem túl jó. A modell minőségének egy másik mutatója a **determinációs együttható**, amely így számítható ki:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Ha az értéke 0, az azt jelenti, hogy a modell nem veszi figyelembe a bemeneti adatokat, és úgy viselkedik, mint a *legrosszabb lineáris előrejelző*, amely egyszerűen az eredmény átlagértéke. Az 1-es érték azt jelenti, hogy minden várt kimenetet tökéletesen előre tudunk jelezni. A mi esetünkben az együttható körülbelül 0,06, ami meglehetősen alacsony.

A tesztadatokat a regressziós egyenessel együtt is ábrázolhatjuk, hogy jobban lássuk, hogyan működik a regresszió a mi esetünkben:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/hu/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polinomiális regresszió

A lineáris regresszió egy másik típusa a polinomiális regresszió. Bár a változók között néha lineáris kapcsolat van – minél nagyobb a sütőtök térfogata, annál magasabb az ára –, ezek a kapcsolatok néha nem ábrázolhatók síkként vagy egyenes vonalként. 

✅ Íme [néhány további példa](https://online.stat.psu.edu/stat501/lesson/9/9.8) olyan adatokra, amelyeknél polinomiális regresszió alkalmazható

Nézd meg újra a Dátum és az Ár közötti kapcsolatot. Úgy tűnik a szórásdiagram alapján, hogy ezt feltétlenül egyenessel kell elemezni? Nem ingadozhatnak az árak? Ebben az esetben kipróbálhatod a polinomiális regressziót.

✅ A polinomok olyan matematikai kifejezések, amelyek egy vagy több változóból és együtthatóból állhatnak

A polinomiális regresszió görbe vonalat hoz létre, hogy jobban illeszkedjen a nemlineáris adatokhoz. A mi esetünkben, ha egy négyzetre emelt `DayOfYear` változót is felveszünk a bemeneti adatok közé, parabolikus görbével illeszthetjük az adatainkat, amelynek az év egy bizonyos pontján minimuma lesz.

A Scikit-learn egy hasznos [pipeline API-t](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) kínál az adatfeldolgozás különböző lépéseinek egyesítésére. Egy **pipeline** becslők **láncolata**. A mi esetünkben olyan pipeline-t hozunk létre, amely először polinomiális jellemzőket ad a modellünkhöz, majd betanítja a regressziót:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

A `PolynomialFeatures(2)` használata azt jelenti, hogy a bemeneti adatokból az összes másodfokú polinomot figyelembe vesszük. A mi esetünkben ez csak ennyit jelent: `DayOfYear`<sup>2</sup>, de ha két bemeneti változónk van, X és Y, ez hozzáadja az X<sup>2</sup>, az XY-t és az Y<sup>2</sup>. Ha szeretnénk, magasabb fokú polinomokat is használhatunk.

A pipeline-ok ugyanúgy használhatók, mint az eredeti `LinearRegression` objektum; vagyis a pipeline-t `fit` illeszthetjük, majd a(z) `predict` segítségével kérhetjük le az előrejelzési eredményeket:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

A sima közelítő görbe ábrázolásához a(z) `np.linspace` függvényt használjuk, hogy egyenletes bemeneti értéktartományt hozzunk létre, ahelyett, hogy közvetlenül a rendezetlen tesztadatokat ábrázolnánk (amely cikkcakkos vonalat eredményezne):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Íme a tesztadatokat és a közelítő görbét bemutató grafikon:

<img alt="Polynomial regression" src="../../../../translated_images/hu/poly-results.ee587348f0f1f60b.webp" width="50%" />

A polinomiális regresszióval valamivel alacsonyabb RMSE-t és magasabb determinációs együtthatót érhetünk el, de a javulás nem jelentős. Más jellemzőket is figyelembe kell vennünk!

> Látható, hogy a sütőtök legalacsonyabb árait Halloween környékén figyelhetjük meg. Hogyan magyaráznád ezt? 

🎃 Gratulálunk, létrehoztál egy modellt, amely segíthet előre jelezni a sütőtöknek való tök árát. Valószínűleg ugyanezt az eljárást minden tökfajtánál megismételhetnéd, de ez fárasztó lenne. Most tanuljuk meg, hogyan vehetjük figyelembe a modellünkben a tök fajtáját!

## Kategorikus jellemzők

Ideális esetben ugyanazzal a modellel szeretnénk előre jelezni a különböző tökfajták árait. Azonban a `Variety` oszlop némileg eltér az olyan oszlopoktól, mint a(z) `Month`, mert nem numerikus értékeket tartalmaz. Az ilyen oszlopokat **kategorikusnak**.

[![Gépi tanulás kezdőknek – Kategorikus jellemzők előrejelzése lineáris regresszióval](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 A kategorikus jellemzők használatának rövid videós áttekintéséhez kattints a fenti képre.

Itt láthatod, hogyan függ az átlagár a fajtától:

<img alt="Average price by variety" src="../../../../translated_images/hu/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Ahhoz, hogy figyelembe vegyük a fajtát, először numerikus formára kell alakítanunk, vagyis **kódolnunk** kell. Ezt többféleképpen is megtehetjük:

* Az egyszerű **numerikus kódolás** létrehoz egy táblázatot a különböző fajtákról, majd a fajta nevét a táblázatban szereplő indexre cseréli. Lineáris regresszióhoz ez nem a legjobb megoldás, mert a lineáris regresszió az index tényleges numerikus értékét veszi alapul, és egy együtthatóval megszorozva hozzáadja az eredményhez. A mi esetünkben az indexszám és az ár közötti kapcsolat egyértelműen nemlineáris, még akkor is, ha gondoskodunk arról, hogy az indexek valamilyen meghatározott sorrendben legyenek.
* **Az egy-az-n kódolás** a(z) `Variety` oszlopot 4 különböző oszlopra cseréli, minden fajtához egyet. Minden oszlop értéke `1` lesz, ha az adott sor a megfelelő fajtához tartozik, és `0` egyébként. Ez azt jelenti, hogy a lineáris regresszióban négy együttható lesz, minden tökfajtához egy, amelyek az adott fajta „kezdőárát” (vagy inkább „felárát”) határozzák meg.

Az alábbi kód megmutatja, hogyan kódolhatjuk a fajtát egy-az-n módon:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 AZONOSÍTÓ | MESEBELI | MINIATŰR | VEGYES ÖRÖKZÖLD FAJTÁK | SÜTŐTÖK
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Ahhoz, hogy a lineáris regressziót az egy-az-n módon kódolt fajtával tanítsuk be bemenetként, csak inicializálnunk kell a(z) `X` -t, és `y` megfelelően előkészíteni az adatokat:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

A kód többi része megegyezik azzal, amit fentebb a lineáris regresszió betanításához használtunk. Ha kipróbálod, látni fogod, hogy a négyzetes átlaghiba nagyjából ugyanakkora, viszont a determinációs együttható jóval magasabb (~77%). Még pontosabb előrejelzésekhez további kategorikus jellemzőket, valamint numerikus jellemzőket is figyelembe vehetünk, például a(z) `Month` vagy a(z) `DayOfYear`értékét. Az összes jellemzőt egyetlen nagy tömbbe rendezhetjük a(z) `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Itt figyelembe vesszük a(z) `City` értékét is, valamint a `Package` típust, így az RMSE 2,84 (10.5%), a determinációs együttható pedig 0,94!

## Mindent egybevetve

A legjobb modell létrehozásához kombinálhatjuk a(z) (egy-az-n módon kódolt kategorikus + numerikus) adatokat a fenti példából a polinomiális regresszióval. Az alábbiakban a teljes kódot találod:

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

Ezzel közel 97%-os determinációs együtthatót és RMSE=2,23 értéket kapunk (~8%-os előrejelzési hiba).

| Modell | RMSE | Determinációs együttható |
|-------|-----|---------------|
| `DayOfYear` Lineáris | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polinomiális | 2.73 (17.0%) | 0.08 |
| `Variety` Lineáris | 5.24 (19.7%) | 0.77 |
| Lineáris, összes jellemzővel | 2.84 (10.5%) | 0.94 |
| Polinomiális, összes jellemzővel | 2.23 (8.25%) | 0.97 |

🏆 Szép munka! Egyetlen leckében négy regressziós modellt hoztál létre, és 97%-ra javítottad a modell minőségét. A regresszióról szóló utolsó részben a logisztikus regresszióról tanulsz majd, amellyel kategóriákat határozhatsz meg. 

---
## 🚀 Kihívás

Próbálj ki több különböző változót ebben a jegyzetfüzetben, és figyeld meg, hogyan függ össze a korreláció a modell pontosságával.

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Ismétlés és önálló tanulás

Ebben a leckében a lineáris regresszióról tanultunk. A regressziónak más fontos típusai is vannak. Olvass a lépésenkénti, Ridge-, Lasso- és Elasticnet-technikákról. Ha többet szeretnél megtudni, érdemes elvégezned a következő kurzust: [Stanfordi statisztikai tanulás kurzus](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Feladat 

[Készíts modellt](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->