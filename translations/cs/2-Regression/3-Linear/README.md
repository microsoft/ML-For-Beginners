# Vytvoření regresního modelu pomocí Scikit-learn: čtyři způsoby regrese

## Poznámka pro začátečníky

Lineární regrese se používá, když chceme předpovědět **číselnou hodnotu** (například cenu domu, teplotu nebo tržby).
Funguje tak, že najde přímku, která nejlépe vystihuje vztah mezi vstupními příznaky a výstupem.

V této lekci se zaměříme na pochopení konceptu, než prozkoumáme pokročilejší regresní techniky.
![Infografika porovnávající lineární a polynomickou regresi](../../../../translated_images/cs/linear-polynomial.5523c7cb6576ccab.webp)
> Infografiku vytvořil [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Tato lekce je dostupná v jazyce R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Úvod 

Dosud jste na příkladu dat shromážděných z datové sady o cenách dýní, kterou budeme používat po celou tuto lekci, zkoumali, co je regrese. Také jste si ji vizualizovali pomocí Matplotlib.

Nyní jste připraveni ponořit se hlouběji do regrese ve strojovém učení. Vizualizace vám sice umožňuje porozumět datům, skutečná síla strojového učení však spočívá v _trénování modelů_. Modely se trénují na historických datech, aby automaticky zachytily závislosti v datech, a umožňují předpovídat výsledky pro nová data, která model dosud neviděl.

V této lekci se dozvíte více o dvou typech regrese: _základní lineární regresi_ a _polynomické regresi_, a také o matematických základech těchto technik. Tyto modely nám umožní předpovídat ceny dýní na základě různých vstupních dat. 

[![Strojové učení pro začátečníky – pochopení lineární regrese](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Kliknutím na obrázek výše zobrazíte krátké video s přehledem lineární regrese.

> V celém tomto kurikulu předpokládáme jen minimální znalosti matematiky a snažíme se učivo zpřístupnit studentům z jiných oborů. Všímejte si proto poznámek, 🧮 matematických vysvětlivek, diagramů a dalších výukových pomůcek, které vám pomohou látku pochopit.

### Předpoklady

Strukturu dat o dýních, která zkoumáme, už byste měli znát. Předem načtená a vyčištěná data najdete v souboru _notebook.ipynb_ . V souboru jsou ceny dýní uvedeny za bušl v novém datovém rámci. Ujistěte se, že tyto notebooky můžete spouštět v jádrech ve Visual Studio Code.

### Příprava

Připomínáme, že tato data načítáte proto, abyste se jich mohli ptát. 

- Kdy je nejlepší čas na nákup dýní? 
- Jakou cenu mohu očekávat za bedýnku miniaturních dýní?
- Mám je koupit v košících o objemu půl bušlu, nebo v krabici o objemu 1 1/9 bušlu?
Pokračujme v prozkoumávání těchto dat.

V předchozí lekci jste vytvořili datový rámec Pandas a naplnili ho částí původní datové sady, přičemž jste ceny sjednotili na cenu za bušl. Tímto způsobem jste však získali jen asi 400 datových bodů, a to pouze za podzimní měsíce. 

Podívejte se na data předem načtená v doprovodném notebooku k této lekci. Data jsou předem načtená a počáteční bodový graf zobrazuje údaje o měsících. Možná se o povaze dat dozvíme více, když je ještě lépe vyčistíme.

## Přímka lineární regrese

Jak jste se dozvěděli v lekci 1, cílem úlohy lineární regrese je vykreslit přímku, která:

- **Zobrazuje vztahy mezi proměnnými**. Zobrazuje vztah mezi proměnnými
- **Umožňuje předpovídat**. Umožňuje přesně předpovědět, kde se nový datový bod vzhledem k této přímce nachází. 
 
Pro **regresi metodou nejmenších čtverců** je typické vykreslit tento typ přímky. Termín „nejmenší čtverce“ označuje postup, při kterém minimalizujeme celkovou chybu našeho modelu. U každého datového bodu změříme svislou vzdálenost (nazývanou reziduum) mezi skutečným bodem a naší regresní přímkou.  

Tyto vzdálenosti umocňujeme na druhou ze dvou hlavních důvodů:  

1. **Velikost bez ohledu na směr:** Chceme, aby chyba -5 měla stejnou váhu jako chyba +5. Umocněním na druhou budou všechny hodnoty kladné.  

2. **Větší penalizace odlehlých hodnot:** Umocnění na druhou dává větší váhu větším chybám, takže přímka zůstává blíže bodům, které jsou daleko.  

Poté všechny tyto umocněné hodnoty sečteme. Naším cílem je najít konkrétní přímku, pro niž je tento konečný součet co nejmenší (nejmenší možná hodnota)— odtud název „nejmenší čtverce“.  

> **🧮 Ukažte mi matematiku** 
> 
> Tuto přímku, nazývanou _přímka nejlepší shody_ lze vyjádřit pomocí [rovnice](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` je „vysvětlující proměnná“. `Y` je „závislá proměnná“. Směrnice přímky je `b` a `a` je průsečík s osou y, který označuje hodnotu `Y` když `X = 0`. 
>
>![výpočet směrnice](../../../../translated_images/cs/slope.f3c9d5910ddbfcf9.webp)
>
> Nejprve vypočítejte směrnici `b`. Infografiku vytvořil [Jen Looper](https://twitter.com/jenlooper)
>
> Jinými slovy, s ohledem na původní otázku týkající se našich dat o dýních: „předpovědět cenu dýně za bušl podle měsíce“, `X` by označovalo cenu a `Y` by označovalo měsíc prodeje. 
>
>![dokončení rovnice](../../../../translated_images/cs/calculation.a209813050a1ddb1.webp)
>
> Vypočítejte hodnotu Y. Pokud platíte přibližně $4, musí být duben! Infografiku vytvořil [Jen Looper](https://twitter.com/jenlooper)
>
> Matematický výpočet přímky musí vyjadřovat její směrnici, která závisí také na průsečíku, tedy na tom, kde se nachází `Y` když `X = 0`.
>
> Postup výpočtu těchto hodnot si můžete prohlédnout na webu [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Navštivte také [tuto kalkulačku nejmenších čtverců](https://www.mathsisfun.com/data/least-squares-calculator.html) a sledujte, jak hodnoty čísel ovlivňují přímku.

## Korelace

Dalším pojmem, kterému je třeba porozumět, je **korelační koeficient** mezi danými proměnnými X a Y. Tento koeficient můžete rychle vizualizovat pomocí bodového grafu. Graf s body rozloženými podél přímky vykazuje vysokou korelaci, zatímco graf s body rozptýlenými všude mezi hodnotami X a Y vykazuje korelaci nízkou.

Dobrý model lineární regrese bude mít vysoký (bližší hodnotě 1 než 0) Korelační koeficient při použití metody nejmenších čtverců s regresní přímkou.

✅ Spusťte notebook doprovázející tuto lekci a podívejte se na bodový graf měsíce a ceny. Zdá se vám podle vizuálního posouzení grafu, že mezi měsícem a cenou dýní při prodeji existuje vysoká, nebo nízká korelace? Změní se to, pokud místo `Month`použijete přesnější měření, například *den v roce* (tedy počet dní od začátku roku)?

V následujícím kódu budeme předpokládat, že jsme data vyčistili a získali datový rámec s názvem `new_pumpkins`, podobný následujícímu:

ID | Měsíc | Den v roce | Odrůda | Město | Balení | Nejnižší cena | Nejvyšší cena | Cena
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364

> Kód pro vyčištění dat je k dispozici v souboru [`notebook.ipynb`](notebook.ipynb). Provedli jsme stejné kroky čištění jako v předchozí lekci a vypočítali jsme sloupec `DayOfYear` pomocí následujícího výrazu: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Nyní, když rozumíte matematickým základům lineární regrese, vytvořme regresní model a zjistěme, zda dokážeme předpovědět, které balení dýní bude mít nejvýhodnější cenu. Někdo, kdo kupuje dýně na sváteční dýňové slavnosti, by tyto informace mohl využít k optimalizaci nákupu balení dýní pro slavnost.

## Hledání korelace

[![Strojové učení pro začátečníky – hledání korelace: klíč k lineární regresi](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Kliknutím na obrázek výše zobrazíte krátké video s přehledem korelace.

Z předchozí lekce jste si pravděpodobně všimli, že průměrná cena v jednotlivých měsících vypadá takto:

<img alt="Average price by month" src="../../../../translated_images/cs/barchart.a833ea9194346d76.webp" width="50%"/>

To naznačuje, že by mezi těmito údaji mohla existovat korelace, a můžeme zkusit natrénovat model lineární regrese, který předpoví vztah mezi `Month` a `Price`, nebo mezi `DayOfYear` a `Price`. Zde je bodový graf znázorňující druhý z těchto vztahů:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/cs/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Podívejme se, zda mezi údaji existuje korelace, pomocí funkce `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Zdá se, že korelace je poměrně nízká: -0,15 podle `Month` a -0,17 podle `DayOfYear`, ale mohl by zde být ještě další důležitý vztah. Zdá se, že různé odrůdy dýní vytvářejí samostatné shluky cen. Tuto hypotézu ověříme tak, že každou kategorii dýní vykreslíme jinou barvou. Předáním parametru `ax` funkci `scatter` můžeme vykreslit všechny body v jednom grafu:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/cs/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Naše zkoumání naznačuje, že odrůda ovlivňuje celkovou cenu více než samotné datum prodeje. Můžeme to vidět na sloupcovém grafu:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/cs/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Zaměřme se nyní pouze na jednu odrůdu dýní, „pie type“, a podívejme se, jak datum ovlivňuje cenu:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/cs/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Pokud nyní vypočítáme korelaci mezi `Price` a `DayOfYear` pomocí funkce `corr` , dostaneme přibližně `-0.27` — což znamená, že má smysl natrénovat prediktivní model.

> Před trénováním modelu lineární regrese je důležité ověřit, že jsou naše data čistá. Lineární regrese si neporadí dobře s chybějícími hodnotami, proto je vhodné odstranit všechny prázdné buňky:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Dalším přístupem by bylo doplnit tyto chybějící hodnoty průměrnými hodnotami z příslušného sloupce.

## Jednoduchá lineární regrese

[![Strojové učení pro začátečníky – lineární a polynomická regrese pomocí Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Kliknutím na obrázek výše zobrazíte krátké video s přehledem lineární a polynomické regrese.

K trénování našeho modelu lineární regrese použijeme knihovnu **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Začneme oddělením vstupních hodnot (příznaků) a očekávaného výstupu (štítku) do samostatných polí numpy:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Všimněte si, že jsme museli provést `reshape` nad vstupními daty, aby jim balíček Linear Regression správně porozuměl. Linear Regression očekává jako vstup 2D pole, kde každý řádek pole odpovídá vektoru vstupních příznaků. V našem případě máme pouze jeden vstup, a proto potřebujeme pole s tvarem N&times;× 1, kde N je velikost datové sady.

Poté musíme data rozdělit na trénovací a testovací datové sady, abychom mohli model po natrénování ověřit:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Nakonec samotné natrénování modelu lineární regrese zabere jen dva řádky kódu. Definujeme objekt `LinearRegression` a přizpůsobíme ho našim datům pomocí metody `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Objekt `LinearRegression` po `fit`ování obsahuje všechny koeficienty regrese, ke kterým lze přistupovat pomocí vlastnosti `.coef_` . V našem případě je zde pouze jeden koeficient, který by měl být přibližně `-0.017`. To znamená, že ceny s postupem času zřejmě trochu klesají, ale ne příliš, asi o 2 centy denně. Pomocí `lin_reg.intercept_` získáme také průsečík regresní přímky s osou Y – v našem případě bude přibližně `21` , což udává cenu na začátku roku.

Abychom zjistili, jak přesný je náš model, můžeme předpovědět ceny v testovací datové sadě a poté změřit, jak blízko jsou naše předpovědi očekávaným hodnotám. K tomu lze použít střední kvadratickou chybu (RMSE) , což je odmocnina z průměru všech druhých mocnin rozdílů mezi očekávanou a předpovězenou hodnotou.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Naše chyba se zdá být přibližně 2 body, tedy ~17 %. Není to moc dobré. Dalším ukazatelem kvality modelu je **koeficient determinace**, , který lze získat takto:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Pokud je hodnota 0, znamená to, že model nebere vstupní data v úvahu a funguje jako *nejhorší lineární prediktor*, , což je jednoduše průměrná hodnota výsledku. Hodnota 1 znamená, že můžeme dokonale předpovědět všechny očekávané výstupy. V našem případě je koeficient přibližně 0,06, což je poměrně málo.

Můžeme také vykreslit testovací data společně s regresní přímkou, abychom lépe viděli, jak regrese v našem případě funguje:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/cs/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polynomická regrese

Dalším typem lineární regrese je polynomická regrese. Někdy sice mezi proměnnými existuje lineární vztah – čím větší objem dýně, tím vyšší cena –, ale někdy tyto vztahy nelze znázornit rovinou ani přímkou. 

✅ Zde najdete [několik dalších příkladů](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) dat, pro která by se dala použít polynomická regrese

Podívejte se znovu na vztah mezi datem a cenou. Zdá se, že tento bodový graf je nutné analyzovat přímkou? Nemohou ceny kolísat? V takovém případě můžete vyzkoušet polynomickou regresi.

✅ Polynomické výrazy jsou matematické výrazy, které mohou obsahovat jednu nebo více proměnných a koeficientů

Polynomická regrese vytváří zakřivenou křivku, která lépe odpovídá nelineárním datům. V našem případě, pokud do vstupních dat zahrneme druhou mocninu proměnné `DayOfYear` , měli bychom být schopni proložit data parabolou, která bude mít v určitém bodě roku minimum.

Scikit-learn obsahuje užitečné rozhraní [pipeline API](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) pro spojení různých kroků zpracování dat. Jedna **pipeline** je řetězec **odhadovačů**. . V našem případě vytvoříme pipeline, která nejprve do modelu přidá polynomické příznaky a poté natrénuje regresi:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Použití `PolynomialFeatures(2)` znamená, že zahrneme všechny polynomy druhého stupně ze vstupních dat. V našem případě to bude znamenat pouze `DayOfYear`<sup>2</sup>, ale při dvou vstupních proměnných X a Y se přidá X<sup>2</sup>, XY a Y<sup>2</sup>. Pokud chceme, můžeme použít i polynomy vyšších stupňů.

Pipeline lze používat stejně jako původní objekt `LinearRegression` , tedy můžeme `fit` pipeline natrénovat a poté použít `predict` k získání výsledků predikce:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

K vykreslení hladké aproximační křivky použijeme `np.linspace` a vytvoříme rovnoměrný rozsah vstupních hodnot namísto přímého vykreslení neuspořádaných testovacích dat (, která by vytvořila lomenou čáru):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Zde je graf s testovacími daty a aproximační křivkou:

<img alt="Polynomial regression" src="../../../../translated_images/cs/poly-results.ee587348f0f1f60b.webp" width="50%" />

Pomocí polynomické regrese můžeme dosáhnout o něco nižší RMSE a vyššího koeficientu determinace, ale rozdíl není významný. Musíme vzít v úvahu další příznaky!

> Všimněte si, že nejnižší ceny dýní se objevují někdy kolem Halloweenu. Jak si to můžete vysvětlit? 

🎃 Gratulujeme, právě jste vytvořili model, který pomáhá předpovídat cenu dýní na koláč. Stejný postup můžete nejspíš zopakovat pro všechny druhy dýní, ale bylo by to zdlouhavé. Nyní se naučíme, jak v modelu zohlednit odrůdu dýně!

## Kategoriální příznaky

V ideálním případě bychom chtěli pomocí stejného modelu předpovídat ceny různých odrůd dýní. Sloupec `Variety` se však poněkud liší od sloupců, jako je `Month`, protože obsahuje nečíselné hodnoty. Takové sloupce se nazývají **kategoriální**.

[![Strojové učení pro začátečníky – predikce kategoriálních příznaků pomocí lineární regrese](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Kliknutím na obrázek výše zobrazíte krátké video o používání kategoriálních příznaků.

Zde vidíte, jak průměrná cena závisí na odrůdě:

<img alt="Average price by variety" src="../../../../translated_images/cs/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Abychom zohlednili odrůdu, musíme ji nejprve převést do číselné podoby neboli **zakódovat** . Můžeme to udělat několika způsoby:

* Jednoduché **číselné kódování** vytvoří tabulku různých odrůd a poté nahradí název odrůdy indexem v této tabulce. Pro lineární regresi to není nejlepší řešení, protože lineární regrese vezme skutečnou číselnou hodnotu indexu a přičte ji k výsledku vynásobenou určitým koeficientem. V našem případě je vztah mezi číslem indexu a cenou zjevně nelineární, i když zajistíme, aby byly indexy seřazeny určitým způsobem.
* **Kódování one-hot** nahradí sloupec `Variety` čtyřmi různými sloupci, jedním pro každou odrůdu. Každý sloupec bude obsahovat `1` , pokud daný řádek odpovídá určité odrůdě, a `0` v opačném případě. To znamená, že lineární regrese bude mít čtyři koeficienty, jeden pro každou odrůdu dýně, které budou určovat „výchozí cenu“ (nebo spíše „příplatek“) pro danou odrůdu.

Níže uvedený kód ukazuje, jak můžeme odrůdu zakódovat metodou one-hot:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | POHÁDKOVÁ | MINIATURNÍ | SMĚS STARÝCH ODRŮD | NA KOLÁČ
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

K natrénování lineární regrese se vstupem v podobě one-hot zakódované odrůdy stačí inicializovat `X` a `y` správně nastavit data:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Zbytek kódu je stejný jako kód, který jsme výše použili k natrénování lineární regrese. Pokud ho vyzkoušíte, zjistíte, že střední kvadratická chyba je přibližně stejná, ale koeficient determinace je mnohem vyšší (~77%). Chceme-li získat ještě přesnější předpovědi, můžeme zohlednit více kategoriálních příznaků i číselné příznaky, například `Month` nebo `DayOfYear`. K vytvoření jednoho velkého pole příznaků můžeme použít `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Zohledňujeme zde také `City` a `Package` typ, čímž získáme RMSE 2,84 (10.5%)a koeficient determinace 0,94!

## Sestavení celého modelu

Nejlepší model vytvoříme kombinací (one-hot zakódovaných kategoriálních a číselných) dat z výše uvedeného příkladu s polynomickou regresí. Pro usnadnění zde uvádíme kompletní kód:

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

Tím bychom měli získat nejlepší koeficient determinace, téměř 97 %, a RMSE = 2,23 (~8% chyba predikce).

| Model | RMSE | Koeficient determinace |
|-------|-----|---------------|
| `DayOfYear` Lineární | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polynomický | 2.73 (17.0%) | 0.08 |
| `Variety` Lineární | 5.24 (19.7%) | 0.77 |
| Lineární se všemi příznaky | 2.84 (10.5%) | 0.94 |
| Polynomický se všemi příznaky | 2.23 (8.25%) | 0.97 |

🏆 Výborně! V jedné lekci jste vytvořili čtyři regresní modely a zvýšili kvalitu modelu na 97 %. V závěrečné části o regresi se seznámíte s logistickou regresí pro určování kategorií. 

---
## 🚀 Výzva

V tomto zápisníku vyzkoušejte několik různých proměnných a zjistěte, jak souvisí korelace s přesností modelu.

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Opakování a samostudium

V této lekci jsme se naučili lineární regresi. Existují i další důležité typy regrese. Přečtěte si o metodách Stepwise, Ridge, Lasso a Elasticnet. Dobrým kurzem, ve kterém se o nich dozvíte více, je [kurz Stanford Statistical Learning](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Úkol 

[Vytvořte model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->