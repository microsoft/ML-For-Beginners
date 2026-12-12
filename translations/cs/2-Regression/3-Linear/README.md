# Vytvořte regresní model pomocí Scikit-learn: regrese čtyřmi způsoby

## Poznámka pro začátečníky

Lineární regrese se používá, když chceme předpovědět **číselnou hodnotu** (například cenu domu, teplotu nebo prodeje).
Funguje tak, že najde přímku, která nejlépe vystihuje vztah mezi vstupními příznaky a výstupem.

V této lekci se zaměříme na pochopení konceptu, než prozkoumáme pokročilejší regresní techniky.
![Infografika: lineární a polynomiální regrese](../../../../translated_images/cs/linear-polynomial.5523c7cb6576ccab.webp)
> Infografiku vytvořil [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Tato lekce je dostupná v R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Úvod 

Dosud jste se na ukázkových datech získaných z datové sady o cenách dýní, kterou budeme používat po celou tuto lekci, seznámili s regresí. Také jste si data vizualizovali pomocí Matplotlib.

Nyní jste připraveni ponořit se hlouběji do regrese v ML. Vizualizace vám sice umožňuje porozumět datům, skutečná síla strojového učení však spočívá v _trénování modelů_. Modely se trénují na historických datech, aby automaticky zachytily závislosti v datech, a umožňují předpovídat výsledky pro nová data, která model dosud neviděl.

V této lekci se dozvíte více o dvou typech regrese: _základní lineární regresi_ a _polynomiální regresi_, a také o matematických základech těchto technik. Tyto modely nám umožní předpovídat ceny dýní na základě různých vstupních dat. 

[![ML pro začátečníky – porozumění lineární regresi](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Kliknutím na obrázek výše zobrazíte krátký video přehled lineární regrese.

> V celém tomto kurikulu předpokládáme pouze minimální znalosti matematiky a snažíme se látku zpřístupnit studentům z jiných oborů. Všímejte si proto poznámek, zvýrazněných matematických vysvětlení 🧮, diagramů a dalších studijních pomůcek, které vám pomohou látku pochopit.

### Předpoklady

Strukturu dat o dýních, která zkoumáme, už byste měli znát. Předem načtená a vyčištěná data najdete v souboru _notebook.ipynb_ . V souboru jsou ceny dýní uvedeny za bušl v novém datovém rámci. Zkontrolujte, že tyto notebooky můžete spustit v jádrech ve Visual Studio Code.

### Příprava

Připomínáme, že tato data načítáte proto, abyste se jich mohli ptát. 

- Kdy je nejlepší doba na nákup dýní? 
- Jakou cenu mohu očekávat za balení miniaturních dýní?
- Mám je koupit v košících o půl bušlu, nebo v krabici o objemu 1 1/9 bušlů?
Pokračujme v prozkoumávání těchto dat.

V předchozí lekci jste vytvořili datový rámec Pandas a naplnili ho částí původní datové sady; ceny jste převedli na jednotnou cenu za bušl. Takto jste však získali pouze přibližně 400 datových bodů, a to jen za podzimní měsíce. 

Podívejte se na data předem načtená v doprovodném notebooku k této lekci. Data jsou načtená a úvodní bodový graf zobrazuje údaje podle měsíce. Možná získáme o povaze dat podrobnější informace, když je ještě lépe vyčistíme.

## Přímka lineární regrese

Jak jste se dozvěděli v lekci 1, cílem úlohy lineární regrese je vykreslit přímku, která:

- **Zobrazuje vztahy mezi proměnnými**. Zobrazuje vztah mezi proměnnými
- **Umožňuje předpovídat**. Umožňuje přesně předpovídat, kde bude vzhledem k této přímce ležet nový datový bod. 
 
Pro **regresi metodou nejmenších čtverců** je typické vykreslit tento druh přímky. Pojem „nejmenší čtverce“ označuje postup minimalizace celkové chyby našeho modelu. U každého datového bodu měříme svislou vzdálenost (nazývanou reziduum) mezi skutečným bodem a naší regresní přímkou.  

Tyto vzdálenosti umocňujeme na druhou ze dvou hlavních důvodů:  

1. **Velikost místo směru:** Chceme, aby se chyba −5 posuzovala stejně jako chyba +5. Umocněním na druhou získáme vždy kladné hodnoty.  

2. **Větší váha odlehlých hodnot:** Umocnění na druhou přikládá větším chybám větší váhu, a nutí tak přímku zůstat blíže bodům, které leží daleko.  

Všechny tyto umocněné hodnoty pak sečteme. Naším cílem je najít konkrétní přímku, pro kterou je výsledný součet co nejmenší (tedy nejmenší možnou hodnotu)— odtud název „metoda nejmenších čtverců“.  

> **🧮 Ukažte mi matematiku** 
> 
> Tuto přímku, nazývanou _přímka nejlepšího proložení_ lze vyjádřit pomocí [rovnice](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` je „vysvětlující proměnná“. `Y` je „závislá proměnná“. Směrnice přímky je `b` a `a` je průsečík s osou y, tedy hodnota `Y` když `X = 0`. 
>
>![vypočítat směrnici](../../../../translated_images/cs/slope.f3c9d5910ddbfcf9.webp)
>
> Nejprve vypočítejte směrnici `b`. Infografiku vytvořil [Jen Looper](https://twitter.com/jenlooper)
>
> Jinými slovy, pokud se vrátíme k původní otázce týkající se našich dat o dýních: „předpovědět cenu dýně za bušl podle měsíce“, `X` by označovalo cenu a `Y` by označovalo měsíc prodeje. 
>
>![dokončit rovnici](../../../../translated_images/cs/calculation.a209813050a1ddb1.webp)
>
> Vypočítejte hodnotu Y. Pokud platíte přibližně $4, musí být duben! Infografiku vytvořil [Jen Looper](https://twitter.com/jenlooper)
>
> Matematický výpočet přímky musí vyjadřovat její směrnici, která závisí také na průsečíku, tedy na tom, kde se `Y` nachází, když `X = 0`.
>
> Postup výpočtu těchto hodnot si můžete prohlédnout na stránkách [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Navštivte také [tuto kalkulačku metody nejmenších čtverců](https://www.mathsisfun.com/data/least-squares-calculator.html) a podívejte se, jak hodnoty čísel ovlivňují přímku.

## Korelace

Dalším pojmem, kterému je třeba porozumět, je **korelační koeficient** mezi danými proměnnými X a Y. Tento koeficient si můžete rychle vizualizovat pomocí bodového grafu. Graf s datovými body rozloženými v úhledné přímce má vysokou korelaci, zatímco graf s body rozptýlenými všude mezi X a Y má korelaci nízkou.

Dobrý model lineární regrese bude mít vysoký (blíže k 1 než k 0) korelační koeficient při použití metody regrese nejmenších čtverců s regresní přímkou.

✅ Spusťte notebook doprovázející tuto lekci a podívejte se na bodový graf měsíce a ceny. Zdá se podle vašeho vizuálního vyhodnocení, že data vztahující měsíc k ceně při prodeji dýní vykazují vysokou, nebo nízkou korelaci? Změní se to, když místo `Month`použijete jemnější měřítko, např. *den v roce* (tj. počet dní od začátku roku)?

V následujícím kódu předpokládáme, že jsme data vyčistili a získali datový rámec s názvem `new_pumpkins`, podobný následujícímu:

ID | Měsíc | DenVRoce | Odrůda | Město | Balení | Nejnižší cena | Nejvyšší cena | Cena
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/kartony o objemu 9 bušlů | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/kartony o objemu 9 bušlů | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/kartony o objemu 9 bušlů | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/kartony o objemu 9 bušlů | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/kartony o objemu 9 bušlů | 15.0 | 15.0 | 13.636364

> Kód pro vyčištění dat je k dispozici v souboru [`notebook.ipynb`](notebook.ipynb). Provedli jsme stejné kroky čištění jako v předchozí lekci a vypočítali `DayOfYear` sloupec pomocí následujícího výrazu: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Teď, když rozumíte matematickým základům lineární regrese, vytvořme regresní model a zjistěme, zda dokážeme předpovědět, které balení dýní bude mít nejlepší cenu. Někdo, kdo kupuje dýně na sváteční dýňové políčko, by tyto informace mohl využít k optimalizaci nákupu balení dýní pro toto políčko.

## Hledání korelace

[![ML pro začátečníky – hledání korelace: klíč k lineární regresi](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Kliknutím na obrázek výše zobrazíte krátký video přehled korelace.

Z předchozí lekce jste si nejspíš všimli, že průměrná cena v jednotlivých měsících vypadá takto:

<img alt="Average price by month" src="../../../../translated_images/cs/barchart.a833ea9194346d76.webp" width="50%"/>

To naznačuje, že by zde mohla být určitá korelace, a můžeme zkusit natrénovat model lineární regrese, který předpoví vztah mezi `Month` a `Price`, nebo mezi `DayOfYear` a `Price`. Zde je bodový graf znázorňující druhý z těchto vztahů:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/cs/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Podívejme se, zda existuje korelace, pomocí funkce `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Zdá se, že korelace je poměrně malá: −0,15 podle `Month` a −0,17 podle `DayOfYear`, ale mohl by tu být ještě jeden důležitý vztah. Zdá se, že jednotlivým odrůdám dýní odpovídají různé skupiny cen. Tuto hypotézu ověříme tak, že každou kategorii dýní vykreslíme jinou barvou. Předáním parametru `ax` funkci `scatter` můžeme vykreslit všechny body v jednom grafu:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/cs/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Naše zkoumání naznačuje, že odrůda ovlivňuje celkovou cenu více než skutečné datum prodeje. Můžeme to vidět na sloupcovém grafu:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/cs/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Zaměřme se prozatím pouze na jednu odrůdu dýně, „pie type“, a podívejme se, jak datum ovlivňuje cenu:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/cs/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Pokud nyní vypočítáme korelaci mezi `Price` a `DayOfYear` pomocí funkce `corr` , získáme přibližně hodnotu `-0.27` — což znamená, že má smysl natrénovat predikční model.

> Před trénováním modelu lineární regrese je důležité zajistit, aby byla naše data čistá. Lineární regrese nefunguje dobře s chybějícími hodnotami, takže má smysl odstranit všechny prázdné buňky:

```python
pie_pumpkins.dropna(inplace=True)
pie_pumpkins.info()
```

Dalším přístupem by bylo vyplnit prázdné hodnoty průměrnými hodnotami z příslušného sloupce.

## Jednoduchá lineární regrese

[![ML pro začátečníky – lineární a polynomiální regrese pomocí Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Kliknutím na obrázek výše zobrazíte krátký video přehled lineární a polynomiální regrese.

K trénování našeho modelu lineární regrese použijeme knihovnu **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Nejprve rozdělíme vstupní hodnoty (příznaky) a očekávaný výstup (štítek) do samostatných polí NumPy:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Všimněte si, že jsme na vstupních datech museli provést `reshape` , aby jim balíček lineární regrese správně porozuměl. Lineární regrese očekává jako vstup 2D pole, kde každý řádek pole odpovídá vektoru vstupních příznaků. Protože máme v našem případě pouze jeden vstup, potřebujeme pole s tvarem N&times;× 1, kde N je velikost datové sady.

Poté musíme data rozdělit na trénovací a testovací datové sady, abychom mohli po trénování ověřit náš model:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Samotné natrénování modelu lineární regrese nakonec zabere pouze dva řádky kódu. Definujeme objekt `LinearRegression` a přizpůsobíme jej našim datům pomocí metody `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Objekt `LinearRegression` objekt po `fit`ování obsahuje všechny koeficienty regrese, ke kterým lze přistupovat pomocí `.coef_` vlastnosti. V našem případě je zde pouze jeden koeficient, který by měl být přibližně `-0.017`. Znamená to, že ceny s časem zřejmě trochu klesají, ale ne příliš, asi o 2 centy denně. Pomocí `lin_reg.intercept_` můžeme také získat průsečík regresní přímky s osou Y – bude přibližně `21` v našem případě, což označuje cenu na začátku roku.

Abychom zjistili, jak přesný je náš model, můžeme předpovědět ceny v testovací datové sadě a poté změřit, jak blízko jsou naše předpovědi očekávaným hodnotám. K tomu lze použít metriku střední kvadratické chyby (RMSE) , což je odmocnina z průměru všech umocněných rozdílů mezi očekávanou a předpovězenou hodnotou.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Naše chyba se zdá být přibližně 2 body, což je ~17 %. Nic moc. Dalším ukazatelem kvality modelu je **koeficient determinace**, , který lze získat takto:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Pokud je hodnota 0, znamená to, že model nezohledňuje vstupní data a chová se jako *nejhorší lineární prediktor*, , což je jednoduše průměrná hodnota výsledku. Hodnota 1 znamená, že dokážeme dokonale předpovědět všechny očekávané výstupy. V našem případě je koeficient přibližně 0,06, což je poměrně málo.

Můžeme také vykreslit testovací data společně s regresní přímkou, abychom lépe viděli, jak regrese v našem případě funguje:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/cs/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polynomická regrese

Dalším typem lineární regrese je polynomická regrese. Někdy sice mezi proměnnými existuje lineární vztah – čím větší je objem dýně, tím vyšší je její cena –, ale někdy tyto vztahy nelze znázornit rovinou ani přímkou. 

✅ Zde najdete [několik dalších příkladů](https://online.stat.psu.edu/stat501/lesson/9/9.8) dat, pro která by se dala použít polynomická regrese

Podívejte se znovu na vztah mezi datem a cenou. Zdá se vám, že by tento bodový graf měl být nutně analyzován přímkou? Nemohou ceny kolísat? V takovém případě můžete vyzkoušet polynomickou regresi.

✅ Polynomické výrazy jsou matematické výrazy, které mohou obsahovat jednu či více proměnných a koeficientů

Polynomická regrese vytváří zakřivenou čáru, která lépe odpovídá nelineárním datům. Pokud v našem případě zahrneme do vstupních dat umocněnou `DayOfYear` proměnnou, měli bychom být schopni přizpůsobit data parabolickou křivkou, která bude mít v určitém bodě roku minimum.

Scikit-learn obsahuje užitečné rozhraní API pro [pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) kombinování různých kroků zpracování dat. Jedna **pipeline** je řetězec **odhadovačů**. . V našem případě vytvoříme pipeline, která nejprve do modelu přidá polynomické příznaky a poté natrénuje regresi:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Použití `PolynomialFeatures(2)` znamená, že zahrneme všechny polynomy druhého stupně ze vstupních dat. V našem případě to bude znamenat pouze `DayOfYear`<sup>2</sup>, ale při dvou vstupních proměnných X a Y se přidají členy X<sup>2</sup>, XY a Y<sup>2</sup>. V případě potřeby můžeme použít také polynomy vyššího stupně.

Pipeline lze používat stejně jako původní objekt `LinearRegression` ; to znamená, že můžeme `fit` pipeline natrénovat a poté použít `predict` k získání výsledků predikce:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

K vykreslení hladké aproximační křivky použijeme `np.linspace` k vytvoření rovnoměrné řady vstupních hodnot, místo abychom vykreslovali přímo neuspořádaná testovací data ((výsledkem by byla klikatá čára)):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Zde je graf s testovacími daty a aproximační křivkou:

<img alt="Polynomial regression" src="../../../../translated_images/cs/poly-results.ee587348f0f1f60b.webp" width="50%" />

Pomocí polynomické regrese můžeme dosáhnout o něco nižší hodnoty RMSE a vyššího koeficientu determinace, ale rozdíl není významný. Musíme zohlednit další příznaky!

> Můžete vidět, že nejnižší ceny dýní se objevují přibližně kolem Halloweenu. Jak si to vysvětlujete? 

🎃 Gratulujeme, právě jste vytvořili model, který dokáže předpovídat cenu dýní na koláč. Stejný postup můžete zopakovat pro všechny druhy dýní, ale bylo by to zdlouhavé. Pojďme se nyní naučit, jak v modelu zohlednit odrůdu dýně!

## Kategorické příznaky

V ideálním případě bychom chtěli pomocí stejného modelu předpovídat ceny různých odrůd dýní. Sloupec `Variety` se však od sloupců, jako je `Month`, poněkud liší, protože obsahuje nečíselné hodnoty. Takové sloupce se nazývají **kategorické**.

[![Strojové učení pro začátečníky – predikce pomocí kategorických příznaků s lineární regresí](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Krátké video o používání kategorických příznaků zobrazíte kliknutím na obrázek výše.

Zde vidíte, jak průměrná cena závisí na odrůdě:

<img alt="Average price by variety" src="../../../../translated_images/cs/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Abychom zohlednili odrůdu, musíme ji nejprve převést na číselnou podobu neboli **zakódovat** . Můžeme to provést několika způsoby:

* Jednoduché **číselné kódování** vytvoří tabulku různých odrůd a poté nahradí název odrůdy indexem v této tabulce. Pro lineární regresi to není nejlepší řešení, protože lineární regrese bere skutečnou číselnou hodnotu indexu a přičítá ji k výsledku po vynásobení určitým koeficientem. V našem případě je vztah mezi číslem indexu a cenou zjevně nelineární, i když zajistíme, aby byly indexy seřazeny určitým způsobem.
* **One-hot kódování** nahradí sloupec `Variety` 4 různými sloupci, jedním pro každou odrůdu. Každý sloupec bude obsahovat `1` , pokud daný řádek odpovídá určité odrůdě, a `0` v opačném případě. To znamená, že v lineární regresi budou čtyři koeficienty, jeden pro každou odrůdu dýně, které určují „výchozí cenu“ (nebo spíše „dodatečnou cenu“) dané odrůdy.

Následující kód ukazuje, jak můžeme odrůdu zakódovat metodou one-hot:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | POHÁDKOVÁ | MINIATURNÍ | RŮZNÉ DĚDIČNÉ ODRŮDY | NA KOLÁČ
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

K trénování lineární regrese se zakódovanou odrůdou one-hot jako vstupem stačí inicializovat `X` a správně připravit `y` data:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Zbytek kódu je stejný jako výše uvedený kód pro trénování lineární regrese. Pokud ho vyzkoušíte, zjistíte, že střední kvadratická chyba je přibližně stejná, ale koeficient determinace je mnohem vyšší (~77%). Chceme-li dosáhnout ještě přesnějších předpovědí, můžeme zohlednit další kategorické příznaky i číselné příznaky, například `Month` nebo `DayOfYear`. K vytvoření jednoho velkého pole příznaků můžeme použít `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Zde zohledňujeme také `City` a `Package` typ, což nám dává RMSE 2,84 (10.5%)a koeficient determinace 0,94!

## Vše dohromady

Abychom vytvořili co nejlepší model, můžeme zkombinovat (one-hot zakódované kategorické a číselné) údaje z předchozího příkladu s polynomickou regresí. Pro snadnější použití zde uvádíme úplný kód:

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

Tím bychom měli dosáhnout nejlepšího koeficientu determinace, téměř 97 %, a RMSE = 2,23 (~8% chybu predikce).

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

V tomto notebooku vyzkoušejte několik různých proměnných a zjistěte, jak korelace souvisí s přesností modelu.

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Opakování a samostudium

V této lekci jsme se seznámili s lineární regresí. Existují i další důležité typy regrese. Přečtěte si o metodách Stepwise, Ridge, Lasso a Elasticnet. Dobrým kurzem pro další studium je [kurz statistického učení na Stanfordu](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Zadání 

[Vytvořte model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->