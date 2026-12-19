# Logisztikus regresszió kategóriák előrejelzésére

![Logisztikus és lineáris regresszió – infografika](../../../../translated_images/hu/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Lecke előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Ez a lecke R-ben érhető el!!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Bevezetés

A regresszióról szóló utolsó leckében a regresszió egyik alapvető _klasszikus_ ML-technikáját, a logisztikus regressziót vizsgáljuk meg. Ezzel a technikával mintázatokat tárhatunk fel bináris kategóriák előrejelzéséhez. Csokoládé ez a cukorka, vagy nem? Fertőző ez a betegség, vagy nem? Ezt a terméket választja ez az ügyfél, vagy nem? 

Ebben a leckében a következőket tanulod meg:

- Egy új adatvizualizációs könyvtár
- A logisztikus regresszió technikái

✅ Mélyítsd el a regresszió ezen típusával kapcsolatos ismereteidet ebben a [tanulási modulban](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Előfeltétel

Miután dolgoztunk a tökök adataival, már eléggé ismerjük őket ahhoz, hogy felismerjük: van egy bináris kategória, amellyel dolgozhatunk: `Color`.

Építsünk egy logisztikus regressziós modellt annak előrejelzésére, hogy bizonyos változók alapján _milyen színű lesz valószínűleg egy adott tök_ (narancssárga 🎃 vagy fehér 👻).

> Miért beszélünk bináris osztályozásról egy regressziót tárgyaló leckecsoportban? Csak nyelvi kényelmi okokból, mivel a logisztikus regresszió [valójában osztályozási módszer](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), bár lineáris alapú. Az adatok osztályozásának más módjairól a következő leckecsoportban tanulhatsz.

## A kérdés meghatározása

A mi esetünkben ezt bináris formában fogalmazzuk meg: „Fehér” vagy „Nem fehér”. Az adatkészletünkben van egy „csíkos” kategória is, de kevés ilyen eset szerepel benne, ezért nem használjuk. Amúgy is eltűnik, miután eltávolítjuk az adatkészletből a null értékeket.

> 🎃 Érdekesség: a fehér tököket néha „kísértettöknek” is nevezzük. Nem túl könnyű kifaragni őket, ezért nem olyan népszerűek, mint a narancssárgák, de azért klasszul néznek ki! Így a kérdésünket úgy is átfogalmazhatjuk: „Kísértet” vagy „Nem kísértet”. 👻

## A logisztikus regresszióról

A logisztikus regresszió néhány fontos szempontból különbözik a korábban tanult lineáris regressziótól.

[![ML kezdőknek – A logisztikus regresszió megértése gépi tanulásos osztályozáshoz](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Kattints a fenti képre a logisztikus regresszió rövid videós áttekintéséért.

### Bináris osztályozás

A logisztikus regresszió nem ugyanazokat a lehetőségeket kínálja, mint a lineáris regresszió. Előbbi egy bináris kategóriára vonatkozó előrejelzést ad („fehér vagy nem fehér”) míg utóbbi folytonos értékek előrejelzésére is alkalmas, például a tök termőhelye és a betakarítás ideje alapján _mennyivel fog emelkedni az ára_.

![Tökosztályozási modell](../../../../translated_images/hu/pumpkin-classifier.562771f104ad5436.webp)
> Az infografikát készítette: [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Egyéb osztályozások

A logisztikus regressziónak más típusai is vannak, például a multinomiális és az ordinális:

- **Multinomiális**, amely kettőnél több kategóriát jelent – „narancssárga, fehér és csíkos”.
- **Ordinális**, amely rendezett kategóriákat jelent. Akkor hasznos, ha az eredményeket logikusan szeretnénk sorrendbe állítani, ahogyan a tökök is véges számú méretkategóriába rendezhetők (mini, sm, med, lg, xl, xxl).

![Multinomiális és ordinális regresszió](../../../../translated_images/hu/multinomial-vs-ordinal.36701b4850e37d86.webp)

### A változóknak NEM kell korrelálniuk

Emlékszel, hogy a lineáris regresszió jobban működött erősebben korreláló változókkal? A logisztikus regresszió ennek az ellenkezője: a változóknak nem kell összefüggniük. Ez jól jön ennél az adatkészletnél, amelyben viszonylag gyenge korrelációk vannak.

### Sok tiszta adatra van szükség

A logisztikus regresszió pontosabb eredményeket ad, ha több adatot használunk. A mi kis adatkészletünk nem ideális ehhez a feladathoz, ezért ezt tartsd szem előtt.

[![ML kezdőknek – Adatelemzés és -előkészítés logisztikus regresszióhoz](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Kattints a fenti képre a lineáris regresszióhoz szükséges adatelőkészítés rövid videós áttekintéséért

✅ Gondold át, milyen adattípusok alkalmasak a logisztikus regresszióhoz

## Feladat – az adatok rendezése

Először tisztítsuk meg egy kicsit az adatokat: távolítsuk el a null értékeket, és csak néhány oszlopot válasszunk ki:

1. Add hozzá a következő kódot:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Az új adatkeretedet bármikor megtekintheted:

    ```python
    pumpkins.info
    ```

### Vizualizáció – kategóriaábra

Mostanra ismét betöltötted a tökadatokat tartalmazó [kezdő jegyzetfüzetet](./notebook.ipynb) és megtisztítottad, hogy néhány változót tartalmazó adatkészletet kapj, többek között a `Color`oszloppal. Vizualizáljuk az adatkeretet a jegyzetfüzetben egy másik könyvtár, a [Seaborn](https://seaborn.pydata.org/index.html)segítségével, amely az általunk korábban használt Matplotlibre épül. 

A Seaborn remek lehetőségeket kínál az adatok vizualizálására. Például egy kategóriaábrán összehasonlíthatod az adatok eloszlását az egyes `Variety` és `Color` értékek szerint.

1. Ilyen ábrát a `catplot` függvénnyel készíthetsz a tökadataink felhasználásával, `pumpkins`és minden tökkategóriához külön színt rendelve (narancssárga vagy fehér):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![Vizualizált adatok rácsos ábrája](../../../../translated_images/hu/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Adatelőfeldolgozás: jellemzők és címkék kódolása
A tökök adatkészletének minden oszlopa szöveges értékeket tartalmaz. Az emberek számára természetes a kategóriákkal való munka, a gépeknek viszont nem. A gépi tanulási algoritmusok jól működnek számokkal. Ezért az adatelőfeldolgozás nagyon fontos lépése a kódolás: lehetővé teszi, hogy a kategóriákból numerikus adatokat készítsünk információveszteség nélkül. A jó kódolás alapja a jó modellnek.

A jellemzők kódolására két fő kódolótípus létezik:

1. Ordinális kódoló: jól használható ordinális változókhoz, vagyis olyan kategóriaváltozókhoz, amelyek értékei logikus sorrendet követnek, például az adatkészletünk `Item Size` oszlopához. Olyan leképezést hoz létre, amelyben minden kategóriát egy szám képvisel: a kategória oszlopon belüli sorrendje.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kategorikus kódoló: jól használható nominális változókhoz, vagyis olyan kategóriaváltozókhoz, amelyek értékei nem követnek logikus sorrendet, például az adatkészletünkben szereplő, a `Item Size` oszloptól eltérő összes jellemzőhöz. Ez egy egy-a-többhöz kódolás: minden kategóriát egy bináris oszlop képvisel. A kódolt változó értéke 1, ha a tök az adott Variety kategóriába tartozik, egyébként pedig 0.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Ezután a `ColumnTransformer` több kódoló egyetlen lépésben történő egyesítésére és a megfelelő oszlopokra való alkalmazására használjuk.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
A címke kódolásához viszont a scikit-learn `LabelEncoder` osztályát használjuk. Ez egy segédosztály, amely a címkéket úgy alakítja át, hogy csak 0 és n_classes-1 (közötti értékeket tartalmazzanak (itt 0 és 1)).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Miután kódoltuk a jellemzőket és a címkét, egyesíthetjük őket egy új adatkeretbe `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Milyen előnyei vannak az ordinális kódoló használatának a `Item Size` oszlop esetében?

### A változók közötti kapcsolatok elemzése

Most, hogy előfeldolgoztuk az adatainkat, elemezhetjük a jellemzők és a címke közötti kapcsolatokat, hogy képet kapjunk arról, mennyire tudja majd a modell a jellemzők alapján előre jelezni a címkét.
Az ilyen jellegű elemzés legjobb módja az adatok ábrázolása. Ismét a Seaborn `catplot` függvényét használjuk a következők közötti kapcsolatok megjelenítésére: `Item Size`,  `Variety` és `Color` egy kategóriaábrán. Az adatok jobb ábrázolásához a kódolt `Item Size` oszlopot és a nem kódolt `Variety` oszlopot használjuk.

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![Vizualizált adatok catplot-ábrája](../../../../translated_images/hu/pumpkins_catplot_2.87a354447880b388.webp)

### Rajábra használata

Mivel a Color bináris kategória (fehér vagy nem fehér), ezért [speciális megközelítést](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) igényel a vizualizációja. Más módszerekkel is megjeleníthetjük e kategória és a többi változó kapcsolatát. 

A változókat egymás mellett is megjelenítheted Seaborn-ábrákon.

1. Próbálj ki egy rajábrát az értékek eloszlásának megjelenítéséhez:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Vizualizált adatok rajábrája](../../../../translated_images/hu/swarm_2.efeacfca536c2b57.webp)

**Figyelem**: A fenti kód figyelmeztetést adhat, mivel a seaborn nem tud ennyi adatpontot megjeleníteni egy rajábrán. Az egyik lehetséges megoldás a jelölő méretének csökkentése a „size” paraméter használatával. Vedd azonban figyelembe, hogy ez rontja az ábra olvashatóságát.


> **🧮 Mutasd a matematikát**
>
> A logisztikus regresszió a „maximum likelihood” (maximális valószínűség) fogalmára épül, és [szigmoidfüggvényeket](https://wikipedia.org/wiki/Sigmoid_function)használ. A „szigmoidfüggvény” grafikonja S alakú. Egy értéket vesz fel, és 0 és 1 közötti értékre képezi le. A görbéjét logisztikus görbének is nevezzük. A képlete így néz ki:
>
> ![logisztikus függvény](../../../../translated_images/hu/sigmoid.8b7ba9d095c789cf.webp)
>
> A szigmoidfüggvény középpontja az x = 0 pontnál található, L a görbe maximális értéke, k pedig a görbe meredeksége. Ha a függvény eredménye nagyobb mint 0,5, akkor az adott címke a bináris választás „1” osztályába kerül. Ellenkező esetben „0”-ként osztályozzuk.

## A modell felépítése

Meglepően egyszerű bináris osztályozási modellt építeni a Scikit-learn segítségével.

[![ML kezdőknek – Logisztikus regresszió adatok osztályozásához](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Kattints a fenti képre a lineáris regressziós modell felépítésének rövid videós áttekintéséért

1. Válaszd ki az osztályozási modellben használni kívánt változókat, majd hívd meg a tanító- és teszthalmaz felosztására szolgáló `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Most betaníthatod a modellt a `fit()` meghívásával a tanítóadatokon, majd kiírhatod az eredményét:

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    Nézd meg a modelled eredményjelző tábláját. Nem rossz, figyelembe véve, hogy csak körülbelül 1000 adatsorod van:

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## Jobb megértés konfúziós mátrix segítségével

Az eredményjelentést a fenti elemek kiíratásával is megkaphatod [kifejezésekkel](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) de a modellt könnyebben megértheted egy [konfúziós mátrix](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) segítségével, amely megmutatja, hogyan teljesít a modell.

> 🎓 A „[konfúziós mátrix](https://wikipedia.org/wiki/Confusion_matrix)' (vagy „hibamátrix”) olyan táblázat, amely megmutatja a modell valódi és téves pozitív, illetve negatív eredményeit, így felmérhető az előrejelzések pontossága.

1. A konfúziós mátrix használatához hívd meg a `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Nézd meg a modelled konfúziós mátrixát:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

A Scikit-learnben a konfúziós mátrix sorai (0. tengelye) a tényleges címkéket, az oszlopai pedig a (1. tengelye) az előre jelzett címkéket jelölik.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Mi történik itt? Tegyük fel, hogy a modellünknek két bináris kategóriába kell sorolnia a tököket: „fehér” és „nem fehér”.

- Ha a modelled egy tököt nem fehérnek jósol, és az a valóságban is a „nem fehér” kategóriába tartozik, akkor ezt valódi negatívnak nevezzük; ezt a bal felső szám mutatja.
- Ha a modelled egy tököt fehérnek jósol, de az a valóságban a „nem fehér” kategóriába tartozik, akkor ezt hamis negatívnak nevezzük; ezt a bal alsó szám mutatja. 
- Ha a modelled egy tököt nem fehérnek jósol, de az a valóságban a „fehér” kategóriába tartozik, akkor ezt hamis pozitívnak nevezzük; ezt a jobb felső szám mutatja. 
- Ha a modelled egy tököt fehérnek jósol, és az a valóságban is a „fehér” kategóriába tartozik, akkor ezt valódi pozitívnak nevezzük; ezt a jobb alsó szám mutatja.

Ahogy sejtheted, jobb, ha több a valódi pozitív és valódi negatív, és kevesebb a hamis pozitív és hamis negatív eredmény, mert ez azt jelenti, hogy a modell jobban teljesít.

Hogyan függ össze a konfúziós mátrix a precizitással és a visszahívással? Emlékezz, hogy a fent kiírt osztályozási jelentés precizitási értéket mutatott (0.85) és visszahívási értéket (0.67).

Precizitás = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Visszahívás = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ K: A zavaró mátrix alapján hogyan teljesített a modell? V: Nem rosszul; sok a valódi negatív találat, de néhány hamis negatív is akad. 

Nézzük át újra a korábban látott fogalmakat a zavaró mátrix TP/TN és FP/FN:

🎓 Precizitás: TP/(TP + FP) A visszakeresett példányok között a releváns példányok aránya (pl. mely címkéket címkézték helyesen)

🎓 Visszahívás: TP/(TP + FN) A visszakeresett releváns példányok aránya, függetlenül attól, hogy helyesen voltak-e címkézve

🎓 f1-pontszám: (2 * precizitás * visszahívás)/(precizitás + visszahívás) A precizitás és a visszahívás súlyozott átlaga; a legjobb érték 1, a legrosszabb pedig 0

🎓 Támogatás: az egyes visszakeresett címkék előfordulásainak száma

🎓 Pontosság: (TP + TN)/(TP + TN + FP + FN) A mintára vonatkozóan helyesen előre jelzett címkék százalékos aránya.

🎓 Makroátlag: az egyes címkék súlyozatlan átlagos mutatóinak kiszámítása, a címkék közötti egyensúlytalanság figyelmen kívül hagyásával.

🎓 Súlyozott átlag: az egyes címkék átlagos mutatóinak kiszámítása, a címkék közötti egyensúlytalanság figyelembevételével, a támogatásuk szerinti súlyozással (az egyes címkékhez tartozó valódi példányok száma).

✅ Eszedbe jut, melyik mutatót érdemes figyelned, ha azt szeretnéd, hogy a modelled csökkentse a hamis negatív találatok számát?

## A modell ROC-görbéjének ábrázolása

[![Gépi tanulás kezdőknek – A logisztikus regresszió teljesítményének elemzése ROC-görbékkel](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Kattints a fenti képre a ROC-görbék rövid videós áttekintéséért

Készítsünk még egy ábrát, hogy megnézzük az úgynevezett „ROC”-görbét:

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

A Matplotlib használatával ábrázold a modell [vevő működési karakterisztikáját](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) vagyis a ROC-görbét. A ROC-görbéket gyakran használják annak áttekintésére, hogy egy osztályozó milyen kimenetet ad a valódi és a hamis pozitív találatok szempontjából. „A ROC-görbéken általában a valódi pozitív arány szerepel az Y tengelyen, a hamis pozitív arány pedig az X tengelyen.” Ezért fontos a görbe meredeksége és a felezővonal, illetve a görbe közötti terület: olyan görbét szeretnénk, amely gyorsan a vonal fölé emelkedik. A mi esetünkben kezdetben vannak hamis pozitív találatok, majd a görbe megfelelően a vonal fölé emelkedik:

![ROC](../../../../translated_images/hu/ROC_2.777f20cdfc4988ca.webp)

Végül használd a Scikit-learn [`roc_auc_score` API-ját](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) a tényleges „görbe alatti terület” kiszámításához (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Az eredmény `0.9749908725812341`. Mivel az AUC értéke 0 és 1 között mozog, nagy értéket szeretnénk kapni, hiszen egy olyan modell AUC-értéke, amely 100%-os pontossággal jósol, 1; ebben az esetben a modell _elég jó_. 

Az osztályozással foglalkozó későbbi leckékben megtanulod, hogyan javíthatod a modell pontszámait. De most: gratulálunk! Elvégezted ezeket a regressziós leckéket!

---
## 🚀Kihívás

A logisztikus regresszióval kapcsolatban még rengeteg mindent meg lehet vizsgálni! A tanulás legjobb módja azonban a kísérletezés. Keress egy ilyen típusú elemzéshez megfelelő adathalmazt, és építs rá egy modellt. Mit tanulsz belőle? Tipp: próbáld ki a [Kaggle-t](https://www.kaggle.com/search?q=logistic+regression+datasets) érdekes adathalmazokért.

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Áttekintés és önálló tanulás

Olvasd el az első néhány oldalt [ebből a Stanfordon készült tanulmányból](https://web.stanford.edu/~jurafsky/slp3/5.pdf) a logisztikus regresszió néhány gyakorlati alkalmazásáról. Gondold át, mely feladatokhoz illik jobban az egyik vagy a másik regressziós típus, amelyet eddig tanultunk. Melyik működne a legjobban?

## Feladat 

[A regressziós lecke újbóli megpróbálása](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->