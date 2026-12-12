# Logisztikus regresszió kategóriák előrejelzésére

![Infografika a logisztikus és a lineáris regresszióról](../../../../translated_images/hu/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Lecke előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Ez a lecke R-ben is elérhető!!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Bevezetés

A regresszióról szóló utolsó leckében az egyik alapvető _klasszikus_ ML-technikát, a logisztikus regressziót vesszük szemügyre. Ezzel a technikával olyan mintázatokat fedezhetsz fel, amelyek segítségével bináris kategóriákat jósolhatsz meg. Csokoládés ez az édesség vagy sem? Fertőző ez a betegség vagy sem? Ezt a terméket választja majd ez az ügyfél vagy sem? 

Ebben a leckében a következőket tanulod meg:

- Új könyvtár az adatok vizualizálásához
- A logisztikus regresszió technikái

✅ Mélyítsd el az ilyen típusú regresszió használatával kapcsolatos ismereteidet ebben a [Tanulási modulban](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Előfeltétel

Miután dolgoztunk a tökadatokkal, már eléggé ismerjük őket ahhoz, hogy felismerjük: van egy bináris kategória, amellyel dolgozhatunk: `Color`.

Építsünk egy logisztikus regressziós modellt, amely bizonyos változók alapján megjósolja, _milyen színű lehet egy adott tök_ (narancssárga 🎃 vagy fehér 👻).

> Miért beszélünk bináris osztályozásról egy regresszióval foglalkozó leckecsoportban? Csak nyelvi egyszerűségből, mivel a logisztikus regresszió [valójában osztályozási módszer](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), még ha lineáris alapú is. Az adatok osztályozásának más módjairól a következő leckecsoportban tanulhatsz.

## Fogalmazzuk meg a kérdést

A céljainknak megfelelően bináris formában fogalmazzuk meg ezt: „Fehér” vagy „Nem fehér”. Az adatkészletünkben van egy „csíkos” kategória is, de csak kevés ilyen eset szerepel benne, ezért nem használjuk. Mindenesetre eltűnik, miután eltávolítjuk az adatkészletből a nullértékeket.

> 🎃 Érdekesség: a fehér tököket néha „kísértettöknek” is nevezzük. Nem túl könnyű kifaragni őket, ezért nem olyan népszerűek, mint a narancssárgák, de azért jól néznek ki! A kérdést tehát így is megfogalmazhatjuk: „Kísértet” vagy „Nem kísértet”. 👻

## A logisztikus regresszióról

A logisztikus regresszió néhány fontos szempontból különbözik a korábban tanult lineáris regressziótól.

[![ML kezdőknek – A logisztikus regresszió megértése a gépi tanulásos osztályozáshoz](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Kattints a fenti képre a logisztikus regresszió rövid videós áttekintéséért.

### Bináris osztályozás

A logisztikus regresszió nem ugyanazokat a lehetőségeket kínálja, mint a lineáris regresszió. Előbbi egy bináris kategóriára vonatkozó előrejelzést ad („fehér vagy nem fehér”) míg utóbbi folytonos értékek előrejelzésére is képes, például egy tök származási helye és a betakarítás ideje alapján megjósolhatja, _mennyivel emelkedik majd az ára_.

![Tökosztályozási modell](../../../../translated_images/hu/pumpkin-classifier.562771f104ad5436.webp)
> Infografika készítője: [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Egyéb osztályozások

A logisztikus regressziónak más típusai is vannak, például a multinomiális és az ordinális:

- **Multinomiális**, amely több kategóriát használ – „narancssárga, fehér és csíkos”.
- **Ordinális**, amely sorrendbe rendezett kategóriákat használ. Ez akkor hasznos, ha logikus sorrendbe szeretnénk állítani az eredményeinket, például a véges számú méretkategóriába sorolt tökjeinket (mini,sm,med,lg,xl,xxl).

![Multinomiális és ordinális regresszió](../../../../translated_images/hu/multinomial-vs-ordinal.36701b4850e37d86.webp)

### A változóknak NEM KELL korrelálniuk

Emlékszel, hogy a lineáris regresszió jobban működött, ha a változók erősebben korreláltak? A logisztikus regresszió ennek épp az ellenkezője: a változóknak nem kell összefüggniük. Ez jól illik ezekhez az adatokhoz, amelyek korrelációi viszonylag gyengék.

### Sok tiszta adatra van szükség

A logisztikus regresszió pontosabb eredményt ad, ha több adatot használsz. A mi kis adatkészletünk nem ideális ehhez a feladathoz, ezért ezt tartsd szem előtt.

[![ML kezdőknek – Adatelemzés és -előkészítés logisztikus regresszióhoz](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Kattints a fenti képre a lineáris regresszióhoz szükséges adatok előkészítésének rövid videós áttekintéséért

✅ Gondold át, milyen adattípusok alkalmasak a logisztikus regresszióhoz

## Gyakorlat – rendezd az adatokat

Először tisztítsuk meg egy kicsit az adatokat: távolítsuk el a nullértékeket, és válasszunk ki néhány oszlopot:

1. Add hozzá a következő kódot:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins.dropna(inplace=True)
    ```

    Bármikor rápillanthatsz az új adatkeretedre:

    ```python
    pumpkins.info
    ```

### Vizualizáció – kategorikus ábra

Mostanra már betöltötted a [kezdő jegyzetfüzetet](./notebook.ipynb) a tökadatokkal, majd megtisztítottad, hogy néhány változót tartalmazó adatállományt kapj, köztük a `Color`. Jelenítsük meg az adatkeretet a jegyzetfüzetben egy másik könyvtár segítségével: [Seaborn](https://seaborn.pydata.org/index.html), amely a korábban használt Matplotlibre épül. 

A Seaborn remek lehetőségeket kínál az adatok vizualizálására. Például összehasonlíthatod az egyes adatok eloszlását `Variety` és a `Color` értékeit egy kategorikus ábrán.

1. Készíts ilyen ábrát a `catplot` függvény használatával, a tökadataink alapján `pumpkins`, és adj meg színtérképet az egyes tökkategóriákhoz (narancssárga vagy fehér):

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

    ![Vizualizált adatok rácsa](../../../../translated_images/hu/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Adatok előfeldolgozása: a jellemzők és címkék kódolása
A tökadatkészletünk minden oszlopában szöveges értékek szerepelnek. Az emberek számára intuitív a kategorikus adatokkal dolgozni, a gépek számára viszont nem. A gépi tanulási algoritmusok jól kezelik a számokat. Ezért az adatok kódolása nagyon fontos lépés az előfeldolgozási szakaszban: így a kategorikus adatokat információvesztés nélkül alakíthatjuk numerikus adatokká. A jó kódolás jó modell építéséhez vezet.

A jellemzők kódolására két fő kódolótípus létezik:

1. Az ordinális kódoló jól használható ordinális változókhoz, vagyis olyan kategorikus változókhoz, amelyek értékei logikus sorrendet követnek, mint például az adatkészletünk `Item Size` oszlopa. Olyan leképezést hoz létre, amelyben minden kategóriát egy szám jelöl, a kategória oszlopon belüli sorrendjének megfelelően.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. A kategorikus kódoló jól használható nominális változókhoz, vagyis olyan kategorikus változókhoz, amelyek értékei nem követnek logikus sorrendet, például az adatkészletünkben szereplő, az `Item Size` változótól eltérő összes jellemzőhöz. Ez egydimenziós kódolást jelent: minden kategóriát egy bináris oszlop jelöl. A kódolt változó értéke 1, ha a tök az adott Variety kategóriába tartozik, egyébként pedig 0.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Ezután a `ColumnTransformer` segítségével több kódolót egyetlen lépésben egyesíthetünk, és alkalmazhatjuk őket a megfelelő oszlopokra.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
A címke kódolásához viszont a scikit-learn `LabelEncoder` osztályát használjuk. Ez egy segédosztály, amely a címkék normalizálását segíti, hogy azok csak 0 és n_classes-1 (1 közötti értékeket tartalmazzanak – ebben az esetben 0-t és 1-et).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Miután kódoltuk a jellemzőket és a címkét, egyesíthetjük őket egy új adatkeretben `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Milyen előnyei vannak az ordinális kódoló használatának a `Item Size` oszlop esetén?

### A változók közötti összefüggések elemzése

Most, hogy előfeldolgoztuk az adatainkat, elemezhetjük a jellemzők és a címke közötti összefüggéseket, hogy képet kapjunk arról, mennyire lesz képes a modell a jellemzők alapján megjósolni a címkét.
Az ilyen típusú elemzés legjobb módja az adatok ábrázolása. Ismét a Seaborn `catplot` függvényét használjuk a következők közötti összefüggések megjelenítéséhez: `Item Size`,  `Variety` és `Color` egy kategorikus ábrán. Az adatok jobb ábrázolásához a kódolt `Item Size` oszlopot és a kódolatlan `Variety` oszlopot használjuk.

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
![Vizualizált adatok macskaábrája](../../../../translated_images/hu/pumpkins_catplot_2.87a354447880b388.webp)

### Rajzolj egy rajábrát

Mivel a Color bináris kategória (Fehér vagy nem fehér), ezért „ [speciális megközelítésre](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) van szükség a vizualizálásához”. Más módon is megjeleníthető a kategória és a többi változó közötti kapcsolat. 

A változókat egymás mellett is megjelenítheted a Seaborn ábráival.

1. Próbálj ki egy „rajábrát” az értékek eloszlásának megjelenítéséhez:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Vizualizált adatok rajábrája](../../../../translated_images/hu/swarm_2.efeacfca536c2b57.webp)

**Figyelem**: a fenti kód figyelmeztetést eredményezhet, mivel a seaborn nem tud ennyi adatpontot megjeleníteni egy rajábrán. Az egyik lehetséges megoldás a jelölő méretének csökkentése a „size” paraméter használatával. Ne feledd azonban, hogy ez rontja az ábra olvashatóságát.


> **🧮 Mutasd a matematikát**
>
> A logisztikus regresszió a „maximum likelihood” (maximális valószínűség) fogalmára épül, és [szigmoidfüggvényeket](https://wikipedia.org/wiki/Sigmoid_function)használ. A „szigmoidfüggvény” grafikonja S alakú. Bemenetként egy értéket kap, és 0 és 1 közé eső értékké alakítja. A görbét logisztikus görbének is nevezik. A képlete a következő:
>
> ![logisztikus függvény](../../../../translated_images/hu/sigmoid.8b7ba9d095c789cf.webp)
>
> A szigmoidfüggvény középpontja x = 0-nál van, L a görbe maximális értéke, k pedig a görbe meredeksége. Ha a függvény eredménye nagyobb mint 0,5, az adott címke a bináris választás „1” osztályába kerül. Ellenkező esetben a „0” osztályba soroljuk.

## Építsd fel a modellt

A bináris osztályozáshoz szükséges modell felépítése meglepően egyszerű a Scikit-learn használatával.

[![ML kezdőknek – Logisztikus regresszió az adatok osztályozásához](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Kattints a fenti képre a lineáris regressziós modell felépítésének rövid videós áttekintéséért

1. Válaszd ki az osztályozási modellben használni kívánt változókat, majd oszd fel a tanító- és teszthalmazt a következő meghívásával: `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Most betaníthatod a modelledet a következő meghívásával: `fit()` a tanítóadatokkal, majd kiírathatod az eredményt:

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

    Nézd meg a modelled eredményjelzőjét. Nem rossz, figyelembe véve, hogy csak körülbelül 1000 adatsorod van:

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

## Jobb megértés zavarmátrix segítségével

Az eredményjelző jelentését [elemei](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) kiíratásával is megkaphatod, de talán könnyebben megértheted a modelled működését, ha egy [zavarmátrixot](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) használsz.

> 🎓 A „[zavarmátrix](https://wikipedia.org/wiki/Confusion_matrix)' (vagy „hibamátrix”) egy táblázatban mutatja meg a modell valódi és hamis pozitív, illetve negatív értékeit, így felmérhetjük az előrejelzések pontosságát.

1. A zavarmátrix használatához hívd meg a `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Nézd meg a modelled zavarmátrixát:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

A Scikit-learnben a zavarmátrix sorai (0. tengely) a tényleges címkéket, az oszlopai pedig (1. tengely) az előre jelzett címkéket mutatják.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Mi történik itt? Tegyük fel, hogy a modellünknek a tököket két bináris kategória – „fehér” és „nem fehér” – egyikébe kell sorolnia.

- Ha a modelled egy tököt nem fehérnek jósol, és a valóságban is a „nem fehér” kategóriába tartozik, akkor ezt valódi negatívnak nevezzük; ezt a bal felső szám jelzi.
- Ha a modelled egy tököt fehérnek jósol, de a valóságban a „nem fehér” kategóriába tartozik, akkor ezt hamis negatívnak nevezzük; ezt a bal alsó szám jelzi. 
- Ha a modelled egy tököt nem fehérnek jósol, de a valóságban a „fehér” kategóriába tartozik, akkor ezt hamis pozitívnak nevezzük; ezt a jobb felső szám jelzi. 
- Ha a modelled egy tököt fehérnek jósol, és a valóságban is a „fehér” kategóriába tartozik, akkor ezt valódi pozitívnak nevezzük; ezt a jobb alsó szám jelzi.

Ahogy talán már kitaláltad, az a kívánatos, ha a valódi pozitív és valódi negatív értékek száma nagyobb, a hamis pozitív és hamis negatív értékeké pedig kisebb, mert ez azt jelzi, hogy a modell jobban teljesít.

Hogyan kapcsolódik a zavarmátrix a precizitáshoz és a visszahíváshoz? Emlékezz, hogy a fent kiíratott osztályozási jelentés a precizitás értékét mutatta (0.85) és a visszahívásét (0.67).

Precizitás = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Visszahívás = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ K: A konfúziós mátrix alapján hogyan teljesített a modell? V: Nem rosszul; sok a valódi negatív találat, de néhány hamis negatív is előfordul. 

Nézzük át újra a korábban látott kifejezéseket a konfúziós mátrix TP/, TN és FP/és FN-megfeleltetése alapján:

🎓 Precizitás: TP/(TP + FP) A releváns példányok aránya a visszakeresett példányok között (pl. mely címkék lettek helyesen címkézve)

🎓 Visszahívás: TP/(TP + FN) A visszakeresett releváns példányok aránya, függetlenül attól, hogy helyesen lettek-e címkézve

🎓 F1-pontszám: (2 * precizitás * visszahívás)/(precizitás + visszahívás) A precizitás és a visszahívás súlyozott átlaga; a legjobb érték 1, a legrosszabb 0

🎓 Támogatottság: az egyes visszakeresett címkék előfordulásainak száma

🎓 Pontosság: (TP + TN)/(TP + TN + FP + FN) A mintában pontosan előre jelzett címkék százalékos aránya.

🎓 Makroátlag: az egyes címkék súlyozatlan metrikáinak átlaga, a címkék közötti egyensúlytalanság figyelmen kívül hagyásával.

🎓 Súlyozott átlag: az egyes címkék metrikáinak átlaga, amely figyelembe veszi a címkék közötti egyensúlytalanságot, és az átlagot a támogatottságukkal súlyozza (az egyes címkék valódi példányainak száma).

✅ Szerinted melyik metrikát kell figyelned, ha azt szeretnéd, hogy a modelled kevesebb hamis negatív találatot adjon?

## A modell ROC-görbéjének megjelenítése

[![Gépi tanulás kezdőknek – A logisztikus regresszió teljesítményének elemzése ROC-görbékkel](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Kattints a fenti képre a ROC-görbékről szóló rövid videó megtekintéséhez

Készítsünk még egy vizualizációt, hogy megtekintsük az úgynevezett „ROC”-görbét:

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

A Matplotlib segítségével ábrázold a modell [vevő működési karakterisztikáját](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) vagy ROC-görbéjét. A ROC-görbéket gyakran használják az osztályozó kimenetének vizsgálatára a valódi és hamis pozitív találatok szempontjából. „A ROC-görbéken általában a valódi pozitív arány szerepel az Y tengelyen, a hamis pozitív arány pedig az X tengelyen.” Ezért fontos a görbe meredeksége és a felezővonal, illetve a görbe közötti terület: olyan görbét szeretnél, amely gyorsan a vonal fölé emelkedik. Esetünkben kezdetben vannak hamis pozitív találatok, majd a görbe megfelelően a vonal fölé emelkedik:

![ROC](../../../../translated_images/hu/ROC_2.777f20cdfc4988ca.webp)

Végül használd a Scikit-learn [`roc_auc_score` API-ját](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) a tényleges „görbe alatti terület” kiszámításához (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Az eredmény `0.9749908725812341`. Mivel az AUC értéke 0 és 1 között lehet, nagy értéket szeretnél, hiszen egy olyan modell AUC-értéke, amely előrejelzéseiben 100%-os pontosságú, 1; ebben az esetben a modell _elég jó_. 

A későbbi, osztályozással foglalkozó leckékben megtanulod, hogyan javíthatod iteratív módon a modelled pontszámait. Egyelőre azonban gratulálunk! Teljesítetted ezeket a regressziós leckéket!

---
## 🚀 Kihívás

A logisztikus regresszióval kapcsolatban még sok mindent érdemes megvizsgálni! A tanulás legjobb módja azonban a kísérletezés. Keress egy ilyen típusú elemzésre alkalmas adathalmazt, és készíts vele egy modellt. Mire jutottál? Tipp: próbáld ki a [Kaggle-t](https://www.kaggle.com/search?q=logistic+regression+datasets) érdekes adathalmazokért.

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Ismétlés és önálló tanulás

Olvasd el az első néhány oldalt ebből a [Stanfordon készült tanulmányból](https://web.stanford.edu/~jurafsky/slp3/5.pdf) a logisztikus regresszió néhány gyakorlati alkalmazásáról. Gondold át, hogy az eddig tanult regressziós típusok közül melyik alkalmasabb az egyes feladatokra. Melyik működne a legjobban?

## Feladat 

[A regresszió ismételt próbálkozása](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->