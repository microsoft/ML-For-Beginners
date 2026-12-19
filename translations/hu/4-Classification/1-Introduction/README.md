# Bevezetés az osztályozásba

Ebben a négy leckében a klasszikus gépi tanulás egyik alapvető területét fogod megismerni: _az osztályozást_. Végigvesszük, hogyan használhatók különféle osztályozó algoritmusok egy Ázsia és India ragyogó konyháit bemutató adatkészleten. Reméljük, megjött az étvágyad!

![csak egy csipetnyi!](../../../../translated_images/hu/pinch.1b035ec9ba7e0d40.webp)

> Ünnepeld meg a pánázsiai konyhákat ezekben a leckékben! A kép készítője: [Jen Looper](https://twitter.com/jenlooper)

Az osztályozás a [felügyelt tanulás](https://wikipedia.org/wiki/Supervised_learning) egyik formája, amely sok közös vonást mutat a regressziós módszerekkel. Ha a gépi tanulás lényege az értékek vagy nevek adatok alapján történő előrejelzése, akkor az osztályozás általában két csoportba sorolható: _bináris osztályozásra_ és _többosztályos osztályozásra_.

[![Bevezetés az osztályozásba](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Kattints a fenti képre a videó megtekintéséhez: John Guttag, az MIT munkatársa bemutatja az osztályozást

Ne feledd:

- **A lineáris regresszió** segített előre jelezni a változók közötti kapcsolatokat, és pontosan megjósolni, hol helyezkedne el egy új adatpont az egyeneshez képest. Így például meg tudtad jósolni, _mennyibe kerülne egy tök szeptemberben a decemberi árhoz képest_, például.
- **A logisztikus regresszió** segített felfedezni a „bináris kategóriákat”: ennél az árnál _narancssárga-e ez a tök vagy sem_?

Az osztályozás különféle algoritmusokkal határozza meg, hogy milyen címkét vagy osztályt kapjon egy adatpont. Dolgozzunk ezzel az ételkonyhákat bemutató adatkészlettel, és nézzük meg, hogy az összetevők egy csoportját megfigyelve meg tudjuk-e állapítani, melyik konyhához tartoznak.

## [Lecke előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Ez a lecke R nyelven érhető el!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Bevezetés

Az osztályozás a gépi tanulással foglalkozó kutatók és adattudósok egyik alapvető tevékenysége. Az egyszerű bináris értékek osztályozásától kezdve („Ez az e-mail levélszemét vagy sem?”)egészen a számítógépes látás segítségével végzett összetett képbesorolásig és -szegmentálásig mindig hasznos az adatokat osztályokba sorolni, és kérdéseket feltenni velük kapcsolatban.

Tudományosabban megfogalmazva: az osztályozási módszered egy prediktív modellt hoz létre, amely lehetővé teszi a bemeneti változók és a kimeneti változók közötti kapcsolat feltérképezését.

![bináris és többosztályos osztályozás](../../../../translated_images/hu/binary-multiclass.b56d0c86c81105a6.webp)

> Bináris és többosztályos feladatok az osztályozó algoritmusok számára. Infografika készítője: [Jen Looper](https://twitter.com/jenlooper)

Mielőtt nekilátnánk az adatok tisztításának, megjelenítésének és a gépi tanulási feladatokra való előkészítésének, ismerkedjünk meg azzal, hogy a gépi tanulás milyen különböző módokon használható az adatok osztályozására.

A [statisztika](https://wikipedia.org/wiki/Statistical_classification)alapján a klasszikus gépi tanulással végzett osztályozás jellemzőket, például `smoker`, `weight`és `age` használ a következők meghatározásához: _az X betegség kialakulásának valószínűsége_. A korábban végrehajtott regressziós gyakorlatokhoz hasonlóan ez is felügyelt tanulási módszer: az adataid címkézettek, a gépi tanulási algoritmusok pedig ezeket a címkéket használják az osztályok besorolására és előrejelzésére (vagy „jellemzőire”) egy adatkészletnek, és egy csoporthoz vagy eredményhez rendelik azokat.

✅ Gondolj egy pillanatra az ételkonyhákat bemutató adatkészletre. Milyen kérdésre tudna választ adni egy többosztályos modell? És egy bináris modell? Mi lenne, ha azt szeretnéd megállapítani, hogy egy adott konyha valószínűleg használ-e görögszénát? Vagy azt szeretnéd kideríteni, hogy egy csillagánizzsal, articsókával, karfiollal és tormával teli bevásárlószatyornyi alapanyagból készíthető-e tipikus indiai étel?

[![Őrült titokkosarak](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Kattints a fenti képre a videó megtekintéséhez. A Chopped című műsor lényege a „titokkosár”: a séfeknek véletlenszerűen kiválasztott alapanyagokból kell valamilyen ételt készíteniük. Biztosan jól jött volna egy gépi tanulási modell!

## Helló, „osztályozó”!

Az ételkonyhákat bemutató adatkészlettel kapcsolatban felteendő kérdésünk valójában **többosztályos kérdés**, mivel több lehetséges nemzeti konyhával dolgozunk. Egy adag alapanyag esetén melyik osztályba sorolhatók az adatok?

A Scikit-learn számos különféle algoritmust kínál az adatok osztályozására, attól függően, milyen problémát szeretnél megoldani. A következő két leckében ezek közül ismerhetsz meg néhányat.

## Gyakorlat – az adatok tisztítása és kiegyensúlyozása

A projekt megkezdése előtt az első teendő az adatok tisztítása és annak feltárása, hogyan lehet **kiegyensúlyozni** azokat. Kezdd a mappa gyökerében található üres _notebook.ipynb_ fájllal.

Először telepítsd a [imblearn](https://imbalanced-learn.org/stable/)csomagot. Ez a Scikit-learn egyik csomagja, amely segít jobban kiegyensúlyozni az adatokat (erről a feladatról mindjárt többet is megtudhatsz).

1. A telepítéshez `imblearn`futtasd a következőt: `pip install`például így:

    ```python
    pip install imblearn
    ```

1. Importáld az adatok betöltéséhez és megjelenítéséhez szükséges csomagokat, valamint ezt is: `SMOTE` a következőből: `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Most már készen állsz az adatok beolvasására.

1. A következő teendő az adatok betöltése:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   A `read_csv()` beolvassa a csv-fájl tartalmát _cusines.csv_ fájlba, és az értékeket a következő változóba helyezi: `df`.

1. Ellenőrizd az adatok méretét:

    ```python
    df.head()
    ```

   Így néz ki az első öt sor:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Kérj információkat ezekről az adatokról a következő meghívásával: `info()`:

    ```python
    df.info()
    ```

    A kimenet ehhez hasonló:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Gyakorlat – ismerkedés az ételkonyhákkal

Most kezd igazán érdekessé válni a munka. Nézzük meg az adatok konyhánkénti eloszlását 

1. Ábrázold az adatokat oszlopdiagramként a következő meghívásával: `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![az ételkonyhák adatainak eloszlása](../../../../translated_images/hu/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Derítsd ki, mennyi adat áll rendelkezésre konyhánként, és jelenítsd meg az eredményt:

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    a kimenet így néz ki:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Az összetevők felfedezése

Most mélyebben megvizsgálhatod az adatokat, és megtudhatod, melyek az egyes konyhákra jellemző összetevők. Tisztítsd ki a konyhák közötti különbségeket elmosó, ismétlődő adatokat, és ismerkedjünk meg ezzel a problémával.

1. Hozz létre egy függvényt `create_ingredient()` Pythonban egy összetevőket tartalmazó adatkeret létrehozásához. A függvény először elhagy egy haszontalan oszlopot, majd az összetevőket az előfordulásuk száma szerint rendezi:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Most a függvénnyel kiderítheted, melyik a tíz legnépszerűbb összetevő az egyes konyhákban.

1. Hívd meg a `create_ingredient()` függvényt, majd ábrázold az adatokat a következő meghívásával: `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![thai](../../../../translated_images/hu/thai.0269dbab2e78bd38.webp)

1. Végezd el ugyanezt a japán adatokkal:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japán](../../../../translated_images/hu/japanese.30260486f2a05c46.webp)

1. Most következzenek a kínai összetevők:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![kínai](../../../../translated_images/hu/chinese.e62cafa5309f111a.webp)

1. Ábrázold az indiai összetevőket:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indiai](../../../../translated_images/hu/indian.2c4292002af1a1f9.webp)

1. Végül ábrázold a koreai összetevőket:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![koreai](../../../../translated_images/hu/korean.4a4f0274f3d9805a.webp)

1. Most a következő meghívásával hagyd el azokat a leggyakoribb összetevőket, amelyek összemossák az egyes konyhák közötti különbségeket: `drop()`: 

   A rizst, a fokhagymát és a gyömbért mindenki szereti!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Az adatkészlet kiegyensúlyozása

Most, hogy megtisztítottad az adatokat, használd a [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) eszközt – azaz a „kisebbségi osztályok szintetikus túlmintavételezését” – az adatok kiegyensúlyozásához.

Ez csak bemutató: a megtisztított eredeti adatokat mentjük el, nem ezeket a szintetikus mintákat. A következő leckékben először bontsd fel az adatokat, és csak a tanítóhalmazon alkalmazd a SMOTE-ot. Ha a felosztás előtt végzel újramintavételezést, információ szivárog a tanító- és tesztminták között, ami felfelé torzíthatja az értékelési pontszámokat. A teszthalmaz csak eredeti mintákat tartalmazzon, azok természetes osztályeloszlásával. Keresztvalidáláshoz használj egy `imblearn` folyamatláncot, hogy a SMOTE csak az egyes tanító felosztásokon belül fusson le.

1. Hívd meg a `fit_resample()`függvényt; ez a stratégia interpolációval új mintákat hoz létre.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Az adatok kiegyensúlyozásával jobb eredményeket érhetsz el az osztályozás során. Gondolj egy bináris osztályozási feladatra. Ha az adatok többsége egyetlen osztályba tartozik, a gépi tanulási modell gyakrabban fogja ezt az osztályt megjósolni, egyszerűen azért, mert több adat áll róla rendelkezésre. Az adatok kiegyensúlyozása segít mérsékelni a torz eloszlást és megszüntetni ezt az egyensúlytalanságot. 

1. Most ellenőrizheted az egyes összetevők címkéinek számát:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    A kimenet így néz ki:

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    Az adatok szépek, tiszták, kiegyensúlyozottak és nagyon finomak! 

1. Utolsó lépésként egyesítsd az eredeti címkéket és a megtisztított jellemzőket, az adatokat pedig hagyd kiegyensúlyozatlanul a későbbi leckékhez:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Még egyszer megtekintheted az adatokat a `cleaned_df.head()` és a `cleaned_df.info()`használatával. Ments el egy másolatot az adatokról a későbbi leckékhez:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Ez a friss CSV-fájl mostantól az adatokat tartalmazó gyökérmappában található.

---

## 🚀Kihívás

Ez a tananyag több érdekes adatkészletet tartalmaz. Nézd át a `data` mappákat, és derítsd ki, van-e köztük bináris vagy többosztályos osztályozásra alkalmas adatkészlet. Milyen kérdéseket tennél fel az adatkészlettel kapcsolatban?

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Ismétlés és önálló tanulás

Fedezd fel a SMOTE API-ját. Milyen felhasználási esetekben a leghasznosabb? Milyen problémákat old meg?

## Feladat 

[Ismerkedj meg az osztályozási módszerekkel](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->