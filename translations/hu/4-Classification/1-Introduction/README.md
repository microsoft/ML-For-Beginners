# Bevezetés az osztályozásba

Ebben a négy leckében a klasszikus gépi tanulás egyik alapvető területét ismerheted meg – _az osztályozást_. Bemutatjuk, hogyan használhatók különféle osztályozási algoritmusok egy Ázsia és India ragyogó konyháit bemutató adatkészleten. Reméljük, megéheztél!

![egy csipetnyi!](../../../../translated_images/hu/pinch.1b035ec9ba7e0d40.webp)

> Ünnepeld az ázsiai konyhák sokszínűségét ezekben a leckékben! A kép készítője: [Jen Looper](https://twitter.com/jenlooper)

Az osztályozás a [felügyelt tanulás](https://wikipedia.org/wiki/Supervised_learning) egyik formája, amely sok közös vonást mutat a regressziós módszerekkel. Ha a gépi tanulás adatkészletek segítségével értékek vagy nevek előrejelzéséről szól, akkor az osztályozás általában két csoportba sorolható: _bináris osztályozás_ és _többosztályos osztályozás_.

[![Bevezetés az osztályozásba](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Kattints a fenti képre a videó megtekintéséhez: John Guttag, az MIT munkatársa bemutatja az osztályozást

Ne feledd:

- **A lineáris regresszió** segített megjósolni a változók közötti kapcsolatokat, és pontosan előre jelezni, hol helyezkedik el egy új adatpont az egyeneshez képest. Így például megjósolhattad, _mennyibe kerül egy sütőtök szeptemberben, illetve decemberben_, .
- **A logisztikus regresszió** segített felfedezni a „bináris kategóriákat”: ennél az árnál _narancssárga-e ez a sütőtök, vagy nem_?

Az osztályozás különféle algoritmusokkal határozza meg, milyen címke vagy osztály rendelhető egy adatponthoz. Dolgozzunk ezzel a konyhákat bemutató adatkészlettel, és nézzük meg, hogy az összetevők egy csoportja alapján meg tudjuk-e állapítani, melyik konyhából származik.

## [Óra előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Ez a lecke R nyelven is elérhető!!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Bevezetés

Az osztályozás a gépi tanulással foglalkozó kutatók és adattudósok egyik alapvető feladata. Az olyan egyszerű bináris értékek osztályozásától kezdve, mint („spam ez az e-mail, vagy nem?”)egészen a számítógépes látást alkalmazó összetett képosztályozásig és -szegmentálásig mindig hasznos az adatokat osztályokba sorolni, és kérdéseket feltenni velük kapcsolatban.

Tudományosabban megfogalmazva: az osztályozási módszered olyan prediktív modellt hoz létre, amellyel leképezheted a bemeneti változók és a kimeneti változók közötti kapcsolatot.

![bináris és többosztályos osztályozás](../../../../translated_images/hu/binary-multiclass.b56d0c86c81105a6.webp)

> Bináris és többosztályos feladatok osztályozási algoritmusokhoz. Infografika: [Jen Looper](https://twitter.com/jenlooper)

Mielőtt megtisztítanánk, megjelenítenénk és előkészítenénk az adatokat a gépi tanulási feladatainkhoz, ismerkedjünk meg azzal, hogy a gépi tanulás különböző módszerei hogyan használhatók az adatok osztályozására.

A [statisztikából](https://wikipedia.org/wiki/Statistical_classification)származó, klasszikus gépi tanuláson alapuló osztályozás olyan jellemzőket használ, mint például a `smoker`, `weight`, valamint a `age` meghatározására _az X betegség kialakulásának valószínűsége_. A korábban elvégzett regressziós gyakorlatokhoz hasonlóan ez is felügyelt tanulási módszer: az adataid címkézettek, a gépi tanulási algoritmusok pedig ezeket a címkéket használják az adatok osztályozására és az osztályok előrejelzésére (vagy „jellemzőire”) vonatkozóan, majd egy csoporthoz vagy eredményhez rendelik őket.

✅ Képzelj el egy, a konyhákat bemutató adatkészletet. Milyen kérdésre tudna választ adni egy többosztályos modell? És egy bináris modell? Mi lenne, ha azt szeretnéd megállapítani, hogy egy adott konyhában valószínűleg használnak-e görögszénát? Vagy azt szeretnéd kideríteni, hogy egy csillagánizzsal, articsókával, karfiollal és tormával teli bevásárlótáskából készíthető-e egy tipikus indiai étel?

[![Őrült rejtélykosarak](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Kattints a fenti képre a videó megtekintéséhez. A Chopped című műsor lényege a „rejtélykosár”: a séfeknek véletlenszerűen kiválasztott hozzávalókból kell ételt készíteniük. Biztosan jól jött volna nekik egy gépi tanulási modell!

## Helló, „osztályozó”!

A konyhákat bemutató adatkészlettel kapcsolatban valójában egy **többosztályos kérdést**, szeretnénk feltenni, hiszen többféle nemzeti konyha közül választhatunk. Egy adag hozzávaló alapján melyik osztályba tartoznak az adatok?

A Scikit-learn több különböző algoritmust kínál az adatok osztályozására, attól függően, hogy milyen problémát szeretnél megoldani. A következő két leckében ezek közül ismerkedhetsz meg néhánnyal.

## Gyakorlat – az adatok tisztítása és kiegyensúlyozása

A projekt megkezdése előtt az első teendő az adatok megtisztítása és annak feltárása, hogyan lehet **kiegyensúlyozni** őket. Kezdd a mappa gyökérkönyvtárában található üres _notebook.ipynb_ fájllal.

Először telepítsd a következőt: [imblearn](https://imbalanced-learn.org/stable/). Ez egy Scikit-learn-csomag, amellyel jobban kiegyensúlyozhatod az adatokat (erről a feladatról egy perc múlva többet is megtudhatsz).

1. A telepítéshez `imblearn`futtasd a következőt: `pip install`, például így:

    ```python
    pip install imblearn
    ```

1. Importáld az adatok betöltéséhez és megjelenítéséhez szükséges csomagokat, és importáld ezt is: `SMOTE` a következő csomagból: `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Most már készen állsz az adatok beolvasására.

1. A következő feladat az adatok betöltése:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   A `read_csv()` segítségével beolvashatod a csv-fájl tartalmát _cusines.csv_ fájlba, majd elhelyezheted a `df`.

1. változóban. Ellenőrizd az adatok alakját:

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

1. Az adatokra vonatkozó információkat a következő meghívásával kérheted le: `info()`:

    ```python
    df.info()
    ```

    A kimenet nagyjából így néz ki:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Gyakorlat – ismerkedés a konyhákkal

Most kezd igazán érdekessé válni a munka. Nézzük meg az adatok konyhánkénti eloszlását 

1. Ábrázold az adatokat oszlopdiagramon a következő meghívásával: `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![a konyhai adatok eloszlása](../../../../translated_images/hu/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Nézd meg, mennyi adat áll rendelkezésre konyhánként, és írasd ki az eredményt:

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

Most mélyebbre áshatsz az adatokban, és megismerheted az egyes konyhákra jellemző összetevőket. Távolítsd el a konyhák közötti különbségeket elmosó, ismétlődő adatokat; ismerkedjünk meg ezzel a problémával.

1. Hozz létre egy függvényt `create_ingredient()` Pythonban, amely összeállít egy összetevőket tartalmazó adatkeretet. A függvény először eltávolít egy haszontalan oszlopot, majd az összetevőket előfordulásuk száma szerint rendezi:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Most használhatod ezt a függvényt, hogy képet kapj az egyes konyhák tíz legnépszerűbb összetevőjéről.

1. Hívd meg a `create_ingredient()` függvényt, majd ábrázold az eredményt a következő meghívásával: `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![thai](../../../../translated_images/hu/thai.0269dbab2e78bd38.webp)

1. Ugyanezt végezd el a japán adatokkal:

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

1. Most távolítsd el a különböző konyhákat összemosó, leggyakoribb összetevőket a következő meghívásával: `drop()`: 

   Mindenki szereti a rizst, a fokhagymát és a gyömbért!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Az adatkészlet kiegyensúlyozása

Most, hogy megtisztítottad az adatokat, használd a [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) eljárást – vagyis a „kisebbségi osztályok túlmintavételezésének szintetikus technikáját” – az adatkészlet kiegyensúlyozására.

Ez csak bemutató: a megtisztított eredeti adatokat mentjük el, nem ezeket a szintetikus mintákat. A következő leckékben először bontsd fel az adatokat, és a SMOTE-ot csak a tanítóhalmazon alkalmazd. Ha a felosztás előtt mintavételezel újra, információ szivárog át a tanító- és tesztminták között, ami felfelé torzíthatja az értékelési pontszámokat. A teszthalmaz csak eredeti mintákat tartalmazzon, azok természetes osztályeloszlásával. Keresztvalidáció esetén használj egy `imblearn` folyamatot, hogy a SMOTE csak az egyes tanítóhalmazokon belül fusson le.

1. Hívd meg a `fit_resample()`függvényt; ez a stratégia interpolációval hoz létre új mintákat.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Az adatok kiegyensúlyozásával jobb eredményeket érhetsz el az osztályozás során. Gondolj egy bináris osztályozási feladatra. Ha az adataid nagy része egyetlen osztályba tartozik, a gépi tanulási modell gyakrabban fogja ezt az osztályt előre jelezni, egyszerűen azért, mert abból több adat van. Az adatok kiegyensúlyozása segít mérsékelni az adatok torz eloszlását és megszüntetni ezt az egyensúlyhiányt. 

1. Most ellenőrizheted az egyes címkék előfordulásának számát:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    A kimenet nagyjából így néz ki:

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

    Az adatok szépen megtisztultak és kiegyensúlyozottak – ráadásul nagyon finomak! 

1. Utolsó lépésként egyesítsd az eredeti címkéket és a megtisztított jellemzőket, az adatok kiegyensúlyozatlan állapotát megőrizve a későbbi leckékhez:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Még egyszer rápillanthatsz az adatokra a `cleaned_df.head()` és a `cleaned_df.info()`használatával. Ments el egy másolatot ezekből az adatokból a későbbi leckékhez:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Ez a friss CSV-fájl mostantól az adatokat tartalmazó gyökérmappában található.

---

## 🚀Kihívás

Ebben a tananyagban több érdekes adatkészlet is található. Nézz körül a `data` mappákban, és keresd meg, tartalmaz-e valamelyik bináris vagy többosztályos osztályozásra alkalmas adatkészletet. Milyen kérdéseket tennél fel az adatkészlettel kapcsolatban?

## [Óra utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Áttekintés és önálló tanulás

Fedezd fel a SMOTE API-ját. Milyen felhasználási esetekben a leghasznosabb? Milyen problémákat old meg?

## Feladat 

[Ismerkedj meg az osztályozási módszerekkel](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->