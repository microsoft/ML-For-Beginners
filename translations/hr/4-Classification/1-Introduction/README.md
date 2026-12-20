# Uvod u klasifikaciju

U ovim četirima lekcijama istražit ćete temeljno područje klasičnog strojnog učenja – _klasifikaciju_. Proći ćemo kroz upotrebu različitih algoritama klasifikacije na skupu podataka o svim sjajnim kuhinjama Azije i Indije. Nadamo se da ste gladni!

![samo prstohvat!](../../../../translated_images/hr/pinch.1b035ec9ba7e0d40.webp)

> Proslavite panazijske kuhinje u ovim lekcijama! Slika autora [Jen Looper](https://twitter.com/jenlooper)

Klasifikacija je oblik [nadziranog učenja](https://wikipedia.org/wiki/Supervised_learning) koji ima mnogo toga zajedničkog s regresijskim tehnikama. Ako se strojno učenje bavi predviđanjem vrijednosti ili naziva za stvari pomoću skupova podataka, klasifikacija općenito pripada jednoj od dviju skupina: _binarna klasifikacija_ i _višeklasna klasifikacija_.

[![Uvod u klasifikaciju](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Kliknite gornju sliku za videozapis: John Guttag s MIT-a predstavlja klasifikaciju

Zapamtite:

- **Linearna regresija** pomogla vam je predvidjeti odnose između varijabli i točno predvidjeti gdje bi se nova podatkovna točka nalazila u odnosu na taj pravac. Tako ste mogli predvidjeti _kolika bi bila cijena bundeve u rujnu u odnosu na prosinac_, na primjer.
- **Logistička regresija** pomogla vam je otkriti „binarne kategorije”: pri ovoj cijeni, _je li ova bundeva narančasta ili nije_?

Klasifikacija koristi različite algoritme za određivanje drugih načina utvrđivanja oznake ili klase podatkovne točke. Radimo s ovim podacima o kuhinjama da vidimo možemo li, promatrajući skupinu sastojaka, odrediti kuhinju njihova podrijetla.

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Ova je lekcija dostupna u jeziku R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Uvod

Klasifikacija je jedna od temeljnih aktivnosti istraživača strojnog učenja i podatkovnog znanstvenika. Od osnovne klasifikacije binarne vrijednosti („je li ova e-pošta neželjena pošta ili nije?”), do složene klasifikacije i segmentacije slika pomoću računalnog vida, uvijek je korisno moći razvrstati podatke u klase i postavljati im pitanja.

Znanstvenije rečeno, vaša metoda klasifikacije stvara prediktivni model koji vam omogućuje preslikavanje odnosa između ulaznih i izlaznih varijabli.

![binarna nasuprot višeklasnoj klasifikaciji](../../../../translated_images/hr/binary-multiclass.b56d0c86c81105a6.webp)

> Binarni i višeklasni problemi koje algoritmi klasifikacije trebaju riješiti. Infografika autora [Jen Looper](https://twitter.com/jenlooper)

Prije nego što počnemo čistiti podatke, vizualizirati ih i pripremati za zadatke strojnog učenja, naučimo nešto o različitim načinima na koje se strojno učenje može koristiti za klasifikaciju podataka.

Izvedena iz [statistike](https://wikipedia.org/wiki/Statistical_classification), klasifikacija koja se koristi u klasičnom strojnom učenju upotrebljava značajke, kao što su `smoker`, `weight`, i `age` za određivanje _vjerojatnosti razvoja bolesti X_. Kao tehnika nadziranog učenja, slična regresijskim vježbama koje ste ranije izvodili, vaši podaci imaju oznake, a algoritmi strojnog učenja koriste te oznake za klasifikaciju i predviđanje klasa (ili „značajki”) skupa podataka te njihovo razvrstavanje u skupinu ili ishod.

✅ Zastanite na trenutak i zamislite skup podataka o kuhinjama. Na koje bi pitanje mogao odgovoriti višeklasni model? A na koje binarni model? Što ako želite utvrditi je li vjerojatno da se u određenoj kuhinji upotrebljava piskavica? Što ako želite provjeriti možete li, uz vrećicu namirnica punu zvjezdastog anisa, artičoka, cvjetače i hrena, pripremiti tipično indijsko jelo?

[![Lude čudne košarice](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Kliknite gornju sliku za videozapis. Cijela je premisa emisije „Chopped” „misteriozna košarica” u kojoj kuhari moraju pripremiti neko jelo od nasumično odabranih sastojaka. Sigurno bi im model strojnog učenja pomogao!

## Pozdrav, „klasifikatore”

Pitanje koje želimo postaviti o ovom skupu podataka o kuhinjama zapravo je **višeklasno pitanje**, jer imamo nekoliko mogućih nacionalnih kuhinja. U koju će se od ovih brojnih klasa svrstati podaci s obzirom na skupinu sastojaka?

Scikit-learn nudi nekoliko različitih algoritama za klasifikaciju podataka, ovisno o vrsti problema koji želite riješiti. U sljedeće dvije lekcije upoznat ćete neke od tih algoritama.

## Vježba – očistite i uravnotežite podatke

Prvi zadatak prije početka ovog projekta jest očistiti podatke i istražiti kako **uravnotežiti** ih. Započnite s praznom datotekom _notebook.ipynb_ u korijenu ove mape.

Prvo što treba instalirati jest [imblearn](https://imbalanced-learn.org/stable/). Ovo je paket Scikit-learn koji će vam omogućiti bolje uravnoteženje podataka (o ovom ćete zadatku uskoro saznati više).

1. Za instalaciju `imblearn`, pokrenite `pip install`, ovako:

    ```python
    pip install imblearn
    ```

1. Uvezite pakete potrebne za uvoz i vizualizaciju podataka, a uvezite i `SMOTE` iz `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Sada ste spremni za čitanje i uvoz podataka.

1. Sljedeći je zadatak uvesti podatke:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Pomoću `read_csv()` pročitat ćete sadržaj csv datoteke _cusines.csv_ i smjestiti ga u varijablu `df`.

1. Provjerite oblik podataka:

    ```python
    df.head()
    ```

   Prvih pet redaka izgleda ovako:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Dohvatite informacije o tim podacima pozivom `info()`:

    ```python
    df.info()
    ```

    Vaš izlaz izgleda ovako:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Vježba – upoznavanje kuhinja

Sada posao postaje zanimljiviji. Otkrijmo raspodjelu podataka za svaku kuhinju 

1. Prikažite podatke kao stupce pozivom `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![raspodjela podataka o kuhinjama](../../../../translated_images/hr/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Saznajte koliko je podataka dostupno za svaku kuhinju i ispišite ih:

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

    izlaz izgleda ovako:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Otkrivanje sastojaka

Sada možete dublje istražiti podatke i saznati koji su tipični sastojci za svaku kuhinju. Trebali biste ukloniti ponavljajuće podatke koji stvaraju zabunu među kuhinjama, pa ćemo istražiti taj problem.

1. Stvorite funkciju `create_ingredient()` u Pythonu za izradu podatkovnog okvira sa sastojcima. Ta će funkcija najprije izbaciti nekorisni stupac, a zatim razvrstati sastojke prema broju pojavljivanja:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Sada tu funkciju možete upotrijebiti da biste saznali deset najpopularnijih sastojaka za svaku kuhinju.

1. Pozovite `create_ingredient()` i iscrtajte graf pozivom `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![tajlandska](../../../../translated_images/hr/thai.0269dbab2e78bd38.webp)

1. Učinite isto za japanske podatke:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japanska](../../../../translated_images/hr/japanese.30260486f2a05c46.webp)

1. A sada kineski sastojci:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![kineska](../../../../translated_images/hr/chinese.e62cafa5309f111a.webp)

1. Iscrtajte graf indijskih sastojaka:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indijska](../../../../translated_images/hr/indian.2c4292002af1a1f9.webp)

1. Na kraju iscrtajte graf korejskih sastojaka:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![korejska](../../../../translated_images/hr/korean.4a4f0274f3d9805a.webp)

1. Sada uklonite najčešće sastojke koji stvaraju zabunu među različitim kuhinjama pozivom `drop()`: 

   Svi vole rižu, češnjak i đumbir!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Uravnotežite skup podataka

Sada kada ste očistili podatke, upotrijebite [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) – „tehniku sintetičkog naduzorkovanja manjinske klase” – da biste ih uravnotežili.

Ovo je samo demonstracija: spremit ćemo očišćene izvorne podatke, a ne ove sintetičke uzorke. U sljedećim lekcijama najprije podijelite podatke, a SMOTE primijenite samo na skupu za treniranje. Ponovno uzorkovanje prije podjele uzrokuje curenje informacija između uzoraka za treniranje i testiranje te može umjetno povećati rezultate evaluacije. Skup za testiranje trebao bi sadržavati samo izvorne uzorke s njihovom prirodnom raspodjelom klasa. Za unakrsnu validaciju upotrijebite `imblearn` cjevovod kako bi se SMOTE pokretao samo unutar svakog skupa za treniranje.

1. Pozovite `fit_resample()`, ova strategija generira nove uzorke interpolacijom.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Uravnoteženjem podataka dobit ćete bolje rezultate pri njihovoj klasifikaciji. Razmislite o binarnoj klasifikaciji. Ako većina podataka pripada jednoj klasi, model strojnog učenja češće će predviđati tu klasu samo zato što za nju ima više podataka. Uravnoteženje podataka pomaže ukloniti ovu neravnotežu. 

1. Sada možete provjeriti broj oznaka po sastojku:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Vaš izlaz izgleda ovako:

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

    Podaci su lijepo očišćeni, uravnoteženi i vrlo ukusni! 

1. Posljednji je korak spojiti izvorne oznake i očišćene značajke, čuvajući neuravnotežene podatke za buduće lekcije:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Podatke možete još jednom pregledati pomoću `cleaned_df.head()` i `cleaned_df.info()`. Spremite kopiju tih podataka za buduće lekcije:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Ova nova CSV datoteka sada se nalazi u korijenskoj mapi podataka.

---

## 🚀Izazov

Ovaj nastavni program sadrži nekoliko zanimljivih skupova podataka. Istražite `data` mape i provjerite sadrže li skupove podataka prikladne za binarnu ili višeklasnu klasifikaciju. Koja biste pitanja postavili o tom skupu podataka?

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Ponavljanje i samostalno učenje

Istražite API za SMOTE. Za koje je slučajeve upotrebe najprikladniji? Koje probleme rješava?

## Zadatak 

[Istražite metode klasifikacije](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->