# Uvod v klasifikacijo

V teh štirih lekcijah boste raziskali temeljno področje klasičnega strojnega učenja – _klasifikacijo_. Spoznali bomo uporabo različnih klasifikacijskih algoritmov na naboru podatkov o vseh čudovitih azijskih in indijskih kuhinjah. Upamo, da ste lačni!

![samo ščepec!](../../../../translated_images/sl/pinch.1b035ec9ba7e0d40.webp)

> V teh lekcijah proslavite vseazijske kuhinje! Slika avtorice [Jen Looper](https://twitter.com/jenlooper)

Klasifikacija je oblika [nadzorovanega učenja](https://wikipedia.org/wiki/Supervised_learning) ki ima veliko skupnega z regresijskimi tehnikami. Če gre pri strojnem učenju za napovedovanje vrednosti ali imen na podlagi naborov podatkov, se klasifikacija na splošno deli v dve skupini: _binarna klasifikacija_ in _večrazredna klasifikacija_.

[![Uvod v klasifikacijo](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Kliknite zgornjo sliko za videoposnetek: John Guttag z MIT-a predstavi klasifikacijo

Ne pozabite:

- **Linearna regresija** vam je pomagala napovedati povezave med spremenljivkami in natančno oceniti, kam bi se glede na premico umestila nova podatkovna točka. Tako bi lahko na primer napovedali, _kakšna bi bila cena buče septembra v primerjavi z decembrom_, na primer.
- **Logistična regresija** vam je pomagala odkriti »binarne kategorije«: pri tej ceni, _ali je ta buča oranžna ali ni oranžna_?

Klasifikacija uporablja različne algoritme za določanje drugih načinov označevanja podatkovne točke oziroma njenega razreda. Oglejmo si te podatke o kuhinjah in preverimo, ali lahko na podlagi skupine sestavin ugotovimo, iz katere kuhinje izvirajo.

## [Preizkus pred lekcijo](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Ta lekcija je na voljo v R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Uvod

Klasifikacija je ena od temeljnih dejavnosti raziskovalcev strojnega učenja in podatkovnih znanstvenikov. Od osnovne klasifikacije binarne vrednosti (»Ali je to e-poštno sporočilo neželena pošta ali ne?«), do kompleksne klasifikacije in segmentacije slik z računalniškim vidom – vedno je koristno podatke razvrščati v razrede in jim zastavljati vprašanja.

Če ta postopek opišemo bolj znanstveno, vaša metoda klasifikacije ustvari napovedni model, ki vam omogoča preslikavo povezav med vhodnimi in izhodnimi spremenljivkami.

![binarna in večrazredna klasifikacija](../../../../translated_images/sl/binary-multiclass.b56d0c86c81105a6.webp)

> Binarni in večrazredni problemi, ki jih morajo obravnavati klasifikacijski algoritmi. Infografiko je ustvarila [Jen Looper](https://twitter.com/jenlooper)

Preden začnemo čistiti podatke, jih vizualizirati in pripraviti za naloge strojnega učenja, spoznajmo nekaj načinov, kako lahko strojno učenje uporabimo za klasifikacijo podatkov.

Izhaja iz [statistike](https://wikipedia.org/wiki/Statistical_classification), klasifikacija s klasičnim strojnim učenjem uporablja značilke, kot so `smoker`, `weight`, in `age` za določitev _verjetnosti za razvoj bolezni X_. Tako kot pri regresijskih vajah, ki ste jih opravili prej, gre tudi tu za nadzorovano učenje: podatki so označeni, algoritmi strojnega učenja pa te oznake uporabijo za razvrščanje in napovedovanje razredov (oziroma »značilk«) v naboru podatkov ter njihovo dodelitev skupini ali izidu.

✅ Vzemite si trenutek in si zamislite nabor podatkov o kuhinjah. Na katero vprašanje bi lahko odgovoril večrazredni model? Na katero pa binarni model? Kaj pa, če bi želeli ugotoviti, ali se v določeni kuhinji verjetno uporablja grško seno? Kaj če bi želeli preveriti, ali bi lahko iz vrečke z živili, polne zvezdastega janeža, artičok, cvetače in hrena, pripravili značilno indijsko jed?

[![Nore skrivnostne košare](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Kliknite zgornjo sliko za videoposnetek. Celotna zamisel oddaje »Chopped« temelji na »skrivnostni košari«, iz katere morajo kuharji pripraviti jed iz naključno izbranih sestavin. Zagotovo bi jim model strojnega učenja prišel prav!

## Pozdravljen, »klasifikator«

Vprašanje, ki ga želimo zastaviti v zvezi s tem naborom podatkov o kuhinjah, je pravzaprav **večrazredno vprašanje**, saj imamo na voljo več možnih nacionalnih kuhinj. V kateri od teh številnih razredov se bodo uvrstili podatki o dani skupini sestavin?

Scikit-learn ponuja več različnih algoritmov za klasifikacijo podatkov, odvisno od vrste problema, ki ga želite rešiti. V naslednjih dveh lekcijah boste spoznali več teh algoritmov.

## Vaja – očistite in uravnotežite podatke

Prva naloga pred začetkom tega projekta je očistiti podatke in raziskati, kako jih **uravnotežiti** Začnite s prazno datoteko _notebook.ipynb_ v korenski mapi.

Najprej namestite [imblearn](https://imbalanced-learn.org/stable/). To je paket Scikit-learn, ki vam bo omogočil boljše uravnoteženje podatkov (o tej nalogi boste izvedeli več čez trenutek).

1. Za namestitev `imblearn`, zaženite `pip install`, takole:

    ```python
    pip install imblearn
    ```

1. Uvozite pakete, ki jih potrebujete za uvoz in vizualizacijo podatkov, ter uvozite tudi `SMOTE` iz `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Zdaj ste pripravljeni, da uvozite podatke.

1. Naslednja naloga je uvoz podatkov:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Z uporabo `read_csv()` bomo prebrali vsebino datoteke CSV _cusines.csv_ in jo shranili v spremenljivko `df`.

1. Preverite obliko podatkov:

    ```python
    df.head()
    ```

   Prvih pet vrstic je videti takole:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Pridobite informacije o teh podatkih tako, da pokličete `info()`:

    ```python
    df.info()
    ```

    Vaš izpis bo podoben temu:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Vaja – spoznajte kuhinje

Zdaj postaja delo zanimivejše. Odkrijmo porazdelitev podatkov za posamezno kuhinjo 

1. Podatke prikažite s stolpci tako, da pokličete `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![porazdelitev podatkov po kuhinjah](../../../../translated_images/sl/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Ugotovite, koliko podatkov je na voljo za posamezno kuhinjo, in jih izpišite:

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

    izpis bo videti takole:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Spoznavanje sestavin

Zdaj lahko podrobneje raziščete podatke in ugotovite, katere sestavine so značilne za posamezno kuhinjo. Odstranite ponavljajoče se podatke, ki povzročajo zmedo med kuhinjami, zato spoznajmo to težavo.

1. Ustvarite funkcijo `create_ingredient()` v Pythonu, ki bo ustvarila podatkovni okvir sestavin. Funkcija bo najprej odstranila nekoristen stolpec in nato razvrstila sestavine po številu pojavitev:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Zdaj lahko s to funkcijo dobite predstavo o desetih najpogostejših sestavinah za posamezno kuhinjo.

1. Pokličite `create_ingredient()` in prikažite graf tako, da pokličete `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![tajska kuhinja](../../../../translated_images/sl/thai.0269dbab2e78bd38.webp)

1. Enako naredite za japonske podatke:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japonska kuhinja](../../../../translated_images/sl/japanese.30260486f2a05c46.webp)

1. Zdaj pa še kitajske sestavine:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![kitajska kuhinja](../../../../translated_images/sl/chinese.e62cafa5309f111a.webp)

1. Prikažite graf indijskih sestavin:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indijska kuhinja](../../../../translated_images/sl/indian.2c4292002af1a1f9.webp)

1. Nazadnje prikažite graf korejskih sestavin:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![korejska kuhinja](../../../../translated_images/sl/korean.4a4f0274f3d9805a.webp)

1. Zdaj odstranite najpogostejše sestavine, ki povzročajo zmedo med različnimi kuhinjami, tako da pokličete `drop()`: 

   Vsi imajo radi riž, česen in ingver!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Uravnotežite nabor podatkov

Zdaj, ko ste podatke očistili, uporabite [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) – »Synthetic Minority Over-sampling Technique« (tehnika sintetičnega prekomernega vzorčenja manjšinskega razreda) – za njihovo uravnoteženje.

To je samo prikaz: shranili bomo očiščene izvirne podatke, ne pa teh sintetičnih vzorcev. V naslednjih lekcijah najprej razdelite podatke in uporabite SMOTE samo na učni množici. Ponovno vzorčenje pred razdelitvijo povzroči uhajanje informacij med učnimi in testnimi vzorci ter lahko napihne ocene uspešnosti. Testna množica naj vsebuje samo izvirne vzorce z njihovo naravno porazdelitvijo razredov. Za navzkrižno preverjanje uporabite `imblearn` cevovod, da se SMOTE izvaja samo znotraj vsake učne podmnožice.

1. Pokličite `fit_resample()`, ta strategija ustvari nove vzorce z interpolacijo.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Z uravnoteženjem podatkov boste dosegli boljše rezultate pri njihovi klasifikaciji. Pomislite na binarno klasifikacijo. Če večina podatkov pripada enemu razredu, bo model strojnega učenja pogosteje napovedal ta razred zgolj zato, ker je zanj na voljo več podatkov. Uravnoteženje podatkov odpravi izkrivljenost in pomaga zmanjšati to neravnovesje. 

1. Zdaj lahko preverite število oznak za posamezno sestavino:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Izpis je videti takole:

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

    Podatki so lepo očiščeni, uravnoteženi in zelo okusni! 

1. Zadnji korak je združiti izvirne oznake in očiščene značilke ter ohraniti neuravnotežene podatke za prihodnje lekcije:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Podatke si lahko še enkrat ogledate z uporabo `cleaned_df.head()` in `cleaned_df.info()`. Shranite kopijo teh podatkov za uporabo v prihodnjih lekcijah:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    To svežo datoteko CSV zdaj najdete v korenski mapi data.

---

## 🚀Izziv

Ta učni načrt vsebuje več zanimivih naborov podatkov. Raziščite `data` mape in preverite, ali kateri od naborov podatkov ustreza binarni ali večrazredni klasifikaciji. Katera vprašanja bi zastavili v zvezi s tem naborom podatkov?

## [Preizkus po lekciji](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Ponovitev in samostojno učenje

Raziščite API za SMOTE. Za katere primere uporabe je najprimernejši? Katere težave rešuje?

## Naloga 

[Raziščite metode klasifikacije](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->