# Įvadas į klasifikaciją

Šiose keturiose pamokose susipažinsite su viena iš pagrindinių klasikinio mašininio mokymosi sričių – _klasifikacija_. Aptarsime, kaip naudoti įvairius klasifikavimo algoritmus su duomenų rinkiniu apie nuostabias Azijos ir Indijos virtuves. Tikimės, kad išalkote!

![tik žiupsnelis!](../../../../translated_images/lt/pinch.1b035ec9ba7e0d40.webp)

> Šiose pamokose švęskite visos Azijos virtuvių įvairovę! Iliustracija: [Jen Looper](https://twitter.com/jenlooper)

Klasifikacija yra [prižiūrimojo mokymosi](https://wikipedia.org/wiki/Supervised_learning) forma, turinti daug bendro su regresijos metodais. Jei mašininis mokymasis yra vertybių ar pavadinimų prognozavimas naudojant duomenų rinkinius, klasifikavimas paprastai skirstomas į dvi grupes: _dvejetainę klasifikaciją_ ir _daugiaklasę klasifikaciją_.

[![Įvadas į klasifikaciją](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Spustelėkite aukščiau esantį paveikslėlį ir žiūrėkite vaizdo įrašą: MIT profesorius Johnas Guttagas pristato klasifikaciją

Prisiminkite:

- **Tiesinė regresija** padėjo jums numatyti ryšius tarp kintamųjų ir tiksliai nuspėti, kur tiesės atžvilgiu atsidurs naujas duomenų taškas. Taigi galėjote nuspėti, _kiek kainuos moliūgas rugsėjį, palyginti su gruodžiu_, pavyzdžiui.
- **Logistinė regresija** padėjo jums nustatyti „dvejetaines kategorijas“: esant šiai kainai, _ar šis moliūgas yra oranžinis, ar ne_?

Klasifikavimui naudojami įvairūs algoritmai, padedantys nustatyti duomenų taško žymą ar klasę. Panagrinėkime šiuos virtuvių duomenis ir patikrinkime, ar pagal ingredientų grupę galime nustatyti, iš kurios virtuvės ji kilusi.

## [Testas prieš pamoką](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Ši pamoka parengta R kalba!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Įvadas

Klasifikavimas yra viena pagrindinių mašininio mokymosi tyrėjų ir duomenų mokslininkų užduočių. Nuo paprasto dvejetainės reikšmės klasifikavimo („Ar šis el. laiškas yra brukalas, ar ne?“), iki sudėtingo vaizdų klasifikavimo ir segmentavimo naudojant kompiuterinę regą – visada naudinga suskirstyti duomenis į klases ir užduoti jiems klausimų.

Moksliškiau tariant, klasifikavimo metodas sukuria nuspėjamąjį modelį, leidžiantį susieti įvesties kintamuosius su išvesties kintamaisiais.

![dvejetainė ir daugiaklasė klasifikacija](../../../../translated_images/lt/binary-multiclass.b56d0c86c81105a6.webp)

> Dvejetainės ir daugiaklasės užduotys, kurias sprendžia klasifikavimo algoritmai. Infografika: [Jen Looper](https://twitter.com/jenlooper)

Prieš pradėdami valyti ir vizualizuoti duomenis bei ruošti juos mašininio mokymosi užduotims, susipažinkime su įvairiais būdais, kaip mašininis mokymasis gali būti pasitelktas duomenims klasifikuoti.

Klasikinis mašininis mokymasis, kilęs iš [statistikos](https://wikipedia.org/wiki/Statistical_classification), klasifikavimui naudoja požymius, pavyzdžiui, `smoker`, `weight`, ir `age` nustatyti _tikimybę susirgti X liga_. Kaip ir anksčiau atliktose regresijos užduotyse, tai prižiūrimojo mokymosi metodas: jūsų duomenys yra pažymėti, o mašininio mokymosi algoritmai naudoja tas žymas, kad klasifikuotų duomenis ir numatytų klases (arba duomenų rinkinio „požymius“) ir priskirtų juos grupei ar rezultatui.

✅ Akimirką įsivaizduokite virtuvių duomenų rinkinį. Į kokius klausimus galėtų atsakyti daugiaklasis modelis? O į kokius – dvejetainis? O jei norėtumėte nustatyti, ar tikėtina, kad tam tikroje virtuvėje naudojamos ožragės? Kaip patikrintumėte, ar iš dovanoto maišelio, pilno žvaigždanyžių, artišokų, žiedinių kopūstų ir krienų, būtų galima pagaminti tipišką indišką patiekalą?

[![Pašėlę paslaptingi krepšeliai](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Spustelėkite aukščiau esantį paveikslėlį ir žiūrėkite vaizdo įrašą. Visa laidos „Chopped“ esmė – „paslaptingas krepšelis“, iš kurio virėjai turi pagaminti patiekalą iš atsitiktinai parinktų ingredientų. Tikrai mašininio mokymosi modelis būtų padėjęs!

## Sveiki, „klasifikatoriau“

Šiame virtuvių duomenų rinkinyje norime atsakyti į **daugiaklasį klausimą**, nes turime kelias galimas nacionalines virtuves. Kuriai iš daugelio klasių priklausys duomenys, atsižvelgiant į turimą ingredientų rinkinį?

Scikit-learn siūlo kelis skirtingus duomenų klasifikavimo algoritmus, kuriuos galite pasirinkti pagal sprendžiamą uždavinį. Kitose dviejose pamokose susipažinsite su keliais iš šių algoritmų.

## Praktinė užduotis – išvalykite ir subalansuokite duomenis

Pirmiausia, prieš pradedant šį projektą, reikia išvalyti duomenis ir išsiaiškinti, kaip juos **subalansuoti** Pradėkite nuo tuščio _notebook.ipynb_ failo, esančio šio aplanko šakniniame kataloge.

Pirmiausia reikia įdiegti [imblearn](https://imbalanced-learn.org/stable/). Tai Scikit-learn paketas, kuris padės geriau subalansuoti duomenis (apie šią užduotį netrukus sužinosite daugiau).

1. Norėdami įdiegti `imblearn`paleiskite `pip install`, štai taip:

    ```python
    pip install imblearn
    ```

1. Importuokite paketus, kurių reikia duomenims importuoti ir vizualizuoti, taip pat importuokite `SMOTE` iš `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Dabar esate pasirengę importuoti duomenis.

1. Kita užduotis – importuoti duomenis:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Naudojant `read_csv()` bus perskaitytas csv failo turinys _cusines.csv_ ir jis bus įrašytas į kintamąjį `df`.

1. Patikrinkite duomenų formą:

    ```python
    df.head()
    ```

   Štai pirmosios penkios eilutės:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Gaukite informacijos apie šiuos duomenis iškviesdami `info()`:

    ```python
    df.info()
    ```

    Jūsų rezultatas atrodys taip:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Praktinė užduotis – susipažinkite su virtuvėmis

Dabar prasideda įdomesnis darbas. Išsiaiškinkime, kaip pasiskirstę duomenys pagal virtuves 

1. Pavaizduokite duomenis stulpeline diagrama iškviesdami `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![virtuvių duomenų pasiskirstymas](../../../../translated_images/lt/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Sužinokite, kiek duomenų turima apie kiekvieną virtuvę, ir juos išveskite:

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

    rezultatas atrodys taip:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Atraskite ingredientus

Dabar galite nuodugniau išanalizuoti duomenis ir sužinoti, kokie ingredientai būdingi kiekvienai virtuvei. Reikėtų pašalinti pasikartojančius duomenis, kurie kelia painiavą tarp virtuvių, todėl panagrinėkime šią problemą.

1. Sukurkite funkciją `create_ingredient()` Python kalba, kuri sukurtų ingredientų duomenų rėmelį. Ši funkcija pirmiausia pašalins nenaudingą stulpelį, o tada surikiuos ingredientus pagal jų skaičių:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Dabar šią funkciją galite naudoti norėdami sužinoti dešimt populiariausių kiekvienos virtuvės ingredientų.

1. Iškvieskite `create_ingredient()` ir nubraižykite grafiką iškviesdami `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![tajų virtuvė](../../../../translated_images/lt/thai.0269dbab2e78bd38.webp)

1. Tą patį atlikite su Japonijos duomenimis:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japonų virtuvė](../../../../translated_images/lt/japanese.30260486f2a05c46.webp)

1. Dabar panagrinėkite Kinijos ingredientus:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![kinų virtuvė](../../../../translated_images/lt/chinese.e62cafa5309f111a.webp)

1. Pavaizduokite Indijos ingredientus:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indų virtuvė](../../../../translated_images/lt/indian.2c4292002af1a1f9.webp)

1. Galiausiai nubraižykite Korėjos ingredientų grafiką:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![korėjiečių virtuvė](../../../../translated_images/lt/korean.4a4f0274f3d9805a.webp)

1. Dabar pašalinkite dažniausiai naudojamus ingredientus, kurie kelia painiavą tarp skirtingų virtuvių, iškviesdami `drop()`: 

   Visi mėgsta ryžius, česnakus ir imbierą!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Subalansuokite duomenų rinkinį

Dabar, kai išvalėte duomenis, naudokite [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) – „Synthetic Minority Over-sampling Technique“ – kad juos subalansuotumėte.

Tai tik demonstracija: išsaugosime išvalytus pradinius duomenis, o ne šiuos sintetinius pavyzdžius. Kitose pamokose pirmiausia padalykite duomenis ir taikykite SMOTE tik mokymo rinkiniui. Perėmus duomenis prieš juos padalijant, informacija iš mokymo pavyzdžių nuteka į testavimo pavyzdžius ir gali dirbtinai padidinti vertinimo rezultatus. Testavimo rinkinyje turėtų būti tik pradiniai pavyzdžiai su natūraliu klasių pasiskirstymu. Kryžminiam patikrinimui naudokite `imblearn` konvejerį, kad SMOTE būtų vykdomas tik kiekvienoje mokymo dalyje.

1. Iškvieskite `fit_resample()`, ši strategija sukuria naujus pavyzdžius interpoliuodama.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Subalansavę duomenis, klasifikuodami gausite geresnius rezultatus. Pagalvokite apie dvejetainę klasifikaciją. Jei dauguma duomenų priklauso vienai klasei, mašininio mokymosi modelis dažniau prognozuos tą klasę vien dėl to, kad jai priklauso daugiau duomenų. Duomenų balansavimas padeda pašalinti šį iškreiptą pasiskirstymą ir disbalansą. 

1. Dabar galite patikrinti kiekvieno ingrediento žymų skaičių:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Jūsų rezultatas atrodys taip:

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

    Duomenys gražūs, švarūs, subalansuoti ir labai gardūs! 

1. Paskutinis žingsnis – sujungti pradines žymas ir išvalytus požymius, išsaugant nesubalansuotus duomenis būsimoms pamokoms:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Dar kartą peržiūrėti duomenis galite naudodami `cleaned_df.head()` ir `cleaned_df.info()`. Išsaugokite šių duomenų kopiją, kad galėtumėte naudoti būsimose pamokose:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Šį naują CSV failą dabar rasite pagrindiniame duomenų aplanke.

---

## 🚀Iššūkis

Šioje mokymo programoje yra keli įdomūs duomenų rinkiniai. Peržiūrėkite `data` aplankus ir patikrinkite, ar kuriuose nors iš jų yra duomenų rinkinių, tinkamų dvejetainei arba daugiaklasei klasifikacijai. Kokius klausimus užduotumėte apie šį duomenų rinkinį?

## [Testas po pamokos](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Apžvalga ir savarankiškas mokymasis

Panagrinėkite SMOTE API. Kokiems atvejams ji tinkamiausia? Kokias problemas ji sprendžia?

## Užduotis 

[Susipažinkite su klasifikavimo metodais](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->