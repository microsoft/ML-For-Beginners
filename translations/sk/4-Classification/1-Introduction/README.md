# Úvod do klasifikácie

V týchto štyroch lekciách preskúmate základné zameranie klasického strojového učenia – _klasifikácia_. Ukážeme si používanie rôznych klasifikačných algoritmov na súbore údajov o všetkých úžasných kuchyniach Ázie a Indie. Dúfame, že ste hladní!

![len štipka!](../../../../translated_images/sk/pinch.1b035ec9ba7e0d40.webp)

> Oslávte panázijské kuchyne v týchto lekciách! Obrázok od [Jen Looper](https://twitter.com/jenlooper)

Klasifikácia je forma [učenia s učiteľom](https://wikipedia.org/wiki/Supervised_learning) ktorá má veľa spoločného s regresnými technikami. Ak je strojové učenie o predpovedaní hodnôt alebo názvov pomocou súborov údajov, klasifikácia sa vo všeobecnosti delí na dve skupiny: _binárna klasifikácia_ a _multiklasová klasifikácia_.

[![Úvod do klasifikácie](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Kliknutím na obrázok vyššie si pozriete video: John Guttag z MIT predstavuje klasifikáciu

Pamätajte:

- **Lineárna regresia** vám pomohla predpovedať vzťahy medzi premennými a presne určiť, kam by vzhľadom na danú priamku spadal nový údajový bod. Mohli ste napríklad predpovedať, _akú cenu bude mať tekvica v septembri v porovnaní s decembrom_, napríklad.
- **Logistická regresia** vám pomohla objaviť „binárne kategórie“: pri tejto cenovej hladine, _je táto tekvica oranžová alebo nie je oranžová_?

Klasifikácia používa rôzne algoritmy na určovanie štítku alebo triedy údajového bodu. Pracujme s týmito údajmi o kuchyniach a zistime, či dokážeme podľa skupiny ingrediencií určiť, z ktorej kuchyne pochádzajú.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Táto lekcia je dostupná v jazyku R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Úvod

Klasifikácia je jednou zo základných činností výskumníkov v oblasti strojového učenia a dátových vedcov. Od základnej klasifikácie binárnej hodnoty („Je tento e-mail spam alebo nie?“), až po zložitú klasifikáciu a segmentáciu obrázkov pomocou počítačového videnia, je vždy užitočné vedieť triediť údaje do tried a klásť im otázky.

Vedeckejšie povedané, vaša klasifikačná metóda vytvára prediktívny model, ktorý vám umožňuje zmapovať vzťah medzi vstupnými a výstupnými premennými.

![binárna verzus multiklasová klasifikácia](../../../../translated_images/sk/binary-multiclass.b56d0c86c81105a6.webp)

> Binárne a multiklasové úlohy, ktoré musia zvládnuť klasifikačné algoritmy. Infografiku vytvorila [Jen Looper](https://twitter.com/jenlooper)

Skôr než začneme čistiť a vizualizovať údaje a pripravovať ich na úlohy strojového učenia, oboznámme sa s rôznymi spôsobmi, ako možno strojové učenie využiť na klasifikáciu údajov.

Klasifikácia odvodená zo [štatistiky](https://wikipedia.org/wiki/Statistical_classification)využíva v klasickom strojovom učení príznaky, napríklad `smoker`, `weight`, a `age` na určenie _pravdepodobnosti vzniku choroby X_. Podobne ako pri regresných cvičeniach, ktoré ste absolvovali predtým, ide o učenie s učiteľom: vaše údaje majú priradené štítky a algoritmy strojového učenia ich používajú na klasifikáciu a predpovedanie tried (alebo „príznakov“) súboru údajov a ich priradenie ku skupine alebo výsledku.

✅ Chvíľu si predstavujte súbor údajov o kuchyniach. Na aké otázky by dokázal odpovedať multiklasový model? A na aké binárny model? Čo ak by ste chceli zistiť, či sa v danej kuchyni pravdepodobne používa senovka grécka? Čo ak by ste chceli zistiť, či by sa z vrecka s badiánom, artičokmi, karfiolom a chrenom dal pripraviť typický indický pokrm?

[![Bláznivé záhadné košíky](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Kliknutím na obrázok vyššie si pozriete video. Základom relácie „Chopped“ je „záhadný košík“, v ktorom musia šéfkuchári pripraviť jedlo z náhodne vybraných ingrediencií. Model strojového učenia by im určite pomohol!

## Ahoj, klasifikátor

Otázka, ktorú chceme položiť v súvislosti s týmto súborom údajov o kuchyniach, je vlastne **multiklasová otázka**, keďže máme k dispozícii niekoľko národných kuchýň. Do ktorej z týchto tried budú patriť údaje o danej skupine ingrediencií?

Scikit-learn ponúka niekoľko rôznych algoritmov na klasifikáciu údajov, podľa typu problému, ktorý chcete riešiť. V nasledujúcich dvoch lekciách sa dozviete o niekoľkých z nich.

## Cvičenie – vyčistenie a vyváženie údajov

Prvou úlohou pred začatím tohto projektu je vyčistiť údaje a zistiť, ako ich **vyvážiť** Začnite prázdnym súborom _notebook.ipynb_ v koreňovom priečinku tohto priečinka.

Najprv nainštalujte [imblearn](https://imbalanced-learn.org/stable/). Ide o balík Scikit-learn, ktorý vám umožní lepšie vyvážiť údaje (o tejto úlohe sa o chvíľu dozviete viac).

1. Ak ho chcete nainštalovať `imblearn`, spustite `pip install`, takto:

    ```python
    pip install imblearn
    ```

1. Importujte balíky potrebné na importovanie a vizualizáciu údajov a tiež importujte `SMOTE` z `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Teraz ste pripravení načítať údaje.

1. Ďalšou úlohou bude importovať údaje:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Pomocou `read_csv()` načítate obsah súboru csv _cusines.csv_ a uložíte ho do premennej `df`.

1. Skontrolujte tvar údajov:

    ```python
    df.head()
    ```

   Prvých päť riadkov vyzerá takto:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Získajte informácie o týchto údajoch volaním `info()`:

    ```python
    df.info()
    ```

    Výstup bude vyzerať takto:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Cvičenie – spoznávame kuchyne

Teraz začína byť práca zaujímavejšia. Pozrime sa, aké je rozdelenie údajov podľa jednotlivých kuchýň 

1. Vykreslite údaje ako stĺpcový graf volaním `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![rozdelenie údajov podľa kuchyne](../../../../translated_images/sk/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Zistite, koľko údajov je k dispozícii pre každú kuchyňu, a vypíšte ich:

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

    výstup bude vyzerať takto:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Objavujeme ingrediencie

Teraz sa môžete do údajov ponoriť hlbšie a zistiť, aké ingrediencie sú typické pre jednotlivé kuchyne. Mali by ste odstrániť opakujúce sa údaje, ktoré spôsobujú nejasnosti medzi kuchyňami, a preto sa pozrime na tento problém.

1. Vytvorte funkciu `create_ingredient()` v jazyku Python na vytvorenie dátového rámca ingrediencií. Táto funkcia najprv odstráni neužitočný stĺpec a potom zoradí ingrediencie podľa počtu výskytov:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Teraz môžete pomocou tejto funkcie zistiť desať najobľúbenejších ingrediencií pre každú kuchyňu.

1. Zavolajte `create_ingredient()` a vykreslite graf volaním `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![thajská kuchyňa](../../../../translated_images/sk/thai.0269dbab2e78bd38.webp)

1. To isté urobte pre japonské údaje:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japonská kuchyňa](../../../../translated_images/sk/japanese.30260486f2a05c46.webp)

1. Teraz sa pozrime na čínske ingrediencie:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![čínska kuchyňa](../../../../translated_images/sk/chinese.e62cafa5309f111a.webp)

1. Vykreslite graf indických ingrediencií:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indická kuchyňa](../../../../translated_images/sk/indian.2c4292002af1a1f9.webp)

1. Nakoniec vykreslite graf kórejských ingrediencií:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![kórejská kuchyňa](../../../../translated_images/sk/korean.4a4f0274f3d9805a.webp)

1. Teraz odstráňte najbežnejšie ingrediencie, ktoré spôsobujú nejasnosti medzi rôznymi kuchyňami, volaním `drop()`: 

   Každý má rád ryžu, cesnak a zázvor!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Vyvážte súbor údajov

Teraz, keď ste údaje vyčistili, použite [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) – „Synthetic Minority Over-sampling Technique“ – na ich vyváženie.

Toto je len ukážka: uložíme vyčistené pôvodné údaje, nie tieto syntetické vzorky. V nasledujúcich lekciách najprv rozdeľte údaje a použite SMOTE iba na trénovacej množine. Prevzorkovanie pred rozdelením spôsobuje únik informácií medzi trénovacími a testovacími vzorkami a môže umelo zvýšiť skóre vyhodnotenia. Testovacia množina by mala obsahovať iba pôvodné vzorky s prirodzeným rozdelením tried. Pri krížovej validácii použite `imblearn` pipeline, aby sa SMOTE spúšťal iba v rámci každej trénovacej časti.

1. Zavolajte `fit_resample()`, táto stratégia vytvára nové vzorky interpoláciou.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Vyvážením údajov dosiahnete lepšie výsledky pri ich klasifikácii. Zamyslite sa nad binárnou klasifikáciou. Ak väčšina vašich údajov patrí do jednej triedy, model strojového učenia bude túto triedu predpovedať častejšie jednoducho preto, že je pre ňu k dispozícii viac údajov. Vyváženie údajov pomáha odstrániť túto nerovnováhu. 

1. Teraz môžete skontrolovať počty štítkov pre jednotlivé ingrediencie:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Výstup bude vyzerať takto:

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

    Údaje sú pekne vyčistené, vyvážené a veľmi chutné! 

1. Posledným krokom je spojiť pôvodné štítky s vyčistenými príznakmi a zachovať nevyvážené údaje na použitie v budúcich lekciách:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Údaje si môžete ešte raz prezrieť pomocou `cleaned_df.head()` a `cleaned_df.info()`. Uložte si ich kópiu na použitie v budúcich lekciách:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Tento nový súbor CSV teraz nájdete v koreňovom priečinku s údajmi.

---

## 🚀Výzva

Tento učebný plán obsahuje niekoľko zaujímavých súborov údajov. Prezrite si priečinky `data` a zistite, či niektorý z nich obsahuje súbory údajov vhodné na binárnu alebo multiklasovú klasifikáciu. Aké otázky by ste k týmto údajom položili?

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Opakovanie a samostatné štúdium

Preskúmajte rozhranie API nástroja SMOTE. Na aké prípady použitia sa hodí najlepšie? Aké problémy rieši?

## Zadanie 

[Preskúmajte metódy klasifikácie](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->