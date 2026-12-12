# Úvod do klasifikace

V těchto čtyřech lekcích se seznámíte se základním zaměřením klasického strojového učení – _klasifikací_. Ukážeme si, jak používat různé klasifikační algoritmy na datové sadě o skvělých kuchyních Asie a Indie. Doufáme, že máte hlad!

![jen špetka!](../../../../translated_images/cs/pinch.1b035ec9ba7e0d40.webp)

> Oslavte asijské kuchyně v těchto lekcích! Obrázek od [Jen Looper](https://twitter.com/jenlooper)

Klasifikace je forma [učení s učitelem](https://wikipedia.org/wiki/Supervised_learning) která má mnoho společného s regresními technikami. Pokud strojové učení spočívá v předpovídání hodnot nebo názvů věcí pomocí datových sad, klasifikace obecně spadá do dvou skupin: _binární klasifikace_ a _vícetřídní klasifikace_.

[![Úvod do klasifikace](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Kliknutím na obrázek výše spustíte video: John Guttag z MIT představuje klasifikaci

Pamatujte:

- **Lineární regrese** vám pomohla předpovídat vztahy mezi proměnnými a přesně určit, kam vzhledem k této přímce spadne nový datový bod. Mohli jste tak například předpovědět, _jaká bude cena dýně v září oproti prosinci_, například.
- **Logistická regrese** vám pomohla odhalit „binární kategorie“: při této ceně _je tato dýně oranžová, nebo ne_?

Klasifikace využívá různé algoritmy k určování dalších způsobů, jak datovému bodu přiřadit štítek neboli třídu. Pojďme pracovat s těmito údaji o kuchyních a zjistit, zda podle skupiny ingrediencí dokážeme určit kuchyni, ze které pocházejí.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Tato lekce je dostupná v jazyce R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Úvod

Klasifikace je jednou ze základních činností výzkumníků strojového učení a datových vědců. Od základní klasifikace binární hodnoty („Je tento e-mail spam, nebo není?“)až po složitou klasifikaci a segmentaci obrázků pomocí počítačového vidění je vždy užitečné umět třídit data do tříd a klást jim otázky.

Vědecky řečeno, vaše klasifikační metoda vytváří prediktivní model, který umožňuje mapovat vztah mezi vstupními a výstupními proměnnými.

![binární vs. vícetřídní klasifikace](../../../../translated_images/cs/binary-multiclass.b56d0c86c81105a6.webp)

> Binární a vícetřídní úlohy, se kterými se klasifikační algoritmy musí vypořádat. Infografika od [Jen Looper](https://twitter.com/jenlooper)

Než začneme čistit data, vizualizovat je a připravovat pro úlohy strojového učení, seznamme se s různými způsoby, jak lze strojové učení využít ke klasifikaci dat.

Klasifikace, vycházející ze [statistiky](https://wikipedia.org/wiki/Statistical_classification), využívá v klasickém strojovém učení příznaky, například `smoker`, `weight`a také `age` k určení _pravděpodobnosti vzniku nemoci X_. Stejně jako u regresních cvičení, která jste dělali dříve, jde o techniku učení s učitelem: vaše data jsou označená a algoritmy strojového učení tato označení používají ke klasifikaci a předpovídání tříd (neboli „příznaků“) datové sady a jejich přiřazení ke skupině nebo výsledku.

✅ Představte si na chvíli datovou sadu o kuchyních. Na jaké otázky by dokázal odpovědět vícetřídní model? A na jaké binární model? Co kdybyste chtěli určit, zda se v dané kuchyni pravděpodobně používá pískavice? A co kdybyste chtěli zjistit, zda by se z tašky plné badyánu, artyčoků, květáku a křenu dalo připravit typické indické jídlo?

[![Bláznivé tajemné košíky](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Kliknutím na obrázek výše spustíte video. Celý koncept pořadu „Chopped“ spočívá v „tajemném košíku“, ze surovin z náhodného výběru musí kuchaři připravit nějaké jídlo. Model strojového učení by jim jistě pomohl!

## Ahoj, „klasifikátore“

Otázka, kterou chceme této datové sadě o kuchyních položit, je vlastně **vícetřídní otázka**, protože pracujeme s několika možnými národními kuchyněmi. Do které z těchto mnoha tříd budou patřit data odpovídající dané skupině ingrediencí?

Scikit-learn nabízí několik různých algoritmů pro klasifikaci dat podle toho, jaký problém chcete vyřešit. V následujících dvou lekcích se seznámíte s několika z těchto algoritmů.

## Cvičení – vyčistěte a vyvažte data

Prvním úkolem před zahájením tohoto projektu je vyčistit data a prozkoumat, jak je **vyvážit** Začněte s prázdným souborem _notebook.ipynb_ v kořenové složce této složky.

Nejprve je třeba nainstalovat [imblearn](https://imbalanced-learn.org/stable/). Jde o balíček Scikit-learn, který vám umožní lépe vyvážit data (o tomto úkolu se za chvíli dozvíte více).

1. Chcete-li nainstalovat `imblearn`, spusťte `pip install`, například takto:

    ```python
    pip install imblearn
    ```

1. Importujte balíčky potřebné k načtení a vizualizaci dat a také importujte `SMOTE` z `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Nyní jste připraveni načíst data.

1. Dalším úkolem je načíst data:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Pomocí `read_csv()` načtete obsah souboru CSV _cusines.csv_ a uložíte ho do proměnné `df`.

1. Zkontrolujte tvar dat:

    ```python
    df.head()
    ```

   Prvních pět řádků vypadá takto:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Informace o těchto datech získáte zavoláním `info()`:

    ```python
    df.info()
    ```

    Váš výstup bude vypadat takto:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Cvičení – seznamte se s kuchyněmi

Teď začíná být práce zajímavější. Zjistěme, jak jsou data rozložena podle jednotlivých kuchyní 

1. Vykreslete data jako sloupce zavoláním `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![rozložení dat podle kuchyně](../../../../translated_images/cs/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Zjistěte, kolik dat je k dispozici pro jednotlivé kuchyně, a vypište je:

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

    výstup bude vypadat takto:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Objevování ingrediencí

Nyní můžete data prozkoumat podrobněji a zjistit, jaké ingredience jsou typické pro jednotlivé kuchyně. Měli byste odstranit opakující se údaje, které způsobují záměnu mezi kuchyněmi, a proto se o tomto problému nejprve něco dozvíme.

1. Vytvořte funkci `create_ingredient()` v Pythonu, která vytvoří datový rámec ingrediencí. Funkce nejprve odstraní neužitečný sloupec a pak seřadí ingredience podle četnosti:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Nyní můžete tuto funkci použít k zjištění deseti nejoblíbenějších ingrediencí pro jednotlivé kuchyně.

1. Zavolejte `create_ingredient()` a vykreslete je zavoláním `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![thajské](../../../../translated_images/cs/thai.0269dbab2e78bd38.webp)

1. Totéž proveďte pro japonská data:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japonské](../../../../translated_images/cs/japanese.30260486f2a05c46.webp)

1. A teď čínské ingredience:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![čínské](../../../../translated_images/cs/chinese.e62cafa5309f111a.webp)

1. Vykreslete indické ingredience:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indické](../../../../translated_images/cs/indian.2c4292002af1a1f9.webp)

1. Nakonec vykreslete korejské ingredience:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![korejské](../../../../translated_images/cs/korean.4a4f0274f3d9805a.webp)

1. Nyní zavoláním odstraňte nejběžnější ingredience, které způsobují záměnu mezi různými kuchyněmi `drop()`: 

   Rýži, česnek a zázvor má rád každý!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Vyvažte datovou sadu

Nyní, když jste data vyčistili, použijte [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) – „Synthetic Minority Over-sampling Technique“ (techniku syntetického převzorkování menšinové třídy) – k jejich vyvážení.

Jde pouze o ukázku: uložíme vyčištěná původní data, nikoli tyto syntetické vzorky. V následujících lekcích nejprve rozdělte data a SMOTE použijte pouze na trénovací množinu. Převzorkování před rozdělením způsobuje únik informací mezi trénovacími a testovacími vzorky a může nadhodnotit výsledky vyhodnocení. Testovací množina by měla obsahovat pouze původní vzorky s přirozeným rozložením tříd. Při křížové validaci použijte `imblearn` pipeline, aby se SMOTE spouštěl pouze uvnitř každého trénovacího foldu.

1. Zavolejte `fit_resample()`, tato strategie vytváří nové vzorky interpolací.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Vyvážením dat dosáhnete lepších výsledků při jejich klasifikaci. Představte si binární klasifikaci. Pokud většina vašich dat patří do jedné třídy, model strojového učení bude tuto třídu předpovídat častěji, jednoduše proto, že je pro ni k dispozici více dat. Vyvážení dat napraví jejich vychýlené rozložení a pomůže tuto nerovnováhu odstranit. 

1. Nyní můžete zkontrolovat počty štítků pro jednotlivé ingredience:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Výstup bude vypadat takto:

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

    Data jsou pěkně čistá, vyvážená a velmi chutná! 

1. Posledním krokem je spojit původní štítky s vyčištěnými příznaky a zachovat nevyvážená data pro budoucí lekce:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Na data se můžete ještě jednou podívat pomocí `cleaned_df.head()` a `cleaned_df.info()`. Uložte kopii těchto dat pro budoucí lekce:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Tento nový soubor CSV nyní najdete v kořenové složce data.

---

## 🚀Výzva

Tento vzdělávací program obsahuje několik zajímavých datových sad. Projděte si složky `data` a zjistěte, zda některá obsahuje datové sady vhodné pro binární nebo vícetřídní klasifikaci. Jaké otázky byste této datové sadě položili?

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Opakování a samostudium

Prozkoumejte API SMOTE. Pro jaké případy použití se hodí nejlépe? Jaké problémy řeší?

## Zadání 

[Prozkoumejte metody klasifikace](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->