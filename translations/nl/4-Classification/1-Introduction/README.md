# Inleiding tot classificatie

In deze vier lessen maak je kennis met een fundamenteel aandachtspunt van klassieke machinelearning: _classificatie_. We bekijken verschillende classificatiealgoritmen aan de hand van een dataset met alle heerlijke keukens van Azië en India. Eet smakelijk!

![een snufje!](../../../../translated_images/nl/pinch.1b035ec9ba7e0d40.webp)

> Vier de pan-Aziatische keukens in deze lessen! Afbeelding door [Jen Looper](https://twitter.com/jenlooper)

Classificatie is een vorm van [begeleid leren](https://wikipedia.org/wiki/Supervised_learning) die veel gemeen heeft met regressietechnieken. Als machinelearning draait om het voorspellen van waarden of namen voor dingen met behulp van datasets, dan valt classificatie over het algemeen uiteen in twee groepen: _binaire classificatie_ en _multiklassenclassificatie_.

[![Inleiding tot classificatie](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Klik op de afbeelding hierboven voor een video: John Guttag van MIT introduceert classificatie

Onthoud:

- **Lineaire regressie** hielp je relaties tussen variabelen te voorspellen en nauwkeurig te voorspellen waar een nieuw datapunt ten opzichte van die lijn zou vallen. Je kon bijvoorbeeld voorspellen _wat een pompoen in september zou kosten vergeleken met december_, bijvoorbeeld.
- **Logistische regressie** hielp je 'binaire categorieën' te ontdekken: bij deze prijs, _is deze pompoen oranje of niet-oranje_?

Classificatie gebruikt verschillende algoritmen om andere manieren te bepalen waarop je het label of de klasse van een datapunt kunt vaststellen. Laten we met deze gegevens over keukens werken en nagaan of we aan de hand van een groep ingrediënten kunnen bepalen uit welke keuken ze afkomstig zijn.

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Deze les is beschikbaar in R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Inleiding

Classificatie is een van de fundamentele activiteiten van machinelearningonderzoekers en datawetenschappers. Van eenvoudige classificatie van een binaire waarde ("is deze e-mail spam of niet?"), tot complexe beeldclassificatie en -segmentatie met behulp van computervisie: het is altijd nuttig om gegevens in klassen te kunnen indelen en er vragen over te stellen.

Wetenschappelijker geformuleerd: je classificatiemethode maakt een voorspellend model waarmee je de relatie tussen invoervariabelen en uitvoervariabelen in kaart kunt brengen.

![binair versus multiklassenclassificatie](../../../../translated_images/nl/binary-multiclass.b56d0c86c81105a6.webp)

> Binaire versus multiklassenproblemen voor classificatiealgoritmen. Infographic door [Jen Looper](https://twitter.com/jenlooper)

Voordat we beginnen met het opschonen en visualiseren van onze gegevens en het voorbereiden ervan voor onze machinelearningtaken, bekijken we eerst hoe machinelearning op verschillende manieren kan worden ingezet om gegevens te classificeren.

Afkomstig uit de [statistiek](https://wikipedia.org/wiki/Statistical_classification), maakt classificatie met klassieke machinelearning gebruik van kenmerken, zoals `smoker`, `weight`, en `age` om de _kans op het ontwikkelen van ziekte X_. te bepalen. Net als bij de regressieoefeningen die je eerder hebt gedaan, is je data bij deze techniek van begeleid leren gelabeld. De machinelearningalgoritmen gebruiken die labels om klassen te classificeren en te voorspellen (of 'kenmerken') van een dataset en ze toe te wijzen aan een groep of uitkomst.

✅ Neem even de tijd om je een dataset over keukens voor te stellen. Welke vragen zou een multiklassenmodel kunnen beantwoorden? Welke vragen zou een binair model kunnen beantwoorden? Wat als je wilde bepalen of een bepaalde keuken waarschijnlijk fenegriek gebruikt? Wat als je wilde nagaan of je, met een boodschappentas vol steranijs, artisjokken, bloemkool en mierikswortel, een typisch Indiaas gerecht zou kunnen maken?

[![Gekke mysterieuze mandjes](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Klik op de afbeelding hierboven voor een video. Het uitgangspunt van het programma 'Chopped' is het 'mysteriemandje', waarin koks met een willekeurige selectie ingrediënten een gerecht moeten maken. Een machinelearningmodel zou vast van pas zijn gekomen!

## Hallo, 'classifier'

De vraag die we over deze dataset met gegevens over keukens willen stellen, is eigenlijk een **multiklassenvraag**, omdat we met verschillende nationale keukens rekening moeten houden. Bij een reeks ingrediënten: bij welke van deze vele klassen passen de gegevens?

Scikit-learn biedt verschillende algoritmen voor het classificeren van gegevens, afhankelijk van het type probleem dat je wilt oplossen. In de volgende twee lessen leer je meer over een aantal van deze algoritmen.

## Oefening - je gegevens opschonen en in balans brengen

De eerste taak voordat je aan dit project begint, is je gegevens op te schonen en te onderzoeken hoe je ze kunt **uitbalanceren** Begin met het lege bestand _notebook.ipynb_ in de hoofdmap van deze map.

Het eerste wat je moet installeren is [imblearn](https://imbalanced-learn.org/stable/). Dit is een Scikit-learn-pakket waarmee je de gegevens beter in balans kunt brengen (straks leer je meer over deze taak).

1. Om te installeren `imblearn`, voer je uit `pip install`, als volgt:

    ```python
    pip install imblearn
    ```

1. Importeer de pakketten die je nodig hebt om je gegevens te importeren en te visualiseren, en importeer ook `SMOTE` uit `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Je bent nu klaar om de gegevens hierna te importeren en in te lezen.

1. De volgende taak is de gegevens te importeren:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Met `read_csv()` lees je de inhoud van het csv-bestand _cusines.csv_ en plaats je die in de variabele `df`.

1. Controleer de vorm van de gegevens:

    ```python
    df.head()
    ```

   De eerste vijf rijen zien er zo uit:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Haal informatie over deze gegevens op door aan te roepen `info()`:

    ```python
    df.info()
    ```

    Je uitvoer ziet er ongeveer zo uit:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Oefening - meer leren over keukens

Nu wordt het werk interessanter. Laten we de verdeling van de gegevens per keuken bekijken 

1. Geef de gegevens weer als staafdiagrammen door aan te roepen `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![verdeling van gegevens over keukens](../../../../translated_images/nl/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Zoek uit hoeveel gegevens er per keuken beschikbaar zijn en druk ze af:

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

    de uitvoer ziet er ongeveer zo uit:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Ingrediënten ontdekken

Nu kun je dieper in de gegevens duiken en ontdekken wat de typische ingrediënten per keuken zijn. Je moet terugkerende gegevens verwijderen die verwarring tussen keukens veroorzaken. Laten we dit probleem eens bekijken.

1. Maak een functie `create_ingredient()` in Python om een ingrediënten-dataframe te maken. Deze functie begint met het verwijderen van een onbruikbare kolom en sorteert de ingrediënten op basis van hun aantal:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Nu kun je die functie gebruiken om een idee te krijgen van de tien populairste ingrediënten per keuken.

1. Roep aan `create_ingredient()` en maak een diagram door aan te roepen `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![Thais](../../../../translated_images/nl/thai.0269dbab2e78bd38.webp)

1. Doe hetzelfde voor de Japanse gegevens:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![Japans](../../../../translated_images/nl/japanese.30260486f2a05c46.webp)

1. En nu de Chinese ingrediënten:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![Chinees](../../../../translated_images/nl/chinese.e62cafa5309f111a.webp)

1. Geef de Indiase ingrediënten weer in een diagram:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![Indiaas](../../../../translated_images/nl/indian.2c4292002af1a1f9.webp)

1. Geef tot slot de Koreaanse ingrediënten weer in een diagram:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![Koreaans](../../../../translated_images/nl/korean.4a4f0274f3d9805a.webp)

1. Verwijder nu de meest voorkomende ingrediënten die verwarring veroorzaken tussen verschillende keukens, door aan te roepen `drop()`: 

   Iedereen is dol op rijst, knoflook en gember!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## De dataset in balans brengen

Nu je de gegevens hebt opgeschoond, gebruik je [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) - "Synthetic Minority Over-sampling Technique" - om ze in balans te brengen.

Dit is alleen een demonstratie: we slaan de opgeschoonde, oorspronkelijke gegevens op, niet deze synthetische voorbeelden. Splits in de volgende lessen eerst de gegevens en pas SMOTE alleen toe op de trainingsset. Resamplen voordat je splitst, lekt informatie tussen trainings- en testvoorbeelden en kan evaluatiescores kunstmatig verhogen. De testset mag alleen oorspronkelijke voorbeelden met hun natuurlijke klasseverdeling bevatten. Gebruik voor kruisvalidatie een `imblearn` pipeline, zodat SMOTE alleen binnen elke trainingsfold wordt uitgevoerd.

1. Roep aan `fit_resample()`, met deze strategie worden nieuwe voorbeelden gegenereerd door interpolatie.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Door je gegevens in balans te brengen, krijg je betere resultaten bij het classificeren ervan. Denk eens aan een binaire classificatie. Als het merendeel van je gegevens tot één klasse behoort, zal een machinelearningmodel die klasse vaker voorspellen, simpelweg omdat er meer gegevens voor zijn. Door de gegevens in balans te brengen, corrigeer je scheve gegevens en help je deze onbalans te verminderen. 

1. Nu kun je de aantallen labels per ingrediënt controleren:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Je uitvoer ziet er ongeveer zo uit:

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

    De gegevens zijn mooi opgeschoond, in balans en bijzonder smakelijk! 

1. De laatste stap is het combineren van de oorspronkelijke labels en opgeschoonde kenmerken, waarbij de ongebalanceerde gegevens behouden blijven voor toekomstige lessen:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Je kunt de gegevens nog eens bekijken met `cleaned_df.head()` en `cleaned_df.info()`. Sla een kopie van deze gegevens op voor gebruik in toekomstige lessen:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Je vindt dit nieuwe CSV-bestand nu in de hoofdmap van de gegevensmap.

---

## 🚀Uitdaging

Deze leerroute bevat verschillende interessante datasets. Blader door de `data` mappen en kijk of er datasets tussen staan die geschikt zijn voor binaire of multiklassenclassificatie. Welke vragen zou je over deze dataset stellen?

## [Quiz na de les](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Herhalen en zelfstudie

Bekijk de API van SMOTE. Voor welke toepassingen is deze het meest geschikt? Welke problemen lost deze op?

## Opdracht 

[Verken classificatiemethoden](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->