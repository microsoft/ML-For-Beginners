# Introduktion til klassifikation

I disse fire lektioner udforsker du et grundlæggende fokusområde inden for klassisk maskinlæring – _klassifikation_. Vi gennemgår brugen af forskellige klassifikationsalgoritmer med et datasæt om alle Asiens og Indiens fantastiske køkkener. Håber, du er sulten!

![bare en knivspids!](../../../../translated_images/da/pinch.1b035ec9ba7e0d40.webp)

> Fejr de panasiatiske køkkener i disse lektioner! Billede af [Jen Looper](https://twitter.com/jenlooper)

Klassifikation er en form for [overvåget læring](https://wikipedia.org/wiki/Supervised_learning) der har meget til fælles med regressionsteknikker. Hvis maskinlæring handler om at forudsige værdier eller navne på ting ved hjælp af datasæt, falder klassifikation generelt i to grupper: _binær klassifikation_ og _multiklasseklassifikation_.

[![Introduktion til klassifikation](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Klik på billedet ovenfor for at se en video: John Guttag fra MIT introducerer klassifikation

Husk:

- **Lineær regression** hjalp dig med at forudsige sammenhænge mellem variabler og lave præcise forudsigelser om, hvor et nyt datapunkt ville falde i forhold til linjen. Du kunne for eksempel forudsige _hvad et græskar ville koste i september sammenlignet med december_, for eksempel.
- **Logistisk regression** hjalp dig med at finde "binære kategorier": Ved denne pris, _er dette græskar orange eller ikke-orange_?

Klassifikation bruger forskellige algoritmer til at finde andre måder at bestemme et datapunkts mærkat eller klasse på. Lad os arbejde med disse køkkendata for at se, om vi ved at observere en gruppe ingredienser kan bestemme, hvilket køkken de stammer fra.

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Denne lektion er tilgængelig i R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Introduktion

Klassifikation er en af de grundlæggende aktiviteter for en maskinlæringsforsker og data scientist. Fra simpel klassifikation af en binær værdi ("er denne e-mail spam eller ej?"), til kompleks billedklassifikation og -segmentering ved hjælp af computervision er det altid nyttigt at kunne sortere data i klasser og stille spørgsmål til dem.

For at beskrive processen mere videnskabeligt skaber din klassifikationsmetode en prædiktiv model, der gør det muligt at kortlægge sammenhængen mellem inputvariabler og outputvariabler.

![binær kontra multiklasseklassifikation](../../../../translated_images/da/binary-multiclass.b56d0c86c81105a6.webp)

> Binære kontra multiklasseproblemer, som klassifikationsalgoritmer skal håndtere. Infografik af [Jen Looper](https://twitter.com/jenlooper)

Før vi går i gang med at rense vores data, visualisere dem og klargøre dem til vores ML-opgaver, kan vi lære lidt om de forskellige måder, maskinlæring kan bruges til at klassificere data på.

Med udgangspunkt i [statistik](https://wikipedia.org/wiki/Statistical_classification)bruger klassifikation med klassisk maskinlæring egenskaber, såsom `smoker`, `weight`, og `age` til at bestemme _sandsynligheden for at udvikle sygdom X_. Som en overvåget læringsteknik, der minder om de regressionsøvelser, du udførte tidligere, er dine data mærket, og ML-algoritmerne bruger disse mærkater til at klassificere og forudsige klasser (eller 'egenskaber') i et datasæt og tildele dem til en gruppe eller et udfald.

✅ Brug et øjeblik på at forestille dig et datasæt om køkkener. Hvilke spørgsmål ville en multiklassemodel kunne besvare? Hvilke spørgsmål ville en binær model kunne besvare? Hvad hvis du ville afgøre, om et bestemt køkken sandsynligvis bruger bukkehorn? Hvad hvis du ville undersøge, om du kunne lave en typisk indisk ret ud fra en indkøbspose fuld af stjerneanis, artiskokker, blomkål og peberrod?

[![Skøre mysterie-kurve](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Klik på billedet ovenfor for at se en video. Hele præmissen for programmet 'Chopped' er den såkaldte 'mystery basket', hvor kokke skal lave en ret ud fra et tilfældigt udvalg af ingredienser. En ML-model ville helt sikkert have været nyttig!

## Hej, 'klassifikator'

Det spørgsmål, vi gerne vil stille til dette datasæt om køkkener, er faktisk et **multiklasse-spørgsmål**, da vi har flere nationale køkkener at arbejde med. Hvilken af disse mange klasser passer dataene til, når vi får en samling ingredienser?

Scikit-learn tilbyder flere forskellige algoritmer til klassifikation af data, afhængigt af hvilken type problem du vil løse. I de næste to lektioner lærer du om flere af disse algoritmer.

## Øvelse – rens og afbalancér dine data

Den første opgave, før du går i gang med dette projekt, er at rense dine data og undersøge, hvordan du kan **afbalancere** dem. Start med den tomme fil _notebook.ipynb_ i denne mappes rod.

Det første, du skal installere, er [imblearn](https://imbalanced-learn.org/stable/). Dette er en Scikit-learn-pakke, der gør det muligt at afbalancere dataene bedre (du lærer mere om denne opgave om lidt).

1. For at installere `imblearn`, skal du køre `pip install`, sådan her:

    ```python
    pip install imblearn
    ```

1. Importér de pakker, du skal bruge til at importere og visualisere dine data, og importér også `SMOTE` fra `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Nu er du klar til at læse dataene ind som det næste.

1. Den næste opgave er at importere dataene:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Ved hjælp af `read_csv()` læses indholdet af csv-filen _cusines.csv_ og placeres i variablen `df`.

1. Undersøg dataenes form:

    ```python
    df.head()
    ```

   De første fem rækker ser sådan ud:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Hent oplysninger om disse data ved at kalde `info()`:

    ```python
    df.info()
    ```

    Dit output ligner:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Øvelse – lær om køkkener

Nu begynder arbejdet at blive mere interessant. Lad os undersøge fordelingen af data for hvert køkken 

1. Plot dataene som søjler ved at kalde `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![fordelingen af køkkendata](../../../../translated_images/da/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Find ud af, hvor mange data der er tilgængelige for hvert køkken, og udskriv antallet:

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

    outputtet ser sådan ud:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Undersøg ingredienserne

Nu kan du dykke dybere ned i dataene og lære, hvilke ingredienser der er typiske for hvert køkken. Du bør fjerne gentagne data, der skaber forvirring mellem køkkenerne, så lad os lære lidt om dette problem.

1. Opret en funktion `create_ingredient()` i Python til at oprette en ingrediensdataframe. Funktionen starter med at fjerne en ubrugelig kolonne og sorterer ingredienserne efter antal:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Nu kan du bruge funktionen til at få et overblik over de ti mest populære ingredienser for hvert køkken.

1. Kald `create_ingredient()` og plot det ved at kalde `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![thai](../../../../translated_images/da/thai.0269dbab2e78bd38.webp)

1. Gør det samme for de japanske data:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japansk](../../../../translated_images/da/japanese.30260486f2a05c46.webp)

1. Nu til de kinesiske ingredienser:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![kinesisk](../../../../translated_images/da/chinese.e62cafa5309f111a.webp)

1. Plot de indiske ingredienser:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indisk](../../../../translated_images/da/indian.2c4292002af1a1f9.webp)

1. Til sidst plottes de koreanske ingredienser:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![koreansk](../../../../translated_images/da/korean.4a4f0274f3d9805a.webp)

1. Fjern nu de mest almindelige ingredienser, der skaber forvirring mellem forskellige køkkener, ved at kalde `drop()`: 

   Alle elsker ris, hvidløg og ingefær!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Afbalancér datasættet

Nu, hvor du har renset dataene, skal du bruge [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) – "Synthetic Minority Over-sampling Technique" – til at afbalancere dem.

Dette er kun en demonstration: Vi gemmer de rensede, oprindelige data, ikke disse syntetiske eksempler. I de næste lektioner skal du først opdele dataene og kun anvende SMOTE på træningssættet. Resampling før opdelingen medfører informationslækage mellem trænings- og testeksempler og kan få evalueringsresultaterne til at se bedre ud, end de er. Testdatasættet bør kun indeholde oprindelige eksempler med deres naturlige klassefordeling. Til krydsvalidering skal du bruge en `imblearn` pipeline, så SMOTE kun køres i hvert træningsfold.

1. Kald `fit_resample()`, denne strategi genererer nye eksempler ved interpolation.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Når du afbalancerer dine data, får du bedre resultater ved klassifikation. Tænk på binær klassifikation. Hvis størstedelen af dine data tilhører én klasse, vil en ML-model forudsige denne klasse oftere, blot fordi der er flere data for den. Afbalancering af dataene korrigerer skævheder og hjælper med at fjerne denne ubalance. 

1. Nu kan du kontrollere antallet af mærkater for hver ingrediens:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Dit output ser sådan ud:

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

    Dataene er pæne og rene, afbalancerede og meget lækre! 

1. Det sidste trin er at kombinere de oprindelige mærkater med de rensede egenskaber og bevare de ubalancerede data til senere lektioner:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Du kan tage et sidste kig på dataene ved hjælp af `cleaned_df.head()` og `cleaned_df.info()`. Gem en kopi af disse data til brug i senere lektioner:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Denne nye CSV-fil kan nu findes i datamappens rod.

---

## 🚀Udfordring

Dette pensum indeholder flere interessante datasæt. Gennemgå `data` mapperne, og se, om nogen af dem indeholder datasæt, der egner sig til binær klassifikation eller multiklasseklassifikation. Hvilke spørgsmål ville du stille til dette datasæt?

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Gennemgang og selvstudium

Udforsk SMOTE's API. Hvilke anvendelsestilfælde egner den sig bedst til? Hvilke problemer løser den?

## Opgave 

[Udforsk klassifikationsmetoder](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->