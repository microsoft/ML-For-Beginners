# Introduktion till klassificering

I de här fyra lektionerna utforskar du ett grundläggande fokusområde inom klassisk maskininlärning – _klassificering_. Vi går igenom hur du använder olika klassificeringsalgoritmer med en datamängd om alla de fantastiska köken i Asien och Indien. Hoppas att du är hungrig!

![bara en nypa!](../../../../translated_images/sv/pinch.1b035ec9ba7e0d40.webp)

> Fira de panasiatiska köken i de här lektionerna! Bild av [Jen Looper](https://twitter.com/jenlooper)

Klassificering är en form av [övervakad inlärning](https://wikipedia.org/wiki/Supervised_learning) som har mycket gemensamt med regressionstekniker. Om maskininlärning handlar om att förutsäga värden eller namn på saker med hjälp av datamängder, delas klassificering i allmänhet in i två grupper: _binär klassificering_ och _multiklassklassificering_.

[![Introduktion till klassificering](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Klicka på bilden ovan för en video: John Guttag från MIT introducerar klassificering

Kom ihåg:

- **Linjär regression** hjälpte dig att förutsäga samband mellan variabler och göra träffsäkra förutsägelser om var en ny datapunkt skulle hamna i förhållande till den linjen. Du kunde till exempel förutsäga _vad en pumpa skulle kosta i september jämfört med i december_, till exempel.
- **Logistisk regression** hjälpte dig att upptäcka ”binära kategorier”: vid det här priset, _är den här pumpan orange eller inte orange_?

Klassificering använder olika algoritmer för att avgöra en datapunkts etikett eller klass på andra sätt. Låt oss arbeta med dessa köksdata och se om vi genom att undersöka en grupp ingredienser kan avgöra vilket kök de kommer från.

## [Quiz före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Den här lektionen finns tillgänglig i R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Introduktion

Klassificering är en av de grundläggande aktiviteterna för forskare inom maskininlärning och datavetare. Från grundläggande klassificering av ett binärt värde (”är det här mejlet skräppost eller inte?”)till komplex bildklassificering och segmentering med datorseende är det alltid användbart att kunna sortera data i klasser och ställa frågor om dem.

Uttryckt mer vetenskapligt skapar din klassificeringsmetod en prediktiv modell som gör det möjligt att kartlägga sambandet mellan indatavariabler och utdatavariabler.

![binär klassificering kontra multiklassklassificering](../../../../translated_images/sv/binary-multiclass.b56d0c86c81105a6.webp)

> Binära problem och multiklassproblem för klassificeringsalgoritmer att hantera. Infografik av [Jen Looper](https://twitter.com/jenlooper)

Innan vi börjar rensa data, visualisera den och förbereda den för våra ML-uppgifter ska vi lära oss lite om de olika sätt som maskininlärning kan användas för att klassificera data.

Klassificering med klassisk maskininlärning har sina rötter i [statistik](https://wikipedia.org/wiki/Statistical_classification)och använder egenskaper, såsom `smoker`, `weight`och `age` för att avgöra _sannolikheten för att utveckla sjukdom X_. Som en övervakad inlärningsteknik, liknande de regressionsövningar du gjorde tidigare, är dina data etiketterade och ML-algoritmerna använder etiketterna för att klassificera och förutsäga klasser (eller ”egenskaper”) i en datamängd och tilldela dem till en grupp eller ett utfall.

✅ Föreställ dig en datamängd om olika kök. Vilka frågor skulle en multiklassmodell kunna besvara? Och en binär modell? Tänk om du ville avgöra om ett visst kök sannolikt använder bockhornsklöver? Eller om du ville se om du, med en matkasse full av stjärnanis, kronärtskockor, blomkål och pepparrot, skulle kunna laga en typisk indisk rätt?

[![Galna mystiska matkorgar](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Klicka på bilden ovan för en video. Hela upplägget i programmet ”Chopped” går ut på en ”mystisk matkorg” där kockar ska laga en maträtt av en slumpmässig samling ingredienser. En ML-modell hade säkert varit till hjälp!

## Hej, klassificerare

Frågan vi vill ställa om den här datamängden med kök är faktiskt en **multiklassfråga**, eftersom vi har flera nationella kök att arbeta med. Vilken av dessa många klasser passar data in i, givet en samling ingredienser?

Scikit-learn erbjuder flera olika algoritmer för att klassificera data, beroende på vilken typ av problem du vill lösa. I de två följande lektionerna får du lära dig om några av dessa algoritmer.

## Övning – rensa och balansera dina data

Den första uppgiften innan vi börjar med det här projektet är att rensa dina data och undersöka hur du kan **balansera** dem. Börja med den tomma filen _notebook.ipynb_ i roten av den här mappen.

Det första du ska installera är [imblearn](https://imbalanced-learn.org/stable/). Det här är ett Scikit-learn-paket som hjälper dig att balansera data bättre (du får veta mer om den här uppgiften om en stund).

1. För att installera `imblearn`, kör `pip install`, så här:

    ```python
    pip install imblearn
    ```

1. Importera paketen du behöver för att importera och visualisera dina data. Importera också `SMOTE` från `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Nu är allt klart för att läsa in data härnäst.

1. Nästa uppgift är att importera data:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Med `read_csv()` läser du in innehållet i csv-filen _cusines.csv_ och placerar det i variabeln `df`.

1. Kontrollera datans form:

    ```python
    df.head()
    ```

   De första fem raderna ser ut så här:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Hämta information om dessa data genom att anropa `info()`:

    ```python
    df.info()
    ```

    Resultatet ser ut så här:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Övning – lär dig mer om köken

Nu börjar arbetet bli mer intressant. Låt oss undersöka hur data är fördelade per kök 

1. Rita upp data som staplar genom att anropa `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![fördelning av data per kök](../../../../translated_images/sv/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Ta reda på hur mycket data som finns för varje kök och skriv ut resultatet:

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

    resultatet ser ut så här:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Upptäck ingredienser

Nu kan du gräva djupare i data och ta reda på vilka ingredienser som är typiska för olika kök. Du bör rensa bort återkommande data som skapar förvirring mellan köken. Låt oss därför lära oss mer om det här problemet.

1. Skapa en funktion `create_ingredient()` i Python för att skapa en ingrediensdataram. Funktionen börjar med att ta bort en kolumn som inte är till hjälp och sorterar sedan ingredienserna efter antal:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Nu kan du använda den funktionen för att få en uppfattning om de tio populäraste ingredienserna i varje kök.

1. Anropa `create_ingredient()` och rita upp resultatet genom att anropa `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![thailändsk](../../../../translated_images/sv/thai.0269dbab2e78bd38.webp)

1. Gör samma sak för de japanska data:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japansk](../../../../translated_images/sv/japanese.30260486f2a05c46.webp)

1. Nu de kinesiska ingredienserna:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![kinesisk](../../../../translated_images/sv/chinese.e62cafa5309f111a.webp)

1. Rita upp de indiska ingredienserna:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indisk](../../../../translated_images/sv/indian.2c4292002af1a1f9.webp)

1. Till sist ritar du upp de koreanska ingredienserna:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![koreansk](../../../../translated_images/sv/korean.4a4f0274f3d9805a.webp)

1. Ta nu bort de vanligaste ingredienserna som skapar förvirring mellan olika kök genom att anropa `drop()`: 

   Alla älskar ris, vitlök och ingefära!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Balansera datamängden

Nu när du har rensat data använder du [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) – ”Synthetic Minority Over-sampling Technique” – för att balansera dem.

Det här är bara en demonstration: vi sparar de rensade originaldata, inte de syntetiska exemplen. I de kommande lektionerna delar du först upp data och tillämpar SMOTE endast på träningsuppsättningen. Omsampling innan uppdelningen läcker information mellan tränings- och testexemplen och kan ge uppblåsta utvärderingspoäng. Testuppsättningen ska endast innehålla originalexempel med sin naturliga klassfördelning. Använd en `imblearn` pipeline så att SMOTE körs endast inom varje träningsfold.

1. Anropa `fit_resample()`, den här strategin skapar nya exempel genom interpolation.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Genom att balansera dina data får du bättre resultat vid klassificering. Tänk dig binär klassificering. Om de flesta av dina data tillhör en klass kommer en ML-modell att förutsäga den klassen oftare, helt enkelt för att det finns mer data för den. Balansering av data hanterar skevfördelade data och hjälper till att minska obalansen. 

1. Nu kan du kontrollera antalet etiketter per ingrediens:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Resultatet ser ut så här:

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

    Data är rena och välbalanserade – och mycket aptitretande! 

1. Det sista steget är att kombinera originaletiketterna och de rensade egenskaperna och bevara de obalanserade data för kommande lektioner:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Du kan ta en sista titt på data med hjälp av `cleaned_df.head()` och `cleaned_df.info()`. Spara en kopia av dessa data till kommande lektioner:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Den här färska CSV-filen finns nu i datamappen i roten.

---

## 🚀Utmaning

Den här läroplanen innehåller flera intressanta datamängder. Gå igenom `data` mapparna och se om någon innehåller datamängder som passar för binär klassificering eller multiklassklassificering. Vilka frågor skulle du ställa om den här datamängden?

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Repetition och självstudier

Utforska SMOTE:s API. Vilka användningsområden passar det bäst för? Vilka problem löser det?

## Uppgift 

[Utforska klassificeringsmetoder](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->