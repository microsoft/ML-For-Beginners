# Introduksjon til klassifisering

I disse fire leksjonene skal du utforske et grunnleggende fokusområde innen klassisk maskinlæring – _klassifisering_. Vi går gjennom hvordan du kan bruke ulike klassifiseringsalgoritmer på et datasett med alle de fantastiske kjøkkenene i Asia og India. Håper du er sulten!

![bare en klype!](../../../../translated_images/no/pinch.1b035ec9ba7e0d40.webp)

> Feir de panasiatiske kjøkkenene i disse leksjonene! Bilde av [Jen Looper](https://twitter.com/jenlooper)

Klassifisering er en form for [veiledet læring](https://wikipedia.org/wiki/Supervised_learning) som har mye til felles med regresjonsteknikker. Hvis maskinlæring handler om å forutsi verdier eller navn for ting ved hjelp av datasett, deles klassifisering som regel inn i to grupper: _binær klassifisering_ og _multiklasseklassifisering_.

[![Introduksjon til klassifisering](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Klikk på bildet ovenfor for å se en video: John Guttag fra MIT introduserer klassifisering

Husk:

- **Lineær regresjon** hjalp deg med å forutsi forhold mellom variabler og lage nøyaktige forutsigelser om hvor et nytt datapunkt ville havne i forhold til denne linjen. Du kunne for eksempel forutsi _hva prisen på et gresskar ville være i september sammenlignet med desember_, for eksempel.
- **Logistisk regresjon** hjalp deg med å finne «binære kategorier»: Ved denne prisen, _er dette gresskaret oransje eller ikke-oransje_?

Klassifisering bruker ulike algoritmer for å finne andre måter å fastslå etiketten eller klassen til et datapunkt på. La oss jobbe med disse matlagingsdataene for å se om vi, ved å observere en gruppe ingredienser, kan finne ut hvilket kjøkken de stammer fra.

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Denne leksjonen er tilgjengelig i R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Introduksjon

Klassifisering er en av de grunnleggende aktivitetene til forskere innen maskinlæring og dataforskere. Fra enkel klassifisering av en binær verdi («Er denne e-posten søppelpost eller ikke?»), til kompleks bildeklassifisering og segmentering ved hjelp av datasyn, er det alltid nyttig å kunne sortere data i klasser og stille spørsmål om dem.

For å beskrive prosessen på en mer vitenskapelig måte: Klassifiseringsmetoden din lager en prediktiv modell som gjør det mulig å kartlegge forholdet mellom inndata- og utdata-variabler.

![binær kontra multiklasseklassifisering](../../../../translated_images/no/binary-multiclass.b56d0c86c81105a6.webp)

> Binære problemer og multiklasseproblemer som klassifiseringsalgoritmer skal håndtere. Infografikk av [Jen Looper](https://twitter.com/jenlooper)

Før vi begynner å rense dataene, visualisere dem og klargjøre dem for ML-oppgavene våre, skal vi lære litt om de ulike måtene maskinlæring kan brukes til å klassifisere data på.

Avledet fra [statistikk](https://wikipedia.org/wiki/Statistical_classification), bruker klassisk maskinlæring ved klassifisering funksjoner, for eksempel `smoker`, `weight`, og `age` for å fastslå _sannsynligheten for å utvikle X-sykdom_. Som med regresjonsoppgavene du utførte tidligere, er dataene dine merket i denne typen veiledet læring, og ML-algoritmene bruker disse merkene til å klassifisere og forutsi klasser (eller «funksjoner») i et datasett og tilordne dem til en gruppe eller et utfall.

✅ Ta deg et øyeblikk til å forestille deg et datasett om matretter fra ulike kjøkken. Hva kunne en multiklassemodell svare på? Hva kunne en binær modell svare på? Hva om du ville finne ut om et bestemt kjøkken sannsynligvis bruker bukkehornkløver? Hva om du ville se om du, med en handlepose full av stjerneanis, artisjokker, blomkål og pepperrot, kunne lage en typisk indisk rett?

[![Sprø, mystiske kurver](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Klikk på bildet ovenfor for å se en video. Hele premisset for programmet «Chopped» er den «mystiske kurven», der kokker må lage en rett av et tilfeldig utvalg ingredienser. En ML-modell ville sikkert ha vært til hjelp!

## Hei, «klassifikator»

Spørsmålet vi vil stille om dette datasettet med matretter fra ulike kjøkken, er faktisk et **multiklassespørsmål**, siden vi har flere mulige nasjonale kjøkken å jobbe med. Hvilken av disse mange klassene passer dataene i, gitt et utvalg ingredienser?

Scikit-learn tilbyr flere ulike algoritmer for å klassifisere data, avhengig av hvilken type problem du vil løse. I de neste to leksjonene lærer du om flere av disse algoritmene.

## Øvelse – rens og balanser dataene

Den første oppgaven før du starter på dette prosjektet, er å rense dataene og undersøke hvordan du kan **balansere** dem. Begynn med den tomme filen _notebook.ipynb_ i rotmappen til denne mappen.

Det første du må installere, er [imblearn](https://imbalanced-learn.org/stable/). Dette er en Scikit-learn-pakke som lar deg balansere dataene bedre (du lærer mer om denne oppgaven om litt).

1. For å installere `imblearn`, kjør `pip install`, slik:

    ```python
    pip install imblearn
    ```

1. Importer pakkene du trenger for å importere og visualisere dataene. Importer også `SMOTE` fra `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Nå er du klar til å lese inn dataene som neste steg.

1. Neste oppgave er å importere dataene:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Ved å bruke `read_csv()` leser du innholdet i csv-filen _cusines.csv_ og legger det i variabelen `df`.

1. Kontroller formen på dataene:

    ```python
    df.head()
    ```

   De fem første radene ser slik ut:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Hent informasjon om disse dataene ved å kalle `info()`:

    ```python
    df.info()
    ```

    Resultatet ser slik ut:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Øvelse – lær om matretter fra ulike kjøkken

Nå begynner arbeidet å bli mer interessant. La oss undersøke fordelingen av data per kjøkken 

1. Tegn dataene som stolper ved å kalle `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![fordeling av data etter kjøkken](../../../../translated_images/no/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Finn ut hvor mye data som er tilgjengelig for hvert kjøkken, og skriv dem ut:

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

    resultatet ser slik ut:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Utforsk ingrediensene

Nå kan du gå dypere inn i dataene og lære hvilke ingredienser som er typiske for hvert kjøkken. Du bør fjerne gjentakende data som skaper forvirring mellom kjøkkenene, så la oss lære litt om dette problemet.

1. Opprett en funksjon `create_ingredient()` i Python for å lage en ingrediensdataframe. Denne funksjonen begynner med å fjerne en lite nyttig kolonne og sorterer ingrediensene etter antall forekomster:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Nå kan du bruke funksjonen til å få en oversikt over de ti mest populære ingrediensene for hvert kjøkken.

1. Kall `create_ingredient()` og tegn grafen ved å kalle `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![thai](../../../../translated_images/no/thai.0269dbab2e78bd38.webp)

1. Gjør det samme for de japanske dataene:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japansk](../../../../translated_images/no/japanese.30260486f2a05c46.webp)

1. Gå nå videre til de kinesiske ingrediensene:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![kinesisk](../../../../translated_images/no/chinese.e62cafa5309f111a.webp)

1. Tegn en graf over de indiske ingrediensene:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indisk](../../../../translated_images/no/indian.2c4292002af1a1f9.webp)

1. Til slutt tegner du en graf over de koreanske ingrediensene:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![koreansk](../../../../translated_images/no/korean.4a4f0274f3d9805a.webp)

1. Fjern nå de vanligste ingrediensene som skaper forvirring mellom ulike kjøkken, ved å kalle `drop()`: 

   Alle liker ris, hvitløk og ingefær!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Balanser datasettet

Nå som du har renset dataene, bruker du [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) – «Synthetic Minority Over-sampling Technique» – for å balansere dem.

Dette er bare en demonstrasjon: Vi lagrer de rensede, opprinnelige dataene, ikke disse syntetiske prøvene. I de neste leksjonene deler du først dataene og bruker SMOTE bare på treningssettet. Resampling før deling lekker informasjon mellom trenings- og testprøvene og kan blåse opp evalueringsresultatene. Testsettet bør bare inneholde opprinnelige prøver med sin naturlige klassefordeling. For kryssvalidering bruker du en `imblearn` pipeline, slik at SMOTE bare kjøres innenfor hver treningsfold.

1. Kall `fit_resample()`, denne strategien genererer nye prøver ved interpolering.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Ved å balansere dataene får du bedre resultater når du klassifiserer dem. Tenk på binær klassifisering. Hvis de fleste dataene tilhører én klasse, kommer en ML-modell til å forutsi denne klassen oftere, rett og slett fordi det finnes mer data for den. Balansering av dataene korrigerer skjevfordelingen og bidrar til å fjerne denne ubalansen. 

1. Nå kan du kontrollere antallet etiketter per ingrediens:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Resultatet ser slik ut:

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

    Dataene er fine og rene, balanserte og svært smakfulle! 

1. Det siste steget er å kombinere de opprinnelige etikettene og de rensede funksjonene, samtidig som de ubalanserte dataene bevares for senere leksjoner:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Du kan ta en siste titt på dataene ved hjelp av `cleaned_df.head()` og `cleaned_df.info()`. Lagre en kopi av disse dataene til bruk i senere leksjoner:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Denne nye CSV-filen finner du nå i rotmappen for data.

---

## 🚀Utfordring

Denne læreplanen inneholder flere interessante datasett. Gå gjennom `data` mappene og se om noen inneholder datasett som egner seg for binær klassifisering eller multiklasseklassifisering. Hvilke spørsmål ville du stilt om dette datasettet?

## [Quiz etter leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Repetisjon og selvstudium

Utforsk SMOTEs API. Hvilke bruksområder egner det seg best for? Hvilke problemer løser det?

## Oppgave 

[Utforsk klassifiseringsmetoder](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->