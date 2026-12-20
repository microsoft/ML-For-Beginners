# Klassifikatorer for matkulturer 1

I denne leksjonen skal du bruke datasettet du lagret fra forrige leksjon, som inneholder rene, ubalanserte data om matkulturer.

Du skal bruke dette datasettet med en rekke klassifikatorer til å _forutsi en gitt nasjonal matkultur basert på en gruppe ingredienser_. Mens du gjør dette, lærer du mer om noen av måtene algoritmer kan brukes på til klassifikasjonsoppgaver.

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Forberedelser

Forutsatt at du har fullført [Leksjon 1](../1-Introduction/README.md), må du kontrollere at det finnes en _renset_cuisines.csv_ fil i rot `/data` mappen for disse fire leksjonene.

## Øvelse – forutsi en nasjonal matkultur

1. I denne leksjonens _notebook.ipynb_ mappe importerer du filen sammen med Pandas-biblioteket:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Dataene ser slik ut:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Importer nå flere biblioteker:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Del X- og y-koordinatene inn i to datarammer for trening. `cuisine` kan være dataframen med etiketter:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Resultatet ser slik ut:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Fjern `Unnamed: 0` kolonnen og `cuisine` kolonnen, og kall resultatet `drop()`. Lagre resten av dataene som treningsfunksjoner:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Funksjonene dine ser slik ut:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Nå er du klar til å trene modellen!

## Velge klassifikator

Nå som dataene dine er rene og klare for trening, må du bestemme hvilken algoritme du skal bruke. 

Scikit-learn grupperer klassifikasjon under veiledet læring, og i denne kategorien finner du mange måter å klassifisere på. [Utvalget](https://scikit-learn.org/stable/supervised_learning.html) kan virke ganske overveldende ved første øyekast. Alle de følgende metodene omfatter klassifikasjonsteknikker:

- Lineære modeller
- Støttevektormaskiner
- Stokastisk gradientnedstigning
- Nærmeste naboer
- Gaussiske prosesser
- Beslutningstrær
- Ensemblemetoder (stemmebasert klassifikator)
- Flerklasse- og flertutdataalgoritmer (flerklasse- og fleretikettklassifikasjon, flerklsse-flerutdataklassifikasjon)

> Du kan også bruke [nevrale nettverk til å klassifisere data](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), men det ligger utenfor omfanget av denne leksjonen.

### Hvilken klassifikator bør du velge?

Så hvilken klassifikator bør du velge? Ofte er det en god måte å teste på å prøve flere og se etter et godt resultat. Scikit-learn tilbyr en [sammenligning side om side](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) på et opprettet datasett, der KNeighbors, SVC på to måter, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB og QuadraticDiscrinationAnalysis sammenlignes, og resultatene vises visualisert: 

![sammenligning av klassifikatorer](../../../../translated_images/no/comparison.edfab56193a85e7f.webp)
> Diagrammer generert fra Scikit-learns dokumentasjon

> AutoML løser dette problemet på en enkel måte ved å kjøre disse sammenligningene i skyen, slik at du kan velge den beste algoritmen for dataene dine. Prøv det [her](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### En bedre tilnærming

En bedre metode enn å gjette i blinde er imidlertid å følge ideene i dette nedlastbare [juksearket for maskinlæring](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Her ser vi at vi har noen alternativer for flerkasseproblemet vårt:

![jukseark for flerkasseproblemer](../../../../translated_images/no/cheatsheet.07a475ea444d2223.webp)
> En del av Microsofts algoritmejukseark som beskriver alternativer for flerkasseklassifikasjon

✅ Last ned dette juksearket, skriv det ut og heng det på veggen!

### Resonnement

La oss se om vi kan resonnere oss fram til ulike tilnærminger ut fra begrensningene vi har:

- **Nevrale nettverk er for tunge**. Med det rene, men begrensede datasettet vårt, og siden vi kjører treningen lokalt via notatbøker, blir nevrale nettverk for tunge for denne oppgaven.
- **En tokklassers klassifikator trenger en strategi for flere klasser**. Vi kan bruke én-mot-rest for å trene en binær klassifikator for hver matkultur mot alle de andre.
- **Beslutningstre eller logistisk regresjon kan fungere**. Et beslutningstre kan fungere, eller logistisk regresjon for flerkassedata. 
- **Forsterkede beslutningstrær for flere klasser løser et annet problem**. Forsterkede beslutningstrær for flere klasser egner seg best for ikke-parametriske oppgaver, for eksempel oppgaver som er utformet for å lage rangeringer, så de er ikke nyttige for oss.

### Bruke Scikit-learn 

Vi skal bruke Scikit-learn til å analysere dataene våre. Det finnes imidlertid mange måter å bruke logistisk regresjon på i Scikit-learn. Ta en titt på [parametrene som skal sendes inn](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Vi må velge en strategi for flere klasser og en `solver` når vi ber Scikit-learn utføre logistisk regresjon. Løseren avgjør hvilken algoritme som brukes til å tilpasse modellen. Parameteren `multi_class` ble avskrevet i Scikit-learn 1.5 og er siden fjernet, så vi bruker `OneVsRestClassifier` for å velge strategien én-mot-rest eksplisitt.

Ifølge dokumentasjonen bruker treningsalgoritmen i flerkassetilfellet:

- **én-mot-rest- (OvR) -skjemaet** når `LogisticRegression` pakkes inn i [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Dette trener én binær klassifikator per klasse og lar oss bruke `liblinear` -løseren, som bare støtter binær klassifikasjon.
- **tapsfunksjonen multinomisk kryssentropi** når `LogisticRegression` brukes direkte med en løser som støtter klassifikasjon med flere klasser, for eksempel `lbfgs`, `sag`, `saga`eller `newton-cg`.

> 🎓 «Skjemaet» kan her enten være «ovr» (én-mot-rest) eller «multinomial». Siden logistisk regresjon egentlig er utformet for å støtte binær klassifikasjon, gjør disse skjemaene at den kan håndtere klassifikasjonsoppgaver med flere klasser bedre. [kilde](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 «Løseren» defineres som «algoritmen som skal brukes i optimaliseringsproblemet». [kilde](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn tilbyr denne tabellen for å forklare hvordan løserne håndterer ulike utfordringer som oppstår med forskjellige typer datastrukturer:

![løsere](../../../../translated_images/no/solvers.5fc648618529e627.webp)

## Øvelse – del opp dataene

Vi kan fokusere på logistisk regresjon i det første treningsforsøket vårt, siden du nylig lærte om dette i en tidligere leksjon.
Del dataene inn i trenings- og testgrupper ved å kalle `train_test_split()`, og bevar klassefordelingen med `stratify`. Bruk deretter SMOTE bare på treningsdataene:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Du må aldri balansere testsettet på nytt: Det skal bare inneholde originale oppskrifter med sin naturlige klassefordeling. Bruk av SMOTE før oppdelingen fører til informasjonslekkasje mellom trenings- og testsettene og kan blåse opp evalueringsresultatene.

## Øvelse – bruk logistisk regresjon

Siden du bruker flerkassetilfellet, må du velge hvilket _skjema_ du skal bruke, og hvilken _løser_ du skal angi. Pakk LogisticRegression inn i OneVsRestClassifier, og bruk **liblinear** -løseren til å trene.

1. Opprett en én-mot-rest-logistisk regresjon med løseren satt til `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Prøv en annen løser, for eksempel `lbfgs`, som ofte er standardinnstillingen

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Du kan se denne modellen i praksis ved å teste én rad med data (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Resultatet skrives ut:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Prøv et annet radnummer og sjekk resultatene

1. Hvis du vil gå dypere, kan du sjekke nøyaktigheten til denne prediksjonen:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Resultatet skrives ut – koreansk mat er modellens beste gjetning, med god sannsynlighet:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Få flere detaljer ved å skrive ut en klassifiseringsrapport, slik du gjorde i regresjonsleksjonene:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | presisjon | gjenkalling | F1-skår | støtte |
    | ------------ | --------- | ------ | -------- | ------- |
    | kinesisk      | 0.72      | 0.71   | 0.72     | 133     |
    | indisk       | 0.92      | 0.95   | 0.94     | 179     |
    | japansk     | 0.62      | 0.68   | 0.65     | 96      |
    | koreansk       | 0.85      | 0.77   | 0.81     | 240     |
    | thai         | 0.70      | 0.77   | 0.73     | 87      |
    | nøyaktighet     |           |        | 0.79     | 735     |
    | makrogjennomsnitt    | 0.76      | 0.78   | 0.77     | 735     |
    | vektet gjennomsnitt | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Utfordring

I denne leksjonen brukte du de rensede dataene dine til å bygge en maskinlæringsmodell som kan forutsi et lands matkultur basert på en rekke ingredienser. Bruk litt tid på å lese om de mange alternativene Scikit-learn tilbyr for å klassifisere data. Gå dypere inn i konseptet «solver» for å forstå hva som skjer bak kulissene.

## [Quiz etter forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Repetisjon og selvstudium

Gå litt dypere inn i matematikken bak logistisk regresjon i [denne leksjonen](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Oppgave 

[Studer løserne](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->