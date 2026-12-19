# Køkkenklassifikatorer 1

I denne lektion bruger du det datasæt, du gemte i den forrige lektion, fyldt med rene, ubalancerede data om køkkener.

Du bruger dette datasæt med en række klassifikatorer til at _forudsige et givet lands køkken ud fra en gruppe ingredienser_. Samtidig lærer du mere om nogle af de måder, algoritmer kan anvendes til klassifikationsopgaver på.

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Forberedelse

Hvis du har gennemført [Lektion 1](../1-Introduction/README.md), skal du sørge for, at en _cleaned_cuisines.csv_ fil findes i rod `/data` mappen til disse fire lektioner.

## Øvelse – forudsig et lands køkken

1. Arbejd i denne lektions _notebook.ipynb_ mappe, og importer filen sammen med Pandas-biblioteket:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Dataene ser sådan ud:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Importer nu flere biblioteker:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Opdel X- og y-koordinaterne i to dataframes til træning. `cuisine` kan være dataframen med etiketter:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Det kommer til at se sådan ud:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Fjern den `Unnamed: 0` kolonne og `cuisine` kolonnen, og kald `drop()`. Gem resten af dataene som træningsfunktioner:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Dine funktioner ser sådan ud:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Nu er du klar til at træne din model!

## Valg af klassifikator

Nu, hvor dine data er rene og klar til træning, skal du beslutte, hvilken algoritme der skal bruges til opgaven. 

Scikit-learn grupperer klassifikation under overvåget læring, og i den kategori finder du mange måder at klassificere på. [Udvalget](https://scikit-learn.org/stable/supervised_learning.html) kan virke ganske overvældende ved første øjekast. Alle de følgende metoder omfatter klassifikationsteknikker:

- Lineære modeller
- Supportvektormaskiner
- Stokastisk gradientnedstigning
- Nærmeste naboer
- Gaussiske processer
- Beslutningstræer
- Ensemblemetoder (Voting Classifier)
- Algoritmer til multiklasse og flere output (multiklasse- og multilabelklassifikation, multiklasse-klassifikation med flere output)

> Du kan også bruge [neurale netværk til at klassificere data](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), men det ligger uden for denne lektions rammer.

### Hvilken klassifikator skal du vælge?

Så hvilken klassifikator skal du vælge? Ofte kan man teste sig frem ved at afprøve flere og se efter et godt resultat. Scikit-learn tilbyder en [sammenligning side om side](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) på et oprettet datasæt, hvor KNeighbors, SVC på to måder, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB og QuadraticDiscrinationAnalysis sammenlignes, og resultaterne vises visuelt: 

![sammenligning af klassifikatorer](../../../../translated_images/da/comparison.edfab56193a85e7f.webp)
> Diagrammer genereret ud fra Scikit-learns dokumentation

> AutoML løser dette problem elegant ved at køre disse sammenligninger i skyen, så du kan vælge den bedste algoritme til dine data. Prøv det [her](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### En bedre tilgang

En bedre metode end at gætte vildt er dog at følge idéerne i dette downloadbare [ML-snydeark](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Her kan vi se, at vi har nogle valgmuligheder til vores multiklasseproblem:

![snydeark til multiklasseproblemer](../../../../translated_images/da/cheatsheet.07a475ea444d2223.webp)
> Et afsnit af Microsofts algoritmesnydeark med detaljer om muligheder for multiklasseklassifikation

✅ Download dette snydeark, print det ud, og hæng det op på væggen!

### Overvejelser

Lad os se, om vi kan ræsonnere os frem til forskellige tilgange ud fra de begrænsninger, vi har:

- **Neurale netværk er for tunge**. Med vores rene, men begrænsede datasæt og det faktum, at vi kører træningen lokalt via notebooks, er neurale netværk for tunge til denne opgave.
- **En klassifikator med to klasser kræver en multiklassestrategi**. Vi kan bruge en-mod-rest til at træne en binær klassifikator for hvert køkken over for alle de andre.
- **Beslutningstræ eller logistisk regression kan fungere**. Et beslutningstræ kan fungere, ligesom logistisk regression til multiklasse-data. 
- **Multiklasse-boostede beslutningstræer løser et andet problem**. Det boostede multiklasse-beslutningstræ egner sig bedst til ikke-parametriske opgaver, f.eks. opgaver, der er beregnet til at opbygge rangordninger, så det er ikke nyttigt for os.

### Brug af Scikit-learn 

Vi bruger Scikit-learn til at analysere vores data. Der er dog mange måder at bruge logistisk regression på i Scikit-learn. Se på de [parametre, der skal angives](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Vi skal vælge en multiklassestrategi og en `solver` når vi beder Scikit-learn om at udføre logistisk regression. Løseren bestemmer, hvilken algoritme der bruges til at tilpasse modellen. Parameteren `multi_class` blev udfaset i Scikit-learn 1.5 og er siden blevet fjernet, så vi bruger `OneVsRestClassifier` til eksplicit at vælge strategien en-mod-rest.

Ifølge dokumentationen gør træningsalgoritmen i multiklassetilfældet følgende:

- **Bruger en-mod-rest- (OvR) metoden** når `LogisticRegression` pakkes ind i [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Dette træner én binær klassifikator pr. klasse og gør det muligt for os at bruge `liblinear` løseren, som kun understøtter binær klassifikation.
- **Bruger det multinomiale krydsentropitab** når `LogisticRegression` bruges direkte med en løser, der understøtter multiklasseklassifikation, f.eks. `lbfgs`, `sag`, `saga`, eller `newton-cg`.

> 🎓 'Metoden' her kan enten være 'ovr' (en-mod-rest) eller 'multinomial'. Da logistisk regression egentlig er udviklet til at understøtte binær klassifikation, gør disse metoder det muligt for den at håndtere multiklasseklassifikation bedre. [kilde](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 'Løseren' defineres som "den algoritme, der skal bruges i optimeringsproblemet". [kilde](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn tilbyder denne tabel, der forklarer, hvordan løsere håndterer forskellige udfordringer, som forskellige slags datastrukturer giver:

![løsere](../../../../translated_images/da/solvers.5fc648618529e627.webp)

## Øvelse – opdel dataene

Vi kan fokusere på logistisk regression i vores første træningsforsøg, eftersom du for nylig lærte om det i en tidligere lektion.
Opdel dine data i trænings- og testgrupper ved at kalde `train_test_split()`, og bevar klassefordelingen med `stratify`. Anvend derefter kun SMOTE på træningsdataene:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Foretag aldrig oversampling af testsættet: Det bør kun indeholde originale opskrifter med deres naturlige klassefordeling. Hvis du anvender SMOTE før opdelingen, lækker information mellem trænings- og testsættene, hvilket kan give kunstigt høje evalueringsresultater.

## Øvelse – anvend logistisk regression

Da du arbejder med et multiklasseproblem, skal du vælge, hvilken _metode_ du vil bruge, og hvilken _løser_ du vil angive. Pak LogisticRegression ind i OneVsRestClassifier, og brug **liblinear** løseren til træningen.

1. Opret en logistisk regression med en-mod-rest, og angiv løseren til `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Prøv en anden løser, f.eks. `lbfgs`, som ofte er standardindstillingen

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Du kan se modellen i aktion ved at teste én række data (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Resultatet udskrives:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Prøv et andet rækkenummer, og tjek resultaterne

1. Hvis du vil gå mere i dybden, kan du tjekke nøjagtigheden af denne forudsigelse:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Resultatet udskrives – koreansk køkken er modellens bedste bud med en høj sandsynlighed:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Få flere detaljer ved at udskrive en klassifikationsrapport, som du gjorde i lektionerne om regression:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | præcision | recall | f1-score | support |
    | ------------ | --------- | ------ | -------- | ------- |
    | kinesisk      | 0.72      | 0.71   | 0.72     | 133     |
    | indisk       | 0.92      | 0.95   | 0.94     | 179     |
    | japansk     | 0.62      | 0.68   | 0.65     | 96      |
    | koreansk       | 0.85      | 0.77   | 0.81     | 240     |
    | thailandsk         | 0.70      | 0.77   | 0.73     | 87      |
    | nøjagtighed     |           |        | 0.79     | 735     |
    | makrogennemsnit    | 0.76      | 0.78   | 0.77     | 735     |
    | vægtet gennemsnit | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Udfordring

I denne lektion brugte du dine rensede data til at bygge en maskinlæringsmodel, der kan forudsige et nationalt køkken ud fra en række ingredienser. Brug lidt tid på at læse om de mange muligheder, Scikit-learn tilbyder til klassificering af data. Dyk dybere ned i begrebet 'solver' for at forstå, hvad der foregår bag kulisserne.

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Gennemgang og selvstudium

Dyk lidt mere ned i matematikken bag logistisk regression i [denne lektion](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Opgave 

[Undersøg solvers](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->