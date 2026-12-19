# Köksklassificerare 1

I den här lektionen använder du den datauppsättning som du sparade i förra lektionen. Den innehåller rena, obalanserade data om olika kök.

Du använder den här datauppsättningen med flera olika klassificerare för att _förutsäga ett lands kök utifrån en grupp ingredienser_. Samtidigt får du lära dig mer om några av sätten som algoritmer kan användas för klassificeringsuppgifter.

## [Quiz före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Förberedelser

Om du har slutfört [Lektion 1](../1-Introduction/README.md), se till att en _rensad_cuisines.csv_ fil finns i rot `/data` mappen för de här fyra lektionerna.

## Övning – förutsäg ett lands kök

1. Arbeta i den här lektionens _notebook.ipynb_ mapp och importera den filen tillsammans med Pandas-biblioteket:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Data ser ut så här:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Importera nu flera bibliotek:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Dela upp X- och y-koordinaterna i två dataframes för träning. `cuisine` kan vara dataframe med etiketter:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Det kommer att se ut så här:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Ta bort den `Unnamed: 0` kolumnen och `cuisine` kolumnen, och kalla `drop()`. Spara resten av data som träningsbara egenskaper:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Dina egenskaper ser ut så här:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Nu är du redo att träna modellen!

## Välja klassificerare

Nu när dina data är rena och redo för träning måste du bestämma vilken algoritm du ska använda för uppgiften. 

Scikit-learn grupperar klassificering under övervakad inlärning, och i den kategorin finns det många sätt att klassificera. [Utbudet](https://scikit-learn.org/stable/supervised_learning.html) är ganska överväldigande vid första anblicken. Alla följande metoder omfattar klassificeringstekniker:

- Linjära modeller
- Supportvektormaskiner
- Stokastisk gradientnedstigning
- Närmaste grannar
- Gaussiska processer
- Beslutsträd
- Ensemblemetoder (röstningsklassificerare)
- Algoritmer för flervärdesklassificering och flermutdata (flervärdesklassificering och fleretikettklassificering, klassificering med flera utdata)

> Du kan också använda [neurala nätverk för att klassificera data](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), men det ligger utanför den här lektionens omfattning.

### Vilken klassificerare ska du välja?

Så vilken klassificerare ska du välja? Ofta kan du testa genom att köra flera och leta efter ett bra resultat. Scikit-learn erbjuder en [jämförelse sida vid sida](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) på en skapad datauppsättning, där KNeighbors, SVC på två sätt, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB och QuadraticDiscrinationAnalysis jämförs och resultaten visualiseras: 

![jämförelse av klassificerare](../../../../translated_images/sv/comparison.edfab56193a85e7f.webp)
> Diagram skapade utifrån Scikit-learns dokumentation

> AutoML löser det här problemet på ett smidigt sätt genom att köra jämförelserna i molnet, så att du kan välja den bästa algoritmen för dina data. Prova det [här](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Ett bättre tillvägagångssätt

Ett bättre sätt än att gissa hej vilt är dock att följa idéerna i det här nedladdningsbara [fuskkortet för maskininlärning](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Här ser vi att vi har några alternativ för vårt flervärdesproblem:

![fuskkort för flervärdesproblem](../../../../translated_images/sv/cheatsheet.07a475ea444d2223.webp)
> Ett avsnitt ur Microsofts algoritmfuskkort med alternativ för flervärdesklassificering

✅ Ladda ner det här fuskkortet, skriv ut det och häng upp det på väggen!

### Resonemang

Låt oss se om vi kan resonera oss fram till olika tillvägagångssätt utifrån de begränsningar vi har:

- **Neurala nätverk är för resurskrävande**. Med tanke på att våra data är rena men begränsade, och att vi tränar lokalt i notebooks, är neurala nätverk för resurskrävande för den här uppgiften.
- **En klassificerare med två klasser behöver en strategi för flera klasser**. Vi kan använda one-vs-rest för att träna en binär klassificerare för varje kök mot alla de andra.
- **Beslutsträd eller logistisk regression skulle kunna fungera**. Ett beslutsträd skulle kunna fungera, liksom logistisk regression för data med flera klasser. 
- **Förstärkta beslutsträd för flera klasser löser ett annat problem**. Förstärkta beslutsträd för flera klasser passar bäst för icke-parametriska uppgifter, till exempel uppgifter som är utformade för att skapa rangordningar, så de är inte användbara för oss.

### Använda Scikit-learn 

Vi använder Scikit-learn för att analysera våra data. Det finns dock många sätt att använda logistisk regression i Scikit-learn. Ta en titt på [parametrarna som ska anges](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Vi behöver välja en strategi för flera klasser och en `solver` när vi ber Scikit-learn att utföra logistisk regression. Lösaren avgör vilken algoritm som används för att anpassa modellen. Parametern `multi_class` var föråldrad i Scikit-learn 1.5 och har sedan dess tagits bort, så vi använder `OneVsRestClassifier` för att uttryckligen välja strategin one-vs-rest.

Enligt dokumentationen använder träningsalgoritmen i fallet med flera klasser:

- **one-vs-rest- (OvR) schemat** när `LogisticRegression` omges av [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Detta tränar en binär klassificerare per klass och gör att vi kan använda `liblinear` lösaren, som bara stöder binär klassificering.
- **förlustfunktionen multinomial cross-entropy** när `LogisticRegression` används direkt med en lösare som stöder klassificering med flera klasser, till exempel `lbfgs`, `sag`, `saga`, eller `newton-cg`.

> 🎓 ”Schemat” här kan antingen vara ”ovr” (one-vs-rest) eller ”multinomial”. Eftersom logistisk regression egentligen är utformad för att hantera binär klassificering gör de här schemana att den bättre kan hantera klassificeringsuppgifter med flera klasser. [källa](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 ”Lösaren” definieras som ”algoritmen som ska användas i optimeringsproblemet”. [källa](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn erbjuder den här tabellen som förklaring av hur lösare hanterar olika utmaningar som uppstår med olika typer av datastrukturer:

![lösare](../../../../translated_images/sv/solvers.5fc648618529e627.webp)

## Övning – dela upp data

Vi kan fokusera på logistisk regression i vårt första träningstest, eftersom du nyligen lärde dig om den i en tidigare lektion.
Dela upp dina data i tränings- och testgrupper genom att anropa `train_test_split()`, samtidigt som klassernas proportioner bevaras med `stratify`. Tillämpa sedan SMOTE endast på träningsdata:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Sampla aldrig om testmängden: den ska endast innehålla ursprungliga recept med sin naturliga klassfördelning. Om du tillämpar SMOTE innan du delar upp data läcker information mellan tränings- och testmängderna, vilket kan blåsa upp utvärderingsresultaten.

## Övning – tillämpa logistisk regression

Eftersom du använder fallet med flera klasser behöver du välja vilken _strategi_ du ska använda och vilken _lösare_ du ska ställa in. Omslut LogisticRegression med OneVsRestClassifier och använd lösaren **liblinear** för träningen.

1. Skapa en logistisk regression med one-vs-rest och ställ in lösaren på `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Prova en annan lösare, till exempel `lbfgs`, som ofta är inställd som standard

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Du kan se modellen i praktiken genom att testa en datarad (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Resultatet skrivs ut:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Prova ett annat radnummer och kontrollera resultaten

1. Om du vill gå djupare kan du kontrollera hur träffsäker den här förutsägelsen är:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Resultatet skrivs ut – koreansk mat är modellens bästa gissning, med hög sannolikhet:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Få mer information genom att skriva ut en klassificeringsrapport, som du gjorde i regressionslektionerna:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | precision | återkallning | F1-poäng | stöd |
    | ------------ | --------- | ------ | -------- | ------- |
    | kinesisk      | 0.72      | 0.71   | 0.72     | 133     |
    | indisk       | 0.92      | 0.95   | 0.94     | 179     |
    | japansk     | 0.62      | 0.68   | 0.65     | 96      |
    | koreansk       | 0.85      | 0.77   | 0.81     | 240     |
    | thailändsk         | 0.70      | 0.77   | 0.73     | 87      |
    | träffsäkerhet     |           |        | 0.79     | 735     |
    | makro-genomsnitt    | 0.76      | 0.78   | 0.77     | 735     |
    | viktat genomsnitt | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Utmaning

I den här lektionen använde du dina rensade data för att skapa en maskininlärningsmodell som kan förutsäga ett lands kök utifrån en uppsättning ingredienser. Ta dig tid att läsa om de många alternativ som Scikit-learn erbjuder för att klassificera data. Gå djupare in på begreppet ”solver” för att förstå vad som händer bakom kulisserna.

## [Quiz efter föreläsningen](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Repetition och självstudier

Fördjupa dig lite mer i matematiken bakom logistisk regression i [den här lektionen](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Uppgift 

[Studera solver-alternativen](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->