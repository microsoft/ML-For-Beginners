# Classificatoren voor keukens 1

In deze les gebruik je de dataset die je in de vorige les hebt opgeslagen, vol schone, ongebalanceerde gegevens over keukens.

Je gebruikt deze dataset met verschillende classificatoren om _een bepaalde nationale keuken te voorspellen op basis van een groep ingrediënten_. Daarbij leer je meer over enkele manieren waarop algoritmen kunnen worden ingezet voor classificatietaken.

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Voorbereiding

Als je [Les 1](../1-Introduction/README.md)hebt afgerond, zorg er dan voor dat er een _opgeschoond_cuisines.csv_ bestand bestaat in de hoofdmap `/data` voor deze vier lessen.

## Oefening - een nationale keuken voorspellen

1. Werk in de map _notebook.ipynb_ van deze les en importeer dat bestand samen met de Pandas-bibliotheek:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    De gegevens zien er als volgt uit:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Importeer nu nog enkele bibliotheken:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Verdeel de X- en y-coördinaten over twee dataframes voor de training. `cuisine` kan het labels-dataframe zijn:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Het ziet er als volgt uit:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Verwijder die `Unnamed: 0` kolom en de `cuisine` kolom en noem `drop()`. Sla de rest van de gegevens op als trainbare kenmerken:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Je kenmerken zien er als volgt uit:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Nu ben je klaar om je model te trainen!

## Je classificator kiezen

Nu je gegevens schoon zijn en klaar voor de training, moet je beslissen welk algoritme je hiervoor gebruikt. 

Scikit-learn groepeert classificatie onder Supervised Learning. In die categorie vind je veel manieren om te classificeren. [De verscheidenheid](https://scikit-learn.org/stable/supervised_learning.html) kan op het eerste gezicht nogal overweldigend zijn. De volgende methoden bevatten allemaal classificatietechnieken:

- Lineaire modellen
- Support Vector Machines
- Stochastic Gradient Descent
- Naaste buren
- Gaussiaanse processen
- Beslisbomen
- Ensemble-methoden (Voting Classifier)
- Multiclass- en multioutput-algoritmen (multiclass- en multilabelclassificatie, multiclass-multioutputclassificatie)

> Je kunt ook [neurale netwerken gebruiken om gegevens te classificeren](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), maar dat valt buiten het bereik van deze les.

### Welke classificator kies je?

Welke classificator moet je dus kiezen? Vaak kun je dit testen door er verschillende uit te proberen en naar een goed resultaat te zoeken. Scikit-learn biedt een [vergelijking naast elkaar](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) op basis van een gemaakte dataset, waarbij KNeighbors, SVC op twee manieren, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB en QuadraticDiscrinationAnalysis worden vergeleken en de resultaten worden gevisualiseerd: 

![vergelijking van classificatoren](../../../../translated_images/nl/comparison.edfab56193a85e7f.webp)
> Grafieken gegenereerd op basis van de documentatie van Scikit-learn

> AutoML lost dit probleem handig op door deze vergelijkingen in de cloud uit te voeren, zodat je het beste algoritme voor je gegevens kunt kiezen. Probeer het [hier](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Een betere aanpak

Een betere manier dan lukraak raden is echter om de ideeën op dit downloadbare [spiekbriefje voor ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)te volgen. Hier zien we dat we voor ons multiclass-probleem een aantal opties hebben:

![spiekbriefje voor multiclass-problemen](../../../../translated_images/nl/cheatsheet.07a475ea444d2223.webp)
> Een gedeelte uit het Algorithm Cheat Sheet van Microsoft, met opties voor multiclassclassificatie

✅ Download dit spiekbriefje, print het uit en hang het aan de muur!

### Redeneren

Laten we eens kijken of we met de beperkingen die we hebben verschillende aanpakken kunnen beredeneren:

- **Neurale netwerken zijn te zwaar**. Gezien onze schone maar kleine dataset en het feit dat we de training lokaal via notebooks uitvoeren, zijn neurale netwerken te zwaar voor deze taak.
- **Een tweeklassenclassificator heeft een multiclass-strategie nodig**. We kunnen one-vs-rest gebruiken om voor elke keuken een binaire classificator te trainen die deze afzet tegen alle andere.
- **Een beslisboom of logistische regressie kan werken**. Een beslisboom kan werken, net als logistische regressie voor multiclass-gegevens. 
- **Multiclass boosted decision trees lossen een ander probleem op**. De multiclass boosted decision tree is vooral geschikt voor niet-parametrische taken, bijvoorbeeld taken die zijn ontworpen om rangschikkingen op te stellen, en is daarom niet bruikbaar voor ons.

### Scikit-learn gebruiken 

We gebruiken Scikit-learn om onze gegevens te analyseren. Er zijn echter veel manieren om logistische regressie in Scikit-learn te gebruiken. Bekijk de [parameters die je moet meegeven](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

We moeten een multiclass-strategie en een `solver` kiezen wanneer we Scikit-learn vragen logistische regressie uit te voeren. De solver bepaalt welk algoritme wordt gebruikt om het model te fitten. De `multi_class` parameter is verouderd verklaard in Scikit-learn 1.5 en is sindsdien verwijderd, dus gebruiken we `OneVsRestClassifier` om de one-vs-rest-strategie expliciet te selecteren.

Volgens de documentatie doet het trainingsalgoritme in het multiclass-geval het volgende:

- **Gebruikt het one-vs-rest- (OvR-) schema** wanneer `LogisticRegression` wordt omhuld door [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Dit traint één binaire classificator per klasse en stelt ons in staat de `liblinear` solver te gebruiken, die alleen binaire classificatie ondersteunt.
- **Gebruikt de multinomiale cross-entropieverliesfunctie** wanneer `LogisticRegression` rechtstreeks wordt gebruikt met een solver die multiclassclassificatie ondersteunt, zoals `lbfgs`, `sag`, `saga`, of `newton-cg`.

> 🎓 Het 'schema' kan hier 'ovr' (one-vs-rest) of 'multinomial' zijn. Omdat logistische regressie eigenlijk is ontworpen voor binaire classificatie, helpen deze schema's om multiclass-classificatietaken beter af te handelen. [bron](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 De 'solver' wordt gedefinieerd als "het algoritme dat moet worden gebruikt bij het optimalisatieprobleem". [bron](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn biedt deze tabel om uit te leggen hoe solvers omgaan met de verschillende uitdagingen die verschillende soorten gegevensstructuren met zich meebrengen:

![solvers](../../../../translated_images/nl/solvers.5fc648618529e627.webp)

## Oefening - de gegevens splitsen

We kunnen ons voor de eerste trainingsproef richten op logistische regressie, omdat je daar in een eerdere les onlangs over hebt geleerd.
Splits je gegevens in trainings- en testgroepen door `train_test_split()`aan te roepen, waarbij de verhoudingen tussen de klassen behouden blijven met `stratify`. Pas SMOTE vervolgens alleen toe op de trainingsgegevens:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Resample de testset nooit: deze mag alleen oorspronkelijke recepten met hun natuurlijke klassendistributie bevatten. Als je SMOTE toepast vóór het splitsen, lekt er informatie tussen de trainings- en testsets en kunnen de evaluatiescores kunstmatig hoger uitvallen.

## Oefening - logistische regressie toepassen

Omdat je met het multiclass-geval werkt, moet je kiezen welk _schema_ je gebruikt en welke _solver_ je instelt. Omhul LogisticRegression in OneVsRestClassifier en gebruik de **liblinear** solver om te trainen.

1. Maak een one-vs-rest-logistische regressie met de solver ingesteld op `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Probeer een andere solver, zoals `lbfgs`, die vaak als standaard is ingesteld.

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Je kunt dit model in actie zien door één gegevensrij te testen (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Het resultaat wordt weergegeven:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Probeer een ander rijnummer en controleer de resultaten

1. Je kunt dieper graven en de nauwkeurigheid van deze voorspelling controleren:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Het resultaat wordt weergegeven: Koreaans is de beste schatting, met een hoge waarschijnlijkheid:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Geef meer details weer door een classificatierapport af te drukken, zoals je in de regressielessen hebt gedaan:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | precisie | recall | f1-score | ondersteuning |
    | ------------ | --------- | ------ | -------- | ------- |
    | Chinees      | 0.72      | 0.71   | 0.72     | 133     |
    | Indiaas       | 0.92      | 0.95   | 0.94     | 179     |
    | Japans     | 0.62      | 0.68   | 0.65     | 96      |
    | Koreaans       | 0.85      | 0.77   | 0.81     | 240     |
    | Thais         | 0.70      | 0.77   | 0.73     | 87      |
    | nauwkeurigheid     |           |        | 0.79     | 735     |
    | macro gemiddelde    | 0.76      | 0.78   | 0.77     | 735     |
    | gewogen gemiddelde | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Uitdaging

In deze les heb je je opgeschoonde gegevens gebruikt om een machinelearningmodel te bouwen dat een nationale keuken kan voorspellen op basis van een reeks ingrediënten. Neem de tijd om de vele opties te bekijken die Scikit-learn biedt om gegevens te classificeren. Verdiep je in het concept 'solver' om te begrijpen wat er achter de schermen gebeurt.

## [Quiz na de les](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Herhalen en zelfstudie

Verdiep je wat meer in de wiskunde achter logistische regressie in [deze les](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Opdracht 

[Bestudeer de solvers](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->