# Classificatoren voor keukens 2

In deze tweede les over classificatie ontdek je meer manieren om numerieke gegevens te classificeren. Je leert ook wat de gevolgen zijn van de keuze voor de ene classificator boven de andere.

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Vereisten

We gaan ervan uit dat je de vorige lessen hebt afgerond en een opgeschoonde dataset hebt in je `data` map met de naam _opgeschoonde_cuisines.csv_ in de hoofdmap van deze map met 4 lessen.

### Voorbereiding

We hebben je bestand _notebook.ipynb_ geladen met de opgeschoonde dataset en deze verdeeld over X- en y-dataframes, klaar om het model te bouwen.

## Een classificatiekaart

Eerder heb je geleerd welke verschillende opties je hebt om gegevens te classificeren met behulp van het spiekbriefje van Microsoft. Scikit-learn biedt een vergelijkbaar, maar gedetailleerder spiekbriefje dat je kan helpen je schatters verder te verfijnen (een andere term voor classificatoren):

![ML-kaart van Scikit-learn](../../../../translated_images/nl/map.e963a6a51349425a.webp)
> Tip: [bekijk deze kaart online](https://scikit-learn.org/stable/tutorial/machine_learning_map/) en klik het pad door om de documentatie te lezen.

### Het plan

Deze kaart is erg handig zodra je je gegevens goed begrijpt, omdat je de paden kunt volgen naar een beslissing:

- We hebben >50 voorbeelden
- We willen een categorie voorspellen
- We hebben gelabelde gegevens
- We hebben minder dan 100K voorbeelden
- ✨ We kunnen een Linear SVC kiezen
- Als dat niet werkt, omdat we numerieke gegevens hebben
    - kunnen we een ✨ KNeighbors-classificator proberen 
      - Als dat niet werkt, probeer dan ✨ SVC en ✨ Ensemble-classificatoren

Dit is een heel handig pad om te volgen.

## Oefening - de gegevens splitsen

Als we dit pad volgen, beginnen we met het importeren van enkele bibliotheken.

1. Importeer de benodigde bibliotheken:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Splits je trainings- en testgegevens:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Houd de testset ongewijzigd, zodat deze alleen originele recepten bevat met hun natuurlijke klasseverdeling. SMOTE moet na het splitsen alleen op de trainingsgegevens worden toegepast, om datalekken in de evaluatie te voorkomen. De onderstaande resultaten zijn voorbeelden; scores kunnen variëren afhankelijk van de bibliotheekversies en de willekeurigheid van de classificator.

## Linear SVC-classificator

Support-Vector-clustering (SVC) is een onderdeel van de familie van ML-technieken Support-Vector Machines (lees hieronder meer hierover). Met deze methode kun je een kernel kiezen om te bepalen hoe de labels worden geclusterd. De parameter C verwijst naar regularisatie, die de invloed van parameters regelt. De kernel kan een van [verschillende zijn](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); hier stellen we deze in op linear om ervoor te zorgen dat we Linear SVC gebruiken. Probability is standaard false; hier stellen we deze in op true om waarschijnlijkheidsschattingen te verzamelen. We stellen de random state in op 0 om de gegevens te schudden en waarschijnlijkheden te verkrijgen.

### Oefening - een Linear SVC toepassen

Begin met het maken van een array met classificatoren. Je voegt hier geleidelijk classificatoren aan toe terwijl we testen. 

1. Begin met een Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Train je model met de Linear SVC en druk een rapport af:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Het resultaat is behoorlijk goed:

    ```output
    Accuracy (test) for Linear SVC: 74.0%
                  precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

## K-Neighbors-classificator

K-Neighbors maakt deel uit van de familie ML-methoden voor buren, die zowel voor begeleid als onbegeleid leren kunnen worden gebruikt. Bij deze methode wordt een vooraf bepaald aantal punten aangemaakt en worden gegevens rond deze punten verzameld, zodat algemene labels voor de gegevens kunnen worden voorspeld.

### Oefening - de K-Neighbors-classificator toepassen

De vorige classificator was goed en werkte goed met de gegevens, maar misschien kunnen we de nauwkeurigheid verbeteren. Probeer een K-Neighbors-classificator.

1. Voeg een regel toe aan je array met classificatoren (voeg een komma toe na het item Linear SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Het resultaat is iets slechter:

    ```output
    Accuracy (test) for KNN classifier: 66.0%
                  precision    recall  f1-score   support
    
         chinese       0.57      0.69      0.63       133
          indian       0.86      0.82      0.84       179
        japanese       0.41      0.73      0.53        96
          korean       0.86      0.53      0.66       240
            thai       0.56      0.56      0.56        87
    
        accuracy                           0.66       735
       macro avg       0.65      0.67      0.64       735
    weighted avg       0.72      0.66      0.67       735
    ```

    ✅ Lees meer over [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Support-Vector-classificatoren maken deel uit van de familie [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) van ML-methoden die worden gebruikt voor classificatie- en regressietaken. SVM's brengen trainingsvoorbeelden in kaart als punten in de ruimte om de afstand tussen twee categorieën te maximaliseren. Latere gegevens worden in deze ruimte in kaart gebracht, zodat hun categorie kan worden voorspeld.

### Oefening - een Support Vector Classifier toepassen

Laten we proberen de nauwkeurigheid wat te verbeteren met een Support Vector Classifier.

1. Voeg een komma toe na het item K-Neighbors en voeg daarna deze regel toe:

    ```python
    'SVC': SVC(),
    ```

    Het resultaat is behoorlijk goed!

    ```output
    Accuracy (test) for SVC: 77.4%
                  precision    recall  f1-score   support
    
         chinese       0.68      0.71      0.69       133
          indian       0.91      0.93      0.92       179
        japanese       0.61      0.70      0.65        96
          korean       0.85      0.75      0.80       240
            thai       0.67      0.69      0.68        87
    
        accuracy                           0.77       735
       macro avg       0.74      0.76      0.75       735
    weighted avg       0.78      0.77      0.78       735
    ```

    ✅ Lees meer over [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble-classificatoren

Laten we het pad helemaal volgen, ook al was de vorige test behoorlijk goed. Laten we enkele ensemble-classificatoren proberen, met name Random Forest en AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Met de resultaten kunnen we Random Forest en AdaBoost vergelijken op dezelfde originele testrecepten:

```output
Accuracy (test) for RFST: 77.3%
              precision    recall  f1-score   support

     chinese       0.69      0.65      0.67       133
      indian       0.91      0.93      0.92       179
    japanese       0.61      0.68      0.64        96
      korean       0.81      0.79      0.80       240
        thai       0.70      0.70      0.70        87

    accuracy                           0.77       735
   macro avg       0.74      0.75      0.75       735
weighted avg       0.77      0.77      0.77       735

Accuracy (test) for ADA: 70.7%
              precision    recall  f1-score   support

     chinese       0.61      0.42      0.50       133
      indian       0.92      0.88      0.90       179
    japanese       0.52      0.60      0.56        96
      korean       0.73      0.79      0.76       240
        thai       0.59      0.68      0.63        87

    accuracy                           0.71       735
   macro avg       0.67      0.67      0.67       735
weighted avg       0.71      0.71      0.70       735
```

✅ Lees meer over [Ensemble-classificatoren](https://scikit-learn.org/stable/modules/ensemble.html)

Deze methode van machine learning combineert de voorspellingen van meerdere basisschatters om de kwaliteit van het model te verbeteren. In ons voorbeeld hebben we Random Trees en AdaBoost gebruikt. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), een middelingsmethode, bouwt een bos van beslisbomen met willekeurige elementen om overfitting te voorkomen. De parameter n_estimators is ingesteld op het aantal bomen.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) past een classificator toe op een dataset en past vervolgens kopieën van die classificator toe op dezelfde dataset. De nadruk ligt op de gewichten van verkeerd geclassificeerde items; de aanpassing wordt aangepast voor de volgende classificator om dit te corrigeren.

---

## 🚀 Uitdaging

Elk van deze technieken heeft een groot aantal parameters die je kunt aanpassen. Zoek de standaardparameters van elke techniek op en bedenk wat het aanpassen van deze parameters zou betekenen voor de kwaliteit van het model.

## [Quiz na de les](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Herhaling en zelfstudie

Deze lessen bevatten veel jargon, dus neem even de tijd om [deze lijst](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) met nuttige terminologie door te nemen!

## Opdracht 

[Spelen met parameters](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->