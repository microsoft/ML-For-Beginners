# Köksklassificerare 2

I den här andra lektionen om klassificering får du utforska fler sätt att klassificera numeriska data. Du får också lära dig vilka följder det får att välja en klassificerare framför en annan.

## [Förhandsquiz](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Förkunskaper

Vi utgår från att du har slutfört de föregående lektionerna och har en rensad datamängd i din `data` mapp med namnet _cleaned_cuisines.csv_ i roten av den här mappen med fyra lektioner.

### Förberedelser

Vi har läst in din _notebook.ipynb_ fil med den rensade datamängden och delat upp den i dataframarna X och y, redo för modellbygget.

## En klassificeringskarta

Tidigare har du lärt dig om de olika alternativ du har när du klassificerar data med hjälp av Microsofts fusklapp. Scikit-learn erbjuder en liknande, men mer detaljerad, fusklapp som kan hjälpa dig att begränsa urvalet av estimatorer ytterligare (en annan term för klassificerare):

![ML-karta från Scikit-learn](../../../../translated_images/sv/map.e963a6a51349425a.webp)
> Tips: [besök den här kartan online](https://scikit-learn.org/stable/tutorial/machine_learning_map/) och klicka dig fram längs vägen för att läsa dokumentationen.

### Planen

Den här kartan är till stor hjälp när du väl har en tydlig bild av dina data, eftersom du kan ”följa” vägarna fram till ett beslut:

- Vi har >50 exempel
- Vi vill förutsäga en kategori
- Vi har märkta data
- Vi har färre än 100 000 exempel
- ✨ Vi kan välja en Linear SVC
- Om det inte fungerar, eftersom vi har numeriska data
    - kan vi prova en ✨ KNeighbors Classifier 
      - Om det inte fungerar kan vi prova ✨ SVC och ✨ Ensemble Classifiers

Det här är en mycket användbar väg att följa.

## Övning – dela upp data

Om vi följer den här vägen bör vi börja med att importera några bibliotek att använda.

1. Importera de bibliotek som behövs:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Dela upp tränings- och testdata:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Låt testmängden vara utan översampling så att den bara innehåller ursprungliga recept med sin naturliga klassfördelning. SMOTE måste köras efter uppdelningen och endast på träningsdata, för att undvika informationsläckage vid utvärderingen. Resultaten nedan är exempel; poängen kan variera beroende på biblioteksversioner och klassificerarens slumpmässighet.

## Linear SVC-klassificerare

Supportvektorklustring (SVC) är en underkategori inom familjen supportvektormaskiner, en grupp metoder inom maskininlärning (läs mer om dessa nedan). Med den här metoden kan du välja en ”kärna” för att avgöra hur etiketterna ska grupperas. Parametern ”C” syftar på ”regularisering”, som reglerar parametrarnas inverkan. Kärnan kan vara en av [flera](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); här anger vi ”linear” för att säkerställa att vi använder Linear SVC. Sannolikhet är som standard ”false”; här anger vi ”true” för att samla in sannolikhetsuppskattningar. Vi anger random_state till ”0” för att blanda data och få sannolikheter.

### Övning – använd en Linear SVC

Börja med att skapa en array med klassificerare. Du kommer att lägga till fler i den här arrayen allt eftersom vi testar. 

1. Börja med en Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Träna modellen med Linear SVC och skriv ut en rapport:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Resultatet är ganska bra:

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

## K-Neighbors-klassificerare

K-Neighbors ingår i familjen ”neighbors” av metoder inom maskininlärning, som kan användas för både övervakad och oövervakad inlärning. Med den här metoden skapas ett förutbestämt antal punkter, och data samlas kring dessa punkter så att generaliserade etiketter kan förutsägas för data.

### Övning – använd K-Neighbors-klassificeraren

Den föregående klassificeraren var bra och fungerade väl med data, men kanske kan vi få ännu bättre träffsäkerhet. Prova en K-Neighbors-klassificerare.

1. Lägg till en rad i arrayen med klassificerare (lägg till ett kommatecken efter Linear SVC-elementet):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Resultatet är något sämre:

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

    ✅ Läs mer om [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Supportvektorklassificerare ingår i familjen [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) av metoder inom maskininlärning som används för klassificerings- och regressionsuppgifter. SVM:er ”avbildar träningsexempel som punkter i ett rum” för att maximera avståndet mellan två kategorier. Efterföljande data avbildas i det här rummet så att kategorin kan förutsägas.

### Övning – använd en Support Vector Classifier

Låt oss försöka få lite bättre träffsäkerhet med en Support Vector Classifier.

1. Lägg till ett kommatecken efter K-Neighbors-elementet och lägg sedan till den här raden:

    ```python
    'SVC': SVC(),
    ```

    Resultatet är riktigt bra!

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

    ✅ Läs mer om [Supportvektorer](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble-klassificerare

Låt oss följa vägen ända till slutet, trots att det föregående testet gick ganska bra. Vi provar några ”Ensemble Classifiers”, särskilt Random Forest och AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Resultaten gör det möjligt för oss att jämföra Random Forest och AdaBoost på samma ursprungliga testrecept:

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

✅ Läs mer om [Ensemble-klassificerare](https://scikit-learn.org/stable/modules/ensemble.html)

Den här metoden inom maskininlärning ”kombinerar förutsägelserna från flera grundläggande estimatorer” för att förbättra modellens kvalitet. I vårt exempel använde vi Random Trees och AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), en medelvärdesmetod, bygger en ”skog” av ”beslutsträd” med slumpmässiga inslag för att undvika överanpassning. Parametern n_estimators ställs in på antalet träd.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) anpassar en klassificerare till en datamängd och anpassar sedan kopior av den klassificeraren till samma datamängd. Den fokuserar på vikterna för felklassificerade objekt och justerar anpassningen för nästa klassificerare så att felen korrigeras.

---

## 🚀 Utmaning

Var och en av dessa metoder har ett stort antal parametrar som du kan justera. Ta reda på vilka standardvärden parametrarna har för varje metod och fundera på vad justeringar av dem skulle innebära för modellens kvalitet.

## [Efterhandsquiz](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Repetition och självstudier

Det förekommer mycket fackspråk i de här lektionerna, så ta en stund och gå igenom [den här listan](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) med användbara termer!

## Uppgift 

[Parameterlek](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->