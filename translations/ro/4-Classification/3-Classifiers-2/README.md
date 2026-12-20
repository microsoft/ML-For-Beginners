# Clasificatoare de bucătărie 2

În această a doua lecție despre clasificare, vei explora mai multe moduri de a clasifica date numerice. De asemenea, vei afla ce implicații are alegerea unui clasificator în locul altuia.

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Cerințe preliminare

Presupunem că ai parcurs lecțiile anterioare și ai un set de date curățat în `data` dosarul tău numit _cleaned_cuisines.csv_ din rădăcina acestui dosar cu 4 lecții.

### Pregătire

Am încărcat fișierul tău _notebook.ipynb_ cu setul de date curățat și l-am împărțit în cadrele de date X și y, pregătite pentru construirea modelului.

## O hartă a clasificării

Anterior, ai aflat despre diversele opțiuni disponibile pentru clasificarea datelor, folosind fișa de referință Microsoft. Scikit-learn oferă o fișă de referință similară, dar mai detaliată, care te poate ajuta să restrângi și mai mult lista de estimatori (un alt termen pentru clasificatoare):

![Harta ML de la Scikit-learn](../../../../translated_images/ro/map.e963a6a51349425a.webp)
> Sfat: [consultă această hartă online](https://scikit-learn.org/stable/tutorial/machine_learning_map/) și fă clic de-a lungul traseului pentru a citi documentația.

### Planul

Această hartă este foarte utilă după ce ai înțeles clar datele, deoarece poți „parcurge” traseele până la o decizie:

- Avem >50 de exemple
- Vrem să anticipăm o categorie
- Avem date etichetate
- Avem mai puțin de 100K de exemple
- ✨ Putem alege un Linear SVC
- Dacă nu funcționează, deoarece avem date numerice
    - Putem încerca un ✨ KNeighbors Classifier 
      - Dacă nu funcționează, încearcă ✨ SVC și ✨ Ensemble Classifiers

Acesta este un traseu foarte util de urmat.

## Exercițiu - împărțirea datelor

Urmând acest traseu, ar trebui să începem prin a importa câteva biblioteci.

1. Importă bibliotecile necesare:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Împarte datele în seturi de antrenare și de testare:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Păstrează setul de testare fără supraeșantionare, astfel încât să conțină numai rețete originale, cu distribuția naturală a claselor. SMOTE trebuie rulat după împărțire, numai pe datele de antrenare, pentru a evita scurgerea de informații în evaluare. Rezultatele de mai jos sunt exemple; scorurile pot varia în funcție de versiunile bibliotecilor și de caracterul aleatoriu al clasificatorului.

## Clasificatorul Linear SVC

Gruparea Support-Vector (SVC) face parte din familia tehnicilor de învățare automată Support-Vector Machines (află mai multe despre acestea mai jos). În această metodă, poți alege un „kernel” pentru a decide cum să grupezi etichetele. Parametrul „C” se referă la „regularizare”, care reglează influența parametrilor. Kernelul poate fi unul dintre [mai multe](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); aici îl setăm la „linear” pentru a ne asigura că folosim Linear SVC. În mod implicit, probabilitatea este „false”; aici o setăm la „true” pentru a obține estimări ale probabilităților. Setăm starea aleatorie la „0” pentru a amesteca datele și a obține probabilități.

### Exercițiu - aplicarea unui Linear SVC

Începe prin a crea o listă de clasificatoare. O vei completa treptat pe măsură ce testăm. 

1. Începe cu un Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Antrenează-ți modelul folosind Linear SVC și afișează un raport:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Rezultatul este destul de bun:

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

## Clasificatorul K-Neighbors

K-Neighbors face parte din familia metodelor de învățare automată „neighbors”, care pot fi folosite atât pentru învățarea supervizată, cât și pentru cea nesupervizată. În această metodă, se creează un număr prestabilit de puncte, iar datele sunt adunate în jurul acestor puncte, astfel încât să poată fi anticipate etichete generalizate pentru date.

### Exercițiu - aplicarea clasificatorului K-Neighbors

Clasificatorul anterior a fost bun și a funcționat bine cu datele, dar poate putem obține o acuratețe mai bună. Încearcă un clasificator K-Neighbors.

1. Adaugă o linie la lista de clasificatoare (adaugă o virgulă după elementul Linear SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Rezultatul este puțin mai slab:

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

    ✅ Află despre [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Clasificatorul Support Vector

Clasificatoarele Support-Vector fac parte din familia [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) de metode de învățare automată folosite pentru sarcini de clasificare și regresie. SVM-urile „proiectează exemplele de antrenare în puncte din spațiu” pentru a maximiza distanța dintre două categorii. Datele ulterioare sunt proiectate în acest spațiu, astfel încât să li se poată anticipa categoria.

### Exercițiu - aplicarea unui clasificator Support Vector

Să încercăm să obținem o acuratețe puțin mai bună cu un clasificator Support Vector.

1. Adaugă o virgulă după elementul K-Neighbors, apoi adaugă această linie:

    ```python
    'SVC': SVC(),
    ```

    Rezultatul este destul de bun!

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

    ✅ Află despre [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Clasificatoare Ensemble

Să parcurgem traseul până la capăt, deși testul anterior a avut rezultate destul de bune. Să încercăm câteva „Ensemble Classifiers”, mai exact Random Forest și AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Rezultatele ne permit să comparăm Random Forest și AdaBoost pe aceleași rețete originale din setul de testare:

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

✅ Află despre [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

Această metodă de învățare automată „combină predicțiile mai multor estimatori de bază” pentru a îmbunătăți calitatea modelului. În exemplul nostru, am folosit Random Trees și AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), o metodă de mediere, construiește o „pădure” de „arbori de decizie” cu elemente aleatorii pentru a evita supraînvățarea. Parametrul n_estimators este setat la numărul de arbori.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) potrivește un clasificator la un set de date, apoi potrivește copii ale acelui clasificator la același set de date. Se concentrează pe ponderile elementelor clasificate incorect și ajustează potrivirea pentru următorul clasificator, astfel încât acesta să corecteze rezultatul.

---

## 🚀Provocare

Fiecare dintre aceste tehnici are un număr mare de parametri pe care îi poți ajusta. Cercetează parametrii impliciți ai fiecăreia și gândește-te ce ar însemna ajustarea lor pentru calitatea modelului.

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Recapitulare și studiu individual

Aceste lecții conțin mult jargon, așa că ia-ți un minut să recapitulezi [această listă](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) de termeni utili!

## Temă 

[Ajustarea parametrilor](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->