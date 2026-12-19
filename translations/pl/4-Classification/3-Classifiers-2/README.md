# Klasyfikatory kuchni 2

W tej drugiej lekcji klasyfikacji poznasz więcej sposobów klasyfikowania danych liczbowych. Dowiesz się także, jakie konsekwencje wiążą się z wyborem jednego klasyfikatora zamiast innego.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Wymagania wstępne

Zakładamy, że ukończono poprzednie lekcje i masz oczyszczony zbiór danych w swoim `data` folderze o nazwie _cleaned_cuisines.csv_ w katalogu głównym tego 4-lekcyjnego folderu.

### Przygotowanie

Załadowaliśmy plik _notebook.ipynb_ z oczyszczonym zbiorem danych i podzieliliśmy go na ramki danych X i y, gotowe do budowania modelu.

## Mapa klasyfikacji

Wcześniej poznano różne opcje klasyfikowania danych, korzystając ze ściągawki firmy Microsoft. Scikit-learn udostępnia podobną, lecz bardziej szczegółową ściągawkę, która może pomóc jeszcze bardziej zawęzić wybór estymatorów (inny termin określający klasyfikatory):

![Mapa ML z biblioteki Scikit-learn](../../../../translated_images/pl/map.e963a6a51349425a.webp)
> Wskazówka: [odwiedź tę mapę online](https://scikit-learn.org/stable/tutorial/machine_learning_map/) i klikaj kolejne elementy ścieżki, aby przeczytać dokumentację.

### Plan

Ta mapa jest bardzo pomocna, gdy dobrze znasz już swoje dane. Możesz „przejść” jej ścieżkami i podjąć decyzję:

- Mamy >50 próbek
- Chcemy przewidzieć kategorię
- Mamy oznakowane dane
- Mamy mniej niż 100 tys. próbek
- ✨ Możemy wybrać Linear SVC
- Jeśli to nie zadziała, ponieważ mamy dane liczbowe
    - Możemy wypróbować klasyfikator ✨ KNeighbors 
      - Jeśli to nie zadziała, wypróbuj ✨ SVC i ✨ klasyfikatory zespołowe

To bardzo przydatna ścieżka.

## Ćwiczenie — podział danych

Podążając tą ścieżką, zacznijmy od zaimportowania bibliotek, z których będziemy korzystać.

1. Zaimportuj potrzebne biblioteki:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Podziel dane na zbiory treningowy i testowy:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Nie zmieniaj próbek w zbiorze testowym, aby zawierał wyłącznie oryginalne przepisy i ich naturalny rozkład klas. SMOTE należy uruchomić po podziale danych, wyłącznie na danych treningowych, aby uniknąć wycieku informacji do ewaluacji. Poniższe wyniki są przykładowe; wartości mogą się różnić w zależności od wersji bibliotek i losowości klasyfikatora.

## Klasyfikator Linear SVC

Klasyfikacja za pomocą maszyn wektorów nośnych (SVC) jest częścią rodziny technik uczenia maszynowego Support-Vector Machines (więcej informacji na ten temat znajdziesz poniżej). W tej metodzie możesz wybrać „jądro”, które określa sposób grupowania etykiet. Parametr „C” odnosi się do „regularyzacji”, która ogranicza wpływ parametrów. Jądro może być jednym z [kilku](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); tutaj ustawiamy je na „linear”, aby korzystać z Linear SVC. Domyślną wartością parametru probability jest „false”; tutaj ustawiamy go na „true”, aby uzyskać oszacowania prawdopodobieństwa. Ustawiamy random_state na „0”, aby przetasować dane i uzyskać prawdopodobieństwa.

### Ćwiczenie — zastosowanie Linear SVC

Zacznij od utworzenia tablicy klasyfikatorów. Będziesz stopniowo dodawać do niej kolejne elementy podczas testów. 

1. Zacznij od Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Wytrenuj model za pomocą Linear SVC i wyświetl raport:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Wynik jest całkiem dobry:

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

## Klasyfikator K-Neighbors

K-Neighbors należy do rodziny metod uczenia maszynowego „neighbors”, które można stosować zarówno w uczeniu nadzorowanym, jak i nienadzorowanym. W tej metodzie określona z góry liczba punktów jest tworzona, a dane są grupowane wokół tych punktów, co umożliwia przewidywanie uogólnionych etykiet dla danych.

### Ćwiczenie — zastosowanie klasyfikatora K-Neighbors

Poprzedni klasyfikator był dobry i dobrze sprawdził się na danych, ale być może uda nam się uzyskać lepszą dokładność. Wypróbuj klasyfikator K-Neighbors.

1. Dodaj wiersz do tablicy klasyfikatorów (dodaj przecinek po elemencie Linear SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Wynik jest nieco gorszy:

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

    ✅ Dowiedz się więcej o [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Klasyfikator Support Vector

Klasyfikatory Support-Vector należą do rodziny metod uczenia maszynowego [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) wykorzystywanych do zadań klasyfikacji i regresji. SVM „odwzorowują przykłady treningowe jako punkty w przestrzeni”, aby zmaksymalizować odległość między dwiema kategoriami. Następnie nowe dane są odwzorowywane w tej przestrzeni, dzięki czemu można przewidzieć ich kategorię.

### Ćwiczenie — zastosowanie klasyfikatora Support Vector

Spróbujmy uzyskać nieco lepszą dokładność za pomocą klasyfikatora Support Vector.

1. Dodaj przecinek po elemencie K-Neighbors, a następnie dodaj ten wiersz:

    ```python
    'SVC': SVC(),
    ```

    Wynik jest całkiem dobry!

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

    ✅ Dowiedz się więcej o [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Klasyfikatory zespołowe

Podążajmy ścieżką aż do samego końca, mimo że poprzedni test wypadł całkiem dobrze. Wypróbujmy „klasyfikatory zespołowe”, a konkretnie Random Forest i AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Wyniki pozwalają porównać Random Forest i AdaBoost na tych samych, oryginalnych przepisach ze zbioru testowego:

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

✅ Dowiedz się więcej o [klasyfikatorach zespołowych](https://scikit-learn.org/stable/modules/ensemble.html)

Ta metoda uczenia maszynowego „łączy przewidywania kilku estymatorów bazowych”, aby poprawić jakość modelu. W naszym przykładzie użyliśmy Random Trees i AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), metoda uśredniająca, tworzy „las” „drzew decyzyjnych”, wprowadzając do nich losowość, aby zapobiec przeuczeniu. Parametr n_estimators n_estimators jest ustawiany na liczbę drzew.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) dopasowuje klasyfikator do zbioru danych, a następnie dopasowuje kopie tego klasyfikatora do tego samego zbioru. Koncentruje się na wagach elementów błędnie sklasyfikowanych i dostosowuje dopasowanie kolejnego klasyfikatora, aby skorygować błędy.

---

## 🚀 Wyzwanie

Każda z tych technik ma wiele parametrów, które można dostosować. Sprawdź domyślne wartości parametrów każdej z nich i zastanów się, jaki wpływ ich zmiana miałaby na jakość modelu.

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Powtórka i samodzielna nauka

W tych lekcjach pojawia się wiele specjalistycznych terminów, więc poświęć chwilę na przejrzenie [tej listy](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) przydatnych pojęć!

## Zadanie 

[Eksperymentowanie z parametrami](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->