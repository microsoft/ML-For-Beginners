# Klasyfikatory kuchni 1

W tej lekcji użyjesz zbioru danych zapisanego w poprzedniej lekcji, zawierającego czyste, niezbalansowane dane dotyczące kuchni.

Użyjesz tego zbioru danych z różnymi klasyfikatorami, aby _przewidywać kuchnię danego kraju na podstawie zestawu składników_. Przy okazji dowiesz się więcej o sposobach wykorzystywania algorytmów do zadań klasyfikacyjnych.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Przygotowanie

Zakładając, że ukończyłeś(-aś) [Lekcję 1](../1-Introduction/README.md), upewnij się, że istnieje plik _oczyszczony_cuisines.csv_ w katalogu głównym `/data` dla tych czterech lekcji.

## Ćwiczenie — przewidywanie kuchni danego kraju

1. Pracując w folderze _notebook.ipynb_ tej lekcji, zaimportuj ten plik wraz z biblioteką Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Dane wyglądają następująco:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Teraz zaimportuj jeszcze kilka bibliotek:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Podziel zmienne X i y na dwie ramki danych do trenowania. `cuisine` może być ramką danych zawierającą etykiety:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Będzie to wyglądać następująco:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Usuń kolumnę `Unnamed: 0` i kolumnę `cuisine` ; wywołaj `drop()`. Pozostałe dane zapisz jako cechy do trenowania:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Twoje cechy wyglądają następująco:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Teraz możesz już trenować swój model!

## Wybór klasyfikatora

Teraz, gdy Twoje dane są czyste i gotowe do trenowania, musisz zdecydować, którego algorytmu użyć. 

Scikit-learn zalicza klasyfikację do uczenia nadzorowanego. W tej kategorii znajdziesz wiele sposobów klasyfikowania. [Różnorodność](https://scikit-learn.org/stable/supervised_learning.html) na pierwszy rzut oka może przytłaczać. Wszystkie poniższe metody obejmują techniki klasyfikacji:

- Modele liniowe
- Maszyny wektorów nośnych
- Stochastyczny spadek gradientu
- Najbliżsi sąsiedzi
- Procesy Gaussa
- Drzewa decyzyjne
- Metody zespołowe (klasyfikator głosujący)
- Algorytmy wieloklasowe i wielowyjściowe (klasyfikacja wieloklasowa i wieloetykietowa, klasyfikacja wieloklasowa i wielowyjściowa)

> Do klasyfikowania danych możesz też użyć [sieci neuronowych](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), ale wykracza to poza zakres tej lekcji.

### Który klasyfikator wybrać?

Który klasyfikator wybrać? Często warto przetestować kilka i sprawdzić, który daje dobry wynik. Scikit-learn oferuje [porównanie obok siebie](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) na wygenerowanym zbiorze danych, obejmujące KNeighbors, SVC na dwa sposoby, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB i QuadraticDiscrinationAnalysis; wyniki są przedstawione na wykresie: 

![porównanie klasyfikatorów](../../../../translated_images/pl/comparison.edfab56193a85e7f.webp)
> Wykresy wygenerowane na podstawie dokumentacji Scikit-learn

> AutoML rozwiązuje ten problem w prosty sposób, wykonując takie porównania w chmurze i pozwalając wybrać najlepszy algorytm dla danych. Wypróbuj [tutaj](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Lepsze podejście

Zamiast zgadywać, lepiej skorzystać ze wskazówek zawartych w tej dostępnej do pobrania [ściągawce ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Dowiadujemy się z niej, że w przypadku naszego problemu wieloklasowego mamy kilka możliwości:

![ściągawka dotycząca problemów wieloklasowych](../../../../translated_images/pl/cheatsheet.07a475ea444d2223.webp)
> Fragment ściągawki algorytmicznej Microsoftu opisujący opcje klasyfikacji wieloklasowej

✅ Pobierz tę ściągawkę, wydrukuj ją i powieś na ścianie!

### Uzasadnienie

Sprawdźmy, czy na podstawie naszych ograniczeń potrafimy rozważyć różne podejścia:

- **Sieci neuronowe są zbyt wymagające**. Biorąc pod uwagę nasz czysty, ale niewielki zbiór danych oraz fakt, że trenujemy lokalnie w notatnikach, sieci neuronowe są zbyt wymagające do tego zadania.
- **Klasyfikator dwuklasowy wymaga strategii wieloklasowej**. Możemy użyć strategii jeden kontra reszta, aby wytrenować binarny klasyfikator dla każdej kuchni, odróżniający ją od pozostałych.
- **Drzewo decyzyjne lub regresja logistyczna mogą się sprawdzić**. Może sprawdzić się drzewo decyzyjne albo regresja logistyczna dla danych wieloklasowych. 
- **Wieloklasowe wzmocnione drzewa decyzyjne rozwiązują inny problem**. Wieloklasowe wzmocnione drzewo decyzyjne najlepiej nadaje się do zadań nieparametrycznych, np. zadań polegających na tworzeniu rankingów, dlatego nam się nie przyda.

### Korzystanie z Scikit-learn 

Do analizy danych użyjemy Scikit-learn. W Scikit-learn istnieje jednak wiele sposobów wykorzystania regresji logistycznej. Zobacz [parametry, które należy przekazać](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Musimy wybrać strategię wieloklasową oraz `solver` gdy zlecamy Scikit-learn wykonanie regresji logistycznej. Solver określa, którego algorytmu używa się do dopasowania modelu. Parametr `multi_class` został uznany za przestarzały w Scikit-learn 1.5 i od tego czasu został usunięty, dlatego używamy `OneVsRestClassifier` do jawnego wyboru strategii jeden kontra reszta.

Zgodnie z dokumentacją, w przypadku wieloklasowym algorytm trenowania:

- **stosuje schemat jeden kontra reszta (OvR) schemat** gdy `LogisticRegression` jest opakowany w [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Dzięki temu trenowany jest jeden klasyfikator binarny dla każdej klasy i możemy użyć solvera `liblinear` , który obsługuje wyłącznie klasyfikację binarną.
- **stosuje wielomianową funkcję straty entropii krzyżowej** gdy `LogisticRegression` jest używany bezpośrednio z solverem obsługującym klasyfikację wieloklasową, takim jak `lbfgs`, `sag`, `saga`lub `newton-cg`.

> 🎓 Wspomniany tu „schemat” może być albo „ovr” (jeden kontra reszta) albo „multinomial”. Ponieważ regresja logistyczna jest tak naprawdę przeznaczona do obsługi klasyfikacji binarnej, te schematy pozwalają jej lepiej radzić sobie z zadaniami klasyfikacji wieloklasowej. [źródło](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 „Solver” to „algorytm używany w problemie optymalizacyjnym”. [źródło](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn udostępnia tę tabelę, aby wyjaśnić, jak solvery radzą sobie z różnymi wyzwaniami związanymi z różnymi rodzajami struktur danych:

![solvery](../../../../translated_images/pl/solvers.5fc648618529e627.webp)

## Ćwiczenie — podział danych

W pierwszym podejściu do trenowania możemy skupić się na regresji logistycznej, ponieważ niedawno poznano ją w poprzedniej lekcji.
Podziel dane na zbiory treningowy i testowy, wywołując `train_test_split()`, z zachowaniem proporcji klas za pomocą `stratify`. Następnie zastosuj SMOTE wyłącznie do danych treningowych:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Nigdy nie zmieniaj próbkowania zbioru testowego: powinien zawierać wyłącznie oryginalne przepisy z ich naturalnym rozkładem klas. Zastosowanie SMOTE przed podziałem powoduje wyciek informacji między zbiorem treningowym i testowym oraz może zawyżyć wyniki oceny.

## Ćwiczenie — zastosowanie regresji logistycznej

Ponieważ masz do czynienia z przypadkiem wieloklasowym, musisz wybrać, którego _schematu_ użyć i który _solver_ ustawić. Opakuj LogisticRegression w OneVsRestClassifier i użyj solvera **liblinear** do trenowania.

1. Utwórz regresję logistyczną jeden kontra reszta z solverem ustawionym na `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Wypróbuj inny solver, na przykład `lbfgs`, który często jest ustawiony domyślnie

    > Note, use Pandas [`ravel`](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Możesz zobaczyć ten model w działaniu, testując jeden wiersz danych (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Wyświetlony zostaje wynik:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Wypróbuj inny numer wiersza i sprawdź wyniki

1. Aby dowiedzieć się więcej, możesz sprawdzić dokładność tej predykcji:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Wyświetlony zostaje wynik — najlepszym typem jest kuchnia koreańska, z wysokim prawdopodobieństwem:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Uzyskaj więcej szczegółów, wyświetlając raport klasyfikacji, tak jak w lekcjach o regresji:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | precyzja | czułość | wynik F1 | liczebność |
    | ------------ | --------- | ------ | -------- | ------- |
    | chińska      | 0.72      | 0.71   | 0.72     | 133     |
    | indyjska       | 0.92      | 0.95   | 0.94     | 179     |
    | japońska     | 0.62      | 0.68   | 0.65     | 96      |
    | koreańska       | 0.85      | 0.77   | 0.81     | 240     |
    | tajlandzka         | 0.70      | 0.77   | 0.73     | 87      |
    | dokładność     |           |        | 0.79     | 735     |
    | średnia makro    | 0.76      | 0.78   | 0.77     | 735     |
    | średnia ważona | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Wyzwanie

W tej lekcji użyto oczyszczonych danych do zbudowania modelu uczenia maszynowego, który potrafi przewidywać kuchnię narodową na podstawie zestawu składników. Poświęć trochę czasu na zapoznanie się z wieloma opcjami klasyfikacji danych dostępnymi w Scikit-learn. Zgłęb temat „solverów”, aby zrozumieć, co dzieje się za kulisami.

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Powtórka i samodzielna nauka

Przyjrzyj się nieco bliżej matematycznym podstawom regresji logistycznej w [tej lekcji](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Zadanie 

[Poznaj solvery](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->