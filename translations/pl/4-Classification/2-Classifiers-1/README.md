# Klasyfikatory kuchni 1

W tej lekcji użyjesz zbioru danych zapisanego w poprzedniej lekcji, zawierającego czyste, niezrównoważone dane dotyczące kuchni.

Użyjesz tego zbioru danych z różnymi klasyfikatorami, aby _przewidywać kuchnię danego kraju na podstawie zestawu składników_. Przy okazji dowiesz się więcej o tym, jak można wykorzystać algorytmy do zadań klasyfikacyjnych.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Przygotowanie

Zakładając, że ukończono [Lekcję 1](../1-Introduction/README.md), upewnij się, że plik _oczyszczony_cuisines.csv_ znajduje się w głównym `/data` folderze tych czterech lekcji.

## Ćwiczenie — przewidywanie kuchni danego kraju

1. W folderze _notebook.ipynb_ tej lekcji zaimportuj ten plik oraz bibliotekę Pandas:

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

1. Podziel kolumny X i y na dwie ramki danych do trenowania. `cuisine` może być ramką danych z etykietami:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Będzie to wyglądać tak:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Usuń `Unnamed: 0` kolumnę oraz `cuisine` kolumnę, wywołując `drop()`. Pozostałe dane zapisz jako cechy, na których będzie można trenować model:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Cechy wyglądają następująco:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Teraz możesz przystąpić do trenowania modelu!

## Wybór klasyfikatora

Teraz, gdy dane są czyste i gotowe do trenowania, musisz zdecydować, którego algorytmu użyć. 

Scikit-learn zalicza klasyfikację do uczenia nadzorowanego, a w tej kategorii znajdziesz wiele sposobów klasyfikowania. [Różnorodność](https://scikit-learn.org/stable/supervised_learning.html) na pierwszy rzut oka może być dość przytłaczająca. Wszystkie poniższe metody obejmują techniki klasyfikacji:

- Modele liniowe
- Maszyny wektorów nośnych
- Stochastyczny spadek gradientu
- Najbliżsi sąsiedzi
- Procesy Gaussa
- Drzewa decyzyjne
- Metody zespołowe (klasyfikator głosujący)
- Algorytmy wieloklasowe i wielowyjściowe (klasyfikacja wieloklasowa i wieloetykietowa, klasyfikacja wieloklasowa i wielowyjściowa)

> Do klasyfikowania danych można też użyć [sieci neuronowych](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), ale wykracza to poza zakres tej lekcji.

### Jaki klasyfikator wybrać?

Który klasyfikator wybrać? Często warto przetestować kilka i sprawdzić, który daje dobry wynik. Scikit-learn oferuje [porównanie obok siebie](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) na wygenerowanym zbiorze danych, porównujące KNeighbors, SVC w dwóch wariantach, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB i QuadraticDiscrinationAnalysis oraz przedstawiające wyniki w postaci wizualizacji: 

![porównanie klasyfikatorów](../../../../translated_images/pl/comparison.edfab56193a85e7f.webp)
> Wykresy wygenerowane na podstawie dokumentacji Scikit-learn

> AutoML rozwiązuje ten problem w prosty sposób, przeprowadzając te porównania w chmurze i pozwalając wybrać najlepszy algorytm dla danych. Wypróbuj [tutaj](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Lepsze podejście

Zamiast jednak zgadywać, lepiej skorzystać ze wskazówek zawartych w tej dostępnej do pobrania [ściągawce dotyczącej ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Dowiadujemy się z niej, że w przypadku naszego problemu wieloklasowego mamy kilka możliwości:

![ściągawka dotycząca problemów wieloklasowych](../../../../translated_images/pl/cheatsheet.07a475ea444d2223.webp)
> Fragment ściągawki Microsoftu dotyczącej algorytmów, opisujący opcje klasyfikacji wieloklasowej

✅ Pobierz tę ściągawkę, wydrukuj ją i powieś na ścianie!

### Uzasadnienie

Zobaczmy, czy możemy rozważyć różne podejścia, biorąc pod uwagę nasze ograniczenia:

- **Sieci neuronowe są zbyt zasobożerne**. Biorąc pod uwagę, że nasz zbiór danych jest czysty, ale niewielki, a trenowanie odbywa się lokalnie w notatnikach, sieci neuronowe są zbyt zasobożerne do tego zadania.
- **Klasyfikator dwuklasowy wymaga strategii wieloklasowej**. Możemy użyć strategii jeden przeciwko reszcie, aby wytrenować binarny klasyfikator dla każdej kuchni w zestawieniu ze wszystkimi pozostałymi.
- **Drzewo decyzyjne lub regresja logistyczna mogą się sprawdzić**. Może się sprawdzić drzewo decyzyjne albo regresja logistyczna dla danych wieloklasowych. 
- **Wieloklasowe wzmacniane drzewa decyzyjne rozwiązują inny problem**. Wieloklasowe wzmacniane drzewo decyzyjne najlepiej nadaje się do zadań nieparametrycznych, np. zadań polegających na tworzeniu rankingów, więc nie będzie dla nas przydatne.

### Korzystanie ze Scikit-learn 

Do analizy danych użyjemy Scikit-learn. W Scikit-learn istnieje jednak wiele sposobów użycia regresji logistycznej. Przyjrzyj się [parametrom, które należy przekazać](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Musimy wybrać strategię wieloklasową oraz parametr `solver` podczas zlecania Scikit-learn wykonania regresji logistycznej. Solver określa algorytm używany do dopasowania modelu. Parametr `multi_class` został uznany za przestarzały w Scikit-learn 1.5, a następnie usunięty, dlatego używamy `OneVsRestClassifier` do jawnego wybrania strategii jeden przeciwko reszcie.

Zgodnie z dokumentacją, w przypadku wieloklasowym algorytm trenowania:

- **Używa strategii jeden przeciwko reszcie (OvR) wtedy,** gdy `LogisticRegression` jest opakowany w [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). W ten sposób trenowany jest jeden binarny klasyfikator dla każdej klasy, co pozwala nam użyć solvera `liblinear` , który obsługuje wyłącznie klasyfikację binarną.
- **Używa funkcji straty opartej na wieloklasowej entropii krzyżowej** gdy `LogisticRegression` jest używany bezpośrednio z solverem obsługującym klasyfikację wieloklasową, takim jak `lbfgs`, `sag`, `saga`, lub `newton-cg`.

> 🎓 „Strategia” może tu oznaczać „ovr” (jeden przeciwko reszcie) albo „multinomial”. Ponieważ regresja logistyczna została zaprojektowana głównie z myślą o klasyfikacji binarnej, te strategie pozwalają jej lepiej radzić sobie z zadaniami klasyfikacji wieloklasowej. [źródło](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 „Solver” jest zdefiniowany jako „algorytm stosowany w problemie optymalizacyjnym”. [źródło](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn udostępnia tę tabelę, która wyjaśnia, jak solvery radzą sobie z różnymi wyzwaniami związanymi z różnymi rodzajami struktur danych:

![solvery](../../../../translated_images/pl/solvers.5fc648618529e627.webp)

## Ćwiczenie — podział danych

W pierwszej próbie trenowania możemy skupić się na regresji logistycznej, ponieważ niedawno poznano ją w poprzedniej lekcji.
Podziel dane na zbiory treningowy i testowy, wywołując `train_test_split()`, aby zachować proporcje klas przy użyciu `stratify`. Następnie zastosuj SMOTE wyłącznie do danych treningowych:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Nigdy nie stosuj ponownego próbkowania do zbioru testowego: powinien on zawierać wyłącznie oryginalne przepisy z ich naturalnym rozkładem klas. Zastosowanie SMOTE przed podziałem powoduje wyciek informacji między zbiorami treningowym i testowym oraz może zawyżyć wyniki oceny.

## Ćwiczenie — zastosowanie regresji logistycznej

Ponieważ masz do czynienia z przypadkiem wieloklasowym, musisz wybrać, jakiej _strategii_ użyć i jaki _solver_ ustawić. Opakuj LogisticRegression w OneVsRestClassifier i do trenowania użyj solvera **liblinear** .

1. Utwórz regresję logistyczną w strategii jeden przeciwko reszcie i ustaw solver na `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Wypróbuj inny solver, na przykład `lbfgs`, który często jest ustawiany jako domyślny

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Możesz zobaczyć ten model w akcji, testując jeden wiersz danych (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Wynik jest wyświetlany:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Spróbuj podać inny numer wiersza i sprawdź wyniki

1. Przyglądając się dokładniej, możesz sprawdzić dokładność tej prognozy:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Wynik jest wyświetlany — najlepszym przypuszczeniem modelu jest kuchnia koreańska, z wysokim prawdopodobieństwem:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Więcej szczegółów uzyskasz, wyświetlając raport klasyfikacji, tak jak w lekcjach dotyczących regresji:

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
    | tajska         | 0.70      | 0.77   | 0.73     | 87      |
    | dokładność     |           |        | 0.79     | 735     |
    | średnia makro    | 0.76      | 0.78   | 0.77     | 735     |
    | średnia ważona | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Wyzwanie

W tej lekcji wykorzystano oczyszczone dane do zbudowania modelu uczenia maszynowego, który potrafi przewidywać kuchnię danego kraju na podstawie zestawu składników. Poświęć trochę czasu na zapoznanie się z wieloma opcjami klasyfikacji danych, które udostępnia Scikit-learn. Zgłęb pojęcie „solver”, aby zrozumieć, co dzieje się za kulisami.

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Powtórka i samodzielna nauka

Dowiedz się nieco więcej o matematycznych podstawach regresji logistycznej w [tej lekcji](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Zadanie 

[Zapoznaj się z solverami](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->