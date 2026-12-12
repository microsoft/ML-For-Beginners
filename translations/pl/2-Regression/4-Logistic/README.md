# Regresja logistyczna do przewidywania kategorii

![Infografika: regresja logistyczna a regresja liniowa](../../../../translated_images/pl/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Ta lekcja jest dostępna w języku R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Wprowadzenie

W tej ostatniej lekcji poświęconej regresji przyjrzymy się jednej z podstawowych _klasycznych_ technik uczenia maszynowego. Przyjrzymy się regresji logistycznej. Tej techniki używa się do odkrywania wzorców pozwalających przewidywać kategorie binarne. Czy ten cukierek zawiera czekoladę, czy nie? Czy ta choroba jest zakaźna, czy nie? Czy ten klient wybierze ten produkt, czy nie? 

W tej lekcji dowiesz się:

- Nowa biblioteka do wizualizacji danych
- Techniki regresji logistycznej

✅ Pogłęb swoją wiedzę na temat pracy z tym typem regresji w tym [module edukacyjnym](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Wymagania wstępne

Po pracy z danymi o dyniach znamy je już na tyle dobrze, by zauważyć, że istnieje jedna kategoria binarna, z którą możemy pracować: `Color`.

Zbudujmy model regresji logistycznej, który przewidzi, biorąc pod uwagę pewne zmienne, _jakiego koloru prawdopodobnie będzie dana dynia_ (pomarańczowa 🎃 czy biała 👻).

> Dlaczego mówimy o klasyfikacji binarnej w grupie lekcji poświęconych regresji? Tylko ze względów językowych, ponieważ regresja logistyczna jest [w rzeczywistości metodą klasyfikacji](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), choć opartą na regresji liniowej. W kolejnej grupie lekcji poznasz inne sposoby klasyfikowania danych.

## Zdefiniujmy pytanie

Na nasze potrzeby wyrazimy to jako wybór binarny: „Biała” lub „Nie biała”. W naszym zbiorze danych występuje też kategoria „w paski”, ale jest w niej niewiele przypadków, więc z niej nie skorzystamy. Zresztą znika ona po usunięciu wartości null ze zbioru danych.

> 🎃 Ciekawostka: białe dynie nazywamy czasem dyniami „duchami”. Nie nadają się zbyt dobrze do drążenia, więc nie są tak popularne jak pomarańczowe, ale wyglądają fajnie! Możemy więc sformułować pytanie również tak: „Duch” czy „Nie duch”. 👻

## Informacje o regresji logistycznej

Regresja logistyczna różni się od regresji liniowej, którą poznaliśmy wcześniej, pod kilkoma istotnymi względami.

[![ML dla początkujących — zrozumieć regresję logistyczną w klasyfikacji uczenia maszynowego](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótkie omówienie regresji logistycznej.

### Klasyfikacja binarna

Regresja logistyczna nie oferuje tych samych możliwości co regresja liniowa. Pierwsza z nich przewiduje kategorię binarną („biała czy niebiała”) podczas gdy druga potrafi przewidywać wartości ciągłe, na przykład na podstawie pochodzenia dyni i czasu zbiorów można przewidzieć, _o ile wzrośnie jej cena_.

![Model klasyfikacji dyń](../../../../translated_images/pl/pumpkin-classifier.562771f104ad5436.webp)
> Infografika autorstwa [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Inne rodzaje klasyfikacji

Istnieją też inne typy regresji logistycznej, w tym wielomianowa i porządkowa:

- **Wielomianowa**, polega na uwzględnieniu więcej niż dwóch kategorii — „pomarańczowa, biała i w paski”.
- **Porządkowa**, dotyczy kategorii uporządkowanych. Jest przydatna, gdy chcemy uporządkować wyniki według określonej logiki, na przykład dynie według skończonej liczby rozmiarów (mini, mały, średni, duży, bardzo duży, XXL).

![Regresja wielomianowa a porządkowa](../../../../translated_images/pl/multinomial-vs-ordinal.36701b4850e37d86.webp)

### ZMIENNE NIE MUSZĄ być skorelowane

Pamiętasz, że regresja liniowa działała lepiej w przypadku bardziej skorelowanych zmiennych? W regresji logistycznej jest odwrotnie — zmienne nie muszą być ze sobą powiązane. To dobrze pasuje do tych danych, które wykazują dość słabe korelacje.

### Potrzebujesz wielu czystych danych

Regresja logistyczna daje dokładniejsze wyniki, gdy korzystasz z większej ilości danych. Nasz niewielki zbiór danych nie jest optymalny do tego zadania, więc miej to na uwadze.

[![ML dla początkujących — analiza i przygotowanie danych do regresji logistycznej](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótkie omówienie przygotowywania danych do regresji liniowej

✅ Zastanów się, jakie typy danych dobrze nadają się do regresji logistycznej

## Ćwiczenie — uporządkuj dane

Najpierw nieco oczyścimy dane, usuwając wartości null i wybierając tylko niektóre kolumny:

1. Dodaj następujący kod:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins.dropna(inplace=True)
    ```

    Zawsze możesz podejrzeć nową ramkę danych:

    ```python
    pumpkins.info
    ```

### Wizualizacja — wykres kategoryczny

Jak już wiesz, wczytaliśmy [notatnik startowy](./notebook.ipynb) z danymi o dyniach i oczyściliśmy je, aby zachować zbiór danych zawierający kilka zmiennych, w tym `Color`. Zwizualizujmy ramkę danych w notatniku za pomocą innej biblioteki: [Seaborn](https://seaborn.pydata.org/index.html), która jest oparta na Matplotlib, używanej przez nas wcześniej. 

Seaborn oferuje kilka wygodnych sposobów wizualizacji danych. Możesz na przykład porównać rozkłady danych dla każdej `Variety` oraz `Color` na wykresie kategorycznym.

1. Utwórz taki wykres, korzystając z funkcji `catplot` , używając naszych danych o dyniach `pumpkins`i określając mapowanie kolorów dla każdej kategorii dyni (pomarańczowa lub biała):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![Siatka zwizualizowanych danych](../../../../translated_images/pl/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Przetwarzanie wstępne danych: kodowanie cech i etykiet
W naszym zbiorze danych o dyniach wszystkie kolumny zawierają wartości tekstowe. Ludzie intuicyjnie radzą sobie z danymi kategorycznymi, ale maszyny już nie. Algorytmy uczenia maszynowego dobrze działają na liczbach. Dlatego kodowanie jest bardzo ważnym etapem wstępnego przetwarzania danych — pozwala zamienić dane kategoryczne na numeryczne bez utraty jakichkolwiek informacji. Dobre kodowanie pomaga zbudować dobry model.

W kodowaniu cech wyróżniamy dwa główne typy enkoderów:

1. Enkoder porządkowy: dobrze sprawdza się w przypadku zmiennych porządkowych, czyli zmiennych kategorycznych, których wartości mają logiczną kolejność, takich jak kolumna `Item Size` w naszym zbiorze danych. Tworzy mapowanie, w którym każda kategoria jest reprezentowana przez liczbę odpowiadającą jej pozycji w kolejności kategorii w kolumnie.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Enkoder kategoryczny: dobrze sprawdza się w przypadku zmiennych nominalnych, czyli zmiennych kategorycznych, których wartości nie mają logicznej kolejności, takich jak wszystkie cechy inne niż `Item Size` w naszym zbiorze danych. Jest to kodowanie one-hot, w którym każda kategoria jest reprezentowana przez kolumnę binarną: zakodowana zmienna ma wartość 1, jeśli dynia należy do danej odmiany, a w przeciwnym razie 0.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Następnie `ColumnTransformer` służy do połączenia wielu enkoderów w jeden krok i zastosowania ich do odpowiednich kolumn.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Z kolei do zakodowania etykiety używamy klasy scikit-learn `LabelEncoder` , która jest klasą narzędziową pomagającą normalizować etykiety tak, aby zawierały wyłącznie wartości z przedziału od 0 do n_classes-1 (tutaj: 0 i 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Po zakodowaniu cech i etykiety możemy połączyć je w nową ramkę danych `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Jakie są zalety korzystania z enkodera porządkowego dla kolumny `Item Size` ?

### Analiza zależności między zmiennymi

Po wstępnym przetworzeniu danych możemy przeanalizować zależności między cechami a etykietą, aby zorientować się, jak dobrze model będzie przewidywać etykietę na podstawie cech.
Najlepszym sposobem przeprowadzenia tego rodzaju analizy jest wykreślenie danych. Ponownie skorzystamy z funkcji Seaborn `catplot` , aby zwizualizować zależności między `Item Size`,  `Variety` i `Color` na wykresie kategorycznym. Aby lepiej przedstawić dane, skorzystamy z zakodowanej kolumny `Item Size` oraz niezakodowanej kolumny `Variety` .

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![Wykres catplot zwizualizowanych danych](../../../../translated_images/pl/pumpkins_catplot_2.87a354447880b388.webp)

### Użyj wykresu swarm

Ponieważ Color jest kategorią binarną (Biała lub niebiała), potrzebuje „ [specjalnego podejścia](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) do wizualizacji”. Zależność tej kategorii od innych zmiennych można przedstawić na kilka sposobów. 

Możesz wizualizować zmienne obok siebie za pomocą wykresów Seaborn.

1. Wypróbuj wykres „swarm”, aby pokazać rozkład wartości:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Rój zwizualizowanych danych](../../../../translated_images/pl/swarm_2.efeacfca536c2b57.webp)

**Uwaga**: powyższy kod może wygenerować ostrzeżenie, ponieważ seaborn nie potrafi przedstawić tak dużej liczby punktów danych na wykresie swarm. Jednym z rozwiązań może być zmniejszenie rozmiaru znacznika za pomocą parametru „size”. Pamiętaj jednak, że wpływa to na czytelność wykresu.


> **🧮 Pokaż mi matematykę**
>
> Regresja logistyczna opiera się na koncepcji „największej wiarygodności” i wykorzystuje [funkcje sigmoidalne](https://wikipedia.org/wiki/Sigmoid_function). Wykres funkcji sigmoidalnej ma kształt litery „S”. Funkcja przyjmuje wartość i odwzorowuje ją na wartość z przedziału od 0 do 1. Jej krzywa jest również nazywana krzywą logistyczną. Jej wzór wygląda następująco:
>
> ![funkcja logistyczna](../../../../translated_images/pl/sigmoid.8b7ba9d095c789cf.webp)
>
> gdzie punkt środkowy sigmoidy znajduje się przy x równym 0, L oznacza maksymalną wartość krzywej, a k — jej stromość. Jeśli wynik funkcji jest większy niż 0,5, etykieta otrzymuje klasę „1” w wyborze binarnym. W przeciwnym razie zostaje sklasyfikowana jako „0”.

## Zbuduj model

Zbudowanie modelu do klasyfikacji binarnej jest w Scikit-learn zaskakująco proste.

[![ML dla początkujących — regresja logistyczna do klasyfikacji danych](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótkie omówienie budowania modelu regresji liniowej

1. Wybierz zmienne, których chcesz użyć w modelu klasyfikacyjnym, i podziel zbiory treningowy oraz testowy, wywołując `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Teraz możesz wytrenować model, wywołując `fit()` na danych treningowych, a następnie wyświetlić wynik:

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    Spójrz na tablicę wyników swojego modelu. Nie jest źle, biorąc pod uwagę, że masz tylko około 1000 wierszy danych:

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## Lepsze zrozumienie dzięki macierzy pomyłek

Raport z wynikami możesz uzyskać, [drukując](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) powyższe elementy, ale łatwiej będzie zrozumieć działanie modelu, jeśli użyjesz [macierzy pomyłek](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) pomagającej ocenić jego działanie.

> 🎓 „[macierz pomyłek](https://wikipedia.org/wiki/Confusion_matrix)' (lub „macierz błędów”) to tabela przedstawiająca prawdziwie i fałszywie sklasyfikowane wyniki pozytywne oraz negatywne, a tym samym pozwalająca ocenić dokładność przewidywań.

1. Aby użyć macierzy pomyłek, wywołaj `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Spójrz na macierz pomyłek swojego modelu:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

W Scikit-learn wiersze macierzy pomyłek (osi 0) zawierają rzeczywiste etykiety, a kolumny (osi 1) — przewidywane etykiety.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Co tu się dzieje? Załóżmy, że nasz model ma sklasyfikować dynie w dwóch kategoriach binarnych: „biała” i „niebiała”.

- Jeśli model przewidzi, że dynia jest niebiała, i w rzeczywistości należy ona do kategorii „niebiała”, wynik nazywamy prawdziwie ujemnym. Odpowiada mu liczba w lewym górnym rogu.
- Jeśli model przewidzi, że dynia jest biała, a w rzeczywistości należy ona do kategorii „niebiałej”, wynik nazywamy fałszywie ujemnym. Odpowiada mu liczba w lewym dolnym rogu. 
- Jeśli model przewidzi, że dynia jest niebiała, a w rzeczywistości należy ona do kategorii „białej”, wynik nazywamy fałszywie dodatnim. Odpowiada mu liczba w prawym górnym rogu. 
- Jeśli model przewidzi, że dynia jest biała, i w rzeczywistości należy ona do kategorii „białej”, wynik nazywamy prawdziwie dodatnim. Odpowiada mu liczba w prawym dolnym rogu.

Jak można się domyślić, najlepiej, gdy liczba wyników prawdziwie dodatnich i prawdziwie ujemnych jest większa, a wyników fałszywie dodatnich i fałszywie ujemnych — mniejsza. Oznacza to, że model działa lepiej.

Jak macierz pomyłek ma się do precyzji i czułości? Pamiętaj, że wydrukowany wyżej raport klasyfikacji pokazał precyzję (0.85) i czułość (0.67).

Precyzja = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Czułość = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ P: Jak model poradził sobie według macierzy pomyłek? O: Nieźle; jest sporo prawdziwie negatywnych wyników, ale także kilka fałszywie negatywnych. 

Wróćmy do pojęć, które poznaliśmy wcześniej, korzystając z mapowania TP w macierzy pomyłek:/TN i FP/FN:

🎓 Precyzja: TP/(TP + FP) Ułamek istotnych przypadków wśród przypadków oznaczonych jako trafienia (np. które etykiety zostały poprawnie przypisane)

🎓 Czułość: TP/(TP + FN) Ułamek istotnych przypadków, które zostały oznaczone jako trafienia, niezależnie od tego, czy przypisano im właściwe etykiety

🎓 Wynik f1: (2 * precyzja * czułość)/(precyzja + czułość) Średnia ważona precyzji i czułości; najlepszy wynik to 1, a najgorszy 0

🎓 Support: liczba wystąpień każdej etykiety w zbiorze

🎓 Dokładność: (TP + TN)/(TP + TN + FP + FN) Odsetek etykiet poprawnie przewidzianych dla próbki.

🎓 Średnia makro: obliczenie nieważonej średniej metryk dla każdej etykiety, bez uwzględniania nierównowagi między etykietami.

🎓 Średnia ważona: obliczenie średniej metryk dla każdej etykiety, z uwzględnieniem nierównowagi między etykietami poprzez nadanie im wag odpowiadających ich liczebności (liczba rzeczywistych wystąpień każdej etykiety).

✅ Czy potrafisz wskazać, na którą metrykę należy zwrócić uwagę, jeśli chcesz, by model ograniczył liczbę wyników fałszywie negatywnych?

## Wizualizacja krzywej ROC tego modelu

[![Uczenie maszynowe dla początkujących — analiza skuteczności regresji logistycznej za pomocą krzywych ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film wprowadzający do krzywych ROC

Stwórzmy jeszcze jedną wizualizację, aby zobaczyć tak zwaną krzywą „ROC”:

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

Za pomocą Matplotlib narysuj [charakterystykę operacyjną odbiornika](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) czyli ROC. Krzywe ROC są często używane do oceny wyników klasyfikatora pod kątem wyników prawdziwie i fałszywie pozytywnych. „Krzywe ROC zwykle przedstawiają współczynnik wyników prawdziwie pozytywnych na osi Y, a współczynnik wyników fałszywie pozytywnych na osi X”. Znaczenie mają więc stromość krzywej i przestrzeń między linią środkową a krzywą: krzywa powinna szybko wznosić się i przebiegać powyżej tej linii. W naszym przypadku na początku występują wyniki fałszywie pozytywne, a następnie linia prawidłowo wznosi się i przebiega powyżej niej:

![ROC](../../../../translated_images/pl/ROC_2.777f20cdfc4988ca.webp)

Na koniec użyj [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) biblioteki Scikit-learn, aby obliczyć rzeczywiste „pole pod krzywą” (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Wynik to `0.9749908725812341`. Ponieważ wartość AUC mieści się w przedziale od 0 do 1, zależy nam na wysokim wyniku: model, który przewiduje ze 100-procentową dokładnością, uzyska AUC równe 1; w tym przypadku model jest _całkiem dobry_. 

W kolejnych lekcjach poświęconych klasyfikacji dowiesz się, jak iteracyjnie poprawiać wyniki modelu. Na razie jednak gratulacje! Ukończyłeś te lekcje o regresji!

---
## 🚀 Wyzwanie

W przypadku regresji logistycznej jest jeszcze wiele kwestii do omówienia! Ale najlepiej uczyć się przez eksperymentowanie. Znajdź zbiór danych odpowiedni do tego rodzaju analizy i zbuduj na jego podstawie model. Czego się nauczysz? Wskazówka: wypróbuj [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) — znajdziesz tam interesujące zbiory danych.

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Powtórka i samodzielna nauka

Przeczytaj kilka pierwszych stron [tego artykułu ze Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) o praktycznych zastosowaniach regresji logistycznej. Zastanów się, jakie zadania lepiej pasują do jednego lub drugiego rodzaju regresji, które omawialiśmy do tej pory. Który rodzaj sprawdziłby się najlepiej?

## Zadanie 

[Ponowne podejście do tej regresji](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->