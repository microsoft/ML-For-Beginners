# Regresja logistyczna do przewidywania kategorii

![Infografika: regresja logistyczna a regresja liniowa](../../../../translated_images/pl/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Ta lekcja jest dostępna w języku R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Wprowadzenie

W tej ostatniej lekcji poświęconej regresji przyjrzymy się jednej z podstawowych _klasycznych_ technik ML — regresji logistycznej. Tej techniki używa się do odkrywania wzorców i przewidywania kategorii binarnych. Czy cukierek zawiera czekoladę, czy nie? Czy ta choroba jest zakaźna, czy nie? Czy ten klient wybierze ten produkt, czy nie? 

W tej lekcji dowiesz się:

- nowa biblioteka do wizualizacji danych
- technik regresji logistycznej

✅ Pogłęb swoją wiedzę na temat tego rodzaju regresji w tym [module edukacyjnym](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Wymagania wstępne

Po pracy z danymi o dyniach znamy je już na tyle dobrze, że wiemy, iż możemy wykorzystać jedną kategorię binarną: `Color`.

Zbudujmy model regresji logistycznej, który przewidzi na podstawie pewnych zmiennych, _jakiego koloru prawdopodobnie będzie dana dynia_ (pomarańczowa 🎃 czy biała 👻).

> Dlaczego w grupie lekcji poświęconych regresji mówimy o klasyfikacji binarnej? Wyłącznie ze względów językowych, ponieważ regresja logistyczna jest [w rzeczywistości metodą klasyfikacji](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), choć opartą na regresji liniowej. W następnej grupie lekcji poznasz inne sposoby klasyfikowania danych.

## Zdefiniuj pytanie

Na potrzeby tego ćwiczenia przedstawimy to jako kategorię binarną: „Biała” lub „Nie biała”. W naszym zbiorze danych występuje też kategoria „w paski”, ale jest w niej niewiele przypadków, więc jej nie użyjemy. Zresztą zniknie ona po usunięciu brakujących wartości ze zbioru danych.

> 🎃 Ciekawostka: białe dynie nazywamy czasem dyniami „duchami”. Niełatwo je wydrążyć, więc nie są tak popularne jak pomarańczowe, ale wyglądają ciekawie! Możemy więc też przeformułować nasze pytanie: „Duch” czy „Nie duch”. 👻

## Regresja logistyczna

Regresja logistyczna różni się od poznanej wcześniej regresji liniowej pod kilkoma istotnymi względami.

[![ML dla początkujących — poznaj regresję logistyczną w klasyfikacji uczenia maszynowego](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótkie omówienie regresji logistycznej.

### Klasyfikacja binarna

Regresja logistyczna nie oferuje tych samych możliwości co regresja liniowa. Pierwsza z nich przewiduje kategorię binarną, („biała lub niebiała”) podczas gdy druga pozwala przewidywać wartości ciągłe; na przykład, znając pochodzenie dyni i czas zbiorów, można przewidzieć, _o ile wzrośnie jej cena_.

![Model klasyfikacji dyń](../../../../translated_images/pl/pumpkin-classifier.562771f104ad5436.webp)
> Infografika autorstwa [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Inne rodzaje klasyfikacji

Istnieją też inne rodzaje regresji logistycznej, między innymi wielomianowa i porządkowa:

- **Wielomianowa**, obejmuje więcej niż dwie kategorie — „Pomarańczowa, Biała i w paski”.
- **Porządkowa**, obejmuje kategorie uporządkowane. Przydaje się, gdy chcemy logicznie uporządkować wyniki, tak jak dynie, które dzielimy na określoną liczbę rozmiarów (mini, sm, med, lg, xl, xxl).

![Regresja wielomianowa a porządkowa](../../../../translated_images/pl/multinomial-vs-ordinal.36701b4850e37d86.webp)

### ZMIENNE NIE MUSZĄ być skorelowane

Pamiętasz, że regresja liniowa działała lepiej przy silniej skorelowanych zmiennych? W przypadku regresji logistycznej jest odwrotnie — zmienne nie muszą być ze sobą powiązane. To pasuje do naszych danych, w których korelacje są dość słabe.

### Potrzebujesz wielu czystych danych

Regresja logistyczna daje dokładniejsze wyniki, gdy używasz większej ilości danych. Nasz niewielki zbiór danych nie jest optymalny do tego zadania, więc miej to na uwadze.

[![ML dla początkujących — analiza i przygotowanie danych do regresji logistycznej](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótkie omówienie przygotowywania danych do regresji liniowej

✅ Zastanów się, jakie rodzaje danych dobrze nadają się do regresji logistycznej

## Ćwiczenie — uporządkuj dane

Najpierw nieco oczyść dane: usuń brakujące wartości i wybierz tylko niektóre kolumny:

1. Dodaj następujący kod:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Zawsze możesz rzucić okiem na nową ramkę danych:

    ```python
    pumpkins.info
    ```

### Wizualizacja — wykres kategorii

Do tej pory wczytano już [notebook startowy](./notebook.ipynb) z danymi o dyniach i oczyszczono go tak, aby zachować zbiór danych zawierający kilka zmiennych, w tym `Color`. Zwizualizujmy ramkę danych w notebooku za pomocą innej biblioteki: [Seaborn](https://seaborn.pydata.org/index.html), która bazuje na Matplotlib używanej wcześniej. 

Seaborn oferuje kilka przydatnych sposobów wizualizacji danych. Możesz na przykład porównać rozkłady danych dla każdej `Variety` i `Color` na wykresie kategorii.

1. Utwórz taki wykres za pomocą funkcji `catplot` , używając danych o dyniach `pumpkins`i określając mapowanie kolorów dla każdej kategorii dyni (pomarańczowej lub białej):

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

### Wstępne przetwarzanie danych: kodowanie cech i etykiet
Nasz zbiór danych o dyniach zawiera wartości tekstowe we wszystkich kolumnach. Praca z danymi kategorialnymi jest intuicyjna dla ludzi, ale nie dla maszyn. Algorytmy uczenia maszynowego dobrze radzą sobie z liczbami. Dlatego kodowanie jest bardzo ważnym etapem wstępnego przetwarzania danych: pozwala przekształcić dane kategorialne w liczbowe bez utraty informacji. Dobre kodowanie pomaga zbudować dobry model.

W kodowaniu cech stosuje się dwa główne rodzaje enkoderów:

1. Enkoder porządkowy: dobrze nadaje się do zmiennych porządkowych, czyli zmiennych kategorialnych, których wartości mają logiczny porządek, takich jak kolumna `Item Size` w naszym zbiorze danych. Tworzy mapowanie, w którym każda kategoria jest reprezentowana przez liczbę odpowiadającą jej pozycji w kolejności kategorii w kolumnie.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Enkoder kategorialny: dobrze nadaje się do zmiennych nominalnych, czyli zmiennych kategorialnych, których wartości nie mają logicznego porządku, takich jak wszystkie cechy inne niż `Item Size` w naszym zbiorze danych. Jest to kodowanie one-hot, co oznacza, że każda kategoria jest reprezentowana przez kolumnę binarną: zakodowana zmienna przyjmuje wartość 1, jeśli dynia należy do danej odmiany, a w przeciwnym razie 0.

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
Z kolei do zakodowania etykiety używamy klasy scikit-learn `LabelEncoder` , czyli klasy pomocniczej, która normalizuje etykiety tak, aby zawierały wyłącznie wartości od 0 do n_classes-1 (tutaj: 0 i 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Po zakodowaniu cech i etykiety możemy połączyć je w nową ramkę danych `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Jakie są zalety użycia enkodera porządkowego dla kolumny `Item Size` ?

### Analiza zależności między zmiennymi

Teraz, gdy wstępnie przetworzyliśmy dane, możemy przeanalizować zależności między cechami a etykietą, aby zorientować się, jak dobrze model będzie przewidywał etykietę na podstawie cech.
Najlepiej przeprowadzić tego rodzaju analizę, rysując wykres danych. Ponownie użyjemy funkcji Seaborn `catplot` , aby zwizualizować zależności między `Item Size`,  `Variety` a `Color` na wykresie kategorii. Aby lepiej przedstawić dane, użyjemy zakodowanej kolumny `Item Size` oraz niezakodowanej kolumny `Variety` .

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
![Wykres catplot przedstawiający dane](../../../../translated_images/pl/pumpkins_catplot_2.87a354447880b388.webp)

### Użyj wykresu roju

Ponieważ Color jest kategorią binarną (White lub Not), do jej wizualizacji potrzebne jest „ [specjalne podejście](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) ”. Istnieją też inne sposoby wizualizacji zależności tej kategorii od innych zmiennych. 

Możesz zwizualizować zmienne obok siebie za pomocą wykresów Seaborn.

1. Wypróbuj wykres „roju”, aby przedstawić rozkład wartości:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Rój zwizualizowanych danych](../../../../translated_images/pl/swarm_2.efeacfca536c2b57.webp)

**Uwaga**: powyższy kod może wyświetlić ostrzeżenie, ponieważ seaborn nie potrafi przedstawić tak dużej liczby punktów danych na wykresie roju. Jednym z rozwiązań jest zmniejszenie rozmiaru znacznika za pomocą parametru „size”. Pamiętaj jednak, że wpływa to na czytelność wykresu.


> **🧮 Pokaż mi matematykę**
>
> Regresja logistyczna opiera się na pojęciu „największej wiarygodności” i wykorzystuje [funkcje sigmoidalne](https://wikipedia.org/wiki/Sigmoid_function). Wykres „funkcji sigmoidalnej” ma kształt litery „S”. Funkcja przyjmuje wartość i przekształca ją na wartość z przedziału od 0 do 1. Jej krzywa jest nazywana także krzywą logistyczną. Wzór wygląda następująco:
>
> ![funkcja logistyczna](../../../../translated_images/pl/sigmoid.8b7ba9d095c789cf.webp)
>
> Punkt środkowy sigmoidy znajduje się przy x równym 0, L oznacza maksymalną wartość krzywej, a k — jej stromość. Jeśli wynik funkcji jest większy niż 0,5, etykiecie przypisuje się klasę „1” w ramach wyboru binarnego. W przeciwnym razie zostaje zaklasyfikowana jako „0”.

## Zbuduj model

Zbudowanie modelu do klasyfikacji binarnej jest w Scikit-learn zaskakująco proste.

[![ML dla początkujących — regresja logistyczna do klasyfikacji danych](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótkie omówienie budowania modelu regresji liniowej

1. Wybierz zmienne, których chcesz użyć w modelu klasyfikacji, i podziel dane na zbiory treningowy i testowy, wywołując `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Teraz możesz wytrenować model, wywołując `fit()` z danymi treningowymi, i wyświetlić wynik:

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

    Spójrz na tabelę wyników modelu. To całkiem niezły rezultat, biorąc pod uwagę, że masz tylko około 1000 wierszy danych:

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

Chociaż możesz uzyskać raport wyników [terminów](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) drukując powyższe elementy, być może łatwiej zrozumiesz model, korzystając z [macierzy pomyłek](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) , która pomoże nam zrozumieć, jak działa model.

> 🎓 „[macierz pomyłek](https://wikipedia.org/wiki/Confusion_matrix)' (” (lub „macierz błędów”)) to tabela przedstawiająca prawdziwie i fałszywie dodatnie oraz ujemne wyniki modelu, dzięki czemu można ocenić dokładność jego przewidywań.

1. Aby użyć metryki macierzy pomyłek, wywołaj `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Spójrz na macierz pomyłek swojego modelu:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

W Scikit-learn wiersze macierzy pomyłek (osi 0) to etykiety rzeczywiste, a kolumny (osi 1) to etykiety przewidziane.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Co tu się dzieje? Załóżmy, że nasz model ma zaklasyfikować dynie do jednej z dwóch kategorii binarnych: „biała” i „niebiała”.

- Jeśli model przewiduje, że dynia jest niebiała, i w rzeczywistości należy ona do kategorii „niebiała”, nazywamy to wynikiem prawdziwie ujemnym, oznaczonym liczbą w lewym górnym rogu.
- Jeśli model przewiduje, że dynia jest biała, a w rzeczywistości należy ona do kategorii „niebiała”, nazywamy to wynikiem fałszywie ujemnym, oznaczonym liczbą w lewym dolnym rogu. 
- Jeśli model przewiduje, że dynia jest niebiała, a w rzeczywistości należy ona do kategorii „biała”, nazywamy to wynikiem fałszywie dodatnim, oznaczonym liczbą w prawym górnym rogu. 
- Jeśli model przewiduje, że dynia jest biała, i w rzeczywistości należy ona do kategorii „biała”, nazywamy to wynikiem prawdziwie dodatnim, oznaczonym liczbą w prawym dolnym rogu.

Jak można się domyślić, lepiej, gdy wyników prawdziwie dodatnich i prawdziwie ujemnych jest więcej, a wyników fałszywie dodatnich i fałszywie ujemnych mniej — oznacza to, że model działa lepiej.

Jaki jest związek między macierzą pomyłek a precyzją i czułością? Pamiętaj, że wydrukowany powyżej raport klasyfikacji zawierał wartość precyzji (0.85) i czułości (0.67).

Precyzja = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Czułość = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ P: Jak model poradził sobie według macierzy pomyłek? O: Nieźle; jest sporo prawdziwie negatywnych wyników, ale także kilka fałszywie negatywnych. 

Przypomnijmy sobie terminy, które poznaliśmy wcześniej, korzystając z mapowania macierzy pomyłek: TP/TN i FP/FN:

🎓 Precyzja: TP/(TP + FP) Ułamek istotnych przypadków wśród przypadków odnalezionych (np. które etykiety zostały poprawnie przypisane)

🎓 Czułość: TP/(TP + FN) Ułamek istotnych przypadków, które zostały odnalezione, niezależnie od tego, czy poprawnie przypisano im etykiety

🎓 Wynik F1: (2 * precyzja * czułość)/(precyzja + czułość) Średnia ważona precyzji i czułości; najlepszy wynik to 1, a najgorszy to 0

🎓 Liczebność: liczba wystąpień każdej odnalezionej etykiety

🎓 Dokładność: (TP + TN)/(TP + TN + FP + FN) Odsetek etykiet poprawnie przewidzianych dla próbki.

🎓 Średnia makro: obliczenie nieważonej średniej metryk dla każdej etykiety, bez uwzględniania nierównowagi etykiet.

🎓 Średnia ważona: obliczenie średniej metryk dla każdej etykiety z uwzględnieniem nierównowagi etykiet poprzez nadanie im wag odpowiadających ich liczebności (liczba rzeczywistych przypadków dla każdej etykiety).

✅ Czy wiesz, którą metrykę należy obserwować, jeśli chcesz, aby model zmniejszył liczbę wyników fałszywie negatywnych?

## Zwizualizuj krzywą ROC tego modelu

[![Uczenie maszynowe dla początkujących — analiza skuteczności regresji logistycznej za pomocą krzywych ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film z omówieniem krzywych ROC

Wykonajmy jeszcze jedną wizualizację, aby zobaczyć tak zwaną krzywą „ROC”:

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

Korzystając z Matplotlib, wykreśl [charakterystykę operacyjną odbiornika](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) modelu, czyli ROC. Krzywe ROC są często używane do oceny wyników klasyfikatora pod kątem wyników prawdziwie i fałszywie pozytywnych. „Na krzywych ROC współczynnik prawdziwie pozytywnych wyników jest zwykle przedstawiany na osi Y, a współczynnik fałszywie pozytywnych wyników na osi X”. Znaczenie ma więc nachylenie krzywej i przestrzeń między linią środkową a krzywą: krzywa powinna szybko wznosić się ponad tę linię. W naszym przypadku na początku występują fałszywie pozytywne wyniki, a następnie linia poprawnie wznosi się ponad nią:

![ROC](../../../../translated_images/pl/ROC_2.777f20cdfc4988ca.webp)

Na koniec użyj [`roc_auc_score` interfejsu API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) Scikit-learn, aby obliczyć rzeczywiste „pole pod krzywą” (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Wynik to `0.9749908725812341`. Ponieważ wartość AUC mieści się w przedziale od 0 do 1, pożądany jest wysoki wynik: model, który przewiduje ze stuprocentową dokładnością, będzie mieć AUC równe 1; w tym przypadku model jest _całkiem dobry_. 

W przyszłych lekcjach o klasyfikacji dowiesz się, jak iteracyjnie poprawiać wyniki modelu. Na razie jednak gratulacje! Ukończyłeś te lekcje o regresji!

---
## 🚀Wyzwanie

Jest jeszcze wiele do odkrycia w kwestii regresji logistycznej! Najlepiej jednak uczyć się przez eksperymentowanie. Znajdź zbiór danych nadający się do tego typu analizy i zbuduj na jego podstawie model. Czego się dowiesz? Wskazówka: spróbuj [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) aby znaleźć interesujące zbiory danych.

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Powtórka i samodzielna nauka

Przeczytaj kilka pierwszych stron [tego artykułu ze Stanfordu](https://web.stanford.edu/~jurafsky/slp3/5.pdf) o praktycznych zastosowaniach regresji logistycznej. Zastanów się, jakie zadania lepiej nadają się do jednego lub drugiego rodzaju regresji, które do tej pory omawialiśmy. Który rodzaj sprawdziłby się najlepiej?

## Zadanie 

[Powtórzenie tej regresji](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->